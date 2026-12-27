//! One session per caller. One identified JSON-RPC 2.0 call per line.
//! Notifications and request batches are deliberately outside this protocol.
#![forbid(unsafe_code)]

use context_mmu_core::{ContextMMU, EngineConfig, Solver, TokenizerConfig, Turn};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    jsonrpc: String,
    id: Value,
    method: String,
    params: Value,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Replay {
    config: EngineConfig,
    turns: Vec<Turn>,
    #[serde(default)]
    compare_inplace: bool,
}

#[derive(Serialize)]
struct ReplayRow {
    #[serde(flatten)]
    result: context_mmu_core::LiveStepResult,
    #[serde(skip_serializing_if = "Option::is_none")]
    in_place: Option<context_mmu_core::InPlaceReceipt>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Encode {
    tokenizer: TokenizerConfig,
    texts: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pack {
    budget_tokens: usize,
    #[serde(default)]
    reflex_scores: BTreeMap<String, f64>,
    #[serde(default)]
    satisfied_lods: BTreeMap<String, usize>,
    #[serde(default)]
    solver: Solver,
}

#[derive(Default)]
pub struct Session {
    engine: Option<ContextMMU>,
}

fn params<T: DeserializeOwned>(v: Value) -> Result<T, String> {
    serde_json::from_value(v).map_err(|e| e.to_string())
}

#[derive(Serialize)]
struct Response<'a, T> {
    jsonrpc: &'static str,
    id: &'a Value,
    result: T,
}

fn success(id: &Value, result: impl Serialize) -> Result<String, String> {
    serde_json::to_string(&Response {
        jsonrpc: "2.0",
        id,
        result,
    })
    .map_err(|e| e.to_string())
}

fn error(id: &Value, code: i32, message: &str) -> String {
    json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":message}}).to_string()
}

impl Session {
    /// Bad requests produce explicit errors and do not terminate the session.
    pub fn call(&mut self, line: &str) -> String {
        let req: Request = match serde_json::from_str(line) {
            Ok(r) => r,
            Err(e) => {
                let code = if e.is_data() { -32600 } else { -32700 };
                return error(&Value::Null, code, &e.to_string());
            }
        };
        let id = &req.id;
        if req.jsonrpc != "2.0" || !(id.is_string() || id.is_i64() || id.is_u64()) {
            return error(
                &Value::Null,
                -32600,
                "expected jsonrpc 2.0 and a string or integer id",
            );
        }
        let result = match req.method.as_str() {
            "encode" => Self::encode(id, req.params),
            "init" => self.init(id, req.params),
            "step" => self.step(id, req.params),
            "pack" => self.pack(id, req.params),
            "replay" => Self::replay(id, req.params),
            _ => return error(id, -32601, "unknown method"),
        };
        result.unwrap_or_else(|message| error(id, -32602, &message))
    }
    fn encode(id: &Value, v: Value) -> Result<String, String> {
        let p: Encode = params(v)?;
        let tokenizer = p.tokenizer.build()?;
        let ids = p
            .texts
            .iter()
            .map(|text| tokenizer.encode(text))
            .collect::<Result<Vec<_>, _>>()?;
        success(id, ids)
    }
    fn init(&mut self, id: &Value, v: Value) -> Result<String, String> {
        self.engine = Some(ContextMMU::new(params(v)?)?);
        success(id, json!({"version":env!("CARGO_PKG_VERSION")}))
    }
    fn step(&mut self, id: &Value, v: Value) -> Result<String, String> {
        let mmu = self.engine.as_mut().ok_or("init required")?;
        success(id, mmu.step(params(v)?)?)
    }
    fn pack(&self, id: &Value, v: Value) -> Result<String, String> {
        let mmu = self.engine.as_ref().ok_or("init required")?;
        let p: Pack = params(v)?;
        success(
            id,
            mmu.mipmap().pack(
                p.budget_tokens,
                &p.reflex_scores,
                &p.satisfied_lods,
                p.solver,
            )?,
        )
    }
    fn replay(id: &Value, v: Value) -> Result<String, String> {
        let p: Replay = params(v)?;
        let mut engine = ContextMMU::new(p.config)?;
        let mut baseline = p
            .compare_inplace
            .then(|| engine.arena().in_place_baseline())
            .transpose()?;
        let mut rows = Vec::with_capacity(p.turns.len());
        for (i, t) in p.turns.into_iter().enumerate() {
            let ts = t.turn_timestamp;
            let result = engine.step(t).map_err(|e| format!("turn {i}: {e}"))?;
            let in_place = baseline
                .as_mut()
                .map(|b| b.observe(&result.receipt, ts))
                .transpose()?;
            rows.push(ReplayRow { result, in_place });
        }
        success(id, rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recovers_from_bad_input_without_losing_previous_session() {
        let mut s = Session::default();
        assert!(s.call("{").contains("-32700"));
        let mut call = |method: &str, p: Value| -> Value {
            serde_json::from_str(
                &s.call(&json!({"jsonrpc":"2.0","id":4,"method":method,"params":p}).to_string()),
            )
            .unwrap()
        };
        assert!(call("step", json!({}))["error"].is_object());
        assert_eq!(
            call("init", json!({"arena":{"boot_blocks":[["b",1,"B"]]}}))["id"],
            4
        );
        assert!(call("init", json!({}))["error"].is_object());
        assert!(call("step", json!({"turn_tokens":-1}))["error"].is_object());
        assert_eq!(
            call("step", json!({}))["result"]["receipt"]["turn_index"],
            0
        );
        assert_eq!(call("misspelled", json!({}))["error"]["code"], -32601);
    }

    #[test]
    fn nonfinite_aggregates_do_not_commit_or_serialize_as_null() {
        for mut config in [
            json!({"patterns":[{"pattern":"aa","atom_id":"x","weight":1e308},
                              {"pattern":"bb","atom_id":"x","weight":1e308}]}),
            json!({"tag_weights":{"t":f64::MAX},"atoms":[
                {"atom_id":"a","base_prior":6e291,"lods":[{"level":0,"tokens":1,"scale":1,"content":"a"}]},
                {"atom_id":"b","base_prior":6e291,"tags":["t"],"requires":[["a",0]],
                 "lods":[{"level":0,"tokens":1,"scale":1,"content":"b"}]}]}),
        ] {
            let mut session = Session::default();
            let mut call =
                |method: &str, p: Value| -> Value {
                    serde_json::from_str(&session.call(
                        &json!({"jsonrpc":"2.0","id":1,"method":method,"params":p}).to_string(),
                    ))
                    .unwrap()
                };
            config["arena"] = json!({"boot_blocks":[["b",1,"b"]]});
            assert!(call("init", config)["result"].is_object());
            let bad = call("step", json!({"event_text":"aa bb","turn_tokens":1}));
            assert!(bad["error"].is_object(), "{bad}");
            let retry = call("step", json!({"l3_budget_override":0}));
            assert_eq!(retry["result"]["receipt"]["turn_index"], 0);
        }
    }
}
