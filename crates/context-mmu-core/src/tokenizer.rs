//! Ordinary UTF-8 text only. Rank files stay local and special-looking
//! strings are tokenized as their literal contents.
use base64::{Engine, engine::general_purpose::STANDARD};
use fancy_regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub trait Tokenizer: std::fmt::Debug + Send + Sync {
    fn encode(&self, text: &str) -> Result<Vec<u32>, String>;
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TokenizerKind {
    #[default]
    Byte,
    Demo,
    Cl100kBase,
    O200kBase,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TokenizerConfig {
    pub kind: TokenizerKind,
    pub ranks_path: Option<PathBuf>,
}

impl TokenizerConfig {
    pub fn build(&self) -> Result<Arc<dyn Tokenizer>, String> {
        use TokenizerKind::*;
        match (self.kind, self.ranks_path.as_deref()) {
            (Byte, None) => Ok(Arc::new(ByteTokenizer)),
            (Demo, None) => Ok(Arc::new(ByteBPE::demo())),
            (Byte | Demo, Some(_)) => Err("byte and demo tokenizers do not use ranks_path".into()),
            (_, None) => Err("cl100k_base and o200k_base require a local ranks_path".into()),
            (Cl100kBase, Some(path)) => Ok(Arc::new(CL100K.load(path)?)),
            (O200kBase, Some(path)) => Ok(Arc::new(O200K.load(path)?)),
        }
    }
}

#[derive(Debug, Default)]
pub struct ByteTokenizer;

impl Tokenizer for ByteTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        Ok(text.bytes().map(u32::from).collect())
    }
}

// Ordinary-text split rules and SHA-256 pins from OpenAI tiktoken:
// https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py
struct Encoding {
    pattern: &'static str,
    sha256: &'static str,
    count: usize,
}

const CL100K: Encoding = Encoding {
    pattern: r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s",
    sha256: "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
    count: 100_256,
};
const O200K: Encoding = Encoding {
    pattern: concat!(
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    ),
    sha256: "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
    count: 199_998,
};

impl Encoding {
    fn load(&self, path: &Path) -> Result<ByteBPE, String> {
        if !path.is_file() {
            return Err(format!("expected a local rank file: {}", path.display()));
        }
        let mut data = Vec::new();
        File::open(path)
            .and_then(|f| f.take(4 << 20).read_to_end(&mut data))
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        if format!("{:x}", Sha256::digest(&data)) != self.sha256 {
            return Err(format!("rank file SHA-256 mismatch: {}", path.display()));
        }
        let mut ranks = HashMap::with_capacity(self.count);
        for line in std::str::from_utf8(&data)
            .map_err(|e| e.to_string())?
            .lines()
        {
            let (encoded, rank) = line.split_once(' ').ok_or("missing BPE rank")?;
            let token = STANDARD.decode(encoded).map_err(|e| e.to_string())?;
            let id = rank.parse::<u32>().map_err(|e| e.to_string())?;
            if id as usize != ranks.len() || token.is_empty() || ranks.insert(token, id).is_some() {
                return Err("invalid BPE rank table".into());
            }
        }
        if ranks.len() != self.count {
            return Err("incomplete BPE rank table".into());
        }
        let pattern = Regex::new(self.pattern).map_err(|e| format!("BPE split rule: {e}"))?;
        Ok(ByteBPE {
            ranks,
            pattern: Some(pattern),
        })
    }
}

// IDs 0..255 are literal bytes. Each following entry merges two earlier
// tokens. The demo deliberately permits merges across whitespace.
const DEMO: &[&str] = &[
    "he",
    "hel",
    "hell",
    "hello",
    " w",
    " wo",
    " wor",
    " worl",
    " world",
    "hello world",
    "wo",
    "wor",
    "work",
    "be",
    "ben",
    "benc",
    "bench",
    "workbench",
    " work",
    " workbench",
    "pr",
    "pre",
    "fi",
    "fix",
    "prefix",
    "co",
    "con",
    "te",
    "tex",
    "text",
    "context",
    "ca",
    "cac",
    "cach",
    "cache",
    "to",
    "tok",
    "toke",
    "token",
    "iz",
    "iza",
    "izat",
    "izati",
    "izatio",
    "ization",
    "tokenization",
    "ab",
];

/// Rank lookup by contiguous byte slice avoids allocating concatenated keys.
pub struct ByteBPE {
    ranks: HashMap<Vec<u8>, u32>,
    pattern: Option<Regex>,
}

impl std::fmt::Debug for ByteBPE {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ByteBPE")
            .field("vocab_size", &self.ranks.len())
            .finish()
    }
}

impl ByteBPE {
    pub fn demo() -> Self {
        let mut ranks: HashMap<_, _> = (0..=u8::MAX).map(|b| (vec![b], u32::from(b))).collect();
        for (i, word) in DEMO.iter().enumerate() {
            ranks.insert(word.as_bytes().to_vec(), 256 + i as u32);
        }
        Self {
            ranks,
            pattern: None,
        }
    }

    fn piece(&self, bytes: &[u8], work: &mut Workspace, ids: &mut Vec<u32>) -> Result<(), String> {
        if bytes.is_empty() {
            return Ok(());
        }
        if let Some(&rank) = self.ranks.get(bytes) {
            ids.push(rank);
            return Ok(());
        }

        // One linked-list node per byte. The heap orders by smallest rank
        // first, then leftmost occurrence. Reject stale pairs using the three
        // original boundaries. Only the two new neighbors need refreshing.
        work.links.clear();
        work.links.extend((0..bytes.len()).map(|i| Links {
            prev: i.saturating_sub(1),
            next: i + 1,
        }));
        work.pairs.clear();
        for i in 0..bytes.len() - 1 {
            self.enqueue(bytes, work, i);
        }
        while let Some(Reverse((_, start, mid, end))) = work.pairs.pop() {
            if work.links[start].next != mid || work.links[mid].next != end {
                continue;
            }
            work.links[start].next = end;
            work.links[mid].next = 0;
            if start != 0 {
                let prev = work.links[start].prev;
                self.enqueue(bytes, work, prev);
            }
            if end < bytes.len() {
                work.links[end].prev = start;
                self.enqueue(bytes, work, start);
            }
        }
        let mut i = 0;
        while i < bytes.len() {
            let end = work.links[i].next;
            let id = self
                .ranks
                .get(&bytes[i..end])
                .ok_or("BPE rank missing for final span")?;
            ids.push(*id);
            i = end;
        }
        Ok(())
    }

    fn enqueue(&self, bytes: &[u8], work: &mut Workspace, start: usize) {
        let mid = work.links[start].next;
        let end = work.links[mid].next;
        if let Some(&rank) = self.ranks.get(&bytes[start..end]) {
            work.pairs.push(Reverse((rank, start, mid, end)));
        }
    }
}

struct Links {
    prev: usize,
    next: usize,
}

#[derive(Default)]
struct Workspace {
    links: Vec<Links>,
    pairs: BinaryHeap<Reverse<(u32, usize, usize, usize)>>,
}

impl Tokenizer for ByteBPE {
    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        let mut work = Workspace::default();
        let mut ids = Vec::new();
        let Some(pattern) = &self.pattern else {
            self.piece(text.as_bytes(), &mut work, &mut ids)?;
            return Ok(ids);
        };
        let mut offset = 0;
        for matched in pattern.find_iter(text) {
            let m = matched.map_err(|e| format!("BPE split: {e}"))?;
            if m.start() != offset {
                return Err(format!("BPE split missed input at byte {offset}"));
            }
            self.piece(m.as_str().as_bytes(), &mut work, &mut ids)?;
            offset = m.end();
        }
        if offset != text.len() {
            return Err(format!("BPE split stopped at byte {offset}"));
        }
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_fallback_is_utf8() {
        let bytes = TokenizerConfig::default().build().unwrap();
        assert_eq!(bytes.encode("aé").unwrap(), [97, 195, 169]);
        assert!(bytes.encode("").unwrap().is_empty());
    }

    #[test]
    fn demo_merges_ranked_neighbors_across_seams() {
        let demo = ByteBPE::demo();
        assert_eq!(demo.encode("hello").unwrap(), [259]);
        assert_eq!(demo.encode(" world").unwrap(), [264]);
        assert_eq!(demo.encode("hello world").unwrap(), [265]);
        assert_eq!(demo.encode("workbench workbench").unwrap(), [273, 275]);
        assert_eq!(demo.encode("👋").unwrap(), [240, 159, 145, 139]);
        assert_eq!(demo.encode("abab").unwrap(), [302, 302]);
        assert_eq!(
            demo.encode("hello world\nworkbench!").unwrap(),
            [265, 10, 273, 33]
        );
        for (i, word) in DEMO.iter().enumerate() {
            assert_eq!(
                demo.encode(&format!("!{word}!")).unwrap(),
                [33, 256 + i as u32, 33]
            );
        }
    }

    #[test]
    fn ordinary_split_rules_are_exhaustive() {
        let text = "hello world  中文!1234 xİ 👋 café\n\n";
        for encoding in [CL100K, O200K] {
            let pattern = Regex::new(encoding.pattern).unwrap();
            let parts: Vec<_> = pattern
                .find_iter(text)
                .map(|m| m.unwrap().as_str())
                .collect();
            assert_eq!(parts.concat(), text);
            assert!(parts.contains(&"123"));
            assert!(parts.contains(&"4"));
        }
    }

    #[test]
    fn invalid_configuration_is_not_a_byte_fallback() {
        for kind in ["cl100k_base", "o200k_base"] {
            let input = serde_json::json!({"kind":kind});
            let config: TokenizerConfig = serde_json::from_value(input).unwrap();
            assert!(config.build().is_err());
            let invalid = TokenizerConfig {
                ranks_path: Some(PathBuf::from(file!())),
                ..config
            };
            assert!(invalid.build().is_err());
        }
        assert!(serde_json::from_str::<TokenizerConfig>(r#"{"kind":"unsupported"}"#).is_err());
        assert!(
            serde_json::from_str::<TokenizerConfig>(r#"{"kind":"byte","ranks_path":"x"}"#)
                .unwrap()
                .build()
                .is_err()
        );
    }
}
