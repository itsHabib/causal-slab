//! Immutable lexical and telemetry triggers for the context selector.

mod numeric;
pub use numeric::Numeric;

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use unicode_general_category::{GeneralCategory, get_general_category};

fn unit_weight() -> f64 {
    1.0
}

fn whole_token() -> bool {
    true
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PatternRule {
    pub pattern: String,
    pub atom_id: String,
    #[serde(default = "unit_weight")]
    pub weight: f64,
    #[serde(default = "whole_token")]
    pub whole_token: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct IntervalRule {
    pub metric: String,
    pub lo: Numeric,
    pub hi: Numeric,
    pub atom_id: String,
    #[serde(default = "unit_weight")]
    pub weight: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ReflexHit {
    pub atom_id: String,
    pub weight: f64,
    pub reason: String,
    pub dedupe_key: String,
}

fn validate_rule(name: &str, atom_id: &str, weight: f64) -> Result<(), String> {
    if name.is_empty() || atom_id.is_empty() {
        return Err("trigger and atom_id must be nonempty".into());
    }
    if !weight.is_finite() || weight <= 0.0 {
        return Err("trigger weight must be finite and positive".into());
    }
    Ok(())
}

// Rust's is_alphabetic also accepts some combining marks. Python's
// str.isalnum() includes precisely letters and numbers in Unicode 16.
fn word(ch: char) -> bool {
    if ch.is_ascii() {
        return ch.is_ascii_alphanumeric() || ch == '_';
    }
    use GeneralCategory::*;
    matches!(
        get_general_category(ch),
        UppercaseLetter
            | LowercaseLetter
            | TitlecaseLetter
            | ModifierLetter
            | OtherLetter
            | DecimalNumber
            | LetterNumber
            | OtherNumber
    )
}

fn boundary(text: &str, offset: usize) -> bool {
    !text[..offset].chars().next_back().is_some_and(word)
        || !text[offset..].chars().next().is_some_and(word)
}

#[derive(Clone, Debug)]
struct Pattern {
    hit: ReflexHit,
    bytes: usize,
    whole_token: bool,
}

#[derive(Clone, Debug, Default)]
struct State {
    outputs: Vec<Pattern>,
    suffix: usize,
}

/// Byte Aho–Corasick DFA. Only bytes present in the dictionary need a
/// transition column. All other bytes share the reset column at index 0.
/// Suffix outputs use links so nested patterns do not copy each other.
#[derive(Clone, Debug)]
pub struct AhoCorasickAutomaton {
    column: [usize; 256],
    width: usize,
    transitions: Vec<u32>,
    states: Vec<State>,
}

impl AhoCorasickAutomaton {
    pub fn new(rules: Vec<PatternRule>, case_sensitive: bool) -> Result<Self, String> {
        let mut column = [0; 256];
        let mut width = 1;
        for rule in &rules {
            validate_rule(&rule.pattern, &rule.atom_id, rule.weight)?;
            for b in rule.pattern.bytes() {
                if column[b as usize] == 0 {
                    column[b as usize] = width;
                    if !case_sensitive {
                        column[b.to_ascii_lowercase() as usize] = width;
                        column[b.to_ascii_uppercase() as usize] = width;
                    }
                    width += 1;
                }
            }
        }
        let mut dfa = Self {
            column,
            width,
            transitions: vec![0; width],
            states: vec![State::default()],
        };
        for rule in rules {
            dfa.insert(rule, case_sensitive)?;
        }
        dfa.complete();
        Ok(dfa)
    }

    fn insert(&mut self, rule: PatternRule, case_sensitive: bool) -> Result<(), String> {
        // Bound dictionary expansion before allocating a new row. Account for
        // the failure links and queue used while constructing the automaton.
        const MAX_DFA_BYTES: usize = 128 * 1024 * 1024;
        let row_bytes = self.width * size_of::<u32>() + size_of::<State>() + 2 * size_of::<usize>();
        let mut state = 0;
        for b in rule.pattern.bytes() {
            let cell = state * self.width + self.column[b as usize];
            if self.transitions[cell] == 0 {
                if self.states.len() >= MAX_DFA_BYTES / row_bytes {
                    return Err("lexical DFA exceeds 128 MiB of state rows".into());
                }
                self.transitions[cell] = self.states.len() as u32;
                self.states.push(State::default());
                self.transitions
                    .resize(self.transitions.len() + self.width, 0);
            }
            state = self.transitions[cell] as usize;
        }
        let mut key = rule.pattern;
        let reason = format!("lex:{key}");
        if !case_sensitive {
            key.make_ascii_lowercase();
        }
        self.states[state].outputs.push(Pattern {
            hit: ReflexHit {
                atom_id: rule.atom_id,
                weight: rule.weight,
                reason,
                dedupe_key: format!("lex:{key}:{}", u8::from(rule.whole_token)),
            },
            bytes: key.len(),
            whole_token: rule.whole_token,
        });
        Ok(())
    }

    fn complete(&mut self) {
        let mut failure = vec![0; self.states.len()];
        let mut queue: VecDeque<usize> = self.transitions[..self.width]
            .iter()
            .copied()
            .filter(|&v| v != 0)
            .map(|v| v as usize)
            .collect();
        while let Some(state) = queue.pop_front() {
            for col in 1..self.width {
                let cell = state * self.width + col;
                let child = self.transitions[cell] as usize;
                let fallback = self.transitions[failure[state] * self.width + col];
                if child == 0 {
                    self.transitions[cell] = fallback;
                    continue;
                }
                let f = fallback as usize;
                failure[child] = f;
                self.states[child].suffix = if self.states[f].outputs.is_empty() {
                    self.states[f].suffix
                } else {
                    f
                };
                queue.push_back(child);
            }
        }
    }

    pub fn state_count(&self) -> usize {
        self.states.len()
    }

    fn visit<'a>(&'a self, text: &str, mut emit: impl FnMut(&'a ReflexHit)) {
        let mut state = 0;
        for (i, b) in text.bytes().enumerate() {
            state = self.transitions[state * self.width + self.column[b as usize]] as usize;
            let mut cur = state;
            while cur != 0 {
                for pat in &self.states[cur].outputs {
                    // A complete pattern is valid UTF-8, and ASCII folding
                    // cannot change a byte length or a UTF-8 boundary.
                    let end = i + 1;
                    if !pat.whole_token || (boundary(text, end - pat.bytes) && boundary(text, end))
                    {
                        emit(&pat.hit);
                    }
                }
                cur = self.states[cur].suffix;
            }
        }
    }

    pub fn scan(&self, text: &str) -> Vec<ReflexHit> {
        let mut hits = Vec::new();
        self.visit(text, |hit| hits.push(hit.clone()));
        hits
    }
}

#[derive(Clone, Debug)]
struct Interval {
    lo: Numeric,
    hi: Numeric,
    max_hi: Numeric,
    hit: ReflexHit,
}

// A sorted slice represents a balanced tree rooted at its median. Keep
// augmentation and query on that same layout so there are no child pointers.
fn augment(nodes: &mut [Interval]) -> Option<&Numeric> {
    let (left, rest) = nodes.split_at_mut(nodes.len() / 2);
    let (root, right) = rest.split_first_mut()?;
    let child_max = augment(left).max(augment(right));
    if let Some(max) = child_max.filter(|max| *max > &root.hi) {
        root.max_hi = max.clone();
    }
    Some(&root.max_hi)
}

fn stab<'a>(nodes: &'a [Interval], value: &Numeric, emit: &mut impl FnMut(&'a ReflexHit)) {
    let (left, rest) = nodes.split_at(nodes.len() / 2);
    let Some((root, right)) = rest.split_first() else {
        return;
    };
    if value > &root.max_hi {
        return;
    }
    stab(left, value, emit);
    if value < &root.lo {
        return;
    }
    if value <= &root.hi {
        emit(&root.hit);
    }
    stab(right, value, emit);
}

/// A per-metric augmented interval tree, with both endpoints inclusive.
#[derive(Clone, Debug)]
pub struct NumericIntervalIndex {
    trees: BTreeMap<String, Vec<Interval>>,
}

impl NumericIntervalIndex {
    pub fn new(rules: Vec<IntervalRule>) -> Result<Self, String> {
        let mut trees = BTreeMap::<String, Vec<Interval>>::new();
        for (idx, rule) in rules.into_iter().enumerate() {
            validate_rule(&rule.metric, &rule.atom_id, rule.weight)?;
            if rule.lo > rule.hi {
                return Err(format!("reversed interval bounds for {}", rule.metric));
            }
            let hit = ReflexHit {
                atom_id: rule.atom_id,
                weight: rule.weight,
                reason: format!("metric:{}[{},{}]", rule.metric, rule.lo, rule.hi),
                dedupe_key: format!("interval:{idx}"),
            };
            trees.entry(rule.metric).or_default().push(Interval {
                lo: rule.lo,
                max_hi: rule.hi.clone(),
                hi: rule.hi,
                hit,
            });
        }
        for nodes in trees.values_mut() {
            // Stable sort retains rule order when both endpoints tie.
            nodes.sort_by(|a, b| a.lo.cmp(&b.lo).then_with(|| a.hi.cmp(&b.hi)));
            augment(nodes);
        }
        Ok(Self { trees })
    }

    fn visit<'a>(
        &'a self,
        metrics: &BTreeMap<String, Numeric>,
        mut emit: impl FnMut(&'a ReflexHit),
    ) {
        for (name, value) in metrics {
            if let Some(nodes) = self.trees.get(name) {
                stab(nodes, value, &mut emit);
            }
        }
    }

    pub fn query(&self, metrics: &BTreeMap<String, Numeric>) -> Vec<ReflexHit> {
        let mut hits = Vec::new();
        self.visit(metrics, |hit| hits.push(hit.clone()));
        hits
    }
}

pub type Route = (BTreeMap<String, f64>, BTreeMap<String, Vec<String>>);

#[derive(Clone, Debug)]
pub struct ReflexRouter {
    pub automaton: AhoCorasickAutomaton,
    pub intervals: NumericIntervalIndex,
}

impl ReflexRouter {
    pub fn new(
        patterns: Vec<PatternRule>,
        intervals: Vec<IntervalRule>,
        case_sensitive: bool,
    ) -> Result<Self, String> {
        Ok(Self {
            automaton: AhoCorasickAutomaton::new(patterns, case_sensitive)?,
            intervals: NumericIntervalIndex::new(intervals)?,
        })
    }

    /// Deduplicate repeated lexical triggers by maximum weight, retaining
    /// first-match order for attribution. Distinct interval rules always add.
    pub fn route(&self, text: &str, metrics: &BTreeMap<String, Numeric>) -> Result<Route, String> {
        let mut positions = BTreeMap::<(&str, &str), usize>::new();
        let mut best = Vec::<&ReflexHit>::new();
        self.automaton.visit(text, |hit| {
            let key = (hit.atom_id.as_str(), hit.dedupe_key.as_str());
            if let Some(&i) = positions.get(&key) {
                if hit.weight > best[i].weight {
                    best[i] = hit;
                }
                return;
            }
            positions.insert(key, best.len());
            best.push(hit);
        });
        self.intervals.visit(metrics, |hit| best.push(hit));
        let mut scores = BTreeMap::<String, f64>::new();
        let mut reasons = BTreeMap::<String, Vec<String>>::new();
        for hit in best {
            *scores.entry(hit.atom_id.clone()).or_default() += hit.weight;
            reasons
                .entry(hit.atom_id.clone())
                .or_default()
                .push(hit.reason.clone());
        }
        if !scores.values().all(|v| v.is_finite()) {
            return Err("aggregated reflex score overflow".into());
        }
        Ok((scores, reasons))
    }
}

#[cfg(test)]
mod tests;
