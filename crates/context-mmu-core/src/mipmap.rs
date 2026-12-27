//! Deterministic, precedence-closed L3 packing.
//!
//! The compiled graph is immutable. All coverage, heap and search state belongs
//! to a single pack call. Internal levels are *ranks*: zero means absent and
//! rank r refers to public LOD r - 1. This keeps absence distinct from LOD 0.

use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

mod celf;
mod exact;
#[cfg(test)]
mod tests;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LODSlice {
    pub level: usize,
    pub tokens: usize,
    pub scale: f64,
    pub content: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ContextAtom {
    pub atom_id: String,
    pub lods: Vec<LODSlice>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub base_prior: f64,
    #[serde(default)]
    pub requires: Vec<(String, usize)>,
}

impl ContextAtom {
    fn normalize(&mut self) -> Result<(), String> {
        if self.atom_id.is_empty() || self.lods.is_empty() {
            return Err("every atom needs a non-empty id and at least one LOD".into());
        }
        if !self.base_prior.is_finite() || self.base_prior < 0.0 {
            return Err(format!("invalid prior on {}", self.atom_id));
        }
        self.tags.sort_unstable();
        self.tags.dedup();
        self.lods.sort_unstable_by_key(|s| s.level);
        let (mut tokens, mut scale) = (0, 0.0);
        for (level, s) in self.lods.iter().enumerate() {
            if s.level != level || s.tokens <= tokens || !(scale < s.scale && s.scale <= 1.0) {
                return Err(format!(
                    "{} needs contiguous LODs with increasing tokens and scales in (0, 1]",
                    self.atom_id
                ));
            }
            (tokens, scale) = (s.tokens, s.scale);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PackedSlice {
    pub atom_id: String,
    pub level: usize,
    pub tokens: usize,
    pub content: String,
    #[serde(default)]
    pub pulled_as_prerequisite: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Solver {
    /// Attempt the exact search when bounded, otherwise return the CELF plan.
    #[default]
    Auto,
    /// Preserve the Python oracle's selection, ordering and counters.
    Celf,
    /// Request an optimality proof. Check diagnostics.exact_objective before
    /// relying on optimality, since the same resource limits always apply.
    Exact,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SolverDiagnostics {
    /// Actual solver that produced the plan.
    pub solver: Solver,
    /// Feasible, potentially valuable upgrades and their unmet prerequisites.
    pub active_atoms: usize,
    pub celf_objective: f64,
    /// Missing on a heuristic-only run or if the proof did not finish.
    pub exact_objective: Option<f64>,
    /// (optimum - CELF) / optimum, or 0 for a proven zero optimum.
    pub optimality_gap: Option<f64>,
    pub search_nodes: usize,
    pub fallback: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PackingPlan {
    pub slices: Vec<PackedSlice>,
    pub total_tokens: usize,
    pub budget_tokens: usize,
    pub objective_value: f64,
    pub heap_pops: usize,
    pub recomputations: usize,
    pub diagnostics: SolverDiagnostics,
}

#[derive(Clone, Debug)]
pub struct MipmapDAG {
    atoms: Vec<ContextAtom>,
    ids: BTreeMap<String, usize>,
    tags: Vec<Vec<usize>>,
    weights: Vec<f64>,
    topo: Vec<usize>,
    closure: Vec<Vec<(usize, usize)>>,
    dependents: Vec<Vec<usize>>,
}

impl MipmapDAG {
    pub fn new(
        mut atoms: Vec<ContextAtom>,
        tag_weights: BTreeMap<String, f64>,
    ) -> Result<Self, String> {
        atoms.sort_unstable_by(|a, b| a.atom_id.cmp(&b.atom_id));
        let mut ids = BTreeMap::new();
        let mut names = BTreeSet::new();
        for (i, atom) in atoms.iter_mut().enumerate() {
            atom.normalize()?;
            if ids.insert(atom.atom_id.clone(), i).is_some() {
                return Err(format!("duplicate atom {}", atom.atom_id));
            }
            names.extend(atom.tags.iter().cloned());
        }

        let mut weights = Vec::with_capacity(names.len());
        let mut tag_ids = BTreeMap::new();
        for name in names {
            let weight = tag_weights.get(&name).copied().unwrap_or(1.0);
            if !weight.is_finite() {
                return Err(format!("non-finite tag weight for {name}"));
            }
            tag_ids.insert(name, weights.len());
            weights.push(if weight > 0.0 { weight } else { 1.0 });
        }
        let tags = atoms
            .iter()
            .map(|a| a.tags.iter().map(|t| tag_ids[t]).collect())
            .collect();

        let mut direct = vec![BTreeMap::new(); atoms.len()];
        for (i, atom) in atoms.iter().enumerate() {
            for (name, level) in &atom.requires {
                let level = *level;
                let &dep = ids
                    .get(name)
                    .ok_or_else(|| format!("{} requires unknown atom {name}", atom.atom_id))?;
                if level >= atoms[dep].lods.len() {
                    return Err(format!(
                        "{} requires invalid LOD {level} of {name}",
                        atom.atom_id
                    ));
                }
                let rank = direct[i].entry(dep).or_insert(0usize);
                *rank = (*rank).max(level + 1);
            }
        }
        let topo = kahn(&direct)?;
        let mut closure: Vec<Vec<(usize, usize)>> = vec![vec![]; atoms.len()];
        let mut dependents = vec![vec![]; atoms.len()];
        let mut ranks = vec![0usize; atoms.len()];
        let mut touched = Vec::new();
        for &i in &topo {
            // Merge the already computed ancestors, retaining the strongest
            // requirement along every path, even across persistent atoms.
            for (&dep, &minimum) in &direct[i] {
                for (d, r) in std::iter::once((dep, minimum)).chain(closure[dep].iter().copied()) {
                    if ranks[d] == 0 {
                        touched.push(d);
                    }
                    ranks[d] = ranks[d].max(r);
                }
            }
            touched.sort_unstable();
            for d in touched.drain(..) {
                closure[i].push((d, std::mem::take(&mut ranks[d])));
                dependents[d].push(i);
            }
        }
        Ok(Self {
            atoms,
            ids,
            tags,
            weights,
            topo,
            closure,
            dependents,
        })
    }

    pub fn atoms(&self) -> &[ContextAtom] {
        &self.atoms
    }

    pub fn transitive_closure(
        &self,
        atom_id: &str,
        target_lod: usize,
        current_lods: &BTreeMap<String, usize>,
    ) -> Result<BTreeMap<String, usize>, String> {
        let &i = self
            .ids
            .get(atom_id)
            .ok_or_else(|| format!("unknown atom {atom_id}"))?;
        if target_lod >= self.atoms[i].lods.len() {
            return Err(format!("invalid LOD {target_lod} of {atom_id}"));
        }
        if current_lods.get(atom_id).is_some_and(|&l| l >= target_lod) {
            return Ok(BTreeMap::new());
        }
        let mut result = BTreeMap::new();
        for (d, r) in self.bundle(i, target_lod + 1) {
            let name = &self.atoms[d].atom_id;
            if current_lods.get(name).is_none_or(|&l| l < r - 1) {
                result.insert(name.clone(), r - 1);
            }
        }
        Ok(result)
    }

    pub fn evaluate_objective(
        &self,
        active_lods: &BTreeMap<String, usize>,
        reflex_scores: &BTreeMap<String, f64>,
    ) -> Result<f64, String> {
        for (name, &level) in active_lods {
            if self
                .ids
                .get(name)
                .is_some_and(|&i| level >= self.atoms[i].lods.len())
            {
                return Err(format!("invalid LOD {level} of {name}"));
            }
        }
        Ok(Problem::new(self, 0, reflex_scores, active_lods)?
            .base
            .value)
    }

    pub fn pack(
        &self,
        budget_tokens: usize,
        scores: &BTreeMap<String, f64>,
        satisfied: &BTreeMap<String, usize>,
        solver: Solver,
    ) -> Result<PackingPlan, String> {
        let problem = Problem::new(self, budget_tokens, scores, satisfied)?;
        let (heuristic, counts) = celf::pack(&problem);
        let (selected, diagnostics) = exact::refine(&problem, heuristic, solver);
        let mut slices = Vec::new();
        for &i in &self.topo {
            let rank = selected.ranks[i];
            if rank <= problem.base.ranks[i] {
                continue;
            }
            let s = &self.atoms[i].lods[rank - 1];
            slices.push(PackedSlice {
                atom_id: self.atoms[i].atom_id.clone(),
                level: s.level,
                tokens: s.tokens,
                content: s.content.clone(),
                pulled_as_prerequisite: !selected.targets[i],
            });
        }
        debug_assert_eq!(
            slices.iter().map(|s| s.tokens).sum::<usize>(),
            selected.used
        );
        debug_assert!(selected.used <= budget_tokens);
        // Summation order changes rounding near f64::MAX. Checking the
        // precomputed ceiling alone cannot guarantee finite selected values.
        if !selected.value.is_finite()
            || !diagnostics.celf_objective.is_finite()
            || diagnostics.exact_objective.is_some_and(|v| !v.is_finite())
            || diagnostics.optimality_gap.is_some_and(|v| !v.is_finite())
        {
            return Err("packing objective overflow".into());
        }
        Ok(PackingPlan {
            slices,
            total_tokens: selected.used,
            budget_tokens,
            objective_value: selected.value,
            heap_pops: counts.heap_pops,
            recomputations: counts.recomputations,
            diagnostics,
        })
    }

    fn bundle(&self, i: usize, rank: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        std::iter::once((i, rank)).chain(self.closure[i].iter().copied())
    }

    fn scale(&self, i: usize, rank: usize) -> f64 {
        rank.checked_sub(1)
            .map_or(0.0, |level| self.atoms[i].lods[level].scale)
    }
}

/// Names are already in lexical order, so the smallest ready index is
/// the same tie-breaker as the Python heap, independent of input order.
fn kahn(direct: &[BTreeMap<usize, usize>]) -> Result<Vec<usize>, String> {
    let mut indegree = Vec::with_capacity(direct.len());
    let mut children = vec![vec![]; direct.len()];
    let mut ready = BinaryHeap::new();
    for (i, deps) in direct.iter().enumerate() {
        indegree.push(deps.len());
        if deps.is_empty() {
            ready.push(Reverse(i));
        }
        for &dep in deps.keys() {
            children[dep].push(i);
        }
    }
    let mut order = Vec::with_capacity(direct.len());
    while let Some(Reverse(i)) = ready.pop() {
        order.push(i);
        for &j in &children[i] {
            indegree[j] -= 1;
            if indegree[j] == 0 {
                ready.push(Reverse(j));
            }
        }
    }
    if order.len() != direct.len() {
        return Err("dependency cycle in MipmapDAG".into());
    }
    Ok(order)
}

#[derive(Clone)]
struct Selection {
    ranks: Vec<usize>,
    coverage: Vec<f64>,
    targets: Vec<bool>,
    value: f64,
    used: usize,
}

struct Problem<'a> {
    dag: &'a MipmapDAG,
    budget: usize,
    base: Selection,
    relevance: Vec<f64>,
}

impl<'a> Problem<'a> {
    fn new(
        dag: &'a MipmapDAG,
        budget: usize,
        scores: &BTreeMap<String, f64>,
        satisfied: &BTreeMap<String, usize>,
    ) -> Result<Self, String> {
        let mut base = Selection {
            ranks: vec![0; dag.atoms.len()],
            coverage: vec![0.0; dag.weights.len()],
            targets: vec![false; dag.atoms.len()],
            value: 0.0,
            used: 0,
        };
        let mut relevance = Vec::with_capacity(dag.atoms.len());
        let mut maximum: f64 = dag.weights.iter().sum();
        for (i, atom) in dag.atoms.iter().enumerate() {
            let score = scores.get(&atom.atom_id).copied().unwrap_or_default();
            if !score.is_finite() || score < 0.0 {
                return Err(format!("invalid reflex score on {}", atom.atom_id));
            }
            let rel = atom.base_prior + score;
            maximum += rel;
            relevance.push(rel);
            if let Some(&level) = satisfied
                .get(&atom.atom_id)
                .filter(|&&l| l < atom.lods.len())
            {
                base.ranks[i] = level + 1;
                let scale = atom.lods[level].scale;
                base.value += rel * scale;
                for &t in &dag.tags[i] {
                    base.coverage[t] = base.coverage[t].max(scale);
                }
            }
        }
        if !maximum.is_finite() {
            return Err("objective overflows a finite number".into());
        }
        for (weight, coverage) in dag.weights.iter().zip(&base.coverage) {
            base.value += weight * coverage;
        }
        if !base.value.is_finite() {
            return Err("base objective overflow".into());
        }
        Ok(Self {
            dag,
            budget,
            base,
            relevance,
        })
    }
}
