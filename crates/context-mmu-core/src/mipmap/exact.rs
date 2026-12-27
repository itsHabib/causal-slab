//! Bounded exact branch-and-bound, seeded by CELF.
//!
//! Visit feasible ranks in topological order. An atom with unsatisfied
//! ancestors cannot be upgraded later. Otherwise all eligible ranks and the
//! unchanged baseline form a complete partition of the feasible assignments.
//! The suffix knapsack drops precedence, rounds costs *down* and allows tags
//! to count multiple times. Its value can only overestimate remaining gain.

use super::{Problem, Selection, Solver, SolverDiagnostics};
use std::collections::BTreeMap;

const ACTIVE_LIMIT: usize = 64;
const NODE_LIMIT: usize = 200_000;
const CAPACITY_LIMIT: usize = 4096;
const CHOICE_LIMIT: usize = 4096;

/// Highest feasible rank of each upgrade, accounting for its cheapest
/// closure. Include zero-relevance prerequisites only if some potentially
/// useful target can actually pull them into the tail.
fn active_ranks(p: &Problem<'_>) -> Vec<(usize, usize)> {
    let mut ranks = vec![0usize; p.dag.atoms.len()];
    for (i, atom) in p.dag.atoms.iter().enumerate() {
        let baseline = p.base.ranks[i];
        if baseline == atom.lods.len() || atom.lods[baseline].tokens > p.budget {
            continue;
        }
        let needed = || {
            p.dag.closure[i]
                .iter()
                .copied()
                .filter(|&(d, r)| r > p.base.ranks[d])
        };
        let required: u128 = needed()
            .map(|(d, r)| p.dag.atoms[d].lods[r - 1].tokens as u128)
            .sum();
        if required >= p.budget as u128 {
            continue;
        }
        let rank = atom
            .lods
            .partition_point(|s| s.tokens <= p.budget - required as usize);
        if rank <= baseline {
            continue;
        }
        let scale = p.dag.scale(i, rank);
        if p.relevance[i] == 0.0 && p.dag.tags[i].iter().all(|&t| scale <= p.base.coverage[t]) {
            continue;
        }
        ranks[i] = ranks[i].max(rank);
        for (d, r) in needed() {
            ranks[d] = ranks[d].max(r);
        }
    }
    p.dag
        .topo
        .iter()
        .filter_map(|&i| (ranks[i] > 0).then_some((i, ranks[i])))
        .collect()
}

#[derive(Clone, Copy, Default)]
struct Bound {
    relevance: f64,
    value: f64,
}

struct Relaxation {
    unit: usize,
    suffix: Vec<Vec<Bound>>,
    tag_ceiling: f64,
}

impl Relaxation {
    fn new(p: &Problem<'_>, active: &[(usize, usize)]) -> Self {
        let unit = p.budget.div_ceil(CAPACITY_LIMIT).max(1);
        let width = p.budget / unit + 1;
        let mut suffix = vec![vec![Bound::default(); width]; active.len() + 1];
        let mut max_tags = p.base.coverage.clone();
        for (depth, &(i, last)) in active.iter().enumerate().rev() {
            let (rows, tail) = suffix.split_at_mut(depth + 1);
            let row = &mut rows[depth];
            row.copy_from_slice(&tail[0]);
            for &t in &p.dag.tags[i] {
                max_tags[t] = max_tags[t].max(p.dag.scale(i, last));
            }
            for rank in (p.base.ranks[i] + 1)..=last {
                let (cost, gain) = relaxed_gain(p, i, rank);
                let slots = cost / unit;
                for (cell, next) in row[slots..].iter_mut().zip(&tail[0]) {
                    cell.value = cell.value.max(gain.value + next.value);
                    cell.relevance = cell.relevance.max(gain.relevance + next.relevance);
                }
            }
        }
        let mut tag_ceiling = 0.0;
        for (t, scale) in max_tags.into_iter().enumerate() {
            tag_ceiling += (scale - p.base.coverage[t]) * p.dag.weights[t];
        }
        Self {
            unit,
            suffix,
            tag_ceiling,
        }
    }

    fn bound(&self, depth: usize, budget: usize) -> Bound {
        self.suffix[depth][budget / self.unit]
    }
}

fn relaxed_gain(p: &Problem<'_>, i: usize, rank: usize) -> (usize, Bound) {
    let lod = &p.dag.atoms[i].lods[rank - 1];
    let relevance = (lod.scale - p.dag.scale(i, p.base.ranks[i])) * p.relevance[i];
    let mut value = relevance;
    for &t in &p.dag.tags[i] {
        value += (lod.scale - p.base.coverage[t]).max(0.0) * p.dag.weights[t];
    }
    (lod.tokens, Bound { relevance, value })
}

/// At a cut in topological order, a previous choice affects future
/// feasibility only through the targets that it blocked. When no tag
/// spans the cut, two prefixes with the same blocked set also give the
/// *same marginal gains* to every continuation. Keep their Pareto frontier.
#[derive(Default)]
struct Cut {
    blocked_by_rank: Vec<u64>,
    shared_tag: bool,
    frontiers: BTreeMap<u64, Vec<(usize, f64)>>,
}

impl Cut {
    fn build(p: &Problem<'_>, active: &[(usize, usize)]) -> Vec<Self> {
        let mut cuts: Vec<Self> = active
            .iter()
            .map(|&(i, last)| Self {
                blocked_by_rank: vec![0; last - p.base.ranks[i] + 1],
                ..Self::default()
            })
            .collect();
        let mut positions = BTreeMap::new();
        let mut previous = vec![None; p.dag.weights.len()];
        for (pos, &(i, _)) in active.iter().enumerate() {
            positions.insert(i, pos);
            for &tag in &p.dag.tags[i] {
                if let Some(start) = previous[tag].replace(pos) {
                    for cut in &mut cuts[start + 1..=pos] {
                        cut.shared_tag = true;
                    }
                }
            }
            for &(prereq, minimum) in &p.dag.closure[i] {
                let needed = minimum.saturating_sub(p.base.ranks[prereq]);
                if needed > 0 {
                    let masks = &mut cuts[positions[&prereq]].blocked_by_rank;
                    for mask in &mut masks[..needed] {
                        *mask |= 1u64 << pos;
                    }
                }
            }
        }
        cuts
    }

    fn dominated(&mut self, unavailable: u64, cost: usize, value: f64) -> bool {
        if self.shared_tag {
            return false;
        }
        // Costs and values both increase strictly along the frontier.
        let points = self.frontiers.entry(unavailable).or_default();
        let after = points.partition_point(|&(c, _)| c <= cost);
        if after > 0 && points[after - 1].1 >= value {
            return true;
        }
        let start = points.partition_point(|&(c, _)| c < cost);
        let end = points.partition_point(|&(_, v)| v <= value);
        points.splice(start..end, [(cost, value)]);
        false
    }
}

struct Search<'a, 'd> {
    p: &'a Problem<'d>,
    active: &'a [(usize, usize)],
    relaxation: Relaxation,
    cuts: Vec<Cut>,
    best: Selection,
    // Each branch rolls back only the tags it raised.
    changes: Vec<(usize, f64)>,
    nodes: usize,
    limit: usize,
}

impl Search<'_, '_> {
    fn visit(&mut self, depth: usize, s: &mut Selection, relevance: f64, blocked: u64) -> bool {
        if self.nodes == self.limit {
            return false;
        }
        self.nodes += 1;
        if s.value > self.best.value {
            self.best.clone_from(s);
        }
        if depth == self.active.len() || s.used == self.p.budget {
            return true;
        }

        let remaining = self.p.budget - s.used;
        let bound = self.relaxation.bound(depth, remaining);
        // Also bound tags by their union over *all* candidates. This is
        // tighter than adding marginal values when many atoms share tags.
        let all_tags =
            self.p.base.value + relevance + bound.relevance + self.relaxation.tag_ceiling;
        if (s.value + bound.value).min(all_tags) <= self.best.value {
            return true;
        }

        let (i, last) = self.active[depth];
        let dag = self.p.dag;
        if self.cuts[depth].dominated(blocked >> depth, s.used, s.value) {
            return true;
        }
        let omitted = blocked | self.cuts[depth].blocked_by_rank[0];
        if blocked & (1u64 << depth) != 0 {
            return self.visit(depth + 1, s, relevance, omitted);
        }
        let baseline = self.p.base.ranks[i];
        // Follow the relaxed optimum first. For independent, disjoint
        // atoms at unit granularity this reconstructs a DP optimum directly.
        let mut preferred = baseline;
        let mut highest = self.relaxation.bound(depth + 1, remaining).value;
        for r in (baseline + 1)..=last {
            let (cost, gain) = relaxed_gain(self.p, i, r);
            if cost > remaining {
                break;
            }
            let tail = self.relaxation.bound(depth + 1, remaining - cost);
            if gain.value + tail.value > highest {
                highest = gain.value + tail.value;
                preferred = r;
            }
        }
        let choices =
            std::iter::once(preferred).chain((baseline..=last).filter(|&r| r != preferred));
        for rank in choices {
            if rank == baseline {
                if !self.visit(depth + 1, s, relevance, omitted) {
                    return false;
                }
                continue;
            }
            let slice = &dag.atoms[i].lods[rank - 1];
            if slice.tokens > remaining {
                continue;
            }
            let saved = (s.value, self.changes.len());
            let gain = (slice.scale - dag.scale(i, baseline)) * self.p.relevance[i];
            s.ranks[i] = rank;
            s.targets[i] = true;
            s.used += slice.tokens;
            s.value += gain;
            for &t in &dag.tags[i] {
                if slice.scale > s.coverage[t] {
                    self.changes.push((t, s.coverage[t]));
                    s.value += (slice.scale - s.coverage[t]) * dag.weights[t];
                    s.coverage[t] = slice.scale;
                }
            }
            let next = blocked | self.cuts[depth].blocked_by_rank[rank - baseline];
            if !self.visit(depth + 1, s, relevance + gain, next) {
                return false;
            }
            for (t, old) in self.changes.drain(saved.1..) {
                s.coverage[t] = old;
            }
            s.value = saved.0;
            s.used -= slice.tokens;
            s.ranks[i] = baseline;
            s.targets[i] = false;
        }
        true
    }
}

pub(super) fn refine(
    p: &Problem<'_>,
    heuristic: Selection,
    solver: Solver,
) -> (Selection, SolverDiagnostics) {
    refine_bounded(p, heuristic, solver, NODE_LIMIT)
}

fn refine_bounded(
    p: &Problem<'_>,
    heuristic: Selection,
    solver: Solver,
    limit: usize,
) -> (Selection, SolverDiagnostics) {
    let active = active_ranks(p);
    let mut diagnostics = SolverDiagnostics {
        solver: Solver::Celf,
        active_atoms: active.len(),
        celf_objective: heuristic.value,
        exact_objective: None,
        optimality_gap: None,
        search_nodes: 0,
        fallback: None,
    };
    if solver == Solver::Celf {
        return (heuristic, diagnostics);
    }
    if active.len() > ACTIVE_LIMIT {
        diagnostics.fallback = Some("active_atom_limit".into());
        return (heuristic, diagnostics);
    }
    if active
        .iter()
        .map(|&(i, last)| last - p.base.ranks[i])
        .sum::<usize>()
        > CHOICE_LIMIT
    {
        diagnostics.fallback = Some("choice_limit".into());
        return (heuristic, diagnostics);
    }
    let mut search = Search {
        p,
        active: &active,
        relaxation: Relaxation::new(p, &active),
        cuts: Cut::build(p, &active),
        best: heuristic.clone(),
        changes: Vec::new(),
        nodes: 0,
        limit,
    };
    let complete = search.visit(0, &mut p.base.clone(), 0.0, 0);
    diagnostics.search_nodes = search.nodes;
    if !complete {
        diagnostics.fallback = Some("search_node_limit".into());
        return (heuristic, diagnostics);
    }
    let mut best = search.best;
    if best.value > heuristic.value {
        // In an exact assignment a selected rank at a binding prerequisite
        // minimum is already required even without its own utility.
        for &(i, _) in &active {
            if best.ranks[i] <= p.base.ranks[i] {
                continue;
            }
            for &(d, minimum) in &p.dag.closure[i] {
                if best.ranks[d] == minimum {
                    best.targets[d] = false;
                }
            }
        }
    }
    diagnostics.solver = Solver::Exact;
    diagnostics.exact_objective = Some(best.value);
    diagnostics.optimality_gap = Some(if best.value == 0.0 {
        0.0
    } else {
        (best.value - heuristic.value) / best.value
    });
    (best, diagnostics)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mipmap::{MipmapDAG, celf};
    use std::collections::BTreeMap;

    #[test]
    fn prune_only_equivalent_suffixes_at_tag_independent_cuts() {
        let mut cut = Cut::default();
        assert!(!cut.dominated(0, 8, 5.0));
        assert!(!cut.dominated(0, 4, 3.0));
        assert!(!cut.dominated(0, 6, 6.0));
        assert!(cut.dominated(0, 8, 5.0));
        assert!(cut.dominated(0, 6, 6.0));
        assert!(!cut.dominated(1 << 63, 7, 5.0));
        cut.shared_tag = true;
        assert!(!cut.dominated(0, 8, 5.0));
    }

    #[test]
    fn unfinished_search_returns_the_original_plan_without_a_gap_claim() {
        let dag = MipmapDAG::new(vec![], BTreeMap::new()).unwrap();
        let p = Problem::new(&dag, 20, &BTreeMap::new(), &BTreeMap::new()).unwrap();
        let (heuristic, _) = celf::pack(&p);
        let (_, report) = refine_bounded(&p, heuristic, Solver::Exact, 0);
        assert_eq!(report.fallback.as_deref(), Some("search_node_limit"));
        assert!(report.exact_objective.is_none() && report.optimality_gap.is_none());
    }
}
