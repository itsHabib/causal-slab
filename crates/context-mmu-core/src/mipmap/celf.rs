//! Cost-effective lazy forward selection (CELF) with closure-aware refresh.

use super::{Problem, Selection};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Default)]
pub(super) struct Counts {
    pub(super) heap_pops: usize,
    pub(super) recomputations: usize,
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    gain: f64,
    cost: usize,
    atom: usize,
    rank: usize,
    step: usize,
    epoch: usize,
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        let density = |c: &Self| c.gain / c.cost as f64;
        let tie = |c: &Self| (c.atom, c.rank, c.step, c.epoch);
        density(self)
            .total_cmp(&density(other))
            .then_with(|| self.gain.total_cmp(&other.gain))
            .then_with(|| tie(other).cmp(&tie(self)))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Candidate {}

struct Pass<'a, 'd> {
    p: &'a Problem<'d>,
    counts: &'a mut Counts,
    heap: BinaryHeap<Candidate>,
    epochs: Vec<Vec<usize>>,
    step: usize,
    // Reused across evaluations. Only touched tags need to be reset.
    tag_delta: Vec<f64>,
    touched: Vec<usize>,
}

impl<'a, 'd> Pass<'a, 'd> {
    fn new(p: &'a Problem<'d>, counts: &'a mut Counts) -> Self {
        let epochs = p.dag.atoms.iter().map(|a| vec![0; a.lods.len()]).collect();
        Self {
            p,
            counts,
            heap: BinaryHeap::new(),
            epochs,
            step: 0,
            tag_delta: vec![0.0; p.dag.weights.len()],
            touched: Vec::new(),
        }
    }

    fn evaluate(&mut self, s: &Selection, i: usize, rank: usize) -> Option<Candidate> {
        let mut gain = 0.0;
        let mut cost = 0u128;
        let dag = self.p.dag;
        for (d, r) in dag.bundle(i, rank) {
            let old = s.ranks[d];
            if old >= r {
                continue;
            }
            // Replacing an already persistent slice still appends a full L3
            // slice. Only another slice in this same tail can be subtracted.
            let mut tokens = dag.atoms[d].lods[r - 1].tokens;
            if old > self.p.base.ranks[d] {
                tokens -= dag.atoms[d].lods[old - 1].tokens;
            }
            cost += tokens as u128;
            let scale = dag.scale(d, r);
            gain += (scale - dag.scale(d, old)) * self.p.relevance[d];
            for &t in &dag.tags[d] {
                let delta = scale - s.coverage[t];
                if delta > self.tag_delta[t] {
                    if self.tag_delta[t] == 0.0 {
                        self.touched.push(t);
                    }
                    self.tag_delta[t] = delta;
                }
            }
        }
        // First-touch order matches the oracle's insertion-ordered tag map.
        for t in self.touched.drain(..) {
            gain += dag.weights[t] * std::mem::take(&mut self.tag_delta[t]);
        }
        if cost == 0 || cost > (self.p.budget - s.used) as u128 {
            return None;
        }
        Some(Candidate {
            gain,
            cost: cost as usize,
            atom: i,
            rank,
            step: self.step,
            epoch: 0,
        })
    }

    fn push(&mut self, s: &Selection, i: usize, rank: usize) -> Option<Candidate> {
        self.counts.recomputations += 1;
        let mut candidate = self.evaluate(s, i, rank)?;
        if candidate.gain <= 0.0 {
            return None;
        }
        let epoch = &mut self.epochs[i][rank - 1];
        *epoch += 1;
        candidate.epoch = *epoch;
        self.heap.push(candidate);
        Some(candidate)
    }

    fn apply(&self, s: &mut Selection, c: Candidate, mut upgraded: impl FnMut(usize)) {
        s.value += c.gain;
        s.used += c.cost;
        for (d, r) in self.p.dag.bundle(c.atom, c.rank) {
            if s.ranks[d] >= r {
                continue;
            }
            s.ranks[d] = r;
            let scale = self.p.dag.scale(d, r);
            for &t in &self.p.dag.tags[d] {
                s.coverage[t] = s.coverage[t].max(scale);
            }
            upgraded(d);
        }
    }

    fn fill(mut self, mut s: Selection) -> Selection {
        let dag = self.p.dag;
        let mut best_single: Option<Candidate> = None;
        for (i, atom) in dag.atoms.iter().enumerate() {
            for rank in (s.ranks[i] + 1)..=atom.lods.len() {
                let c = self.push(&s, i, rank);
                if s.used == 0 && c.is_some_and(|c| best_single.is_none_or(|b| c.gain > b.gain)) {
                    best_single = c;
                }
            }
        }

        let mut refresh = Vec::new();
        let mut marked = vec![false; dag.atoms.len()];
        while s.used < self.p.budget {
            let Some(c) = self.heap.pop() else { break };
            self.counts.heap_pops += 1;
            if self.epochs[c.atom][c.rank - 1] != c.epoch || s.ranks[c.atom] >= c.rank {
                continue;
            }
            if c.step != self.step {
                self.push(&s, c.atom, c.rank);
                continue;
            }
            s.targets[c.atom] = true;
            self.apply(&mut s, c, |d| {
                // Costs can fall after sharing a prerequisite, including for
                // higher ranks of the prerequisite itself. Old densities are
                // no longer upper bounds, so these need eager refresh.
                for i in std::iter::once(d).chain(dag.dependents[d].iter().copied()) {
                    if !marked[i] {
                        refresh.push(i);
                        marked[i] = true;
                    }
                }
            });
            self.step += 1;
            refresh.sort_unstable();
            for i in refresh.drain(..) {
                marked[i] = false;
                for rank in (s.ranks[i] + 1)..=dag.atoms[i].lods.len() {
                    self.push(&s, i, rank);
                }
            }
        }
        if let Some(c) = best_single.filter(|c| self.p.base.value + c.gain > s.value + 1e-12) {
            s = self.p.base.clone();
            s.targets[c.atom] = true;
            self.apply(&mut s, c, |_| ());
        }
        s
    }
}

pub(super) fn pack(p: &Problem<'_>) -> (Selection, Counts) {
    let mut counts = Counts::default();
    if p.budget == 0 || p.dag.atoms.is_empty() {
        return (p.base.clone(), counts);
    }
    let mut best = Pass::new(p, &mut counts).fill(p.base.clone());
    // Star-hub superbundles: pay once for the foundation, then rerun CELF.
    // A shared dependency can be valuable even when no child beats a decoy
    // if charged the entire foundation cost in isolation.
    for (i, deps) in p.dag.dependents.iter().enumerate() {
        if deps.len() < 2 || p.base.ranks[i] != 0 {
            continue;
        }
        if deps
            .iter()
            .all(|&d| p.relevance[d] == 0.0 && p.dag.tags[d].is_empty())
        {
            continue;
        }
        let mut pass = Pass::new(p, &mut counts);
        let Some(seed) = pass.evaluate(&p.base, i, 1).filter(|c| c.cost < p.budget) else {
            continue;
        };
        let mut seeded = p.base.clone();
        pass.apply(&mut seeded, seed, |_| ());
        let candidate = pass.fill(seeded);
        let useful = seed.gain > 0.0
            || candidate.targets[i]
            || deps.iter().any(|&d| candidate.ranks[d] > p.base.ranks[d]);
        if useful && candidate.value > best.value + 1e-12 {
            best = candidate;
        }
    }
    (best, counts)
}
