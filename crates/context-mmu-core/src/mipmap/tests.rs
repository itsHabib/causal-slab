use super::*;

fn slice(level: usize, tokens: usize, scale: f64) -> LODSlice {
    LODSlice {
        level,
        tokens,
        scale,
        content: format!("payload {level}"),
    }
}

fn atom(name: &str, tokens: usize, value: f64, deps: &[(&str, usize)]) -> ContextAtom {
    ContextAtom {
        atom_id: name.into(),
        lods: vec![slice(0, tokens, 1.0)],
        tags: vec![],
        base_prior: value,
        requires: deps.iter().map(|&(name, l)| (name.into(), l)).collect(),
    }
}

fn dag(atoms: Vec<ContextAtom>) -> MipmapDAG {
    MipmapDAG::new(atoms, BTreeMap::new()).unwrap()
}

fn plan(dag: &MipmapDAG, budget: usize, solver: Solver) -> PackingPlan {
    dag.pack(budget, &BTreeMap::new(), &BTreeMap::new(), solver)
        .unwrap()
}

fn chosen(plan: &PackingPlan) -> Vec<(&str, usize)> {
    plan.slices
        .iter()
        .map(|s| (s.atom_id.as_str(), s.level))
        .collect()
}

#[test]
fn rejects_duplicate_ids_cycles_invalid_references_and_nonmonotone_lods() {
    let a = atom("A", 1, 2.0, &[]);
    let b = atom("B", 1, 1.0, &[("A", 0)]);
    let mut invalid = a.clone();
    invalid.lods.push(slice(1, 1, 1.0));
    for bad in [
        vec![a.clone(), a.clone()],
        vec![b.clone()],
        vec![atom("A", 1, 1.0, &[("A", 0)])],
        vec![atom("A", 1, 1.0, &[("B", 0)]), b],
        vec![a, atom("B", 1, 1.0, &[("A", 1)])],
        vec![invalid],
        vec![atom("A", 1, f64::NAN, &[])],
        vec![atom("A", 0, 1.0, &[])],
    ] {
        assert!(MipmapDAG::new(bad, BTreeMap::new()).is_err());
    }
}

#[test]
fn iterative_chain_and_transitive_order_through_an_already_persistent_parent() {
    let mut chain = vec![atom("n0000", 1, 0.0, &[])];
    for i in 1..1500 {
        chain.push(atom(
            &format!("n{i:04}"),
            1,
            0.0,
            &[(&format!("n{:04}", i - 1), 0)],
        ));
    }
    let large = dag(chain);
    assert_eq!(
        large
            .transitive_closure("n1499", 0, &BTreeMap::new())
            .unwrap()
            .len(),
        1500
    );

    let g = dag(vec![
        atom("A", 5, 5.0, &[("B", 0)]),
        atom("B", 5, 1.0, &[("C", 0)]),
        atom("C", 5, 1.0, &[]),
    ]);
    for solver in [Solver::Celf, Solver::Exact] {
        let p = g
            .pack(
                20,
                &BTreeMap::new(),
                &BTreeMap::from([("B".into(), 0)]),
                solver,
            )
            .unwrap();
        assert_eq!(chosen(&p), [("C", 0), ("A", 0)]);
        assert!(p.slices[0].pulled_as_prerequisite);
        assert_eq!((p.heap_pops, p.recomputations), (3, 3));
        assert_eq!(p.objective_value, 7.0);
    }
}

#[test]
fn combines_duplicate_and_diamond_edges_at_the_strongest_rank() {
    let mut base = atom("Z", 1, 0.0, &[]);
    base.lods = vec![slice(1, 3, 1.0), slice(0, 1, 0.5)];
    let g = dag(vec![
        atom("A", 1, 10.0, &[("C", 0), ("B", 0)]),
        atom("C", 1, 0.0, &[("Z", 0)]),
        atom("B", 1, 0.0, &[("Z", 1), ("Z", 0)]),
        base,
    ]);
    assert!(plan(&g, 5, Solver::Auto).slices.is_empty());
    let p = plan(&g, 6, Solver::Auto);
    assert_eq!(chosen(&p), [("Z", 1), ("B", 0), ("C", 0), ("A", 0)]);
    assert_eq!(p.total_tokens, 6);
}

#[test]
fn persistent_upgrade_charged_in_full_and_tail_upgrade_by_delta() {
    let mut d = atom("D", 4, 10.0, &[]);
    d.lods = vec![slice(0, 4, 0.1), slice(1, 5, 1.0)];
    let g = dag(vec![
        d.clone(),
        atom("A", 1, 20.0, &[("D", 0)]),
        atom("X", 1, 3.0, &[]),
    ]);
    let p = plan(&g, 6, Solver::Celf);
    assert_eq!(chosen(&p), [("D", 1), ("A", 0)]);
    assert_eq!(p.total_tokens, 6);
    assert_eq!((p.heap_pops, p.recomputations), (2, 5));
    assert_eq!(p.objective_value, 30.0);

    let g = dag(vec![d]);
    let base = BTreeMap::from([("D".into(), 0)]);
    for solver in [Solver::Celf, Solver::Exact] {
        let under = g.pack(4, &BTreeMap::new(), &base, solver).unwrap();
        assert!(under.slices.is_empty());
        assert_eq!(under.objective_value, 1.0);
        let fits = g.pack(5, &BTreeMap::new(), &base, solver).unwrap();
        assert_eq!(fits.total_tokens, 5);
        assert_eq!(fits.objective_value, 10.0);
    }
}

#[test]
fn star_hub_beats_decoys_with_oracle_heap_counters() {
    let mut atoms = vec![atom("P", 50, 0.0, &[])];
    for i in 0..10 {
        atoms.push(atom(&format!("D{i}"), 5, 10.0, &[("P", 0)]));
    }
    for i in 0..20 {
        atoms.push(atom(&format!("E{i}"), 5, 1.0, &[]));
    }
    let p = plan(&dag(atoms), 100, Solver::Celf);
    assert_eq!((p.heap_pops, p.recomputations), (58, 89));
    assert_eq!(p.total_tokens, 100);
    assert_eq!(p.objective_value, 100.0);
    assert_eq!(p.slices[0].atom_id, "P");
    assert!(p.slices[0].pulled_as_prerequisite);
}

#[test]
fn exact_solver_reports_a_measured_gap_and_uses_the_better_plan() {
    let g = dag(vec![
        atom("X", 5, 10.0, &[]),
        atom("A", 6, 11.0, &[]),
        atom("B", 6, 11.0, &[]),
    ]);
    let h = plan(&g, 12, Solver::Celf);
    assert_eq!((h.heap_pops, h.recomputations), (4, 5));
    assert_eq!(chosen(&h), [("A", 0), ("X", 0)]);
    assert_eq!(h.objective_value, 21.0);
    assert!(h.diagnostics.optimality_gap.is_none());
    let p = plan(&g, 12, Solver::Auto);
    assert_eq!(chosen(&p), [("A", 0), ("B", 0)]);
    assert_eq!(p.diagnostics.celf_objective, 21.0);
    assert_eq!(p.diagnostics.exact_objective, Some(22.0));
    assert_eq!(p.diagnostics.optimality_gap, Some(1.0 / 22.0));
    assert!(p.diagnostics.search_nodes > 1);
}

#[test]
fn exact_reconstructs_a_better_assignment_at_the_64_atom_limit() {
    let mut atoms: Vec<_> = (0..61)
        .map(|i| atom(&format!("N{i:02}"), 1, 100.0, &[]))
        .collect();
    atoms.extend([
        atom("X", 5, 10.0, &[]),
        atom("Y", 6, 11.0, &[]),
        atom("Z", 6, 11.0, &[]),
    ]);
    let p = plan(&dag(atoms), 73, Solver::Auto);
    assert_eq!(p.diagnostics.active_atoms, 64);
    assert_eq!(p.diagnostics.celf_objective, 6121.0);
    assert_eq!(p.diagnostics.exact_objective, Some(6122.0));
    assert_eq!(p.total_tokens, 73);
    assert!(!p.slices.iter().any(|s| s.atom_id == "X"));
}

#[test]
fn exact_threshold_counts_only_active_atoms() {
    let mut atoms: Vec<_> = (0..64)
        .map(|i| atom(&format!("A{i:02}"), 1, 1.0, &[]))
        .collect();
    atoms.push(atom("irrelevant", 1, 0.0, &[]));
    atoms.push(atom("too_large", 33, 10.0, &[]));
    let exact = plan(&dag(atoms.clone()), 32, Solver::Auto);
    assert_eq!(exact.diagnostics.active_atoms, 64);
    assert_eq!(exact.diagnostics.solver, Solver::Exact);
    assert_eq!(exact.diagnostics.exact_objective, Some(32.0));
    assert_eq!(exact.diagnostics.optimality_gap, Some(0.0));
    atoms.push(atom("A64", 1, 1.0, &[]));
    let fallback = plan(&dag(atoms), 32, Solver::Auto);
    assert_eq!(fallback.diagnostics.solver, Solver::Celf);
    assert_eq!(
        fallback.diagnostics.fallback.as_deref(),
        Some("active_atom_limit")
    );
    assert!(fallback.diagnostics.optimality_gap.is_none());
    assert_eq!(fallback.total_tokens, 32);
}

#[test]
fn capacity_checks_do_not_wrap() {
    let g = dag(vec![
        atom("A", 1, 1.0, &[("B", 0)]),
        atom("B", usize::MAX, 0.0, &[]),
    ]);
    let p = plan(&g, usize::MAX, Solver::Auto);
    assert!(p.slices.is_empty());
    assert_eq!(p.diagnostics.exact_objective, Some(0.0));
}

/// Independent exhaustive oracle over absent / LOD 0 / LOD 1. Compute
/// reachability from the raw edges, deliberately avoiding DAG closure data.
fn exhaustive(
    atoms: &[ContextAtom],
    budget: usize,
    baseline: &BTreeMap<String, usize>,
    scores: &BTreeMap<String, f64>,
) -> f64 {
    let mut best = 0.0f64;
    for mut code in 0..3usize.pow(atoms.len() as u32) {
        let mut levels = baseline.clone();
        let mut cost = 0;
        let mut needed: Vec<&(String, usize)> = Vec::new();
        for atom in atoms {
            let rank = code % 3;
            code /= 3;
            if rank > 0 && levels.get(&atom.atom_id).is_none_or(|&l| l < rank - 1) {
                levels.insert(atom.atom_id.clone(), rank - 1);
                cost += atom.lods[rank - 1].tokens;
                needed.extend(&atom.requires);
            }
        }
        if cost > budget {
            continue;
        }
        let mut valid = true;
        while let Some((name, minimum)) = needed.pop() {
            if levels.get(name).is_none_or(|l| l < minimum) {
                valid = false;
                break;
            }
            let ancestor = atoms.iter().find(|a| a.atom_id == *name).unwrap();
            needed.extend(&ancestor.requires);
        }
        if !valid {
            continue;
        }
        let mut value = 0.0;
        let mut coverage = BTreeMap::new();
        for atom in atoms {
            if let Some(&level) = levels.get(&atom.atom_id) {
                let scale = atom.lods[level].scale;
                value += scale * (atom.base_prior + scores[&atom.atom_id]);
                for name in &atom.tags {
                    let tag = coverage.entry(name).or_insert(0.0f64);
                    *tag = tag.max(scale);
                }
            }
        }
        value += coverage
            .into_iter()
            .map(|(name, scale)| if name == "t0" { 2.0 * scale } else { scale })
            .sum::<f64>();
        best = best.max(value);
    }
    best
}

#[test]
fn exact_matches_exhaustive_on_shared_tags_edges_and_persistent_states() {
    let mut seed = 78u32;
    let mut below = |n: usize| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as usize % n
    };
    for _ in 0..100 {
        let mut atoms = Vec::new();
        let mut scores = BTreeMap::new();
        let mut baseline = BTreeMap::new();
        let n = 1 + below(6);
        for i in 0..n {
            let name = format!("a{}", n - i);
            let cost = 1 + below(5);
            let mut a = atom(&name, cost, below(4) as f64, &[]);
            a.lods = vec![slice(0, cost, 0.5), slice(1, cost + 1 + below(6), 1.0)];
            for j in 0..i {
                if below(4) == 0 {
                    a.requires.push((format!("a{}", n - j), below(2)));
                }
            }
            if below(3) > 0 {
                a.tags.push(format!("t{}", below(3)));
            }
            if below(4) == 0 {
                baseline.insert(name.clone(), below(2));
            }
            scores.insert(name, below(3) as f64);
            atoms.push(a);
        }
        let budget = below(24);
        let expected = exhaustive(&atoms, budget, &baseline, &scores);
        let g = MipmapDAG::new(atoms, BTreeMap::from([("t0".into(), 2.0)])).unwrap();
        let p = g.pack(budget, &scores, &baseline, Solver::Exact).unwrap();
        assert_eq!(p.diagnostics.exact_objective, Some(expected));
        assert_eq!(p.objective_value, expected);
        let mut active = baseline;
        for s in &p.slices {
            let closure = g.transitive_closure(&s.atom_id, s.level, &active).unwrap();
            assert_eq!(closure.len(), 1);
            active.insert(s.atom_id.clone(), s.level);
        }
        assert_eq!(g.evaluate_objective(&active, &scores).unwrap(), expected);
        assert!(p.total_tokens <= budget);
    }
}
