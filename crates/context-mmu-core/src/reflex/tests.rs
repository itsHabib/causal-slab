use super::*;

fn pattern(p: &str, whole_token: bool) -> PatternRule {
    PatternRule {
        pattern: p.to_owned(),
        atom_id: "a".to_owned(),
        weight: 1.0,
        whole_token,
    }
}

#[test]
fn dictionary_suffix_links_emit_nested_and_overlapping_matches() {
    let rules = ["he", "she", "his", "hers", "ers", "s"].map(|p| pattern(p, false));
    let dfa = AhoCorasickAutomaton::new(rules.to_vec(), false).unwrap();
    let reasons = dfa
        .scan("ushers HIS")
        .into_iter()
        .map(|h| h.reason)
        .collect::<Vec<_>>();
    assert_eq!(
        reasons,
        [
            "lex:s", "lex:she", "lex:he", "lex:hers", "lex:ers", "lex:s", "lex:his", "lex:s"
        ]
    );
}

#[test]
fn ascii_fold_preserves_unicode_boundaries() {
    let dfa = AhoCorasickAutomaton::new(
        vec![pattern("x", true), pattern("é", true), pattern("->", true)],
        false,
    )
    .unwrap();
    for blocked in ["İx", "x中", "x_2", "βÉ", "é2", "½x", "xⅣ"] {
        assert!(dfa.scan(blocked).is_empty(), "{blocked:?}");
    }
    for matches in ["İ X", "🙂é!", "x\u{05b0}", "a->b"] {
        assert_eq!(dfa.scan(matches).len(), 1, "{matches:?}");
    }
    assert!(dfa.scan("É").is_empty());
    let sensitive = AhoCorasickAutomaton::new(vec![pattern("x", true)], true).unwrap();
    assert!(sensitive.scan("X").is_empty());
}

#[test]
fn duplicate_lexical_rules_take_max_while_duplicate_intervals_add() {
    let patterns = serde_json::from_str(
        r#"[
        {"pattern":"Timeout","atom_id":"a"},
        {"pattern":"timeout","atom_id":"a","weight":3},
        {"pattern":"TIMEOUT","atom_id":"a","whole_token":false},
        {"pattern":"Timeout","atom_id":"b"}
    ]"#,
    )
    .unwrap();
    let intervals = serde_json::from_str(
        r#"[
        {"metric":"error","lo":"1/10","hi":0.1,"atom_id":"a","weight":1.5},
        {"metric":"error","lo":"0.10","hi":0.1,"atom_id":"a","weight":2}
    ]"#,
    )
    .unwrap();
    let router = ReflexRouter::new(patterns, intervals, false).unwrap();
    let metrics = BTreeMap::from([("error".into(), "0.1".parse().unwrap())]);
    let (scores, reasons) = router.route("timeout. TIMEOUT.", &metrics).unwrap();
    assert_eq!(scores["a"], 7.5);
    assert_eq!(scores["b"], 1.0);
    assert_eq!(
        reasons["a"],
        [
            "lex:timeout",
            "lex:TIMEOUT",
            "metric:error[1/10,0.1]",
            "metric:error[1/10,0.1]"
        ]
    );
}

#[test]
fn augmented_tree_matches_direct_scan_for_ties_and_wide_intervals() {
    let mut rules = Vec::new();
    for i in 0..80 {
        let lo = (i * 37 % 25) - 20;
        rules.push(IntervalRule {
            metric: format!("m{}", i % 2),
            lo: lo.into(),
            hi: (lo + (i * 17 % 20)).into(),
            atom_id: format!("atom{i}"),
            weight: 1.25,
        });
    }
    let tree = NumericIntervalIndex::new(rules.clone()).unwrap();
    rules.sort_by(|a, b| (&a.metric, &a.lo, &a.hi).cmp(&(&b.metric, &b.lo, &b.hi)));
    for value in -30..30 {
        let probes: BTreeMap<_, Numeric> = BTreeMap::from([
            ("m0".to_owned(), value.into()),
            ("m1".to_owned(), (-value).into()),
        ]);
        let got = tree
            .query(&probes)
            .into_iter()
            .map(|hit| hit.atom_id)
            .collect::<Vec<_>>();
        let expected = rules
            .iter()
            .filter(|r| {
                let v = &probes[&r.metric];
                &r.lo <= v && v <= &r.hi
            })
            .map(|r| r.atom_id.clone())
            .collect::<Vec<_>>();
        assert_eq!(got, expected, "value {value}");
    }
}

#[test]
fn neighboring_large_integers_and_decimal_floats_stay_distinct() {
    let rules = serde_json::from_str(
        r#"[
        {"metric":"n","lo":9007199254740992,"hi":9007199254740992,"atom_id":"integer"},
        {"metric":"n","lo":9007199254740993,"hi":"+Infinity","atom_id":"next"},
        {"metric":"x","lo":"0.1","hi":"0.1","atom_id":"decimal"},
        {"metric":"x","lo":0.1,"hi":0.1,"atom_id":"float"}
    ]"#,
    )
    .unwrap();
    let router = ReflexRouter::new(vec![], rules, false).unwrap();
    let metrics = serde_json::from_str(r#"{"n":9007199254740993,"x":"1/10"}"#).unwrap();
    let (scores, _) = router.route("", &metrics).unwrap();
    assert_eq!(
        scores,
        BTreeMap::from([("next".into(), 1.0), ("decimal".into(), 1.0)])
    );
    let metrics = serde_json::from_str(r#"{"n":9007199254740992,"x":0.1}"#).unwrap();
    let (scores, _) = router.route("", &metrics).unwrap();
    assert_eq!(
        scores,
        BTreeMap::from([("integer".into(), 1.0), ("float".into(), 1.0)])
    );
}

#[test]
fn empty_and_invalid_rules() {
    let empty = ReflexRouter::new(vec![], vec![], false).unwrap();
    assert_eq!(empty.automaton.state_count(), 1);
    assert!(empty.route("x", &BTreeMap::new()).unwrap().0.is_empty());
    assert!(ReflexRouter::new(vec![pattern("", true)], vec![], false).is_err());
    let mut invalid = pattern("x", false);
    invalid.weight = f64::INFINITY;
    assert!(ReflexRouter::new(vec![invalid], vec![], false).is_err());
    let rules =
        serde_json::from_str(r#"[{"metric":"seq","atom_id":"a","lo":"1/3","hi":"0.3"}]"#).unwrap();
    assert!(NumericIntervalIndex::new(rules).is_err());
}
