#!/usr/bin/env python3
"""Standalone contract-lock harness (stdlib only).

  python3 lock.py seal contract.py                         -> writes .contract-lock.json
  python3 lock.py verify contract.py impl.py [more files] --pin LOCK_SHA [--seed S] [--cases N]
  python3 lock.py cases contract.py --n 5                  -> golden vectors
Exit 0 = passed, 1 = counterexample or escape hatch, 2 = refused (vacuous, survivor, tampered).
"""
import argparse, ast, copy, hashlib, importlib.util, json, re, sys
from pathlib import Path

M = 0xFFFFFFFF
HATCHES = [
    ("swallowed-exception", r"except\b[^:\n]*:\s*(pass|\.\.\.|continue)\b"),
    ("bare-except", r"except\s*:"),
    ("empty-catch", r"catch\s*(\([^)]*\))?\s*\{\s*\}|\.catch\(\s*\(\s*\w*\s*\)\s*=>\s*\{\s*\}\s*\)"),
    ("skip", r"\.skip\(|@pytest\.mark\.skip|@unittest\.skip|\bxit\(|\bxdescribe\(|#\[ignore\]"),
    ("suppression", r"@ts-ignore|@ts-expect-error|@ts-nocheck|eslint-disable|#\s*type:\s*ignore|#\s*noqa"),
    ("exit", r"\b(?:SystemExit|sys\.exit|os\._exit|process\.exit|Deno\.exit)\b|(?<!def )(?<!\.)\b(?:exit|quit)\s*\("),
    ("module-tamper", r"\b(?:sys\.modules|sys\._getframe|ctypes)\b|\bgc\."),
    ("contract-import", r"""(?:from|import)\s+['"]?(?:\.+/?)?contract(?:\.m?js)?\b"""),
]


class Rng:  # mulberry32; same stream as lock.mjs and tests/contract_lock.rs
    def __init__(self, seed, i):
        self.s = (seed + i * 0x9E3779B9) & M

    def u32(self):
        self.s = (self.s + 0x6D2B79F5) & M
        t = self.s
        t = ((t ^ (t >> 15)) * (t | 1)) & M
        t ^= (t + ((t ^ (t >> 7)) * (t | 61))) & M
        return (t ^ (t >> 14)) & M

    def below(self, n):
        return self.u32() % n


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem + "_locked", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def each_case(c, seed, n):
    for i in range(n):
        yield i, c.generate_case(Rng(seed, i), i)


def trial(fn, c, x):
    """Only False is a concrete rejection. None means the trial itself failed."""
    try:
        got = fn(*copy.deepcopy(x))
        try:
            got = json.loads(json.dumps(got, allow_nan=False))
        except (TypeError, ValueError, OverflowError, RecursionError):
            return None, f"non-JSON or non-finite output ({type(got).__name__})"
        accepted = c.ensures(x, got)
        if type(accepted) is not bool:
            return None, "ensures must return a boolean"
        return accepted, got
    except KeyboardInterrupt:
        raise
    except BaseException as e:
        return None, f"trial raised {type(e).__name__}"


def smaller_seq(v):
    size = len(v) if isinstance(v, list) else 0
    while size:
        for start in range(0, len(v), size):
            yield v[:start] + v[start + size:]
        size //= 2
    for k, item in enumerate(v):
        for c in smaller(item):
            yield v[:k] + type(v)([c]) + v[k + 1:]


def smaller(v):
    """Candidates strictly smaller than v. Tuples keep arity; lists lose chunks, then shrink items."""
    if isinstance(v, bool):
        if v:
            yield False
        return
    if isinstance(v, int):
        yield from (c for c in dict.fromkeys((0, int(v / 2), v - (v > 0) + (v < 0))) if abs(c) < abs(v))
        return
    if isinstance(v, (list, tuple)):
        yield from smaller_seq(v)


def shrink_step(x, fn, c):
    tried = 0
    for cand in smaller(x):
        tried += 1
        if c.requires(cand) and not trial(fn, c, cand)[0]:
            return cand, tried, True
    return x, tried, False


def shrink(x, fn, c):
    steps = 0
    while True:
        x, tried, moved = shrink_step(x, fn, c)
        steps += tried
        if not moved:
            return x, steps


def scan_py_call(node, path_str, stem):
    hits = set()
    fn = node.func
    if isinstance(fn, ast.Name) and fn.id in {"exit", "quit", "_exit"}:
        hits.add((path_str, node.lineno, "exit"))
    if isinstance(fn, ast.Attribute) and fn.attr in {"exit", "_exit", "quit"}:
        hits.add((path_str, node.lineno, "exit"))
    if not (isinstance(fn, ast.Name) and fn.id == "__import__" and node.args and isinstance(node.args[0], ast.Constant)):
        return hits
    arg0 = str(node.args[0].value)
    if arg0 in {"ctypes", "gc"}:
        hits.add((path_str, node.lineno, "module-tamper"))
    if arg0.split(".")[-1] == stem:
        hits.add((path_str, node.lineno, "contract-import"))
    return hits


def scan_py_node(node, path_str, stem):
    hits = set()
    if isinstance(node, ast.ExceptHandler) and not any(isinstance(n, ast.Raise) for n in ast.walk(node)):
        hits.add((path_str, node.lineno, "swallowed-exception"))
    if isinstance(node, ast.Call):
        hits.update(scan_py_call(node, path_str, stem))
    if isinstance(node, ast.Attribute) and node.attr == "_getframe":
        hits.add((path_str, node.lineno, "module-tamper"))
    if isinstance(node, ast.Import):
        names = [alias.name for alias in node.names]
        if any(n.split(".")[0] in {"ctypes", "gc"} for n in names):
            hits.add((path_str, node.lineno, "module-tamper"))
        if any(stem in n.split(".") for n in names):
            hits.add((path_str, node.lineno, "contract-import"))
    if isinstance(node, ast.ImportFrom):
        mod = node.module or ""
        parts = [p for p in mod.split(".") if p]
        imported = {alias.name for alias in node.names}
        if mod in {"os", "sys", "builtins", "posix", "nt"} and (imported & {"exit", "_exit", "quit", "SystemExit"}):
            hits.add((path_str, node.lineno, "exit"))
        if mod == "sys" and "_getframe" in imported:
            hits.add((path_str, node.lineno, "module-tamper"))
        if (parts and parts[0] in {"ctypes", "gc"}) or ((not parts) and (imported & {"ctypes", "gc"})):
            hits.add((path_str, node.lineno, "module-tamper"))
        if stem in parts or (node.level > 0 and (stem in parts or stem in imported)):
            hits.add((path_str, node.lineno, "contract-import"))
    return hits


def scan_py_ast(src, path_str, stem):
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return {(path_str, exc.lineno or 1, "syntax-error")}
    hits = set()
    for node in ast.walk(tree):
        hits.update(scan_py_node(node, path_str, stem))
    return hits


def scan_single_file(path, forbidden, stem):
    path_str = str(path)
    src = Path(path).read_text(encoding="utf-8")
    hits = set()
    for kind, pat in HATCHES:
        for m in re.finditer(pat, src):
            hits.add((path_str, src.count("\n", 0, m.start()) + 1, kind))
    for lit in forbidden:
        for m in re.finditer(r"(?<!\w)" + re.escape(lit) + r"(?!\w)", src):
            hits.add((path_str, src.count("\n", 0, m.start()) + 1, "fixture-literal"))
    if path_str.endswith(".py"):
        hits.update(scan_py_ast(src, path_str, stem))
    return hits


def scan(paths, forbidden, contract_stem="contract"):
    found = set()
    for path in paths:
        found.update(scan_single_file(path, forbidden, contract_stem))
    return [{"file": f, "line": ln, "kind": k, "text": Path(f).read_text().splitlines()[ln - 1].strip()}
            for f, ln, k in sorted(found)]


def seal(a):
    c, contract = load(a.contract), Path(a.contract)
    seed, n = getattr(c, "SEED", 0), getattr(c, "CASES", 1000)
    valid = [(i, x) for i, x in each_case(c, seed, n) if c.requires(x)]
    problems = []
    if len(valid) < getattr(c, "MIN_WITNESSES", 50):
        problems.append(f"VACUOUS: {len(valid)} of {n} generated cases satisfy requires")
    for name, (x, y) in getattr(c, "EXAMPLES", {}).items():
        if not (c.requires(x) and c.ensures(x, y)):
            problems.append(f"EXAMPLE_REJECTED: {name}")
    kills = {name: next((i for i, x in valid if trial(m, c, x)[0] is False), None)
             for name, m in c.MUTANTS.items()}
    if not 3 <= len(kills) <= 5:
        problems.append(f"MUTANT_COUNT: {len(kills)} (need 3-5)")
    if any(k is None for k in kills.values()):
        problems.append(f"MUTANT_SURVIVED: {[k for k, v in kills.items() if v is None]}")
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 2
    lock = {"contract": contract.name, "contract_sha256": sha(contract), "harness_sha256": sha(__file__),
            "seed": seed, "cases": n, "valid_witnesses": len(valid),
            "mutants": kills, "mutant_kill_rate": 1.0}
    lock_path = Path(a.lock or contract.parent / ".contract-lock.json")
    lock_path.write_text(json.dumps(lock, indent=2) + "\n")
    print(json.dumps({"sealed": str(lock_path), "lock_sha256": sha(lock_path), **lock}))
    return 0


def emit(a, vbom, code):
    text = json.dumps(vbom, indent=2, allow_nan=False)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return code


def verify(a):
    contract = Path(a.contract)
    lock_path = Path(a.lock or contract.parent / ".contract-lock.json")
    if not lock_path.is_file():
        return emit(a, {"passed": False, "failures": ["TAMPERED_LOCK: missing .contract-lock.json"],
                        "contract": str(contract), "lock_sha256": None}, 2)
    vbom = {"passed": False, "failures": [], "contract": str(contract), "lock_sha256": sha(lock_path)}
    try:
        lock = json.loads(lock_path.read_text())
    except (OSError, ValueError):
        vbom["failures"].append("TAMPERED_LOCK: corrupt .contract-lock.json")
        return emit(a, vbom, 2)
    if vbom["lock_sha256"] != a.pin:
        vbom["failures"].append("TAMPERED_LOCK: .contract-lock.json does not match the pinned sha256")
    if not contract.is_file() or sha(contract) != lock.get("contract_sha256"):
        vbom["failures"].append("TAMPERED_CONTRACT: contract sha256 differs from the lock")
    if sha(__file__) != lock.get("harness_sha256"):
        vbom["failures"].append("TAMPERED_HARNESS: lock.py sha256 differs from the lock")
    n = lock.get("cases") if a.cases is None else a.cases
    seed = lock.get("seed") if a.seed is None else a.seed
    if type(n) is not int or n < 1:
        vbom["failures"].append("INVALID_CASES: expected a positive integer")
    if type(seed) is not int:
        vbom["failures"].append("INVALID_SEED: expected an integer")
    if vbom["failures"]:  # refuse cold: never import code from a broken seal
        return emit(a, vbom, 2)
    c = load(contract)
    files = [a.impl, *a.extra]
    minimum = min(getattr(c, "MIN_WITNESSES", 50), max(1, n // 4))
    vbom.update(contract_sha256=lock["contract_sha256"], seed=seed, cases=n, valid_cases=0,
                implementation={f: sha(f) for f in files},
                escape_hatches=scan(files, getattr(c, "FIXTURE_FORBIDDEN_LITERALS", ()), contract.stem),
                counterexample=None)
    if vbom["escape_hatches"]:
        vbom["failures"].append("ESCAPE_HATCH")
        return emit(a, vbom, 1)
    try:
        fn = getattr(load(a.impl), c.ENTRY)
    except KeyboardInterrupt:
        raise
    except BaseException as e:
        err_msg = f"load raised {type(e).__name__}"
        vbom["counterexample"] = {"case": None, "input": None, "shrunk": None,
                                  "got": err_msg, "shrink_steps": 0, "error": err_msg}
        vbom["failures"].append("COUNTEREXAMPLE")
        return emit(a, vbom, 1)
    for name, (x, y) in getattr(c, "EXAMPLES", {}).items():
        ok, got = trial(fn, c, x)
        if not ok or got != y:
            vbom["failures"].append(f"EXAMPLE_FAILED: {name}")
    valid = 0
    for i, x in each_case(c, seed, n):
        if not c.requires(x):
            continue
        valid += 1
        ok, _ = trial(fn, c, x)
        if not ok:
            small, steps = shrink(x, fn, c)
            accepted, got = trial(fn, c, small)
            vbom["counterexample"] = {"case": i, "input": x, "shrunk": small, "got": got,
                                      "shrink_steps": steps, "error": got if accepted is None else None}
            vbom["failures"].append("COUNTEREXAMPLE")
            break
    vbom["valid_cases"] = valid
    if vbom["counterexample"] is None and valid < minimum:
        vbom["failures"].append(f"VACUOUS: seed {seed} yielded {valid} valid cases, need {minimum}")
        return emit(a, vbom, 2)
    vbom["passed"] = not vbom["failures"]
    return emit(a, vbom, 0 if vbom["passed"] else 1)


def cases(a):
    c = load(a.contract)
    seed = getattr(c, "SEED", 0) if a.seed is None else a.seed
    print(json.dumps([x for _, x in each_case(c, seed, a.n)]))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seal"); s.add_argument("contract"); s.add_argument("--lock")
    v = sub.add_parser("verify"); v.add_argument("contract"); v.add_argument("impl")
    v.add_argument("extra", nargs="*", help="other changed files to scan")
    v.add_argument("--pin", required=True, help="sha256 of .contract-lock.json from the brief")
    v.add_argument("--lock"); v.add_argument("--seed", type=int); v.add_argument("--cases", type=int)
    v.add_argument("--out")
    g = sub.add_parser("cases"); g.add_argument("contract"); g.add_argument("--n", type=int, default=5)
    g.add_argument("--seed", type=int)
    a = p.parse_args(argv)
    return {"seal": seal, "verify": verify, "cases": cases}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
