"""Compile a local tree to deterministic, prerequisite-closed retrieval inputs."""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Sequence

from .linker import DOCS, LANG, Linker, components
from .mipmap import ContextAtom, LODSlice, MipmapDAG
from .physics import fenced
from .python_source import parse_document, parse_python
from .reflex import PatternRule, ReflexRouter
from .structural import parse_source
from .tokenizer import ByteTokenizer, Tokenizer, build_tokenizer

_IGNORED = {"node_modules", "target", "build", "dist", "vendor", "venv", "__pycache__"}


def _walk(root, paths):
    todo = []
    for rel in paths or (".",):
        candidate = root / rel
        if not candidate.resolve(strict=True).is_relative_to(root):
            raise ValueError(f"path outside repository: {rel}")
        if ".." in Path(rel).parts or Path(rel).is_absolute():
            raise ValueError(f"expected repository-relative path: {rel}")
        if any((root / ancestor).is_symlink() for ancestor in [Path(rel), *Path(rel).parents]):
            raise ValueError(f"refusing source symlink: {rel}")
        todo.append(candidate)
    files = set()
    while todo:
        entry = todo.pop()
        if entry.is_symlink():
            continue
        if entry.is_dir():
            todo.extend(p for p in entry.iterdir()
                        if p.name not in _IGNORED and not p.name.startswith("."))
        elif entry.suffix in LANG and entry.is_file():
            files.add(entry.relative_to(root).as_posix())
    return sorted(files)


def parse_unit(path, text):
    suffix = Path(path).suffix
    if suffix == ".py":
        return parse_python(path, text)
    if suffix in DOCS:
        return parse_document(path, text)
    return parse_source(path, text)


def _slices(entries, tokenizer):
    def cost(text):
        return len(tokenizer.encode(fenced(text)))

    signatures, contracts, bodies = [], [], []
    for path, symbol in entries:
        location = f"{path}#L{symbol.line}"
        signatures.append(symbol.signature)
        facts = list(dict.fromkeys(symbol.facts))
        additional = [e for e in symbol.errors if not any(e in fact for fact in facts)]
        detail = "\n".join([*facts, *additional]) or f"L{symbol.line}"
        contracts.append(symbol.signature + "\n" + detail)
        bodies.append(f"{location}  {symbol.name}\n{symbol.full}")
    signature = "\n\n".join(signatures)
    summary = "\n\n".join(contracts)
    source = "\n\n".join(bodies)
    if cost(summary) <= cost(signature):
        summary += "\nDeclared in " + ", ".join(f"{p}#L{s.line}" for p, s in entries)
    if cost(source) <= cost(summary):
        # Short declarations may consist entirely of assertions. Include the
        # contract index with the source so every charged token is emitted.
        source = f"Contract\n{summary}\n\nSource\n{source}"
    return tuple(LODSlice(i, cost(text), scale, text) for i, (text, scale) in
                 enumerate(((signature, 0.4), (summary, 0.75), (source, 1.0))))


@dataclass(frozen=True)
class MipmapIndex:
    files: tuple[str, ...]
    atoms: tuple[ContextAtom, ...]
    patterns: tuple[PatternRule, ...]
    members: dict[str, tuple[str, ...]]
    references: dict[str, tuple[str, ...]]

    def dag(self):
        return MipmapDAG(self.atoms)

    def router(self):
        return ReflexRouter(self.patterns)

    def engine_fields(self):
        """Two fields accepted directly by the Rust and Python engines."""
        return {
            "atoms": [{**asdict(a), "tags": sorted(a.tags)} for a in self.atoms],
            "patterns": [asdict(p) for p in self.patterns],
        }

    def manifest(self):
        return dict(version=1, files=self.files, members=self.members,
                    references=self.references, **self.engine_fields())

    def require_closed(self, lods):
        """Check both emitted DAG edges and original declarations before SCC grouping."""
        by_id = {a.atom_id: a for a in self.atoms}
        expanded = {name for key in lods for name in self.members[key]}
        for key, level in lods.items():
            atom = by_id[key]
            if not 0 <= level < len(atom.lods):
                raise ValueError(f"invalid LOD {key}@{level}")
            for dep, minimum in atom.requires:
                if lods.get(dep, -1) < minimum:
                    raise ValueError(f"missing {dep}@{minimum} for {key}")
        for name in expanded:
            missing = set(self.references[name]) - expanded
            if missing:
                raise ValueError(f"missing original references for {name}: {sorted(missing)}")

    def check_all(self):
        """Exercise every target at every level and check original prerequisites."""
        dag = self.dag()
        count = 0
        for atom in self.atoms:
            for lod in atom.lods:
                selected = dag.transitive_closure(atom.atom_id, lod.level, {})
                if selected.get(atom.atom_id) != lod.level:
                    raise ValueError(f"closure omitted target {atom.atom_id}")
                self.require_closed(selected)
                count += 1
        return count


def compile_repository(root: str | Path, *, paths: Sequence[str] = (),
                       tokenizer: Tokenizer | None = None) -> MipmapIndex:
    """Read, never execute, local source. Dependencies are project-local static references."""
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"expected repository directory: {root}")
    tokenizer = tokenizer if tokenizer is not None else ByteTokenizer()
    files = {p: parse_unit(p, (root / p).read_bytes().decode("utf-8")) for p in _walk(root, paths)}
    return compile_units(files, tokenizer, root=root)


def compile_units(files, tokenizer, *, root=None, manifests=None):
    """Link pre-parsed units. In-memory snapshots supply their own Go manifests."""
    linker = Linker(root, files, manifests=manifests)
    edges = linker.edges()
    groups = components(edges)
    if not groups:
        raise ValueError("no source declarations or documentation sections found")
    owner = {name: key for key, members in groups.items() for name in members}
    atoms = []
    triggers = {}
    for key, members in groups.items():
        deps = {owner[d] for name in members for d in edges[name]} - {key}
        entries = [linker.nodes[name] for name in members]
        lods = _slices(entries, tokenizer)
        atoms.append(ContextAtom(key, lods, requires=tuple((dep, 0) for dep in sorted(deps))))
        for _, symbol in entries:
            for name in (symbol.name, symbol.name.split(".")[-1]):
                if name:
                    triggers[key, name] = max(3.0, triggers.get((key, name), 0.0))
            for error in symbol.errors:
                if error:
                    triggers[key, error] = 8.0
    patterns = tuple(PatternRule(pattern, key, weight)
                     for (key, pattern), weight in sorted(triggers.items()))
    return MipmapIndex(tuple(files), tuple(atoms), patterns, groups, edges)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--path", action="append", default=[], help="subtree relative to root, repeatable")
    parser.add_argument("--encoding", choices=["byte","demo","cl100k_base","o200k_base"], default="byte")
    parser.add_argument("--ranks-path")
    parser.add_argument("--output", type=Path, help="new JSON manifest file (stdout by default)")
    parser.add_argument("--check", action="store_true", help="verify every closure before writing")
    args = parser.parse_args()
    index = compile_repository(args.root, paths=args.path, tokenizer=build_tokenizer(
        dict(kind=args.encoding, ranks_path=args.ranks_path)))
    if args.check:
        index.check_all()
    serialized = json.dumps(index.manifest(), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as out:
            out.write(serialized + "\n")
    else:
        print(serialized)


if __name__ == "__main__":
    main()
