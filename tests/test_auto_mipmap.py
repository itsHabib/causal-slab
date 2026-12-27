from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from context_mmu import ByteTokenizer, DemoBPE, fenced
from context_mmu.auto_mipmap import compile_repository
from context_mmu.linker import components

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "dispatch"


class CompilerTests(unittest.TestCase):
    def test_real_import_alias_and_error_pulls_types_in_dependency_order(self):
        index = compile_repository(EXAMPLE, paths=["pkg", "README.md"])
        self.assertEqual(index.check_all(), len(index.atoms)*3)
        scores, _ = index.router().route("failure: ERR_EMPTY_BATCH")
        plan = index.dag().pack(1000, scores)
        self.assertEqual([s.atom_id for s in plan.slices],
                         ["pkg/types.py::Quota", "pkg/policy.py::check_quota", "pkg/dispatch.py::send_batch"])
        index.require_closed({s.atom_id:s.level for s in plan.slices})
        with self.assertRaisesRegex(ValueError, "missing"):
            index.require_closed({"pkg/dispatch.py::send_batch": 0})
        policy = index.dag().atoms["pkg/policy.py::check_quota"]
        self.assertEqual(policy.lods[0].content, "def check_quota(quota: Quota, amount: int) -> int:")
        for fragment in ("assert amount > 0", "positive request", "ERR_DISABLED", "ERR_QUOTA"):
            self.assertIn(fragment, policy.lods[1].content)
        self.assertIn("return quota.remaining - amount", policy.lods[2].content)
        self.assertNotIn("return quota.remaining - amount", policy.lods[1].content)
        self.assertIn("pkg/dispatch.py::send_batch", index.references["README.md::Empty batch"])

    def test_signature_unicode_multiline_and_exact_costs(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            signature = '@decorator("é")\nasync def coût(\n    value: dict[str, int] = {"λ": 1},\n) -> int:'
            text = signature + '\n    """Métrique."""\n    assert value\n    return value["λ"]\n'
            (root/"metric.py").write_text(text)
            (root/"unused.py").write_text('raise RuntimeError("no imports permitted")\n')
            for tokenizer in (ByteTokenizer(), DemoBPE()):
                idx = compile_repository(root, tokenizer=tokenizer)
                atom, = idx.atoms
                self.assertEqual(atom.lods[0].content, signature)
                self.assertIn(text.rstrip(), atom.lods[2].content)
                for level in atom.lods:
                    self.assertEqual(level.tokens, len(tokenizer.encode(fenced(level.content))))

    def test_scc_keeps_internal_members_and_external_requirements(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            (root/"a.py").write_text("from b import g\ndef f(): return g()\n")
            (root/"b.py").write_text("from a import f\ndef stop(): return 1\ndef g(): return stop() or f()\n")
            index = compile_repository(root)
            self.assertEqual(index.members["a.py::f"], ("a.py::f", "b.py::g"))
            self.assertEqual(index.dag().atoms["a.py::f"].requires, (("b.py::stop", 0),))
            self.assertEqual(index.check_all(), 6)
            self.assertEqual(index.manifest(), compile_repository(root).manifest())
            self.assertIn("a.py::f", index.router().route("g()")[0])

    def test_multiple_declarations_reference_typed_collaborators(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            (root/"store.py").write_text("class DB:\n    def read(self): return 1\n")
            (root/"api.py").write_text(
                "from store import DB as Source\nclass Service:\n"
                "    def __init__(self, source: Source): self.db = source\n"
                "    def get(self): return self.db.read()\n"
            )
            idx = compile_repository(root)
            self.assertIn("store.py::DB.read", idx.references["api.py::Service.get"])

    def test_reject_outside_tree_and_report_malformed_python(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            (root/"bad.py").write_text("def oops(:")
            with self.assertRaises(SyntaxError):
                compile_repository(root)
            with self.assertRaises(ValueError):
                compile_repository(root, paths=[".."])
            (root/"linked").symlink_to(root.parent)
            with self.assertRaises(ValueError):
                compile_repository(root, paths=["linked"])

    def test_deep_recursion_groups_are_iterative(self):
        edges = {str(n):(str((n+1) % 3000),) for n in range(3000)}
        self.assertEqual(len(components(edges)["0"]), 3000)

    def test_python_modules_do_not_inherit_foreign_entrypoint_conventions(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            for module in ("lib", "index", "mod"):
                (root/f"{module}.py").write_text("def validate(x):return x > 0\n")
                (root/"api.py").write_text(f'from {module} import validate\ndef dispatch(x):\n'
                                           '    if not validate(x): raise ValueError("ERR_EMPTY")\n')
                idx = compile_repository(root)
                self.assertEqual(idx.references["api.py::dispatch"], (f"{module}.py::validate",))
                packed = idx.dag().pack(9999, idx.router().route("ERR_EMPTY")[0])
                self.assertEqual([s.atom_id for s in packed.slices],
                                 [f"{module}.py::validate", "api.py::dispatch"])

    def test_python_offsets_follow_python_source_lines(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            for sep in ("\f", "\u2028", "\u0085"):
                for newline in ("\n", "\r\n"):
                    source = f'#note{sep}\ndef dispatch(x):\n    if not x: raise ValueError("ERR_EMPTY")\n'
                    source = source.replace("\n", newline)
                    (root/"api.py").write_bytes(source.encode())
                    lods = compile_repository(root).atoms[0].lods
                    self.assertEqual(lods[0].content, "def dispatch(x):")
                    self.assertIn("if not x:", lods[1].content)
                    self.assertIn(source.split(newline, 1)[1].rstrip(), lods[2].content)
