from pathlib import Path
import unittest

from context_mmu.auto_mipmap import compile_repository

ROOT = Path(__file__).resolve().parents[1]


class ProjectLinks(unittest.TestCase):
    def test_language_imports_and_error_rules(self):
        idx = compile_repository(ROOT / "examples/dispatch")
        for name, dep, error in (
            ("go/debit.go::Debit","go/model/limit.go::Limit","ERR_DEBIT"),
            ("rust/lib.rs::reserve_batch","rust/account.rs::Balance","ERR_RESERVE"),
            ("ts/preflight.ts::previewDebit","ts/account.ts::Account","ERR_PREVIEW_QUOTA"),
            ("pkg/dispatch.py::send_batch","pkg/policy.py::check_quota","ERR_EMPTY_BATCH"),
        ):
            self.assertIn(dep, idx.references[name])
            self.assertIn(name, idx.router().route(error)[0])
        self.assertEqual(idx.check_all(), len(idx.atoms)*3)

    def test_self_imports(self):
        idx = compile_repository(ROOT, paths=["context_mmu", "crates"])
        deps = idx.references["context_mmu/mmu.py::ContextMMU.step"]
        for suffix in ("PromptArena.commit_turn", "MipmapDAG.pack", "ReflexRouter.route"):
            self.assertTrue(any(d.endswith("::" + suffix) for d in deps), suffix)
        rust = idx.references["crates/context-mmu-core/src/engine.rs::ContextMMU.new"]
        self.assertIn("crates/context-mmu-core/src/arena.rs::PromptArena.new", rust)
