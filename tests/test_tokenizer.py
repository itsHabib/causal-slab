"""Offline tokenizer tests. scripts/verify_bpe.py additionally tests real ranks."""
from pathlib import Path
import tempfile
import unittest

from context_mmu.tokenizer import build_tokenizer


class TokenizerTests(unittest.TestCase):
    def test_byte_mode_preserves_utf8_without_normalizing(self):
        tokenizer = build_tokenizer()
        for text in ("", "é", "e\u0301", "👋", "hi\0bye"):
            self.assertEqual(tokenizer.encode(text), list(text.encode("utf-8")))
        self.assertNotEqual(tokenizer.encode("é"), tokenizer.encode("e\u0301"))
        with self.assertRaises(UnicodeEncodeError):
            tokenizer.encode("\ud800")

    def test_demo_uses_ranked_pairs_across_boundaries(self):
        tokenizer = build_tokenizer({"kind": "demo"})
        self.assertEqual(tokenizer.encode("hello"), [259])
        self.assertEqual(tokenizer.encode(" world"), [264])
        for left, right, rank in (
            ("hello", " world", 265), ("work", "bench", 273), ("pre", "fix", 280),
            ("con", "text", 286), ("token", "ization", 301), ("a", "b", 302),
        ):
            self.assertEqual(tokenizer.encode(left + right), [rank])
            self.assertNotEqual(tokenizer.encode(left) + tokenizer.encode(right), [rank])
        self.assertEqual(tokenizer.encode("workbench workbench"), [273, 275])
        self.assertEqual(tokenizer.encode("ab" * 512), [302] * 512)
        self.assertEqual(tokenizer.encode("👋"), [240, 159, 145, 139])
        self.assertEqual(tokenizer.encode(""), [])

    def test_reject_bad_configuration(self):
        for config in (
            {"kind": "unspecified"}, {"kind": "demo", "ranks_path": "x"},
            {"kind": "byte", "ranks_path": "x"}, {"invalid": True},
            {"kind": "cl100k_base"}, {"kind": "o200k_base"},
        ):
            with self.assertRaises(ValueError, msg=str(config)):
                build_tokenizer(config)

    def test_wrong_rank_file_never_downgrades(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.tiktoken"
            with self.assertRaisesRegex(ValueError, "local rank file"):
                build_tokenizer({"kind": "o200k_base", "ranks_path": path})
            path.write_text("IQ== 0\n", encoding="ascii")
            for kind in ("cl100k_base", "o200k_base"):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    build_tokenizer({"kind": kind, "ranks_path": path})
