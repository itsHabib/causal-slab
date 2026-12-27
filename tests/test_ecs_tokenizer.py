"""Golden tokenizer vectors shared with the Node and Go SDKs."""
import json
from pathlib import Path
import re
import unittest

import ecs
from ecs.tokenizer import ByteTokenizer, CodeTokenizer, TiktokenBPE, stable_prefix_tokens

GOLDEN = Path(__file__).resolve().parents[1] / "sdk/go/testdata/tokenizer.json"


class JoinNewline:
    """Lossless stand-in for a model codec that can cross a slab boundary."""

    def encode(self, text):
        return [0xFFFFFFFF if p == "\n[" else ord(p) for p in re.findall(r"\n\[|.", text, re.DOTALL)]


class TokenizerTests(unittest.TestCase):
    def test_shared_ids_and_chains(self):
        codecs = {"code-v1": None, "byte": ByteTokenizer(), "join-newline": JoinNewline()}
        for row in json.loads(GOLDEN.read_text(encoding="utf-8")):
            with self.subTest(text=row["text"]):
                p = ecs.KVBlockTablePlanner(
                    block_size=row["size"], cache_salt=row["salt"], tokenizer=codecs[row["codec"]],
                )
                self.assertEqual(p.tokenizer.encode(row["text"]), row["ids"])
                plan = p.plan(row["text"])
                self.assertEqual(list(plan.block_hashes), row["hashes"])
                self.assertEqual(plan.total_tokens, len(row["ids"]))
                self.assertEqual(plan.partial_tail_tokens, len(row["ids"]) % row["size"])
                self.assertEqual(p.plan(row["ids"]).reused_vram_blocks, len(row["hashes"]))

    def test_unstable_boundary_is_not_frozen(self):
        codec = JoinNewline()
        text = "a\n[π"
        self.assertEqual(stable_prefix_tokens(codec, text[:2], codec.encode(text)), 1)
        self.assertEqual(stable_prefix_tokens(codec, text, codec.encode(text)), 3)

    def test_count_lod_and_sdk_prompt(self):
        codec = CodeTokenizer()
        m = ecs.ECS(page_size=16, tokenizer=codec)
        body = "def parseId(item):\n    return item.id != 123  # café 🧭\n" * 10
        m.observe_fact("a", body)
        b = m.step_prompt(query="Describe parseId")
        self.assertEqual(b.kv.total_tokens, len(codec.encode(b.prompt)))
        self.assertLess(b.kv.total_tokens, len(b.prompt.encode()))
        self.assertEqual(ecs.build_lod_slices(body)[-1].tokens, len(codec.encode(body)))
        self.assertEqual(ecs.ECSComputeEngine().planner.tokenizer.id, "code-v1")

    def test_invalid_unicode_and_ids_cannot_alias_another_prompt(self):
        p = ecs.KVBlockTablePlanner(block_size=2)
        p.plan([12, 34])
        with self.assertRaises(UnicodeEncodeError):
            p.plan("\ud800")
        for bad in (-1, 2**32, 1.5, True, "1"):
            with self.assertRaisesRegex(ValueError, "32-bit"):
                p.plan([98, 76, bad])
            with self.assertRaisesRegex(ValueError, "32-bit"):
                p.hash_blocks([98, 76, bad])
        self.assertEqual(p.plan([12, 34]).reused_vram_blocks, 1)

    def test_text_returned_by_hook_cannot_use_native_byte_path(self):
        class Broken:
            def encode(self, text):
                return text

        with self.assertRaisesRegex(TypeError, "token IDs"):
            ecs.KVBlockTablePlanner(tokenizer=Broken()).plan("hello")

    def test_local_ranks_required(self):
        with self.assertRaisesRegex(ValueError, "local rank file"):
            TiktokenBPE("cl100k_base", GOLDEN.with_name("missing.tiktoken"))
