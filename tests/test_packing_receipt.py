"""A selection receipt must describe what's actually in the prompt."""
import unittest

from context_mmu import ContextAtom, ContextMMU, LODSlice, MipmapDAG, PromptArena, ReflexRouter


class PhysicalSelectionTests(unittest.TestCase):
    def test_no_phantom_selection_when_history_must_be_evicted(self):
        arena = PromptArena([("boot", 1, "b")], hard_token_cap=10)
        arena.commit_turn(turn_tokens=8, turn_content="previous")
        mmu = ContextMMU(
            arena=arena,
            mipmap=MipmapDAG([ContextAtom("A", (LODSlice(0, 2, 1.0, "A"),), base_prior=1)]),
            reflex=ReflexRouter(),
        )
        result = mmu.step(event_text="now", turn_tokens=2)
        self.assertEqual(result.receipt.evicted_history_tokens, 8)
        self.assertEqual(result.receipt.ephemeral_l3_tokens, result.packing.total_tokens)
        self.assertEqual(result.packing.slices, ())
