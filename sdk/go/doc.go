// Package ecs tracks revision-pinned claims and packs cache-friendly prompts.
//
// Start with NewSlab, then pass FactNode.Ref and DerivedClaimNode.Ref from the
// observations you actually read to DeriveClaim. After a change, re-derive
// stale claims in SpeculativeWaves order. Pack keeps the invariant and fact
// prefix separate from the query. Handover carries falsifying traces forward.
//
// Local token counts use UTF-8 bytes. Use KVBlockTablePlanner.HashBlocks for
// the serving model's own token IDs. Graphs, slabs and planners are safe for
// concurrent use. Do not copy them after first use.
package ecs
