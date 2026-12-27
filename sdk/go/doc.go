// Package ecs tracks revision-pinned claims and packs cache-friendly prompts.
//
// For durable work use Open with a local SQLite path and defer Close. For
// in-memory work use NewSlab. Pass the FactNode.Ref and
// DerivedClaimNode.Ref values you actually read to DeriveClaim. After a change,
// re-derive stale claims in SpeculativeWaves order. Pack separates the invariant
// and fact prefix from the query. Handover carries falsifying traces forward.
//
// Local counts use the code-v1 subword estimator. ByteTokenizer retains the
// old byte mode. Use KVBlockTablePlanner.HashBlocks for
// the serving model's own token IDs. Graphs, slabs and planners are safe for
// concurrent use. Do not copy them after first use.
package ecs
