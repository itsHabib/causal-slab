// Node's capsule hashes the prompt alone. Apply the ECS Cloud envelope to
// both native hashes with node:crypto, independently of the Go implementation.
import { createHmac } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { ByteTokenizer, ECS, KVBlockTablePlanner } from '../../../bindings/node/ecs.mjs';

const rows = JSON.parse(readFileSync(0, 'utf8'));
const results = rows.map(({ graph, slab_id, prompt, size, salt, tokens, capsule }) => {
  const planner = new KVBlockTablePlanner({ tokenizer: new ByteTokenizer(), pageSize: size, cacheSalt: salt });
  const code = new KVBlockTablePlanner({ pageSize: size, cacheSalt: salt });
  const mem = new ECS({ tokenizer: new ByteTokenizer(), sessionId: slab_id, budgetTokens: 65536 });
  for (const { id, predicate } of graph.invariants) mem.pinInvariant(id, predicate);
  for (const { id, content } of graph.facts) mem.observeFact(id, content);
  for (const { id, claim, depends_on } of graph.claims) mem.deriveClaim(id, claim, { dependsOn: depends_on });
  for (const { id, description, falsifying_trace } of graph.hypotheses) {
    mem.ruleOut(id, { description, falsifyingTrace: falsifying_trace });
  }
  mem.observeFact('root', 'v2');
  const handover = mem.handover();
  const sign = (hash, count) => createHmac('sha256', 'ecs-interop-fixture')
    .update([slab_id, capsule.issued_at_utc, hash, count].join('|'), 'utf8').digest('hex');
  return {
    hashes: planner.blockHashes(prompt),
    code_ids: Array.from(code.tokenizer.encode(prompt)), code_hashes: code.blockHashes(prompt),
    token_hashes: planner.blockHashes(Uint32Array.from(tokens)),
    stale: [...handover.staleInvalidatedIds].sort(),
    prompt: handover.renderedPrompt,
    hash: handover.capsuleHash,
    signature: sign(handover.capsuleHash, handover.totalTokens),
    python_signature: sign(capsule.capsule_hash, capsule.total_tokens),
  };
});
process.stdout.write(JSON.stringify(results));
