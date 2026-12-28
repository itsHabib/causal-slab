import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import {
  ByteTokenizer, CodeTokenizer, CLAIM_STALE, CLAIM_VALID, DEFAULT_MODEL, ECS, EpistemicGraph, KVBlockTablePlanner, PrefixStableSlab,
  compileHandoverCapsule, kvVramBytesEstimate, sha256Hex, toAnthropicMessages, toGeminiContents,
  toOpenAIMessages, toVllmGraniteRequest,
} from './ecs.mjs';

function chain() {
  const g = new EpistemicGraph();
  g.upsertFact('auth.py', 'def login(user): return token(user)');
  g.addClaim('c1', 'login returns a token', [['auth.py', 1]]);
  g.addClaim('c2', 'session middleware trusts login output', [['c1', 1]]);
  g.upsertFact('billing.py', 'def charge(amount): ...');
  g.addClaim('c3', 'charge is idempotent', [['billing.py', 1]]);
  return g;
}

test('fact revisions auto-increment only when content changes', () => {
  const g = new EpistemicGraph();
  assert.equal(g.upsertFact('auth.py', 'v1').newRev, 1);
  assert.equal(g.upsertFact('auth.py', 'v1').newRev, 1);
  assert.equal(g.upsertFact('auth.py', 'v2').newRev, 2);
  assert.equal(g.currentRevision('auth.py'), 2);
  assert.throws(() => g.upsertFact('auth.py', 'v3', { rev: 2 }), /strictly increase/);
});

test('mutation invalidates the two-hop cone and leaves unrelated claims valid', () => {
  const g = chain();
  const r = g.upsertFact('auth.py', 'def login(user, mfa): return token(user)');
  assert.deepEqual([...r.invalidatedClaimIds], ['c1', 'c2']);
  assert.equal(g.getClaim('c1').status, CLAIM_STALE);
  assert.equal(g.getClaim('c2').status, CLAIM_STALE);
  assert.equal(g.getClaim('c3').status, CLAIM_VALID);
  assert.deepEqual(g.staleCone(), ['c1', 'c2']);
  assert.deepEqual(g.getClaim('c1').staleCauses[0], ['auth.py', 1, 2]);
  assert.deepEqual(g.getClaim('c2').staleCauses[0], ['c1', 1, -1]);
});

test('claims cannot be added on stale, missing or wrong-revision dependencies', () => {
  const g = chain();
  g.upsertFact('auth.py', 'changed');
  assert.throws(() => g.addClaim('c4', 'x', [['c1', 1]]), /STALE/);
  assert.throws(() => g.addClaim('c5', 'x', [['auth.py', 1]]), /stale dependency/);
  assert.throws(() => g.addClaim('c6', 'x', [['nope.py', 1]]), /missing dependency/);
});

test('cycles are rejected', () => {
  const g = new EpistemicGraph();
  g.upsertFact('f', 'x');
  g.addClaim('a', 'a', [['f', 1]]);
  g.addClaim('b', 'b', [['a', 1]]);
  assert.throws(() => g.addClaim('a', 'a again', [['b', 1]]), /cycle/);
});

test('ruled-out hypotheses cannot be re-opened or confirmed and block dependent claims', () => {
  const g = new EpistemicGraph();
  g.upsertFact('cache.py', 'ttl = 60');
  g.proposeHypothesis('hyp:ttl', 'cache ttl causes the timeout', { evidence: [['cache.py', 1]] });
  g.addClaim('c', 'timeout is cache related', [['hyp:ttl', 1]]);
  g.ruleOut('hyp:ttl', { falsifyingTrace: 'timeout persists with ttl=0' });
  assert.ok(g.isRuledOut('hyp:ttl'));
  assert.equal(g.getClaim('c').status, CLAIM_STALE);
  assert.throws(() => g.proposeHypothesis('hyp:ttl', 'try again'), /FALSIFIED/);
  assert.throws(() => g.confirmHypothesis('hyp:ttl'), /FALSIFIED/);
  assert.equal(g.ruledOut().length, 1);
});

test('confirmHypothesis checks live evidence revisions', () => {
  const g = new EpistemicGraph();
  g.upsertFact('log', 'error at line 4');
  g.proposeHypothesis('h', 'line 4 is wrong', { evidence: [['log', 1]] });
  g.upsertFact('log', 'error at line 9');
  assert.throws(() => g.confirmHypothesis('h'), /does not match live revision/);
  assert.equal(g.confirmHypothesis('h', { evidence: [['log', 2]] }).status, 'CONFIRMED');
});

test('block hashes are deterministic and chained', () => {
  const p = new KVBlockTablePlanner({ tokenizer: new ByteTokenizer(), pageSize: 4 });
  const a = p.blockHashes('aaaabbbbcccc');
  assert.deepEqual(a, p.blockHashes('aaaabbbbcccc'));
  assert.equal(a.length, 3);
  assert.equal(a[0], sha256Hex(sha256Hex('ecs-kv-root'), new Uint8Array([97, 0, 0, 0, 97, 0, 0, 0, 97, 0, 0, 0, 97, 0, 0, 0])));
  // Same vector as tests/test_ecs_sdk_and_compute.py::test_cross_sdk_parity_vector.
  const parity = new KVBlockTablePlanner({ tokenizer: new ByteTokenizer(), pageSize: 4, cacheSalt: 's' }).blockHashes('abcdefgh');
  assert.equal(parity[parity.length - 1], 'a73a3823d1df40de8f94087087da56d04f60c5d47a429294bcb8378ffa0a0693');
  const b = p.blockHashes('Xaaabbbbcccc');
  for (let i = 0; i < 3; i += 1) assert.notEqual(a[i], b[i]);
  const salted = new KVBlockTablePlanner({ tokenizer: new ByteTokenizer(), pageSize: 4, cacheSalt: 'tenant-b' }).blockHashes('aaaabbbbcccc');
  assert.notEqual(salted[0], a[0]);
});

test('a trailing partial block is never hashed or reused', () => {
  const p = new KVBlockTablePlanner({ tokenizer: new ByteTokenizer(), pageSize: 4 });
  const first = p.plan('aaaabb', []);
  assert.equal(first.fullBlocks, 1);
  assert.equal(first.totalBlocks, 2);
  const second = p.plan('aaaabb');
  assert.equal(second.reusedVramBlocks, 1);
  assert.equal(second.newlyAllocatedBlocks, 1);
});

test('append-only growth reuses the prefix; pinned counts only frozen blocks', () => {
  const p = new KVBlockTablePlanner({ tokenizer: new ByteTokenizer(), pageSize: 4 });
  p.plan('aaaabbbbcccc', []);
  const next = p.plan('aaaabbbbccccdddd', p.lastHashes, { frozenTokens: 4 });
  assert.equal(next.reusedVramBlocks, 3);
  assert.equal(next.pinnedVramBlocks, 1);
  assert.equal(next.newlyAllocatedBlocks, 1);
  const edited = p.plan('aaaaZbbbccccdddd');
  assert.equal(edited.reusedVramBlocks, 1);
});

test('VRAM estimate follows 2*layers*kv_heads*head_dim*dtype per token', () => {
  assert.equal(kvVramBytesEstimate(1), 64 * 2 * 32 * 8 * 128 * 2);
  assert.equal(new KVBlockTablePlanner({ pageSize: 16 }).kvVramBytesEstimate(3, { numLayers: 1, numKvHeads: 1, headDim: 1, dtypeBytes: 1 }), 3 * 16 * 2);
});

test('slab keeps the frozen prefix and reuses it on the next turn', () => {
  const slab = new PrefixStableSlab({ pageSize: 16 });
  assert.equal(slab.frozenL0Tokens % 16, 0);
  slab.put('auth.py', 'def login(): pass');
  const t0 = slab.commitTurn('q0');
  assert.equal(t0.cachedTokens, 0);
  slab.put('billing.py', 'def charge(): pass');
  const t1 = slab.commitTurn('q1');
  assert.ok(t1.cachedTokens >= t0.frozenPrefixTokens);
  assert.ok(t1.prefixReusePct > 0);
  assert.equal(t1.prefillTokens, t1.promptTokens - t1.cachedTokens);
  assert.ok(t1.pageMap.some(p => p.state === 'CACHED'));
  assert.ok(t1.pageMap.some(p => p.state === 'APPEND_DELTA'));
});

test('slab writes SUPERSEDES deltas and compacts at break-even', () => {
  const slab = new PrefixStableSlab({ pageSize: 16 });
  assert.equal(slab.put('cfg', 'a'.repeat(40)), 1);
  slab.commitTurn();
  assert.equal(slab.put('cfg', 'b'.repeat(40)), 2);
  const t = slab.commitTurn();
  assert.match(t.renderedPrompt, /SUPERSEDES cfg@r1 -> r2/);
  assert.ok(t.compacted || t.deadTokens > 0);
  let compactedAt = t.compacted ? t.turnIndex : -1;
  for (let i = 0; i < 4 && compactedAt < 0; i += 1) {
    const r = slab.commitTurn();
    if (r.compacted) compactedAt = r.turnIndex;
  }
  assert.ok(compactedAt >= 0, 'compaction should eventually fire');
  assert.equal(slab.deadTokens, 0);
  assert.equal(slab.compactionCount, 1);
});

test('ECS resolves string dependencies to live revisions and auto-revisions facts', () => {
  const mem = new ECS({ sessionId: 'root', pageSize: 16 });
  mem.observeFact('auth.py', 'v1');
  const o = mem.observeFact('auth.py', 'v2');
  assert.equal(o.rev, 2);
  assert.ok(o.changed);
  const c = mem.deriveClaim('c', 'login is pure', { dependsOn: ['auth.py'] });
  assert.deepEqual([...c.requires[0]], ['auth.py', 2]);
  const t = mem.deriveClaim('t', 'tuple form', { dependsOn: [['auth.py', 2]] });
  assert.equal(t.status, CLAIM_VALID);
});

test('stepPrompt never emits stale claims as valid and reports KV reuse', () => {
  const mem = new ECS({ pageSize: 16 });
  mem.pinInvariant('inv:no-secrets', 'never print credentials');
  mem.observeFact('auth.py', 'def login(user): return token(user)');
  mem.deriveClaim('c1', 'LOGIN_RETURNS_TOKEN', { dependsOn: ['auth.py'] });
  const b0 = mem.stepPrompt({ query: 'why does login fail?' });
  assert.match(b0.prompt, /VALID_CLAIM c1@r1: LOGIN_RETURNS_TOKEN/);
  mem.observeFact('auth.py', 'def login(user, mfa): return token(user)');
  const b1 = mem.stepPrompt({ query: 'why does login fail?' });
  assert.doesNotMatch(b1.prompt, /VALID_CLAIM c1/);
  assert.match(b1.prompt, /STALE_WITHHELD .*c1/);
  assert.deepEqual([...b1.staleClaimIds], ['c1']);
  assert.ok(b1.kv.reused >= 1);
  assert.ok(b1.kv.pinned >= 1);
  assert.equal(b1.kv.total, Math.ceil(new CodeTokenizer().encode(b1.prompt).length / 16));
  assert.match(b1.prompt, /INVARIANT inv:no-secrets/);
});

test('reverifyStale re-stabilises a two-hop cone in topological waves with one batched call per wave', () => {
  const mem = new ECS({ pageSize: 16 });
  mem.observeFact('auth.py', 'v1');
  mem.observeFact('billing.py', 'b1');
  mem.deriveClaim('c1', 'auth ok', { dependsOn: ['auth.py'] });
  mem.deriveClaim('c2', 'session ok', { dependsOn: ['c1'] });
  mem.deriveClaim('c3', 'billing ok', { dependsOn: ['billing.py'] });
  mem.observeFact('auth.py', 'v2');
  const calls = [];
  const res = mem.reverifyStale((prefix, suffixes) => {
    calls.push(suffixes.length);
    assert.match(prefix, /FACT auth.py@r2/);
    return suffixes.map(() => true);
  });
  assert.deepEqual(res.waves.map(w => [...w]), [['c1'], ['c2']]);
  assert.deepEqual(calls, [1, 1]);
  assert.equal(res.batchCalls, 2);
  assert.equal(res.staleConeSize, 2);
  assert.equal(res.prunedValidClaims, 1);
  assert.deepEqual(mem.staleCone(), []);
  assert.deepEqual([...mem.graph.getClaim('c1').requires[0]], ['auth.py', 2]);
  assert.deepEqual([...mem.graph.getClaim('c2').requires[0]], ['c1', 2]);
  assert.ok(mem.graph.isClaimFresh('c2'));
});

test('falsified claims are recorded as negative memory and quarantine their dependents', () => {
  const mem = new ECS({ pageSize: 16 });
  mem.observeFact('auth.py', 'v1');
  mem.deriveClaim('c1', 'auth ok', { dependsOn: ['auth.py'] });
  mem.deriveClaim('c2', 'session ok', { dependsOn: ['c1'] });
  mem.observeFact('auth.py', 'v2');
  const res = mem.reverifyStale((_p, s) => s.map(() => [false, 'mfa now required']));
  assert.deepEqual([...res.falsified], ['c1']);
  assert.deepEqual([...res.quarantined], ['c2']);
  assert.equal(res.batchCalls, 1);
  assert.ok(mem.graph.isRuledOut('refuted:c1'));
  assert.equal(mem.graph.getHypothesis('refuted:c1').falsifyingTrace, 'mfa now required');
  assert.equal(mem.graph.getClaim('c2').status, CLAIM_STALE);
});

test('reverifyStale rejects mismatched verifier output', () => {
  const mem = new ECS({ pageSize: 16 });
  mem.observeFact('a', '1');
  mem.deriveClaim('c', 'x', { dependsOn: ['a'] });
  mem.observeFact('a', '2');
  assert.throws(() => mem.reverifyStale(() => []), /results for 1 claims/);
  assert.throws(() => mem.reverifyStale(), /verifierFn/);
});

test('reverifyStaleAsync accepts an async batch backend', async () => {
  const mem = new ECS({ pageSize: 16 });
  mem.observeFact('a', '1');
  mem.deriveClaim('c', 'x', { dependsOn: ['a'] });
  mem.observeFact('a', '2');
  const res = await mem.reverifyStaleAsync(async (_p, s) => s.map(() => true));
  assert.deepEqual([...res.verified], ['c']);
});

test('handover capsule keeps invariants and negative memory and withholds stale claims', () => {
  const mem = new ECS({ sessionId: 'agent-a', pageSize: 16 });
  mem.pinInvariant('inv:api', 'public API stays backward compatible');
  mem.observeFact('auth.py', 'v1');
  mem.deriveClaim('c1', 'STALE_TEXT_MARKER', { dependsOn: ['auth.py'] });
  mem.deriveClaim('c9', 'VALID_TEXT_MARKER', { dependsOn: ['auth.py'] });
  mem.proposeHypothesis('hyp:dns', 'dns flake');
  mem.ruleOut('hyp:dns', { falsifyingTrace: 'fails with static host entry' });
  mem.observeFact('auth.py', 'v2');
  mem.deriveClaim('c9', 'VALID_TEXT_MARKER', { dependsOn: ['auth.py'] });
  const cap = mem.handover({ budgetTokens: 4096, nextAction: 'run the login test' });
  assert.match(cap.renderedPrompt, /INVARIANT inv:api/);
  assert.match(cap.renderedPrompt, /RULED_OUT hyp:dns/);
  assert.match(cap.renderedPrompt, /VALID_TEXT_MARKER/);
  assert.doesNotMatch(cap.renderedPrompt, /STALE_TEXT_MARKER/);
  assert.deepEqual([...cap.staleInvalidatedIds], ['c1']);
  assert.equal(cap.capsuleHash, sha256Hex(cap.renderedPrompt));
  assert.ok(cap.totalTokens <= 4096);
  assert.throws(() => compileHandoverCapsule(mem.graph, { budgetTokens: 10 }), /budget/);
});

test('tool wrapper ingests outputs as versioned facts', () => {
  const mem = new ECS({ pageSize: 16 });
  let n = 0;
  const probe = mem.tool('probe:health', () => ({ ok: true, n: (n += 1) }));
  probe();
  probe();
  assert.equal(mem.graph.currentRevision('probe:health'), 2);
});

test('provider adapters place cache boundaries on the frozen prefix', () => {
  const mem = new ECS({ sessionId: 's1', pageSize: 16 });
  mem.observeFact('auth.py', 'v1');
  mem.stepPrompt({ query: 'q' });
  mem.observeFact('auth.py', 'v2');
  const b = mem.stepPrompt({ query: 'q' });
  const a = toAnthropicMessages(b);
  assert.deepEqual(a.system[0].cache_control, { type: 'ephemeral' });
  assert.equal(a.system.map(s => s.text).join(''), b.frozenPrefix);
  assert.equal(a.messages[0].role, 'user');
  const o = toOpenAIMessages(b);
  assert.equal(o.messages[0].content + o.messages[1].content, b.prompt);
  const gm = toGeminiContents(b);
  assert.equal(gm.cachedContentPrefix, b.frozenPrefix);
  assert.equal(gm.deltaTailContents[0].parts[0].text, b.deltaTail);
  const v = toVllmGraniteRequest(b);
  assert.equal(v.model, DEFAULT_MODEL);
  assert.equal(DEFAULT_MODEL, 'ibm-granite/granite-4.2-3b');
  assert.deepEqual(v.metadata.kv_block_hashes, b.blockHashes);
  assert.equal(v.cache_salt, 's1');
  const cap = mem.handover({ nextAction: 'rerun' });
  assert.deepEqual(toAnthropicMessages(cap).system[0].cache_control, { type: 'ephemeral' });
});

test('SDK sources name no disallowed model families', () => {
  // Stored reversed so this file does not itself contain the names.
  const names = ['newq', 'keesped', 'mlg', 'imik', 'nauhciab', 'xaminim'].map(s => [...s].reverse().join(''));
  const pattern = new RegExp(`\\b(${names.join('|')}|Yi-)`, 'i');
  for (const file of ['ecs.mjs', 'ecs.d.ts', 'package.json']) {
    const text = readFileSync(new URL(file, import.meta.url), 'utf8');
    assert.doesNotMatch(text, pattern, file);
  }
});

test('regression: duplicate deps in staleCone, verifier reason preserves claim text, empty tool output', () => {
  const mem = new ECS({ sessionId: 'reg', pageSize: 64 });
  const emptyTool = mem.tool('tool:empty', () => '');
  assert.equal(emptyTool(), '');
  assert.equal(mem.graph.getFact('tool:empty').content, '(empty output)');
  const undefTool = mem.tool('tool:undef', () => undefined);
  assert.equal(undefTool(), undefined);
  assert.equal(mem.graph.getFact('tool:undef').content, '(empty output)');

  mem.observeFact('A', 'v1');
  mem.deriveClaim('B', 'original B claim', { dependsOn: ['A'] });
  mem.graph.addClaim('C', 'original C claim', [['B', 1], ['B', 1]]);
  mem.observeFact('A', 'v2');
  assert.deepEqual(mem.staleCone(), ['B', 'C']);

  const rep = mem.reverifyStale((_p, suffixes) => suffixes.map(() => [true, 'VALID: checked']));
  assert.deepEqual(rep.verified, ['B', 'C']);
  assert.equal(mem.graph.getClaim('B').claim, 'original B claim');
  assert.equal(mem.graph.getClaim('C').claim, 'original C claim');
  assert.equal(rep.reasons.B, 'VALID: checked');
});

// A lossless local model stand-in with a token spanning a record boundary.
const joinNewline = {
  encode(text) {
    return [...text.matchAll(/\n\[|./gsu)].map(([piece]) => piece === '\n[' ? 0xffffffff : piece.codePointAt(0));
  },
};

test('shared golden token IDs, block hashes and partial tails', () => {
  const path = new URL('../../sdk/go/testdata/tokenizer.json', import.meta.url);
  const codecs = { 'code-v1': undefined, byte: new ByteTokenizer(), 'join-newline': joinNewline };
  for (const row of JSON.parse(readFileSync(path, 'utf8'))) {
    const p = new KVBlockTablePlanner({ pageSize: row.size, cacheSalt: row.salt, tokenizer: codecs[row.codec] });
    assert.deepEqual([...p.tokenizer.encode(row.text)], row.ids);
    const plan = p.plan(row.text);
    assert.deepEqual(plan.blockHashes, row.hashes);
    assert.equal(plan.totalTokens, row.ids.length);
    assert.equal(plan.partialTailTokens, row.ids.length % row.size);
    assert.equal(p.plan(row.ids).reusedVramBlocks, row.hashes.length);
  }
});

test('ECS defaults to code-v1 and preserves byte handover envelopes', () => {
  const mem = new ECS({ pageSize: 16 });
  assert.equal(mem.tokenizer.id, 'code-v1');
  mem.observeFact('cfg', 'function parseUser() { return true; } // 🦊');
  const b = mem.stepPrompt({ query: 'Explain the result.' });
  const codec = new CodeTokenizer();
  assert.equal(b.slab.promptTokens, codec.encode(b.prompt).length);
  assert.ok(b.slab.promptTokens < Buffer.byteLength(b.prompt));
  assert.equal(b.slab.frozenPrefixTokens, codec.encode(b.frozenPrefix).length);
  assert.equal(b.slab.frozenPrefixTokens % 16, 0);
  assert.equal(toVllmGraniteRequest(b).metadata.frozen_prefix_tokens, b.slab.frozenPrefixTokens);
  const capsule = mem.handover();
  assert.equal(capsule.totalTokens, Buffer.byteLength(capsule.renderedPrompt));
});

test('custom codec counts only stable IDs across a mutable seam', () => {
  const mem = new ECS({ pageSize: 1, tokenizer: joinNewline });
  mem.observeFact('cfg', 'π');
  mem.stepPrompt();
  const b = mem.stepPrompt();
  const frozen = joinNewline.encode(b.frozenPrefix).length - 1;
  assert.equal(b.slab.promptTokens, joinNewline.encode(b.prompt).length);
  assert.equal(b.slab.frozenPrefixTokens, frozen);
  assert.equal(b.kv.pinned, frozen);
  assert.equal(toVllmGraniteRequest(b).metadata.frozen_prefix_tokens, frozen);
  assert.equal(b.slab.pageMap.filter(p => p.zone === 'FROZEN_PREFIX').length, frozen);
});

test('invalid IDs and unpaired surrogates never enter plan history', () => {
  const p = new KVBlockTablePlanner({ pageSize: 2 });
  p.plan([12, 34]);
  assert.throws(() => p.plan('\ud800'), /Unicode/);
  for (const id of [-1, 0x100000000, 1.5, NaN, true, '1']) {
    assert.throws(() => p.plan([98, 76, id]), /32-bit/);
    assert.throws(() => p.blockHashes([98, 76, id]), /32-bit/);
  }
  assert.equal(p.plan([12, 34]).reusedVramBlocks, 1);
});

test('a rejected model encoding can be retried without duplicating staged writes', () => {
  let offline = true;
  const slab = new PrefixStableSlab({
    tokenizer: {
      encode(text) {
        if (offline && text.startsWith('[b@r1]')) throw new Error('codec unavailable');
        return joinNewline.encode(text);
      },
    },
  });
  slab.put('a', 'first');
  slab.put('b', 'second');
  assert.throws(() => slab.commitTurn(), /codec unavailable/);
  offline = false;
  const turn = slab.commitTurn();
  assert.equal(turn.turnIndex, 0);
  assert.equal(turn.deltaTail, '[a@r1]\nfirst\n[b@r1]\nsecond\n');
  assert.equal(turn.deadTokens, 0);
  assert.equal(turn.cachedTokens, 0);
});

import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createRequire } from 'node:module';
import { InvalidSnapshot, StoreConflict } from './ecs.mjs';

const hasSQLite = (() => {
  try { return !!createRequire(import.meta.url)('node:sqlite').DatabaseSync; }
  catch { return false; }
})();

function tempDB(t) {
  const dir = mkdtempSync(join(tmpdir(), 'slab-js-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return join(dir, 'state.db');
}

test('same UTF-8 files, symbols, tombstones and test receipts as Go and Python', () => {
  const path = new URL('../../sdk/go/repobridge/testdata/parity.json', import.meta.url);
  const fixture = JSON.parse(readFileSync(path, 'utf8'));
  const m = new ECS();
  for (const { files, symbols, claim, depends_on, test, expected } of fixture.steps) {
    if (claim) m.deriveClaim(claim, claim, { dependsOn: depends_on });
    else if (test) assert.deepEqual(m.recordTest(test.name, { ...test, hypothesisId: test.hypothesis_id }), expected);
    else assert.deepEqual(m.syncFiles(files, { symbols }), expected);
  }
  for (const [id, content] of Object.entries(fixture.facts)) assert.equal(m.graph.getFact(id).content, content);
  assert.throws(() => m.syncFiles({ '../x': '' }), /relative/);
  assert.throws(() => m.recordTest('bad', { passed: true, invariants: { first: 'OK', whole: 'collision' } }));
  assert.equal(m.graph.currentRevision('first'), null);
  assert.equal(m.graph.getHypothesis('hyp:equal').rev, 1);
  assert.deepEqual(m.syncFiles({ '._x': 'ignore', 'local.db-wal': 'ignore' }).changed, []);
});

test('recorder samples are local to successful durable edits and prompt turns', { skip: !hasSQLite }, t => {
  const path = tempDB(t);
  const m = ECS.open(path);
  m.transaction(tx => {
    tx.observeFact('bytes', '20');
    tx.observeFact('stable', 'initial');
    tx.deriveClaim('complete', 'All saved', { dependsOn: ['bytes'] });
  });
  const bundle = m.transaction(tx => {
    tx.transaction(child => child.observeFact('bytes', '5'));
    assert.throws(() => tx.transaction(child => {
      child.observeFact('stable', 'discard');
      throw new Error('abort');
    }), /abort/);
    return tx.stepPrompt({ query: 'inspect' });
  });
  m.observeFact('extra', 'new');
  m.close();
  const { DatabaseSync } = createRequire(import.meta.url)('node:sqlite');
  const db = new DatabaseSync(path, { readOnly: true });
  try {
    const rows = db.prepare('SELECT snapshot FROM slab_journal ORDER BY revision').all()
      .map(r => JSON.parse(r.snapshot).runtime);
    assert.equal(rows.length, 3);
    assert.deepEqual(Object.keys(rows[1].invalidation_ns), ['bytes']);
    assert.ok(Number.isSafeInteger(rows[1].invalidation_ns.bytes) && rows[1].invalidation_ns.bytes >= 0);
    assert.equal(rows[1].frozen_blocks, Math.floor(bundle.slab.frozenPrefixTokens / bundle.pageSize));
    for (const frame of [rows[0], rows[2]]) {
      assert.deepEqual(frame.invalidation_ns, {});
      assert.equal(frame.frozen_blocks, undefined);
    }
  } finally { db.close(); }
});

test('durable batches resume staged data and exactly reusable full blocks', { skip: !hasSQLite }, t => {
  const path = tempDB(t);
  const a = ECS.open(path, { pageSize: 8, cacheSalt: 'team' });
  a.transaction(tx => {
    tx.syncFiles({ 'service.ts': 'one' });
    tx.deriveClaim('top', 'builds', { dependsOn: ['repo:file:service.ts'] });
    tx.deriveClaim('down', 'ships', { dependsOn: ['top'] });
    tx.recordTest('run', { passed: false, hypothesisId: 'A', trace: 'failed', invariants: { safe: 'do not leak' } });
  });
  assert.equal(a.storeRevision, 1);
  a.syncFiles({ 'service.ts': 'one' });
  assert.equal(a.storeRevision, 1);
  a.close();
  assert.throws(() => a.stepPrompt(), /Closed/);
  const b = ECS.open(path);
  assert.equal(b.storePath, path);
  const result = b.stepPrompt({ query: 'inspect' });
  assert.ok(result.blockHashes.length > 0);
  assert.equal(result.kv.reused, 0);
  assert.equal(b.storeRevision, 2);
  assert.match(result.prompt, /@r1/);
  assert.equal(result.ruledOut[0].id, 'A');
  b.close();
  const c = ECS.open(path);
  assert.equal(c.stepPrompt({ query: 'inspect' }).kv.reused, result.blockHashes.length);
  assert.deepEqual(c.syncFiles({ 'service.ts': 'two' }).stale_cone, ['top', 'down']);
  c.close();
  const d = ECS.open(path);
  assert.deepEqual(d.staleCone(), ['top', 'down']);
  assert.equal(d.graph.getInvariant('safe').rev, 1);
  assert.equal(d.graph.getFact('repo:file:service.ts').rev, 2);
  assert.throws(() => ECS.open(path, { pageSize: 16 }), /pageSize/);
  assert.throws(() => ECS.open(path, { tokenizer: new ByteTokenizer() }), /Tokenizer/);
  d.close();
});

test('losing writer, asynchronous verifier and failed batch cannot leak changes', { skip: !hasSQLite }, async t => {
  const path = tempDB(t);
  const a = ECS.open(path);
  const b = ECS.open(path);
  a.observeFact('f', 'first');
  assert.throws(() => b.observeFact('f', 'other'), StoreConflict);
  assert.equal(b.graph.currentRevision('f'), null);
  assert.equal(b.refresh(), 1);
  assert.throws(() => b.transaction(tx => {
    tx.observeFact('partial', 'uncommitted');
    tx.deriveClaim('c', 'wrong', { dependsOn: [['f', 2]] });
  }), /stale dependency/);
  assert.equal(b.graph.currentRevision('partial'), null);
  b.deriveClaim('c', 'right', { dependsOn: ['f'] });
  b.observeFact('f', 'second');
  await assert.rejects(b.reverifyStaleAsync(async () => {
    a.refresh();
    a.observeFact('f', 'third');
    return [true];
  }), StoreConflict);
  assert.deepEqual(b.staleCone(), ['c']);
  assert.equal(b.graph.getFact('f').content, 'second');
  assert.equal(b.refresh(), 4);
  await b.reverifyStaleAsync(async () => [true]);
  assert.equal(a.refresh(), 5);
  assert.deepEqual(a.staleCone(), []);
  assert.equal(a.graph.getClaim('c').requires[0][1], 3);
  a.close();
  b.close();
});

test('corrupt journal never skips the head or publishes a speculative edit', { skip: !hasSQLite }, t => {
  const path = tempDB(t);
  const m = ECS.open(path);
  m.observeFact('x', 'first');
  const { DatabaseSync } = createRequire(import.meta.url)('node:sqlite');
  const db = new DatabaseSync(path);
  db.exec("UPDATE slab_journal SET snapshot='broken'");
  db.close();
  assert.throws(() => m.observeFact('x', 'second'), InvalidSnapshot);
  assert.equal(m.graph.getFact('x').content, 'first');
  assert.throws(() => m.refresh(), InvalidSnapshot);
  assert.throws(() => ECS.open(path), InvalidSnapshot);
  m.close();
});

test('reserved fact aliases cannot produce an unreadable journal', { skip: !hasSQLite }, t => {
  const path = tempDB(t);
  const m = ECS.open(path);
  m.pinInvariant('a', 'one');
  assert.throws(() => m.observeFact('inv:a', 'shadow'), /shadow/);
  m.observeFact('inv:b', 'two');
  assert.throws(() => m.pinInvariant('b', 'shadow'), /shadow/);
  m.close();
  const n = ECS.open(path);
  assert.equal(n.storeRevision, 2);
  n.close();
});

test('reject ambiguous durable records before publishing the revision', { skip: !hasSQLite }, t => {
  const m = ECS.open(tempDB(t));
  m.observeFact('f', 'body');
  assert.throws(() => m.deriveClaim('bad', 'two\nlines', { dependsOn: ['f'] }), /single lines/);
  assert.throws(() => m.proposeHypothesis('bad', 'test | trace=ambiguous'), /single-line/);
  assert.throws(() => m.observeFact('f@r1', 'body'), /delimiter/);
  assert.throws(() => m.observeFact('g', '\ud800'), /Unicode/);
  assert.equal(m.storeRevision, 1);
  m.close();
});
