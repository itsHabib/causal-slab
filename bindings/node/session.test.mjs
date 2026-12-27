import assert from 'node:assert/strict';
import test from 'node:test';
import { ContextMMU } from './index.mjs';

const arena = { boot_blocks: [['rules', 12, 'Reply briefly']], hard_token_cap: 40 };
const config = {
  arena,
  atoms: [
    { atom_id: 'schema', lods: [{ level: 0, tokens: 3, scale: 1, content: 'id: int' }] },
    { atom_id: 'lookup', requires: [['schema', 0]],
      lods: [{ level: 0, tokens: 4, scale: 1, content: 'lookup(id)' }] },
  ],
  patterns: [{ pattern: 'ERR_LOOKUP', atom_id: 'lookup' }],
};

function session(t) {
  const client = new ContextMMU();
  t.after(() => client.close());
  return client;
}

test('step keeps history and drops the ephemeral tail, pack is read-only', async t => {
  const mmu = session(t);
  assert.match((await mmu.init(config)).version, /^\d+\.\d+/);
  const first = await mmu.step({ event_text: 'ERR_LOOKUP', turn_tokens: 5 });
  assert.deepEqual(first.packing.slices.map(s => s.atom_id), ['schema', 'lookup']);
  assert.equal(first.receipt.prompt_tokens, 24);
  const plan = await mmu.pack({ budget_tokens: 6, reflex_scores: { lookup: 5 } });
  assert.deepEqual(plan.slices, []);
  const second = await mmu.step({ event_text: 'ok', turn_tokens: 2 });
  assert.equal(second.receipt.turn_index, 1);
  assert.equal(second.receipt.cached_tokens, 17);
  assert.equal(second.receipt.prompt_tokens, 19);
});

test('RPC errors preserve the session and do not misroute queued responses', async t => {
  const mmu = session(t);
  await assert.rejects(mmu.step({}), { code: -32602, message: /init required/ });
  await mmu.init(config);
  const calls = [
    mmu.step({ turn_tokens: 2 }),
    assert.rejects(mmu.init({ arena: {} }), { code: -32602 }),
    assert.rejects(mmu.step({ turn_tokens: 40 }), { message: /hard_token_cap/ }),
    mmu.step({ turn_tokens: 3 }),
  ];
  const [first, , , last] = await Promise.all(calls);
  assert.equal(first.receipt.turn_index, 0);
  assert.equal(last.receipt.turn_index, 1);
  assert.equal(last.receipt.prompt_tokens, 17);
});

test('isolated replay exposes seam and TTL evidence without advancing live state', async t => {
  const mmu = session(t);
  await mmu.init(config);
  const tokenizer = { kind: 'demo' };
  const [a, b, ab] = await mmu.encode(tokenizer, ['work', 'bench', 'workbench']);
  assert.notDeepEqual([...a, ...b], ab);
  const replay = await mmu.replay({ arena: {
    tokenizer, profile: { provider: 'vllm_paged' }, boot_blocks: [['system', 1, 'work']],
  } }, [
    { event_text: 'bench', turn_timestamp: 0 },
    { event_text: 'Λ\n☁️', turn_timestamp: 300 },
    { event_text: 'back', turn_timestamp: 601 },
  ]);
  assert.deepEqual(replay[0].receipt.cache.raw_seam_merges, [1]);
  assert.equal(replay[0].receipt.cache.fence_verified, true);
  assert.equal(replay[1].receipt.cached_tokens, 16);
  assert.equal(replay[2].receipt.cache.cold_wake, true);
  assert.equal(replay[2].receipt.cached_tokens, 0);
  assert.equal((await mmu.step({})).receipt.turn_index, 0);
});

test('wide telemetry strings and bigint remain exact, lossy values fail locally', async t => {
  const mmu = session(t);
  await mmu.init({ arena, intervals: [
    { metric: 'counter', lo: '9007199254740993', hi: '9007199254740993', atom_id: 'exact' },
    { metric: 'ratio', lo: '1/10', hi: '1/10', atom_id: 'rational' },
  ] });
  for (const counter of [Number.MAX_SAFE_INTEGER + 1, Infinity, -Infinity, NaN, undefined]) {
    await assert.rejects(mmu.step({ metrics: { counter } }), /decimal strings|finite|undefined/);
  }
  await assert.rejects(mmu.step({ event_text: '\uD800' }), /Unicode/);
  const first = await mmu.step({ metrics: { counter: 9007199254740993n, ratio: '0.1' } });
  assert.equal(first.receipt.turn_index, 0);
  assert.deepEqual(first.reflex_scores, { exact: 1, rational: 1 });
  const next = await mmu.step({ metrics: { counter: '9007199254740992', ratio: 0.1 } });
  assert.deepEqual(next.reflex_scores, {});
  await mmu.init({ arena: { boot_blocks: [['b', Number.MAX_SAFE_INTEGER, 'b']] } });
  assert.equal((await mmu.step({ turn_tokens: 2 })).receipt.prompt_tokens, '9007199254740993');
});

test('close drains queued writes, including a multi-chunk reply, and is idempotent', async () => {
  const mmu = new ContextMMU();
  const text = '👋\n'.repeat(20_000);
  const pending = mmu.encode({ kind: 'byte' }, [text]);
  const closed = mmu.close();
  await assert.rejects(mmu.step({}), /closed/);
  assert.equal((await pending)[0].length, Buffer.byteLength(text));
  await closed;
  await mmu.close();
});

test('a missing executable rejects all calls and close without a hanging child', async () => {
  const mmu = new ContextMMU({ binary: './does-not-exist-context-mmu' });
  await Promise.all([mmu.init(config), mmu.step({}), mmu.close()].map(call =>
    assert.rejects(call, { code: 'ENOENT' })));
  await assert.rejects(mmu.step({}), { code: 'ENOENT' });
});

test('a process that echoes the requests is rejected as a broken RPC peer', async () => {
  const mmu = new ContextMMU({ binary: '/bin/cat' });
  await Promise.all([mmu.init(config), mmu.step({}), mmu.close()].map(call =>
    assert.rejects(call, /protocol failure/)));
});

test('in-place replay remains one state snapshot after a cold wake and another edit', async t => {
  const mmu=session(t);
  const state = (key,content) => ({key,tokens:1,content});
  const rows = await mmu.replay({
    arena: {boot_blocks:[['b',1,'rules']],profile:{provider:'anthropic',min_prefix_tokens:1}}
  },[
    {upserts:[state('a','1'),state('b','2')],turn_timestamp:0},
    {upserts:[state('a','3')],turn_timestamp:301},
    {upserts:[state('a','4')],turn_timestamp:302}
  ],{compareInPlace:true});
  assert.equal(rows[1].in_place.cache.cached_tokens,0);
  assert.deepEqual(rows[2].in_place.blocks.map(b=>[b.tier,b.content]),
                   [['L0','rules'],['L1','4'],['L1','2']]);
});
