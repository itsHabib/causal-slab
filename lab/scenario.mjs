// A fixed incident replay. All accounting, selection and alignment run in Rust.
export const profiles = ['vllm_paged', 'anthropic', 'openai', 'gemini'];
export const budgets = [96, 240];

const instructions = [
  'Keep the diagnostic trace local. Explain each constraint before proposing changes.',
  'Use only named inputs from the request and the current configuration revision.',
  'Read type definitions before reviewing a handler. Check accepted and rejected requests.',
  'Use monotonic time for deadlines. Do not retry non-idempotent events.',
  'A failed authorization stops processing. Never include user identifiers in examples.',
  'Report the observed status, the failing module, and a minimal reproduction.',
  'Compare observed latency with the budget on the same clock.',
  'A delayed response can arrive after a retry. Preserve request ordering.',
  'Take a consistent snapshot of active files before processing each event.',
  'Use a single trace identifier across workers. Report a rejected write to the caller.',
  'Prefer a local assertion over a call to a remote service during diagnosis.',
  'When two revisions are present, the last revision of that file is authoritative.',
  'Configuration changes apply only to new requests. Old handlers drain before removal.',
  'When an error contains two possible causes, identify the specific prerequisite first.'
].join('\n');

const router = (version, limit) => ({
  key: 'router.py', tokens: 1,
  content: [
    '# router.py revision ' + version,
    'def dispatch(request, budget_ms=' + limit + '):',
    '    deadline = clock.now() + budget_ms',
    '    if not guard(request): raise Rejected("ERR_GUARD")',
    '    result = worker.handle(request, deadline)',
    '    if result.elapsed_ms > budget_ms: raise Timeout("ERR_TIMEOUT")',
    '    return result'
  ].join('\n')
});

const turns = [
  ['Load the workspace', 'Take a snapshot of the router and request guard before the first check.'],
  ['Run a clean request', 'A request finishes in 168 ms. The service allows 200 ms. Save this baseline.'],
  ['Edit router.py', 'ERR_TIMEOUT after the deadline drops to 150 ms. Inspect the route and its request type.'],
  ['Trace the slow call', 'ERR_TIMEOUT again. The worker took 168 ms, just like the baseline.'],
  ['Inspect the guard', 'ERR_GUARD on a request with an empty identifier. Inspect input validation.'],
  ['Restore the deadline', 'Run a matching request with a 200 ms budget and the same worker.'],
  ['Check a second route', 'ERR_GUARD. Check the rejected request and its schema before retrying.'],
  ['Confirm recovery', 'The final request completes within the restored budget. Record the passing check.']
];

const schema = 'class Request:\n    id: str\n    route: str\n    issued_ms: int\n    payload: bytes\n\n' +
  'class Response:\n    id: str\n    elapsed_ms: int\n    status: int\n    body: bytes';
const guard = 'def guard(request: Request) -> bool:\n    if not request.id:\n        return False\n' +
  '    if request.issued_ms > clock.now():\n        return False\n    return request.route in allowed_routes';

function atom(atom_id, content, requires = []) {
  const lods = content.map((text, level) => ({
    level, tokens: level + 1, scale: level === content.length - 1 ? 1 : [0.45, 0.75][level],
    content: text
  }));
  return { atom_id, requires, lods };
}

export function scenario(provider, budget, pause) {
  if (!profiles.includes(provider) || !budgets.includes(budget) || typeof pause !== 'boolean') {
    throw new TypeError('Unknown lab setting');
  }
  const config = {
    arena: {
      boot_blocks: [['rules', 1, instructions]], tokenizer: { kind: 'demo' },
      profile: provider === 'vllm_paged' ? { provider, page_size: 128 } : { provider },
      hard_token_cap: 4500, coalesce_turn_upserts: true
    },
    l3_budget_tokens: budget,
    patterns: [{pattern: 'ERR_TIMEOUT', atom_id: 'deadline'}, {pattern: 'ERR_GUARD', atom_id: 'validate'}],
    atoms: [
      atom('Request', ['Request(id, route, issued_ms)']),
      atom('deadline', ['timeout(ms)', 'timeout(ms)\nRequire a positive deadline above the measured worker duration.',
        'def timeout(request: Request, elapsed_ms: int, budget_ms: int):\n' +
        '    assert budget_ms > 0\n    if elapsed_ms > budget_ms:\n        raise Timeout(request.id)'], [['Request', 0]]),
      atom('validate', ['validate(id)', 'validate(id)\nReject empty request identifiers.', guard], [['Request', 0]])
    ],
  };
  const events = turns.map(([,event_text], i) => ({
    event_text, turn_tokens: 1, turn_timestamp: i * 12 + (pause && i >= 2 ? 289 : 0),
    upserts: [
      [router(1,200), {key:'schema.py',tokens:1,content:schema}, {key:'validation.py',tokens:1,content:guard}],
      [], [router(2,150)], [], [], [router(3,200)], [], []
    ][i]
  }));
  return [config, events];
}

function summarize(blocks, cache) {
  const tokens = cache.token_ids.length;
  const last = new Map();
  blocks.forEach(({tier,key},i) => { if (tier==='L1' || tier==='D') last.set(key,i); });
  const layout = blocks.map(({tier,key,tokens}, i) => [
    tier, key, tokens, Number((tier==='L1' || tier==='D') && last.get(key)!==i)
  ]);
  return {tokens, hit:cache.cached_tokens, lcp:cache.token_lcp, bill:cache.billed_token_pct,
          writes:cache.write_tokens, markers:cache.breakpoints, layout};
}

export async function replay(mmu, provider, budget, pause) {
  const [config, events] = scenario(provider, budget, pause);
  const rows = await mmu.replay(config, events, {compareInPlace:true});
  return rows.map(({receipt:r, in_place:b, packing},i) => ({
    title:turns[i][0], event:events[i].event_text, reason:r.compaction_reason, cold:r.cache.cold_wake,
    dead:r.dead_tokens, rent:r.cumulative_waste_pct, rewrite:r.rewrite_cost_pct,
    mmu:summarize(r.blocks,r.cache), inplace:summarize(b.blocks,b.cache),
    slices:packing.slices.map(s=>[s.atom_id,s.level,s.tokens]), used:packing.total_tokens,
    solver:packing.diagnostics.solver
  }));
}

export async function seam(mmu, left, right) {
  if (![left,right].every(s => typeof s==='string' && s.length <= 40 && s.isWellFormed())) {
    throw new TypeError('Use at most 40 characters in each block');
  }
  const frame = s => '[context]\n' + s + '\n[/context]\n';
  const [a,b,joined,x,y,together] = await mmu.encode({kind:'demo'},
    [left,right,left+right,frame(left),frame(right),frame(left)+frame(right)]);
  if (together.join() !== x.concat(y).join()) throw new Error('Delimiter verification failed');
  return {a,b,joined,fenced:together.length};
}
