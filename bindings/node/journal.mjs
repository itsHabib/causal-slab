// One durable mutation or explicit batch = one immutable, checksummed snapshot.
// Keep sqlite lazy: the in-memory SDK also runs on versions before node:sqlite.
import { createHash } from 'node:crypto';
import { closeSync, openSync } from 'node:fs';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { ByteTokenizer, CodeTokenizer, checkedTokenIds } from './tokenizer.mjs';

export class StoreConflict extends Error {}
export class InvalidSnapshot extends Error {}
const digest = text => createHash('sha256').update(text).digest('hex');
const positive = n => Number.isSafeInteger(n) && n > 0;
const latest = 'SELECT revision, snapshot, sha256 FROM slab_journal WHERE session=? ORDER BY revision DESC LIMIT 1';

function check(ok, message) {
  if (!ok) throw new InvalidSnapshot(message);
}

function connect(path) {
  let DatabaseSync;
  try { ({ DatabaseSync } = createRequire(import.meta.url)('node:sqlite')); }
  catch (cause) { throw new Error('ECS.open needs node:sqlite (Node 22.13+ or 24+)', { cause }); }
  // Do not change existing file permissions or close a second file descriptor
  // on an existing database (which could release POSIX locks).
  try { closeSync(openSync(path, 'wx', 0o600)); }
  catch (e) { if (e.code !== 'EEXIST') throw e; }
  const db = new DatabaseSync(path);
  try {
    db.exec('PRAGMA busy_timeout=5000');
    const deadline = Date.now() + 5000;
    for (;;) {
      try {
        check(db.prepare('PRAGMA journal_mode=WAL').get().journal_mode === 'wal', 'SQLite WAL unavailable');
        break;
      } catch (error) {
        // Concurrent first opens can race the SQLite lock upgrade.
        if (error.errcode !== 5 || Date.now() >= deadline) throw error;
        Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 10);
      }
    }
    db.exec('PRAGMA synchronous=FULL; CREATE TABLE IF NOT EXISTS slab_journal (' +
      'session TEXT NOT NULL, revision INTEGER NOT NULL, snapshot TEXT NOT NULL, sha256 TEXT NOT NULL,' +
      ' PRIMARY KEY(session, revision)) WITHOUT ROWID');
    return db;
  } catch (error) { db.close(); throw error; }
}

function head(db, session) {
  const row = db.prepare(latest).get(session);
  if (!row) return { revision: 0, sha256: null };
  check(positive(row.revision) && typeof row.snapshot === 'string' && digest(row.snapshot) === row.sha256,
    'Invalid journal revision or checksum mismatch');
  return row;
}

function portable(doc) {
  // The signed wire format uses these separators for pins and trace text.
  const id = key => typeof key === 'string' && key.trim() && !/@r|[,\[\]|\r\n]/u.test(key);
  for (const group of [doc.facts, doc.invariants, doc.claims, doc.hypotheses]) {
    for (const node of group) check(id(node.id), 'Reserved delimiter in durable node ID');
  }
  for (const c of doc.claims) {
    check(!/[\r\n]/u.test(c.claim), 'Durable claims must be single lines');
    check(Number.isFinite(c.confidence ?? 1) && (c.confidence ?? 1) >= 0 && (c.confidence ?? 1) <= 1,
      'Confidence must be within [0,1]');
  }
  for (const h of doc.hypotheses) {
    check(typeof h.description === 'string' && !/[\r\n]| \| trace=/u.test(h.description),
      'Use a single-line hypothesis description and a separate trace');
    if (h.status === 'FALSIFIED') {
      check(typeof h.falsifying_trace === 'string' && h.falsifying_trace.trim(), 'Missing falsifying trace');
    }
  }
  return doc;
}

function snapshot(mem, previous, revision) {
  const { graph: g, slab: s, planner } = mem;
  // A writer may not understand another SDK's LODs. Preserve them on
  // unchanged nodes; an edit invalidates summaries computed from old text.
  const extra = node => {
    const old = previous.get(node.id);
    if (!old || old.rev === node.rev) return old;
    const { lods, lod_slices, tokens, summary, contract_slice, stale_causes, ...other } = old;
    return other;
  };
  return {
    version: 1, session: mem.sessionId, revision, budget_tokens: mem.budgetTokens, page_size: planner.pageSize,
    cache_salt: planner.cacheSalt, tokenizer: mem.tokenizer.id, profile: mem._profile,
    facts: g.facts().map(f => ({ ...extra(f), id: f.id, rev: f.rev, content: f.content, source_hash: f.sourceHash,
      tags: f.tags, summary: f.summary })),
    invariants: g.invariants().map(i => ({ ...extra(i), id: i.id, rev: i.rev, predicate_desc: i.predicateDesc,
      pin_hash: digest(i.predicateDesc), tags: i.tags })),
    hypotheses: g.hypotheses().map(h => ({ id: h.id, rev: h.rev, status: h.status, description: h.description,
      falsifying_trace: h.falsifyingTrace, evidence_refs: h.evidenceRefs })),
    claims: g.claims().map(c => ({ id: c.id, rev: c.rev, status: c.status, claim: c.claim,
      requires: c.requires, stale_causes: c.staleCauses, confidence: c.confidence })),
    runtime: {
      sdk: 'node', l0: s._l0, l1: s._l1Records, tail: s._tail, live: [...s._live], retired: [...s._retired],
      staged: s._staged, dead: s._deadTokens, tax: s._cumulativeDeadTax, turn: s._turnIndex,
      compactions: s._compactions, previous_ids: [...s._previousIds], last_hashes: planner.lastHashes,
      frozen_blocks: s._frozenBlocks, invalidation_ns: Object.fromEntries(g._invalidationNS),
    },
  };
}

function hydrate(mem, doc) {
  const { graph: g, slab: s } = mem;
  const previous = new Map();
  function register(n) {
    check(positive(n.rev) && !previous.has(n.id), 'Invalid revision or duplicate node');
    previous.set(n.id, n);
  }
  for (const f of doc.facts) {
    register(f);
    check(digest(f.content) === f.source_hash, 'Invalid fact digest');
    g.upsertFact(f.id, f.content, { rev: f.rev, tags: f.tags, summary: f.summary ?? f.lods?.[0]?.content });
  }
  for (const i of doc.invariants) {
    register(i);
    check(digest(i.predicate_desc) === i.pin_hash && !g.getFact('inv:' + i.id), 'Invalid invariant');
    g.pinInvariant(i.id, i.predicate_desc, { tags: i.tags });
    g._invariants.set(i.id, Object.freeze({ ...g.getInvariant(i.id), rev: i.rev }));
  }
  for (const h of doc.hypotheses) {
    register(h);
    const node = g.recordHypothesis({ id: h.id, status: h.status, evidenceRefs: h.evidence_refs,
      falsifyingTrace: h.falsifying_trace, description: h.description });
    g._hypotheses.set(h.id, Object.freeze({ ...node, rev: h.rev }));
  }
  // Insert without promoting stale references. Claims need not arrive in
  // topological order; validate direct pins after all parents are present.
  for (const c of doc.claims) {
    register(c);
    check(c.status === 'VALID' || c.status === 'STALE', 'Invalid claim status');
    const n = g.addClaim(c.id, c.claim, c.requires, { status: 'STALE', confidence: c.confidence });
    const causes = (c.stale_causes ?? []).map(r => Object.freeze([...r]));
    g._claims.set(c.id, Object.freeze({ ...n, rev: c.rev, status: c.status, staleCauses: Object.freeze(causes) }));
  }
  for (const c of g.claims()) {
    for (const [id, rev] of c.requires) check(rev <= g.currentRevision(id), 'Missing or future dependency');
    if (c.status === 'VALID') g._validateDependencies(c.requires);
  }
  const rt = doc.runtime;
  check(typeof rt.sdk === 'string' && rt.sdk, 'Missing runtime');
  if (rt.sdk === 'node') {
    check(typeof rt.l0 === 'string' && [rt.l1, rt.tail, rt.live, rt.retired, rt.staged, rt.last_hashes].every(Array.isArray)
      && [rt.dead, rt.tax, rt.turn, rt.compactions].every(x => Number.isSafeInteger(x) && x >= 0),
      'Invalid prompt state');
    Object.assign(s, { _l0: rt.l0, _l1Records: rt.l1, _tail: rt.tail, _live: new Map(rt.live),
      _retired: new Map(rt.retired), _staged: rt.staged, _deadTokens: rt.dead,
      _cumulativeDeadTax: rt.tax, _turnIndex: rt.turn, _compactions: rt.compactions,
      _previousIds: checkedTokenIds(rt.previous_ids) });
    const hashes = mem.planner.blockHashes(s._previousIds);
    check(hashes.length === rt.last_hashes.length && hashes.every((h, i) => h === rt.last_hashes[i]),
      'Invalid previous block hashes');
    mem.planner.lastHashes = hashes;
  } else {
    // Different SDKs render different prompts. Carry graph revisions across
    // the boundary but never count the prior renderer's blocks as hits.
    for (const f of g.facts()) {
      s._retired.set(f.id, f.rev - 1);
      s.put(f.id, f.content);
    }
  }
  mem._profile = doc.profile;
  return previous;
}

function materialize(Type, row, opts) {
  let doc;
  if (row.revision) {
    try { doc = JSON.parse(row.snapshot); }
    catch (cause) { throw new InvalidSnapshot('Invalid journal JSON', { cause }); }
    check(doc?.version === 1 && doc.revision === row.revision && doc.session === opts.sessionId
      && positive(doc.budget_tokens) && positive(doc.page_size) && typeof doc.cache_salt === 'string',
      'Inconsistent journal header or unsupported version');
    for (const [key, name] of [['pageSize', 'page_size'], ['budgetTokens', 'budget_tokens'], ['cacheSalt', 'cache_salt']]) {
      if (opts[key] !== undefined && opts[key] !== doc[name]) throw new Error('Cannot change ' + key + ' for this session');
      opts[key] = doc[name];
    }
    if (!opts.tokenizer && doc.tokenizer === 'byte') opts.tokenizer = new ByteTokenizer();
    opts.tokenizer ??= new CodeTokenizer();
    if (opts.tokenizer.id !== doc.tokenizer) throw new Error('Tokenizer mismatch; supply the original codec');
  }
  const mem = new Type(opts);
  if (typeof mem.tokenizer.id !== 'string' || !mem.tokenizer.id.trim()) throw new TypeError('Durable tokenizer needs a stable id');
  if (!positive(mem.budgetTokens) || typeof mem.planner.cacheSalt !== 'string') throw new TypeError('Invalid store options');
  let previous = new Map();
  if (doc) {
    try { previous = hydrate(mem, portable(doc)); }
    catch (cause) { throw new InvalidSnapshot('Invalid journal state: ' + cause.message, { cause }); }
  }
  return { mem, previous };
}

export function openStore(Type, path, opts = {}) {
  if (typeof path !== 'string' || !path || path.includes('\0') || path === ':memory:') throw new TypeError('Expected database file');
  const sessionId = opts.sessionId ?? 'root';
  if (typeof sessionId !== 'string' || !sessionId.trim() || sessionId.includes('\0') || opts.frozenBlocks !== undefined) {
    throw new TypeError('Expected a session ID and default boot block');
  }
  path = resolve(path);
  const db = connect(path);
  try {
    const row = head(db, sessionId);
    const { mem, previous } = materialize(Type, row, { ...opts, sessionId });
    mem._store = { db, path, previous, revision: row.revision, checksum: row.sha256 };
    return mem;
  } catch (error) { db.close(); throw error; }
}

export function refresh(mem) {
  const st = mem._store;
  if (!st) return 0;
  if (!st.db || mem._busy) throw new Error('Closed database or transaction in progress');
  const row = head(st.db, mem.sessionId);
  check(row.revision > st.revision || (row.revision === st.revision && row.sha256 === st.checksum), 'Journal changed in place');
  if (row.revision !== st.revision) {
    const next = materialize(mem.constructor, row, { sessionId: mem.sessionId, tokenizer: mem.tokenizer });
    Object.assign(mem, next.mem);
    Object.assign(st, { previous: next.previous, revision: row.revision, checksum: row.sha256 });
  }
  return st.revision;
}

function append(tx, st, changed) {
  const rev = st.revision + 1;
  const raw = changed && JSON.stringify(portable(snapshot(tx, st.previous, rev)), (_, value) => {
    check(typeof value !== 'string' || value.isWellFormed(), 'Invalid Unicode in durable state');
    return value;
  });
  const sum = changed && digest(raw);
  const db = st.db;
  if (changed) db.exec('BEGIN IMMEDIATE');
  try {
    const current = head(db, tx.sessionId);
    if (current.revision !== st.revision) throw new StoreConflict('Journal revision conflict. Refresh and recheck inputs.');
    check(current.sha256 === st.checksum, 'Journal changed in place');
    if (changed) {
      const write = db.prepare('INSERT INTO slab_journal(session,revision,snapshot,sha256) VALUES(?,?,?,?)');
      check(write.run(tx.sessionId, rev, raw, sum).changes === 1, 'Expected exactly one append');
      db.exec('COMMIT');
      st.revision = rev;
      st.checksum = sum;
    }
  } catch (error) {
    if (changed) { try { db.exec('ROLLBACK'); } catch { /* SQLite already rolled back. */ } }
    throw error;
  }
}

// Clone mutable collections only. The API's graph nodes and records are immutable.
function copy(src) {
  const clone = obj => Object.assign(Object.create(Object.getPrototypeOf(obj)), obj);
  const tx = clone(src);
  tx._journalPath = src.storePath;
  delete tx._store;
  delete tx._busy;
  tx.graph = clone(src.graph);
  for (const k of ['_facts', '_claims', '_hypotheses', '_invariants']) tx.graph[k] = new Map(src.graph[k]);
  tx.graph._dependents = new Map([...src.graph._dependents].map(([id, set]) => [id, new Set(set)]));
  tx.slab = clone(src.slab);
  // Measurements belong to one durable revision. Nested work inherits a
  // copy so an aborted inner transaction cannot leak observations.
  if (tx._journalPath) {
    tx.graph._invalidationNS = new Map(src._store ? [] : src.graph._invalidationNS);
    if (src._store) delete tx.slab._frozenBlocks;
  }
  for (const k of ['_live', '_retired']) tx.slab[k] = new Map(src.slab[k]);
  for (const k of ['_l1Records', '_tail', '_staged']) tx.slab[k] = src.slab[k].slice();
  tx.planner = clone(src.planner);
  return tx;
}

function changed(a, b) {
  if (a.slab._turnIndex !== b.slab._turnIndex) return true;
  for (const k of ['_facts', '_claims', '_hypotheses', '_invariants']) {
    const m = a.graph[k], n = b.graph[k];
    if (m.size !== n.size) return true;
    for (const [id, node] of m) if (n.get(id) !== node) return true;
  }
  return false;
}

export function transaction(mem, fn) {
  if (mem._busy || (mem._store && !mem._store.db)) throw new Error('Closed database or transaction in progress');
  const tx = copy(mem);
  const finish = result => {
    const dirty = changed(mem, tx);
    if (mem._store) append(tx, mem._store, dirty);
    if (dirty) {
      // Do not let a retained transaction handle mutate the committed snapshot.
      const after = copy(tx);
      Object.assign(mem.graph, after.graph);
      Object.assign(mem.slab, after.slab);
      Object.assign(mem.planner, after.planner);
    }
    return result;
  };
  mem._busy = true;
  let async = false;
  try {
    const result = fn(tx);
    if (result && typeof result.then === 'function') {
      async = true;
      return Promise.resolve(result).then(finish).finally(() => { mem._busy = false; });
    }
    return finish(result);
  } finally {
    if (!async) mem._busy = false;
  }
}
