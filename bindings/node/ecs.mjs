// ECS (Epistemic Causal Slab) for Node.js. Zero dependencies, pure ESM.
//
// Mirrors the Python `ecs` package: a causal belief graph with transitive
// invalidation and negative memory, an append-only prefix-stable slab, a
// chained-hash KV block planner, a handover capsule compiler and provider
// payload adapters. Signed handover counts retain their UTF-8 byte format.
import { openStore, refresh, transaction } from './journal.mjs';
export { InvalidSnapshot, StoreConflict } from './journal.mjs';
import { syncFiles, recordTest } from './repo.mjs';
import { createHash } from 'node:crypto';
import { CodeTokenizer, checkedTokenIds } from './tokenizer.mjs';
export { ByteTokenizer, CodeTokenizer } from './tokenizer.mjs';

export const DEFAULT_MODEL = 'ibm-granite/granite-4.2-3b';
export const CLAIM_VALID = 'VALID';
export const CLAIM_STALE = 'STALE';
export const HYPOTHESIS_OPEN = 'OPEN';
export const HYPOTHESIS_CONFIRMED = 'CONFIRMED';
export const HYPOTHESIS_FALSIFIED = 'FALSIFIED';

const encoder = new TextEncoder();

/** Byte tokenizer: one token per UTF-8 byte. */
export function byteTokens(text) {
  return encoder.encode(String(text)).length;
}

export function sha256Hex(...parts) {
  const h = createHash('sha256');
  for (const part of parts) h.update(part);
  return h.digest('hex');
}

function requireId(value, name) {
  if (typeof value !== 'string' || !value.trim()) throw new TypeError(`${name} must be a non-empty string`);
  return value;
}

function requireRev(value, name) {
  if (!Number.isInteger(value) || value < 1) throw new RangeError(`${name} must be an integer >= 1`);
  return value;
}

// ---------------------------------------------------------------------------
// EpistemicGraph
// ---------------------------------------------------------------------------

export class EpistemicGraph {
  constructor() {
    this._facts = new Map();
    this._invariants = new Map();
    this._hypotheses = new Map();
    this._claims = new Map();
    this._dependents = new Map();
  }

  nodeKind(id) {
    if (this._facts.has(id)) return 'fact';
    if (this._invariants.has(id)) return 'invariant';
    if (this._hypotheses.has(id)) return 'hypothesis';
    if (this._claims.has(id)) return 'claim';
    return null;
  }

  _claimKind(id, kind) {
    const existing = this.nodeKind(id);
    if (existing !== null && existing !== kind) {
      throw new Error(`node id ${JSON.stringify(id)} already registered as ${existing}`);
    }
  }

  currentRevision(id) {
    const node = this._facts.get(id) ?? this._invariants.get(id) ?? this._hypotheses.get(id) ?? this._claims.get(id);
    return node ? node.rev : null;
  }

  /** Insert or advance a fact. Identical content is a no-op; changed content advances the revision. */
  upsertFact(id, content, { summary, tags = [], rev } = {}) {
    requireId(id, 'fact id');
    if (typeof content !== 'string' || !content) throw new TypeError('fact content must be a non-empty string');
    if (id.startsWith('inv:') && this._invariants.has(id.slice(4))) throw new Error('Fact would shadow an invariant');
    this._claimKind(id, 'fact');
    const old = this._facts.get(id) ?? null;
    const sourceHash = sha256Hex(content);
    if (old && rev === undefined && old.sourceHash === sourceHash && (summary === undefined || summary === old.summary)) {
      return receipt(id, old.rev, old.rev, [], []);
    }
    const newRev = rev === undefined ? (old ? old.rev + 1 : 1) : requireRev(rev, 'fact rev');
    if (old && newRev <= old.rev) {
      throw new Error(`fact ${JSON.stringify(id)} revision must strictly increase (${newRev} <= ${old.rev})`);
    }
    const node = Object.freeze({
      id, rev: newRev, content, summary: summary ?? firstLine(content), sourceHash, tags: Object.freeze([...tags]),
    });
    this._facts.set(id, node);
    if (!old) return receipt(id, null, newRev, [], []);
    return this._propagate(id, old.rev, newRev);
  }

  removeFact(id) {
    const old = this._facts.get(id);
    if (!old) throw new Error(`unknown fact ${JSON.stringify(id)}`);
    this._facts.delete(id);
    return this._propagate(id, old.rev, null);
  }

  pinInvariant(id, predicateDesc, { tags = [] } = {}) {
    requireId(id, 'invariant id');
    requireId(predicateDesc, 'predicateDesc');
    if (this._facts.has('inv:' + id)) throw new Error('Invariant would shadow a fact');
    this._claimKind(id, 'invariant');
    const old = this._invariants.get(id) ?? null;
    if (old && old.predicateDesc === predicateDesc) return receipt(id, old.rev, old.rev, [], []);
    const node = Object.freeze({ id, rev: old ? old.rev + 1 : 1, predicateDesc, tags: Object.freeze([...tags]) });
    this._invariants.set(id, node);
    if (!old) return receipt(id, null, node.rev, [], []);
    return this._propagate(id, old.rev, node.rev);
  }

  /** Record a hypothesis node; refuses to silently re-open a FALSIFIED dead end. */
  recordHypothesis({ id, status = HYPOTHESIS_OPEN, evidenceRefs = [], falsifyingTrace = null, description = '' }) {
    requireId(id, 'hypothesis id');
    if (![HYPOTHESIS_OPEN, HYPOTHESIS_CONFIRMED, HYPOTHESIS_FALSIFIED].includes(status)) {
      throw new RangeError(`unknown hypothesis status ${status}`);
    }
    if (status === HYPOTHESIS_FALSIFIED && !falsifyingTrace) throw new TypeError('a FALSIFIED hypothesis needs a falsifyingTrace');
    this._claimKind(id, 'hypothesis');
    const old = this._hypotheses.get(id) ?? null;
    if (old && old.status === HYPOTHESIS_FALSIFIED && status !== HYPOTHESIS_FALSIFIED) {
      throw new Error(`hypothesis ${JSON.stringify(id)} is FALSIFIED in the RuledOut ledger; cannot re-open or confirm`);
    }
    const node = Object.freeze({
      id, status, evidenceRefs: freezeRefs(evidenceRefs), falsifyingTrace, description, rev: old ? old.rev + 1 : 1,
    });
    this._hypotheses.set(id, node);
    if (old) this._propagate(id, old.rev, node.rev);
    return node;
  }

  proposeHypothesis(id, description, { evidence = [] } = {}) {
    return this.recordHypothesis({ id, status: HYPOTHESIS_OPEN, evidenceRefs: evidence, description });
  }

  confirmHypothesis(id, { evidence = [] } = {}) {
    const old = this._hypotheses.get(id);
    if (!old) throw new Error(`unknown hypothesis ${JSON.stringify(id)}`);
    if (old.status === HYPOTHESIS_FALSIFIED) throw new Error(`hypothesis ${JSON.stringify(id)} is FALSIFIED and cannot be confirmed`);
    const refs = evidence.length ? evidence : old.evidenceRefs;
    for (const [depId, reqRev] of refs) {
      const cur = this.currentRevision(depId);
      if (cur !== reqRev) throw new Error(`evidence ref (${depId}, r${reqRev}) does not match live revision r${cur}`);
    }
    return this.recordHypothesis({ id, status: HYPOTHESIS_CONFIRMED, evidenceRefs: refs, description: old.description });
  }

  /** Negative memory: record a dead end with the exact trace that falsified it. */
  ruleOut(id, { falsifyingTrace, description, evidence } = {}) {
    requireId(falsifyingTrace, 'falsifyingTrace');
    const old = this._hypotheses.get(id) ?? null;
    return this.recordHypothesis({
      id,
      status: HYPOTHESIS_FALSIFIED,
      evidenceRefs: evidence && evidence.length ? evidence : (old ? old.evidenceRefs : []),
      falsifyingTrace,
      description: description ?? (old ? old.description : ''),
    });
  }

  isRuledOut(id) {
    const h = this._hypotheses.get(id);
    return Boolean(h && h.status === HYPOTHESIS_FALSIFIED);
  }

  _validateDependencies(requires) {
    for (const [depId, reqRev] of requires) {
      const cur = this.currentRevision(depId);
      if (cur === null) throw new Error(`missing dependency ${JSON.stringify(depId)}`);
      if (cur !== reqRev) throw new Error(`stale dependency ${JSON.stringify(depId)}: requires r${reqRev}, live is r${cur}`);
      const depClaim = this._claims.get(depId);
      if (depClaim && depClaim.status === CLAIM_STALE) throw new Error(`dependency claim ${JSON.stringify(depId)} is currently STALE`);
      if (this.isRuledOut(depId)) throw new Error(`dependency hypothesis ${JSON.stringify(depId)} is FALSIFIED in RuledOut ledger`);
    }
  }

  _createsCycle(claimId, requires) {
    const targets = new Set(requires.map(([d]) => d));
    if (targets.has(claimId)) return true;
    const seen = new Set();
    const queue = [claimId];
    while (queue.length) {
      const cur = queue.shift();
      for (const next of this._dependents.get(cur) ?? []) {
        if (targets.has(next)) return true;
        if (!seen.has(next)) { seen.add(next); queue.push(next); }
      }
    }
    return false;
  }

  /** Register a derived claim pinned to exact live upstream revisions. */
  addClaim(id, claim, requires, { status = CLAIM_VALID, confidence = 1 } = {}) {
    requireId(id, 'claim id');
    requireId(claim, 'claim text');
    if (![CLAIM_VALID, CLAIM_STALE].includes(status)) throw new RangeError(`unknown claim status ${status}`);
    const refs = freezeRefs(requires);
    if (!refs.length) throw new Error(`claim ${JSON.stringify(id)} must depend on at least one node`);
    this._claimKind(id, 'claim');
    const old = this._claims.get(id) ?? null;
    if (status === CLAIM_VALID) this._validateDependencies(refs);
    if (this._createsCycle(id, refs)) throw new Error(`claim ${JSON.stringify(id)} introduces a causal dependency cycle`);
    if (old) this._unregisterEdges(old);
    const node = Object.freeze({ id, rev: old ? old.rev + 1 : 1, claim, requires: refs, status, staleCauses: Object.freeze([]), confidence });
    this._claims.set(id, node);
    for (const [depId] of refs) {
      if (!this._dependents.has(depId)) this._dependents.set(depId, new Set());
      this._dependents.get(depId).add(id);
    }
    if (old) this._propagate(id, old.rev, node.rev);
    return node;
  }

  reverifyClaim(id, claim, requires) {
    if (!this._claims.has(id)) throw new Error(`unknown claim ${JSON.stringify(id)}`);
    return this.addClaim(id, claim, requires, { status: CLAIM_VALID, confidence: this._claims.get(id).confidence });
  }

  _unregisterEdges(old) {
    for (const [depId] of old.requires) {
      const bucket = this._dependents.get(depId);
      if (bucket) {
        bucket.delete(old.id);
        if (!bucket.size) this._dependents.delete(depId);
      }
    }
  }

  // Same semantics as context_mmu.epistemic.EpistemicGraph._propagate_invalidation.
  _propagate(rootId, oldRev, newRev) {
    const started = this._invalidationNS && process.hrtime.bigint();
    const order = [];
    const seen = new Set();
    const edges = [];
    const queue = [[rootId, newRev]];
    while (queue.length) {
      const [srcId, srcNewRev] = queue.shift();
      for (const claimId of [...(this._dependents.get(srcId) ?? [])].sort()) {
        const claim = this._claims.get(claimId);
        if (!claim) continue;
        const causes = claim.staleCauses.map(c => [...c]);
        let triggered = false;
        for (const [depId, reqRev] of claim.requires) {
          if (depId !== srcId) continue;
          const upClaim = this._claims.get(depId);
          const upStale = Boolean(upClaim && upClaim.status === CLAIM_STALE);
          const upRuledOut = this.isRuledOut(depId);
          if (srcNewRev === null || reqRev !== srcNewRev || upStale || upRuledOut) {
            const observed = srcNewRev === null ? 0 : (upStale || upRuledOut ? -1 : srcNewRev);
            if (!causes.some(c => c[0] === depId && c[1] === reqRev && c[2] === observed)) causes.push([depId, reqRev, observed]);
            triggered = true;
          }
        }
        if (triggered) {
          edges.push([srcId, claimId]);
          const wasStale = claim.status === CLAIM_STALE;
          const updated = Object.freeze({ ...claim, status: CLAIM_STALE, staleCauses: Object.freeze(causes.map(c => Object.freeze(c))) });
          this._claims.set(claimId, updated);
          if (!seen.has(claimId)) {
            seen.add(claimId);
            order.push(claimId);
            queue.push([claimId, updated.rev]);
          } else if (!wasStale) {
            queue.push([claimId, updated.rev]);
          }
        }
      }
    }
    if (this._invalidationNS) this._invalidationNS.set(rootId, Number(process.hrtime.bigint() - started));
    return receipt(rootId, oldRev, newRev, order, edges);
  }

  /** True when the claim and all transitive dependencies are live, valid and not ruled out. */
  isClaimFresh(id) {
    const live = this._claims.get(id);
    if (!live || live.status !== CLAIM_VALID) return false;
    const seen = new Set([id]);
    const queue = [live];
    while (queue.length) {
      const cur = queue.shift();
      if (cur.status !== CLAIM_VALID) return false;
      for (const [depId, reqRev] of cur.requires) {
        if (this.currentRevision(depId) !== reqRev || this.isRuledOut(depId)) return false;
        const dep = this._claims.get(depId);
        if (dep) {
          if (dep.status !== CLAIM_VALID) return false;
          if (!seen.has(depId)) { seen.add(depId); queue.push(dep); }
        }
      }
    }
    return true;
  }

  getFact(id) { return this._facts.get(id) ?? null; }
  getInvariant(id) { return this._invariants.get(id) ?? null; }
  getHypothesis(id) { return this._hypotheses.get(id) ?? null; }
  getClaim(id) { return this._claims.get(id) ?? null; }
  facts() { return sortedValues(this._facts); }
  invariants() { return sortedValues(this._invariants); }
  hypotheses() { return sortedValues(this._hypotheses); }
  claims() { return sortedValues(this._claims); }
  ruledOut() { return this.hypotheses().filter(h => h.status === HYPOTHESIS_FALSIFIED); }
  openHypotheses() { return this.hypotheses().filter(h => h.status === HYPOTHESIS_OPEN); }
  validClaims() { return this.claims().filter(c => this.isClaimFresh(c.id)); }
  staleClaims() { return this.claims().filter(c => c.status === CLAIM_STALE); }

  /** Stale claims in dependency (topological) order. */
  staleCone() {
    const stale = new Map(this.staleClaims().map(c => [c.id, c]));
    const indegree = new Map([...stale.keys()].map(id => [id, 0]));
    for (const c of stale.values()) {
      for (const depId of new Set(c.requires.map(([d]) => d))) {
        if (stale.has(depId)) indegree.set(c.id, indegree.get(c.id) + 1);
      }
    }
    let ready = [...indegree].filter(([, d]) => d === 0).map(([id]) => id);
    const out = [];
    while (ready.length) {
      const wave = ready.sort((a, b) => Buffer.compare(Buffer.from(a), Buffer.from(b)));
      ready = [];
      for (const id of wave) {
        out.push(id);
        for (const child of this._dependents.get(id) ?? []) {
          if (!stale.has(child)) continue;
          indegree.set(child, indegree.get(child) - 1);
          if (indegree.get(child) === 0) ready.push(child);
        }
      }
    }
    return out;
  }
}

function receipt(changedNodeId, oldRev, newRev, invalidatedClaimIds, invalidatedEdges) {
  return Object.freeze({
    changedNodeId, oldRev, newRev,
    invalidatedClaimIds: Object.freeze([...invalidatedClaimIds]),
    invalidatedEdges: Object.freeze(invalidatedEdges.map(e => Object.freeze([...e]))),
    staleCount: invalidatedClaimIds.length,
  });
}

function freezeRefs(refs) {
  const seen = new Map();
  for (const ref of refs) {
    if (!Array.isArray(ref) || ref.length !== 2) throw new TypeError('refs must be [id, rev] pairs');
    const id = requireId(ref[0], 'ref id');
    const rev = requireRev(ref[1], 'ref rev');
    if (seen.has(id) && seen.get(id) !== rev) {
      throw new RangeError(`conflicting duplicate dependency revision for ${id}: ${seen.get(id)} vs ${rev}`);
    }
    seen.set(id, rev);
  }
  return Object.freeze([...seen.entries()].map(([id, rev]) => Object.freeze([id, rev])));
}

function sortedValues(map) {
  return [...map.values()].sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
}

function firstLine(text) {
  const line = text.split('\n').find(l => l.trim()) ?? text;
  return line.length > 160 ? `${line.slice(0, 157)}...` : line;
}

// ---------------------------------------------------------------------------
// PrefixStableSlab
// ---------------------------------------------------------------------------

const DEFAULT_BOOT = 'ECS PrefixStableSlab. Later SUPERSEDES deltas override earlier revisions.';

function padTo(tokenizer, prefix, text, pageSize) {
  const rem = checkedTokenIds(tokenizer.encode(prefix + text)).length % pageSize;
  if (!rem) return text;
  const padded = text + ' '.repeat(pageSize - rem);
  // A model codec can merge padding. Avoid adding useless spaces in that case.
  return checkedTokenIds(tokenizer.encode(prefix + padded)).length % pageSize === 0 ? padded : text;
}

function commonPrefixTokens(a, b) {
  const n = Math.min(a.length, b.length);
  let i = 0;
  while (i < n && a[i] === b[i]) i += 1;
  return i;
}

export class PrefixStableSlab {
  constructor({ pageSize = 64, frozenBlocks = [['slab:boot', DEFAULT_BOOT]], sessionId = 'root', tokenizer = new CodeTokenizer() } = {}) {
    if (!Number.isInteger(pageSize) || pageSize < 1) throw new RangeError('pageSize must be a positive integer');
    this.pageSize = pageSize;
    this.sessionId = sessionId;
    this.tokenizer = tokenizer;
    this._l0 = padTo(tokenizer, '', frozenBlocks.map(([key, content]) => `[${key}]\n${content}\n`).join(''), pageSize);
    this._l1Records = [];
    this._tail = [];
    this._live = new Map(); // key -> { rev, content, tokens }
    this._retired = new Map(); // deleted key -> last revision
    this._staged = [];
    this._deadTokens = 0;
    this._cumulativeDeadTax = 0;
    this._turnIndex = 0;
    this._compactions = 0;
    this._previousIds = new Uint8Array(0);
  }

  _count(text) { return checkedTokenIds(this.tokenizer.encode(text)).length; }

  get frozenL0Tokens() { return this._count(this._l0); }
  get deadTokens() { return this._deadTokens; }
  get compactionCount() { return this._compactions; }
  get liveMutableTokens() { let n = 0; for (const v of this._live.values()) n += v.tokens; return n; }

  _nextRev(key) {
    const staged = this._staged.filter(([, k]) => k === key).length;
    return (this._live.get(key)?.rev ?? this._retiredRev(key)) + staged + 1;
  }

  _retiredRev(key) {
    return this._retired.get(key) ?? 0;
  }

  /** Stage an append-only revision; returns the revision commitTurn() will assign. */
  put(key, content) {
    requireId(key, 'key');
    if (typeof content !== 'string' || !content) throw new TypeError('content must be a non-empty string');
    const rev = this._nextRev(key);
    this._staged.push(['put', key, content]);
    return rev;
  }

  delete(key) {
    requireId(key, 'key');
    if (!this._live.has(key) && !this._staged.some(([op, k]) => op === 'put' && k === key)) {
      throw new Error(`unknown slab key ${JSON.stringify(key)}`);
    }
    const rev = this._nextRev(key);
    this._staged.push(['del', key, null]);
    return rev;
  }

  _l1Text() {
    if (!this._l1Records.length) return '';
    return padTo(this.tokenizer, this._l0, this._l1Records.map(r => r.text).join(''), this.pageSize);
  }

  _compact() {
    this._l1Records = [...this._live].map(([key, v]) => ({ key, rev: v.rev, text: `[${key}@r${v.rev}]\n${v.content}\n` }));
    for (const rec of this._l1Records) {
      this._live.set(rec.key, { ...this._live.get(rec.key), tokens: this._count(rec.text) });
    }
    this._tail = [];
    this._deadTokens = 0;
    this._cumulativeDeadTax = 0;
    this._compactions += 1;
  }

  /** Apply staged writes, evaluate break-even compaction and measure prefix reuse against the previous turn. */
  commitTurn(turnText = '', { forceCompact = false } = {}) {
    // Keep staged writes intact if the encoder fails, so a retry cannot
    // duplicate revisions or advance the cache history twice.
    const before = { ...this };
    this._live = new Map(this._live);
    this._retired = new Map(this._retired);
    this._tail = this._tail.slice();
    try {
      return this._commitTurn(turnText, forceCompact);
    } catch (error) {
      Object.assign(this, before);
      throw error;
    }
  }

  _commitTurn(turnText, forceCompact) {
    for (const [op, key, content] of this._staged) {
      const prev = this._live.get(key) ?? null;
      const prevRev = prev ? prev.rev : this._retiredRev(key);
      const rev = prevRev + 1;
      if (prev) this._deadTokens += prev.tokens;
      if (op === 'put') {
        const text = prevRev ? `[SUPERSEDES ${key}@r${prevRev} -> r${rev}]\n${content}\n` : `[${key}@r${rev}]\n${content}\n`;
        const tokens = this._count(text);
        this._tail.push({ key, rev, text });
        this._live.set(key, { rev, content, tokens });
      } else {
        const text = `[TOMBSTONE ${key}@r${prevRev}]\n`;
        this._tail.push({ key, rev, text, tombstone: true });
        this._deadTokens += this._count(text);
        this._live.delete(key);
        this._retired.set(key, rev);
      }
    }
    this._staged = [];
    this._cumulativeDeadTax += this._deadTokens;
    const liveMutable = this.liveMutableTokens;
    let compacted = false;
    let compactionReason = 'none';
    if (forceCompact) {
      compacted = true; compactionReason = 'forced';
    } else if (this._deadTokens > 0 && this._cumulativeDeadTax >= liveMutable) {
      compacted = true; compactionReason = 'break_even';
    }
    if (compacted) this._compact();

    const l1 = this._l1Text();
    const frozenPrefix = this._l0 + l1;
    const tailText = this._tail.map(r => r.text).join('');
    // Turn numbers belong in the receipt. Encoding them before the query
    // would invalidate every block after the same repeated request.
    const turnBlock = turnText ? `[turn]\n${turnText}\n` : '';
    const deltaTail = tailText + turnBlock;
    const renderedPrompt = frozenPrefix + deltaTail;
    const tokens = Uint32Array.from(checkedTokenIds(this.tokenizer.encode(renderedPrompt)));
    const cachedTokens = commonPrefixTokens(tokens, this._previousIds);
    // An encoder may merge the last token into a following record. Count
    // only IDs which survive appending the actual tail to the frozen prefix.
    const frozenEnd = commonPrefixTokens(tokens, checkedTokenIds(this.tokenizer.encode(frozenPrefix)));
    const l0End = Math.min(frozenEnd, commonPrefixTokens(tokens, checkedTokenIds(this.tokenizer.encode(this._l0))));

    const spans = [];
    let cursor = 0;
    const pushSpan = (text, dead) => { const n = this._count(text); spans.push([cursor, cursor + n, dead]); cursor += n; };
    pushSpan(this._l0, false);
    for (const rec of this._l1Records) pushSpan(rec.text, this._live.get(rec.key)?.rev !== rec.rev);
    cursor = frozenEnd;
    for (const rec of this._tail) pushSpan(rec.text, rec.tombstone || this._live.get(rec.key)?.rev !== rec.rev);
    const pageMap = [];
    for (let start = 0, idx = 0; start < tokens.length; start += this.pageSize, idx += 1) {
      const end = Math.min(tokens.length, start + this.pageSize);
      const hasDead = spans.some(([s, e, dead]) => dead && s < end && e > start);
      let state;
      if (compacted && start >= l0End) state = 'COMPACTED_WRITE';
      else if (end <= cachedTokens) state = hasDead ? 'SUPERSEDED' : 'CACHED';
      else state = 'APPEND_DELTA';
      pageMap.push(Object.freeze({ pageIndex: idx, tokenStart: start, tokenEnd: end, zone: end <= frozenEnd ? 'FROZEN_PREFIX' : 'DELTA_TAIL', state }));
    }

    this._previousIds = tokens;
    const turnIndex = this._turnIndex;
    this._turnIndex += 1;
    return Object.freeze({
      turnIndex,
      compacted,
      compactionReason,
      renderedPrompt,
      l0Prefix: this._l0,
      l1Snapshot: l1,
      frozenPrefix,
      deltaTail,
      promptTokens: tokens.length,
      cachedTokens,
      prefillTokens: tokens.length - cachedTokens,
      prefixReusePct: tokens.length ? Math.round((cachedTokens / tokens.length) * 10000) / 100 : 0,
      frozenPrefixTokens: frozenEnd,
      deadTokens: this._deadTokens,
      liveMutableTokens: this.liveMutableTokens,
      pageMap: Object.freeze(pageMap),
    });
  }
}

// ---------------------------------------------------------------------------
// KVBlockTablePlanner
// ---------------------------------------------------------------------------

export function kvVramBytesEstimate(blocks, { pageSize = 64, numLayers = 32, numKvHeads = 8, headDim = 128, dtypeBytes = 2 } = {}) {
  return blocks * pageSize * 2 * numLayers * numKvHeads * headDim * dtypeBytes;
}

/**
 * Chained block hashes in the style of paged-attention prefix caches:
 * H_-1 = sha256("ecs-kv-root" + cacheSalt), H_i = sha256(hex(H_{i-1}) || uint32le(token ids of block i)).
 * Same encoding as the Python ecs.KVBlockTablePlanner, so both SDKs produce identical block IDs.
 * Only full blocks are hashed; a trailing partial block is never reusable.
 */
function uint32le(tokens) {
  const out = new Uint8Array(tokens.length * 4);
  const view = new DataView(out.buffer);
  for (let i = 0; i < tokens.length; i += 1) view.setUint32(i * 4, tokens[i], true);
  return out;
}

export class KVBlockTablePlanner {
  constructor({ pageSize = 64, cacheSalt = '', tokenizer = new CodeTokenizer() } = {}) {
    if (!Number.isInteger(pageSize) || pageSize < 1) throw new RangeError('pageSize must be a positive integer');
    this.pageSize = pageSize;
    this.cacheSalt = cacheSalt;
    this.tokenizer = tokenizer;
    this.rootHash = sha256Hex(`ecs-kv-root${cacheSalt}`);
    this.lastHashes = [];
  }

  blockHashes(prompt) {
    const tokens = checkedTokenIds(typeof prompt === 'string' ? this.tokenizer.encode(prompt) : prompt);
    const hashes = [];
    let prev = this.rootHash;
    for (let start = 0; start + this.pageSize <= tokens.length; start += this.pageSize) {
      prev = sha256Hex(prev, uint32le(tokens.subarray(start, start + this.pageSize)));
      hashes.push(prev);
    }
    return hashes;
  }

  /**
   * reusedVramBlocks: prefix-contiguous blocks whose hash matches the previous plan at the same index.
   * pinnedVramBlocks: the reused blocks that lie wholly inside the frozen prefix (all reused blocks when frozenTokens is omitted).
   */
  plan(prompt, previousHashes = this.lastHashes, { frozenTokens } = {}) {
    const tokens = checkedTokenIds(typeof prompt === 'string' ? this.tokenizer.encode(prompt) : prompt);
    const blockHashes = this.blockHashes(tokens);
    let reused = 0;
    while (reused < blockHashes.length && reused < previousHashes.length && blockHashes[reused] === previousHashes[reused]) reused += 1;
    const totalBlocks = Math.ceil(tokens.length / this.pageSize);
    const frozenBlocks = frozenTokens === undefined ? reused : Math.floor(frozenTokens / this.pageSize);
    const pinned = Math.min(reused, Math.max(0, frozenBlocks));
    this.lastHashes = blockHashes;
    return Object.freeze({
      blockHashes: Object.freeze(blockHashes),
      totalBlocks,
      totalTokens: tokens.length,
      partialTailTokens: tokens.length % this.pageSize,
      fullBlocks: blockHashes.length,
      pinnedVramBlocks: pinned,
      reusedVramBlocks: reused,
      newlyAllocatedBlocks: totalBlocks - reused,
      reusePct: totalBlocks ? Math.round((reused / totalBlocks) * 10000) / 100 : 0,
    });
  }

  kvVramBytesEstimate(blocks, opts = {}) {
    return kvVramBytesEstimate(blocks, { ...opts, pageSize: this.pageSize });
  }
}

// ---------------------------------------------------------------------------
// Handover capsule
// ---------------------------------------------------------------------------

export function compileHandoverCapsule(graph, {
  budgetTokens = 2048, nextAction = null, expectedSignal = 'passes check', falsifiesIf = 'fails check',
  targetHypothesisId = null, capsuleId = 'capsule-ecs',
} = {}) {
  const header = `[HANDOVER_CAPSULE ${capsuleId}]\n`;
  const probe = nextAction
    ? Object.freeze({ probeId: `probe:${capsuleId}`, action: nextAction, expectedSignal, falsifiesIf, targetHypothesisId })
    : null;
  const probeLine = probe ? `NEXT_PROBE: ${probe.action} | expect: ${probe.expectedSignal} | falsified if: ${probe.falsifiesIf}\n` : '';
  const invariants = graph.invariants();
  const pinned = invariants.map(i => `INVARIANT ${i.id}@r${i.rev}: ${i.predicateDesc}\n`).join('');
  let total = byteTokens(header) + byteTokens(pinned) + byteTokens(probeLine);
  if (total > budgetTokens) throw new RangeError(`invariants and probe need ${total} tokens, over the ${budgetTokens} budget`);
  const lines = [];
  const take = line => {
    const n = byteTokens(line);
    if (total + n > budgetTokens) return false;
    total += n; lines.push(line); return true;
  };
  const ruledOut = graph.ruledOut().filter(h => take(`RULED_OUT ${h.id}: ${h.description || h.id} | trace: ${h.falsifyingTrace}\n`));
  const liveFacts = graph.facts().filter(f => take(`FACT ${f.id}@r${f.rev}: ${f.summary}\n`)).map(f => Object.freeze({ id: f.id, rev: f.rev, summary: f.summary }));
  const validClaims = graph.validClaims().filter(c => take(`CLAIM ${c.id}@r${c.rev}: ${c.claim}\n`));
  const staleInvalidatedIds = graph.staleClaims().map(c => c.id);
  const staleLine = staleInvalidatedIds.length ? `STALE_WITHHELD: ${staleInvalidatedIds.join(', ')}\n` : '';
  if (staleLine) take(staleLine);
  const renderedPrompt = header + pinned + lines.join('') + probeLine;
  return Object.freeze({
    capsuleId,
    budgetTokens,
    totalTokens: byteTokens(renderedPrompt),
    invariants: Object.freeze(invariants),
    ruledOut: Object.freeze(ruledOut),
    liveFacts: Object.freeze(liveFacts),
    factRevisions: Object.freeze(Object.fromEntries(graph.facts().map(f => [f.id, f.rev]))),
    validClaims: Object.freeze(validClaims),
    staleInvalidatedIds: Object.freeze(staleInvalidatedIds),
    nextProbe: probe,
    renderedPrompt,
    capsuleHash: sha256Hex(renderedPrompt),
  });
}

// ---------------------------------------------------------------------------
// ECS facade
// ---------------------------------------------------------------------------

export class ECS {
  constructor({ sessionId = 'root', budgetTokens = 8192, pageSize = 64, frozenBlocks, cacheSalt = '', tokenizer = new CodeTokenizer() } = {}) {
    this.sessionId = requireId(sessionId, 'sessionId');
    this.budgetTokens = budgetTokens;
    this.graph = new EpistemicGraph();
    this.tokenizer = tokenizer;
    this.slab = new PrefixStableSlab({ pageSize, sessionId, tokenizer, ...(frozenBlocks ? { frozenBlocks } : {}) });
    this.planner = new KVBlockTablePlanner({ pageSize, cacheSalt, tokenizer });
  }

  static open(path, options) { return openStore(this, path, options); }
  get storeRevision() { return this._store?.revision ?? 0; }
  get storePath() { return this._store?.path ?? this._journalPath ?? null; }
  refresh() { return refresh(this); }
  close() {
    if (this._busy) throw new Error('Transaction in progress');
    if (this._store?.db) {
      this._store.db.close();
      this._store.db = null;
    }
  }
  transaction(fn) { return transaction(this, fn); }
  syncFiles(files, options) { return syncFiles(this, files, options); }
  recordTest(name, receipt) { return recordTest(this, name, receipt); }

  _resolveRefs(refs) {
    return refs.map(ref => {
      if (Array.isArray(ref)) return ref;
      const rev = this.graph.currentRevision(ref);
      if (rev === null) throw new Error(`unknown dependency ${JSON.stringify(ref)}`);
      return [ref, rev];
    });
  }

  pinInvariant(id, predicateDesc, opts) {
    if (this._store) return this.transaction(tx => tx.pinInvariant(...arguments));
    return this.graph.pinInvariant(id, predicateDesc, opts);
  }

  observeFact(id, content, { summary, tags } = {}) {
    if (this._store) return this.transaction(tx => tx.observeFact(...arguments));
    const before = this.graph.currentRevision(id);
    const receipt = this.graph.upsertFact(id, content, { summary, tags });
    const rev = this.graph.currentRevision(id);
    const changed = rev !== before;
    if (changed) this.slab.put(id, content);
    return Object.freeze({ receipt, rev, changed });
  }

  deriveClaim(id, claim, { dependsOn, confidence = 1 } = {}) {
    if (this._store) return this.transaction(tx => tx.deriveClaim(...arguments));
    if (!Array.isArray(dependsOn) || !dependsOn.length) throw new TypeError('dependsOn must list at least one dependency');
    return this.graph.addClaim(id, claim, this._resolveRefs(dependsOn), { confidence });
  }

  proposeHypothesis(id, description, { evidence = [] } = {}) {
    if (this._store) return this.transaction(tx => tx.proposeHypothesis(...arguments));
    return this.graph.proposeHypothesis(id, description, { evidence: this._resolveRefs(evidence) });
  }

  confirmHypothesis(id, { evidence = [] } = {}) {
    if (this._store) return this.transaction(tx => tx.confirmHypothesis(...arguments));
    return this.graph.confirmHypothesis(id, { evidence: this._resolveRefs(evidence) });
  }

  ruleOut(id, { falsifyingTrace, description, evidence = [] } = {}) {
    if (this._store) return this.transaction(tx => tx.ruleOut(...arguments));
    return this.graph.ruleOut(id, { falsifyingTrace, description, evidence: this._resolveRefs(evidence) });
  }

  /** Wrap a deterministic tool so each result is ingested as a versioned fact. */
  tool(factId, fn) {
    return (...args) => {
      const out = fn(...args);
      const raw = typeof out === 'string' ? out : (JSON.stringify(out) ?? '');
      this.observeFact(factId, raw || '(empty output)');
      return out;
    };
  }

  _footer() {
    const lines = ['[EPISTEMIC_FOOTER]'];
    for (const i of this.graph.invariants()) lines.push(`INVARIANT ${i.id}@r${i.rev}: ${i.predicateDesc}`);
    for (const h of this.graph.ruledOut()) lines.push(`RULED_OUT ${h.id}: do not retry. ${h.description} | trace: ${h.falsifyingTrace}`);
    for (const c of this.graph.validClaims()) lines.push(`VALID_CLAIM ${c.id}@r${c.rev}: ${c.claim}`);
    const stale = this.graph.staleClaims().map(c => c.id);
    if (stale.length) lines.push(`STALE_WITHHELD (awaiting re-verification): ${stale.join(', ')}`);
    return lines.join('\n');
  }

  stepPrompt({ query = '', includeEpistemicFooter = true } = {}) {
    if (this._store) return this.transaction(tx => tx.stepPrompt(...arguments));
    const parts = [];
    if (includeEpistemicFooter) parts.push(this._footer());
    if (query) parts.push(`[QUERY]\n${query}`);
    const turn = this.slab.commitTurn(parts.join('\n'));
    const kv = this.planner.plan(this.slab._previousIds, this.planner.lastHashes, { frozenTokens: turn.frozenPrefixTokens });
    if (this._journalPath) this.slab._frozenBlocks = Math.floor(turn.frozenPrefixTokens / this.planner.pageSize);
    return Object.freeze({
      sessionId: this.sessionId,
      turnIndex: turn.turnIndex,
      prompt: turn.renderedPrompt,
      l0Prefix: turn.l0Prefix,
      l1Snapshot: turn.l1Snapshot,
      frozenPrefix: turn.frozenPrefix,
      deltaTail: turn.deltaTail,
      blockHashes: kv.blockHashes,
      pageSize: this.planner.pageSize,
      kv: Object.freeze({
        pinned: kv.pinnedVramBlocks, reused: kv.reusedVramBlocks, newlyAllocated: kv.newlyAllocatedBlocks, total: kv.totalBlocks,
        reusedVramBytes: this.planner.kvVramBytesEstimate(kv.reusedVramBlocks),
      }),
      slab: turn,
      validClaims: this.graph.validClaims(),
      staleClaimIds: Object.freeze(this.graph.staleClaims().map(c => c.id)),
      ruledOut: this.graph.ruledOut(),
    });
  }

  staleCone() { return this.graph.staleCone(); }

  _sharedPrefix() {
    const lines = ['[ECS_VERIFY_SHARED_PREFIX]'];
    for (const i of this.graph.invariants()) lines.push(`INVARIANT ${i.id}@r${i.rev}: ${i.predicateDesc}`);
    for (const f of this.graph.facts()) lines.push(`FACT ${f.id}@r${f.rev}:\n${f.content}`);
    return lines.join('\n');
  }

  // Split the remaining cone into the next wave (all upstream claims valid) and quarantined claims.
  _nextWave(remaining, quarantined) {
    const wave = [];
    for (const id of remaining) {
      const claim = this.graph.getClaim(id);
      let ready = true;
      let blocked = false;
      for (const [depId] of claim.requires) {
        if (this.graph.currentRevision(depId) === null || this.graph.isRuledOut(depId) || quarantined.has(depId)) blocked = true;
        const dep = this.graph.getClaim(depId);
        if (dep && dep.status !== CLAIM_VALID) ready = false;
      }
      if (blocked) quarantined.add(id);
      else if (ready) wave.push(id);
    }
    return wave;
  }

  _suffix(id) {
    const c = this.graph.getClaim(id);
    const pinned = c.requires.map(([d, r]) => `${d}@r${r}`).join(', ');
    const live = c.requires.map(([d]) => `${d}@r${this.graph.currentRevision(d)}`).join(', ');
    return `VERIFY ${id}: ${c.claim}\nWAS PINNED TO: ${pinned}\nLIVE NOW: ${live}\nANSWER TRUE OR FALSE.`;
  }

  _applyWave(wave, results, report) {
    if (!Array.isArray(results) || results.length !== wave.length) {
      throw new Error(`verifier returned ${Array.isArray(results) ? results.length : typeof results} results for ${wave.length} claims`);
    }
    wave.forEach((id, i) => {
      const raw = results[i];
      const ok = Array.isArray(raw) ? raw[0] : raw;
      if (typeof ok !== 'boolean') throw new TypeError(`verifier result for ${id} must be a boolean or [boolean, text]`);
      const claim = this.graph.getClaim(id);
      if (ok) {
        if (Array.isArray(raw) && raw[1]) report.reasons[id] = String(raw[1]);
        this.graph.reverifyClaim(id, claim.claim, claim.requires.map(([d]) => [d, this.graph.currentRevision(d)]));
        report.verified.push(id);
      } else {
        const trace = Array.isArray(raw) && raw[1] ? String(raw[1]) : `refuted after ${claim.staleCauses.map(([d, o, n]) => `${d} r${o}->r${n}`).join(', ')}`;
        report.reasons[id] = trace;
        this.graph.ruleOut(`refuted:${id}`, { falsifyingTrace: trace, description: `claim ${id}: ${claim.claim}` });
        report.falsified.push(id);
      }
    });
  }

  _startReport() {
    const cone = this.staleCone();
    return { cone, report: { staleConeSize: cone.length, totalClaims: this.graph.claims().length, prunedValidClaims: this.graph.claims().length - cone.length, verified: [], falsified: [], quarantined: [], waves: [], reasons: {}, batchCalls: 0 } };
  }

  _finish(report, quarantined) {
    report.quarantined = [...quarantined].filter(id => this.graph.getClaim(id)).sort();
    return Object.freeze(report);
  }

  /**
   * Re-verify the stale cone in topological waves. Each wave is ONE batched call:
   * verifierFn(sharedPrefix, suffixes) -> Array<boolean | [boolean, string]>.
   */
  reverifyStale(verifierFn) {
    if (this._store) return this.transaction(tx => tx.reverifyStale(...arguments));
    if (typeof verifierFn !== 'function') throw new TypeError('reverifyStale needs a verifierFn(sharedPrefix, suffixes)');
    const { cone, report } = this._startReport();
    let remaining = cone;
    const quarantined = new Set();
    while (remaining.length) {
      const wave = this._nextWave(remaining, quarantined);
      if (!wave.length) break;
      const results = verifierFn(this._sharedPrefix(), wave.map(id => this._suffix(id)));
      if (results && typeof results.then === 'function') throw new TypeError('verifierFn returned a Promise; use reverifyStaleAsync');
      this._applyWave(wave, results, report);
      for (const id of report.falsified) quarantined.add(id);
      report.waves.push(wave);
      report.batchCalls += 1;
      remaining = remaining.filter(id => !wave.includes(id) && !quarantined.has(id));
    }
    for (const id of remaining) quarantined.add(id);
    for (const id of report.falsified) quarantined.delete(id);
    return this._finish(report, quarantined);
  }

  async reverifyStaleAsync(verifierFn) {
    if (this._store) return this.transaction(tx => tx.reverifyStaleAsync(...arguments));
    if (typeof verifierFn !== 'function') throw new TypeError('reverifyStaleAsync needs a verifierFn(sharedPrefix, suffixes)');
    const { cone, report } = this._startReport();
    let remaining = cone;
    const quarantined = new Set();
    while (remaining.length) {
      const wave = this._nextWave(remaining, quarantined);
      if (!wave.length) break;
      const results = await verifierFn(this._sharedPrefix(), wave.map(id => this._suffix(id)));
      this._applyWave(wave, results, report);
      for (const id of report.falsified) quarantined.add(id);
      report.waves.push(wave);
      report.batchCalls += 1;
      remaining = remaining.filter(id => !wave.includes(id) && !quarantined.has(id));
    }
    for (const id of remaining) quarantined.add(id);
    for (const id of report.falsified) quarantined.delete(id);
    return this._finish(report, quarantined);
  }

  handover({ budgetTokens, nextAction = null, expectedSignal = 'passes check', falsifiesIf = 'fails check', targetHypothesisId = null } = {}) {
    return compileHandoverCapsule(this.graph, {
      budgetTokens: budgetTokens ?? this.budgetTokens, nextAction, expectedSignal, falsifiesIf, targetHypothesisId,
      capsuleId: `capsule-${this.sessionId}`,
    });
  }
}

// ---------------------------------------------------------------------------
// Provider adapters (payload shapes only; no network calls)
// ---------------------------------------------------------------------------

function isCapsule(x) { return x && typeof x.capsuleHash === 'string'; }

export function toAnthropicMessages(bundle) {
  if (isCapsule(bundle)) {
    return {
      system: [{ type: 'text', text: bundle.renderedPrompt, cache_control: { type: 'ephemeral' } }],
      messages: [{ role: 'user', content: [{ type: 'text', text: bundle.nextProbe ? bundle.nextProbe.action : 'Continue from the handover capsule.' }] }],
    };
  }
  const system = [{ type: 'text', text: bundle.l0Prefix, cache_control: { type: 'ephemeral' } }];
  if (bundle.l1Snapshot) system.push({ type: 'text', text: bundle.l1Snapshot, cache_control: { type: 'ephemeral' } });
  return { system, messages: [{ role: 'user', content: [{ type: 'text', text: bundle.deltaTail || '(no delta this turn)' }] }] };
}

export function toOpenAIMessages(bundle) {
  if (isCapsule(bundle)) return { messages: [{ role: 'system', content: bundle.renderedPrompt }] };
  return {
    messages: [
      { role: 'system', content: bundle.frozenPrefix },
      { role: 'user', content: bundle.deltaTail || '(no delta this turn)' },
    ],
  };
}

export function toGeminiContents(bundle) {
  if (isCapsule(bundle)) return { cachedContentPrefix: bundle.renderedPrompt, deltaTailContents: [] };
  return {
    cachedContentPrefix: bundle.frozenPrefix,
    deltaTailContents: bundle.deltaTail ? [{ role: 'user', parts: [{ text: bundle.deltaTail }] }] : [],
  };
}

export function toVllmGraniteRequest(bundle, { model = DEFAULT_MODEL, maxTokens = 512 } = {}) {
  if (isCapsule(bundle)) {
    return { model, prompt: bundle.renderedPrompt, max_tokens: maxTokens, temperature: 0, metadata: { capsule_hash: bundle.capsuleHash } };
  }
  return {
    model,
    prompt: bundle.prompt,
    max_tokens: maxTokens,
    temperature: 0,
    cache_salt: bundle.sessionId,
    metadata: {
      kv_block_hashes: bundle.blockHashes,
      page_size: bundle.pageSize,
      frozen_prefix_tokens: bundle.slab.frozenPrefixTokens,
    },
  };
}
