// Partial file maps and explicit receipts use the same IDs as Python and Go.
// Only file digests enter the graph. Explicit falsifying traces are retained.
import { createHash } from 'node:crypto';
import { resolve } from 'node:path';

const FILE = 'repo:file:', SYMBOL = 'repo:symbol:', DELETED = 'deleted';
const cmp = (a, b) => Buffer.compare(Buffer.from(a), Buffer.from(b));

function map(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value) ||
      ![null, Object.prototype].includes(Object.getPrototypeOf(value))) throw new TypeError('Expected a record');
  return Object.entries(value);
}

function name(value, id = false) {
  if (typeof value !== 'string' || !value.trim() || /[\x00-\x1f\x7f\ud800-\udfff]/u.test(value) ||
      (id && (value.includes('@r') || /[,\[\]|]/.test(value)))) throw new TypeError('Invalid name or ID');
  return value;
}

function quote(value) {
  return encodeURIComponent(name(value)).replaceAll('%2F', '/')
    .replace(/[!'()*]/g, ch => '%' + ch.charCodeAt(0).toString(16).toUpperCase());
}

function hash(value) {
  if (!(value instanceof Uint8Array) && (typeof value !== 'string' || /[\ud800-\udfff]/u.test(value))) {
    throw new TypeError('Expected UTF-8 text or bytes');
  }
  return 'sha256:' + createHash('sha256').update(value).digest('hex');
}

function include(path, store) {
  const parts = name(path).toLowerCase().split('/');
  if (/[\\:]/.test(path) || parts.some(p => ['', '.', '..'].includes(p))) throw new Error('Expected a relative path');
  if (parts.some(p => ['.git', '.ds_store', '__pycache__', '.tmp', 'tmp', 'temp'].includes(p) || p.startsWith('._'))) return false;
  if (store && ['', '-wal', '-shm', '-journal'].some(s => resolve(path) === store + s)) return false;
  return !/(?:~|\.(?:tmp|temp|swp|swo|pyc|db|sqlite3?))(?:-(?:wal|shm|journal))?$/.test(parts.at(-1));
}

function report(mem, changed) {
  return { changed: changed.sort(([a], [b]) => cmp(a, b)), stale_cone: mem.staleCone() };
}

export function syncFiles(mem, files, { snapshot = false, symbols = {} } = {}) {
  if (typeof snapshot !== 'boolean') throw new TypeError('Expected boolean snapshot');
  const updates = new Map(), refresh = new Set();
  for (const [path, content] of map(files)) {
    if (include(path, mem.storePath)) updates.set(FILE + quote(path), content === null ? DELETED : hash(content));
  }
  for (const [path, members] of map(symbols)) {
    const key = quote(path);
    if ((updates.get(FILE + key) ?? DELETED) === DELETED) throw new Error('Symbols require a live file in the same scan');
    refresh.add(key);
    for (const [id, value] of map(members)) updates.set(SYMBOL + key + '#' + quote(id), hash(value));
  }
  return mem.transaction(tx => {
    const facts = tx.graph.facts();
    for (const f of facts) {
      if (!f.id.startsWith(FILE)) continue;
      if (snapshot && !updates.has(f.id)) updates.set(f.id, DELETED);
      if (updates.has(f.id) && updates.get(f.id) !== f.content) refresh.add(f.id.slice(FILE.length));
    }
    for (const { id } of facts) {
      if (id.startsWith(SYMBOL) && refresh.has(id.slice(SYMBOL.length).split('#')[0]) && !updates.has(id)) {
        updates.set(id, DELETED);
      }
    }
    const changed = [];
    for (const id of [...updates.keys()].sort(cmp)) {
      const value = updates.get(id);
      if ((tx.graph.getFact(id)?.content ?? DELETED) !== value) changed.push([id, tx.observeFact(id, value).rev]);
    }
    return report(tx, changed);
  });
}

export function recordTest(mem, test, { passed, trace = '', hypothesisId = '', description = '', invariants = {} }) {
  const fact = 'test:' + quote(test);
  if (typeof passed !== 'boolean' || typeof trace !== 'string' || (!passed && !trace.trim())) {
    throw new TypeError('A failure requires a trace');
  }
  if (hypothesisId !== '') name(hypothesisId, true);
  if (hypothesisId === fact || typeof description !== 'string' || (description && !hypothesisId) ||
      /[\r\n]| \| trace=/.test(description)) throw new TypeError('Invalid hypothesis');
  return mem.transaction(tx => {
    const changed = [];
    for (const [id, predicate] of map(invariants)) {
      if (name(id, true) === fact || id === hypothesisId) throw new TypeError('Expected distinct IDs');
      const pin = tx.pinInvariant(id, predicate);
      if (pin.newRev !== pin.oldRev) changed.push([id, pin.newRev]);
    }
    const result = tx.observeFact(fact, passed ? 'passed' : 'failed ' + hash(trace));
    if (result.changed) changed.push([fact, result.rev]);
    if (!passed && hypothesisId) {
      const old = tx.graph.getHypothesis(hypothesisId), evidence = [[fact, result.rev]];
      if (!old || old.falsifyingTrace !== trace || (description && old.description !== description) ||
          JSON.stringify(old.evidenceRefs) !== JSON.stringify(evidence)) {
        const h = tx.ruleOut(hypothesisId, { description: description || undefined, falsifyingTrace: trace, evidence });
        changed.push([h.id, h.rev]);
      }
    }
    return report(tx, changed);
  });
}
