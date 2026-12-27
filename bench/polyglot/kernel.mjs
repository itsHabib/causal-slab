// Zero-dependency Node.js / V8 hot-path kernel for ContextMMU 4-language bakeoff:
// 256-pattern whole-token Aho-Corasick + 512-atom CELF Mipmap + Ski-Rental Arena (1,000 turns).
import { performance } from "node:perf_hooks";

let fnv = 0xcbf29ce484222325n;
function fnvUpdate(str) {
  for (let i = 0; i < str.length; i++) {
    fnv ^= BigInt(str.charCodeAt(i));
    fnv = BigInt.asUintN(64, fnv * 0x100000001b3n);
  }
}

function makeRng(seed) {
  let s = seed >>> 0;
  return {
    u32() {
      s = (s + 0x6D2B79F5) >>> 0;
      let t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1) >>> 0;
      t = (t ^ (t + Math.imul(t ^ (t >>> 7), t | 61))) >>> 0;
      return (t ^ (t >>> 14)) >>> 0;
    },
    below(n) { return this.u32() % n; }
  };
}

function charCode(b) {
  if (b >= 97 && b <= 122) return b - 97;
  if (b >= 65 && b <= 90) return b - 65;
  if (b >= 48 && b <= 57) return 26 + (b - 48);
  if (b === 95) return 36;
  return 37;
}
function isWordByte(b) { return charCode(b) < 37; }

function buildAho(patterns) {
  const next = [new Int32Array(38).fill(-1)];
  const fail = [0];
  const outLink = [0];
  const outputs = [[]];

  for (const [pat, aid, w] of patterns) {
    let st = 0;
    const buf = Buffer.from(pat, "ascii");
    for (let i = 0; i < buf.length; i++) {
      const c = charCode(buf[i]);
      if (next[st][c] < 0) {
        next[st][c] = next.length;
        next.push(new Int32Array(38).fill(-1));
        fail.push(0);
        outLink.push(0);
        outputs.push([]);
      }
      st = next[st][c];
    }
    outputs[st].push([buf.length, aid, w]);
  }
  const q = [];
  for (let c = 0; c < 38; c++) {
    if (next[0][c] >= 0) q.push(next[0][c]);
    else next[0][c] = 0;
  }
  let head = 0;
  while (head < q.length) {
    const u = q[head++];
    for (let c = 0; c < 38; c++) {
      const v = next[u][c];
      if (v >= 0) {
        q.push(v);
        const ft = next[fail[u]][c];
        fail[v] = ft;
        outLink[v] = outputs[ft].length > 0 ? ft : outLink[ft];
      } else {
        next[u][c] = next[fail[u]][c];
      }
    }
  }
  return {
    scan(buf, scores) {
      let st = 0;
      const n = buf.length;
      for (let i = 0; i < n; i++) {
        st = next[st][charCode(buf[i])];
        let cur = outputs[st].length > 0 ? st : outLink[st];
        while (cur !== 0) {
          for (const [plen, aid, w] of outputs[cur]) {
            const start = i - plen + 1;
            const leftBad = start > 0 && isWordByte(buf[start - 1]) && isWordByte(buf[start]);
            const rightBad = (i + 1 < n) && isWordByte(buf[i]) && isWordByte(buf[i + 1]);
            if (!leftBad && !rightBad) scores[aid] += w;
          }
          cur = outLink[cur];
        }
      }
    }
  };
}

class MaxHeap {
  constructor() { this.a = []; }
  clear() { this.a.length = 0; }
  get length() { return this.a.length; }
  better(x, y) {
    if (x.ratio !== y.ratio) return x.ratio > y.ratio;
    if (x.gain !== y.gain) return x.gain > y.gain;
    if (x.idx !== y.idx) return x.idx < y.idx;
    return x.lvl < y.lvl;
  }
  push(item) {
    const a = this.a;
    a.push(item);
    let i = a.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!this.better(a[i], a[p])) break;
      const tmp = a[p]; a[p] = a[i]; a[i] = tmp;
      i = p;
    }
  }
  pop() {
    const a = this.a;
    const top = a[0];
    const last = a.pop();
    if (a.length > 0) {
      a[0] = last;
      let i = 0;
      const n = a.length;
      while (true) {
        let best = i;
        const l = i * 2 + 1, r = l + 1;
        if (l < n && this.better(a[l], a[best])) best = l;
        if (r < n && this.better(a[r], a[best])) best = r;
        if (best === i) break;
        const tmp = a[i]; a[i] = a[best]; a[best] = tmp;
        i = best;
      }
    }
    return top;
  }
}

const nAtoms = 512, nTags = 64;
const lodTok = [16, 54, 140], lodSc = [0.40, 0.78, 1.00];
const atomTags = Array.from({ length: nAtoms }, (_, i) => [i % nTags, (i * 7 + 3) % nTags]);
const closureReqs = Array.from({ length: nAtoms }, () => []);
const dependents = Array.from({ length: nAtoms }, () => []);
const patterns = [];

for (let i = 0; i < nAtoms; i++) {
  if (i >= 32) {
    const d1 = i % 32, d2 = (i * 5 + 1) % 32;
    closureReqs[i].push([d1, 0]);
    dependents[d1].push(i);
    if (d2 !== d1) {
      closureReqs[i].push([d2, 0]);
      dependents[d2].push(i);
    }
  }
  if (i < 256) patterns.push([`err_code_${i}`, i + 32, 3.5]);
}

const ac = buildAho(patterns);
const rng = makeRng(20261221);
const turnBufs = [], turnUpserts = [];
for (let t = 0; t < 1000; t++) {
  const a = rng.below(256), b = rng.below(256), c = rng.below(256);
  turnBufs.push(Buffer.from(`tick ${t} observed err_code_${a} err_code_${b} and err_code_${c} in pipeline`, "ascii"));
  turnUpserts.push([rng.below(16), 80 + rng.below(60)]);
}

const scores = new Float64Array(nAtoms);
const curLods = new Int32Array(nAtoms);
const tagCov = new Float64Array(nTags);
const epochs = new Uint32Array(nAtoms * 3);
const heap = new MaxHeap();
const latest = new Int32Array(16);
let deadTok = 0, rawL1L2 = 0, wastePct = 0, cumHist = 0, prevPersist = 0;
let totalCached = 0, totalPrefill = 0, compactions = 0, totalPacked = 0;
const bootTok = 600, ratioPct = 10;

function evalBundle(idx, lvl) {
  const cl = curLods[idx];
  let cost = lodTok[lvl] - (cl < 0 ? 0 : lodTok[cl]);
  const oldS = cl < 0 ? 0.0 : lodSc[cl];
  const newS = lodSc[lvl];
  let gain = (newS - oldS) * scores[idx];
  const [tg0, tg1] = atomTags[idx];
  if (newS > tagCov[tg0]) gain += 2.0 * (newS - tagCov[tg0]);
  if (tg1 !== tg0 && newS > tagCov[tg1]) gain += 2.0 * (newS - tagCov[tg1]);
  for (const [dIdx, minL] of closureReqs[idx]) {
    const dcl = curLods[dIdx];
    if (dcl < minL) {
      cost += lodTok[minL] - (dcl < 0 ? 0 : lodTok[dcl]);
      const dnS = lodSc[minL];
      gain += (dnS - (dcl < 0 ? 0.0 : lodSc[dcl])) * scores[dIdx];
      const [dt0, dt1] = atomTags[dIdx];
      if (dnS > tagCov[dt0]) gain += 2.0 * (dnS - tagCov[dt0]);
      if (dt1 !== dt0 && dnS > tagCov[dt1]) gain += 2.0 * (dnS - tagCov[dt1]);
    }
  }
  return [gain, cost];
}

const stepUs = new Float64Array(1000);
const tStart = performance.now();

for (let t = 0; t < 1000; t++) {
  const s0 = performance.now();
  scores.fill(0.0);
  curLods.fill(-1);
  tagCov.fill(0.0);
  epochs.fill(0);
  heap.clear();

  ac.scan(turnBufs[t], scores);
  const budget = 320;
  let used = 0, step = 0;

  for (let i = 0; i < nAtoms; i++) {
    if (scores[i] <= 0.0 && i >= 32) continue;
    for (let lvl = 0; lvl < 3; lvl++) {
      const [g, c] = evalBundle(i, lvl);
      if (c > 0 && c <= budget && g > 0.0) {
        const ep = ++epochs[i * 3 + lvl];
        heap.push({ ratio: g / c, gain: g, idx: i, lvl, evalStep: 0, epoch: ep });
      }
    }
  }

  while (heap.length > 0 && used < budget) {
    const it = heap.pop();
    if (epochs[it.idx * 3 + it.lvl] !== it.epoch || curLods[it.idx] >= it.lvl) continue;
    if (it.evalStep === step) {
      const [, c] = evalBundle(it.idx, it.lvl);
      if (c <= 0 || used + c > budget) continue;
      used += c;
      curLods[it.idx] = it.lvl;
      const nsc = lodSc[it.lvl];
      for (const tg of atomTags[it.idx]) if (nsc > tagCov[tg]) tagCov[tg] = nsc;
      step++;
      for (const [dIdx, minL] of closureReqs[it.idx]) {
        if (curLods[dIdx] < minL) {
          curLods[dIdx] = minL;
          const dsc = lodSc[minL];
          for (const tg of atomTags[dIdx]) if (dsc > tagCov[tg]) tagCov[tg] = dsc;
          for (const owner of dependents[dIdx]) {
            if (scores[owner] <= 0.0) continue;
            for (let dl = curLods[owner] + 1; dl < 3; dl++) {
              const [dg, dc] = evalBundle(owner, dl);
              if (dc > 0 && used + dc <= budget && dg > 0.0) {
                const ep = ++epochs[owner * 3 + dl];
                heap.push({ ratio: dg / dc, gain: dg, idx: owner, lvl: dl, evalStep: step, epoch: ep });
              }
            }
          }
        }
      }
    } else {
      const [g, c] = evalBundle(it.idx, it.lvl);
      if (c > 0 && used + c <= budget && g > 0.0) {
        const ep = ++epochs[it.idx * 3 + it.lvl];
        heap.push({ ratio: g / c, gain: g, idx: it.idx, lvl: it.lvl, evalStep: step, epoch: ep });
      }
    }
  }
  totalPacked += used;

  const [k, tok] = turnUpserts[t];
  if (latest[k] > 0) deadTok += latest[k];
  latest[k] = tok;
  rawL1L2 += tok;
  cumHist += 30;
  let live = 0;
  for (let j = 0; j < 16; j++) live += latest[j];
  let compacted = false;
  if (t > 0 && deadTok > 0) {
    wastePct += deadTok * ratioPct;
    if (wastePct >= (live + cumHist) * 100) {
      compacted = true;
      compactions++;
      rawL1L2 = live;
      deadTok = 0;
      wastePct = 0;
    }
  }
  const promptTok = bootTok + rawL1L2 + cumHist + used;
  const cached = t === 0 ? 0 : (compacted ? bootTok : prevPersist);
  const prefill = promptTok - cached;
  totalCached += cached;
  totalPrefill += prefill;
  prevPersist = bootTok + rawL1L2 + cumHist;
  fnvUpdate(`${t}:${cached}:${prefill}:${used}:${compacted ? 1 : 0}\n`);
  stepUs[t] = (performance.now() - s0) * 1000.0;
}

const totalMs = performance.now() - tStart;
const sorted = Array.from(stepUs).sort((a, b) => a - b);
console.log(JSON.stringify({
  lang: "node_v8",
  turns: 1000,
  mean_us: Number((totalMs).toFixed(2)),
  p50_us: Number(sorted[500].toFixed(2)),
  p99_us: Number(sorted[990].toFixed(2)),
  total_ms: Number(totalMs.toFixed(2)),
  cached_tokens: totalCached,
  prefill_tokens: totalPrefill,
  packed_l3_tokens: totalPacked,
  compactions,
  trace_fnv64: fnv.toString(16).padStart(16, "0")
}));
