// Zero-dependency Rust hot-path kernel for ContextMMU language bakeoff:
// 256-pattern Aho-Corasick + 512-atom Prerequisite-Closed CELF Mipmap + Ski-Rental Arena
// across 1,000 deterministic live turns.
use std::collections::{BinaryHeap, VecDeque};
use std::cmp::Ordering;
use std::time::Instant;

struct Rng(u32);
impl Rng {
    fn new(seed: u32) -> Self { Self(seed) }
    fn u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x6D2B79F5);
        let mut t = self.0;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        t ^ (t >> 14)
    }
    fn below(&mut self, n: u32) -> u32 { self.u32() % n }
}

struct AhoCorasick {
    next: Vec<[i32; 38]>, // DFA-flattened transitions: a-z (0..26), 0-9 (26..36), '_' (36), other (37)
    out_link: Vec<usize>,
    outputs: Vec<Vec<(usize, usize, f64)>>,
}

fn char_code(b: u8) -> usize {
    if b >= b'a' && b <= b'z' { (b - b'a') as usize }
    else if b >= b'A' && b <= b'Z' { (b - b'A') as usize }
    else if b >= b'0' && b <= b'9' { 26 + (b - b'0') as usize }
    else if b == b'_' { 36 }
    else { 37 }
}
fn is_word(b: u8) -> bool { char_code(b) < 37 }

impl AhoCorasick {
    fn build(patterns: &[(String, usize, f64)]) -> Self {
        let mut next = vec![[-1i32; 38]];
        let mut fail = vec![0usize];
        let mut out_link = vec![0usize];
        let mut outputs: Vec<Vec<(usize, usize, f64)>> = vec![Vec::new()];

        for (pat, aid, w) in patterns {
            let mut st = 0usize;
            for &b in pat.as_bytes() {
                let c = char_code(b);
                if next[st][c] < 0 {
                    let nid = next.len();
                    next[st][c] = nid as i32;
                    next.push([-1i32; 38]);
                    fail.push(0);
                    out_link.push(0);
                    outputs.push(Vec::new());
                }
                st = next[st][c] as usize;
            }
            outputs[st].push((pat.len(), *aid, *w));
        }

        let mut q = VecDeque::new();
        for c in 0..38 {
            let nxt = next[0][c];
            if nxt >= 0 {
                q.push_back(nxt as usize);
            } else {
                next[0][c] = 0;
            }
        }
        while let Some(u) = q.pop_front() {
            for c in 0..38 {
                let v = next[u][c];
                if v >= 0 {
                    let vu = v as usize;
                    q.push_back(vu);
                    let f = fail[u];
                    let ft = next[f][c] as usize;
                    fail[vu] = ft;
                    out_link[vu] = if !outputs[ft].is_empty() { ft } else { out_link[ft] };
                } else {
                    next[u][c] = next[fail[u]][c];
                }
            }
        }
        Self { next, out_link, outputs }
    }

    fn scan(&self, text: &str, scores: &mut [f64]) {
        let mut st = 0usize;
        let bytes = text.as_bytes();
        let n = bytes.len();
        for (i, &b) in bytes.iter().enumerate() {
            st = self.next[st][char_code(b)] as usize;
            let mut cur = if !self.outputs[st].is_empty() { st } else { self.out_link[st] };
            while cur != 0 {
                for &(plen, aid, w) in &self.outputs[cur] {
                    let start = i + 1 - plen;
                    let left_bad = start > 0 && is_word(bytes[start - 1]) && is_word(bytes[start]);
                    let right_bad = (i + 1 < n) && is_word(bytes[i]) && is_word(bytes[i + 1]);
                    if !left_bad && !right_bad {
                        scores[aid] += w;
                    }
                }
                cur = self.out_link[cur];
            }
        }
    }
}

#[derive(Clone, Copy)]
struct HeapItem {
    ratio: f64,
    gain: f64,
    idx: usize,
    lvl: usize,
    eval_step: usize,
    epoch: u32,
}
impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.ratio == other.ratio && self.idx == other.idx && self.lvl == other.lvl && self.epoch == other.epoch
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.ratio.partial_cmp(&other.ratio).unwrap_or(Ordering::Equal)
            .then_with(|| self.gain.partial_cmp(&other.gain).unwrap_or(Ordering::Equal))
            .then_with(|| other.idx.cmp(&self.idx))
            .then_with(|| other.lvl.cmp(&self.lvl))
    }
}

fn main() {
    let n_atoms = 512usize;
    let n_tags = 64usize;
    let lod_tok = [[16i32, 54, 140]; 512];
    let lod_sc = [[0.40f64, 0.78, 1.00]; 512];

    let mut atom_tags: Vec<[usize; 2]> = Vec::with_capacity(n_atoms);
    let mut closure_reqs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_atoms];
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n_atoms];
    let mut patterns: Vec<(String, usize, f64)> = Vec::new();

    for i in 0..n_atoms {
        atom_tags.push([i % n_tags, (i * 7 + 3) % n_tags]);
        if i >= 32 {
            let d1 = i % 32;
            let d2 = (i * 5 + 1) % 32;
            closure_reqs[i].push((d1, 0));
            dependents[d1].push(i);
            if d2 != d1 {
                closure_reqs[i].push((d2, 0));
                dependents[d2].push(i);
            }
        }
        if i < 256 {
            patterns.push((format!("err_code_{}", i), i + 32, 3.5));
        }
    }

    let ac = AhoCorasick::build(&patterns);
    let mut rng = Rng::new(20261221);
    let mut turn_texts: Vec<String> = Vec::with_capacity(1000);
    let mut turn_upserts: Vec<(usize, i32)> = Vec::with_capacity(1000);
    for t in 0..1000 {
        let a = rng.below(256);
        let b = rng.below(256);
        let c = rng.below(256);
        turn_texts.push(format!("tick {} observed err_code_{} err_code_{} and err_code_{} in pipeline", t, a, b, c));
        turn_upserts.push(((rng.below(16)) as usize, 80 + (rng.below(60) as i32)));
    }

    let t_start = Instant::now();
    let mut step_ns: Vec<u128> = Vec::with_capacity(1000);

    // Ski-Rental Arena state
    let boot_tok = 600i64;
    let ratio_pct = 10i64;
    let mut latest = [0i32; 16];
    let mut dead_tok = 0i64;
    let mut raw_l1_l2 = 0i64;
    let mut waste_pct = 0i64;
    let mut cum_hist = 0i64;
    let mut prev_persist = 0i64;
    let mut total_cached = 0i64;
    let mut total_prefill = 0i64;
    let mut compactions = 0i64;
    let mut total_packed_tok = 0i64;
    let mut fnv: u64 = 0xcbf29ce484222325;

    let mut scores = vec![0.0f64; n_atoms];
    let mut cur_lods = vec![-1i32; n_atoms];
    let mut tag_cov = vec![0.0f64; n_tags];
    let mut epochs = vec![[0u32; 3]; n_atoms];
    let mut heap = BinaryHeap::with_capacity(2048);

    for t in 0..1000 {
        let s0 = Instant::now();
        scores.fill(0.0);
        ac.scan(&turn_texts[t], &mut scores);

        cur_lods.fill(-1);
        tag_cov.fill(0.0);
        for e in &mut epochs { *e = [0, 0, 0]; }
        heap.clear();

        let budget = 320i32;
        let mut used = 0i32;
        let mut step = 0usize;

        let eval_bundle = |idx: usize, lvl: usize, cl: &[i32], tc: &[f64], sc: &[f64]| -> (f64, i32) {
            let mut cost = lod_tok[idx][lvl] - if cl[idx] < 0 { 0 } else { lod_tok[idx][cl[idx] as usize] };
            let old_s = if cl[idx] < 0 { 0.0 } else { lod_sc[idx][cl[idx] as usize] };
            let new_s = lod_sc[idx][lvl];
            let mut gain = (new_s - old_s) * sc[idx];
            let mut t0_inc = 0.0f64;
            let mut t1_inc = 0.0f64;
            let tg0 = atom_tags[idx][0];
            let tg1 = atom_tags[idx][1];
            if new_s > tc[tg0] { t0_inc = new_s - tc[tg0]; }
            if tg1 != tg0 && new_s > tc[tg1] { t1_inc = new_s - tc[tg1]; }
            gain += 2.0 * (t0_inc + t1_inc);

            for &(d_idx, min_l) in &closure_reqs[idx] {
                if cl[d_idx] < min_l as i32 {
                    let do_tok = if cl[d_idx] < 0 { 0 } else { lod_tok[d_idx][cl[d_idx] as usize] };
                    let do_sc = if cl[d_idx] < 0 { 0.0 } else { lod_sc[d_idx][cl[d_idx] as usize] };
                    let dn_sc = lod_sc[d_idx][min_l];
                    cost += lod_tok[d_idx][min_l] - do_tok;
                    gain += (dn_sc - do_sc) * sc[d_idx];
                    let dt0 = atom_tags[d_idx][0];
                    let dt1 = atom_tags[d_idx][1];
                    if dn_sc > tc[dt0] { gain += 2.0 * (dn_sc - tc[dt0]); }
                    if dt1 != dt0 && dn_sc > tc[dt1] { gain += 2.0 * (dn_sc - tc[dt1]); }
                }
            }
            (gain, cost)
        };

        for i in 0..n_atoms {
            if scores[i] <= 0.0 && i >= 32 { continue; }
            for lvl in 0..3 {
                let (g, c) = eval_bundle(i, lvl, &cur_lods, &tag_cov, &scores);
                if c > 0 && c <= budget && g > 0.0 {
                    epochs[i][lvl] += 1;
                    heap.push(HeapItem { ratio: g / (c as f64), gain: g, idx: i, lvl, eval_step: 0, epoch: epochs[i][lvl] });
                }
            }
        }

        while let Some(item) = heap.pop() {
            if used >= budget { break; }
            if epochs[item.idx][item.lvl] != item.epoch || cur_lods[item.idx] >= item.lvl as i32 { continue; }
            if item.eval_step == step {
                let (_g, c) = eval_bundle(item.idx, item.lvl, &cur_lods, &tag_cov, &scores);
                if c <= 0 || used + c > budget { continue; }
                used += c;
                cur_lods[item.idx] = item.lvl as i32;
                let nsc = lod_sc[item.idx][item.lvl];
                for &tg in &atom_tags[item.idx] { if nsc > tag_cov[tg] { tag_cov[tg] = nsc; } }
                step += 1;
                for &(d_idx, min_l) in &closure_reqs[item.idx] {
                    if cur_lods[d_idx] < min_l as i32 {
                        cur_lods[d_idx] = min_l as i32;
                        let dsc = lod_sc[d_idx][min_l];
                        for &tg in &atom_tags[d_idx] { if dsc > tag_cov[tg] { tag_cov[tg] = dsc; } }
                        for &dep_owner in &dependents[d_idx] {
                            if scores[dep_owner] <= 0.0 { continue; }
                            let start_l = (cur_lods[dep_owner] + 1) as usize;
                            for dl in start_l..3 {
                                let (dg, dc) = eval_bundle(dep_owner, dl, &cur_lods, &tag_cov, &scores);
                                if dc > 0 && used + dc <= budget && dg > 0.0 {
                                    epochs[dep_owner][dl] += 1;
                                    heap.push(HeapItem { ratio: dg / (dc as f64), gain: dg, idx: dep_owner, lvl: dl, eval_step: step, epoch: epochs[dep_owner][dl] });
                                }
                            }
                        }
                    }
                }
            } else {
                let (g, c) = eval_bundle(item.idx, item.lvl, &cur_lods, &tag_cov, &scores);
                if c > 0 && used + c <= budget && g > 0.0 {
                    epochs[item.idx][item.lvl] += 1;
                    heap.push(HeapItem { ratio: g / (c as f64), gain: g, idx: item.idx, lvl: item.lvl, eval_step: step, epoch: epochs[item.idx][item.lvl] });
                }
            }
        }
        total_packed_tok += used as i64;

        // Arena Ski-Rental step
        let (k, tok) = turn_upserts[t];
        if latest[k] > 0 { dead_tok += latest[k] as i64; }
        latest[k] = tok;
        raw_l1_l2 += tok as i64;
        cum_hist += 30;
        let live: i64 = latest.iter().map(|&v| v as i64).sum();
        let mut compacted = false;
        if t > 0 && dead_tok > 0 {
            waste_pct += dead_tok * ratio_pct;
            if waste_pct >= (live + cum_hist) * 100 {
                compacted = true;
                compactions += 1;
                raw_l1_l2 = live;
                dead_tok = 0;
                waste_pct = 0;
            }
        }
        let prompt_tok = boot_tok + raw_l1_l2 + cum_hist + (used as i64);
        let cached = if t == 0 { 0 } else if compacted { boot_tok } else { prev_persist };
        let prefill = prompt_tok - cached;
        total_cached += cached;
        total_prefill += prefill;
        prev_persist = boot_tok + raw_l1_l2 + cum_hist;
        let line = format!("{}:{}:{}:{}:{}\n", t, cached, prefill, used, if compacted { 1 } else { 0 });
        for &b in line.as_bytes() {
            fnv ^= b as u64;
            fnv = fnv.wrapping_mul(0x100000001b3);
        }

        step_ns.push(s0.elapsed().as_nanos());
    }

    let total_us = t_start.elapsed().as_nanos() as f64 / 1000.0;
    step_ns.sort_unstable();
    let mean_us = total_us / 1000.0;
    let p50_us = step_ns[500] as f64 / 1000.0;
    let p99_us = step_ns[990] as f64 / 1000.0;
    println!(
        "{{\"lang\":\"rust\",\"turns\":1000,\"mean_us\":{:.2},\"p50_us\":{:.2},\"p99_us\":{:.2},\"total_ms\":{:.2},\"cached_tokens\":{},\"prefill_tokens\":{},\"packed_l3_tokens\":{},\"compactions\":{},\"trace_fnv64\":\"{:016x}\"}}",
        mean_us, p50_us, p99_us, total_us / 1000.0, total_cached, total_prefill, total_packed_tok, compactions, fnv
    );
}
