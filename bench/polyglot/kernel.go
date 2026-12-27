// Zero-dependency Go hot-path kernel for ContextMMU language bakeoff:
// Identical 256-pattern Aho-Corasick + 512-atom CELF Mipmap + Ski-Rental Arena (1,000 turns).
package main

import (
	"container/heap"
	"fmt"
	"sort"
	"time"
)

type Rng struct{ s uint32 }

func (r *Rng) u32() uint32 {
	r.s += 0x6D2B79F5
	t := r.s
	t = (t ^ (t >> 15)) * (t | 1)
	t ^= t + ((t ^ (t >> 7)) * (t | 61))
	return t ^ (t >> 14)
}
func (r *Rng) below(n uint32) uint32 { return r.u32() % n }

type outHit struct {
	plen int
	aid  int
	w    float64
}

type Aho struct {
	next    [][38]int32
	fail    []int
	outLink []int
	outputs [][]outHit
}

func charCode(b byte) int {
	if b >= 'a' && b <= 'z' {
		return int(b - 'a')
	}
	if b >= 'A' && b <= 'Z' {
		return int(b - 'A')
	}
	if b >= '0' && b <= '9' {
		return 26 + int(b-'0')
	}
	if b == '_' {
		return 36
	}
	return 37
}

func isWord(b byte) bool { return charCode(b) < 37 }

func newNode() [38]int32 {
	var a [38]int32
	for i := range a {
		a[i] = -1
	}
	return a
}

func buildAho(pats []string, aids []int, ws []float64) *Aho {
	next := [][38]int32{newNode()}
	fail := []int{0}
	outLink := []int{0}
	outputs := [][]outHit{nil}

	for idx, p := range pats {
		st := 0
		for i := 0; i < len(p); i++ {
			c := charCode(p[i])
			if next[st][c] < 0 {
				nid := len(next)
				next[st][c] = int32(nid)
				next = append(next, newNode())
				fail = append(fail, 0)
				outLink = append(outLink, 0)
				outputs = append(outputs, nil)
			}
			st = int(next[st][c])
		}
		outputs[st] = append(outputs[st], outHit{len(p), aids[idx], ws[idx]})
	}
	var q []int
	for c := 0; c < 38; c++ {
		if next[0][c] >= 0 {
			q = append(q, int(next[0][c]))
		} else {
			next[0][c] = 0
		}
	}
	for len(q) > 0 {
		u := q[0]
		q = q[1:]
		for c := 0; c < 38; c++ {
			v := next[u][c]
			if v >= 0 {
				vu := int(v)
				q = append(q, vu)
				ft := int(next[fail[u]][c])
				fail[vu] = ft
				if len(outputs[ft]) > 0 {
					outLink[vu] = ft
				} else {
					outLink[vu] = outLink[ft]
				}
			} else {
				next[u][c] = next[fail[u]][c]
			}
		}
	}
	return &Aho{next: next, fail: fail, outLink: outLink, outputs: outputs}
}

func (a *Aho) scan(text string, scores []float64) {
	st := 0
	n := len(text)
	for i := 0; i < n; i++ {
		st = int(a.next[st][charCode(text[i])])
		cur := a.outLink[st]
		if len(a.outputs[st]) > 0 {
			cur = st
		}
		for cur != 0 {
			for _, h := range a.outputs[cur] {
				start := i + 1 - h.plen
				leftBad := start > 0 && isWord(text[start-1]) && isWord(text[start])
				rightBad := (i+1 < n) && isWord(text[i]) && isWord(text[i+1])
				if !leftBad && !rightBad {
					scores[h.aid] += h.w
				}
			}
			cur = a.outLink[cur]
		}
	}
}

type heapItem struct {
	ratio    float64
	gain     float64
	idx      int
	lvl      int
	evalStep int
	epoch    uint32
}

type maxHeap []heapItem

func (h maxHeap) Len() int { return len(h) }
func (h maxHeap) Less(i, j int) bool {
	if h[i].ratio != h[j].ratio {
		return h[i].ratio > h[j].ratio
	}
	if h[i].gain != h[j].gain {
		return h[i].gain > h[j].gain
	}
	if h[i].idx != h[j].idx {
		return h[i].idx < h[j].idx
	}
	return h[i].lvl < h[j].lvl
}
func (h maxHeap) Swap(i, j int)       { h[i], h[j] = h[j], h[i] }
func (h *maxHeap) Push(x interface{}) { *h = append(*h, x.(heapItem)) }
func (h *maxHeap) Pop() interface{} {
	old := *h
	n := len(old)
	it := old[n-1]
	*h = old[:n-1]
	return it
}

type reqPair struct{ dIdx, minL int }

func main() {
	const nAtoms = 512
	const nTags = 64
	lodTok := [3]int{16, 54, 140}
	lodSc := [3]float64{0.40, 0.78, 1.00}

	var atomTags [nAtoms][2]int
	closureReqs := make([][]reqPair, nAtoms)
	dependents := make([][]int, nAtoms)
	var pats []string
	var patAids []int
	var patWs []float64

	for i := 0; i < nAtoms; i++ {
		atomTags[i] = [2]int{i % nTags, (i*7 + 3) % nTags}
		if i >= 32 {
			d1 := i % 32
			d2 := (i*5 + 1) % 32
			closureReqs[i] = append(closureReqs[i], reqPair{d1, 0})
			dependents[d1] = append(dependents[d1], i)
			if d2 != d1 {
				closureReqs[i] = append(closureReqs[i], reqPair{d2, 0})
				dependents[d2] = append(dependents[d2], i)
			}
		}
		if i < 256 {
			pats = append(pats, fmt.Sprintf("err_code_%d", i))
			patAids = append(patAids, i+32)
			patWs = append(patWs, 3.5)
		}
	}

	ac := buildAho(pats, patAids, patWs)
	rng := Rng{s: 20261221}
	turnTexts := make([]string, 1000)
	turnKeys := make([]int, 1000)
	turnToks := make([]int, 1000)
	for t := 0; t < 1000; t++ {
		a := rng.below(256)
		b := rng.below(256)
		c := rng.below(256)
		turnTexts[t] = fmt.Sprintf("tick %d observed err_code_%d err_code_%d and err_code_%d in pipeline", t, a, b, c)
		turnKeys[t] = int(rng.below(16))
		turnToks[t] = 80 + int(rng.below(60))
	}

	scores := make([]float64, nAtoms)
	curLods := make([]int, nAtoms)
	tagCov := make([]float64, nTags)
	var epochs [nAtoms][3]uint32
	pq := make(maxHeap, 0, 2048)

	evalBundle := func(idx, lvl int) (float64, int) {
		oldTok := 0
		oldSc := 0.0
		if curLods[idx] >= 0 {
			oldTok = lodTok[curLods[idx]]
			oldSc = lodSc[curLods[idx]]
		}
		cost := lodTok[lvl] - oldTok
		newSc := lodSc[lvl]
		gain := (newSc - oldSc) * scores[idx]
		tg0, tg1 := atomTags[idx][0], atomTags[idx][1]
		if newSc > tagCov[tg0] {
			gain += 2.0 * (newSc - tagCov[tg0])
		}
		if tg1 != tg0 && newSc > tagCov[tg1] {
			gain += 2.0 * (newSc - tagCov[tg1])
		}
		for _, rq := range closureReqs[idx] {
			if curLods[rq.dIdx] < rq.minL {
				doTok, doSc := 0, 0.0
				if curLods[rq.dIdx] >= 0 {
					doTok = lodTok[curLods[rq.dIdx]]
					doSc = lodSc[curLods[rq.dIdx]]
				}
				dnSc := lodSc[rq.minL]
				cost += lodTok[rq.minL] - doTok
				gain += (dnSc - doSc) * scores[rq.dIdx]
				dt0, dt1 := atomTags[rq.dIdx][0], atomTags[rq.dIdx][1]
				if dnSc > tagCov[dt0] {
					gain += 2.0 * (dnSc - tagCov[dt0])
				}
				if dt1 != dt0 && dnSc > tagCov[dt1] {
					gain += 2.0 * (dnSc - tagCov[dt1])
				}
			}
		}
		return gain, cost
	}

	var latest [16]int
	var deadTok, rawL1L2, wastePct, cumHist, prevPersist, totalCached, totalPrefill, compactions, totalPacked int64
	var fnv uint64 = 0xcbf29ce484222325
	const bootTok = 600
	const ratioPct = 10

	stepNs := make([]int64, 1000)
	tStart := time.Now()

	for t := 0; t < 1000; t++ {
		s0 := time.Now()
		for i := range scores {
			scores[i] = 0
			curLods[i] = -1
			epochs[i] = [3]uint32{0, 0, 0}
		}
		for i := range tagCov {
			tagCov[i] = 0
		}
		pq = pq[:0]

		ac.scan(turnTexts[t], scores)
		const budget = 320
		used := 0
		step := 0

		for i := 0; i < nAtoms; i++ {
			if scores[i] <= 0.0 && i >= 32 {
				continue
			}
			for lvl := 0; lvl < 3; lvl++ {
				g, c := evalBundle(i, lvl)
				if c > 0 && c <= budget && g > 0.0 {
					epochs[i][lvl]++
					heap.Push(&pq, heapItem{g / float64(c), g, i, lvl, 0, epochs[i][lvl]})
				}
			}
		}

		for len(pq) > 0 && used < budget {
			it := heap.Pop(&pq).(heapItem)
			if epochs[it.idx][it.lvl] != it.epoch || curLods[it.idx] >= it.lvl {
				continue
			}
			if it.evalStep == step {
				_, c := evalBundle(it.idx, it.lvl)
				if c <= 0 || used+c > budget {
					continue
				}
				used += c
				curLods[it.idx] = it.lvl
				nsc := lodSc[it.lvl]
				for _, tg := range atomTags[it.idx] {
					if nsc > tagCov[tg] {
						tagCov[tg] = nsc
					}
				}
				step++
				for _, rq := range closureReqs[it.idx] {
					if curLods[rq.dIdx] < rq.minL {
						curLods[rq.dIdx] = rq.minL
						dsc := lodSc[rq.minL]
						for _, tg := range atomTags[rq.dIdx] {
							if dsc > tagCov[tg] {
								tagCov[tg] = dsc
							}
						}
						for _, owner := range dependents[rq.dIdx] {
							if scores[owner] <= 0.0 {
								continue
							}
							for dl := curLods[owner] + 1; dl < 3; dl++ {
								dg, dc := evalBundle(owner, dl)
								if dc > 0 && used+dc <= budget && dg > 0.0 {
									epochs[owner][dl]++
									heap.Push(&pq, heapItem{dg / float64(dc), dg, owner, dl, step, epochs[owner][dl]})
								}
							}
						}
					}
				}
			} else {
				g, c := evalBundle(it.idx, it.lvl)
				if c > 0 && used+c <= budget && g > 0.0 {
					epochs[it.idx][it.lvl]++
					heap.Push(&pq, heapItem{g / float64(c), g, it.idx, it.lvl, step, epochs[it.idx][it.lvl]})
				}
			}
		}
		totalPacked += int64(used)

		k := turnKeys[t]
		tok := turnToks[t]
		if latest[k] > 0 {
			deadTok += int64(latest[k])
		}
		latest[k] = tok
		rawL1L2 += int64(tok)
		cumHist += 30
		var live int64
		for _, v := range latest {
			live += int64(v)
		}
		compacted := false
		if t > 0 && deadTok > 0 {
			wastePct += deadTok * ratioPct
			if wastePct >= (live+cumHist)*100 {
				compacted = true
				compactions++
				rawL1L2 = live
				deadTok = 0
				wastePct = 0
			}
		}
		promptTok := bootTok + rawL1L2 + cumHist + int64(used)
		var cached int64
		if t == 0 {
			cached = 0
		} else if compacted {
			cached = bootTok
		} else {
			cached = prevPersist
		}
		prefill := promptTok - cached
		totalCached += cached
		totalPrefill += prefill
		prevPersist = bootTok + rawL1L2 + cumHist
		cBit := 0
		if compacted {
			cBit = 1
		}
		line := fmt.Sprintf("%d:%d:%d:%d:%d\n", t, cached, prefill, used, cBit)
		for i := 0; i < len(line); i++ {
			fnv ^= uint64(line[i])
			fnv *= 0x100000001b3
		}
		stepNs[t] = time.Since(s0).Nanoseconds()
	}

	totalUs := float64(time.Since(tStart).Nanoseconds()) / 1000.0
	sort.Slice(stepNs, func(i, j int) bool { return stepNs[i] < stepNs[j] })
	fmt.Printf(
		"{\"lang\":\"go\",\"turns\":1000,\"mean_us\":%.2f,\"p50_us\":%.2f,\"p99_us\":%.2f,\"total_ms\":%.2f,\"cached_tokens\":%d,\"prefill_tokens\":%d,\"packed_l3_tokens\":%d,\"compactions\":%d,\"trace_fnv64\":\"%016x\"}\n",
		totalUs/1000.0, float64(stepNs[500])/1000.0, float64(stepNs[990])/1000.0, totalUs/1000.0,
		totalCached, totalPrefill, totalPacked, compactions, fnv,
	)
}
