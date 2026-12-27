//! Exact placement of up to four explicit cache markers on persistent blocks.
use std::collections::VecDeque;

const LIMIT: usize = 4;
const WINDOW: usize = 20;
const BPS: i128 = 10_000;

fn validate_ends(ends: &[usize]) -> Result<(), String> {
    if ends.first() == Some(&0) || ends.windows(2).any(|p| p[0] >= p[1]) {
        return Err("expected positive, strictly increasing token ends".into());
    }
    Ok(())
}

fn validate_positions(ends: &[usize], markers: &[usize], minimum: usize) -> Result<(), String> {
    if markers.len() > LIMIT {
        return Err("at most four cache markers are supported".into());
    }
    if markers.windows(2).any(|p| p[0] >= p[1])
        || markers
            .iter()
            .any(|&i| ends.get(i).is_none_or(|&e| e < minimum))
    {
        return Err("cache markers must be increasing, eligible block indices".into());
    }
    Ok(())
}

fn hit(ends: &[usize], previous: &[usize], marker: usize) -> usize {
    previous
        .iter()
        .rev()
        .find(|&&i| i <= marker)
        .filter(|&&i| marker - i < WINDOW)
        .map_or(0, |&i| ends[i])
}

/// Longest matching prefix within 20 positions of any selected marker,
/// counting each marker itself as the first position.
pub fn reachable_hit(
    ends: &[usize],
    previous: &[usize],
    selected: &[usize],
) -> Result<usize, String> {
    validate_ends(ends)?;
    validate_positions(ends, previous, 0)?;
    validate_positions(ends, selected, 0)?;
    Ok(selected
        .iter()
        .map(|&i| hit(ends, previous, i))
        .max()
        .unwrap_or(0))
}

// Each plan has at most one current hit over at most usize::MAX tokens.
// Even the largest u32 write rate, scaled by 10,000, fits in 110 bits
// with a 64-bit end. Sums, differences and crossovers fit in signed i128.
#[derive(Clone, Copy, Default)]
struct Plan {
    score: i128,
    len: usize,
    path: [usize; LIMIT],
}

impl Plan {
    fn better_than(&self, other: &Self) -> bool {
        self.score > other.score
            || (self.score == other.score && (self.len, self.path) < (other.len, other.path))
    }
}

struct Line {
    end: usize,
    plan: Plan,
    start: i128,
}

#[derive(Default)]
struct Hull(VecDeque<Line>);

impl Hull {
    fn add(&mut self, end: usize, plan: Plan) {
        // For predecessor j maximize score_j + end_j * x. Slopes increase.
        // Use integer crossovers, including equality only for the earlier path.
        let mut start = -BPS * 100;
        while let Some(last) = self.0.back() {
            let delta = last.plan.score - plan.score;
            let slope = (end - last.end) as i128;
            let mut first = delta.div_euclid(slope);
            if delta.rem_euclid(slope) != 0 || last.plan.path <= plan.path {
                first += 1;
            }
            if first > last.start {
                start = first;
                break;
            }
            self.0.pop_back();
        }
        self.0.push_back(Line { end, plan, start });
    }

    fn extend(&mut self, i: usize, end: usize, x: i128) -> Option<Plan> {
        while self.0.get(1).is_some_and(|line| line.start <= x) {
            self.0.pop_front();
        }
        let best = self.0.front()?;
        let mut plan = best.plan;
        plan.score += (best.end as i128 - end as i128) * x;
        plan.path[plan.len] = i;
        plan.len += 1;
        Some(plan)
    }
}

/// Return zero-based marker positions, preferring fewer then earlier markers.
///
/// Pass cumulative token ends for persistent blocks only, nonincreasing
/// survival forecasts in basis points and only previously written markers
/// whose prefixes still match. For each newly covered segment, earn its
/// forecast read discount. Credit the longest reachable hit's write-to-read
/// savings now and subtract the write premium through the last marker.
///
/// For each marker count keep two envelopes of plans, with and without hit
/// credit. A new marker keeps the best previous hit or takes its own. As
/// survival declines, x = -survival * (100 - read) increases. Each line
/// enters and leaves an envelope at most once. Time and space are linear.
pub fn optimal_breakpoints(
    ends: &[usize],
    survival_bps: &[u16],
    previous: &[usize],
    minimum: usize,
    read_pct: u32,
    write_pct: u32,
) -> Result<Vec<usize>, String> {
    if read_pct > 100 || write_pct < 100 {
        return Err("expected a read discount and a write premium in percent".into());
    }
    validate_ends(ends)?;
    validate_positions(ends, previous, minimum)?;
    if ends.len() != survival_bps.len() {
        return Err("expected one survival forecast per end".into());
    }
    if survival_bps.first().is_some_and(|&p| i128::from(p) > BPS)
        || survival_bps.windows(2).any(|p| p[0] < p[1])
    {
        return Err("expected nonincreasing survival in basis points".into());
    }

    let mut layers: [(Hull, Hull); LIMIT] = std::array::from_fn(|_| Default::default());
    layers[0].0.add(0, Plan::default());
    layers[0].1.add(0, Plan::default());
    let mut best = Plan::default();
    for (i, &end) in ends.iter().enumerate() {
        if end < minimum {
            continue;
        }
        let x = -i128::from(survival_bps[i]) * i128::from(100 - read_pct);
        let bonus = hit(ends, previous, i) as i128 * i128::from(write_pct - read_pct) * BPS;
        let premium = end as i128 * i128::from(write_pct - 100) * BPS;
        // Descending counts prevent selecting this block twice.
        for count in (0..LIMIT).rev() {
            let (plain, credited) = &mut layers[count];
            let Some(base) = plain.extend(i, end, x) else {
                continue;
            };
            let mut plan = credited
                .extend(i, end, x)
                .ok_or("missing hit-credit envelope")?;
            let current = Plan {
                score: base.score + bonus,
                ..base
            };
            if current.better_than(&plan) {
                plan = current;
            }
            if let Some((next_plain, next_credited)) = layers.get_mut(count + 1) {
                next_plain.add(end, base);
                next_credited.add(end, plan);
            }
            plan.score -= premium;
            if plan.better_than(&best) {
                best = plan;
            }
        }
    }
    Ok(best.path[..best.len].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floor_premium_and_current_hit() {
        assert!(
            optimal_breakpoints(&[], &[], &[], 1024, 10, 125)
                .unwrap()
                .is_empty()
        );
        assert!(
            optimal_breakpoints(&[1023], &[10_000], &[], 1024, 10, 125)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            optimal_breakpoints(&[1024], &[10_000], &[], 1024, 10, 125).unwrap(),
            [0]
        );
        assert!(
            optimal_breakpoints(&[1024], &[0], &[], 1024, 10, 125)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            optimal_breakpoints(&[1024], &[0], &[0], 1024, 10, 125).unwrap(),
            [0]
        );
        assert!(
            optimal_breakpoints(&[1024], &[2500], &[], 1024, 0, 125)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            optimal_breakpoints(&[1024], &[2501], &[], 1024, 0, 125).unwrap(),
            [0]
        );
        assert_eq!(reachable_hit(&[1024], &[], &[0]).unwrap(), 0);
        assert_eq!(reachable_hit(&[1024], &[0], &[]).unwrap(), 0);
    }

    #[test]
    fn lookback_includes_the_marker_itself() {
        let ends: Vec<_> = (1024..1045).collect();
        assert_eq!(reachable_hit(&ends, &[0], &[19]).unwrap(), 1024);
        assert_eq!(reachable_hit(&ends, &[0], &[20]).unwrap(), 0);
        assert_eq!(reachable_hit(&ends, &[0, 1, 5], &[1, 20]).unwrap(), 1029);
        assert_eq!(
            optimal_breakpoints(&ends[..20], &[10_000; 20], &[0], 1024, 10, 125).unwrap(),
            [19]
        );
        assert_eq!(
            optimal_breakpoints(&ends, &[10_000; 21], &[0], 1024, 10, 125).unwrap(),
            [0, 20]
        );
    }

    #[test]
    fn exact_ties_and_large_costs() {
        let ends = [100, 200, 300, 400, 500];
        let survival = [10_000, 9800, 9600, 9400, 9200];
        assert_eq!(
            optimal_breakpoints(&ends, &survival, &[], 0, 10, 125).unwrap(),
            [0, 1, 2, 4]
        );
        assert_eq!(
            optimal_breakpoints(&ends, &[10_000; 5], &[], 0, 10, 100).unwrap(),
            [4]
        );
        assert!(
            optimal_breakpoints(&ends, &[10_000; 5], &[4], 0, 100, 100)
                .unwrap()
                .is_empty()
        );
        assert!(
            optimal_breakpoints(&[usize::MAX], &[10_000], &[], 0, 0, u32::MAX)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            optimal_breakpoints(&[usize::MAX], &[10_000], &[0], 0, 0, u32::MAX).unwrap(),
            [0]
        );
    }

    #[test]
    fn rejects_malformed_inputs() {
        assert!(optimal_breakpoints(&[1], &[], &[], 1, 10, 125).is_err());
        assert!(optimal_breakpoints(&[0], &[1000], &[], 1, 10, 125).is_err());
        assert!(optimal_breakpoints(&[2, 2], &[1000, 500], &[], 1, 10, 125).is_err());
        assert!(optimal_breakpoints(&[1, 2], &[1000, 1001], &[], 1, 10, 125).is_err());
        assert!(optimal_breakpoints(&[1], &[10_001], &[], 1, 10, 125).is_err());
        assert!(optimal_breakpoints(&[1], &[0], &[0], 2, 10, 125).is_err());
        assert!(optimal_breakpoints(&[1], &[0], &[1], 1, 10, 125).is_err());
        assert!(optimal_breakpoints(&[1], &[0], &[0, 0], 1, 10, 125).is_err());
        assert!(optimal_breakpoints(&[1], &[0], &[], 1, 101, 125).is_err());
        assert!(optimal_breakpoints(&[1], &[0], &[], 1, 10, 99).is_err());
        assert!(reachable_hit(&[1, 2], &[1], &[1, 0]).is_err());
        assert!(reachable_hit(&[1, 2, 3, 4, 5], &[0, 1, 2, 3, 4], &[]).is_err());
    }

    fn exhaustive(
        ends: &[usize],
        survival: &[u16],
        previous: &[usize],
        minimum: usize,
        read: u32,
        write: u32,
    ) -> Vec<usize> {
        let mut best = Vec::new();
        let mut maximum = 0;
        for mask in 1usize..(1 << ends.len()) {
            if mask.count_ones() > 4 {
                continue;
            }
            let path: Vec<_> = (0..ends.len()).filter(|&i| mask & (1 << i) != 0).collect();
            if ends[path[0]] < minimum {
                continue;
            }
            let mut score = 0;
            let mut prefix = 0;
            let mut cached = 0;
            for &i in &path {
                score +=
                    (ends[i] - prefix) as i128 * i128::from(survival[i]) * i128::from(100 - read);
                prefix = ends[i];
                for &j in previous {
                    if (j..j + 20).contains(&i) {
                        cached = cached.max(ends[j]);
                    }
                }
            }
            score += 10_000
                * (cached as i128 * i128::from(write - read)
                    - prefix as i128 * i128::from(write - 100));
            if score > maximum || (score == maximum && (path.len(), &path) < (best.len(), &best)) {
                maximum = score;
                best = path;
            }
        }
        best
    }

    #[test]
    fn agrees_with_exhaustive_subsets() {
        let mut state = 4037u32;
        let mut next = |below: u32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 9) % below
        };
        for _ in 0..400 {
            let n = 1 + next(10);
            let mut ends = vec![];
            let mut survival = vec![];
            let mut previous = vec![];
            let minimum = next(20) as usize;
            let mut end = 0;
            for i in 0..n {
                end += 1 + next(9) as usize;
                ends.push(end);
                survival.push(next(11) as u16 * 1000);
                if end >= minimum && previous.len() < 4 && next(3) == 0 {
                    previous.push(i as usize);
                }
            }
            survival.sort_unstable_by(|a, b| b.cmp(a));
            let read = next(101);
            let write = 100 + next(101);
            let got =
                optimal_breakpoints(&ends, &survival, &previous, minimum, read, write).unwrap();
            let expected = exhaustive(&ends, &survival, &previous, minimum, read, write);
            assert_eq!(
                got, expected,
                "{ends:?} {survival:?} {previous:?} {minimum} {read} {write}"
            );
        }
    }
}
