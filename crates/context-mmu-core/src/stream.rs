//! A logarithmic event histogram and spike-resistant streaming baseline.
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Clone, Debug)]
struct Bucket {
    end: u64,
    count: u64,
}

#[derive(Clone, Debug)]
pub struct DGIMWindow {
    window: u64,
    limit: usize,
    tick: u64,
    buckets: VecDeque<Bucket>,
}

impl DGIMWindow {
    pub fn new(window_ticks: u64, max_per_level: usize) -> Result<Self, String> {
        if window_ticks == 0 || max_per_level < 2 {
            return Err("DGIM requires window_ticks > 0 and max_per_level >= 2".into());
        }
        Ok(Self {
            window: window_ticks,
            limit: max_per_level,
            tick: 0,
            buckets: VecDeque::new(),
        })
    }
    pub fn tick(&self) -> u64 {
        self.tick
    }
    pub fn bucket_count(&self) -> usize {
        self.buckets.len()
    }
    pub fn record(&mut self, event: bool) -> Result<u64, String> {
        self.tick = self.tick.checked_add(1).ok_or("DGIM clock overflow")?;
        let cutoff = self.tick.saturating_sub(self.window);
        while self.buckets.front().is_some_and(|b| b.end <= cutoff) {
            self.buckets.pop_front();
        }
        if !event {
            return Ok(self.tick);
        }
        self.buckets.push_back(Bucket {
            end: self.tick,
            count: 1,
        });
        let mut end = self.buckets.len();
        // Only the run receiving a bucket can overflow. Merge its oldest pair.
        loop {
            let size = self.buckets[end - 1].count;
            let mut start = end - 1;
            while start > 0 && self.buckets[start - 1].count == size {
                start -= 1;
            }
            if end - start <= self.limit {
                break;
            }
            self.buckets.remove(start);
            self.buckets[start].count *= 2;
            end = start + 1;
        }
        Ok(self.tick)
    }
    pub fn estimate(&self, lookback: Option<u64>) -> Result<u64, String> {
        let k = lookback.unwrap_or(self.window);
        if k > self.window {
            return Err("lookback exceeds DGIM window".into());
        }
        let cutoff = self.tick.saturating_sub(k);
        let mut total = 0;
        let mut partial = 0;
        for b in self.buckets.iter().rev().take_while(|b| b.end > cutoff) {
            total += b.count;
            partial = b.count / 2;
        }
        Ok(total - partial)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StreamConfig {
    pub window_ticks: u64,
    pub z_threshold: f64,
    pub min_abs_delta: f64,
    pub ewma_alpha: f64,
    pub burst_threshold: u64,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            window_ticks: 256,
            z_threshold: 2.5,
            min_abs_delta: 0.05,
            ewma_alpha: 0.12,
            burst_threshold: 3,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct StreamVerdict {
    pub admit_to_context: bool,
    pub z_score: f64,
    pub window_anomalies: u64,
    pub reason: &'static str,
}

#[derive(Clone, Debug)]
pub struct SurpriseStreamGate {
    config: StreamConfig,
    dgim: DGIMWindow,
    last: Option<f64>,
    mean: f64,
    variance: f64,
}

impl SurpriseStreamGate {
    pub fn new(config: StreamConfig) -> Result<Self, String> {
        let variance = config.min_abs_delta * config.min_abs_delta;
        if ![
            config.z_threshold,
            config.min_abs_delta,
            variance,
            config.ewma_alpha,
        ]
        .iter()
        .all(|v| v.is_finite() && *v > 0.0)
            || config.ewma_alpha > 1.0
            || config.burst_threshold == 0
        {
            return Err("invalid EWMA configuration".into());
        }
        Ok(Self {
            config,
            dgim: DGIMWindow::new(config.window_ticks, 2)?,
            last: None,
            mean: 0.0,
            variance,
        })
    }
    pub fn window(&self) -> &DGIMWindow {
        &self.dgim
    }
    pub fn observe(&mut self, x: f64) -> Result<StreamVerdict, String> {
        if !x.is_finite() {
            return Err("expected finite telemetry".into());
        }
        let Some(last) = self.last else {
            self.dgim.record(false)?;
            self.mean = x;
            self.last = Some(x);
            return Ok(StreamVerdict {
                admit_to_context: true,
                z_score: 0.0,
                window_anomalies: 0,
                reason: "initial_anchor",
            });
        };
        let c = self.config;
        let std = self.variance.sqrt().max(c.min_abs_delta);
        let diff = x - self.mean;
        let z_score = diff.abs() / std;
        let spike = z_score >= c.z_threshold && (x - last).abs() >= c.min_abs_delta;
        let limit = c.z_threshold * std;
        let bounded = diff.clamp(-limit, limit);
        let alpha = if spike {
            c.ewma_alpha * 0.25
        } else {
            c.ewma_alpha
        };
        let mean = self.mean + alpha * bounded;
        let variance = (1.0 - alpha) * self.variance + alpha * (bounded * bounded);
        if ![mean, variance, z_score].iter().all(|v| v.is_finite()) {
            return Err("telemetry exceeds finite EWMA range".into());
        }
        self.dgim.record(spike)?;
        let window_anomalies = self.dgim.estimate(None)?;
        self.mean = mean;
        self.variance = variance;
        if spike {
            self.last = Some(x);
        }
        let reason = match (spike, window_anomalies >= c.burst_threshold) {
            (false, _) => "stationary_suppressed",
            (true, false) => "step_surprise",
            (true, true) => "burst_regime_shift",
        };
        Ok(StreamVerdict {
            admit_to_context: spike,
            z_score,
            window_anomalies,
            reason,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lookback_and_cascades() {
        let mut d = DGIMWindow::new(128, 2).unwrap();
        let mut bits = Vec::new();
        for i in 0..500 {
            let bit = i % 7 < 4;
            bits.push(bit);
            d.record(bit).unwrap();
            for k in 0..=128 {
                let exact = bits.iter().rev().take(k).filter(|&&b| b).count() as u64;
                let est = d.estimate(Some(k as u64)).unwrap();
                assert!(est.abs_diff(exact) * 2 <= exact);
            }
            assert!(d.bucket_count() <= 16);
        }
        assert!(d.estimate(Some(129)).is_err());
    }
    #[test]
    fn first_tick_and_clipping() {
        let mut gate = SurpriseStreamGate::new(StreamConfig::default()).unwrap();
        assert!(gate.observe(f64::NAN).is_err());
        assert_eq!(gate.window().tick(), 0);
        for _ in 0..5 {
            gate.observe(0.0).unwrap();
        }
        assert_eq!(gate.observe(1000.0).unwrap().window_anomalies, 1);
        assert!(gate.observe(1.0).unwrap().admit_to_context);
        assert_eq!(gate.observe(-1.0).unwrap().window_anomalies, 2);
        assert_eq!(gate.observe(2.0).unwrap().reason, "burst_regime_shift");
    }
}
