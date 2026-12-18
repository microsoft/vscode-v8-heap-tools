//! CPU profiles recorded in a trace (`Profile` + `ProfileChunk`, or the
//! legacy `CpuProfile` event) as per-thread call trees.
//!
//! As in DevTools (`SamplesHandler`), chunks are matched to their `Profile`
//! by pid + id, the sampled thread is the `Profile` event's tid, and sample
//! times are the `Profile` event's `ts` plus the cumulative `timeDeltas`.

use crate::cpu_stream::RawCpuProfile;
use crate::profile::Profile;
use crate::{CallTreeModel, Error};

use super::event::ProfileBuilder;
use super::hierarchy::Sample;

/// One thread's CPU samples.
#[derive(Debug)]
pub(crate) struct ThreadProfile {
    /// Kept to build range-restricted profiles (same nodes, so the same
    /// location table and locationIds).
    raw: RawCpuProfile,
    /// Sample times relative to the trace start, sorted; with raw node ids.
    times: Vec<f64>,
    ids: Vec<i64>,
    pub model: CallTreeModel,
    /// Samples for the merged hierarchy (preorder nodes of `model`'s profile).
    pub samples: Vec<Sample>,
}

impl ThreadProfile {
    pub fn build(builder: ProfileBuilder, origin: f64) -> Option<ThreadProfile> {
        let raw = match builder.legacy {
            Some(raw) => raw,
            None => {
                let start = builder.start?;
                let total: f64 = builder.deltas.iter().sum();
                // DevTools appends one average interval after the last sample.
                let interval = if builder.deltas.len() > 1 {
                    builder.deltas[1..].iter().sum::<f64>() / (builder.deltas.len() - 1) as f64
                } else {
                    0.0
                };
                RawCpuProfile {
                    nodes: builder.nodes,
                    start_time: start,
                    end_time: start + total + interval.max(0.0),
                    samples: Some(builder.samples),
                    time_deltas: Some(builder.deltas),
                    vscode: None,
                }
            }
        };
        if raw.nodes.len() == 0 || !raw.start_time.is_finite() {
            return None;
        }
        let profile = Profile::from_raw_cpu_profile(raw.clone()).ok()?;
        let base = profile.start_time - origin;
        let samples = (0..profile.samples.node.len())
            .map(|i| Sample {
                ts: base + profile.samples.start[i],
                dur: profile.samples.duration[i],
                node: profile.samples.node[i],
            })
            .collect();
        let (times, ids) = absolute_samples(&raw, origin);
        Some(ThreadProfile {
            raw,
            times,
            ids,
            model: CallTreeModel::new(profile),
            samples,
        })
    }

    pub fn sample_count(&self) -> usize {
        self.ids.len()
    }

    /// A call tree restricted to samples in `[start, end)` (µs relative to the
    /// trace start). The bounds are clamped to the profile's samples (first
    /// sample to profile end), so open or out-of-range bounds don't inflate
    /// the total; the sample in progress at `start` is included, clipped. A
    /// range without samples gives an empty call tree.
    pub fn range_model(&self, start: f64, end: f64, origin: f64) -> Result<CallTreeModel, Error> {
        let profile_end = self.raw.end_time - origin;
        let first_sample = self.times.first().copied().unwrap_or(profile_end);
        let start = start.max(first_sample).min(profile_end);
        let end = end.min(profile_end).max(start);
        // End of sample i: the next sample, or the profile end for the last.
        let sample_end = |i: usize| self.times.get(i + 1).copied().unwrap_or(profile_end);
        let mut ids = Vec::new();
        let mut times = Vec::new();
        let first = self.times.partition_point(|&t| t < start);
        if first > 0 && end > start && sample_end(first - 1) > start {
            ids.push(self.ids[first - 1]);
            times.push(start);
        }
        let mut i = first;
        while i < self.times.len() && self.times[i] < end {
            ids.push(self.ids[i]);
            times.push(self.times[i]);
            i += 1;
        }
        let last_end = match times.last() {
            Some(&t) => sample_end(i - 1).min(end).max(t),
            None => start,
        };
        let mut deltas = Vec::with_capacity(times.len());
        let mut prev = start;
        for &t in &times {
            deltas.push(t - prev);
            prev = t;
        }
        let raw = RawCpuProfile {
            nodes: self.raw.nodes.clone(),
            start_time: origin + start,
            end_time: origin + last_end,
            samples: Some(ids),
            time_deltas: Some(deltas),
            vscode: self.raw.vscode.clone(),
        };
        Profile::from_raw_cpu_profile(raw).map(CallTreeModel::new)
    }
}

/// Sample times (relative to `origin`, sorted) and node ids.
fn absolute_samples(raw: &RawCpuProfile, origin: f64) -> (Vec<f64>, Vec<i64>) {
    let (Some(samples), Some(deltas)) = (&raw.samples, &raw.time_deltas) else {
        return (Vec::new(), Vec::new());
    };
    let mut t = raw.start_time - origin;
    let mut pairs: Vec<(f64, i64)> = samples
        .iter()
        .enumerate()
        .map(|(i, &id)| {
            t += deltas.get(i).copied().unwrap_or(0.0);
            (t, id)
        })
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    pairs.into_iter().unzip()
}
