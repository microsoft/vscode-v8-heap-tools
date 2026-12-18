//! Range summaries (self time and box counts per event name / JS location)
//! in O(log n + edge work) instead of a scan of every box in the range.
//!
//! A thread's timeline is cut into buckets holding about [`BUCKET_BOXES`] box
//! starts each, and each bucket stores the exact self time per key within the
//! bucket's time span (boxes clipped to it, minus their children) and the
//! number of boxes starting in it. Groups of [`SUPER`] buckets are merged
//! again. A query `[s, e)` adds the buckets fully inside the range (merged
//! groups where possible) and scans the two partial edges exactly, so results
//! are exact for any range, and small ranges are just a scan.

use std::collections::HashMap;

use super::hierarchy::{empty_range, Track, TrackBox};

/// Box starts per bucket (approximately).
const BUCKET_BOXES: usize = 2048;
/// Buckets per merged group.
const SUPER: usize = 32;
/// Every `SAMPLE`th box start per depth is used to place bucket bounds.
const SAMPLE: usize = 16;

/// `kind << 32 | name` (name: interned event name, or locationId for frames).
pub(crate) type Key = u64;

pub(crate) fn key(b: &TrackBox) -> Key {
    ((b.kind as u64) << 32) | b.name as u64
}

pub(crate) fn key_parts(k: Key) -> (u8, u32) {
    ((k >> 32) as u8, k as u32)
}

type Entries = Box<[(Key, f64, u32)]>;

#[derive(Debug, Default)]
pub(crate) struct SummaryIndex {
    /// Bucket `k` spans `[bounds[k], bounds[k + 1])`.
    bounds: Vec<f64>,
    buckets: Vec<Entries>,
    /// Group `g` merges buckets `g * SUPER .. (g + 1) * SUPER`.
    groups: Vec<Entries>,
}

fn collect(map: HashMap<Key, (f64, u32)>) -> Entries {
    let mut v: Vec<(Key, f64, u32)> = map.into_iter().map(|(k, (t, c))| (k, t, c)).collect();
    v.sort_unstable_by_key(|e| e.0);
    v.into_boxed_slice()
}

impl SummaryIndex {
    pub fn build(track: &Track) -> SummaryIndex {
        let total: usize = track.levels.iter().map(Vec::len).sum();
        if total <= 2 * BUCKET_BOXES {
            return SummaryIndex::default();
        }
        let mut starts: Vec<f64> = track
            .levels
            .iter()
            .flat_map(|l| l.iter().step_by(SAMPLE).map(|b| b.x1))
            .collect();
        starts.sort_unstable_by(f64::total_cmp);
        let mut bounds: Vec<f64> = starts
            .iter()
            .step_by(BUCKET_BOXES / SAMPLE)
            .copied()
            .collect();
        let end = track.levels[0].last().map_or(0.0, |b| b.x2);
        bounds.push(end);
        bounds.dedup();
        let mut buckets = Vec::with_capacity(bounds.len().saturating_sub(1));
        for w in bounds.windows(2) {
            let mut map: HashMap<Key, (f64, u32)> = HashMap::new();
            track.scan_keys(w[0], w[1], &mut |k, t, c| {
                let e = map.entry(k).or_default();
                e.0 += t;
                e.1 += c;
            });
            buckets.push(collect(map));
        }
        let groups = buckets
            .chunks(SUPER)
            .map(|chunk| {
                let mut map: HashMap<Key, (f64, u32)> = HashMap::new();
                for &(k, t, c) in chunk.iter().flat_map(|b| b.iter()) {
                    let e = map.entry(k).or_default();
                    e.0 += t;
                    e.1 += c;
                }
                collect(map)
            })
            .collect();
        SummaryIndex {
            bounds,
            buckets,
            groups,
        }
    }

    /// Calls `add(key, self time, count)` for `[start, end)`: the self time
    /// per key within the range and the number of boxes overlapping it.
    pub fn range(&self, track: &Track, start: f64, end: f64, add: &mut impl FnMut(Key, f64, u32)) {
        if empty_range(start, end) || start.is_nan() {
            return;
        }
        // Boxes that started before the range but overlap it are counted
        // here (the scans and buckets count boxes by their start).
        for level in &track.levels {
            let i = level.partition_point(|b| b.x2 <= start);
            if let Some(b) = level.get(i) {
                if b.x1 < start && b.x2 > start && b.x1 < end {
                    add(key(b), 0.0, 1);
                }
            }
        }
        // First bound >= start, last bound <= end.
        let a = self.bounds.partition_point(|&x| x < start);
        let b = self.bounds.partition_point(|&x| x <= end);
        if self.buckets.is_empty() || b == 0 || a + 1 >= b {
            track.scan_keys(start, end, add);
            return;
        }
        let b = b - 1;
        track.scan_keys(start, self.bounds[a], add);
        let mut k = a;
        while k < b {
            let entries = if k % SUPER == 0 && k + SUPER <= b {
                k += SUPER;
                &self.groups[(k - SUPER) / SUPER]
            } else {
                k += 1;
                &self.buckets[k - 1]
            };
            for &(key, t, c) in entries.iter() {
                add(key, t, c);
            }
        }
        track.scan_keys(self.bounds[b], end, add);
    }
}

impl Track {
    /// Calls `add(key, self time, count)` with the self time within
    /// `[lo, hi)` of each box overlapping it (and minus that, for its parent),
    /// counting the boxes that start in `[lo, hi)`.
    pub(crate) fn scan_keys(&self, lo: f64, hi: f64, add: &mut impl FnMut(Key, f64, u32)) {
        if empty_range(lo, hi) {
            return;
        }
        for (d, level) in self.levels.iter().enumerate() {
            let first = level.partition_point(|b| b.x2 <= lo);
            for b in &level[first..] {
                if b.x1 >= hi {
                    break;
                }
                let clipped = b.x2.min(hi) - b.x1.max(lo);
                if clipped <= 0.0 {
                    continue;
                }
                add(key(b), clipped, (b.x1 >= lo) as u32);
                if d > 0 {
                    add(key(&self.levels[d - 1][b.parent as usize]), -clipped, 0);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::NONE;
    use crate::trace::hierarchy::KIND_EVENT;
    use crate::trace::TraceCategory;

    fn bx(x1: f64, x2: f64, name: u32, parent: u32) -> TrackBox {
        TrackBox {
            x1,
            x2,
            self_time: x2 - x1,
            name,
            parent,
            slice: 0,
            category: TraceCategory::Scripting,
            kind: KIND_EVENT,
            flags: 0,
        }
    }

    /// Indexed ranges give the same result as a plain scan.
    #[test]
    fn indexed_matches_scan() {
        // 3 levels: 60k tasks, each with 1-2 children and some grandchildren.
        let mut levels = vec![Vec::new(), Vec::new(), Vec::new()];
        for i in 0..60_000u32 {
            let x = i as f64 * 10.0;
            levels[0].push(bx(x, x + 8.0, i % 7, NONE));
            levels[1].push(bx(x + 1.0, x + 4.0, 100 + i % 5, i));
            if i % 3 == 0 {
                let p = levels[1].len() as u32 - 1;
                levels[2].push(bx(x + 2.0, x + 3.5, 200 + i % 11, p));
            }
            if i % 2 == 0 {
                levels[1].push(bx(x + 5.0, x + 7.5, 100 + i % 3, i));
            }
        }
        let track = Track {
            levels,
            ..Default::default()
        };
        let index = SummaryIndex::build(&track);
        assert!(index.buckets.len() > SUPER, "{}", index.buckets.len());
        type Visit<'a> = &'a mut dyn FnMut(Key, f64, u32);
        let collect = |f: &dyn Fn(Visit)| {
            let mut m: HashMap<Key, (f64, u32)> = HashMap::new();
            f(&mut |k, t, c| {
                let e = m.entry(k).or_default();
                e.0 += t;
                e.1 += c;
            });
            let mut v: Vec<_> = m
                .into_iter()
                .filter(|(_, (t, c))| *t > 1e-9 || *c > 0)
                .map(|(k, (t, c))| (k, (t * 1000.0).round() as i64, c))
                .collect();
            v.sort();
            v
        };
        for (s, e) in [
            (0.0, 600_000.0),
            (-5.0, 1e9),
            (3.0, 599_997.0),
            (12_345.6, 477_777.7),
            (50.5, 52.0),
            (4.0, 4.0),
        ] {
            let indexed = collect(&|add| {
                index.range(&track, s, e, &mut |k, t, c| add(k, t, c));
            });
            let scanned = collect(&|add| {
                // reference: plain scan plus boxes straddling the start
                for level in &track.levels {
                    for b in level {
                        if s < e && b.x1 < s && b.x2 > s && b.x1 < e {
                            add(key(b), 0.0, 1);
                        }
                    }
                }
                track.scan_keys(s, e, &mut |k, t, c| add(k, t, c));
            });
            assert_eq!(indexed, scanned, "{s}..{e}");
        }
    }
}
