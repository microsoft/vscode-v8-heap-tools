//! Per-thread merged hierarchy of trace event slices and JS frames, and the
//! level-of-detail track queries over it.
//!
//! JS frames are derived from CPU samples like DevTools' `SamplesIntegrator`
//! (devtools-frontend `models/trace/helpers/SamplesIntegrator.ts`): samples
//! and events are merged in time order; a sample's stack is integrated only
//! when the innermost open event is a JS invocation (FunctionCall,
//! EvaluateScript, RunMicrotasks, v8.*, ...) or when no JS stack is open yet
//! (a "fake" invocation); JS frames open when an event starts are locked and
//! can't end during it; RunTask/RunMicrotasks reset the stack. Frames end at
//! the first sample (or enclosing event end) that no longer contains them.
//! `(root)`, `(program)`, `(idle)` and `(garbage collector)` never become
//! frames; a GC sample reuses the previous sample's stack. The events and
//! frames are then nested by time containment (DevTools' `treify`), clamping
//! (rather than dropping) entries that end after their parent.

use crate::profile::{Profile, NONE};

use super::categories::{TraceCategory, CATEGORY_COUNT};
use super::event::Slice;

/// Whether `[start, end)` is empty (or NaN).
pub(crate) fn empty_range(start: f64, end: f64) -> bool {
    end.partial_cmp(&start) != Some(std::cmp::Ordering::Greater)
}

/// Box kinds (protocol `TraceBoxKind`).
pub const KIND_EVENT: u8 = 0;
pub const KIND_JS_FRAME: u8 = 1;

/// Box flags (protocol `ITrackBoxes.flags`).
pub const FLAG_LONG_TASK: u8 = 1;
pub const FLAG_WARNING: u8 = 2;
pub const FLAG_MATCH: u8 = 4;
/// The box is a run of adjacent boxes each narrower than the query's
/// `minWidth`, merged into one.
pub const FLAG_AGGREGATE: u8 = 8;
/// Set in the box ids of aggregate boxes (the rest is the first member's id).
pub const AGGREGATE_ID_BIT: u32 = 1 << 31;

/// An item of a track query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TrackItem {
    /// (depth, index)
    Box(usize, usize),
    /// Boxes `lo..hi` at a depth, merged: (depth, lo, hi).
    Run(usize, usize, usize),
}

/// DevTools `LONG_MAIN_THREAD_TASK_THRESHOLD` (µs).
pub const LONG_TASK_US: f64 = 50_000.0;
/// DevTools `FORCED_REFLOW_THRESHOLD` (µs).
const FORCED_REFLOW_US: f64 = 30_000.0;

/// What the hierarchy needs to know about each interned event name.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NameInfo {
    pub category: TraceCategory,
    pub js_invocation: bool,
    /// RunTask/RunMicrotasks: resets the JS stack (DevTools).
    pub resets_stack: bool,
    pub run_task: bool,
    pub layout: bool,
}

/// A CPU sample on the trace clock (µs relative to the trace start).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Sample {
    pub ts: f64,
    pub dur: f64,
    /// Preorder node index in the thread's [`Profile`].
    pub node: u32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct TrackBox {
    pub x1: f64,
    pub x2: f64,
    pub self_time: f64,
    /// Interned name for events, locationId for JS frames.
    pub name: u32,
    /// Index of the parent within the previous depth, or NONE.
    pub parent: u32,
    /// Index into the thread's slices for events, NONE for frames.
    pub slice: u32,
    pub category: TraceCategory,
    pub kind: u8,
    pub flags: u8,
}

/// The merged hierarchy of one thread: boxes per depth, sorted by x1 (boxes
/// at one depth never overlap). Box id = `depth_start[d] + index`.
#[derive(Debug, Default)]
pub(crate) struct Track {
    pub levels: Vec<Vec<TrackBox>>,
    pub depth_start: Vec<u32>,
    /// Busy time: top-level coverage minus Idle-category self time.
    pub busy: f64,
}

#[derive(Debug, Clone, Copy)]
struct Frame {
    start: f64,
    end: f64,
    loc: u32,
    depth: u32,
}

/// Per-location flags for building sample stacks.
pub(crate) struct StackInfo {
    /// Not a real frame: (root), (program), (idle), (garbage collector), native V8Runtime.
    pub skip: Vec<bool>,
    pub gc: Vec<bool>,
}

impl StackInfo {
    pub fn new(p: &Profile) -> StackInfo {
        let t = &p.locations;
        let skip = (0..t.len())
            .map(|l| {
                matches!(
                    t.function_name[l].as_str(),
                    "(root)" | "(program)" | "(idle)" | "(garbage collector)"
                ) || t.url[l] == "native V8Runtime"
            })
            .collect();
        let gc = t
            .function_name
            .iter()
            .map(|n| n == "(garbage collector)")
            .collect();
        StackInfo { skip, gc }
    }
}

/// DevTools' SamplesIntegrator state.
struct Integrator<'a> {
    profile: &'a Profile,
    info: &'a StackInfo,
    js_stack: Vec<usize>,
    frames: Vec<Frame>,
    locked: Vec<usize>,
    fake: bool,
    stack_buf: Vec<u32>,
    last_stack: Vec<u32>,
}

impl Integrator<'_> {
    fn truncate(&mut self, depth: usize, t: f64) {
        let depth = depth.min(self.js_stack.len());
        for &f in &self.js_stack[depth..] {
            let frame = &mut self.frames[f];
            frame.end = t.max(frame.start);
        }
        self.js_stack.truncate(depth);
    }

    /// The sample's stack, root first, without meta frames. GC samples reuse
    /// the previous sample's stack.
    fn stack(&mut self, node: u32) -> bool {
        let p = self.profile;
        let leaf_loc = p.location[node as usize] as usize;
        if self.info.gc[leaf_loc] {
            self.stack_buf.clone_from(&self.last_stack);
            return true;
        }
        self.stack_buf.clear();
        let mut n = node;
        while n != NONE {
            if !p.is_virtual[n as usize] {
                let loc = p.location[n as usize];
                if !self.info.skip[loc as usize] {
                    self.stack_buf.push(loc);
                }
            }
            n = p.parent[n as usize];
        }
        self.stack_buf.reverse();
        self.last_stack.clone_from(&self.stack_buf);
        true
    }

    fn integrate(&mut self, ts: f64, end: f64) {
        let base = self
            .locked
            .last()
            .copied()
            .unwrap_or(0)
            .min(self.js_stack.len());
        let mut i = base;
        while i < self.js_stack.len()
            && i < self.stack_buf.len()
            && self.frames[self.js_stack[i]].loc == self.stack_buf[i]
        {
            let frame = &mut self.frames[self.js_stack[i]];
            frame.end = frame.end.max(end);
            i += 1;
        }
        self.truncate(i.max(base), ts);
        for d in self.js_stack.len()..self.stack_buf.len() {
            self.js_stack.push(self.frames.len());
            self.frames.push(Frame {
                start: ts,
                end,
                loc: self.stack_buf[d],
                depth: d as u32,
            });
        }
    }
}

/// An event slice prepared for the hierarchy: relative times, clamped into
/// its enclosing event.
#[derive(Debug, Clone, Copy)]
struct Ev {
    start: f64,
    end: f64,
    slice: u32,
}

/// Builds the merged hierarchy of one thread.
pub(crate) fn build_track(
    slices: &[Slice],
    origin: f64,
    names: &[NameInfo],
    samples: &[Sample],
    profile: Option<(&Profile, &StackInfo)>,
    idle_allotted: &[(u32, f64)],
    flag_long_tasks: bool,
) -> Track {
    // 1. Events with a duration, sorted (start asc, longer first), clamped
    //    into their enclosing event.
    let mut evs: Vec<Ev> = slices
        .iter()
        .enumerate()
        .filter(|(_, s)| s.dur > 0.0 && s.dur.is_finite() && s.ts.is_finite())
        .map(|(i, s)| Ev {
            start: s.ts - origin,
            end: s.ts - origin + s.dur,
            slice: i as u32,
        })
        .collect();
    evs.sort_by(|a, b| {
        a.start
            .total_cmp(&b.start)
            .then(b.end.total_cmp(&a.end))
            .then(a.slice.cmp(&b.slice))
    });
    {
        let mut ends: Vec<f64> = Vec::new();
        for e in &mut evs {
            while ends.last().is_some_and(|&end| e.start >= end) {
                ends.pop();
            }
            if let Some(&parent_end) = ends.last() {
                e.end = e.end.min(parent_end);
            }
            ends.push(e.end);
        }
        evs.retain(|e| e.end > e.start);
    }

    // 2. JS frames from samples (SamplesIntegrator).
    let mut frames = Vec::new();
    if let Some((profile, info)) = profile {
        let mut it = Integrator {
            profile,
            info,
            js_stack: Vec::new(),
            frames: Vec::new(),
            locked: Vec::new(),
            fake: false,
            stack_buf: Vec::new(),
            last_stack: Vec::new(),
        };
        let mut open: Vec<usize> = Vec::new();
        let (mut e, mut s) = (0, 0);
        let name_of = |ev: &Ev| &names[slices[ev.slice as usize].name as usize];
        let close_until = |it: &mut Integrator, open: &mut Vec<usize>, ts: f64| {
            while let Some(&top) = open.last() {
                if ts < evs[top].end {
                    break;
                }
                open.pop();
                let depth = it.locked.pop().unwrap_or(0);
                it.truncate(depth, evs[top].end);
            }
        };
        while e < evs.len() || s < samples.len() {
            // Events first on ties: they have a duration, samples don't.
            let take_event = s >= samples.len() || (e < evs.len() && evs[e].start <= samples[s].ts);
            if take_event {
                let ev = evs[e];
                close_until(&mut it, &mut open, ev.start);
                if name_of(&ev).resets_stack {
                    it.locked.clear();
                    it.truncate(0, ev.start);
                    it.fake = false;
                }
                if it.fake {
                    let depth = it.locked.pop().unwrap_or(0);
                    it.truncate(depth, ev.start);
                    it.fake = false;
                }
                it.locked.push(it.js_stack.len());
                open.push(e);
                e += 1;
            } else {
                let sample = samples[s];
                s += 1;
                close_until(&mut it, &mut open, sample.ts);
                if !it.stack(sample.node) {
                    continue;
                }
                let end = sample.ts + sample.dur.max(0.0);
                let parent_is_js = open.last().is_some_and(|&p| name_of(&evs[p]).js_invocation);
                if parent_is_js || it.fake {
                    it.integrate(sample.ts, sample.ts);
                } else if it.js_stack.is_empty() && !it.stack_buf.is_empty() {
                    // Tracing started mid-JS, or JS without an invocation event.
                    it.fake = true;
                    it.locked.push(0);
                    it.integrate(sample.ts, sample.ts);
                }
                let _ = end;
            }
        }
        close_until(&mut it, &mut open, f64::INFINITY);
        let last_end = samples.last().map_or(0.0, |s| s.ts + s.dur.max(0.0));
        it.truncate(0, last_end);
        frames = it.frames;
        frames.retain(|f| f.end > f.start);
    }

    // 3. Nest events and frames by containment.
    #[derive(Clone, Copy)]
    enum Item {
        Event(usize),
        Frame(usize),
    }
    let mut items: Vec<(f64, f64, u8, u32, Item)> = Vec::with_capacity(evs.len() + frames.len());
    for (i, ev) in evs.iter().enumerate() {
        items.push((ev.start, ev.end, 1, i as u32, Item::Event(i)));
    }
    for (i, f) in frames.iter().enumerate() {
        items.push((f.start, f.end, 0, f.depth, Item::Frame(i)));
    }
    // start asc, end desc; on full ties frames before events (DevTools), then
    // stack depth / event order.
    items.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then(b.1.total_cmp(&a.1))
            .then(a.2.cmp(&b.2))
            .then(a.3.cmp(&b.3))
    });
    let mut track = Track::default();
    // (end, depth, index within depth)
    let mut stack: Vec<(f64, usize, u32)> = Vec::new();
    let idle_map: std::collections::HashMap<u32, f64> = idle_allotted.iter().copied().collect();
    for &(start, mut end, _, _, item) in &items {
        while stack.last().is_some_and(|&(e, _, _)| start >= e) {
            stack.pop();
        }
        if let Some(&(parent_end, _, _)) = stack.last() {
            end = end.min(parent_end);
        }
        if end <= start {
            continue;
        }
        let depth = stack.len();
        if depth > u16::MAX as usize {
            continue;
        }
        let parent = stack.last().map_or(NONE, |&(_, _, i)| i);
        let b = match item {
            Item::Event(i) => {
                let slice = evs[i].slice;
                let s = &slices[slice as usize];
                let info = &names[s.name as usize];
                let mut flags = 0;
                if flag_long_tasks && info.run_task && end - start > LONG_TASK_US {
                    flags |= FLAG_LONG_TASK | FLAG_WARNING;
                }
                if idle_map
                    .get(&slice)
                    .is_some_and(|&ms| (end - start) / 1000.0 > ms)
                {
                    flags |= FLAG_WARNING;
                }
                TrackBox {
                    x1: start,
                    x2: end,
                    self_time: end - start,
                    name: s.name,
                    parent,
                    slice,
                    category: info.category,
                    kind: KIND_EVENT,
                    flags,
                }
            }
            Item::Frame(i) => TrackBox {
                x1: start,
                x2: end,
                self_time: end - start,
                name: frames[i].loc,
                parent,
                slice: NONE,
                category: TraceCategory::Scripting,
                kind: KIND_JS_FRAME,
                flags: 0,
            },
        };
        if track.levels.len() <= depth {
            track.levels.resize_with(depth + 1, Vec::new);
        }
        if parent != NONE {
            track.levels[depth - 1][parent as usize].self_time -= end - start;
        }
        let index = track.levels[depth].len() as u32;
        track.levels[depth].push(b);
        stack.push((end, depth, index));
    }
    for level in &mut track.levels {
        level.shrink_to_fit();
    }
    let mut offset = 0;
    for level in &track.levels {
        track.depth_start.push(offset);
        offset += level.len() as u32;
    }
    track.depth_start.push(offset);
    mark_forced_reflows(&mut track, names);
    let top: f64 = track
        .levels
        .first()
        .map_or(0.0, |l| l.iter().map(|b| b.x2 - b.x1).sum());
    let idle: f64 = track
        .levels
        .iter()
        .flatten()
        .filter(|b| b.category == TraceCategory::Idle)
        .map(|b| b.self_time.max(0.0))
        .sum();
    track.busy = (top - idle).max(0.0);
    track
}

/// DevTools FORCED_REFLOW: Layout/UpdateLayoutTree under a JS frame or JS
/// invocation event, flagged when the reflows within one top-level task
/// add up to >= 30ms.
fn mark_forced_reflows(track: &mut Track, names: &[NameInfo]) {
    let mut groups: std::collections::HashMap<u32, (f64, Vec<(usize, usize)>)> = Default::default();
    for d in 1..track.levels.len() {
        for i in 0..track.levels[d].len() {
            let b = track.levels[d][i];
            if b.kind != KIND_EVENT || !names[b.name as usize].layout {
                continue;
            }
            let (mut depth, mut index) = (d, i);
            let mut under_js = false;
            while depth > 0 {
                let parent = track.levels[depth][index].parent as usize;
                depth -= 1;
                index = parent;
                let p = &track.levels[depth][index];
                under_js |= p.kind == KIND_JS_FRAME || names[p.name as usize].js_invocation;
            }
            if under_js {
                let g = groups.entry(index as u32).or_default();
                g.0 += b.x2 - b.x1;
                g.1.push((d, i));
            }
        }
    }
    for (total, members) in groups.into_values() {
        if total >= FORCED_REFLOW_US {
            for (d, i) in members {
                track.levels[d][i].flags |= FLAG_WARNING;
            }
        }
    }
}

impl Track {
    pub fn len(&self) -> u32 {
        *self.depth_start.last().unwrap_or(&0)
    }

    pub fn max_depth(&self) -> u32 {
        self.levels.len().saturating_sub(1) as u32
    }

    pub fn locate(&self, id: u32) -> Option<(usize, usize)> {
        if id >= self.len() {
            return None;
        }
        let d = self.depth_start.partition_point(|&s| s <= id) - 1;
        Some((d, (id - self.depth_start[d]) as usize))
    }

    pub fn id(&self, depth: usize, index: usize) -> u32 {
        self.depth_start[depth] + index as u32
    }

    pub fn get(&self, depth: usize, index: usize) -> &TrackBox {
        &self.levels[depth][index]
    }

    /// Children of box `i` at depth `d`: the boxes one level down whose
    /// parent it is (a contiguous run in x order).
    fn children(&self, d: usize, i: usize) -> (usize, usize) {
        let Some(next) = self.levels.get(d + 1) else {
            return (0, 0);
        };
        let b = &self.levels[d][i];
        let lo = next.partition_point(|c| c.x1 < b.x1);
        let hi = lo + next[lo..].partition_point(|c| c.parent as usize == i);
        (lo, hi)
    }

    /// Items overlapping `[start, end)`, by (depth, x1): boxes at least
    /// `min_width` wide, and runs of adjacent narrower boxes (less than
    /// `min_width` apart, under the same parent) merged into one item so busy
    /// regions stay filled. A run of one box is returned as that box.
    /// Children of narrow boxes and runs are skipped (they're narrower still).
    pub fn query(&self, start: f64, end: f64, min_width: f64) -> Vec<TrackItem> {
        let mut out = Vec::new();
        if self.levels.is_empty() || empty_range(start, end) {
            return out;
        }
        let scan =
            |d: usize, lo: usize, hi: usize, out: &mut Vec<TrackItem>, wide: &mut Vec<usize>| {
                let range = &self.levels[d][lo..hi];
                let first = range.partition_point(|b| b.x2 <= start);
                // (first index, end index, x2) of the current run of narrow boxes
                let mut run: Option<(usize, usize, f64)> = None;
                let flush = |run: Option<(usize, usize, f64)>, out: &mut Vec<TrackItem>| {
                    if let Some((s, e, _)) = run {
                        out.push(if e - s == 1 {
                            TrackItem::Box(d, s)
                        } else {
                            TrackItem::Run(d, s, e)
                        });
                    }
                };
                for (k, b) in range.iter().enumerate().skip(first) {
                    if b.x1 >= end {
                        break;
                    }
                    let i = lo + k;
                    if b.x2 - b.x1 >= min_width {
                        flush(run.take(), out);
                        out.push(TrackItem::Box(d, i));
                        wide.push(i);
                    } else {
                        run = match run {
                            Some((s, _, x2)) if b.x1 - x2 < min_width => Some((s, i + 1, b.x2)),
                            other => {
                                flush(other, out);
                                Some((i, i + 1, b.x2))
                            }
                        };
                    }
                }
                flush(run, out);
            };
        let mut level = Vec::new();
        scan(0, 0, self.levels[0].len(), &mut out, &mut level);
        let mut next = Vec::new();
        let mut d = 0;
        while !level.is_empty() && d + 1 < self.levels.len() {
            next.clear();
            for &i in &level {
                let (lo, hi) = self.children(d, i);
                scan(d + 1, lo, hi, &mut out, &mut next);
            }
            std::mem::swap(&mut level, &mut next);
            d += 1;
        }
        out
    }

    /// Ancestors from the top down to (and including) the box.
    pub fn stack(&self, depth: usize, index: usize) -> Vec<(usize, usize)> {
        let mut out = vec![(depth, index)];
        let (mut d, mut i) = (depth, index);
        while d > 0 {
            i = self.levels[d][i].parent as usize;
            d -= 1;
            out.push((d, i));
        }
        out.reverse();
        out
    }

    /// Per-bucket self time per category: `values[bucket * CATEGORY_COUNT + category]` (µs).
    pub fn activity(&self, start: f64, end: f64, buckets: usize, values: &mut [f64]) {
        if buckets == 0 || empty_range(start, end) {
            return;
        }
        let width = (end - start) / buckets as f64;
        let mut add = |x1: f64, x2: f64, cat: usize, sign: f64| {
            let (a, b) = (x1.max(start), x2.min(end));
            if b <= a {
                return;
            }
            let first = (((a - start) / width) as usize).min(buckets - 1);
            let last = (((b - start) / width) as usize).min(buckets - 1);
            for k in first..=last {
                let (bs, be) = (start + k as f64 * width, start + (k + 1) as f64 * width);
                let overlap = b.min(be) - a.max(bs);
                if overlap > 0.0 {
                    values[k * CATEGORY_COUNT + cat] += sign * overlap;
                }
            }
        };
        for (d, level) in self.levels.iter().enumerate() {
            let first = level.partition_point(|b| b.x2 <= start);
            for b in &level[first..] {
                if b.x1 >= end {
                    break;
                }
                add(b.x1, b.x2, b.category as usize, 1.0);
                if d > 0 {
                    let p = &self.levels[d - 1][b.parent as usize];
                    add(b.x1, b.x2, p.category as usize, -1.0);
                }
            }
        }
    }
}
