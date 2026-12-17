//! Performance traces (the Trace Event Format written by the Chrome DevTools
//! Performance panel, chrome://tracing, Node.js `--trace-events` and VS Code).
//!
//! [`TraceParser`] streams the (optionally gzipped) JSON; [`TraceModel`]
//! answers the `TraceMethods` of the visualizer protocol: thread list and
//! markers, level-of-detail tracks merging trace events with JS frames from
//! CPU samples, category summaries and activity histograms, and per-thread
//! call trees ([`CallTreeModel`]) optionally restricted to a time range.
//!
//! Times in the public API are µs relative to [`TraceInfo::start`].

mod categories;
mod event;
mod hierarchy;
mod markers;
mod samples;
mod stream;
mod summary;
mod threads;

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use serde::Serialize;

use crate::profile::NONE;
use crate::{CallTreeModel, Error, LocationTable};

pub use categories::{category_of, TraceCategory, CATEGORY_COUNT};
pub use markers::{InteractionPhases, MarkerKind, TraceMarker};
pub use threads::ThreadKind;

use event::{Interner, Slice, TraceBuilder, NO_ARGS};
use hierarchy::{empty_range, NameInfo, StackInfo, Track, TrackItem, KIND_JS_FRAME};
pub use hierarchy::{
    AGGREGATE_ID_BIT, FLAG_AGGREGATE, FLAG_LONG_TASK, FLAG_MATCH, FLAG_WARNING, KIND_EVENT,
    KIND_JS_FRAME as KIND_FRAME,
};
use samples::ThreadProfile;
use stream::ByteStream;
use summary::SummaryIndex;
use threads::MainFrame;

/// Producer of the trace (protocol `ITraceInfo.source`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum TraceSource {
    Devtools,
    Chrome,
    Node,
    Vscode,
    Unknown,
}

/// Protocol `ITraceThread`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TraceThread {
    pub id: u32,
    pub pid: f64,
    pub tid: f64,
    pub name: String,
    pub process_name: String,
    pub label: String,
    pub kind: ThreadKind,
    pub has_samples: bool,
    pub event_count: u32,
    pub busy_time: f64,
}

/// Protocol `ITraceInfo`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TraceInfo {
    pub source: TraceSource,
    pub start: f64,
    pub duration: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    pub threads: Vec<TraceThread>,
    pub default_thread_id: u32,
    pub markers: Vec<TraceMarker>,
    pub event_count: f64,
}

/// Protocol `ITrackQuery`.
#[derive(Debug, Clone, Copy)]
pub struct TrackQuery {
    pub thread_id: u32,
    pub start: f64,
    pub end: f64,
    pub min_width: f64,
}

/// Protocol `ITrackBoxes` (columnar, sorted by (depth, x1)).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TrackBoxes {
    pub x1: Vec<f64>,
    pub x2: Vec<f64>,
    pub depth: Vec<u16>,
    pub kind: Vec<u8>,
    pub category: Vec<u8>,
    pub name_index: Vec<u32>,
    pub names: Vec<String>,
    /// locationId for JS frames, `u32::MAX` for events.
    pub location_id: Vec<u32>,
    pub box_id: Vec<u32>,
    /// FLAG_LONG_TASK | FLAG_WARNING | FLAG_MATCH | FLAG_AGGREGATE.
    pub flags: Vec<u8>,
    pub max_depth: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ArgPair {
    pub key: String,
    pub value: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StackEntry {
    pub box_id: u32,
    pub name: String,
    pub kind: u8,
}

/// Protocol `ITrackBoxDetails`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TrackBoxDetails {
    pub box_id: u32,
    pub thread_id: u32,
    pub kind: u8,
    pub name: String,
    pub category: u8,
    pub start: f64,
    pub duration: f64,
    pub self_time: f64,
    pub depth: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trace_category: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub args: Option<Vec<ArgPair>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub location_id: Option<u32>,
    pub stack: Vec<StackEntry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TopEvent {
    pub name: String,
    pub category: u8,
    pub self_time: f64,
    pub count: u32,
}

/// Protocol `ITraceSummary`.
#[derive(Debug, Clone, PartialEq)]
pub struct TraceSummary {
    pub start: f64,
    pub end: f64,
    pub thread_id: Option<u32>,
    pub categories: [f64; CATEGORY_COUNT],
    pub top_events: Vec<TopEvent>,
}

/// Protocol `ITraceActivity`.
#[derive(Debug, Clone, PartialEq)]
pub struct TraceActivity {
    pub start: f64,
    pub end: f64,
    pub buckets: u32,
    pub category_count: u32,
    pub values: Vec<f32>,
}

/// Which boxes `track` flags as matching (`FLAG_MATCH`): by event name
/// (indexed like [`TraceModel::event_names`]) and, per thread id, by JS frame
/// locationId.
#[derive(Debug, Clone, Default)]
pub struct TraceFilter {
    pub names: Vec<bool>,
    pub locations: Vec<Option<Vec<bool>>>,
}

/// Most top events returned by `summary`.
const TOP_EVENTS: usize = 25;
/// Most buckets an activity histogram may have.
const MAX_BUCKETS: u32 = 100_000;

struct RunSummary {
    name: String,
    x1: f64,
    x2: f64,
    category: TraceCategory,
    flags: u8,
    self_time: f64,
}

struct ThreadData {
    info: TraceThread,
    slices: Vec<Slice>,
    track: Track,
    summary: SummaryIndex,
    profile: Option<ThreadProfile>,
}

struct TraceData {
    strings: Interner,
    /// Category per interned event name.
    name_categories: Vec<TraceCategory>,
    args: Interner,
    info: TraceInfo,
    /// By public thread id.
    threads: Vec<ThreadData>,
    origin: f64,
    call_trees: RefCell<HashMap<(u32, u64, u64), CallTreeModel>>,
}

/// Push parser for trace files: feed chunks of any size (gzip is detected
/// and inflated), then [`finish`](Self::finish).
pub struct TraceParser {
    stream: ByteStream<TraceBuilder>,
}

impl Default for TraceParser {
    fn default() -> Self {
        Self::new()
    }
}

impl TraceParser {
    pub fn new() -> Self {
        TraceParser {
            stream: ByteStream::new(TraceBuilder::new()),
        }
    }

    pub fn write(&mut self, chunk: &[u8]) -> Result<(), Error> {
        self.stream.write(chunk)
    }

    pub fn finish(self) -> Result<TraceModel, Error> {
        let builder = self.stream.finish()?;
        Ok(TraceModel {
            data: Rc::new(build(builder)),
            filter: None,
            aggregates: RefCell::default(),
        })
    }
}

/// A parsed trace. Clone-cheap handles with independent filters are made
/// with [`share`](Self::share).
pub struct TraceModel {
    data: Rc<TraceData>,
    filter: Option<TraceFilter>,
    /// Aggregate boxes of the latest `track` query per thread:
    /// (thread, aggregate box id) -> end index of the run.
    aggregates: RefCell<HashMap<(u32, u32), u32>>,
}

impl std::fmt::Debug for TraceModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TraceModel")
            .field("info", &self.data.info.threads.len())
            .finish()
    }
}

fn name_info(name: &str) -> NameInfo {
    NameInfo {
        category: category_of(name),
        js_invocation: categories::is_js_invocation(name),
        resets_stack: matches!(name, "RunTask" | "RunMicrotasks"),
        run_task: name == "RunTask",
        layout: matches!(name, "Layout" | "UpdateLayoutTree"),
    }
}

fn build(mut b: TraceBuilder) -> TraceData {
    b.close_open();
    let origin = if b.bounds_min.is_finite() {
        b.bounds_min
    } else if b.any_min.is_finite() {
        b.any_min
    } else {
        0.0
    };
    let end = if b.bounds_max.is_finite() {
        b.bounds_max.max(b.any_max)
    } else if b.any_max.is_finite() {
        b.any_max
    } else {
        origin
    };
    let main = MainFrame::detect(&b);
    let names: Vec<NameInfo> = b.strings.strings.iter().map(|s| name_info(s)).collect();

    // Slices grouped per raw thread; idle callbacks mapped to per-thread indices.
    let thread_count = b.threads.len();
    let mut per_thread: Vec<Vec<Slice>> = vec![Vec::new(); thread_count];
    let mut local = Vec::with_capacity(b.slices.len());
    for s in std::mem::take(&mut b.slices) {
        local.push((s.thread, per_thread[s.thread as usize].len() as u32));
        per_thread[s.thread as usize].push(s);
    }
    let mut idle_per_thread: Vec<Vec<(u32, f64)>> = vec![Vec::new(); thread_count];
    for &(global, ms) in &b.idle_callbacks {
        if let Some(&(thread, index)) = local.get(global as usize) {
            idle_per_thread[thread as usize].push((index, ms));
        }
    }
    drop(local);

    // CPU profiles per raw thread (the one with most samples wins).
    let mut profiles: Vec<Option<ThreadProfile>> = (0..thread_count).map(|_| None).collect();
    for (_, p) in std::mem::take(&mut b.profiles) {
        let Some(thread) = p.thread else { continue };
        if let Some(tp) = ThreadProfile::build(p, origin) {
            let slot = &mut profiles[thread as usize];
            if slot
                .as_ref()
                .is_none_or(|old| old.sample_count() < tp.sample_count())
            {
                *slot = Some(tp);
            }
        }
    }

    let is_node_process = |pid: i64| b.processes.get(&pid).is_some_and(|p| p.is_node);
    let mut threads: Vec<(u32, ThreadData)> = Vec::new();
    for (raw, meta) in b.threads.iter().enumerate() {
        let slices = std::mem::take(&mut per_thread[raw]);
        let profile = profiles[raw].take();
        if slices.is_empty() && profile.is_none() {
            continue;
        }
        let process = b.processes.get(&meta.pid).cloned().unwrap_or_default();
        let name = meta.name.clone().unwrap_or_default();
        let process_name = process.name.clone().unwrap_or_default();
        let kind = threads::classify(&name, &process_name, is_node_process(meta.pid));
        let worker_url = b.worker_urls.get(&meta.tid).map(String::as_str);
        let label = threads::label(kind, &name, meta.tid, meta.pid, &main, worker_url);
        let stack_info = profile.as_ref().map(|p| StackInfo::new(p.model.profile()));
        let track = hierarchy::build_track(
            &slices,
            origin,
            &names,
            profile.as_ref().map_or(&[][..], |p| &p.samples),
            profile
                .as_ref()
                .zip(stack_info.as_ref())
                .map(|(p, s)| (p.model.profile(), s)),
            &idle_per_thread[raw],
            kind != ThreadKind::Worker,
        );
        let info = TraceThread {
            id: 0,
            pid: meta.pid as f64,
            tid: meta.tid as f64,
            name,
            process_name,
            label,
            kind,
            has_samples: profile.is_some(),
            event_count: slices.len() as u32,
            busy_time: track.busy,
        };
        threads.push((
            raw as u32,
            ThreadData {
                info,
                slices,
                summary: SummaryIndex::build(&track),
                track,
                profile,
            },
        ));
    }
    // Track order, then busiest first.
    threads.sort_by(|(_, a), (_, b)| {
        let oa = threads::order(a.info.kind, &a.info.name, a.info.pid as i64, &main);
        let ob = threads::order(b.info.kind, &b.info.name, b.info.pid as i64, &main);
        oa.cmp(&ob)
            .then(b.info.busy_time.total_cmp(&a.info.busy_time))
            .then(b.info.event_count.cmp(&a.info.event_count))
            .then(a.info.tid.total_cmp(&b.info.tid))
    });
    // Unique labels: colliding ones (e.g. several ThreadPoolForegroundWorker)
    // get their tid appended.
    let mut label_counts: HashMap<String, u32> = HashMap::new();
    for (_, t) in &threads {
        *label_counts.entry(t.info.label.clone()).or_default() += 1;
    }
    for (_, t) in &mut threads {
        if label_counts[&t.info.label] > 1 {
            t.info.label = format!("{} (tid {})", t.info.label, t.info.tid);
        }
    }
    let mut raw_to_public = vec![None; thread_count];
    for (i, (raw, t)) in threads.iter_mut().enumerate() {
        t.info.id = i as u32;
        raw_to_public[*raw as usize] = Some(i as u32);
    }
    let raw_kinds: Vec<Option<ThreadKind>> = {
        let mut v = vec![None; thread_count];
        for (raw, t) in &threads {
            v[*raw as usize] = Some(t.info.kind);
        }
        v
    };

    // Default thread: the main frame's main thread, else the busiest main
    // or Node main thread, else the busiest thread.
    let default_thread_id = threads
        .iter()
        .filter(|(_, t)| {
            t.info.kind == ThreadKind::Main && main.pids.contains(&(t.info.pid as i64))
        })
        .max_by(|(_, a), (_, b)| a.info.busy_time.total_cmp(&b.info.busy_time))
        .or_else(|| {
            threads
                .iter()
                .filter(|(_, t)| {
                    matches!(t.info.kind, ThreadKind::Main) || t.info.name == "JavaScriptMainThread"
                })
                .max_by(|(_, a), (_, b)| a.info.busy_time.total_cmp(&b.info.busy_time))
        })
        .or_else(|| {
            threads
                .iter()
                .max_by(|(_, a), (_, b)| a.info.busy_time.total_cmp(&b.info.busy_time))
        })
        .map_or(0, |(_, t)| t.info.id);

    let is_main_thread =
        |raw: u32| raw_kinds.get(raw as usize).copied().flatten() == Some(ThreadKind::Main);
    let thread_id = |raw: u32| raw_to_public.get(raw as usize).copied().flatten();
    let mut markers = markers::build(&markers::MarkerInput {
        marks: &b.marks,
        asyncs: &b.asyncs,
        thread_id: &thread_id,
        is_main_thread: &is_main_thread,
        main: &main,
        origin,
    });
    // Long tasks on main threads.
    for (_, t) in &threads {
        if !matches!(t.info.kind, ThreadKind::Main) {
            continue;
        }
        for level in &t.track.levels {
            for bx in level {
                if bx.flags & FLAG_LONG_TASK != 0 {
                    markers.push(TraceMarker {
                        id: 0,
                        kind: MarkerKind::LongTask,
                        name: "Long task".into(),
                        ts: bx.x1,
                        dur: Some(bx.x2 - bx.x1),
                        thread_id: Some(t.info.id),
                        score: None,
                        interaction: None,
                    });
                }
            }
        }
    }
    markers.sort_by(|a, b| {
        a.ts.total_cmp(&b.ts)
            .then((a.kind as u8).cmp(&(b.kind as u8)))
    });
    for (i, m) in markers.iter_mut().enumerate() {
        m.id = i as u32;
    }

    let source = if b.metadata_source.as_deref() == Some("DevTools") {
        TraceSource::Devtools
    } else if b.processes.values().any(|p| p.is_node) {
        TraceSource::Node
    } else if b.processes.values().any(|p| {
        p.name.as_deref().is_some_and(|n| {
            let n = n.to_ascii_lowercase();
            n.contains("vscode")
                || n.starts_with("code ")
                || n.contains("code helper")
                || n.starts_with("code -")
        })
    }) {
        TraceSource::Vscode
    } else if b.tracing_started.is_some()
        || b.threads
            .iter()
            .any(|t| matches!(t.name.as_deref(), Some("CrRendererMain" | "CrBrowserMain")))
    {
        TraceSource::Chrome
    } else {
        TraceSource::Unknown
    };

    let info = TraceInfo {
        source,
        start: origin,
        duration: (end - origin).max(0.0),
        url: main.url.clone(),
        threads: threads.iter().map(|(_, t)| t.info.clone()).collect(),
        default_thread_id,
        markers,
        event_count: b.event_count as f64,
    };
    TraceData {
        name_categories: names.iter().map(|n| n.category).collect(),
        strings: b.strings,
        args: b.args,
        info,
        threads: threads.into_iter().map(|(_, t)| t).collect(),
        origin,
        call_trees: RefCell::default(),
    }
}

impl TraceModel {
    /// Parses a whole trace held in memory (gzip or plain JSON).
    pub fn parse(bytes: &[u8]) -> Result<TraceModel, Error> {
        let mut p = TraceParser::new();
        p.write(bytes)?;
        p.finish()
    }

    /// Another handle on the same trace with its own filter.
    pub fn share(&self) -> TraceModel {
        TraceModel {
            data: self.data.clone(),
            filter: None,
            aggregates: RefCell::default(),
        }
    }

    pub fn info(&self) -> &TraceInfo {
        &self.data.info
    }

    /// Interned event names; [`TraceFilter::names`] is indexed like this.
    pub fn event_names(&self) -> &[Box<str>] {
        &self.data.strings.strings
    }

    fn thread(&self, id: u32) -> Result<&ThreadData, Error> {
        self.data
            .threads
            .get(id as usize)
            .ok_or_else(|| Error::InvalidArgument(format!("unknown thread {id}")))
    }

    fn box_name(&self, t: &ThreadData, b: &hierarchy::TrackBox) -> String {
        self.name_of(t, b.kind, b.name)
    }

    fn name_of(&self, t: &ThreadData, kind: u8, name: u32) -> String {
        if kind == KIND_JS_FRAME {
            t.profile
                .as_ref()
                .and_then(|p| p.model.locations().function_name.get(name as usize))
                .cloned()
                .unwrap_or_default()
        } else {
            self.data.strings.get(name).to_string()
        }
    }

    fn matches(&self, thread: u32, b: &hierarchy::TrackBox) -> bool {
        let Some(f) = &self.filter else { return false };
        if b.kind == KIND_JS_FRAME {
            f.locations
                .get(thread as usize)
                .and_then(|l| l.as_ref())
                .and_then(|l| l.get(b.name as usize))
                .copied()
                .unwrap_or(false)
        } else {
            f.names.get(b.name as usize).copied().unwrap_or(false)
        }
    }

    /// Boxes of a thread's merged hierarchy overlapping the range: boxes at
    /// least `min_width` wide, and runs of adjacent narrower boxes merged into
    /// aggregate boxes ([`FLAG_AGGREGATE`]; children of both are skipped).
    pub fn track(&self, q: &TrackQuery) -> Result<TrackBoxes, Error> {
        let t = self.thread(q.thread_id)?;
        let items = t.track.query(q.start, q.end, q.min_width.max(0.0));
        let mut out = TrackBoxes {
            max_depth: t.track.max_depth(),
            ..Default::default()
        };
        let mut name_index: HashMap<(u8, u32), u32> = HashMap::new();
        let mut run_names: HashMap<String, u32> = HashMap::new();
        let mut runs = self.aggregates.borrow_mut();
        runs.retain(|&(thread, _), _| thread != q.thread_id);
        for item in items {
            match item {
                TrackItem::Box(d, i) => {
                    let b = t.track.get(d, i);
                    let key = (b.kind, b.name);
                    let index = *name_index.entry(key).or_insert_with(|| {
                        out.names.push(self.box_name(t, b));
                        out.names.len() as u32 - 1
                    });
                    out.x1.push(b.x1);
                    out.x2.push(b.x2);
                    out.depth.push(d as u16);
                    out.kind.push(b.kind);
                    out.category.push(b.category as u8);
                    out.name_index.push(index);
                    out.location_id.push(if b.kind == KIND_JS_FRAME {
                        b.name
                    } else {
                        u32::MAX
                    });
                    out.box_id.push(t.track.id(d, i));
                    let mut flags = b.flags;
                    if self.matches(q.thread_id, b) {
                        flags |= FLAG_MATCH;
                    }
                    out.flags.push(flags);
                }
                TrackItem::Run(d, lo, hi) => {
                    let run = self.run_summary(q.thread_id, t, d, lo, hi);
                    let index = *run_names.entry(run.name.clone()).or_insert_with(|| {
                        out.names.push(run.name);
                        out.names.len() as u32 - 1
                    });
                    let id = AGGREGATE_ID_BIT | t.track.id(d, lo);
                    runs.insert((q.thread_id, id), hi as u32);
                    out.x1.push(run.x1);
                    out.x2.push(run.x2);
                    out.depth.push(d as u16);
                    out.kind.push(KIND_EVENT);
                    out.category.push(run.category as u8);
                    out.name_index.push(index);
                    out.location_id.push(u32::MAX);
                    out.box_id.push(id);
                    out.flags.push(run.flags);
                }
            }
        }
        Ok(out)
    }

    /// Summary of the merged boxes `lo..hi` at depth `d`.
    fn run_summary(
        &self,
        thread: u32,
        t: &ThreadData,
        d: usize,
        lo: usize,
        hi: usize,
    ) -> RunSummary {
        let level = &t.track.levels[d][lo..hi];
        let mut by_category = [0.0; CATEGORY_COUNT];
        let mut flags = FLAG_AGGREGATE;
        let mut events = false;
        let mut self_time = 0.0;
        for b in level {
            by_category[b.category as usize] += b.x2 - b.x1;
            flags |= b.flags;
            events |= b.kind == KIND_EVENT;
            self_time += b.self_time.max(0.0);
            if flags & FLAG_MATCH == 0 && self.matches(thread, b) {
                flags |= FLAG_MATCH;
            }
        }
        let category = (0..CATEGORY_COUNT)
            .max_by(|&a, &b| by_category[a].total_cmp(&by_category[b]).then(b.cmp(&a)))
            .map_or(TraceCategory::Other, |c| TraceCategory::ALL[c]);
        let n = hi - lo;
        RunSummary {
            name: if events {
                format!("({n} events)")
            } else {
                format!("({n} JS frames)")
            },
            x1: level[0].x1,
            x2: level[n - 1].x2,
            category,
            flags,
            self_time,
        }
    }

    pub fn track_box_details(
        &self,
        thread_id: u32,
        box_id: u32,
    ) -> Result<Option<TrackBoxDetails>, Error> {
        let t = self.thread(thread_id)?;
        if box_id & AGGREGATE_ID_BIT != 0 {
            return Ok(self.run_details(thread_id, t, box_id));
        }
        let Some((depth, index)) = t.track.locate(box_id) else {
            return Ok(None);
        };
        let b = *t.track.get(depth, index);
        let stack = t
            .track
            .stack(depth, index)
            .into_iter()
            .map(|(d, i)| {
                let s = t.track.get(d, i);
                StackEntry {
                    box_id: t.track.id(d, i),
                    name: self.box_name(t, s),
                    kind: s.kind,
                }
            })
            .collect();
        let duration = b.x2 - b.x1;
        let (trace_category, args, location_id) = if b.kind == KIND_JS_FRAME {
            let args = t.profile.as_ref().map(|p| {
                let l = p.model.locations();
                let i = b.name as usize;
                let mut pairs = vec![ArgPair {
                    key: "url".into(),
                    value: l.url.get(i).cloned().unwrap_or_default(),
                }];
                if let Some(&line) = l.line_number.get(i) {
                    if line >= 0 {
                        pairs.push(ArgPair {
                            key: "line".into(),
                            value: (line + 1).to_string(),
                        });
                    }
                }
                pairs
            });
            (None, args, Some(b.name))
        } else {
            let s = &t.slices[b.slice as usize];
            let args = (s.args != NO_ARGS).then(|| flatten_args(self.data.args.get(s.args)));
            (Some(self.data.strings.get(s.cat).to_string()), args, None)
        };
        let warning = self.warning(t, &b, duration);
        Ok(Some(TrackBoxDetails {
            box_id,
            thread_id,
            kind: b.kind,
            name: self.box_name(t, &b),
            category: b.category as u8,
            start: b.x1,
            duration,
            self_time: b.self_time.max(0.0),
            depth: depth as u32,
            trace_category,
            args,
            location_id,
            stack,
            warning,
        }))
    }

    /// Details of an aggregate box from the latest `track` query on the
    /// thread: its extent, the parent stack, and the most common names (by
    /// total duration) as args.
    fn run_details(&self, thread_id: u32, t: &ThreadData, box_id: u32) -> Option<TrackBoxDetails> {
        let hi = *self.aggregates.borrow().get(&(thread_id, box_id))? as usize;
        let (depth, lo) = t.track.locate(box_id & !AGGREGATE_ID_BIT)?;
        if hi <= lo || hi > t.track.levels[depth].len() {
            return None;
        }
        let run = self.run_summary(thread_id, t, depth, lo, hi);
        let mut stack: Vec<StackEntry> = if depth > 0 {
            let parent = t.track.get(depth, lo).parent as usize;
            t.track
                .stack(depth - 1, parent)
                .into_iter()
                .map(|(d, i)| {
                    let s = t.track.get(d, i);
                    StackEntry {
                        box_id: t.track.id(d, i),
                        name: self.box_name(t, s),
                        kind: s.kind,
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        stack.push(StackEntry {
            box_id,
            name: run.name.clone(),
            kind: KIND_EVENT,
        });
        let mut by_name: HashMap<(u8, u32), (f64, u32)> = HashMap::new();
        for b in &t.track.levels[depth][lo..hi] {
            let e = by_name.entry((b.kind, b.name)).or_default();
            e.0 += b.x2 - b.x1;
            e.1 += 1;
        }
        let mut by_name: Vec<_> = by_name.into_iter().collect();
        by_name.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0).then(a.0.cmp(&b.0)));
        let mut args = vec![ArgPair {
            key: "boxes".into(),
            value: (hi - lo).to_string(),
        }];
        for &((kind, name), (total, count)) in by_name.iter().take(10) {
            args.push(ArgPair {
                key: self.name_of(t, kind, name),
                value: format!("{count} × {}", format_ms(total)),
            });
        }
        Some(TrackBoxDetails {
            box_id,
            thread_id,
            kind: KIND_EVENT,
            name: run.name,
            category: run.category as u8,
            start: run.x1,
            duration: run.x2 - run.x1,
            self_time: run.self_time,
            depth: depth as u32,
            trace_category: None,
            args: Some(args),
            location_id: None,
            stack,
            warning: None,
        })
    }

    fn warning(&self, t: &ThreadData, b: &hierarchy::TrackBox, duration: f64) -> Option<String> {
        if b.flags & FLAG_WARNING == 0 {
            return None;
        }
        if b.flags & FLAG_LONG_TASK != 0 {
            return Some(format!("Long task took {}", format_ms(duration)));
        }
        let name = self.data.strings.get(b.name);
        match name {
            "Layout" | "UpdateLayoutTree" => {
                Some("Forced reflow is a likely performance bottleneck".into())
            }
            "FireIdleCallback" => {
                let s = &t.slices[b.slice as usize];
                let allotted = (s.args != NO_ARGS)
                    .then(|| {
                        serde_json::from_str::<serde_json::Value>(self.data.args.get(s.args)).ok()
                    })
                    .flatten()
                    .and_then(|v| {
                        v.pointer("/data/allottedMilliseconds")
                            .and_then(|v| v.as_f64())
                    })
                    .unwrap_or(0.0);
                Some(format!(
                    "Idle callback execution extended beyond deadline by {}",
                    format_ms(duration - allotted * 1000.0)
                ))
            }
            _ => None,
        }
    }

    /// Self time per category over `[start, end)` for one thread or all
    /// threads, plus the top events by self time. For a single thread, Idle
    /// also includes the time not covered by any event.
    pub fn summary(
        &self,
        start: f64,
        end: f64,
        thread_id: Option<u32>,
    ) -> Result<TraceSummary, Error> {
        let threads: Vec<&ThreadData> = match thread_id {
            Some(id) => vec![self.thread(id)?],
            None => self.data.threads.iter().collect(),
        };
        let mut categories = [0.0; CATEGORY_COUNT];
        let mut top: HashMap<(u8, u32, u32), (f64, u32)> = HashMap::new();
        for t in &threads {
            let tid = t.info.id;
            let mut thread_categories = [0.0; CATEGORY_COUNT];
            t.summary
                .range(&t.track, start, end, &mut |k, self_time, count| {
                    let (kind, name) = summary::key_parts(k);
                    let category = if kind == KIND_JS_FRAME {
                        TraceCategory::Scripting
                    } else {
                        self.data
                            .name_categories
                            .get(name as usize)
                            .copied()
                            .unwrap_or(TraceCategory::System)
                    };
                    thread_categories[category as usize] += self_time;
                    let e = top
                        .entry((kind, if kind == KIND_JS_FRAME { tid } else { NONE }, name))
                        .or_default();
                    e.0 += self_time;
                    e.1 += count;
                });
            if thread_id.is_some() {
                // Idle = the part of the range (within the trace) that isn't busy.
                let range = (end.min(self.data.info.duration) - start.max(0.0)).max(0.0);
                let busy: f64 = thread_categories
                    .iter()
                    .enumerate()
                    .filter(|&(c, _)| c != TraceCategory::Idle as usize)
                    .map(|(_, v)| v)
                    .sum();
                let idle = &mut thread_categories[TraceCategory::Idle as usize];
                *idle = idle.max(range - busy);
            }
            for (c, v) in categories.iter_mut().zip(thread_categories) {
                *c += v;
            }
        }
        let mut top_events: Vec<TopEvent> = top
            .into_iter()
            .filter(|(_, (self_time, _))| *self_time > 0.0)
            .map(|((kind, tid, name), (self_time, count))| {
                let (label, category) = if kind == KIND_JS_FRAME {
                    let t = &self.data.threads[tid as usize];
                    let n = t
                        .profile
                        .as_ref()
                        .and_then(|p| {
                            p.model
                                .locations()
                                .function_name
                                .get(name as usize)
                                .cloned()
                        })
                        .unwrap_or_default();
                    (n, TraceCategory::Scripting)
                } else {
                    let n = self.data.strings.get(name);
                    (n.to_string(), category_of(n))
                };
                TopEvent {
                    name: label,
                    category: category as u8,
                    self_time,
                    count,
                }
            })
            .collect();
        // Merge entries with the same name (e.g. a function on several threads).
        top_events.sort_by(|a, b| a.name.cmp(&b.name).then(a.category.cmp(&b.category)));
        top_events.dedup_by(|b, a| {
            if a.name == b.name && a.category == b.category {
                a.self_time += b.self_time;
                a.count += b.count;
                true
            } else {
                false
            }
        });
        top_events.sort_by(|a, b| {
            b.self_time
                .total_cmp(&a.self_time)
                .then(a.name.cmp(&b.name))
        });
        top_events.truncate(TOP_EVENTS);
        for c in &mut categories {
            *c = c.max(0.0);
        }
        Ok(TraceSummary {
            start,
            end,
            thread_id,
            categories,
            top_events,
        })
    }

    /// Busy fraction per category in `buckets` columns over `[start, end)`.
    pub fn activity(
        &self,
        thread_id: u32,
        start: f64,
        end: f64,
        buckets: u32,
    ) -> Result<TraceActivity, Error> {
        let t = self.thread(thread_id)?;
        let buckets = buckets.clamp(1, MAX_BUCKETS);
        let mut values = vec![0.0f64; buckets as usize * CATEGORY_COUNT];
        t.track.activity(start, end, buckets as usize, &mut values);
        let width = if end > start {
            (end - start) / buckets as f64
        } else {
            1.0
        };
        Ok(TraceActivity {
            start,
            end,
            buckets,
            category_count: CATEGORY_COUNT as u32,
            values: values
                .iter()
                .map(|v| (v / width).clamp(0.0, 1.0) as f32)
                .collect(),
        })
    }

    /// The thread's CPU call tree, optionally restricted to `[start, end)`.
    /// Returns a new handle (own filter and view state) on cached data; its
    /// locationIds match the JS frames in [`track`](Self::track).
    pub fn call_tree(
        &self,
        thread_id: u32,
        start: Option<f64>,
        end: Option<f64>,
    ) -> Result<CallTreeModel, Error> {
        let t = self.thread(thread_id)?;
        let Some(profile) = &t.profile else {
            return Err(Error::InvalidArgument(format!(
                "thread {thread_id} has no CPU samples"
            )));
        };
        let (start, end) = (
            start.unwrap_or(f64::NEG_INFINITY),
            end.unwrap_or(f64::INFINITY),
        );
        if start == f64::NEG_INFINITY && end == f64::INFINITY {
            return Ok(profile.model.share());
        }
        if empty_range(start, end) || start.is_nan() {
            return Err(Error::InvalidArgument("empty call tree range".into()));
        }
        let key = (thread_id, start.to_bits(), end.to_bits());
        let mut cache = self.data.call_trees.borrow_mut();
        if let Some(m) = cache.get(&key) {
            return Ok(m.share());
        }
        let model = profile.range_model(start, end, self.data.origin)?;
        if cache.len() >= 32 {
            cache.clear();
        }
        let handle = model.share();
        cache.insert(key, model);
        Ok(handle)
    }

    /// Sets (or clears) the filter used to flag matching boxes. Returns the
    /// number of matching names and JS locations.
    pub fn set_filter(&mut self, filter: Option<TraceFilter>) -> usize {
        let count = filter.as_ref().map_or(0, |f| {
            f.names.iter().filter(|&&m| m).count()
                + f.locations
                    .iter()
                    .flatten()
                    .map(|l| l.iter().filter(|&&m| m).count())
                    .sum::<usize>()
        });
        self.filter = filter;
        count
    }

    /// The location table of a thread's full call tree (`None` for threads
    /// without samples); JS frame `locationId`s index it.
    pub fn thread_locations(&self, thread_id: u32) -> Result<Option<&LocationTable>, Error> {
        Ok(self
            .thread(thread_id)?
            .profile
            .as_ref()
            .map(|p| p.model.locations()))
    }

    /// The full-range call tree of a thread with samples (for evaluating
    /// filters over its locations).
    pub fn thread_call_tree(&self, thread_id: u32) -> Option<&CallTreeModel> {
        self.data
            .threads
            .get(thread_id as usize)?
            .profile
            .as_ref()
            .map(|p| &p.model)
    }
}

fn format_ms(us: f64) -> String {
    let ms = us / 1000.0;
    if ms >= 100.0 {
        format!("{ms:.0} ms")
    } else {
        format!("{ms:.1} ms")
    }
}

/// Flattens event args to display pairs: top-level scalars, and one level of
/// nested objects (`data.url`). Values are bounded in length.
fn flatten_args(text: &str) -> Vec<ArgPair> {
    const MAX_PAIRS: usize = 40;
    const MAX_VALUE: usize = 300;
    let clip = |mut s: String| {
        if s.len() > MAX_VALUE {
            let mut end = MAX_VALUE;
            while !s.is_char_boundary(end) {
                end -= 1;
            }
            s.truncate(end);
            s.push('…');
        }
        s
    };
    let show = |v: &serde_json::Value| match v {
        serde_json::Value::String(s) => clip(s.clone()),
        other => clip(other.to_string()),
    };
    let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(text) else {
        return vec![ArgPair {
            key: "args".into(),
            value: clip(text.to_string()),
        }];
    };
    let mut out = Vec::new();
    for (k, v) in &map {
        match v {
            serde_json::Value::Object(inner) => {
                for (k2, v2) in inner {
                    out.push(ArgPair {
                        key: format!("{k}.{k2}"),
                        value: show(v2),
                    });
                }
            }
            v => out.push(ArgPair {
                key: k.clone(),
                value: show(v),
            }),
        }
        if out.len() >= MAX_PAIRS {
            break;
        }
    }
    out.truncate(MAX_PAIRS);
    out
}
