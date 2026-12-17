//! Parsing of individual trace events and their compact storage.
//!
//! Each event is deserialized from its own JSON text with borrowed strings.
//! `args` is captured as raw JSON and only parsed for the few event types the
//! model needs; otherwise a bounded copy is kept for the details view.

use std::borrow::Cow;

use serde::de::{self, Deserializer, Visitor};
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::cpu_stream::{CpuProfileStream, RawCpuProfile, RawNode, RawNodes};
use crate::fxhash::FxHashMap;
use crate::parse::RawCallFrame;
use crate::Error;

use super::stream::Sink;

/// A pid/tid/id value: a number or a string in the wild.
#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) enum IdValue<'a> {
    #[default]
    None,
    Num(i64),
    Str(Cow<'a, str>),
}

impl IdValue<'_> {
    pub fn to_key(&self) -> String {
        match self {
            IdValue::None => String::new(),
            IdValue::Num(n) => n.to_string(),
            IdValue::Str(s) => s.to_string(),
        }
    }
}

impl<'de: 'a, 'a> Deserialize<'de> for IdValue<'a> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = IdValue<'de>;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a number or string id")
            }
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(IdValue::Num(v))
            }
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(IdValue::Num(v as i64))
            }
            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
                Ok(IdValue::Num(v as i64))
            }
            fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(IdValue::Str(Cow::Borrowed(v)))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(IdValue::Str(Cow::Owned(v.to_string())))
            }
            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(IdValue::None)
            }
            fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
                Ok(IdValue::Num(v as i64))
            }
        }
        d.deserialize_any(V)
    }
}

/// A number that may also be given as a string (or null).
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Num(pub f64);

impl<'de> Deserialize<'de> for Num {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl Visitor<'_> for V {
            type Value = Num;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a number")
            }
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Num, E> {
                Ok(Num(v as f64))
            }
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Num, E> {
                Ok(Num(v as f64))
            }
            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Num, E> {
                Ok(Num(v))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Num, E> {
                Ok(Num(v.trim().parse().unwrap_or(0.0)))
            }
            fn visit_unit<E: de::Error>(self) -> Result<Num, E> {
                Ok(Num(0.0))
            }
            fn visit_bool<E: de::Error>(self, _: bool) -> Result<Num, E> {
                Ok(Num(0.0))
            }
        }
        d.deserialize_any(V)
    }
}

#[derive(Deserialize, Debug, Default)]
pub(crate) struct Id2<'a> {
    #[serde(default, borrow)]
    pub local: IdValue<'a>,
    #[serde(default, borrow)]
    pub global: IdValue<'a>,
}

#[derive(Deserialize, Debug)]
pub(crate) struct RawEvent<'a> {
    #[serde(default, borrow)]
    pub name: Cow<'a, str>,
    #[serde(default, borrow)]
    pub cat: Cow<'a, str>,
    #[serde(default, borrow)]
    pub ph: Cow<'a, str>,
    #[serde(default)]
    pub ts: Num,
    #[serde(default)]
    pub dur: Option<Num>,
    #[serde(default, borrow)]
    pub pid: IdValue<'a>,
    #[serde(default, borrow)]
    pub tid: IdValue<'a>,
    #[serde(default, borrow)]
    pub id: IdValue<'a>,
    #[serde(default, borrow)]
    pub id2: Option<Id2<'a>>,
    #[serde(default, borrow)]
    pub args: Option<&'a RawValue>,
}

impl RawEvent<'_> {
    /// DevTools' `extractId`: `id ?? id2.global ?? id2.local`.
    pub fn async_id(&self) -> Option<String> {
        if self.id != IdValue::None {
            return Some(self.id.to_key());
        }
        let id2 = self.id2.as_ref()?;
        if id2.global != IdValue::None {
            Some(id2.global.to_key())
        } else if id2.local != IdValue::None {
            Some(id2.local.to_key())
        } else {
            None
        }
    }

    fn args<'b, T: Deserialize<'b>>(&'b self) -> Option<T> {
        serde_json::from_str(self.args?.get()).ok()
    }
}

/// String interner (event names, categories, args summaries).
#[derive(Debug, Default)]
pub(crate) struct Interner {
    ids: FxHashMap<Box<str>, u32>,
    pub strings: Vec<Box<str>>,
}

impl Interner {
    pub fn intern(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.ids.get(s) {
            return id;
        }
        let id = self.strings.len() as u32;
        self.strings.push(s.into());
        self.ids.insert(s.into(), id);
        id
    }

    pub fn get(&self, id: u32) -> &str {
        self.strings.get(id as usize).map_or("", |s| s)
    }
}

pub(crate) const NO_ARGS: u32 = u32::MAX;
/// Longest `args` text kept for the details view.
const MAX_ARGS_TEXT: usize = 2048;

/// A duration event (`X`, or a `B`/`E` pair). Times are absolute µs.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Slice {
    pub ts: f64,
    pub dur: f64,
    pub thread: u32,
    pub name: u32,
    pub cat: u32,
    pub args: u32,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct ThreadMeta {
    pub pid: i64,
    pub tid: i64,
    pub name: Option<String>,
    pub sort_index: Option<f64>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct ProcessMeta {
    pub name: Option<String>,
    pub labels: Option<String>,
    pub sort_index: Option<f64>,
    /// The process emitted Node.js metadata (`M` event named "node").
    pub is_node: bool,
}

/// A frame from TracingStartedInBrowser / FrameCommittedInBrowser.
#[derive(Deserialize, Debug, Clone, Default)]
#[serde(rename_all = "camelCase")]
pub(crate) struct TraceFrame {
    #[serde(default)]
    pub frame: String,
    #[serde(default)]
    pub url: String,
    #[serde(default)]
    pub parent: Option<String>,
    #[serde(default)]
    pub process_id: Option<Num>,
    #[serde(default)]
    pub is_outermost_main_frame: Option<bool>,
    #[serde(default)]
    pub is_in_primary_main_frame: Option<bool>,
}

/// Page-load and timing instants used for markers.
#[derive(Debug, Clone)]
pub(crate) enum MarkKind {
    NavigationStart {
        url: String,
    },
    FirstPaint,
    FirstContentfulPaint,
    LargestContentfulPaint {
        candidate: f64,
        navigation_id: String,
    },
    DomContentLoaded,
    Load,
    UserMark {
        name: String,
    },
    TimeStamp {
        message: String,
    },
    /// A layout shift without recent input, with its weighted score.
    LayoutShift {
        score: f64,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct RawMark {
    pub ts: f64,
    pub thread: u32,
    /// Frame id the event belongs to, if given.
    pub frame: Option<String>,
    /// `isOutermostMainFrame`/`isMainFrame` from the args, if given.
    pub main_frame_hint: Option<bool>,
    pub kind: MarkKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AsyncKind {
    /// performance.measure (cat blink.user_timing) or node.perf.usertiming.
    Measure,
    /// console.time/timeEnd (cat blink.console).
    Console,
    EventTiming,
}

#[derive(Deserialize, Debug, Clone, Default)]
#[serde(rename_all = "camelCase")]
pub(crate) struct EventTimingData {
    #[serde(default, rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub interaction_id: Option<Num>,
    #[serde(default)]
    pub duration: Option<Num>,
    #[serde(default)]
    pub processing_start: Option<Num>,
    #[serde(default)]
    pub processing_end: Option<Num>,
    #[serde(default)]
    pub time_stamp: Option<Num>,
}

#[derive(Debug, Clone)]
pub(crate) struct AsyncEdge {
    pub begin: bool,
    pub ts: f64,
    pub thread: u32,
    pub kind: AsyncKind,
    /// DevTools' synthetic id: `cat:id:name`.
    pub key: String,
    pub name: String,
    pub timing: Option<EventTimingData>,
}

/// CPU profile pieces for one `Profile` id.
#[derive(Debug, Default)]
pub(crate) struct ProfileBuilder {
    pub thread: Option<u32>,
    /// Absolute µs of the Profile head event (DevTools aligns samples to it).
    pub start: Option<f64>,
    pub nodes: RawNodes,
    pub samples: Vec<i64>,
    pub deltas: Vec<f64>,
    /// A complete legacy `CpuProfile` event.
    pub legacy: Option<RawCpuProfile>,
}

#[derive(Deserialize)]
struct NameArgs {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    sort_index: Option<Num>,
    #[serde(default)]
    labels: Option<String>,
}

#[derive(Deserialize)]
struct DataArgs<T> {
    data: Option<T>,
}

#[derive(Deserialize)]
struct FramesData {
    #[serde(default)]
    frames: Vec<TraceFrame>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct WorkerData {
    #[serde(default)]
    worker_thread_id: Option<Num>,
    #[serde(default)]
    url: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct PageLoadData {
    #[serde(default, rename = "documentLoaderURL")]
    document_loader_url: Option<String>,
    #[serde(default)]
    navigation_id: Option<String>,
    #[serde(default)]
    candidate_index: Option<Num>,
    #[serde(default)]
    frame: Option<String>,
    #[serde(default)]
    is_outermost_main_frame: Option<bool>,
    #[serde(default)]
    is_main_frame: Option<bool>,
    #[serde(default)]
    message: Option<String>,
    #[serde(default, rename = "had_recent_input")]
    had_recent_input: Option<bool>,
    #[serde(default, rename = "weighted_score_delta")]
    weighted_score_delta: Option<Num>,
    #[serde(default)]
    score: Option<Num>,
}

#[derive(Deserialize, Default)]
struct PageLoadArgs {
    #[serde(default)]
    frame: Option<String>,
    #[serde(default)]
    data: Option<PageLoadData>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct IdleCallbackData {
    #[serde(default)]
    allotted_milliseconds: Option<Num>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ChunkData<'a> {
    #[serde(default, borrow)]
    cpu_profile: Option<ChunkProfile<'a>>,
    #[serde(default)]
    time_deltas: Option<Vec<Num>>,
}

#[derive(Deserialize)]
struct ChunkProfile<'a> {
    #[serde(default, borrow)]
    nodes: Option<Vec<ChunkNode<'a>>>,
    #[serde(default)]
    samples: Option<Vec<Num>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ChunkNode<'a> {
    id: Num,
    #[serde(borrow)]
    call_frame: RawCallFrame<'a>,
    #[serde(default)]
    parent: Option<Num>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct LegacyProfileData<'a> {
    #[serde(default, borrow)]
    cpu_profile: Option<&'a RawValue>,
    #[serde(default)]
    time_deltas: Option<Vec<f64>>,
}

/// Everything collected while streaming events.
#[derive(Debug, Default)]
pub(crate) struct TraceBuilder {
    pub strings: Interner,
    pub args: Interner,
    pub metadata_source: Option<String>,
    pub threads: Vec<ThreadMeta>,
    thread_index: FxHashMap<(i64, i64), u32>,
    string_ids: FxHashMap<String, i64>,
    pub processes: FxHashMap<i64, ProcessMeta>,
    pub slices: Vec<Slice>,
    /// Open `B` events per thread (indices into `slices`).
    open: FxHashMap<u32, Vec<u32>>,
    /// FireIdleCallback slices: (slice index, allotted ms).
    pub idle_callbacks: Vec<(u32, f64)>,
    pub marks: Vec<RawMark>,
    pub asyncs: Vec<AsyncEdge>,
    pub profiles: FxHashMap<(i64, String), ProfileBuilder>,
    /// Frames from TracingStartedInBrowser (in order) and FrameCommittedInBrowser.
    pub started_frames: Vec<TraceFrame>,
    pub committed_frames: Vec<TraceFrame>,
    pub tracing_started: Option<f64>,
    /// workerThreadId -> url (TracingSessionIdForWorker).
    pub worker_urls: FxHashMap<i64, String>,
    pub event_count: u64,
    pub skipped_events: u64,
    /// DevTools trace bounds: B/E/X/I events with ts != 0, excluding `::UMA`.
    pub bounds_min: f64,
    pub bounds_max: f64,
    /// Fallback bounds over every timed event.
    pub any_min: f64,
    pub any_max: f64,
}

impl TraceBuilder {
    pub fn new() -> Self {
        TraceBuilder {
            bounds_min: f64::INFINITY,
            bounds_max: f64::NEG_INFINITY,
            any_min: f64::INFINITY,
            any_max: f64::NEG_INFINITY,
            ..Default::default()
        }
    }

    fn id_key(&mut self, v: &IdValue) -> i64 {
        match v {
            IdValue::None => 0,
            IdValue::Num(n) => *n,
            IdValue::Str(s) => {
                let next = i64::MIN / 2 + self.string_ids.len() as i64;
                *self.string_ids.entry(s.to_string()).or_insert(next)
            }
        }
    }

    pub fn thread(&mut self, pid: i64, tid: i64) -> u32 {
        let next = self.threads.len() as u32;
        *self.thread_index.entry((pid, tid)).or_insert_with(|| {
            self.threads.push(ThreadMeta {
                pid,
                tid,
                ..Default::default()
            });
            next
        })
    }

    fn args_id(&mut self, e: &RawEvent) -> u32 {
        match e.args {
            Some(raw) => {
                let text = raw.get().trim();
                if text == "{}" || text == "null" {
                    return NO_ARGS;
                }
                let mut end = text.len().min(MAX_ARGS_TEXT);
                while !text.is_char_boundary(end) {
                    end -= 1;
                }
                self.args.intern(&text[..end])
            }
            None => NO_ARGS,
        }
    }

    fn ingest(&mut self, e: RawEvent) -> Result<(), Error> {
        self.event_count += 1;
        let ph = e.ph.as_bytes().first().copied().unwrap_or(b' ');
        let ts = if e.ts.0.is_finite() { e.ts.0 } else { 0.0 };
        if ph != b'M' && ts != 0.0 {
            self.any_min = self.any_min.min(ts);
            self.any_max = self.any_max.max(ts);
            if matches!(ph, b'B' | b'E' | b'X' | b'I') && !e.name.ends_with("::UMA") {
                let dur = e.dur.map_or(0.0, |d| d.0).max(0.0);
                let end = if (ts + dur).is_finite() { ts + dur } else { ts };
                self.bounds_min = self.bounds_min.min(ts);
                self.bounds_max = self.bounds_max.max(end);
                self.any_max = self.any_max.max(end);
            }
        }
        let pid = self.id_key(&e.pid);
        let tid = self.id_key(&e.tid);
        match ph {
            b'M' => self.metadata_event(&e, pid, tid),
            b'X' => {
                let thread = self.thread(pid, tid);
                let dur = e.dur.map_or(0.0, |d| d.0);
                let dur = if dur.is_finite() && dur > 0.0 {
                    dur
                } else {
                    0.0
                };
                if e.name == "CpuProfile" {
                    self.legacy_profile(&e, pid, thread);
                }
                self.push_slice(&e, ts, dur, thread);
            }
            b'B' => {
                let thread = self.thread(pid, tid);
                let index = self.push_slice(&e, ts, f64::NAN, thread);
                self.open.entry(thread).or_default().push(index);
            }
            b'E' => {
                let thread = self.thread(pid, tid);
                self.close_slice(thread, &e.name, ts);
            }
            b'I' | b'i' | b'R' | b'n' => self.instant(&e, ts, pid, tid),
            b'b' | b'e' => self.async_edge(&e, ph == b'b', ts, pid, tid),
            b'P' => self.profile_event(&e, ts, pid, tid),
            _ => {}
        }
        Ok(())
    }

    fn push_slice(&mut self, e: &RawEvent, ts: f64, dur: f64, thread: u32) -> u32 {
        let index = self.slices.len() as u32;
        let name = self.strings.intern(&e.name);
        let cat = self.strings.intern(&e.cat);
        let args = self.args_id(e);
        if e.name == "FireIdleCallback" {
            if let Some(d) = e.args::<DataArgs<IdleCallbackData>>().and_then(|a| a.data) {
                if let Some(ms) = d.allotted_milliseconds {
                    self.idle_callbacks.push((index, ms.0));
                }
            }
        }
        self.slices.push(Slice {
            ts,
            dur,
            thread,
            name,
            cat,
            args,
        });
        index
    }

    /// Closes the innermost open `B` with the same name (any, if the `E` has
    /// no name). Events opened above it are closed too; an unmatched `E` is
    /// ignored.
    fn close_slice(&mut self, thread: u32, name: &str, ts: f64) {
        let Some(stack) = self.open.get_mut(&thread) else {
            return;
        };
        let position = if name.is_empty() {
            stack.len().checked_sub(1)
        } else {
            stack
                .iter()
                .rposition(|&i| self.strings.get(self.slices[i as usize].name) == name)
        };
        if let Some(p) = position {
            for &i in &stack[p..] {
                let s = &mut self.slices[i as usize];
                s.dur = (ts - s.ts).max(0.0);
            }
            stack.truncate(p);
        }
    }

    fn metadata_event(&mut self, e: &RawEvent, pid: i64, tid: i64) {
        let Some(args) = e.args::<NameArgs>() else {
            if e.name == "node" {
                self.processes.entry(pid).or_default().is_node = true;
            }
            return;
        };
        match e.name.as_ref() {
            "thread_name" => {
                let t = self.thread(pid, tid);
                self.threads[t as usize].name = args.name;
            }
            "thread_sort_index" => {
                let t = self.thread(pid, tid);
                self.threads[t as usize].sort_index = args.sort_index.map(|n| n.0);
            }
            "process_name" => self.processes.entry(pid).or_default().name = args.name,
            "process_labels" => self.processes.entry(pid).or_default().labels = args.labels,
            "process_sort_index" => {
                self.processes.entry(pid).or_default().sort_index = args.sort_index.map(|n| n.0)
            }
            "node" => self.processes.entry(pid).or_default().is_node = true,
            _ => {}
        }
    }

    fn instant(&mut self, e: &RawEvent, ts: f64, pid: i64, tid: i64) {
        let name = e.name.as_ref();
        match name {
            "TracingStartedInBrowser" => {
                if self.tracing_started.is_none() {
                    self.tracing_started = Some(ts);
                }
                if let Some(d) = e.args::<DataArgs<FramesData>>().and_then(|a| a.data) {
                    self.started_frames.extend(d.frames);
                }
                return;
            }
            "FrameCommittedInBrowser" => {
                if let Some(f) = e.args::<DataArgs<TraceFrame>>().and_then(|a| a.data) {
                    self.committed_frames.push(f);
                }
                return;
            }
            "TracingSessionIdForWorker" => {
                if let Some(d) = e.args::<DataArgs<WorkerData>>().and_then(|a| a.data) {
                    if let (Some(t), Some(url)) = (d.worker_thread_id, d.url) {
                        self.worker_urls.insert(t.0 as i64, url);
                    }
                }
                return;
            }
            _ => {}
        }
        let user_timing = e.cat == "blink.user_timing" || e.cat.contains("node.perf.usertiming");
        let interesting = user_timing
            || matches!(
                name,
                "navigationStart"
                    | "firstPaint"
                    | "firstContentfulPaint"
                    | "largestContentfulPaint::Candidate"
                    | "MarkDOMContent"
                    | "MarkLoad"
                    | "TimeStamp"
                    | "LayoutShift"
            );
        if !interesting {
            return;
        }
        let args = e.args::<PageLoadArgs>().unwrap_or_default();
        let data = args.data.unwrap_or_default();
        let kind = match name {
            "navigationStart" => match data.document_loader_url.clone() {
                Some(url) if !url.is_empty() => MarkKind::NavigationStart { url },
                _ => return,
            },
            "firstPaint" => MarkKind::FirstPaint,
            "firstContentfulPaint" => MarkKind::FirstContentfulPaint,
            "largestContentfulPaint::Candidate" => MarkKind::LargestContentfulPaint {
                candidate: data.candidate_index.map_or(0.0, |n| n.0),
                navigation_id: data.navigation_id.clone().unwrap_or_default(),
            },
            "MarkDOMContent" => MarkKind::DomContentLoaded,
            "MarkLoad" => MarkKind::Load,
            "TimeStamp" => MarkKind::TimeStamp {
                message: data.message.clone().unwrap_or_default(),
            },
            "LayoutShift" => {
                if data.had_recent_input == Some(true) {
                    return;
                }
                match data.weighted_score_delta.or(data.score) {
                    Some(s) if s.0.is_finite() => MarkKind::LayoutShift { score: s.0 },
                    _ => return,
                }
            }
            _ if user_timing && !matches!(e.ph.as_ref(), "n") => {
                if IGNORED_USER_TIMING.contains(&name) {
                    return;
                }
                MarkKind::UserMark {
                    name: name.to_string(),
                }
            }
            _ => return,
        };
        let thread = self.thread(pid, tid);
        let frame = match name {
            "MarkDOMContent" | "MarkLoad" | "TimeStamp" => data.frame.clone().or(args.frame),
            _ => args.frame.or(data.frame.clone()),
        };
        self.marks.push(RawMark {
            ts,
            thread,
            frame,
            main_frame_hint: data.is_outermost_main_frame.or(data.is_main_frame),
            kind,
        });
    }

    fn async_edge(&mut self, e: &RawEvent, begin: bool, ts: f64, pid: i64, tid: i64) {
        let kind = if e.name == "EventTiming" {
            AsyncKind::EventTiming
        } else if e.cat == "blink.user_timing" || e.cat.contains("node.perf.usertiming") {
            AsyncKind::Measure
        } else if e.cat == "blink.console" {
            AsyncKind::Console
        } else {
            return;
        };
        let Some(id) = e.async_id() else { return };
        let timing = if begin && kind == AsyncKind::EventTiming {
            e.args::<DataArgs<EventTimingData>>().and_then(|a| a.data)
        } else {
            None
        };
        let thread = self.thread(pid, tid);
        self.asyncs.push(AsyncEdge {
            begin,
            ts,
            thread,
            kind,
            key: format!("{}:{}:{}", e.cat, id, e.name),
            name: e.name.to_string(),
            timing,
        });
    }

    fn profile_event(&mut self, e: &RawEvent, ts: f64, pid: i64, tid: i64) {
        let Some(id) = e.async_id() else { return };
        match e.name.as_ref() {
            "Profile" => {
                let thread = self.thread(pid, tid);
                let p = self.profiles.entry((pid, id)).or_default();
                // The head event's thread is the sampled thread; its ts is the
                // profile start on the trace clock.
                p.thread = Some(thread);
                p.start = Some(ts);
            }
            "ProfileChunk" => {
                let Some(data) = e.args::<DataArgs<ChunkData>>().and_then(|a| a.data) else {
                    return;
                };
                let fallback_thread = self.thread(pid, tid);
                let p = self.profiles.entry((pid, id)).or_default();
                p.thread.get_or_insert(fallback_thread);
                if let Some(cpu) = data.cpu_profile {
                    for node in cpu.nodes.into_iter().flatten() {
                        let frame = p.nodes.frames.intern(&node.call_frame);
                        let index = p.nodes.nodes.len() as u32;
                        if let Some(parent) = node.parent {
                            p.nodes.parents.push((index, parent.0 as i64));
                        }
                        p.nodes.nodes.push(RawNode {
                            id: node.id.0 as i64,
                            frame,
                            hit_count: 0,
                            ticks: 0,
                            children_end: p.nodes.children.len() as u32,
                        });
                    }
                    let samples = cpu.samples.unwrap_or_default();
                    let deltas = data.time_deltas.unwrap_or_default();
                    // DevTools drops chunks whose lengths disagree; keep the common prefix.
                    let n = samples.len().min(deltas.len());
                    p.samples.extend(samples[..n].iter().map(|s| s.0 as i64));
                    p.deltas.extend(deltas[..n].iter().map(|d| {
                        if d.0.is_finite() {
                            d.0
                        } else {
                            0.0
                        }
                    }));
                }
            }
            _ => {}
        }
    }

    /// Legacy `CpuProfile` (ph X): a complete Profiler.Profile in
    /// `args.data.cpuProfile`, with `timeDeltas` possibly next to it.
    fn legacy_profile(&mut self, e: &RawEvent, pid: i64, thread: u32) {
        let Some(data) = e.args::<DataArgs<LegacyProfileData>>().and_then(|a| a.data) else {
            return;
        };
        let Some(raw) = data.cpu_profile else { return };
        let Ok(mut profile) = CpuProfileStream::parse(raw.get().as_bytes()) else {
            return;
        };
        if profile.time_deltas.is_none() {
            profile.time_deltas = data.time_deltas;
        }
        let key = (pid, format!("CpuProfile:{}", self.profiles.len()));
        self.profiles.insert(
            key,
            ProfileBuilder {
                thread: Some(thread),
                legacy: Some(profile),
                ..Default::default()
            },
        );
    }

    /// `B` events left open at the end of the trace keep a zero duration, as
    /// in DevTools (RendererHandler), so they don't show up in tracks; they
    /// typically are the task that was running when tracing stopped.
    pub fn close_open(&mut self) {
        for stack in std::mem::take(&mut self.open).into_values() {
            for i in stack {
                self.slices[i as usize].dur = 0.0;
            }
        }
    }
}

/// Resource and navigation timing names DevTools leaves off the timings track.
const IGNORED_USER_TIMING: &[&str] = &[
    "workerStart",
    "redirectStart",
    "redirectEnd",
    "fetchStart",
    "domainLookupStart",
    "domainLookupEnd",
    "connectStart",
    "connectEnd",
    "secureConnectionStart",
    "requestStart",
    "responseStart",
    "responseEnd",
    "navigationStart",
    "unloadEventStart",
    "unloadEventEnd",
    "commitNavigationEnd",
    "domLoading",
    "domInteractive",
    "domContentLoadedEventStart",
    "domContentLoadedEventEnd",
    "domComplete",
    "loadEventStart",
    "loadEventEnd",
];

#[derive(Deserialize)]
struct Metadata {
    #[serde(default)]
    source: Option<String>,
}

impl Sink for TraceBuilder {
    fn oversized_event(&mut self) {
        self.skipped_events += 1;
    }

    fn event(&mut self, json: &[u8]) -> Result<(), Error> {
        match serde_json::from_slice::<RawEvent>(json) {
            Ok(e) => self.ingest(e),
            Err(_) => {
                // A malformed event is skipped rather than failing the trace.
                self.skipped_events += 1;
                Ok(())
            }
        }
    }

    fn metadata(&mut self, json: &[u8]) -> Result<(), Error> {
        if let Ok(m) = serde_json::from_slice::<Metadata>(json) {
            self.metadata_source = m.source;
        }
        Ok(())
    }
}
