//! Timeline markers: page load metrics, user timings, console timings,
//! interactions and long tasks, following DevTools' PageLoadMetricsHandler,
//! UserTimingsHandler and UserInteractionsHandler.

use std::collections::HashMap;

use serde::Serialize;

use super::event::{AsyncEdge, AsyncKind, EventTimingData, MarkKind, RawMark};
use super::threads::MainFrame;

/// Protocol `TraceMarkerKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[repr(u8)]
pub enum MarkerKind {
    Navigation = 0,
    FirstPaint = 1,
    FirstContentfulPaint = 2,
    LargestContentfulPaint = 3,
    DOMContentLoaded = 4,
    Load = 5,
    UserMark = 6,
    UserMeasure = 7,
    Console = 8,
    Interaction = 9,
    LongTask = 10,
    Other = 11,
    LayoutShift = 12,
}

/// Protocol `ITraceMarker.interaction`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct InteractionPhases {
    #[serde(rename = "type")]
    pub kind: String,
    pub input_delay: f64,
    pub processing_duration: f64,
    pub presentation_delay: f64,
}

/// Protocol `ITraceMarker` (times in µs relative to the trace start).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TraceMarker {
    pub id: u32,
    #[serde(serialize_with = "kind_as_number")]
    pub kind: MarkerKind,
    pub name: String,
    pub ts: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dur: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thread_id: Option<u32>,
    /// Layout shifts: the shift score (DevTools `weighted_score_delta`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub interaction: Option<InteractionPhases>,
}

fn kind_as_number<S: serde::Serializer>(k: &MarkerKind, s: S) -> Result<S::Ok, S::Error> {
    s.serialize_u8(*k as u8)
}

pub(crate) struct MarkerInput<'a> {
    pub marks: &'a [RawMark],
    pub asyncs: &'a [AsyncEdge],
    /// Raw thread index -> public thread id.
    pub thread_id: &'a dyn Fn(u32) -> Option<u32>,
    /// Raw thread index -> whether it's a renderer main thread of the main frame.
    pub is_main_thread: &'a dyn Fn(u32) -> bool,
    pub main: &'a MainFrame,
    pub origin: f64,
}

/// A begin/end pair of async events.
struct Pair<'a> {
    begin: &'a AsyncEdge,
    end: &'a AsyncEdge,
}

/// DevTools `matchEvents`: begins stacked per synthetic id, an end pops the
/// most recent begin with its id.
fn pair_async(edges: &[AsyncEdge], kind: AsyncKind) -> Vec<Pair<'_>> {
    let mut sorted: Vec<&AsyncEdge> = edges.iter().filter(|e| e.kind == kind).collect();
    sorted.sort_by(|a, b| a.ts.total_cmp(&b.ts));
    let mut open: HashMap<&str, Vec<&AsyncEdge>> = HashMap::new();
    let mut out = Vec::new();
    for e in sorted {
        if e.begin {
            open.entry(&e.key).or_default().push(e);
        } else if let Some(begin) = open.get_mut(e.key.as_str()).and_then(|s| s.pop()) {
            if e.ts >= begin.ts {
                out.push(Pair { begin, end: e });
            }
        }
    }
    out
}

fn interaction_category(kind: &str) -> u8 {
    match kind {
        "pointerdown" | "touchstart" | "pointerup" | "touchend" | "mousedown" | "mouseup"
        | "click" => 0,
        "keydown" | "keypress" | "keyup" => 1,
        _ => 2,
    }
}

struct Interaction<'a> {
    ts: f64,
    end: f64,
    thread: u32,
    data: &'a EventTimingData,
    processing_start: f64,
    processing_end: f64,
}

pub(crate) fn build(input: &MarkerInput) -> Vec<TraceMarker> {
    let rel = |ts: f64| ts - input.origin;
    let mut markers: Vec<TraceMarker> = Vec::new();
    let mut push = |kind, name: String, ts: f64, dur: Option<f64>, thread: u32, interaction| {
        markers.push(TraceMarker {
            id: 0,
            kind,
            name,
            ts: rel(ts),
            dur,
            thread_id: (input.thread_id)(thread),
            score: None,
            interaction,
        })
    };

    // Page load metrics, restricted to the main frame.
    let in_main_frame = |m: &RawMark| match (&input.main.id, &m.frame) {
        (Some(main), Some(frame)) => main == frame,
        (Some(_), None) => false,
        (None, _) => m
            .main_frame_hint
            .unwrap_or_else(|| (input.is_main_thread)(m.thread)),
    };
    let mut lcp: HashMap<&str, &RawMark> = HashMap::new();
    for m in input.marks {
        match &m.kind {
            MarkKind::NavigationStart { url } if in_main_frame(m) => push(
                MarkerKind::Navigation,
                url.clone(),
                m.ts,
                None,
                m.thread,
                None,
            ),
            MarkKind::FirstPaint if in_main_frame(m) => push(
                MarkerKind::FirstPaint,
                "FP".into(),
                m.ts,
                None,
                m.thread,
                None,
            ),
            MarkKind::FirstContentfulPaint if in_main_frame(m) => push(
                MarkerKind::FirstContentfulPaint,
                "FCP".into(),
                m.ts,
                None,
                m.thread,
                None,
            ),
            MarkKind::LargestContentfulPaint {
                candidate,
                navigation_id,
            } if in_main_frame(m) => {
                // The candidate with the highest index per navigation wins.
                let best = lcp.entry(navigation_id).or_insert(m);
                if let MarkKind::LargestContentfulPaint { candidate: c, .. } = &best.kind {
                    if candidate > c {
                        *best = m;
                    }
                }
            }
            MarkKind::DomContentLoaded if in_main_frame(m) => push(
                MarkerKind::DOMContentLoaded,
                "DCL".into(),
                m.ts,
                None,
                m.thread,
                None,
            ),
            MarkKind::Load if in_main_frame(m) => {
                push(MarkerKind::Load, "L".into(), m.ts, None, m.thread, None)
            }
            MarkKind::UserMark { name } => push(
                MarkerKind::UserMark,
                name.clone(),
                m.ts,
                None,
                m.thread,
                None,
            ),
            MarkKind::TimeStamp { message } => push(
                MarkerKind::Console,
                message.clone(),
                m.ts,
                None,
                m.thread,
                None,
            ),
            _ => {}
        }
    }
    for m in lcp.into_values() {
        push(
            MarkerKind::LargestContentfulPaint,
            "LCP".into(),
            m.ts,
            None,
            m.thread,
            None,
        );
    }

    for p in pair_async(input.asyncs, AsyncKind::Measure) {
        let dur = p.end.ts - p.begin.ts;
        push(
            MarkerKind::UserMeasure,
            p.begin.name.clone(),
            p.begin.ts,
            Some(dur),
            p.begin.thread,
            None,
        );
    }
    for p in pair_async(input.asyncs, AsyncKind::Console) {
        let dur = p.end.ts - p.begin.ts;
        push(
            MarkerKind::Console,
            p.begin.name.clone(),
            p.begin.ts,
            Some(dur),
            p.begin.thread,
            None,
        );
    }

    // Interactions (EventTiming), paired like DevTools' UserInteractionsHandler:
    // only begins with a duration >= 1ms and an interactionId take part; begins
    // and ends are merged in (ts, begins first, file order) order, an end pops
    // the last begin with its id, and pairs are created in that order.
    let num = |v: &Option<super::event::Num>| v.map_or(0.0, |n| n.0);
    let mut edges: Vec<(usize, &AsyncEdge)> = input
        .asyncs
        .iter()
        .enumerate()
        .filter(|(_, e)| e.kind == AsyncKind::EventTiming)
        .filter(|(_, e)| {
            !e.begin
                || e.timing
                    .as_ref()
                    .is_some_and(|d| num(&d.duration) >= 1.0 && num(&d.interaction_id) != 0.0)
        })
        .collect();
    edges.sort_by(|(sa, a), (sb, b)| {
        a.ts.total_cmp(&b.ts)
            .then(b.begin.cmp(&a.begin))
            .then(sa.cmp(sb))
    });
    let mut open: HashMap<&str, Vec<&AsyncEdge>> = HashMap::new();
    let mut interactions = Vec::new();
    for (_, e) in edges {
        if e.begin {
            open.entry(&e.key).or_default().push(e);
            continue;
        }
        let Some(begin) = open.get_mut(e.key.as_str()).and_then(|s| s.pop()) else {
            continue;
        };
        let Some(d) = &begin.timing else { continue };
        let (time_stamp, ps, pe) = (
            num(&d.time_stamp),
            num(&d.processing_start),
            num(&d.processing_end),
        );
        // DevTools requires these to be truthy.
        if d.kind.is_empty()
            || num(&d.interaction_id) == 0.0
            || time_stamp == 0.0
            || ps == 0.0
            || pe == 0.0
        {
            continue;
        }
        // ms on the page's clock -> µs relative to the begin event.
        interactions.push(Interaction {
            ts: begin.ts,
            end: e.ts,
            thread: begin.thread,
            data: d,
            processing_start: (ps - time_stamp) * 1000.0 + begin.ts,
            processing_end: (pe - time_stamp) * 1000.0 + begin.ts,
        });
    }
    // DevTools `removeNestedInteractionsAndSetProcessingTime`, step by step,
    // after a stable sort by (start, longer first): keep per (category, end
    // time) the earliest interaction (on a tie with the same interactionId,
    // the one with the longer processing), widening the processing of the
    // interaction kept so far with each later one.
    interactions.sort_by(|a, b| {
        a.ts.total_cmp(&b.ts)
            .then((b.end - b.ts).total_cmp(&(a.end - a.ts)))
    });
    let mut kept: HashMap<(u8, u64), usize> = HashMap::new();
    let id_of = |it: &Interaction| it.data.interaction_id.map(|n| n.0);
    for i in 0..interactions.len() {
        let key = (
            interaction_category(&interactions[i].data.kind),
            interactions[i].end.to_bits(),
        );
        let Some(&cur) = kept.get(&key) else {
            kept.insert(key, i);
            continue;
        };
        let (a, b) = (&interactions[cur], &interactions[i]);
        let replace = b.ts < a.ts
            || (b.ts == a.ts
                && id_of(a) == id_of(b)
                && b.processing_end - b.processing_start > a.processing_end - a.processing_start);
        let (ps, pe) = (b.processing_start, b.processing_end);
        let current = &mut interactions[cur];
        current.processing_start = current.processing_start.min(ps);
        current.processing_end = current.processing_end.max(pe);
        if replace {
            kept.insert(key, i);
        }
    }
    let mut kept: Vec<usize> = kept.into_values().collect();
    kept.sort_by(|&a, &b| {
        interactions[a]
            .ts
            .total_cmp(&interactions[b].ts)
            .then(a.cmp(&b))
    });
    for i in kept {
        let it = &interactions[i];
        let (ps, pe) = (it.processing_start, it.processing_end);
        push(
            MarkerKind::Interaction,
            it.data.kind.clone(),
            it.ts,
            Some(it.end - it.ts),
            it.thread,
            Some(InteractionPhases {
                kind: it.data.kind.clone(),
                input_delay: ps - it.ts,
                processing_duration: pe - ps,
                presentation_delay: it.end - pe,
            }),
        );
    }
    // Layout shifts without recent input (DevTools LayoutShiftsHandler).
    for m in input.marks {
        if let MarkKind::LayoutShift { score } = m.kind {
            markers.push(TraceMarker {
                id: 0,
                kind: MarkerKind::LayoutShift,
                name: "Layout shift".into(),
                ts: m.ts - input.origin,
                dur: None,
                thread_id: (input.thread_id)(m.thread),
                score: Some(score),
                interaction: None,
            });
        }
    }
    markers
}
