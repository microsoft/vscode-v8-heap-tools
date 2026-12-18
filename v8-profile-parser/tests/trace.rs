use std::collections::HashSet;
use std::path::PathBuf;

use v8_profile_parser::trace::*;
use v8_profile_parser::{SortBy, TreeView};

fn fixture(name: &str) -> Vec<u8> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../fixtures")
        .join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn chrome() -> TraceModel {
    TraceModel::parse(&fixture("chrome-page.json.gz")).unwrap()
}

fn all_boxes(m: &TraceModel, thread: u32) -> TrackBoxes {
    m.track(&TrackQuery {
        thread_id: thread,
        start: 0.0,
        end: f64::INFINITY,
        min_width: 0.0,
    })
    .unwrap()
}

fn markers(m: &TraceModel, kind: MarkerKind) -> Vec<&TraceMarker> {
    m.info().markers.iter().filter(|x| x.kind == kind).collect()
}

fn approx(a: f64, b: f64, eps: f64) -> bool {
    (a - b).abs() <= eps * a.abs().max(b.abs()).max(1.0)
}

#[test]
fn detects_threads_like_devtools() {
    let m = chrome();
    let info = m.info();
    assert_eq!(info.source, TraceSource::Devtools);
    let url = info.url.as_deref().unwrap();
    assert!(url.starts_with("http://127.0.0.1:"), "{url}");
    let main = &info.threads[info.default_thread_id as usize];
    assert_eq!(main.kind, ThreadKind::Main);
    assert_eq!(main.name, "CrRendererMain");
    assert_eq!(main.label, format!("Main — {url}"));
    assert!(main.has_samples);
    assert_eq!(
        info.default_thread_id, 0,
        "the page's main thread comes first"
    );
    let worker = info
        .threads
        .iter()
        .find(|t| t.kind == ThreadKind::Worker)
        .unwrap();
    assert!(
        worker.label.starts_with("Worker — http://") && worker.label.ends_with("worker.js"),
        "{}",
        worker.label
    );
    assert!(worker.has_samples);
    assert_eq!(worker.pid, main.pid);
    assert!(info
        .threads
        .iter()
        .any(|t| t.kind == ThreadKind::Browser && t.label == "Browser"));
    for (i, t) in info.threads.iter().enumerate() {
        assert_eq!(t.id as usize, i);
        assert!(t.event_count > 0 || t.has_samples);
    }
    assert!(info.event_count > 10_000.0);
    assert!(info.duration > 2_000_000.0 && info.duration < 4_000_000.0);
}

/// Every box lies within exactly one box one level up (its parent), ids are
/// unique, boxes at one depth don't overlap, and the result is sorted.
fn assert_nesting(m: &TraceModel, thread: u32) -> TrackBoxes {
    let b = all_boxes(m, thread);
    let n = b.x1.len();
    assert!(n > 0);
    let ids: HashSet<u32> = b.box_id.iter().copied().collect();
    assert_eq!(ids.len(), n);
    for i in 1..n {
        assert!(
            (b.depth[i - 1], b.x1[i - 1]) <= (b.depth[i], b.x1[i]),
            "sorted by (depth, x1)"
        );
        if b.depth[i - 1] == b.depth[i] {
            assert!(b.x2[i - 1] <= b.x1[i], "no overlap at one depth");
        }
    }
    let by_id: std::collections::HashMap<u32, usize> = b
        .box_id
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect();
    for i in (0..n).step_by(3) {
        let d = m.track_box_details(thread, b.box_id[i]).unwrap().unwrap();
        assert_eq!(d.depth as u16, b.depth[i]);
        assert_eq!(d.stack.len(), d.depth as usize + 1);
        assert_eq!(d.stack.last().unwrap().box_id, b.box_id[i]);
        assert!(d.self_time >= -1e-6 && d.self_time <= d.duration + 1e-6);
        if d.depth > 0 {
            let p = by_id[&d.stack[d.stack.len() - 2].box_id];
            assert!(
                b.x1[p] <= b.x1[i] && b.x2[i] <= b.x2[p],
                "box within its parent"
            );
            assert_eq!(b.depth[p] + 1, b.depth[i]);
        }
    }
    b
}

#[test]
fn main_thread_nesting() {
    let m = chrome();
    let main = m.info().default_thread_id;
    let b = assert_nesting(&m, main);
    // Top-level tasks are RunTask events.
    let names = |i: usize| b.names[b.name_index[i] as usize].as_str();
    let top: Vec<&str> = (0..b.x1.len())
        .filter(|&i| b.depth[i] == 0)
        .map(names)
        .collect();
    assert!(top.iter().filter(|&&n| n == "RunTask").count() * 2 > top.len());
    let worker = m
        .info()
        .threads
        .iter()
        .find(|t| t.kind == ThreadKind::Worker)
        .unwrap()
        .id;
    assert_nesting(&m, worker);
}

#[test]
fn js_frames_nest_under_js_invocations() {
    let m = chrome();
    let main = m.info().default_thread_id;
    let b = all_boxes(&m, main);
    let name = |i: usize| b.names[b.name_index[i] as usize].clone();
    let frames: Vec<usize> = (0..b.x1.len())
        .filter(|&i| b.kind[i] == KIND_FRAME)
        .collect();
    assert!(frames.len() > 50);
    for &i in &frames {
        assert_ne!(b.location_id[i], u32::MAX);
        assert_eq!(b.category[i], TraceCategory::Scripting as u8);
        assert!(!matches!(
            name(i).as_str(),
            "(program)" | "(idle)" | "(garbage collector)" | "(root)"
        ));
    }
    // heavyRecursion runs from a timer: TimerFire > FunctionCall > heavyRecursion > fib > fib ...
    let heavy = frames
        .iter()
        .copied()
        .find(|&i| name(i) == "heavyRecursion")
        .expect("heavyRecursion frame");
    let d = m.track_box_details(main, b.box_id[heavy]).unwrap().unwrap();
    let stack: Vec<&str> = d.stack.iter().map(|s| s.name.as_str()).collect();
    let parent = d.stack[d.stack.len() - 2].name.as_str();
    assert_eq!(parent, "FunctionCall", "{stack:?}");
    assert!(stack.contains(&"TimerFire"), "{stack:?}");
    // fib recursion shows up as nested fib frames.
    let deepest_fib = frames
        .iter()
        .copied()
        .filter(|&i| name(i) == "fib")
        .max_by_key(|&i| b.depth[i])
        .unwrap();
    let d = m
        .track_box_details(main, b.box_id[deepest_fib])
        .unwrap()
        .unwrap();
    assert!(d.stack.iter().filter(|s| s.name == "fib").count() > 10);
    // The location table of the thread's call tree names the frame.
    let tree = m.call_tree(main, None, None).unwrap();
    assert_eq!(
        tree.locations().function_name[b.location_id[heavy] as usize],
        "heavyRecursion"
    );
    // Every frame's nearest event ancestor is a JS invocation (or the frame
    // is top-level for a sample outside any event).
    for &i in frames.iter().step_by(17) {
        let d = m.track_box_details(main, b.box_id[i]).unwrap().unwrap();
        if let Some(ev) = d.stack.iter().rev().find(|s| s.kind == KIND_EVENT) {
            let n = ev.name.as_str();
            assert!(
                matches!(
                    n,
                    "FunctionCall"
                        | "EvaluateScript"
                        | "RunMicrotasks"
                        | "EventDispatch"
                        | "V8.Execute"
                ) || n.starts_with("v8")
                    || n.starts_with("V8")
                    || n == "RunTask",
                "{n}"
            );
        }
    }
}

#[test]
fn long_tasks_and_warnings() {
    let m = chrome();
    let main = m.info().default_thread_id;
    let long = markers(&m, MarkerKind::LongTask);
    assert!(
        long.iter().any(|t| t.dur.unwrap() > 200_000.0),
        "the 260ms task"
    );
    assert!(long
        .iter()
        .all(|t| t.dur.unwrap() > 50_000.0 && t.thread_id == Some(main)));
    let b = all_boxes(&m, main);
    let flagged: Vec<usize> = (0..b.x1.len())
        .filter(|&i| b.flags[i] & FLAG_LONG_TASK != 0)
        .collect();
    assert_eq!(flagged.len(), long.len());
    for &i in &flagged {
        assert_eq!(b.depth[i], 0);
        assert_eq!(b.names[b.name_index[i] as usize], "RunTask");
        assert!(b.flags[i] & FLAG_WARNING != 0);
        let d = m.track_box_details(main, b.box_id[i]).unwrap().unwrap();
        assert!(d.warning.unwrap().starts_with("Long task took "));
    }
    // Layout thrashing: forced reflows inside JS are flagged.
    let reflows: Vec<usize> = (0..b.x1.len())
        .filter(|&i| {
            b.names[b.name_index[i] as usize] == "Layout" && b.flags[i] & FLAG_WARNING != 0
        })
        .collect();
    assert!(!reflows.is_empty());
    let d = m
        .track_box_details(main, b.box_id[reflows[0]])
        .unwrap()
        .unwrap();
    assert_eq!(
        d.warning.as_deref(),
        Some("Forced reflow is a likely performance bottleneck")
    );
    assert!(d
        .stack
        .iter()
        .any(|s| s.kind == KIND_FRAME || s.name == "FunctionCall"));
    assert!(d
        .args
        .unwrap()
        .iter()
        .any(|a| a.key.starts_with("beginData.")));
    assert_eq!(d.trace_category.as_deref(), Some("devtools.timeline"));
}

#[test]
fn user_timing_marks_and_measures() {
    let m = chrome();
    let names = |k| {
        markers(&m, k)
            .iter()
            .map(|x| x.name.clone())
            .collect::<Vec<_>>()
    };
    let marks = names(MarkerKind::UserMark);
    for n in ["app-start", "fib-start", "fib-end", "long-task-start"] {
        assert!(marks.contains(&n.to_string()), "{marks:?}");
    }
    assert!(
        !marks
            .iter()
            .any(|n| n == "navigationStart" || n == "fetchStart"),
        "navigation timing is ignored"
    );
    let measures = markers(&m, MarkerKind::UserMeasure);
    let fib = measures.iter().find(|x| x.name == "fib(27)").unwrap();
    let start = markers(&m, MarkerKind::UserMark)
        .into_iter()
        .find(|x| x.name == "fib-start")
        .unwrap();
    let end = markers(&m, MarkerKind::UserMark)
        .into_iter()
        .find(|x| x.name == "fib-end")
        .unwrap();
    assert!(approx(fib.ts, start.ts, 1e-6));
    assert!(
        (fib.dur.unwrap() - (end.ts - start.ts)).abs() < 50.0,
        "{fib:?} {start:?} {end:?}"
    );
    assert!(measures
        .iter()
        .any(|x| x.name == "long task" && x.dur.unwrap() > 200_000.0));
    let console = markers(&m, MarkerKind::Console);
    assert!(
        console
            .iter()
            .any(|x| x.name == "thrash" && x.dur.unwrap() > 0.0),
        "console.time"
    );
    assert!(
        console
            .iter()
            .any(|x| x.name == "app-start-stamp" && x.dur.is_none()),
        "console.timeStamp"
    );
}

#[test]
fn interaction_phases() {
    let m = chrome();
    let interactions = markers(&m, MarkerKind::Interaction);
    assert!(interactions.len() >= 4, "{interactions:?}");
    for i in &interactions {
        let p = i.interaction.as_ref().unwrap();
        let sum = p.input_delay + p.processing_duration + p.presentation_delay;
        assert!((sum - i.dur.unwrap()).abs() < 1.0, "{i:?}");
        assert!(p.input_delay >= 0.0 && p.presentation_delay >= 0.0);
        assert_eq!(p.kind, i.name);
    }
    // The click handler busy-waits for 80ms.
    assert!(interactions
        .iter()
        .any(|i| matches!(i.name.as_str(), "click" | "pointerdown")
            && i.interaction.as_ref().unwrap().processing_duration > 75_000.0));
    // The keydown handler busy-waits for 25ms.
    assert!(interactions
        .iter()
        .any(|i| i.name == "keydown"
            && i.interaction.as_ref().unwrap().processing_duration > 24_000.0));
}

#[test]
fn page_load_markers() {
    let m = chrome();
    let one = |k| {
        let v = markers(&m, k);
        assert_eq!(v.len(), 1, "{k:?}: {v:?}");
        v[0].ts
    };
    let fcp = one(MarkerKind::FirstContentfulPaint);
    let lcp = one(MarkerKind::LargestContentfulPaint);
    let dcl = one(MarkerKind::DOMContentLoaded);
    let load = one(MarkerKind::Load);
    one(MarkerKind::FirstPaint);
    assert!(fcp <= lcp && dcl <= load);
    let nav = markers(&m, MarkerKind::Navigation);
    assert!(
        nav.iter()
            .any(|n| n.name.starts_with("http://127.0.0.1:") && n.ts <= fcp),
        "{nav:?}"
    );
    let main = m.info().default_thread_id;
    assert!(markers(&m, MarkerKind::FirstContentfulPaint)[0].thread_id == Some(main));
    // Markers are sorted with sequential ids.
    for (i, x) in m.info().markers.iter().enumerate() {
        assert_eq!(x.id as usize, i);
    }
}

#[test]
fn category_summary_sums_to_busy_time() {
    let m = chrome();
    let info = m.info();
    for t in &info.threads {
        let s = m.summary(0.0, info.duration, Some(t.id)).unwrap();
        let busy: f64 = s
            .categories
            .iter()
            .enumerate()
            .filter(|&(c, _)| c != TraceCategory::Idle as usize)
            .map(|(_, v)| v)
            .sum();
        assert!(
            approx(busy, t.busy_time, 1e-6),
            "{}: {busy} vs {}",
            t.label,
            t.busy_time
        );
        assert!(approx(
            busy + s.categories[TraceCategory::Idle as usize],
            info.duration,
            1e-6
        ));
    }
    // Ranges add up.
    let main = info.default_thread_id;
    let mid = info.duration * 0.37;
    let a = m.summary(0.0, mid, Some(main)).unwrap();
    let b = m.summary(mid, info.duration, Some(main)).unwrap();
    let full = m.summary(0.0, info.duration, Some(main)).unwrap();
    for c in 0..CATEGORY_COUNT {
        assert!(
            approx(a.categories[c] + b.categories[c], full.categories[c], 1e-6),
            "category {c}"
        );
    }
    assert!(full.categories[TraceCategory::Scripting as usize] > 400_000.0);
    assert!(full.categories[TraceCategory::GC as usize] > 0.0);
    assert!(full.categories[TraceCategory::Rendering as usize] > 0.0);
    assert!(full.top_events.iter().any(|e| e.name == "fib"));
    assert!(full
        .top_events
        .windows(2)
        .all(|w| w[0].self_time >= w[1].self_time));
    // All threads: no Idle padding, sums the threads' busy times.
    let all = m.summary(0.0, info.duration, None).unwrap();
    let busy_all: f64 = info.threads.iter().map(|t| t.busy_time).sum();
    let non_idle: f64 = (0..CATEGORY_COUNT)
        .filter(|&c| c != TraceCategory::Idle as usize)
        .map(|c| all.categories[c])
        .sum();
    assert!(approx(non_idle, busy_all, 1e-6));
}

#[test]
fn activity_histogram() {
    let m = chrome();
    let info = m.info();
    let main = info.default_thread_id;
    let a = m.activity(main, 0.0, info.duration, 200).unwrap();
    assert_eq!(a.values.len(), 200 * CATEGORY_COUNT);
    assert_eq!(a.category_count as usize, CATEGORY_COUNT);
    let width = info.duration / 200.0;
    let mut busy = 0.0;
    for k in 0..200 {
        let col = &a.values[k * CATEGORY_COUNT..(k + 1) * CATEGORY_COUNT];
        assert!(col.iter().all(|&v| (0.0..=1.0).contains(&v)));
        assert!(col.iter().sum::<f32>() <= 1.0 + 1e-3);
        busy += col
            .iter()
            .enumerate()
            .filter(|&(c, _)| c != TraceCategory::Idle as usize)
            .map(|(_, &v)| v as f64)
            .sum::<f64>()
            * width;
    }
    assert!(approx(busy, info.threads[main as usize].busy_time, 1e-3));
    assert!(
        m.activity(main, 0.0, info.duration, u32::MAX)
            .unwrap()
            .buckets
            <= 100_000
    );
}

#[test]
fn call_trees_match_samples_and_ranges() {
    let m = chrome();
    let info = m.info();
    let main = info.default_thread_id;
    let mut full = m.call_tree(main, None, None).unwrap();
    let total = full.info().total;
    assert!(total > 500_000.0, "{total}");
    let roots = full
        .children(TreeView::BottomUp, None, SortBy::SelfValue, 0, 20)
        .unwrap();
    let fib = roots
        .rows
        .iter()
        .find(|r| full.locations().function_name[r.location_id as usize] == "fib")
        .unwrap();
    assert!(fib.self_value > 300_000.0);
    // Ranges: the same location table; adjacent ranges add up to the whole.
    let mid = info.duration * 0.41;
    let a = m.call_tree(main, Some(0.0), Some(mid)).unwrap();
    let b = m
        .call_tree(main, Some(mid), Some(info.duration * 2.0))
        .unwrap();
    let whole = m
        .call_tree(main, Some(0.0), Some(info.duration * 2.0))
        .unwrap();
    assert_eq!(a.locations().function_name, full.locations().function_name);
    assert!(a.info().total <= mid + 1.0);
    assert!(approx(
        a.info().total + b.info().total,
        whole.info().total,
        1e-6
    ));
    let stats =
        |t: &v8_profile_parser::CallTreeModel, l: u32| t.location_stats(l).unwrap().self_value;
    let fib_loc = fib.location_id;
    assert!(approx(
        stats(&a, fib_loc) + stats(&b, fib_loc),
        stats(&whole, fib_loc),
        1e-6
    ));
    // Ranges match the JS frames of the track: fib's frame time within the
    // long fib timer roughly equals the range's fib total.
    let tl = all_boxes(&m, main);
    let heavy = (0..tl.x1.len())
        .find(|&i| tl.names[tl.name_index[i] as usize] == "heavyRecursion")
        .unwrap();
    let r = m
        .call_tree(main, Some(tl.x1[heavy]), Some(tl.x2[heavy]))
        .unwrap();
    let heavy_loc = tl.location_id[heavy];
    let heavy_total = r.location_stats(heavy_loc).unwrap().total_value;
    assert!(heavy_total <= tl.x2[heavy] - tl.x1[heavy] + 1.0);
    assert!(
        heavy_total > 0.5 * (tl.x2[heavy] - tl.x1[heavy]),
        "{heavy_total}"
    );
    // Handles are independent (filters), cached ranges are reused.
    let mut h1 = m.call_tree(main, Some(0.0), Some(mid)).unwrap();
    let h2 = m.call_tree(main, Some(0.0), Some(mid)).unwrap();
    h1.set_filter(Some(vec![false; h1.locations().len()]))
        .unwrap();
    assert!(h1.filter().is_some() && h2.filter().is_none());
    assert!(m.call_tree(main, Some(5.0), Some(5.0)).is_err());
    // Open and out-of-range bounds are clamped to the profile's samples.
    let full_total = full.info().total;
    let open_start = m.call_tree(main, None, Some(mid)).unwrap();
    let open_end = m.call_tree(main, Some(mid), None).unwrap();
    for t in [&open_start, &open_end, &whole] {
        let i = t.info();
        assert!(i.total.is_finite() && i.total > 0.0, "{i:?}");
        assert!(i.start_time.unwrap().is_finite() && i.end_time.unwrap().is_finite());
        assert!(i.total <= full_total + 1.0, "{} vs {full_total}", i.total);
    }
    assert!(approx(open_start.info().total, a.info().total, 1e-9));
    assert!(approx(open_end.info().total, b.info().total, 1e-9));
    assert!(approx(
        stats(&open_start, fib_loc),
        stats(&a, fib_loc),
        1e-9
    ));
    let mut huge = m.call_tree(main, Some(-1e12), Some(1e12)).unwrap();
    assert!(approx(huge.info().total, whole.info().total, 1e-9));
    assert!(whole.info().total > 0.95 * full_total);
    let self_sum: f64 = huge
        .children(TreeView::BottomUp, None, SortBy::SelfValue, 0, usize::MAX)
        .unwrap()
        .rows
        .iter()
        .map(|r| r.self_value)
        .sum();
    assert!(approx(self_sum, huge.info().total, 1e-6), "{self_sum}");
    // A range without samples is an empty call tree.
    let after = m
        .call_tree(main, Some(info.duration + 1e6), Some(info.duration + 2e6))
        .unwrap();
    assert_eq!(after.info().total, 0.0);
    assert_eq!(after.info().sample_count, 0);
    let before = m.call_tree(main, Some(-2e6), Some(-1e6)).unwrap();
    assert_eq!(before.info().total, 0.0);
    let no_samples = info.threads.iter().find(|t| !t.has_samples).unwrap();
    assert!(m.call_tree(no_samples.id, None, None).is_err());
    full.set_filter(None).unwrap();
}

/// LOD invariants with aggregation: wide boxes appear as themselves; runs of
/// narrow boxes become aggregate boxes that resolve to a summary; items don't
/// overlap within a depth; depth-0 coverage is at least the full coverage.
fn check_aggregated_lod(m: &TraceModel, thread: u32, all: &TrackBoxes, min_width: f64) {
    let lod = m
        .track(&TrackQuery {
            thread_id: thread,
            start: 0.0,
            end: f64::INFINITY,
            min_width,
        })
        .unwrap();
    let wide = |b: &TrackBoxes| -> Vec<u32> {
        (0..b.x1.len())
            .filter(|&i| b.x2[i] - b.x1[i] >= min_width && b.flags[i] & FLAG_AGGREGATE == 0)
            .map(|i| b.box_id[i])
            .collect()
    };
    assert_eq!(wide(all), wide(&lod));
    let mut runs = 0;
    for i in 0..lod.x1.len() {
        if i > 0 && lod.depth[i] == lod.depth[i - 1] {
            assert!(lod.x1[i] >= lod.x2[i - 1], "overlap at {i}");
        }
        assert!(i == 0 || lod.depth[i] >= lod.depth[i - 1]);
        let aggregate = lod.flags[i] & FLAG_AGGREGATE != 0;
        assert_eq!(aggregate, lod.box_id[i] & AGGREGATE_ID_BIT != 0);
        if !aggregate {
            continue;
        }
        runs += 1;
        let name = &lod.names[lod.name_index[i] as usize];
        assert!(
            name.ends_with(" events)") || name.ends_with(" JS frames)"),
            "{name}"
        );
        assert_eq!(lod.kind[i], KIND_EVENT);
        assert_eq!(lod.location_id[i], u32::MAX);
        let d = m.track_box_details(thread, lod.box_id[i]).unwrap().unwrap();
        assert_eq!(&d.name, name);
        assert_eq!(d.start, lod.x1[i]);
        assert_eq!(d.duration, lod.x2[i] - lod.x1[i]);
        assert_eq!(d.depth, lod.depth[i] as u32);
        assert_eq!(d.stack.len(), d.depth as usize + 1);
        assert_eq!(d.stack.last().unwrap().box_id, lod.box_id[i]);
        assert!(d.args.as_ref().is_some_and(|a| a.len() >= 2));
    }
    assert!(runs > 0, "expected aggregates at min width {min_width}");
    let cover = |b: &TrackBoxes| -> f64 {
        (0..b.x1.len())
            .filter(|&i| b.depth[i] == 0)
            .map(|i| b.x2[i] - b.x1[i])
            .sum()
    };
    assert!(cover(&lod) >= cover(all) - 1e-6);
}

#[test]
fn track_lod_and_filter() {
    let mut m = chrome();
    let info = m.info().clone();
    let main = info.default_thread_id;
    let all = all_boxes(&m, main);
    let lod = m
        .track(&TrackQuery {
            thread_id: main,
            start: 0.0,
            end: info.duration,
            min_width: info.duration / 2000.0,
        })
        .unwrap();
    assert!(lod.x1.len() < all.x1.len());
    check_aggregated_lod(&m, main, &all, info.duration / 2000.0);
    // very coarse LOD: busy regions are still filled with aggregates
    check_aggregated_lod(&m, main, &all, info.duration / 20.0);
    assert_eq!(lod.max_depth, all.max_depth);
    // name table is response-local and complete
    assert!(lod
        .name_index
        .iter()
        .all(|&n| (n as usize) < lod.names.len()));
    let set: HashSet<&String> = lod.names.iter().collect();
    assert_eq!(set.len(), lod.names.len());
    // range query
    let (s, e) = (info.duration * 0.25, info.duration * 0.3);
    let range = m
        .track(&TrackQuery {
            thread_id: main,
            start: s,
            end: e,
            min_width: 0.0,
        })
        .unwrap();
    let expected = (0..all.x1.len())
        .filter(|&i| all.x2[i] > s && all.x1[i] < e)
        .count();
    assert_eq!(range.x1.len(), expected);
    // filter by event name and by JS location
    let mut names = vec![false; m.event_names().len()];
    let layout = m
        .event_names()
        .iter()
        .position(|n| &**n == "Layout")
        .unwrap();
    names[layout] = true;
    let tree = m.thread_call_tree(main).unwrap();
    let locations: Vec<bool> = tree
        .locations()
        .function_name
        .iter()
        .map(|n| n == "fib")
        .collect();
    let mut per_thread = vec![None; info.threads.len()];
    per_thread[main as usize] = Some(locations);
    let mut shared = m.share();
    let count = m.set_filter(Some(TraceFilter {
        names,
        locations: per_thread,
    }));
    assert_eq!(count, 2);
    let f = all_boxes(&m, main);
    for i in 0..f.x1.len() {
        let n = &f.names[f.name_index[i] as usize];
        assert_eq!(
            f.flags[i] & FLAG_MATCH != 0,
            n == "Layout" || n == "fib",
            "{n}"
        );
    }
    assert!(
        all_boxes(&shared, main)
            .flags
            .iter()
            .all(|f| f & FLAG_MATCH == 0),
        "filters are per handle"
    );
    shared.set_filter(None);
    m.set_filter(None);
    assert!(all_boxes(&m, main)
        .flags
        .iter()
        .all(|f| f & FLAG_MATCH == 0));
    assert!(m
        .track(&TrackQuery {
            thread_id: 9999,
            start: 0.0,
            end: 1.0,
            min_width: 0.0
        })
        .is_err());
    assert!(m.track_box_details(main, u32::MAX).unwrap().is_none());
}

#[test]
fn node_trace() {
    let m = TraceModel::parse(&fixture("node-trace.json")).unwrap();
    let info = m.info();
    assert_eq!(info.source, TraceSource::Node);
    assert!(info.threads.iter().all(|t| t.kind == ThreadKind::Node));
    let main = &info.threads[info.default_thread_id as usize];
    assert_eq!(main.name, "JavaScriptMainThread");
    assert_eq!(main.label, "Node.js — main thread");
    assert!(!main.has_samples, "Node doesn't emit ProfileChunk events");
    assert_nesting(&m, main.id);
    let s = m.summary(0.0, info.duration, Some(main.id)).unwrap();
    assert!(s
        .top_events
        .iter()
        .any(|e| e.name == "RunTimers" || e.name.starts_with("Timeout")));
}

#[test]
fn legacy_array_trace() {
    let m = TraceModel::parse(&fixture("chrome-array.json")).unwrap();
    let info = m.info();
    assert_eq!(info.source, TraceSource::Chrome);
    let main = &info.threads[info.default_thread_id as usize];
    assert_eq!(main.kind, ThreadKind::Main);
    assert!(!markers(&m, MarkerKind::LongTask).is_empty());
    assert_nesting(&m, main.id);
}

#[test]
fn chunked_and_lenient_input() {
    let gz = fixture("chrome-page.json.gz");
    let whole = TraceModel::parse(&gz).unwrap();
    let mut p = TraceParser::new();
    for c in gz.chunks(777) {
        p.write(c).unwrap();
    }
    let chunked = p.finish().unwrap();
    assert_eq!(whole.info(), chunked.info());
    // chrome://tracing style: trailing comma, no closing bracket.
    let text = std::str::from_utf8(&fixture("chrome-array.json"))
        .unwrap()
        .trim_end()
        .to_string();
    let lenient = format!("{},\n", text.trim_end_matches(']').trim_end());
    let a = TraceModel::parse(text.as_bytes()).unwrap();
    let b = TraceModel::parse(lenient.as_bytes()).unwrap();
    assert_eq!(a.info(), b.info());
}

#[test]
fn hostile_input_does_not_panic() {
    let base = fixture("chrome-array.json");
    // Truncation at many points.
    for cut in (0..base.len()).step_by(base.len() / 97 + 1) {
        let _ = TraceModel::parse(&base[..cut]);
    }
    // Byte corruption.
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    for _ in 0..200 {
        let mut bytes = base.clone();
        for _ in 0..8 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let i = (seed % bytes.len() as u64) as usize;
            bytes[i] = (seed >> 32) as u8;
        }
        if let Ok(m) = TraceModel::parse(&bytes) {
            let info = m.info().clone();
            for t in &info.threads {
                let _ = m.track(&TrackQuery {
                    thread_id: t.id,
                    start: 0.0,
                    end: info.duration,
                    min_width: 0.0,
                });
                let _ = m.summary(0.0, info.duration, Some(t.id));
            }
        }
    }
    // Deep nesting inside args and huge declared values.
    let deep = format!(
        r#"[{{"name":"X","ph":"X","pid":1,"tid":1,"ts":1,"dur":5,"args":{}1{}}}]"#,
        "[".repeat(100_000),
        "]".repeat(100_000)
    );
    let _ = TraceModel::parse(deep.as_bytes());
    let huge = br#"[
      {"name":"thread_name","ph":"M","pid":1,"tid":1,"args":{"name":"CrRendererMain"}},
      {"name":"RunTask","ph":"X","pid":1,"tid":1,"ts":1e308,"dur":1e308},
      {"name":"RunTask","ph":"X","pid":1,"tid":1,"ts":-5,"dur":-1e300},
      {"name":"B1","ph":"B","pid":"main","tid":"t","ts":"12"},
      {"name":"Profile","ph":"P","pid":1,"tid":1,"id":"0x1","ts":10,"args":{"data":{"startTime":1}}},
      {"name":"ProfileChunk","ph":"P","pid":1,"tid":2,"id":"0x1","ts":11,"args":{"data":{"cpuProfile":{"nodes":[{"id":9007199254740993,"callFrame":{"functionName":"f"},"parent":-7}],"samples":[9007199254740993,1,2]},"timeDeltas":[1e300,-1e300,5]}}},
      {"name":"EventTiming","ph":"b","pid":1,"tid":1,"id":"x","ts":3,"args":{"data":{"duration":1e300,"interactionId":1,"processingStart":1e300,"processingEnd":-1,"timeStamp":1,"type":"click"}}},
      {"name":"EventTiming","ph":"e","pid":1,"tid":1,"id":"x","ts":2},
      7, "x", null, [], {"ph":1}
    ]"#;
    let m = TraceModel::parse(huge).unwrap();
    let info = m.info().clone();
    for t in &info.threads {
        let _ = m.track(&TrackQuery {
            thread_id: t.id,
            start: f64::NEG_INFINITY,
            end: f64::INFINITY,
            min_width: 0.0,
        });
        let _ = m.track(&TrackQuery {
            thread_id: t.id,
            start: f64::NAN,
            end: f64::NAN,
            min_width: f64::NAN,
        });
        let _ = m.summary(f64::NEG_INFINITY, f64::INFINITY, Some(t.id));
        let _ = m.activity(t.id, 0.0, f64::INFINITY, 1000);
        let _ = m.activity(t.id, f64::NAN, 1.0, 0);
        if t.has_samples {
            let _ = m.call_tree(t.id, Some(f64::NEG_INFINITY), Some(f64::INFINITY));
            let _ = m.call_tree(t.id, Some(f64::NAN), Some(1.0));
        }
    }
    for bad in [
        &b""[..],
        b"{",
        b"[",
        b"\x1f\x8b",
        b"\x1f\x8b\x08\x00garbage",
        b"{\"traceEvents\":7}",
    ] {
        let _ = TraceModel::parse(bad);
    }
}

/// Parity with DevTools' own trace engine (`models/trace`), whose output for
/// chrome-page is stored in `fixtures/chrome-page.devtools.json` by
/// `fixtures/devtools-trace-reference.mjs`. DevTools times are relative to
/// its trace-bounds minimum (TracingStartedInBrowser); ours to the earliest
/// event, so everything is compared in absolute µs.
#[test]
fn devtools_parity() {
    let m = chrome();
    let info = m.info();
    let reference: serde_json::Value =
        serde_json::from_slice(&fixture("chrome-page.devtools.json")).unwrap();
    let r = |p: &str| reference.pointer(p).unwrap_or_else(|| panic!("{p}"));
    let num = |v: &serde_json::Value| v.as_f64().unwrap();
    let dt_min = num(r("/traceBounds/min"));
    let ours = |ts: f64| info.start + ts;
    let close = |a: f64, b: f64| (a - b).abs() <= 1.0;

    let main = info
        .threads
        .iter()
        .find(|t| t.id == info.default_thread_id)
        .unwrap();
    assert_eq!(main.pid, num(r("/mainThread/pid")));
    assert_eq!(main.tid, num(r("/mainThread/tid")));
    assert_eq!(info.url.as_deref(), r("/mainFrameURL").as_str());
    assert!(
        close(main.busy_time, num(r("/mainThreadBusy"))),
        "{}",
        main.busy_time
    );

    // Category totals: DevTools has no GC category (MinorGC is scripting,
    // MajorGC and most V8.GC* are "other"), so compare the stable ones
    // exactly and the scripting+GC+system sum.
    let s = m.summary(0.0, info.duration, Some(main.id)).unwrap();
    let c = |k: TraceCategory| s.categories[k as usize];
    let dc = |k: &str| num(r(&format!("/mainThreadCategories/{k}")));
    for (ours_k, dt_k) in [
        (TraceCategory::Rendering, "rendering"),
        (TraceCategory::Painting, "painting"),
        (TraceCategory::Loading, "loading"),
    ] {
        assert!(
            close(c(ours_k), dc(dt_k)),
            "{dt_k}: {} vs {}",
            c(ours_k),
            dc(dt_k)
        );
    }
    let ours_rest = c(TraceCategory::Scripting)
        + c(TraceCategory::GC)
        + c(TraceCategory::System)
        + c(TraceCategory::Other);
    let dt_rest = dc("scripting") + dc("other") + dc("messaging") + dc("experience");
    assert!(close(ours_rest, dt_rest), "{ours_rest} vs {dt_rest}");

    let page_load = [
        ("navigationStart", MarkerKind::Navigation),
        ("firstPaint", MarkerKind::FirstPaint),
        ("firstContentfulPaint", MarkerKind::FirstContentfulPaint),
        (
            "largestContentfulPaint::Candidate",
            MarkerKind::LargestContentfulPaint,
        ),
        ("MarkDOMContent", MarkerKind::DOMContentLoaded),
        ("MarkLoad", MarkerKind::Load),
    ];
    for (name, kind) in page_load {
        let dt = r("/pageLoadMarkers")
            .as_array()
            .unwrap()
            .iter()
            .find(|x| x["name"] == name)
            .unwrap();
        let ms = markers(&m, kind);
        assert_eq!(ms.len(), 1, "{name}");
        assert!(close(ours(ms[0].ts), dt_min + num(&dt["ts"])), "{name}");
    }

    let check_spans = |path: &str, kind: MarkerKind, with_name: bool| {
        let dt = r(path).as_array().unwrap();
        let ms = markers(&m, kind);
        assert_eq!(ms.len(), dt.len(), "{path}: {ms:?}");
        for (o, d) in ms.iter().zip(dt) {
            if with_name {
                assert_eq!(o.name, d["name"].as_str().unwrap(), "{path}");
            }
            assert!(
                close(ours(o.ts), dt_min + num(&d["ts"])),
                "{path}: {o:?} vs {d}"
            );
            if let Some(dur) = d.get("dur") {
                assert!(close(o.dur.unwrap(), num(dur)), "{path}: {o:?} vs {d}");
            }
        }
    };
    check_spans("/marks", MarkerKind::UserMark, true);
    check_spans("/measures", MarkerKind::UserMeasure, true);
    check_spans("/longTasks", MarkerKind::LongTask, false);
    check_spans("/interactions", MarkerKind::Interaction, false);
    for (o, d) in markers(&m, MarkerKind::Interaction)
        .iter()
        .zip(r("/interactions").as_array().unwrap())
    {
        let p = o.interaction.as_ref().unwrap();
        assert_eq!(p.kind, d["type"].as_str().unwrap());
        assert_eq!(p.input_delay, num(&d["inputDelay"]), "{o:?} vs {d}");
        assert_eq!(
            p.processing_duration,
            num(&d["processingDuration"]),
            "{o:?} vs {d}"
        );
        assert_eq!(
            p.presentation_delay,
            num(&d["presentationDelay"]),
            "{o:?} vs {d}"
        );
    }

    let b = all_boxes(&m, main.id);
    let reflows = (0..b.x1.len())
        .filter(|&i| {
            b.flags[i] & FLAG_WARNING != 0
                && matches!(
                    b.names[b.name_index[i] as usize].as_str(),
                    "Layout" | "UpdateLayoutTree"
                )
        })
        .count();
    assert_eq!(reflows as f64, num(r("/forcedReflows")));
    // Layout shifts (the fixture's only shift had recent input, so none).
    let shifts = markers(&m, MarkerKind::LayoutShift);
    let dt_shifts = r("/layoutShifts").as_array().unwrap();
    assert_eq!(shifts.len(), dt_shifts.len());
    for (o, d) in shifts.iter().zip(dt_shifts) {
        assert!(close(ours(o.ts), dt_min + num(&d["ts"])));
        assert_eq!(o.score, Some(num(&d["score"])));
    }
}

#[test]
fn layout_shift_markers() {
    let shift = |ts: u64, score: f64, recent: bool| {
        format!(
            r#"{{"name":"LayoutShift","cat":"loading","ph":"I","s":"t","pid":1,"tid":1,"ts":{ts},"args":{{"frame":"F","data":{{"had_recent_input":{recent},"score":{},"weighted_score_delta":{score}}}}}}}"#,
            score * 2.0
        )
    };
    let trace = format!(
        r#"[{{"name":"thread_name","ph":"M","pid":1,"tid":1,"args":{{"name":"CrRendererMain"}}}},
        {{"name":"RunTask","ph":"X","pid":1,"tid":1,"ts":1000,"dur":10}},{},{},{}]"#,
        shift(1100, 0.25, false),
        shift(1200, 0.5, true),
        shift(1300, 0.125, false)
    );
    let m = TraceModel::parse(trace.as_bytes()).unwrap();
    let shifts = markers(&m, MarkerKind::LayoutShift);
    let got: Vec<(f64, Option<f64>)> = shifts.iter().map(|s| (s.ts, s.score)).collect();
    assert_eq!(got, [(100.0, Some(0.25)), (300.0, Some(0.125))]);
    assert!(shifts.iter().all(|s| s.thread_id == Some(0)));
    assert_eq!(
        serde_json::to_value(shifts[0]).unwrap()["kind"],
        serde_json::json!(12)
    );
}

#[test]
fn unique_thread_labels() {
    let m = chrome();
    let labels: HashSet<&str> = m.info().threads.iter().map(|t| t.label.as_str()).collect();
    assert_eq!(labels.len(), m.info().threads.len());
    assert!(m
        .info()
        .threads
        .iter()
        .any(|t| t.label.starts_with("ThreadPoolForegroundWorker (tid ")));
}

#[test]
fn thread_locations() {
    let m = chrome();
    let info = m.info();
    let main = info.default_thread_id;
    let table = m.thread_locations(main).unwrap().unwrap();
    assert_eq!(
        table.function_name,
        m.call_tree(main, None, None)
            .unwrap()
            .locations()
            .function_name
    );
    // every JS frame's locationId resolves
    let b = all_boxes(&m, main);
    assert!((0..b.x1.len())
        .filter(|&i| b.kind[i] == KIND_FRAME)
        .all(|i| (b.location_id[i] as usize) < table.len()));
    let no_samples = info.threads.iter().find(|t| !t.has_samples).unwrap();
    assert!(m.thread_locations(no_samples.id).unwrap().is_none());
    assert!(m.thread_locations(9999).is_err());
}
