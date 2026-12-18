//! Loads a trace and prints a summary with timings:
//! `cargo run --release -p v8-profile-parser --example trace -- fixtures/chrome-page.json.gz`
use std::io::Read;
use std::time::Instant;

use v8_profile_parser::trace::{TraceParser, TrackQuery};

fn main() {
    let path = std::env::args().nth(1).expect("usage: trace <file>");
    let t0 = Instant::now();
    let mut parser = TraceParser::new();
    let mut f = std::fs::File::open(&path).unwrap();
    let mut chunk = vec![0u8; 4 << 20];
    loop {
        let n = f.read(&mut chunk).unwrap();
        if n == 0 {
            break;
        }
        parser.write(&chunk[..n]).unwrap();
    }
    let model = parser.finish().unwrap();
    println!("parse+index: {:?}", t0.elapsed());
    let info = model.info();
    println!(
        "source={:?} duration={:.1}ms events={} url={:?} default={}",
        info.source,
        info.duration / 1000.0,
        info.event_count,
        info.url,
        info.default_thread_id
    );
    for t in &info.threads {
        println!(
            "  #{} {:?} {} [{} / {}] events={} busy={:.1}ms samples={}",
            t.id,
            t.kind,
            t.label,
            t.process_name,
            t.name,
            t.event_count,
            t.busy_time / 1000.0,
            t.has_samples
        );
    }
    for m in &info.markers {
        println!(
            "  marker {:?} {} @{:.1}ms dur={:?} thread={:?} {:?}",
            m.kind,
            m.name,
            m.ts / 1000.0,
            m.dur.map(|d| (d / 100.0).round() / 10.0),
            m.thread_id,
            m.interaction
        );
    }
    let main = info.default_thread_id;
    let q = TrackQuery {
        thread_id: main,
        start: 0.0,
        end: info.duration,
        min_width: info.duration / 2000.0,
    };
    let mut best = std::time::Duration::MAX;
    let mut boxes = model.track(&q).unwrap();
    for _ in 0..20 {
        let t1 = Instant::now();
        boxes = model.track(&q).unwrap();
        best = best.min(t1.elapsed());
    }
    println!(
        "getTrack 2000px (best of 20): {:?} boxes={} maxDepth={}",
        best,
        boxes.x1.len(),
        boxes.max_depth
    );
    let t2 = Instant::now();
    let s = model.summary(0.0, info.duration, Some(main)).unwrap();
    println!(
        "summary: {:?} {:?}",
        t2.elapsed(),
        s.categories.map(|c| (c / 100.0).round() / 10.0)
    );
    for e in s.top_events.iter().take(8) {
        println!("    {} {:.1}ms x{}", e.name, e.self_time / 1000.0, e.count);
    }
    if info.threads[main as usize].has_samples {
        let t3 = Instant::now();
        let tree = model
            .call_tree(main, Some(info.duration * 0.25), Some(info.duration * 0.5))
            .unwrap();
        println!(
            "callTree range: {:?} total={:.1}ms",
            t3.elapsed(),
            tree.info().total / 1000.0
        );
    }
}
