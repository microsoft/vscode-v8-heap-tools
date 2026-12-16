//! Loads a snapshot and reports load timings, model memory and query
//! latencies. Usage: `cargo run --release --example heap-bench -- <file>`
use std::{io::Read, time::Instant};

use v8_heap_parser::{Pager, SnapshotParser, SortBy};

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: heap-bench <file.heapsnapshot>");
    let start = Instant::now();
    let mut file = std::fs::File::open(&path).expect("open");
    let mut parser = SnapshotParser::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf).expect("read");
        if n == 0 {
            break;
        }
        total += n as u64;
        parser.write(&buf[..n]).expect("parse");
    }
    let s = parser.finish().expect("finish");
    let load = start.elapsed();
    println!(
        "{path}: {:.1} MB, {} nodes, {} edges",
        total as f64 / 1e6,
        s.node_count(),
        s.edge_count()
    );
    for (phase, ms) in s.timings() {
        println!("  {phase:<32} {ms:>9.1} ms");
    }
    println!(
        "  total load                       {:>9.1} ms",
        load.as_secs_f64() * 1e3
    );
    println!(
        "  model memory                     {:>9.1} MB",
        s.memory_usage() as f64 / 1e6
    );

    let aggs = s.aggregates();
    let mut pager = Pager::new();
    let t = Instant::now();
    let groups = pager.class_groups(&s, aggs, SortBy::RetainedSize, 0, 100);
    println!(
        "  class groups (first 100 of {}): {:.2} ms",
        groups.total,
        t.elapsed().as_secs_f64() * 1e3
    );
    let biggest = aggs
        .groups()
        .iter()
        .max_by_key(|g| g.count)
        .expect("groups");
    println!(
        "  largest group: {:?} x{}",
        s.class_key_name(biggest.key),
        biggest.count
    );
    for sort in [
        SortBy::RetainedSize,
        SortBy::SelfSize,
        SortBy::Distance,
        SortBy::Name,
    ] {
        let mut pager = Pager::new();
        let t = Instant::now();
        pager.class_members(&s, aggs, biggest.key, sort, 0, 100);
        let first = t.elapsed();
        let t = Instant::now();
        pager.class_members(&s, aggs, biggest.key, sort, 100_000, 100);
        let deep = t.elapsed();
        let t = Instant::now();
        pager.class_members(&s, aggs, biggest.key, sort, 100_100, 100);
        let cached = t.elapsed();
        println!(
            "  members {sort:?}: first page {:.2} ms, deep page {:.2} ms, next deep page {:.3} ms",
            first.as_secs_f64() * 1e3,
            deep.as_secs_f64() * 1e3,
            cached.as_secs_f64() * 1e3
        );
    }
    let t = Instant::now();
    let filtered = s.aggregate(|i| s.class_name(i).contains("Array"));
    println!(
        "  filtered aggregate (class contains \"Array\", {} matches): {:.1} ms",
        filtered.node_count(),
        t.elapsed().as_secs_f64() * 1e3
    );
}
