//! Times the main operations on a profile:
//! `cargo run --release -p v8-profile-parser --example bench -- fixtures/tsc-large.cpuprofile`
use std::time::Instant;

use v8_profile_parser::*;

fn time<T>(label: &str, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let r = f();
    println!(
        "{label:<40} {:>8.2} ms",
        start.elapsed().as_secs_f64() * 1000.0
    );
    r
}

fn main() {
    let path = std::env::args().nth(1).expect("usage: bench <profile>");
    let bytes = std::fs::read(&path).unwrap();
    let load = || {
        if path.ends_with(".heapprofile") {
            CallTreeModel::from_heap_profile(&bytes).unwrap()
        } else {
            CallTreeModel::from_cpu_profile(&bytes).unwrap()
        }
    };
    let best = (0..5)
        .map(|_| {
            let start = Instant::now();
            drop(load());
            start.elapsed().as_secs_f64() * 1000.0
        })
        .fold(f64::MAX, f64::min);
    println!("{:<40} {best:>8.2} ms (best of 5)", "build model");
    let mut m = load();
    let info = time("info", || m.info());
    println!(
        "nodes={} samples={} locations={}",
        info.node_count,
        info.sample_count,
        m.locations().len()
    );
    for view in [TreeView::TopDown, TreeView::BottomUp] {
        let roots = time(&format!("{view:?} roots (first)"), || {
            m.children(view, None, SortBy::Total, 0, 100).unwrap()
        });
        time(&format!("{view:?} roots (cached)"), || {
            m.children(view, None, SortBy::SelfValue, 0, 100).unwrap()
        });
        let mut id = roots.rows[0].id;
        time(&format!("{view:?} expand 10 levels"), || {
            for _ in 0..10 {
                let kids = m.children(view, Some(id), SortBy::Total, 0, 100).unwrap();
                match kids.rows.first() {
                    Some(r) => id = r.id,
                    None => break,
                }
            }
        });
    }
    let modes: &[FlameMode] = if info.has_timeline {
        &[FlameMode::Chronological, FlameMode::LeftHeavy]
    } else {
        &[FlameMode::LeftHeavy]
    };
    for &mode in modes {
        let q = FlameQuery {
            mode,
            start: 0.0,
            end: info.total,
            min_width: info.total / 2000.0,
        };
        let f = time(&format!("{mode:?} flame (first, builds boxes)"), || {
            m.flame(&q).unwrap()
        });
        let f2 = time(&format!("{mode:?} flame 2000px"), || m.flame(&q).unwrap());
        assert_eq!(f, f2);
        println!("  boxes returned={} maxDepth={}", f.x1.len(), f.max_depth);
        let all = time(&format!("{mode:?} flame all boxes"), || {
            m.flame(&FlameQuery {
                min_width: 0.0,
                ..q
            })
            .unwrap()
        });
        println!("  total boxes={}", all.x1.len());
    }
    let top = m
        .children(TreeView::BottomUp, None, SortBy::SelfValue, 0, 1)
        .unwrap()
        .rows[0]
        .location_id;
    let mask: Vec<bool> = m
        .locations()
        .function_name
        .iter()
        .map(|n| n.contains("check"))
        .collect();
    let count = time("set filter", || m.set_filter(Some(mask)).unwrap());
    println!("  matching locations={count}");
    time("TopDown roots (filtered)", || {
        m.children(TreeView::TopDown, None, SortBy::Total, 0, 100)
            .unwrap()
    });
    time("BottomUp roots (filtered)", || {
        m.children(TreeView::BottomUp, None, SortBy::Total, 0, 100)
            .unwrap()
    });
    time("callers+callees of top location", || {
        (
            m.callers(top, SortBy::Total, 100),
            m.callees(top, SortBy::Total, 100),
        )
    });
    time("annotations", || m.annotations_for_basename("checker.ts"));
}
