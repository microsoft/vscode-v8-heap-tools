use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use serde_json::Value;
use v8_profile_parser::*;

fn fixture(name: &str) -> Option<Vec<u8>> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../fixtures")
        .join(name);
    if let Ok(bytes) = std::fs::read(&p) {
        return Some(bytes);
    }
    // Large fixtures are stored gzipped.
    let gz = std::fs::File::open(p.with_file_name(format!("{name}.gz"))).ok()?;
    let mut out = Vec::new();
    std::io::Read::read_to_end(&mut flate2::read::GzDecoder::new(gz), &mut out).ok()?;
    Some(out)
}

/// Independent reference: (stack of function names root->leaf excluding
/// `(root)`, duration) per sample, using the vscode-js-profile-core rules.
fn reference_samples(bytes: &[u8]) -> Vec<(Vec<String>, f64)> {
    let v: Value = serde_json::from_slice(bytes).unwrap();
    let mut parent = HashMap::new();
    let mut name = HashMap::new();
    for n in v["nodes"].as_array().unwrap() {
        let id = n["id"].as_i64().unwrap();
        name.insert(
            id,
            n["callFrame"]["functionName"].as_str().unwrap().to_string(),
        );
        for c in n["children"].as_array().into_iter().flatten() {
            parent.insert(c.as_i64().unwrap(), id);
        }
    }
    let samples: Vec<i64> = v["samples"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_i64().unwrap())
        .collect();
    let deltas: Vec<f64> = v["timeDeltas"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_f64().unwrap())
        .collect();
    let duration = v["endTime"].as_f64().unwrap() - v["startTime"].as_f64().unwrap();
    let mut last = duration - deltas[0];
    let mut out = Vec::new();
    for (i, &s) in samples.iter().enumerate() {
        let d = if i + 1 < deltas.len() {
            deltas[i + 1]
        } else {
            last
        };
        last -= if i + 1 < deltas.len() {
            deltas[i + 1]
        } else {
            0.0
        };
        let mut stack = Vec::new();
        let mut cur = Some(s);
        while let Some(id) = cur {
            let n = &name[&id];
            if n != "(root)" {
                stack.push(if n.is_empty() {
                    "(anonymous)".to_string()
                } else {
                    n.clone()
                });
            }
            cur = parent.get(&id).copied();
        }
        stack.reverse();
        out.push((stack, d));
    }
    out
}

fn loc_by_name(m: &CallTreeModel, name: &str) -> Vec<u32> {
    let t = m.locations();
    (0..t.len() as u32)
        .filter(|&i| t.function_name[i as usize] == name)
        .collect()
}

fn all_children(
    m: &mut CallTreeModel,
    view: TreeView,
    parent: Option<u32>,
    sort: SortBy,
) -> ChildrenResult {
    m.children(view, parent, sort, 0, usize::MAX).unwrap()
}

fn approx(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-6 * a.abs().max(b.abs()).max(1.0)
}

#[test]
fn ports_core_snapshot_test() {
    let profile = br#"{
      "nodes": [
        {"id":0,"hitCount":3,"callFrame":{"functionName":"Native","scriptId":"","url":"","lineNumber":0,"columnNumber":0},"locationId":0},
        {"id":1,"hitCount":1,"callFrame":{"functionName":"func1","scriptId":"468","url":"test.js","lineNumber":3,"columnNumber":0},"children":[0],"locationId":1},
        {"id":2,"hitCount":1,"callFrame":{"functionName":"<anonymous>","scriptId":"468","url":"test.js","lineNumber":8,"columnNumber":0},"children":[1],"locationId":2}
      ],
      "samples":[0,0,0],"timeDeltas":[200000,400000,500000],
      "startTime":1652739599999000,"endTime":1652739601099000,
      "$vscode":{"rootPath":".","locations":[
        {"callFrame":{"functionName":"Native","scriptId":"","url":"","lineNumber":0,"columnNumber":0},"locations":[{"lineNumber":0,"columnNumber":0,"source":{"name":"","path":"","sourceReference":0}}]},
        {"callFrame":{"functionName":"func1","scriptId":"468","url":"test.js","lineNumber":3,"columnNumber":0},"locations":[{"lineNumber":3,"columnNumber":0,"source":{"name":"test.js","path":"test.js","sourceReference":0}}]},
        {"callFrame":{"functionName":"<anonymous>","scriptId":"468","url":"test.js","lineNumber":8,"columnNumber":0},"locations":[{"lineNumber":8,"columnNumber":0,"source":{"name":"test.js","path":"test.js","sourceReference":0}}]}
      ]}
    }"#;
    let m = CallTreeModel::from_cpu_profile(profile).unwrap();
    let info = m.info();
    assert_eq!(info.total, 1100000.0);
    assert_eq!(info.root_path.as_deref(), Some("."));
    let t = m.locations();
    // "Native" has an empty url, so it's System (the old categorize said User).
    assert_eq!(
        t.category,
        vec![Category::System, Category::User, Category::User]
    );
    assert_eq!(t.src[0], None);
    let src1 = t.src[1].as_ref().unwrap();
    assert_eq!(src1.relative_path.as_deref(), Some("test.js"));
    assert_eq!(src1.line_number, 3);
    for (loc, self_value, total) in [
        (0, 900000.0, 900000.0),
        (1, 0.0, 900000.0),
        (2, 0.0, 900000.0),
    ] {
        let s = m.location_stats(loc).unwrap();
        assert_eq!(
            (s.self_value, s.total_value),
            (self_value, total),
            "location {loc}"
        );
    }
}

#[test]
fn empty_profile_does_not_error() {
    let mut m = CallTreeModel::from_cpu_profile(
        br#"{"nodes":[],"samples":[],"timeDeltas":[],"startTime":1,"endTime":5,"$vscode":{"rootPath":".","locations":[]}}"#,
    )
    .unwrap();
    assert_eq!(m.info().total, 4.0);
    assert_eq!(
        all_children(&mut m, TreeView::TopDown, None, SortBy::Total).total,
        0
    );
    assert_eq!(
        all_children(&mut m, TreeView::BottomUp, None, SortBy::Total).total,
        0
    );
    let q = FlameQuery {
        mode: FlameMode::Chronological,
        start: 0.0,
        end: 4.0,
        min_width: 0.0,
    };
    assert!(m.flame(&q).unwrap().x1.is_empty());
}

#[test]
fn rejects_invalid_json() {
    assert!(matches!(
        CallTreeModel::from_cpu_profile(b"{"),
        Err(Error::Parse(_))
    ));
    assert!(matches!(
        CallTreeModel::from_heap_profile(b"[]"),
        Err(Error::Parse(_))
    ));
}

#[test]
fn issue_173_recursive_total_is_not_double_counted() {
    let bytes = fixture("issue173-recursion.cpuprofile").unwrap();
    let mut m = CallTreeModel::from_cpu_profile(&bytes).unwrap();
    let reference = reference_samples(&bytes);
    let duration = m.info().total;
    let fac = loc_by_name(&m, "fac");
    assert_eq!(fac.len(), 1);
    let fac = fac[0];

    let expected: f64 = reference
        .iter()
        .filter(|(s, _)| s.iter().any(|f| f == "fac"))
        .map(|(_, d)| d)
        .sum();
    let stats = m.location_stats(fac).unwrap();
    assert!(
        stats.total_value <= duration,
        "{} > {}",
        stats.total_value,
        duration
    );
    assert!(
        approx(stats.total_value, expected),
        "{} != {}",
        stats.total_value,
        expected
    );
    let expected_self: f64 = reference
        .iter()
        .filter(|(s, _)| s.last().is_some_and(|f| f == "fac"))
        .map(|(_, d)| d)
        .sum();
    assert!(approx(stats.self_value, expected_self));

    // The bottom-up root agrees, and so does every caller row of fac.
    let roots = all_children(&mut m, TreeView::BottomUp, None, SortBy::Total);
    let root = roots.rows.iter().find(|r| r.location_id == fac).unwrap();
    assert!(approx(root.total_value, expected));
    let callers = all_children(&mut m, TreeView::BottomUp, Some(root.id), SortBy::Total);
    let fac_fac = callers.rows.iter().find(|r| r.location_id == fac).unwrap();
    let expected_fac_fac: f64 = reference
        .iter()
        .filter(|(s, _)| s.windows(2).any(|w| w[0] == "fac" && w[1] == "fac"))
        .map(|(_, d)| d)
        .sum();
    assert!(
        approx(fac_fac.total_value, expected_fac_fac),
        "{} != {}",
        fac_fac.total_value,
        expected_fac_fac
    );
    for row in &callers.rows {
        assert!(row.total_value <= root.total_value);
    }
    let caller_rows = m.callers(fac, SortBy::Total, usize::MAX);
    let c = caller_rows.iter().find(|r| r.location_id == fac).unwrap();
    assert!(approx(c.total_value, expected_fac_fac));
    let callee_rows = m.callees(fac, SortBy::Total, usize::MAX);
    let c = callee_rows.iter().find(|r| r.location_id == fac).unwrap();
    assert!(approx(c.total_value, expected_fac_fac));

    let do_stuff = loc_by_name(&m, "doStuff")[0];
    let callees = m.callees(do_stuff, SortBy::Total, usize::MAX);
    let expected_ds_fac: f64 = reference
        .iter()
        .filter(|(s, _)| s.windows(2).any(|w| w[0] == "doStuff" && w[1] == "fac"))
        .map(|(_, d)| d)
        .sum();
    assert!(approx(
        callees
            .iter()
            .find(|r| r.location_id == fac)
            .unwrap()
            .total_value,
        expected_ds_fac
    ));
}

/// Sum of sample durations for each location's recursion-safe total, from
/// the independent reference.
fn check_location_totals(name: &str) {
    let Some(bytes) = fixture(name) else { return };
    let m = CallTreeModel::from_cpu_profile(&bytes).unwrap();
    let reference = reference_samples(&bytes);
    let mut by_name: HashMap<&str, f64> = HashMap::new();
    for (stack, d) in &reference {
        let unique: HashSet<&str> = stack.iter().map(String::as_str).collect();
        for f in unique {
            *by_name.entry(f).or_default() += d;
        }
    }
    // Only names that map to a single location can be compared by name.
    let t = m.locations();
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for n in &t.function_name {
        *counts.entry(n).or_default() += 1;
    }
    let mut checked = 0;
    for loc in 0..t.len() as u32 {
        let n = t.function_name[loc as usize].as_str();
        if counts[n] == 1 && n != "(root)" {
            let s = m.location_stats(loc).unwrap();
            let expected = by_name.get(n).copied().unwrap_or(0.0);
            assert!(
                approx(s.total_value, expected),
                "{name} {n}: {} != {expected}",
                s.total_value
            );
            assert!(s.total_value <= m.info().total + 1e-6);
            checked += 1;
        }
    }
    assert!(checked > 10);
}

#[test]
fn location_totals_match_reference_small() {
    check_location_totals("issue173-recursion.cpuprofile");
}

#[test]
fn top_down_merges_and_sums() {
    let bytes = fixture("small.cpuprofile").unwrap();
    let mut m = CallTreeModel::from_cpu_profile(&bytes).unwrap();
    let roots = all_children(&mut m, TreeView::TopDown, None, SortBy::Total);
    assert!(roots
        .rows
        .iter()
        .all(|r| m.locations().function_name[r.location_id as usize] != "(root)"));
    let samples_total: f64 = reference_samples(&bytes).iter().map(|s| s.1).sum();
    let roots_total: f64 = roots.rows.iter().map(|r| r.total_value).sum();
    assert!(approx(samples_total, roots_total));
    // sorted by total desc
    assert!(roots
        .rows
        .windows(2)
        .all(|w| w[0].total_value >= w[1].total_value));

    // every row: total = self + sum(children total), unique locations among siblings
    let mut stack: Vec<u32> = roots.rows.iter().map(|r| r.id).collect();
    while let Some(id) = stack.pop() {
        let kids = all_children(&mut m, TreeView::TopDown, Some(id), SortBy::SelfValue);
        let locs: HashSet<u32> = kids.rows.iter().map(|r| r.location_id).collect();
        assert_eq!(locs.len(), kids.rows.len());
        let anc = m.ancestors(TreeView::TopDown, id).unwrap();
        assert_eq!(*anc.last().unwrap(), id);
        for k in &kids.rows {
            assert_eq!(
                m.ancestors(TreeView::TopDown, k.id).unwrap().len(),
                anc.len() + 1
            );
        }
        assert!(kids
            .rows
            .windows(2)
            .all(|w| w[0].self_value >= w[1].self_value));
        stack.extend(kids.rows.iter().map(|r| r.id));
    }
}

#[test]
fn bottom_up_children_are_bounded_by_parent() {
    let name = if fixture("tsc-large.cpuprofile").is_some() {
        "tsc-large.cpuprofile"
    } else {
        "small.cpuprofile"
    };
    let bytes = fixture(name).unwrap();
    let mut m = CallTreeModel::from_cpu_profile(&bytes).unwrap();
    let roots = all_children(&mut m, TreeView::BottomUp, None, SortBy::SelfValue);
    let self_sum: f64 = roots.rows.iter().map(|r| r.self_value).sum();
    let samples_total: f64 = reference_samples(&bytes).iter().map(|s| s.1).sum();
    assert!(approx(self_sum, samples_total));
    for r in &roots.rows {
        assert!(r.self_value > 0.0);
        let s = m.location_stats(r.location_id).unwrap();
        assert_eq!((r.self_value, r.total_value), (s.self_value, s.total_value));
    }
    let mut stack: Vec<(TreeRow, usize)> =
        roots.rows.iter().take(20).map(|r| (r.clone(), 0)).collect();
    let mut visited = 0;
    while let Some((row, depth)) = stack.pop() {
        visited += 1;
        let kids = all_children(&mut m, TreeView::BottomUp, Some(row.id), SortBy::Total);
        assert_eq!(kids.total, row.child_count);
        let kid_self: f64 = kids.rows.iter().map(|k| k.self_value).sum();
        assert!(kid_self <= row.self_value + 1e-6);
        for k in &kids.rows {
            assert!(k.total_value <= row.total_value + 1e-6);
            assert!(k.self_value <= row.self_value + 1e-6);
            assert_eq!(
                m.ancestors(TreeView::BottomUp, k.id).unwrap().len(),
                depth + 2
            );
        }
        if depth < 6 {
            stack.extend(kids.rows.into_iter().take(5).map(|k| (k, depth + 1)));
        }
    }
    assert!(visited > 20);
    // ids are stable: asking again returns the same rows
    let again = all_children(&mut m, TreeView::BottomUp, None, SortBy::SelfValue);
    assert_eq!(again, roots);
}

#[test]
fn filter_shows_matches_and_their_ancestors() {
    let bytes = fixture("issue173-recursion.cpuprofile").unwrap();
    let mut m = CallTreeModel::from_cpu_profile(&bytes).unwrap();
    assert!(m.set_filter(Some(vec![true])).is_err());
    for name in ["fac", "doStuff"] {
        let target = loc_by_name(&m, name)[0];
        let mask: Vec<bool> = (0..m.locations().len() as u32)
            .map(|l| l == target)
            .collect();
        assert_eq!(m.set_filter(Some(mask)).unwrap(), 1);

        for view in [TreeView::TopDown, TreeView::BottomUp] {
            // (parent, whether the parent or one of its ancestors matches)
            let mut stack = vec![(None, false)];
            let (mut saw_match, mut saw_unmatched_under_match) = (false, false);
            while let Some((parent, under_match)) = stack.pop() {
                let kids = all_children(&mut m, view, parent, SortBy::Total);
                assert_eq!(kids.total as usize, kids.rows.len());
                for k in &kids.rows {
                    let matches = k.matches.unwrap();
                    assert_eq!(matches, k.location_id == target);
                    saw_match |= matches;
                    saw_unmatched_under_match |= under_match && !matches;
                    let grandkids = all_children(&mut m, view, Some(k.id), SortBy::Total).total;
                    if matches || under_match {
                        // a matching row shows its whole subtree
                        assert_eq!(grandkids, k.child_count, "{name} {view:?} row {k:?}");
                    } else {
                        // otherwise the row is only shown for a matching descendant
                        assert!(grandkids > 0, "{name} {view:?} row {k:?}");
                    }
                    stack.push((Some(k.id), under_match || matches));
                }
            }
            assert!(saw_match);
            if (name, view) == ("doStuff", TreeView::TopDown)
                || (name, view) == ("fac", TreeView::BottomUp)
            {
                assert!(saw_unmatched_under_match, "{name} {view:?}");
            }
        }
    }
    let fac = loc_by_name(&m, "fac")[0];
    let mask: Vec<bool> = (0..m.locations().len() as u32).map(|l| l == fac).collect();
    m.set_filter(Some(mask)).unwrap();

    // paging is consistent with the full list
    let full = all_children(&mut m, TreeView::BottomUp, None, SortBy::Name);
    let mut paged = Vec::new();
    let mut offset = 0;
    loop {
        let page = m
            .children(TreeView::BottomUp, None, SortBy::Name, offset, 1)
            .unwrap();
        assert_eq!(page.total, full.total);
        if page.rows.is_empty() {
            break;
        }
        offset += page.rows.len();
        paged.extend(page.rows);
    }
    assert_eq!(paged, full.rows);

    m.set_filter(None).unwrap();
    let all = all_children(&mut m, TreeView::BottomUp, None, SortBy::Name);
    assert!(all.total > full.total);
    assert!(all.rows.iter().all(|r| r.matches.is_none()));
}

#[test]
fn chronological_flame_covers_samples() {
    let bytes = fixture("small.cpuprofile").unwrap();
    let m = CallTreeModel::from_cpu_profile(&bytes).unwrap();
    let total = m.info().total;
    let q = FlameQuery {
        mode: FlameMode::Chronological,
        start: 0.0,
        end: total,
        min_width: 0.0,
    };
    let f = m.flame(&q).unwrap();
    assert_eq!(f.total, total);
    check_flame_shape(&m, FlameMode::Chronological, &f);
    let reference = reference_samples(&bytes);
    let non_empty: f64 = reference
        .iter()
        .filter(|s| !s.0.is_empty())
        .map(|s| s.1)
        .sum();
    let depth0: f64 = (0..f.x1.len())
        .filter(|&i| f.depth[i] == 0)
        .map(|i| f.x2[i] - f.x1[i])
        .sum();
    assert!(approx(non_empty, depth0));
    // consecutive samples sharing a prefix are merged: no two adjacent boxes
    // at depth 0 touching with the same location
    for i in 1..f.x1.len() {
        if f.depth[i] == f.depth[i - 1] && f.depth[i] == 0 && f.x1[i] == f.x2[i - 1] {
            assert_ne!(f.location_id[i], f.location_id[i - 1]);
        }
    }
}

fn check_flame_shape(m: &CallTreeModel, mode: FlameMode, f: &FlameBoxes) {
    assert!(!f.x1.is_empty());
    for i in 1..f.x1.len() {
        assert!(
            (f.depth[i - 1], f.x1[i - 1]) <= (f.depth[i], f.x1[i]),
            "sorted by (depth, x1)"
        );
    }
    assert_eq!(*f.depth.iter().max().unwrap() as u32, f.max_depth);
    for i in (0..f.x1.len()).step_by(7) {
        let d = m.flame_box_details(mode, f.box_id[i]).unwrap().unwrap();
        assert_eq!(d.stack.len() as u32, d.depth + 1);
        assert_eq!(d.stack.last().unwrap().box_id, f.box_id[i]);
        assert!(d.self_value <= d.total_value + 1e-6);
        // nested in the parent's range
        if d.depth > 0 {
            let p = m
                .flame_box_details(mode, d.stack[d.stack.len() - 2].box_id)
                .unwrap()
                .unwrap();
            assert!(p.x1 <= d.x1 && d.x2 <= p.x2 + 1e-6);
        }
    }
    assert!(m.flame_box_details(mode, u32::MAX).unwrap().is_none());
}

#[test]
fn flame_lod_and_range_queries() {
    let name = if fixture("tsc-large.cpuprofile").is_some() {
        "tsc-large.cpuprofile"
    } else {
        "small.cpuprofile"
    };
    let m = CallTreeModel::from_cpu_profile(&fixture(name).unwrap()).unwrap();
    for mode in [FlameMode::Chronological, FlameMode::LeftHeavy] {
        let all = m
            .flame(&FlameQuery {
                mode,
                start: 0.0,
                end: f64::INFINITY,
                min_width: 0.0,
            })
            .unwrap();
        check_flame_shape(&m, mode, &all);
        let total = all.total;
        let lod = m
            .flame(&FlameQuery {
                mode,
                start: 0.0,
                end: total,
                min_width: total / 2000.0,
            })
            .unwrap();
        assert!(lod.x1.len() <= all.x1.len());
        // Every wide box from the full set is present in the LOD set as
        // itself; everything else is a narrow box or an aggregate run, which
        // never overlap each other within a depth.
        let wide: Vec<u32> = (0..all.x1.len())
            .filter(|&i| all.x2[i] - all.x1[i] >= total / 2000.0)
            .map(|i| all.box_id[i])
            .collect();
        let lod_wide: Vec<u32> = (0..lod.x1.len())
            .filter(|&i| {
                lod.x2[i] - lod.x1[i] >= total / 2000.0 && lod.box_id[i] & AGGREGATE_ID_BIT == 0
            })
            .map(|i| lod.box_id[i])
            .collect();
        assert_eq!(wide, lod_wide);
        let aggregate = lod.aggregate.clone().unwrap_or_default();
        for i in 0..lod.x1.len() {
            let is_run = lod.box_id[i] & AGGREGATE_ID_BIT != 0;
            assert_eq!(aggregate.get(i).copied().unwrap_or(0) == 1, is_run);
            if is_run {
                assert!(m.flame_box_details(mode, lod.box_id[i]).unwrap().is_none());
            }
            if i > 0 && lod.depth[i] == lod.depth[i - 1] {
                assert!(lod.x1[i] >= lod.x2[i - 1] - 1e-6);
            }
        }
        // Merging keeps busy regions filled: at depth 0 the LOD set covers at
        // least what the full set does (runs also span their small gaps).
        let cover = |f: &FlameBoxes| -> f64 {
            (0..f.x1.len())
                .filter(|&i| f.depth[i] == 0)
                .map(|i| f.x2[i] - f.x1[i])
                .sum()
        };
        assert!(cover(&lod) >= cover(&all) - 1e-6 * total.max(1.0));
        let (s, e) = (total * 0.25, total * 0.5);
        let range = m
            .flame(&FlameQuery {
                mode,
                start: s,
                end: e,
                min_width: 0.0,
            })
            .unwrap();
        let expected = (0..all.x1.len())
            .filter(|&i| all.x2[i] > s && all.x1[i] < e)
            .count();
        assert_eq!(range.x1.len(), expected);
        assert!(range.matches.is_none());
    }
}

#[test]
fn left_heavy_places_self_like_build_left_heavy_columns() {
    // root -> a (self 5) -> [b (total 10), c (total 2)]
    let p = br#"{"nodes":[
      {"id":1,"callFrame":{"functionName":"(root)","scriptId":"0","url":"","lineNumber":-1,"columnNumber":-1},"children":[2]},
      {"id":2,"callFrame":{"functionName":"a","scriptId":"1","url":"a.js","lineNumber":1,"columnNumber":1},"children":[3,4]},
      {"id":3,"callFrame":{"functionName":"b","scriptId":"1","url":"a.js","lineNumber":2,"columnNumber":1}},
      {"id":4,"callFrame":{"functionName":"c","scriptId":"1","url":"a.js","lineNumber":3,"columnNumber":1}}
    ],"startTime":0,"endTime":17,"samples":[4,2,3],"timeDeltas":[0,2,5]}"#;
    let m = CallTreeModel::from_cpu_profile(p).unwrap();
    let f = m
        .flame(&FlameQuery {
            mode: FlameMode::LeftHeavy,
            start: 0.0,
            end: 100.0,
            min_width: 0.0,
        })
        .unwrap();
    let names: Vec<&str> = f
        .location_id
        .iter()
        .map(|&l| m.locations().function_name[l as usize].as_str())
        .collect();
    assert_eq!(names, vec!["a", "b", "c"]);
    assert_eq!(f.total, 17.0);
    assert_eq!((f.x1[1], f.x2[1]), (0.0, 10.0)); // b first (10 > self 5)
    assert_eq!((f.x1[2], f.x2[2]), (15.0, 17.0)); // then self (5), then c (2)
    let chrono = m
        .flame(&FlameQuery {
            mode: FlameMode::Chronological,
            start: 0.0,
            end: 100.0,
            min_width: 0.0,
        })
        .unwrap();
    // c [0,2), a self [2,7), b [7,17); "a" spans everything as one box
    assert_eq!(chrono.x1.len(), 3);
    assert_eq!((chrono.x1[0], chrono.x2[0]), (0.0, 17.0));
    let d = m
        .flame_box_details(FlameMode::Chronological, chrono.box_id[0])
        .unwrap()
        .unwrap();
    assert_eq!((d.self_value, d.total_value), (5.0, 17.0));
}

#[test]
fn gc_samples_stack_on_previous_frame_and_parent_encoding() {
    // Uses `parent` instead of `children` and unsorted ids.
    let p = br#"{"nodes":[
      {"id":9,"callFrame":{"functionName":"b","scriptId":1,"url":"a.js","lineNumber":2,"columnNumber":1},"parent":5},
      {"id":1,"callFrame":{"functionName":"(root)","scriptId":"0","url":"","lineNumber":-1,"columnNumber":-1}},
      {"id":5,"callFrame":{"functionName":"a","scriptId":1,"url":"a.js","lineNumber":1,"columnNumber":1},"parent":1},
      {"id":7,"callFrame":{"functionName":"(garbage collector)","scriptId":"0","url":"","lineNumber":-1,"columnNumber":-1},"parent":1}
    ],"startTime":0,"endTime":40,"samples":[9,7,7,9],"timeDeltas":[0,10,10,10]}"#;
    let m = CallTreeModel::from_cpu_profile(p).unwrap();
    let f = m
        .flame(&FlameQuery {
            mode: FlameMode::Chronological,
            start: 0.0,
            end: 40.0,
            min_width: 0.0,
        })
        .unwrap();
    let boxes: Vec<(u16, &str, f64, f64)> = (0..f.x1.len())
        .map(|i| {
            (
                f.depth[i],
                m.locations().function_name[f.location_id[i] as usize].as_str(),
                f.x1[i],
                f.x2[i],
            )
        })
        .collect();
    assert_eq!(
        boxes,
        vec![
            (0, "a", 0.0, 40.0),
            (1, "b", 0.0, 40.0),
            (2, "(garbage collector)", 10.0, 30.0)
        ]
    );
    assert_eq!(
        m.locations().category[f.location_id[2] as usize],
        Category::System
    );
}

#[test]
fn heap_profile_model() {
    let bytes = fixture("small.heapprofile").unwrap();
    let mut m = CallTreeModel::from_heap_profile(&bytes).unwrap();
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    fn sum(n: &Value) -> f64 {
        n["selfSize"].as_f64().unwrap()
            + n["children"]
                .as_array()
                .unwrap()
                .iter()
                .map(sum)
                .sum::<f64>()
    }
    let total = sum(&v["head"]);
    let info = m.info();
    assert_eq!(info.kind, ProfileKind::Heap);
    assert!(!info.has_timeline);
    assert_eq!(info.start_time, None);
    assert_eq!(info.total, total);
    assert_eq!(info.sample_count, v["samples"].as_array().unwrap().len());
    let roots = all_children(&mut m, TreeView::TopDown, None, SortBy::Total);
    assert!(approx(
        roots.rows.iter().map(|r| r.total_value).sum(),
        total
    ));
    let bu = all_children(&mut m, TreeView::BottomUp, None, SortBy::SelfValue);
    assert!(approx(bu.rows.iter().map(|r| r.self_value).sum(), total));
    assert!(m
        .flame(&FlameQuery {
            mode: FlameMode::Chronological,
            start: 0.0,
            end: 1.0,
            min_width: 0.0
        })
        .is_err());
    let f = m
        .flame(&FlameQuery {
            mode: FlameMode::LeftHeavy,
            start: 0.0,
            end: total,
            min_width: 0.0,
        })
        .unwrap();
    assert!(approx(f.total, total));
    check_flame_shape(&m, FlameMode::LeftHeavy, &f);
    if let Some(large) = fixture("large.heapprofile") {
        let m = CallTreeModel::from_heap_profile(&large).unwrap();
        assert!(m.info().total > 0.0);
    }
}

#[test]
fn annotations_by_basename() {
    let bytes = fixture("small.cpuprofile").unwrap();
    let m = CallTreeModel::from_cpu_profile(&bytes).unwrap();
    let t = m.locations();
    let loc = (0..t.len())
        .find(|&l| t.url[l].ends_with(".mjs") || t.url[l].ends_with(".js"))
        .unwrap();
    let base = path::basename(&t.url[loc]).to_string();
    let rows = m.annotations_for_basename(&base);
    assert!(rows.iter().any(|r| r.location_id == loc as u32));
    for r in &rows {
        assert_eq!(path::basename(&t.url[r.location_id as usize]), base);
        let s = m.location_stats(r.location_id).unwrap();
        assert_eq!(
            (r.self_value, r.total_value, r.ticks),
            (s.self_value, s.total_value, s.ticks)
        );
    }
    // a full path is reduced to its basename
    assert_eq!(
        m.annotations_for_basename(&format!("/some/dir/{base}")),
        rows
    );
    assert!(m.annotations_for_basename("does-not-exist.js").is_empty());
    let ticks: f64 = (0..t.len() as u32)
        .map(|l| m.location_stats(l).unwrap().ticks)
        .sum();
    assert!(ticks > 0.0);
}

#[test]
fn file_urls_become_paths_without_vscode() {
    let p = br#"{"nodes":[
      {"id":1,"callFrame":{"functionName":"(root)","scriptId":"0","url":"","lineNumber":-1,"columnNumber":-1},"children":[2,3]},
      {"id":2,"callFrame":{"functionName":"","scriptId":"1","url":"file:///C:/work/a.js","lineNumber":4,"columnNumber":2}},
      {"id":3,"callFrame":{"functionName":"m","scriptId":"2","url":"file:///w/node_modules/x/i.js","lineNumber":0,"columnNumber":0}}
    ],"startTime":0,"endTime":2,"samples":[2,3],"timeDeltas":[0,1]}"#;
    let m = CallTreeModel::from_cpu_profile(p).unwrap();
    let t = m.locations();
    let a = (0..t.len()).find(|&l| t.url[l].ends_with("a.js")).unwrap();
    assert_eq!(t.function_name[a], "(anonymous)");
    assert_eq!(t.src[a].as_ref().unwrap().path, "c:/work/a.js");
    assert_eq!(t.src[a].as_ref().unwrap().line_number, 5);
    assert_eq!(t.display_line(a), 5);
    assert_eq!(t.category[a], Category::User);
    let mi = (0..t.len()).find(|&l| t.function_name[l] == "m").unwrap();
    assert_eq!(t.category[mi], Category::Module);
    let root = (0..t.len())
        .find(|&l| t.function_name[l] == "(root)")
        .unwrap();
    assert_eq!(t.src[root], None);
    assert_eq!(t.category[root], Category::System);
}

/// A heap profile whose tree is a single chain `depth` frames deep.
fn deep_heap_profile(depth: usize) -> String {
    let mut s = String::from(r#"{"head":"#);
    for i in 0..depth {
        let self_size = if i + 1 == depth { 64 } else { 1 };
        s.push_str(&format!(
            r#"{{"callFrame":{{"functionName":"f{}","scriptId":"1","url":"a.js","lineNumber":{},"columnNumber":0}},"selfSize":{self_size},"id":{},"children":["#,
            i % 7,
            i % 7,
            i + 1
        ));
    }
    for _ in 0..depth {
        s.push_str("]}");
    }
    s.push_str(r#","samples":[]}"#);
    s
}

/// A CPU profile whose nodes form a single chain `depth` frames deep, with
/// samples at a few depths.
fn deep_cpu_profile(depth: usize) -> String {
    let nodes: Vec<String> = (1..=depth)
        .map(|id| {
            let children = if id < depth { format!(r#","children":[{}]"#, id + 1) } else { String::new() };
            format!(
                r#"{{"id":{id},"callFrame":{{"functionName":"f{}","scriptId":"1","url":"a.js","lineNumber":{},"columnNumber":0}}{children}}}"#,
                id % 5,
                id % 5
            )
        })
        .collect();
    let samples: Vec<String> = [depth, depth / 2, depth, 2]
        .iter()
        .map(|s| s.to_string())
        .collect();
    format!(
        r#"{{"nodes":[{}],"startTime":0,"endTime":100,"samples":[{}],"timeDeltas":[0,10,20,30]}}"#,
        nodes.join(","),
        samples.join(",")
    )
}

/// Exercises every query on a deep model; nothing may recurse per frame.
fn exercise_deep_model(mut m: CallTreeModel, depth: usize) {
    let total = m.info().total;
    for view in [TreeView::TopDown, TreeView::BottomUp] {
        let mut parent = None;
        let mut last = None;
        // Walking every bottom-up level of a self-recursive chain is quadratic by
        // nature (each caller row covers ~depth/5 chains), so stop at 2,000.
        let levels = if view == TreeView::TopDown {
            depth
        } else {
            2_000
        };
        for _ in 0..levels {
            match m
                .children(view, parent, SortBy::Total, 0, 1)
                .unwrap()
                .rows
                .first()
            {
                Some(r) => {
                    parent = Some(r.id);
                    last = Some(r.id);
                }
                None => break,
            }
        }
        let chain = m.ancestors(view, last.unwrap()).unwrap();
        assert!(chain.len() >= depth.min(1000), "{view:?}: {}", chain.len());
    }
    m.set_filter(Some((0..m.locations().len()).map(|l| l == 0).collect()))
        .unwrap();
    m.children(TreeView::TopDown, None, SortBy::Total, 0, 10)
        .unwrap();
    m.children(TreeView::BottomUp, None, SortBy::Total, 0, 10)
        .unwrap();
    let modes: &[FlameMode] = if m.info().has_timeline {
        &[FlameMode::Chronological, FlameMode::LeftHeavy]
    } else {
        &[FlameMode::LeftHeavy]
    };
    for &mode in modes {
        let f = m
            .flame(&FlameQuery {
                mode,
                start: 0.0,
                end: total,
                min_width: 0.0,
            })
            .unwrap();
        assert!(f.max_depth as usize + 1 >= depth.min(u16::MAX as usize));
        let deepest = f.box_id[f.box_id.len() - 1];
        assert_eq!(
            m.flame_box_details(mode, deepest)
                .unwrap()
                .unwrap()
                .stack
                .len(),
            f.max_depth as usize + 1
        );
    }
    for l in 0..m.locations().len() as u32 {
        let s = m.location_stats(l).unwrap();
        assert!(
            s.total_value <= total + 1e-6,
            "recursion-safe on deep chains"
        );
        m.callers(l, SortBy::Total, 10);
        m.callees(l, SortBy::Total, 10);
    }
    m.annotations_for_basename("a.js");
}

#[test]
fn deep_heap_profiles() {
    let m = CallTreeModel::from_heap_profile(deep_heap_profile(5_000).as_bytes()).unwrap();
    assert_eq!(m.info().node_count, 5_000);
    exercise_deep_model(m, 5_000);
    let err = CallTreeModel::from_heap_profile(deep_heap_profile(20_000).as_bytes()).unwrap_err();
    assert!(
        matches!(err, Error::Parse(ref e) if e.contains("deeper than")),
        "{err}"
    );
}

#[test]
fn deep_cpu_profiles() {
    for depth in [5_000, 20_000] {
        let m = CallTreeModel::from_cpu_profile(deep_cpu_profile(depth).as_bytes()).unwrap();
        assert_eq!(m.info().node_count, depth);
        exercise_deep_model(m, depth);
    }
}

#[test]
fn categories() {
    let frame = |name: &str, url: &str, line: i32| {
        format!(
            r#"{{"functionName":"{name}","scriptId":"1","url":"{url}","lineNumber":{line},"columnNumber":0}}"#
        )
    };
    let frames = [
        (frame("(program)", "", -1), Category::System),
        (frame("(garbage collector)", "", 0), Category::System),
        (frame("(idle)", "x.js", 3), Category::System),
        (frame("nativeFn", "", 0), Category::System),
        (
            frame("runMain", "node:internal/main/run_main_module", 10),
            Category::System,
        ),
        (frame("readFileSync", "node:fs", 10), Category::System),
        (
            frame("old", "internal/modules/cjs/loader.js", 10),
            Category::System,
        ),
        (
            frame("ext", "chrome-extension://abc/x.js", 1),
            Category::System,
        ),
        (
            frame("ext2", "extensions::SafeBuiltins", 1),
            Category::System,
        ),
        (
            frame("lib", "file:///w/node_modules/x/i.js", 1),
            Category::Module,
        ),
        (
            frame("win", "file:///C:/w/node_modules/x/i.js", 1),
            Category::Module,
        ),
        (
            frame("winpath", r"C:\\w\\node_modules\\x\\i.js", 1),
            Category::Module,
        ),
        (frame("mine", "file:///w/src/a.js", 1), Category::User),
        (
            frame("(anonymous)", "file:///w/src/b.js", 1),
            Category::User,
        ),
        (frame("", "https://example.com/app.js", 1), Category::User),
    ];
    let nodes: Vec<String> = frames
        .iter()
        .enumerate()
        .map(|(i, (cf, _))| format!(r#"{{"id":{},"callFrame":{cf}}}"#, i + 1))
        .collect();
    let json = format!(
        r#"{{"nodes":[{}],"startTime":0,"endTime":1,"samples":[1],"timeDeltas":[0]}}"#,
        nodes.join(",")
    );
    let m = CallTreeModel::from_cpu_profile(json.as_bytes()).unwrap();
    for (i, (cf, expected)) in frames.iter().enumerate() {
        assert_eq!(m.locations().category[i], *expected, "{cf}");
    }

    // With $vscode: a source path inside node_modules makes it a Module, and
    // a location without candidates (no source) is a Module too.
    let p = br#"{"nodes":[
      {"id":1,"callFrame":{"functionName":"a","scriptId":"1","url":"file:///w/out/a.js","lineNumber":1,"columnNumber":1},"locationId":0},
      {"id":2,"callFrame":{"functionName":"b","scriptId":"1","url":"file:///w/out/b.js","lineNumber":1,"columnNumber":1},"locationId":1,"parent":1}
    ],"startTime":0,"endTime":1,"samples":[2],"timeDeltas":[0],
    "$vscode":{"rootPath":"/w","locations":[
      {"callFrame":{"functionName":"a","scriptId":"1","url":"file:///w/out/a.js","lineNumber":1,"columnNumber":1},"locations":[{"lineNumber":2,"columnNumber":2,"source":{"name":"a.ts","path":"/w/node_modules/lib/a.ts","sourceReference":0}}]},
      {"callFrame":{"functionName":"b","scriptId":"1","url":"file:///w/out/b.js","lineNumber":1,"columnNumber":1},"locations":[]}
    ]}}"#;
    let m = CallTreeModel::from_cpu_profile(p).unwrap();
    assert_eq!(
        m.locations().category,
        vec![Category::Module, Category::Module]
    );

    if let Some(bytes) = fixture("tsc-large.cpuprofile") {
        let m = CallTreeModel::from_cpu_profile(&bytes).unwrap();
        let t = m.locations();
        let find =
            |pred: &dyn Fn(usize) -> bool| (0..t.len()).filter(|&l| pred(l)).collect::<Vec<_>>();
        let run_main = find(&|l| t.url[l] == "node:internal/main/run_main_module");
        assert!(!run_main.is_empty());
        assert!(run_main.iter().all(|&l| t.category[l] == Category::System));
        let tsc = find(&|l| t.url[l].ends_with("node_modules/typescript/lib/tsc.js"));
        assert!(!tsc.is_empty());
        assert!(tsc.iter().all(|&l| t.category[l] == Category::Module));
        assert!(find(&|l| t.url[l].starts_with("node:"))
            .iter()
            .all(|&l| t.category[l] == Category::System));
    }
}

#[test]
fn chunked_parsers_match_one_shot() {
    let summary = |m: &mut CallTreeModel| {
        let info = m.info();
        let roots = m
            .children(TreeView::BottomUp, None, SortBy::Total, 0, 50)
            .unwrap();
        let stats: Vec<_> = (0..m.locations().len() as u32)
            .map(|l| m.location_stats(l).unwrap())
            .collect();
        (
            format!("{info:?}"),
            m.locations().function_name.clone(),
            m.locations().src.clone(),
            roots,
            stats,
        )
    };
    for name in [
        "small.cpuprofile",
        "issue173-recursion.cpuprofile",
        "tsc-large.cpuprofile",
    ] {
        let Some(bytes) = fixture(name) else { continue };
        let expected = summary(&mut CallTreeModel::from_cpu_profile(&bytes).unwrap());
        for chunk in [1usize, 7, 4096, 1 << 20] {
            if chunk == 1 && bytes.len() > 1 << 20 {
                continue;
            }
            let mut p = CpuProfileParser::new();
            for c in bytes.chunks(chunk) {
                p.write(c).unwrap();
            }
            assert_eq!(
                summary(&mut p.finish().unwrap()),
                expected,
                "{name} chunk {chunk}"
            );
        }
    }
    let bytes = fixture("small.heapprofile").unwrap();
    let expected = summary(&mut CallTreeModel::from_heap_profile(&bytes).unwrap());
    let mut p = HeapProfileParser::new();
    for c in bytes.chunks(1000) {
        p.write(c).unwrap();
    }
    assert_eq!(summary(&mut p.finish().unwrap()), expected);

    let mut p = CpuProfileParser::new();
    p.write(br#"{"nodes":[{"id":1,"callFrame":"#).unwrap();
    assert!(matches!(p.finish(), Err(Error::Parse(_))));
}

/// Every box has a unique id and lies within exactly one box one level up,
/// which is also the parent reported by `flame_box_details`.
fn assert_flame_nesting(m: &CallTreeModel, mode: FlameMode, what: &str) {
    let all = m
        .flame(&FlameQuery {
            mode,
            start: 0.0,
            end: f64::INFINITY,
            min_width: 0.0,
        })
        .unwrap();
    let ids: HashSet<u32> = all.box_id.iter().copied().collect();
    assert_eq!(
        ids.len(),
        all.box_id.len(),
        "{what}: duplicate box ids {:?}",
        all.box_id
    );
    let n = all.x1.len();
    for i in 0..n {
        assert!(all.x1[i] < all.x2[i], "{what}: empty box");
        if all.depth[i] == 0 {
            continue;
        }
        let parents: Vec<usize> = (0..n)
            .filter(|&p| {
                all.depth[p] + 1 == all.depth[i] && all.x1[p] <= all.x1[i] && all.x2[i] <= all.x2[p]
            })
            .collect();
        assert_eq!(parents.len(), 1, "{what}: box {i} has parents {parents:?}");
        let details = m.flame_box_details(mode, all.box_id[i]).unwrap().unwrap();
        assert_eq!(
            details.stack[details.stack.len() - 2].box_id,
            all.box_id[parents[0]],
            "{what}"
        );
    }
}

#[test]
fn left_heavy_boxes_never_overlap_parents_with_fractional_values() {
    let repro = br#"{"startTime":0,"endTime":81,"nodes":[{"id":1,"callFrame":{"functionName":"(root)"},"children":[2,4]},{"id":2,"callFrame":{"functionName":"f2"},"hitCount":4,"children":[3,7]},{"id":3,"callFrame":{"functionName":"f3"},"hitCount":4,"children":[]},{"id":4,"callFrame":{"functionName":"f4"},"hitCount":1,"children":[5]},{"id":5,"callFrame":{"functionName":"f5"},"hitCount":1,"children":[6]},{"id":6,"callFrame":{"functionName":"f6"},"hitCount":2,"children":[]},{"id":7,"callFrame":{"functionName":"f7"},"hitCount":3,"children":[]}]}"#;
    let m = CallTreeModel::from_cpu_profile(repro).unwrap();
    let f = m
        .flame(&FlameQuery {
            mode: FlameMode::LeftHeavy,
            start: 0.0,
            end: 1e9,
            min_width: 0.0,
        })
        .unwrap();
    assert_eq!(f.box_id, vec![0, 1, 2, 3, 4, 5]);
    assert_flame_nesting(&m, FlameMode::LeftHeavy, "repro");
}

#[test]
fn flame_nesting_property_on_random_profiles() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rand = move |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    for case in 0..2500 {
        let count = 2 + rand(30) as usize;
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); count + 1];
        for id in 2..=count {
            children[1 + rand(id as u64 - 1) as usize].push(id);
        }
        let legacy = case < 2000;
        let nodes: Vec<String> = (1..=count)
            .map(|id| {
                let name = if id == 1 {
                    "(root)".to_string()
                } else {
                    format!("f{}", rand(8))
                };
                let hit = if legacy && id > 1 {
                    format!(r#","hitCount":{}"#, rand(5))
                } else {
                    String::new()
                };
                format!(
                    r#"{{"id":{id},"callFrame":{{"functionName":"{name}"}},"children":{:?}{hit}}}"#,
                    children[id]
                )
            })
            .collect();
        let end = 1.0 + rand(1000) as f64 / 7.0;
        let samples = if legacy {
            String::new()
        } else {
            let k = 1 + rand(40) as usize;
            let ids: Vec<String> = (0..k)
                .map(|_| (1 + rand(count as u64)).to_string())
                .collect();
            let deltas: Vec<String> = (0..k)
                .map(|_| format!("{}", rand(100) as f64 / 3.0))
                .collect();
            format!(
                r#","samples":[{}],"timeDeltas":[{}]"#,
                ids.join(","),
                deltas.join(",")
            )
        };
        let json = format!(
            r#"{{"startTime":0.1,"endTime":{end}{samples},"nodes":[{}]}}"#,
            nodes.join(",")
        );
        let m = CallTreeModel::from_cpu_profile(json.as_bytes()).unwrap();
        assert_flame_nesting(&m, FlameMode::LeftHeavy, &json);
        if !legacy {
            assert_flame_nesting(&m, FlameMode::Chronological, &json);
        }
    }
}
