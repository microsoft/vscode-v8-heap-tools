//! Per-location statistics: totals, callers/callees and editor annotations.

use std::collections::HashMap;

use serde::Serialize;

use crate::path::basename;
use crate::profile::{Profile, NONE};
use crate::views::{desc, SortBy};

/// Protocol `ILocationStats`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LocationStats {
    pub location_id: u32,
    pub self_value: f64,
    /// Recursion-safe total.
    pub total_value: f64,
    /// Sum of `positionTicks` of the location's nodes (CPU only).
    pub ticks: f64,
}

/// Protocol `ICallerCalleeRow`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CallerCalleeRow {
    pub location_id: u32,
    pub self_value: f64,
    pub total_value: f64,
}

/// Protocol `IAnnotationRow`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AnnotationRow {
    pub location_id: u32,
    pub self_value: f64,
    pub total_value: f64,
    pub ticks: f64,
}

pub(crate) fn location_stats(p: &Profile, loc: u32) -> Option<LocationStats> {
    let l = loc as usize;
    (l < p.locations.len()).then(|| LocationStats {
        location_id: loc,
        self_value: p.loc_self[l],
        total_value: p.loc_total[l],
        ticks: p.loc_ticks[l],
    })
}

/// Aggregates (location, "head" node, self node) triples into rows. The total
/// of a row is the union of its head nodes' subtrees.
fn aggregate(
    p: &Profile,
    mut triples: Vec<(u32, u32, u32)>,
    sort: SortBy,
    limit: usize,
) -> Vec<CallerCalleeRow> {
    triples.sort_unstable();
    let mut rows = Vec::new();
    let mut i = 0;
    while i < triples.len() {
        let loc = triples[i].0;
        let mut j = i;
        while j < triples.len() && triples[j].0 == loc {
            j += 1;
        }
        let group = &triples[i..j];
        rows.push(CallerCalleeRow {
            location_id: loc,
            self_value: group.iter().map(|t| p.self_value[t.2 as usize]).sum(),
            total_value: p.outermost_total_iter(group.iter().map(|t| t.1)),
        });
        i = j;
    }
    let names = &p.locations.function_name;
    rows.sort_by(|a, b| {
        let by_total = desc(a.total_value, b.total_value);
        let by_self = desc(a.self_value, b.self_value);
        match sort {
            SortBy::SelfValue => by_self.then(by_total),
            SortBy::Total => by_total.then(by_self),
            SortBy::Name => names[a.location_id as usize]
                .to_lowercase()
                .cmp(&names[b.location_id as usize].to_lowercase())
                .then(by_total),
        }
        .then(a.location_id.cmp(&b.location_id))
    });
    rows.truncate(limit);
    rows
}

/// Callers of `loc`, aggregated by caller location: for caller `C`, self is
/// the self value of `loc` when called directly by `C`, and total is the value
/// of all samples whose stack contains `C -> loc` (each counted once).
pub(crate) fn callers(p: &Profile, loc: u32, sort: SortBy, limit: usize) -> Vec<CallerCalleeRow> {
    if loc as usize >= p.locations.len() {
        return Vec::new();
    }
    let triples = p
        .nodes_of(loc)
        .iter()
        .filter_map(|&n| {
            let par = p.parent[n as usize];
            (par != NONE).then(|| (p.location[par as usize], n, n))
        })
        .collect();
    aggregate(p, triples, sort, limit)
}

/// Callees of `loc`, aggregated by callee location: for callee `K`, self is
/// the self value of `K` when called directly by `loc`, and total is the value
/// of all samples whose stack contains `loc -> K` (each counted once).
pub(crate) fn callees(p: &Profile, loc: u32, sort: SortBy, limit: usize) -> Vec<CallerCalleeRow> {
    if loc as usize >= p.locations.len() {
        return Vec::new();
    }
    let triples = p
        .nodes_of(loc)
        .iter()
        .flat_map(|&n| p.children(n))
        .map(|c| (p.location[c as usize], c, c))
        .collect();
    aggregate(p, triples, sort, limit)
}

/// Index from basename (of `callFrame.url` and of the source path) to
/// locations.
#[derive(Debug)]
pub(crate) struct BasenameIndex(HashMap<String, Vec<u32>>);

impl BasenameIndex {
    pub fn build(p: &Profile) -> BasenameIndex {
        let mut map: HashMap<String, Vec<u32>> = HashMap::new();
        let t = &p.locations;
        for loc in 0..t.len() {
            let a = basename(&t.url[loc]);
            let b = t.src_path(loc).map(basename);
            for name in [Some(a), b.filter(|b| *b != a)].into_iter().flatten() {
                if !name.is_empty() {
                    map.entry(name.to_string()).or_default().push(loc as u32);
                }
            }
        }
        BasenameIndex(map)
    }

    pub fn annotations(&self, p: &Profile, name: &str) -> Vec<AnnotationRow> {
        self.0
            .get(basename(name))
            .map(|locs| {
                locs.iter()
                    .map(|&l| AnnotationRow {
                        location_id: l,
                        self_value: p.loc_self[l as usize],
                        total_value: p.loc_total[l as usize],
                        ticks: p.loc_ticks[l as usize],
                    })
                    .collect()
            })
            .unwrap_or_default()
    }
}
