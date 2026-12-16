//! Sorted, paged access to class groups, class members, edges and
//! retainers. Paging large lists is cheap: the first pages are produced by
//! partial selection (O(n)), and deeper pages from a cached full sort.

use std::{borrow::Cow, cmp::Ordering, collections::VecDeque};

use crate::{
    classes::Aggregates,
    snapshot::{EdgeType, HeapSnapshot},
    strings::js_cmp,
};

/// Sort orders, mirroring the protocol's `HeapSortBy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SortBy {
    /// Descending self size.
    SelfSize,
    /// Descending retained size.
    RetainedSize,
    /// Ascending name.
    Name,
    /// Descending member count (groups); retained size otherwise.
    Count,
    /// Ascending distance.
    Distance,
}

impl SortBy {
    pub fn from_index(i: u32) -> Option<Self> {
        Some(match i {
            0 => SortBy::SelfSize,
            1 => SortBy::RetainedSize,
            2 => SortBy::Name,
            3 => SortBy::Count,
            4 => SortBy::Distance,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ListKind {
    Groups,
    Members(u32),
    Children(u32),
    Retainers(u32),
}

/// Pages up to this deep are served by partial selection without caching.
const PARTIAL_LIMIT: usize = 2_000;
/// Lists up to this long are always fully sorted (and cached).
const SMALL_LIST: usize = 50_000;
const CACHE_ENTRIES: usize = 4;

/// Caches sort orders for paging. Call [`Pager::clear`] whenever the
/// aggregates it was used with change (e.g. a new filter).
#[derive(Default)]
pub struct Pager {
    cache: VecDeque<(ListKind, SortBy, Vec<u32>)>,
}

/// A page of results plus the total number of items.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Page<T> {
    pub items: Vec<T>,
    pub total: usize,
}

fn cached_page(
    cache: &mut VecDeque<(ListKind, SortBy, Vec<u32>)>,
    kind: ListKind,
    sort: SortBy,
    offset: usize,
    limit: usize,
) -> Option<Page<u32>> {
    let pos = cache
        .iter()
        .position(|(k, s, _)| *k == kind && *s == sort)?;
    let entry = cache.remove(pos)?;
    let total = entry.2.len();
    let items = slice(&entry.2, offset, limit);
    cache.push_front(entry);
    Some(Page { items, total })
}

fn page_of(
    cache: &mut VecDeque<(ListKind, SortBy, Vec<u32>)>,
    kind: ListKind,
    sort: SortBy,
    items: impl FnOnce() -> Vec<u32>,
    cmp: impl Fn(&u32, &u32) -> Ordering,
    offset: usize,
    limit: usize,
) -> Page<u32> {
    if let Some(page) = cached_page(cache, kind, sort, offset, limit) {
        return page;
    }
    sort_page(cache, kind, sort, items(), cmp, offset, limit)
}

fn sort_page(
    cache: &mut VecDeque<(ListKind, SortBy, Vec<u32>)>,
    kind: ListKind,
    sort: SortBy,
    mut v: Vec<u32>,
    cmp: impl Fn(&u32, &u32) -> Ordering,
    offset: usize,
    limit: usize,
) -> Page<u32> {
    let total = v.len();
    let want = offset.saturating_add(limit).min(total);
    if total > SMALL_LIST && want <= PARTIAL_LIMIT {
        if want == 0 {
            return Page {
                items: vec![],
                total,
            };
        }
        if want < total {
            v.select_nth_unstable_by(want - 1, &cmp);
            v.truncate(want);
        }
        v.sort_unstable_by(&cmp);
        return Page {
            items: slice(&v, offset, limit),
            total,
        };
    }
    v.sort_unstable_by(&cmp);
    let items = slice(&v, offset, limit);
    cache.push_front((kind, sort, v));
    cache.truncate(CACHE_ENTRIES);
    Page { items, total }
}

fn slice(v: &[u32], offset: usize, limit: usize) -> Vec<u32> {
    let start = offset.min(v.len());
    let end = offset.saturating_add(limit).min(v.len());
    v[start..end].to_vec()
}

/// Compares edge names like DevTools' `!edgeName` comparator: `__proto__`
/// last, string names before indices, indices numerically.
fn cmp_edge_names(s: &HeapSnapshot, a: u32, b: u32) -> Ordering {
    let (na, nb) = (s.edge_name(a), s.edge_name(b));
    match (na == "__proto__", nb == "__proto__") {
        (true, false) => return Ordering::Greater,
        (false, true) => return Ordering::Less,
        _ => {}
    }
    match (s.edge_has_string_name(a), s.edge_has_string_name(b)) {
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (true, true) => js_cmp(&na, &nb),
        (false, false) => {
            let pa = na.parse::<f64>().unwrap_or(f64::NAN);
            let pb = nb.parse::<f64>().unwrap_or(f64::NAN);
            pa.partial_cmp(&pb).unwrap_or_else(|| na.cmp(&nb))
        }
    }
}

/// Node ordering for a sort key. Ties are broken by node index.
fn cmp_nodes(s: &HeapSnapshot, sort: SortBy, a: u32, b: u32) -> Ordering {
    let ord = match sort {
        SortBy::SelfSize => s.self_size(b).cmp(&s.self_size(a)),
        SortBy::RetainedSize | SortBy::Count => s.retained_size(b).cmp(&s.retained_size(a)),
        SortBy::Distance => s
            .distance(a)
            .cmp(&s.distance(b))
            .then_with(|| s.retained_size(b).cmp(&s.retained_size(a))),
        SortBy::Name => js_cmp(&s.node_name(a), &s.node_name(b)),
    };
    ord.then(a.cmp(&b))
}

impl Pager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.cache.clear();
    }

    /// Class groups, as positions into `aggs.groups()`.
    pub fn class_groups(
        &mut self,
        s: &HeapSnapshot,
        aggs: &Aggregates,
        sort: SortBy,
        offset: usize,
        limit: usize,
    ) -> Page<u32> {
        let groups = aggs.groups();
        page_of(
            &mut self.cache,
            ListKind::Groups,
            sort,
            || (0..groups.len() as u32).collect(),
            |&a, &b| {
                let (ga, gb) = (&groups[a as usize], &groups[b as usize]);
                let o = match sort {
                    SortBy::SelfSize => gb.self_size.cmp(&ga.self_size),
                    SortBy::RetainedSize => gb.retained_size.cmp(&ga.retained_size),
                    SortBy::Count => gb.count.cmp(&ga.count),
                    SortBy::Distance => ga
                        .distance
                        .cmp(&gb.distance)
                        .then_with(|| gb.retained_size.cmp(&ga.retained_size)),
                    SortBy::Name => js_cmp(s.class_key_name(ga.key), s.class_key_name(gb.key)),
                };
                o.then(ga.key.cmp(&gb.key))
            },
            offset,
            limit,
        )
    }

    /// Members (node indices) of the group with the given key, or `None`
    /// if the group has no members.
    pub fn class_members(
        &mut self,
        s: &HeapSnapshot,
        aggs: &Aggregates,
        key: u32,
        sort: SortBy,
        offset: usize,
        limit: usize,
    ) -> Option<Page<u32>> {
        let g = aggs.group(key)?;
        let members = aggs.members(g);
        let kind = ListKind::Members(key);
        if sort != SortBy::Name {
            return Some(page_of(
                &mut self.cache,
                kind,
                sort,
                || members.to_vec(),
                |&a, &b| cmp_nodes(s, sort, a, b),
                offset,
                limit,
            ));
        }
        // Names can be expensive (cons strings, object previews), so they
        // are computed once per sort; the order is kept as positions into
        // `members`.
        let page = match cached_page(&mut self.cache, kind, sort, offset, limit) {
            Some(p) => p,
            None => {
                let names: Vec<Cow<'_, str>> = members.iter().map(|&n| s.node_name(n)).collect();
                sort_page(
                    &mut self.cache,
                    kind,
                    sort,
                    (0..members.len() as u32).collect(),
                    |&a, &b| js_cmp(&names[a as usize], &names[b as usize]).then(a.cmp(&b)),
                    offset,
                    limit,
                )
            }
        };
        Some(Page {
            items: page.items.iter().map(|&p| members[p as usize]).collect(),
            total: page.total,
        })
    }
    /// Outgoing visible edges of `node`, as edge indices.
    pub fn children(
        &mut self,
        s: &HeapSnapshot,
        node: u32,
        sort: SortBy,
        offset: usize,
        limit: usize,
    ) -> Page<u32> {
        page_of(
            &mut self.cache,
            ListKind::Children(node),
            sort,
            || s.visible_edges(node).collect(),
            |&a, &b| cmp_edges(s, sort, a, b, s.edge_target(a), s.edge_target(b)),
            offset,
            limit,
        )
    }

    /// All retainers of `node` (as retainer slots); weak edges sort last.
    pub fn retainers(
        &mut self,
        s: &HeapSnapshot,
        node: u32,
        sort: SortBy,
        offset: usize,
        limit: usize,
    ) -> Page<u32> {
        let is_weak = |slot: u32| s.edge_type(s.retainer_edge(slot)) == EdgeType::Weak;
        page_of(
            &mut self.cache,
            ListKind::Retainers(node),
            sort,
            || s.visible_retainers(node).collect(),
            |&a, &b| {
                is_weak(a)
                    .cmp(&is_weak(b))
                    .then_with(|| {
                        cmp_edges(
                            s,
                            sort,
                            s.retainer_edge(a),
                            s.retainer_edge(b),
                            s.retainer_node(a),
                            s.retainer_node(b),
                        )
                    })
                    .then(a.cmp(&b))
            },
            offset,
            limit,
        )
    }
}

fn cmp_edges(s: &HeapSnapshot, sort: SortBy, ea: u32, eb: u32, na: u32, nb: u32) -> Ordering {
    let o = match sort {
        SortBy::Name => {
            cmp_edge_names(s, ea, eb).then_with(|| s.retained_size(nb).cmp(&s.retained_size(na)))
        }
        SortBy::SelfSize => s
            .self_size(nb)
            .cmp(&s.self_size(na))
            .then_with(|| cmp_edge_names(s, ea, eb)),
        SortBy::RetainedSize | SortBy::Count => s
            .retained_size(nb)
            .cmp(&s.retained_size(na))
            .then_with(|| cmp_edge_names(s, ea, eb)),
        SortBy::Distance => s
            .distance(na)
            .cmp(&s.distance(nb))
            .then_with(|| cmp_edge_names(s, ea, eb)),
    };
    o.then(ea.cmp(&eb))
}

/// One node of a retainer graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetainerStep {
    /// The retaining node.
    pub node: u32,
    /// The node it retains (the queried node retains itself).
    pub retains: u32,
    /// The retaining edge, or `None` for the queried node.
    pub edge: Option<u32>,
    /// BFS depth (0 for the queried node).
    pub depth: u32,
}

/// Breadth-first search over retainers of `node`, following only essential
/// (dominator-relevant) edges and never entering the synthetic root. Each
/// node is reported once, at its shortest depth; at most `max_nodes` steps
/// (including the queried node) are returned.
pub fn retainer_graph(
    s: &HeapSnapshot,
    node: u32,
    max_depth: u32,
    max_nodes: usize,
) -> Vec<RetainerStep> {
    let mut out = Vec::new();
    if node as usize >= s.node_count() || max_nodes == 0 {
        return out;
    }
    let mut visited = std::collections::HashSet::new();
    visited.insert(node);
    out.push(RetainerStep {
        node,
        retains: node,
        edge: None,
        depth: 0,
    });
    let mut i = 0;
    while i < out.len() {
        let step = out[i];
        i += 1;
        if step.depth >= max_depth {
            continue;
        }
        for slot in s.retainers(step.node) {
            let src = s.retainer_node(slot);
            let e = s.retainer_edge(slot);
            if src == s.root_index() || !s.is_essential_edge(e) || !visited.insert(src) {
                continue;
            }
            if out.len() >= max_nodes {
                return out;
            }
            out.push(RetainerStep {
                node: src,
                retains: step.node,
                edge: Some(e),
                depth: step.depth + 1,
            });
        }
    }
    out
}
