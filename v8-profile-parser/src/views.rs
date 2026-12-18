//! Tree views (top-down and bottom-up), filtering, sorting and paging.

use std::cell::OnceCell;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::rc::Rc;

use serde::Serialize;

use crate::fxhash::FxHashMap;
use crate::profile::{Profile, NONE};
use crate::Error;

/// Mirrors protocol `TreeView`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TreeView {
    /// Merged call tree from the roots down.
    TopDown = 0,
    /// Functions with self value at the root, callers below.
    BottomUp = 1,
}

impl TryFrom<u32> for TreeView {
    type Error = Error;
    fn try_from(v: u32) -> Result<Self, Error> {
        match v {
            0 => Ok(TreeView::TopDown),
            1 => Ok(TreeView::BottomUp),
            _ => Err(Error::InvalidArgument(format!("unknown tree view {v}"))),
        }
    }
}

/// Mirrors protocol `SortBy`. Self and Total sort descending, Name ascending
/// (case-insensitive). Ties are broken by total, self, name and finally row
/// id, so the order is fully deterministic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SortBy {
    SelfValue = 0,
    Total = 1,
    Name = 2,
}

impl TryFrom<u32> for SortBy {
    type Error = Error;
    fn try_from(v: u32) -> Result<Self, Error> {
        match v {
            0 => Ok(SortBy::SelfValue),
            1 => Ok(SortBy::Total),
            2 => Ok(SortBy::Name),
            _ => Err(Error::InvalidArgument(format!("unknown sort {v}"))),
        }
    }
}

/// Protocol `ITreeRow`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TreeRow {
    pub id: u32,
    pub location_id: u32,
    pub self_value: f64,
    pub total_value: f64,
    pub child_count: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matches: Option<bool>,
}

/// Protocol `ITreeChildrenResult`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ChildrenResult {
    pub rows: Vec<TreeRow>,
    pub total: u32,
}

/// Merged top-down tree. Rows are numbered in creation order, which follows
/// the node preorder, so a row's parent always has a smaller id. Children are
/// linked lists (`first_child` / `next_sibling`) in creation order. Built in
/// O(nodes); also the basis of the left-heavy flame.
#[derive(Debug)]
pub(crate) struct TopDownTree {
    pub loc: Vec<u32>,
    pub parent: Vec<u32>,
    pub self_value: Vec<f64>,
    pub total_value: Vec<f64>,
    pub child_count: Vec<u32>,
    first_child: Vec<u32>,
    next_sibling: Vec<u32>,
    pub roots: Vec<u32>,
}

/// Rows with more children than this get their children indexed in a hash
/// map instead of being searched linearly.
const LINEAR_CHILD_SEARCH: u32 = 16;

impl TopDownTree {
    /// One pass over the nodes in preorder maps each node to its merged row:
    /// the child of its parent's row with the same location.
    pub fn build(p: &Profile) -> TopDownTree {
        let n = p.node_count();
        // At most one row per node; the vectors are shrunk (in place) at the end.
        let mut t = TopDownTree {
            loc: Vec::with_capacity(n),
            parent: Vec::with_capacity(n),
            self_value: Vec::with_capacity(n),
            total_value: Vec::with_capacity(n),
            child_count: Vec::with_capacity(n),
            first_child: Vec::with_capacity(n),
            next_sibling: Vec::with_capacity(n),
            roots: Vec::new(),
        };
        let mut last_child: Vec<u32> = Vec::with_capacity(n);
        let mut row_of_node = vec![NONE; n];
        // (parent row or NONE, location) -> row, for roots and wide rows only.
        let mut indexed: FxHashMap<(u32, u32), u32> = FxHashMap::default();
        for i in 0..n {
            if p.is_virtual[i] {
                continue;
            }
            let par = p.parent[i];
            let parent_row = if par == NONE {
                NONE
            } else {
                row_of_node[par as usize]
            };
            let l = p.location[i];
            let wide =
                parent_row == NONE || t.child_count[parent_row as usize] > LINEAR_CHILD_SEARCH;
            let existing = if wide {
                indexed.get(&(parent_row, l)).copied()
            } else {
                let mut c = t.first_child[parent_row as usize];
                while c != NONE && t.loc[c as usize] != l {
                    c = t.next_sibling[c as usize];
                }
                (c != NONE).then_some(c)
            };
            let row = match existing {
                Some(r) => r,
                None => {
                    let r = t.loc.len() as u32;
                    t.loc.push(l);
                    t.parent.push(parent_row);
                    t.self_value.push(0.0);
                    t.total_value.push(0.0);
                    t.child_count.push(0);
                    t.first_child.push(NONE);
                    t.next_sibling.push(NONE);
                    last_child.push(NONE);
                    if parent_row == NONE {
                        t.roots.push(r);
                        indexed.insert((NONE, l), r);
                    } else {
                        let pr = parent_row as usize;
                        match last_child[pr] {
                            NONE => t.first_child[pr] = r,
                            last => t.next_sibling[last as usize] = r,
                        }
                        last_child[pr] = r;
                        t.child_count[pr] += 1;
                        if wide {
                            indexed.insert((parent_row, l), r);
                        } else if t.child_count[pr] > LINEAR_CHILD_SEARCH {
                            // Became wide: index all of its children.
                            let mut c = t.first_child[pr];
                            while c != NONE {
                                indexed.insert((parent_row, t.loc[c as usize]), c);
                                c = t.next_sibling[c as usize];
                            }
                        }
                    }
                    r
                }
            };
            // Nodes merged into a row share the same location path from the
            // root, so their subtrees are disjoint and totals simply add up.
            t.self_value[row as usize] += p.self_value[i];
            t.total_value[row as usize] += p.total_value[i];
            row_of_node[i] = row;
        }
        drop((row_of_node, last_child, indexed));
        t.loc.shrink_to_fit();
        t.parent.shrink_to_fit();
        t.self_value.shrink_to_fit();
        t.total_value.shrink_to_fit();
        t.child_count.shrink_to_fit();
        t.first_child.shrink_to_fit();
        t.next_sibling.shrink_to_fit();
        t
    }

    pub fn children(&self, r: u32) -> impl Iterator<Item = u32> + '_ {
        let mut c = self.first_child[r as usize];
        std::iter::from_fn(move || {
            (c != NONE).then(|| {
                let x = c;
                c = self.next_sibling[c as usize];
                x
            })
        })
    }
}
#[derive(Debug)]
struct BottomUpRow {
    loc: u32,
    parent: u32,
    self_value: f64,
    total_value: f64,
    child_count: u32,
    /// (n0, nk): `n0` is a node of the root function; `nk` its ancestor at
    /// this row's depth, whose location is this row's location. Empty for
    /// root rows, whose chains are `(n, n)` for every node of the location.
    chains: Vec<(u32, u32)>,
    children: Option<Vec<u32>>,
}

impl BottomUpRow {
    /// Calls `f` with each (n0, nk) chain until it returns true.
    fn any_chain(&self, p: &Profile, mut f: impl FnMut(u32, u32) -> bool) -> bool {
        if self.parent == NONE {
            p.nodes_of(self.loc).iter().any(|&n| f(n, n))
        } else {
            self.chains.iter().any(|&(n0, nk)| f(n0, nk))
        }
    }
}

/// Lazily expanded bottom-up (inverted) tree. A row for the caller path
/// `[L0, L1, .., Lk]` covers every node chain `n0 -> parent -> .. -> nk` with
/// those locations. Its self value is the self value of the `n0`s; its total
/// is the union of the `n0` subtrees (only outermost `n0`s are counted), so
/// recursion never double-counts.
#[derive(Debug, Default)]
pub(crate) struct BottomUp {
    rows: Vec<BottomUpRow>,
    roots: Option<Vec<u32>>,
    /// Per-location stamp used to count distinct caller locations.
    stamp: Vec<u32>,
    stamp_gen: u32,
}

impl BottomUp {
    /// Number of distinct locations among the parents of the given nodes.
    fn count_callers(&mut self, p: &Profile, nks: impl Iterator<Item = u32>) -> u32 {
        if self.stamp.len() != p.locations.len() {
            self.stamp = vec![0; p.locations.len()];
        }
        self.stamp_gen = self.stamp_gen.wrapping_add(1);
        if self.stamp_gen == 0 {
            self.stamp.fill(0);
            self.stamp_gen = 1;
        }
        let mut count = 0;
        for nk in nks {
            let par = p.parent[nk as usize];
            if par != NONE {
                let l = p.location[par as usize] as usize;
                if self.stamp[l] != self.stamp_gen {
                    self.stamp[l] = self.stamp_gen;
                    count += 1;
                }
            }
        }
        count
    }

    fn roots(&mut self, p: &Profile) -> &[u32] {
        if self.roots.is_none() {
            let mut roots = Vec::new();
            for loc in 0..p.locations.len() as u32 {
                let l = loc as usize;
                if p.loc_self[l] > 0.0 {
                    roots.push(self.rows.len() as u32);
                    let child_count = self.count_callers(p, p.nodes_of(loc).iter().copied());
                    self.rows.push(BottomUpRow {
                        loc,
                        parent: NONE,
                        self_value: p.loc_self[l],
                        total_value: p.loc_total[l],
                        child_count,
                        chains: Vec::new(),
                        children: None,
                    });
                }
            }
            self.roots = Some(roots);
        }
        self.roots.as_deref().unwrap()
    }

    fn expand(&mut self, p: &Profile, row: u32) -> &[u32] {
        if self.rows[row as usize].children.is_none() {
            let mut triples: Vec<(u32, u32, u32)> = Vec::new();
            self.rows[row as usize].any_chain(p, |n0, nk| {
                let par = p.parent[nk as usize];
                if par != NONE {
                    triples.push((p.location[par as usize], n0, par));
                }
                false
            });
            triples.sort_unstable();
            let mut children = Vec::new();
            let mut i = 0;
            while i < triples.len() {
                let loc = triples[i].0;
                let mut j = i;
                while j < triples.len() && triples[j].0 == loc {
                    j += 1;
                }
                let chains: Vec<(u32, u32)> =
                    triples[i..j].iter().map(|&(_, n0, nk)| (n0, nk)).collect();
                children.push(self.rows.len() as u32);
                let child_count = self.count_callers(p, chains.iter().map(|c| c.1));
                self.rows.push(BottomUpRow {
                    loc,
                    parent: row,
                    self_value: chains.iter().map(|c| p.self_value[c.0 as usize]).sum(),
                    // n0s are sorted, as `outermost_total` requires.
                    total_value: p.outermost_total_iter(chains.iter().map(|c| c.0)),
                    child_count,
                    chains,
                    children: None,
                });
                i = j;
            }
            self.rows[row as usize].children = Some(children);
        }
        self.rows[row as usize].children.as_deref().unwrap()
    }
}
/// Active filter: a per-location match mask plus lazily derived visibility.
#[derive(Debug)]
pub(crate) struct Filter {
    pub loc_match: Vec<bool>,
    pub match_count: usize,
    top_down_visible: OnceCell<Vec<bool>>,
    /// Per node: whether any strict ancestor (excluding virtual roots) matches.
    ancestor_matches: OnceCell<Vec<bool>>,
    /// Per bottom-up row: 0 = unknown, 1 = visible, 2 = hidden.
    bottom_up_visible: Vec<u8>,
}

impl Filter {
    pub fn new(loc_match: Vec<bool>) -> Filter {
        Filter {
            match_count: loc_match.iter().filter(|&&m| m).count(),
            loc_match,
            top_down_visible: OnceCell::new(),
            ancestor_matches: OnceCell::new(),
            bottom_up_visible: Vec::new(),
        }
    }

    /// Visible rows: matching, with a matching descendant, or with a matching
    /// ancestor (a matching row shows its whole subtree).
    fn top_down_visible(&self, t: &TopDownTree) -> &[bool] {
        self.top_down_visible.get_or_init(|| {
            let mut vis: Vec<bool> = t.loc.iter().map(|&l| self.loc_match[l as usize]).collect();
            for i in (0..vis.len()).rev() {
                if vis[i] && t.parent[i] != NONE {
                    vis[t.parent[i] as usize] = true;
                }
            }
            // Preorder: parents come first, so their flag is final.
            let mut under_match = vec![false; vis.len()];
            for i in 0..vis.len() {
                let par = t.parent[i];
                if par != NONE
                    && (under_match[par as usize] || self.loc_match[t.loc[par as usize] as usize])
                {
                    under_match[i] = true;
                    vis[i] = true;
                }
            }
            vis
        })
    }

    fn ancestor_matches(&self, p: &Profile) -> &[bool] {
        self.ancestor_matches.get_or_init(|| {
            let mut anc = vec![false; p.node_count()];
            for i in 0..anc.len() {
                let par = p.parent[i];
                if par != NONE {
                    anc[i] = anc[par as usize] || self.loc_match[p.location[par as usize] as usize];
                }
            }
            anc
        })
    }
}

/// All view state of a model.
#[derive(Debug, Default)]
pub(crate) struct Views {
    top_down: OnceCell<Rc<TopDownTree>>,
    bottom_up: BottomUp,
    pub filter: Option<Filter>,
    name_rank: OnceCell<Rc<Vec<u32>>>,
    sorted_cache: HashMap<(TreeView, u32, SortBy), Vec<u32>>,
}

const SORT_CACHE_LIMIT: usize = 128;

impl Views {
    pub fn top_down<'a>(&'a self, p: &Profile) -> &'a TopDownTree {
        self.top_down.get_or_init(|| Rc::new(TopDownTree::build(p)))
    }

    /// Fresh view state (no filter, nothing expanded) that reuses this one's
    /// immutable indices.
    pub fn share(&self, p: &Profile) -> Views {
        self.prepare(p);
        Views {
            top_down: self.top_down.clone(),
            name_rank: self.name_rank.clone(),
            ..Views::default()
        }
    }

    /// Builds the O(nodes) indices up front so that the first query is fast.
    pub fn prepare(&self, p: &Profile) {
        self.top_down(p);
        self.name_rank(p);
    }

    pub fn set_filter(&mut self, mask: Option<Vec<bool>>) -> usize {
        self.sorted_cache.clear();
        self.filter = mask.map(Filter::new);
        self.filter.as_ref().map_or(0, |f| f.match_count)
    }

    fn name_rank(&self, p: &Profile) -> &[u32] {
        self.name_rank.get_or_init(|| {
            Rc::new({
                let names = &p.locations.function_name;
                let lower: Vec<String> = names.iter().map(|n| n.to_lowercase()).collect();
                let mut order: Vec<u32> = (0..names.len() as u32).collect();
                order.sort_by(|&a, &b| {
                    lower[a as usize]
                        .cmp(&lower[b as usize])
                        .then_with(|| names[a as usize].cmp(&names[b as usize]))
                        .then(a.cmp(&b))
                });
                let mut rank = vec![0u32; names.len()];
                for (r, &l) in order.iter().enumerate() {
                    rank[l as usize] = r as u32;
                }
                rank
            })
        })
    }

    fn row(&self, p: &Profile, view: TreeView, id: u32) -> TreeRow {
        let (loc, self_value, total_value, child_count) = match view {
            TreeView::TopDown => {
                let t = self.top_down(p);
                let i = id as usize;
                (
                    t.loc[i],
                    t.self_value[i],
                    t.total_value[i],
                    t.child_count[i],
                )
            }
            TreeView::BottomUp => {
                let r = &self.bottom_up.rows[id as usize];
                (r.loc, r.self_value, r.total_value, r.child_count)
            }
        };
        TreeRow {
            id,
            location_id: loc,
            self_value,
            total_value,
            child_count,
            matches: self.filter.as_ref().map(|f| f.loc_match[loc as usize]),
        }
    }

    fn check_id(&self, p: &Profile, view: TreeView, id: u32) -> Result<(), Error> {
        let len = match view {
            TreeView::TopDown => self.top_down(p).loc.len(),
            TreeView::BottomUp => self.bottom_up.rows.len(),
        };
        if (id as usize) < len {
            Ok(())
        } else {
            Err(Error::InvalidArgument(format!("unknown row id {id}")))
        }
    }

    /// Unsorted children (unfiltered) of `parent` (NONE = roots).
    fn raw_children(&mut self, p: &Profile, view: TreeView, parent: u32) -> Vec<u32> {
        match view {
            TreeView::TopDown => {
                let t = self.top_down(p);
                if parent == NONE {
                    t.roots.clone()
                } else {
                    t.children(parent).collect()
                }
            }
            TreeView::BottomUp => {
                if parent == NONE {
                    self.bottom_up.roots(p).to_vec()
                } else {
                    self.bottom_up.expand(p, parent).to_vec()
                }
            }
        }
    }

    fn is_visible(&mut self, p: &Profile, view: TreeView, id: u32) -> bool {
        let Some(filter) = self.filter.as_mut() else {
            return true;
        };
        match view {
            TreeView::TopDown => {
                let t = self.top_down.get_or_init(|| Rc::new(TopDownTree::build(p)));
                filter.top_down_visible(t)[id as usize]
            }
            TreeView::BottomUp => {
                let rows = &self.bottom_up.rows;
                if filter.bottom_up_visible.len() < rows.len() {
                    filter.bottom_up_visible.resize(rows.len(), 0);
                }
                match filter.bottom_up_visible[id as usize] {
                    1 => true,
                    2 => false,
                    _ => {
                        let row = &rows[id as usize];
                        let under_match = || {
                            let mut cur = row.parent;
                            while cur != NONE {
                                let r = &rows[cur as usize];
                                if filter.loc_match[r.loc as usize] {
                                    return true;
                                }
                                cur = r.parent;
                            }
                            false
                        };
                        // Matching, under a matching row (whose whole subtree
                        // is shown), or with a matching caller further up.
                        let visible = filter.loc_match[row.loc as usize] || under_match() || {
                            let anc = filter.ancestor_matches(p);
                            row.any_chain(p, |_, nk| anc[nk as usize])
                        };
                        filter.bottom_up_visible[id as usize] = if visible { 1 } else { 2 };
                        visible
                    }
                }
            }
        }
    }

    fn sorted_children(
        &mut self,
        p: &Profile,
        view: TreeView,
        parent: u32,
        sort: SortBy,
    ) -> &[u32] {
        let key = (view, parent, sort);
        if !self.sorted_cache.contains_key(&key) {
            let mut ids = self.raw_children(p, view, parent);
            ids.retain(|&id| self.is_visible(p, view, id));
            let rank = self.name_rank(p);
            let mut keyed: Vec<(TreeRow, u32)> = ids
                .iter()
                .map(|&id| {
                    let row = self.row(p, view, id);
                    let r = rank[row.location_id as usize];
                    (row, r)
                })
                .collect();
            let by_total = |a: &TreeRow, b: &TreeRow| b.total_value.total_cmp(&a.total_value);
            let by_self = |a: &TreeRow, b: &TreeRow| b.self_value.total_cmp(&a.self_value);
            keyed.sort_by(|(a, ra), (b, rb)| {
                let primary = match sort {
                    SortBy::SelfValue => by_self(a, b).then_with(|| by_total(a, b)),
                    SortBy::Total => by_total(a, b).then_with(|| by_self(a, b)),
                    SortBy::Name => ra.cmp(rb).then_with(|| by_total(a, b)),
                };
                primary.then_with(|| ra.cmp(rb)).then(a.id.cmp(&b.id))
            });
            if self.sorted_cache.len() >= SORT_CACHE_LIMIT {
                self.sorted_cache.clear();
            }
            self.sorted_cache
                .insert(key, keyed.into_iter().map(|(r, _)| r.id).collect());
        }
        &self.sorted_cache[&key]
    }

    pub fn children(
        &mut self,
        p: &Profile,
        view: TreeView,
        parent: Option<u32>,
        sort: SortBy,
        offset: usize,
        limit: usize,
    ) -> Result<ChildrenResult, Error> {
        if view == TreeView::BottomUp {
            self.bottom_up.roots(p);
        }
        let parent = match parent {
            Some(id) => {
                self.check_id(p, view, id)?;
                id
            }
            None => NONE,
        };
        let ids = self.sorted_children(p, view, parent, sort);
        let total = ids.len() as u32;
        let page: Vec<u32> = ids.iter().skip(offset).take(limit).copied().collect();
        let rows = page.into_iter().map(|id| self.row(p, view, id)).collect();
        Ok(ChildrenResult { rows, total })
    }

    pub fn ancestors(&mut self, p: &Profile, view: TreeView, id: u32) -> Result<Vec<u32>, Error> {
        self.check_id(p, view, id)?;
        let mut chain = vec![id];
        let mut cur = id;
        loop {
            let par = match view {
                TreeView::TopDown => self.top_down(p).parent[cur as usize],
                TreeView::BottomUp => self.bottom_up.rows[cur as usize].parent,
            };
            if par == NONE {
                break;
            }
            chain.push(par);
            cur = par;
        }
        chain.reverse();
        Ok(chain)
    }
}

/// Compares two values descending with `total_cmp`.
pub(crate) fn desc(a: f64, b: f64) -> Ordering {
    b.total_cmp(&a)
}
