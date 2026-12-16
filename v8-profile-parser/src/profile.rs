//! The normalized profile: nodes renumbered in DFS preorder, per-node values,
//! chronological samples (CPU) and per-location aggregates.
//!
//! Preorder numbering means the subtree of node `n` is exactly the index range
//! `n..end[n]`, which makes recursion-safe totals a linear sweep: of a sorted
//! set of nodes, only the "outermost" ones (not inside the subtree of a prior
//! one) contribute their total.

use crate::cpu_stream::{CpuProfileStream, RawCpuProfile};
use crate::fxhash::FxHashMap;
use crate::locations::{LocationBuilder, LocationTable};
use crate::parse;
use crate::Error;

pub(crate) const NONE: u32 = u32::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfileKind {
    Cpu,
    Heap,
}

/// Chronologically sorted samples of a CPU profile. Times are µs relative to
/// the profile's `startTime`.
#[derive(Debug, Default)]
pub(crate) struct Samples {
    pub node: Vec<u32>,
    pub start: Vec<f64>,
    pub duration: Vec<f64>,
}

#[derive(Debug)]
pub(crate) struct Profile {
    pub kind: ProfileKind,
    pub locations: LocationTable,
    pub root_path: Option<String>,
    pub start_time: f64,
    pub end_time: f64,
    /// Info total: duration (CPU) or total sampled bytes (heap).
    pub total: f64,
    pub raw_sample_count: usize,
    pub samples: Samples,

    // Per node, in preorder.
    pub location: Vec<u32>,
    /// Parent node, or NONE for view roots (children of a virtual root).
    pub parent: Vec<u32>,
    pub end: Vec<u32>,
    pub self_value: Vec<f64>,
    pub total_value: Vec<f64>,
    /// Whether the node is a synthetic `(root)` that views skip.
    pub is_virtual: Vec<bool>,
    /// Depth in the views (0 for view roots).
    pub depth: Vec<u32>,

    // Per location.
    pub loc_nodes_offsets: Vec<u32>,
    pub loc_nodes: Vec<u32>,
    pub loc_self: Vec<f64>,
    pub loc_total: Vec<f64>,
    pub loc_ticks: Vec<f64>,
}

/// Maps CDP node ids to raw node indices (first occurrence wins). Uses a
/// dense table when ids are small, as they are in practice.
enum IdMap {
    Dense { min: i64, index: Vec<u32> },
    Sparse(FxHashMap<i64, u32>),
}

impl IdMap {
    fn new(len: usize, id_at: impl Fn(usize) -> i64) -> IdMap {
        if len == 0 {
            return IdMap::Dense {
                min: 0,
                index: Vec::new(),
            };
        }
        let (min, max) = (0..len).fold((i64::MAX, i64::MIN), |(lo, hi), i| {
            let id = id_at(i);
            (lo.min(id), hi.max(id))
        });
        let span = max.abs_diff(min);
        if span < (len as u64) * 4 + 1024 {
            let mut index = vec![NONE; span as usize + 1];
            for i in (0..len).rev() {
                index[(id_at(i) - min) as usize] = i as u32;
            }
            IdMap::Dense { min, index }
        } else {
            let mut map = FxHashMap::default();
            for i in 0..len {
                map.entry(id_at(i)).or_insert(i as u32);
            }
            IdMap::Sparse(map)
        }
    }

    fn get(&self, id: i64) -> Option<u32> {
        match self {
            IdMap::Dense { min, index } => {
                let off = id.checked_sub(*min)?;
                usize::try_from(off)
                    .ok()
                    .and_then(|o| index.get(o))
                    .copied()
                    .filter(|&i| i != NONE)
            }
            IdMap::Sparse(map) => map.get(&id).copied(),
        }
    }
}

/// Raw node data gathered from either format before renumbering.
struct RawTree {
    location: Vec<u32>,
    /// Children edges in CSR form, indexed by raw node index.
    child_offsets: Vec<u32>,
    children: Vec<u32>,
    roots: Vec<u32>,
}

impl RawTree {
    fn from_edges(location: Vec<u32>, edges: &[(u32, u32)], has_parent: &[bool]) -> RawTree {
        let n = location.len();
        let mut child_offsets = vec![0u32; n + 1];
        for &(p, _) in edges {
            child_offsets[p as usize + 1] += 1;
        }
        for i in 0..n {
            child_offsets[i + 1] += child_offsets[i];
        }
        let mut fill = child_offsets.clone();
        let mut children = vec![0u32; edges.len()];
        for &(p, c) in edges {
            children[fill[p as usize] as usize] = c;
            fill[p as usize] += 1;
        }
        let roots = (0..n as u32).filter(|&i| !has_parent[i as usize]).collect();
        RawTree {
            location,
            child_offsets,
            children,
            roots,
        }
    }

    /// Returns the raw indices in DFS preorder plus the raw->preorder map.
    /// Nodes reachable twice (malformed input) are visited once; nodes not
    /// reachable from a root are dropped.
    fn preorder(&self) -> (Vec<u32>, Vec<u32>) {
        let n = self.location.len();
        let mut pre_of_raw = vec![NONE; n];
        let mut order = Vec::with_capacity(n);
        let mut stack: Vec<u32> = Vec::new();
        for &r in &self.roots {
            stack.push(r);
            while let Some(i) = stack.pop() {
                if pre_of_raw[i as usize] != NONE {
                    continue;
                }
                pre_of_raw[i as usize] = order.len() as u32;
                order.push(i);
                let (s, e) = (
                    self.child_offsets[i as usize] as usize,
                    self.child_offsets[i as usize + 1] as usize,
                );
                stack.extend(self.children[s..e].iter().rev());
            }
        }
        (order, pre_of_raw)
    }
}

impl Profile {
    pub fn from_cpu_profile(bytes: &[u8]) -> Result<Profile, Error> {
        Self::from_raw_cpu_profile(CpuProfileStream::parse(bytes)?)
    }

    pub fn from_raw_cpu_profile(raw: RawCpuProfile) -> Result<Profile, Error> {
        let RawCpuProfile {
            nodes,
            start_time,
            end_time,
            samples: raw_samples,
            time_deltas,
            vscode,
        } = raw;
        let n = nodes.len();
        let mut locs = LocationBuilder::new(vscode.as_ref());
        let root_path = locs.root_path().map(str::to_string);

        let ids = IdMap::new(n, |i| nodes.nodes[i].id);
        // Frames are already deduplicated: resolve each once, unless a node
        // carries its own `$vscode` location id.
        let mut frame_location = vec![NONE; nodes.frames.frames.len()];
        let mut location_ids = nodes.location_ids.iter().peekable();
        let location: Vec<u32> = (0..n)
            .map(|i| {
                let f = nodes.nodes[i].frame as usize;
                let cf = &nodes.frames.frames[f];
                match location_ids.next_if(|(node, _)| *node as usize == i) {
                    Some(&(_, id)) => locs.resolve(Some(id), cf),
                    None => {
                        if frame_location[f] == NONE {
                            frame_location[f] = locs.resolve(None, cf);
                        }
                        frame_location[f]
                    }
                }
            })
            .collect();
        drop(frame_location);

        // Support both `children` and `parent` encodings.
        let tree = {
            let mut has_parent = vec![false; n];
            let mut edges: Vec<(u32, u32)> =
                Vec::with_capacity(nodes.children.len() + nodes.parents.len());
            let mut add_edge = |p: u32, c: u32| {
                if p != c && !has_parent[c as usize] {
                    has_parent[c as usize] = true;
                    edges.push((p, c));
                }
            };
            for i in 0..n {
                for &child in nodes.children_of(i) {
                    if let Some(c) = ids.get(child) {
                        add_edge(i as u32, c);
                    }
                }
            }
            for &(i, p) in &nodes.parents {
                if let Some(p) = ids.get(p) {
                    add_edge(p, i);
                }
            }
            RawTree::from_edges(location, &edges, &has_parent)
        };
        let (order, pre_of_raw) = tree.preorder();

        let duration = end_time - start_time;
        let mut self_value = vec![0.0; order.len()];
        let raw_sample_count = raw_samples.as_ref().map_or(0, Vec::len);
        let samples = match (raw_samples, time_deltas) {
            (Some(s), Some(d)) if !s.is_empty() => {
                let samples = compute_samples(&s, &d, start_time, end_time, |id| {
                    ids.get(id)
                        .map(|i| pre_of_raw[i as usize])
                        .filter(|&p| p != NONE)
                });
                for (&n, &d) in samples.node.iter().zip(&samples.duration) {
                    self_value[n as usize] += d;
                }
                samples
            }
            _ => {
                // Legacy profiles without samples: spread the duration over hit counts.
                let hits: f64 = nodes.nodes.iter().map(|n| n.hit_count as f64).sum();
                if hits > 0.0 {
                    for (pre, &r) in order.iter().enumerate() {
                        self_value[pre] =
                            nodes.nodes[r as usize].hit_count as f64 * duration / hits;
                    }
                }
                Samples::default()
            }
        };
        drop(ids);
        let total = duration.max(
            samples
                .start
                .last()
                .map_or(0.0, |s| s + samples.duration.last().unwrap()),
        );

        let node_ticks: Vec<f64> = order
            .iter()
            .map(|&r| nodes.nodes[r as usize].ticks as f64)
            .collect();
        let is_root_name: Vec<bool> = order
            .iter()
            .map(|&r| nodes.call_frame(r as usize).function_name == "(root)")
            .collect();
        let locations = locs.finish();
        // The raw nodes aren't needed past this point.
        drop(vscode);
        drop(nodes);

        let mut p = Profile::assemble(
            ProfileKind::Cpu,
            locations,
            &tree,
            &order,
            &pre_of_raw,
            self_value,
            &is_root_name,
            &node_ticks,
        );
        p.root_path = root_path;
        p.start_time = start_time;
        p.end_time = end_time;
        p.total = total;
        p.raw_sample_count = raw_sample_count;
        p.samples = samples;
        Ok(p)
    }
    pub fn from_heap_profile(bytes: &[u8]) -> Result<Profile, Error> {
        let raw = parse::parse_heap_profile(bytes)?;
        let mut locs = LocationBuilder::new(raw.vscode.as_ref());
        let root_path = locs.root_path().map(str::to_string);

        // The parser already flattened the tree in preorder.
        let nodes = &raw.head;
        let edges: Vec<(u32, u32)> = (0..nodes.len() as u32)
            .filter(|&i| nodes.parent[i as usize] != NONE)
            .map(|i| (nodes.parent[i as usize], i))
            .collect();
        let has_parent: Vec<bool> = nodes.parent.iter().map(|&p| p != NONE).collect();
        let location: Vec<u32> = (0..nodes.len())
            .map(|i| locs.resolve(nodes.location_id[i], &nodes.call_frame[i]))
            .collect();
        let tree = RawTree::from_edges(location, &edges, &has_parent);
        let (order, pre_of_raw) = tree.preorder();
        let self_value: Vec<f64> = order.iter().map(|&r| nodes.self_size[r as usize]).collect();
        let is_root_name: Vec<bool> = order
            .iter()
            .map(|&r| nodes.call_frame[r as usize].function_name == "(root)")
            .collect();
        let node_ticks = vec![0.0; order.len()];

        let mut p = Profile::assemble(
            ProfileKind::Heap,
            locs.finish(),
            &tree,
            &order,
            &pre_of_raw,
            self_value,
            &is_root_name,
            &node_ticks,
        );
        p.total = p.self_value.iter().sum();
        p.root_path = root_path;
        p.raw_sample_count = raw.samples.len();
        Ok(p)
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble(
        kind: ProfileKind,
        locations: LocationTable,
        tree: &RawTree,
        order: &[u32],
        pre_of_raw: &[u32],
        self_value: Vec<f64>,
        is_root_name: &[bool],
        node_ticks: &[f64],
    ) -> Profile {
        let n = order.len();
        let mut location = Vec::with_capacity(n);
        let mut parent = vec![NONE; n];
        for (pre, &r) in order.iter().enumerate() {
            location.push(tree.location[r as usize]);
            let (s, e) = (
                tree.child_offsets[r as usize] as usize,
                tree.child_offsets[r as usize + 1] as usize,
            );
            for &c in &tree.children[s..e] {
                let cp = pre_of_raw[c as usize] as usize;
                // A child visited first via another (malformed) path keeps that parent.
                if cp > pre && parent[cp] == NONE {
                    parent[cp] = pre as u32;
                }
            }
        }

        // Subtree sizes and totals by reverse preorder accumulation.
        let mut end: Vec<u32> = (1..=n as u32).collect();
        let mut total_value = self_value.clone();
        for i in (1..n).rev() {
            let p = parent[i];
            if p != NONE {
                end[p as usize] = end[p as usize].max(end[i]);
                total_value[p as usize] += total_value[i];
            }
        }

        let mut is_virtual = vec![false; n];
        let tree_roots: Vec<usize> = (0..n).filter(|&i| parent[i] == NONE).collect();
        for i in tree_roots {
            if is_root_name[i] && self_value[i] == 0.0 {
                is_virtual[i] = true;
                let mut c = i as u32 + 1;
                while c < end[i] {
                    parent[c as usize] = NONE;
                    c = end[c as usize];
                }
            }
        }
        let mut depth = vec![0u32; n];
        for i in 0..n {
            if parent[i] != NONE {
                depth[i] = depth[parent[i] as usize] + 1;
            }
        }

        // Nodes per location (sorted by preorder), excluding virtual nodes.
        let loc_count = locations.len();
        let mut loc_nodes_offsets = vec![0u32; loc_count + 1];
        for i in 0..n {
            if !is_virtual[i] {
                loc_nodes_offsets[location[i] as usize + 1] += 1;
            }
        }
        for l in 0..loc_count {
            loc_nodes_offsets[l + 1] += loc_nodes_offsets[l];
        }
        let mut fill = loc_nodes_offsets.clone();
        let mut loc_nodes = vec![0u32; loc_nodes_offsets[loc_count] as usize];
        let mut loc_self = vec![0.0; loc_count];
        let mut loc_ticks = vec![0.0; loc_count];
        for i in 0..n {
            if is_virtual[i] {
                continue;
            }
            let l = location[i] as usize;
            loc_nodes[fill[l] as usize] = i as u32;
            fill[l] += 1;
            loc_self[l] += self_value[i];
            loc_ticks[l] += node_ticks[i];
        }

        let mut p = Profile {
            kind,
            locations,
            root_path: None,
            start_time: 0.0,
            end_time: 0.0,
            total: 0.0,
            raw_sample_count: 0,
            samples: Samples::default(),
            location,
            parent,
            end,
            self_value,
            total_value,
            is_virtual,
            depth,
            loc_nodes_offsets,
            loc_nodes,
            loc_self,
            loc_total: Vec::new(),
            loc_ticks,
        };
        p.loc_total = (0..loc_count)
            .map(|l| p.outermost_total(p.nodes_of(l as u32)))
            .collect();
        p
    }

    pub fn node_count(&self) -> usize {
        self.location.len()
    }

    /// Nodes with the given location, in preorder.
    pub fn nodes_of(&self, loc: u32) -> &[u32] {
        let (s, e) = (
            self.loc_nodes_offsets[loc as usize] as usize,
            self.loc_nodes_offsets[loc as usize + 1] as usize,
        );
        &self.loc_nodes[s..e]
    }

    /// Children of a node in preorder.
    pub fn children(&self, n: u32) -> impl Iterator<Item = u32> + '_ {
        let end = self.end[n as usize];
        let mut c = n + 1;
        std::iter::from_fn(move || {
            (c < end).then(|| {
                let r = c;
                c = self.end[c as usize];
                r
            })
        })
    }

    /// Recursion-safe total of a set of nodes sorted by preorder: nodes inside
    /// the subtree of an earlier node in the set are skipped, so every sample
    /// is counted at most once.
    pub fn outermost_total(&self, sorted_nodes: &[u32]) -> f64 {
        self.outermost_total_iter(sorted_nodes.iter().copied())
    }

    pub fn outermost_total_iter(&self, sorted_nodes: impl Iterator<Item = u32>) -> f64 {
        let mut covered_until = 0u32;
        let mut sum = 0.0;
        for n in sorted_nodes {
            if n >= covered_until {
                sum += self.total_value[n as usize];
                covered_until = self.end[n as usize];
            }
        }
        sum
    }
}

/// Computes chronological sample times.
///
/// Matches the existing vscode-js-profile-core semantics: `timeDeltas[0]` is
/// the gap before the first sample and sample `i` lasts until sample `i + 1`
/// (i.e. `timeDeltas[i + 1]`), with the last sample lasting until `endTime`.
/// Like DevTools, samples are stably sorted by timestamp first, so the
/// negative deltas found in some Chrome traces don't produce negative times.
fn compute_samples(
    ids: &[i64],
    deltas: &[f64],
    start_time: f64,
    end_time: f64,
    resolve: impl Fn(i64) -> Option<u32>,
) -> Samples {
    let n = ids.len();
    let mut timestamps = Vec::with_capacity(n);
    let mut t = 0.0;
    for i in 0..n {
        t += deltas.get(i).copied().unwrap_or(0.0);
        timestamps.push(t);
    }
    let mut order: Vec<usize> = (0..n).collect();
    if timestamps.windows(2).any(|w| w[1] < w[0]) {
        order.sort_by(|&a, &b| timestamps[a].total_cmp(&timestamps[b]));
    }
    let duration = end_time - start_time;
    let mut out = Samples::default();
    for (k, &i) in order.iter().enumerate() {
        let Some(node) = resolve(ids[i]) else {
            continue;
        };
        let start = timestamps[i];
        let next = order.get(k + 1).map_or(duration, |&j| timestamps[j]);
        out.node.push(node);
        out.start.push(start);
        out.duration.push((next - start).max(0.0));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_times_follow_existing_semantics() {
        let s = compute_samples(&[0, 0, 0], &[200.0, 400.0, 500.0], 0.0, 1100.0, |_| Some(0));
        assert_eq!(s.start, vec![200.0, 600.0, 1100.0]);
        assert_eq!(s.duration, vec![400.0, 500.0, 0.0]);
    }

    #[test]
    fn out_of_order_samples_are_sorted() {
        let s = compute_samples(&[1, 2, 3], &[10.0, 20.0, -5.0], 0.0, 40.0, |id| {
            Some(id as u32)
        });
        assert_eq!(s.node, vec![1, 3, 2]);
        assert_eq!(s.start, vec![10.0, 25.0, 30.0]);
        assert_eq!(s.duration, vec![15.0, 5.0, 10.0]);
    }
}
