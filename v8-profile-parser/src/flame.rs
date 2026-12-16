//! Flame chart boxes.
//!
//! Boxes are precomputed once per mode (lazily) in columnar arrays sorted by
//! (depth, x1); the box id is the index into those arrays. Children of a box
//! are a contiguous range on the next depth, so range + level-of-detail
//! queries walk down from the visible roots and never visit the children of
//! boxes that are too narrow (they're narrower still).

use serde::Serialize;

use crate::profile::{Profile, NONE};
use crate::views::TopDownTree;
use crate::Error;

const GC_FUNCTION: &str = "(garbage collector)";

/// Mirrors protocol `FlameMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlameMode {
    /// x is time. CPU profiles only.
    Chronological = 0,
    /// Merged call tree, children sorted by total value.
    LeftHeavy = 1,
}

impl TryFrom<u32> for FlameMode {
    type Error = Error;
    fn try_from(v: u32) -> Result<Self, Error> {
        match v {
            0 => Ok(FlameMode::Chronological),
            1 => Ok(FlameMode::LeftHeavy),
            _ => Err(Error::InvalidArgument(format!("unknown flame mode {v}"))),
        }
    }
}

/// Protocol `IFlameQuery`.
#[derive(Debug, Clone, Copy)]
pub struct FlameQuery {
    pub mode: FlameMode,
    pub start: f64,
    pub end: f64,
    pub min_width: f64,
}

/// Protocol `IFlameBoxes` (columnar, sorted by (depth, x1)).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FlameBoxes {
    pub x1: Vec<f64>,
    pub x2: Vec<f64>,
    pub depth: Vec<u16>,
    pub location_id: Vec<u32>,
    pub box_id: Vec<u32>,
    /// Set when a filter is active: 1 if the box's location matches.
    pub matches: Option<Vec<u8>>,
    /// Largest `depth` of any box in the whole graph (0-based; rows = maxDepth + 1).
    pub max_depth: u32,
    /// Total x extent of the graph.
    pub total: f64,
}

/// Protocol `IStackFrameInfo`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StackFrameInfo {
    pub location_id: u32,
    pub box_id: u32,
}

/// Protocol `IFlameBoxDetails`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FlameBoxDetails {
    pub box_id: u32,
    pub location_id: u32,
    pub x1: f64,
    pub x2: f64,
    pub depth: u32,
    pub self_value: f64,
    pub total_value: f64,
    /// Root (index 0) to this box.
    pub stack: Vec<StackFrameInfo>,
}

/// One precomputed box. `parent` and the `child_start..child_end` range are
/// box indices (within a depth while building, global once finished).
#[derive(Debug, Clone, Copy)]
struct FlameBox {
    x1: f64,
    x2: f64,
    self_value: f64,
    loc: u32,
    parent: u32,
    child_start: u32,
    child_end: u32,
    depth: u16,
}

#[derive(Debug, Default)]
struct Builder {
    levels: Vec<Vec<FlameBox>>,
}

impl Builder {
    /// Appends a box at `depth` (boxes must be pushed in x order per depth)
    /// and returns its index within the depth.
    fn push(
        &mut self,
        depth: usize,
        x1: f64,
        x2: f64,
        loc: u32,
        self_value: f64,
        parent: u32,
    ) -> u32 {
        if self.levels.len() <= depth {
            self.levels.resize_with(depth + 1, Vec::new);
        }
        let level = &mut self.levels[depth];
        let local = level.len() as u32;
        level.push(FlameBox {
            x1,
            x2,
            self_value,
            loc,
            parent,
            child_start: 0,
            child_end: 0,
            depth: depth as u16,
        });
        if parent != NONE {
            let up = &mut self.levels[depth - 1][parent as usize];
            if up.child_end == 0 {
                up.child_start = local;
            }
            up.child_end = local + 1;
        }
        local
    }

    fn get(&mut self, depth: usize, local: u32) -> &mut FlameBox {
        &mut self.levels[depth][local as usize]
    }

    fn finish(self, total: f64) -> FlameGraph {
        let mut depth_start = Vec::with_capacity(self.levels.len() + 1);
        let mut offset = 0u32;
        for level in &self.levels {
            depth_start.push(offset);
            offset += level.len() as u32;
        }
        depth_start.push(offset);
        let mut boxes = Vec::with_capacity(offset as usize);
        for (d, level) in self.levels.into_iter().enumerate() {
            let next = depth_start.get(d + 1).copied().unwrap_or(offset);
            let prev = if d > 0 { depth_start[d - 1] } else { 0 };
            boxes.extend(level.into_iter().map(|mut b| {
                if b.parent != NONE {
                    b.parent += prev;
                }
                b.child_end = next + b.child_end.max(b.child_start);
                b.child_start += next;
                b
            }));
        }
        FlameGraph {
            max_depth: depth_start.len().saturating_sub(2) as u32,
            boxes,
            depth_start,
            total,
        }
    }
}

/// Precomputed boxes for one flame mode, sorted by (depth, x1).
#[derive(Debug, Default)]
pub(crate) struct FlameGraph {
    boxes: Vec<FlameBox>,
    /// Box index range of each depth: `depth_start[d]..depth_start[d + 1]`.
    depth_start: Vec<u32>,
    max_depth: u32,
    total: f64,
}

impl FlameGraph {
    /// Chronological flame: consecutive samples sharing a stack prefix are
    /// merged. A sample that is only `(garbage collector)` is drawn on top of
    /// the previous sample's stack (as DevTools and the old `mergeColumns` do).
    pub fn chronological(p: &Profile) -> FlameGraph {
        let gc_locs: Vec<bool> = p
            .locations
            .function_name
            .iter()
            .map(|n| n == GC_FUNCTION)
            .collect();
        let mut b = Builder::default();
        // Open boxes from the root: (index within depth, location, node that opened it).
        let mut open: Vec<(u32, u32, u32)> = Vec::new();
        // Frames of the current sample not shared (by node) with `open`, leaf first.
        let mut tail: Vec<u32> = Vec::new();
        let mut prev_was_gc = false;
        let mut last_end = 0.0;
        let s = &p.samples;

        // Box ends are only written when a box closes.
        let close_from =
            |b: &mut Builder, open: &mut Vec<(u32, u32, u32)>, depth: usize, x2: f64| {
                for (d, &(local, _, _)) in open.iter().enumerate().skip(depth) {
                    b.get(d, local).x2 = x2;
                }
                open.truncate(depth);
            };

        for i in 0..s.node.len() {
            let dur = s.duration[i];
            if dur <= 0.0 {
                continue;
            }
            let x = s.start[i];
            let leaf = s.node[i];

            // Walk up until reaching a node that is already open at its depth:
            // everything above it is shared with the previous sample.
            tail.clear();
            let mut shared = 0;
            if !p.is_virtual[leaf as usize] {
                let mut n = leaf;
                while n != NONE {
                    let d = p.depth[n as usize] as usize;
                    if d < open.len() && open[d].2 == n {
                        shared = d + 1;
                        break;
                    }
                    tail.push(n);
                    n = p.parent[n as usize];
                }
            }

            let is_gc =
                shared == 0 && tail.len() == 1 && gc_locs[p.location[tail[0] as usize] as usize];
            if is_gc && !open.is_empty() {
                // GC has no stack of its own: draw it on top of the previous frame.
                if !prev_was_gc {
                    let d = open.len();
                    let parent = open[d - 1].0;
                    let loc = p.location[tail[0] as usize];
                    open.push((b.push(d, x, x + dur, loc, 0.0, parent), loc, tail[0]));
                }
                prev_was_gc = true;
            } else {
                prev_was_gc = is_gc;
                // Frames below the shared part may still merge by location.
                let mut common = shared;
                while let Some(&n) = tail.last() {
                    match open.get(common) {
                        Some(&(_, loc, _)) if loc == p.location[n as usize] => {
                            tail.pop();
                            common += 1;
                        }
                        _ => break,
                    }
                }
                close_from(&mut b, &mut open, common, last_end);
                for &n in tail.iter().rev() {
                    let d = open.len();
                    if d > u16::MAX as usize {
                        break;
                    }
                    let parent = if d == 0 { NONE } else { open[d - 1].0 };
                    let loc = p.location[n as usize];
                    open.push((b.push(d, x, x + dur, loc, 0.0, parent), loc, n));
                }
            }
            if let Some(&(leaf_box, _, _)) = open.last() {
                b.get(open.len() - 1, leaf_box).self_value += dur;
            }
            last_end = x + dur;
        }
        close_from(&mut b, &mut open, 0, last_end);
        b.finish(p.total)
    }

    /// Left-heavy flame from the merged top-down tree. Children are sorted by
    /// total descending; a node's self value is laid out like a virtual child
    /// placed before the first child smaller than it (`buildLeftHeavyColumns`).
    pub fn left_heavy(t: &TopDownTree) -> FlameGraph {
        let by_total = |a: &u32, b: &u32| {
            t.total_value[*b as usize]
                .total_cmp(&t.total_value[*a as usize])
                .then(t.loc[*a as usize].cmp(&t.loc[*b as usize]))
                .then(a.cmp(b))
        };
        let mut roots = t.roots.clone();
        roots.sort_by(by_total);
        let mut b = Builder::default();
        let mut stack: Vec<(u32, f64, usize, u32)> = Vec::new();
        let mut x = 0.0;
        for &r in &roots {
            stack.push((r, x, 0, NONE));
            x += t.total_value[r as usize].max(0.0);
        }
        let total = x;
        stack.reverse();
        let mut children: Vec<u32> = Vec::new();
        while let Some((r, x, depth, parent)) = stack.pop() {
            let ri = r as usize;
            let tot = t.total_value[ri];
            if tot <= 0.0 || depth > u16::MAX as usize {
                continue;
            }
            let local = b.push(depth, x, x + tot, t.loc[ri], t.self_value[ri], parent);
            children.clear();
            children.extend(t.children(r));
            children.sort_by(by_total);
            let self_value = t.self_value[ri];
            let mut added_self = self_value <= 0.0;
            let mut cursor = x;
            let first = stack.len();
            for &c in &children {
                let ct = t.total_value[c as usize];
                if !added_self && self_value > ct {
                    cursor += self_value;
                    added_self = true;
                }
                stack.push((c, cursor, depth + 1, local));
                cursor += ct.max(0.0);
            }
            stack[first..].reverse();
        }
        b.finish(total)
    }

    /// Ids of the boxes overlapping `[start, end)` that are at least
    /// `min_width` wide, sorted by (depth, x1).
    pub fn query_ids(&self, start: f64, end: f64, min_width: f64) -> Vec<u32> {
        let mut out = Vec::new();
        if self.boxes.is_empty() || end <= start {
            return out;
        }
        let mut level: Vec<u32> = Vec::new();
        self.scan(
            self.depth_start[0],
            self.depth_start[1],
            start,
            end,
            min_width,
            &mut level,
        );
        let mut next = Vec::new();
        while !level.is_empty() {
            next.clear();
            for &b in &level {
                let b = &self.boxes[b as usize];
                self.scan(b.child_start, b.child_end, start, end, min_width, &mut next);
            }
            out.extend_from_slice(&level);
            std::mem::swap(&mut level, &mut next);
        }
        out
    }

    /// Pushes boxes from the x-sorted range `lo..hi` that overlap the range and
    /// are wide enough.
    fn scan(&self, lo: u32, hi: u32, start: f64, end: f64, min_width: f64, out: &mut Vec<u32>) {
        let range = &self.boxes[lo as usize..hi as usize];
        let first = range.partition_point(|b| b.x2 <= start);
        for (i, b) in range.iter().enumerate().skip(first) {
            if b.x1 >= end {
                break;
            }
            if b.x2 - b.x1 >= min_width {
                out.push(lo + i as u32);
            }
        }
    }

    pub fn query(&self, q: &FlameQuery, loc_match: Option<&[bool]>) -> FlameBoxes {
        let ids = self.query_ids(q.start, q.end, q.min_width.max(0.0));
        let boxes = || ids.iter().map(|&i| &self.boxes[i as usize]);
        let mut out = FlameBoxes {
            x1: boxes().map(|b| b.x1).collect(),
            x2: boxes().map(|b| b.x2).collect(),
            depth: boxes().map(|b| b.depth).collect(),
            location_id: boxes().map(|b| b.loc).collect(),
            matches: loc_match.map(|m| boxes().map(|b| m[b.loc as usize] as u8).collect()),
            box_id: Vec::new(),
            max_depth: self.max_depth,
            total: self.total,
        };
        out.box_id = ids;
        out
    }

    pub fn details(&self, box_id: u32) -> Option<FlameBoxDetails> {
        let b = self.boxes.get(box_id as usize)?;
        let mut stack = Vec::new();
        let mut cur = box_id;
        while cur != NONE {
            let c = &self.boxes[cur as usize];
            stack.push(StackFrameInfo {
                location_id: c.loc,
                box_id: cur,
            });
            cur = c.parent;
        }
        stack.reverse();
        Some(FlameBoxDetails {
            box_id,
            location_id: b.loc,
            x1: b.x1,
            x2: b.x2,
            depth: b.depth as u32,
            self_value: b.self_value,
            total_value: b.x2 - b.x1,
            stack,
        })
    }
}
