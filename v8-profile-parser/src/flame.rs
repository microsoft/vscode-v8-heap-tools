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

/// One precomputed box (32 bytes). Its depth is implied by the level that
/// stores it. Boxes at one depth don't overlap and are sorted by x, and each
/// box lies within its parent, so parents and children are found by binary
/// search instead of being stored.
#[derive(Debug, Clone, Copy)]
struct FlameBox {
    x1: f64,
    x2: f64,
    self_value: f64,
    loc: u32,
}

#[derive(Debug, Default)]
struct Builder {
    levels: Vec<Vec<FlameBox>>,
}

impl Builder {
    /// Appends a box at `depth` (boxes must be pushed in x order per depth,
    /// inside their parent's range) and returns its index within the depth.
    fn push(&mut self, depth: usize, x1: f64, x2: f64, loc: u32, self_value: f64) -> u32 {
        if self.levels.len() <= depth {
            self.levels.resize_with(depth + 1, Vec::new);
        }
        let level = &mut self.levels[depth];
        level.push(FlameBox {
            x1,
            x2,
            self_value,
            loc,
        });
        level.len() as u32 - 1
    }

    fn get(&mut self, depth: usize, local: u32) -> &mut FlameBox {
        &mut self.levels[depth][local as usize]
    }

    fn finish(mut self, total: f64) -> FlameGraph {
        let mut depth_start = Vec::with_capacity(self.levels.len() + 1);
        let mut offset = 0u32;
        for level in &mut self.levels {
            level.shrink_to_fit();
            depth_start.push(offset);
            offset += level.len() as u32;
        }
        depth_start.push(offset);
        FlameGraph {
            max_depth: self.levels.len().saturating_sub(1) as u32,
            levels: self.levels,
            depth_start,
            total,
        }
    }
}

/// Precomputed boxes for one flame mode. The box id of `levels[d][i]` is
/// `depth_start[d] + i`, so ids are ordered by (depth, x1).
#[derive(Debug, Default)]
pub(crate) struct FlameGraph {
    levels: Vec<Vec<FlameBox>>,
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
                    let loc = p.location[tail[0] as usize];
                    open.push((b.push(d, x, x + dur, loc, 0.0), loc, tail[0]));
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
                // Close at the new sample's start: `last_end` (start + duration
                // of the previous sample) can differ from it by an ulp, which
                // would let boxes at one depth overlap.
                close_from(&mut b, &mut open, common, x);
                for &n in tail.iter().rev() {
                    let d = open.len();
                    if d > u16::MAX as usize {
                        break;
                    }
                    let loc = p.location[n as usize];
                    open.push((b.push(d, x, x + dur, loc, 0.0), loc, n));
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
        // (row, x1, x2, depth). A child's extent is computed by its parent
        // and clamped to the parent's x2, so rounding in the running cursor
        // can never make a box stick out of its parent.
        let mut stack: Vec<(u32, f64, f64, usize)> = Vec::new();
        let mut x = 0.0;
        for &r in &roots {
            let tot = t.total_value[r as usize].max(0.0);
            stack.push((r, x, x + tot, 0));
            x += tot;
        }
        let total = x;
        stack.reverse();
        let mut children: Vec<u32> = Vec::new();
        while let Some((r, x1, x2, depth)) = stack.pop() {
            let ri = r as usize;
            if x2 <= x1 || depth > u16::MAX as usize {
                continue;
            }
            b.push(depth, x1, x2, t.loc[ri], t.self_value[ri]);
            children.clear();
            children.extend(t.children(r));
            children.sort_by(by_total);
            let self_value = t.self_value[ri];
            let mut added_self = self_value <= 0.0;
            let mut cursor = x1;
            let first = stack.len();
            for &c in &children {
                let ct = t.total_value[c as usize].max(0.0);
                if !added_self && self_value > ct {
                    cursor += self_value;
                    added_self = true;
                }
                let end = cursor + ct;
                stack.push((c, cursor.min(x2), end.min(x2), depth + 1));
                cursor = end;
            }
            stack[first..].reverse();
        }
        b.finish(total)
    }

    fn len(&self) -> u32 {
        *self.depth_start.last().unwrap_or(&0)
    }

    /// (depth, index within depth) of a box id.
    fn locate(&self, box_id: u32) -> Option<(usize, usize)> {
        if box_id >= self.len() {
            return None;
        }
        let d = self.depth_start.partition_point(|&s| s <= box_id) - 1;
        Some((d, (box_id - self.depth_start[d]) as usize))
    }

    /// Index range of the children of box `i` at depth `d` within depth
    /// `d + 1`: boxes starting in `[b.x1, end)`, where `end` is also bounded
    /// by the next sibling's start so no box is ever claimed by two parents.
    fn children(&self, d: usize, i: usize) -> (usize, usize) {
        let Some(next) = self.levels.get(d + 1) else {
            return (0, 0);
        };
        let level = &self.levels[d];
        let b = &level[i];
        let end = level.get(i + 1).map_or(b.x2, |s| s.x1.min(b.x2));
        (
            next.partition_point(|c| c.x1 < b.x1),
            next.partition_point(|c| c.x1 < end),
        )
    }

    /// Ids of the boxes overlapping `[start, end)` that are at least
    /// `min_width` wide, sorted by (depth, x1).
    pub fn query_ids(&self, start: f64, end: f64, min_width: f64) -> Vec<u32> {
        let mut out = Vec::new();
        if self.levels.is_empty() || end <= start {
            return out;
        }
        let mut level: Vec<usize> = Vec::new();
        self.scan(
            0,
            0,
            self.levels[0].len(),
            start,
            end,
            min_width,
            &mut level,
        );
        let mut next = Vec::new();
        let mut d = 0;
        while !level.is_empty() {
            next.clear();
            if d + 1 < self.levels.len() {
                for &i in &level {
                    let (lo, hi) = self.children(d, i);
                    self.scan(d + 1, lo, hi, start, end, min_width, &mut next);
                }
            }
            out.extend(level.iter().map(|&i| self.depth_start[d] + i as u32));
            std::mem::swap(&mut level, &mut next);
            d += 1;
        }
        out
    }

    /// Pushes boxes from `levels[d][lo..hi]` that overlap the range and are
    /// wide enough.
    #[allow(clippy::too_many_arguments)]
    fn scan(
        &self,
        d: usize,
        lo: usize,
        hi: usize,
        start: f64,
        end: f64,
        min_width: f64,
        out: &mut Vec<usize>,
    ) {
        let range = &self.levels[d][lo..hi];
        let first = range.partition_point(|b| b.x2 <= start);
        for (i, b) in range.iter().enumerate().skip(first) {
            if b.x1 >= end {
                break;
            }
            if b.x2 - b.x1 >= min_width {
                out.push(lo + i);
            }
        }
    }

    pub fn query(&self, q: &FlameQuery, loc_match: Option<&[bool]>) -> FlameBoxes {
        let ids = self.query_ids(q.start, q.end, q.min_width.max(0.0));
        let mut out = FlameBoxes {
            x1: Vec::with_capacity(ids.len()),
            x2: Vec::with_capacity(ids.len()),
            depth: Vec::with_capacity(ids.len()),
            location_id: Vec::with_capacity(ids.len()),
            matches: loc_match.map(|_| Vec::with_capacity(ids.len())),
            box_id: Vec::new(),
            max_depth: self.max_depth,
            total: self.total,
        };
        // ids are sorted by depth: walk the levels alongside.
        let mut d = 0;
        for &id in &ids {
            while id >= self.depth_start[d + 1] {
                d += 1;
            }
            let b = &self.levels[d][(id - self.depth_start[d]) as usize];
            out.x1.push(b.x1);
            out.x2.push(b.x2);
            out.depth.push(d as u16);
            out.location_id.push(b.loc);
            if let (Some(m), Some(mask)) = (out.matches.as_mut(), loc_match) {
                m.push(mask[b.loc as usize] as u8);
            }
        }
        out.box_id = ids;
        out
    }

    pub fn details(&self, box_id: u32) -> Option<FlameBoxDetails> {
        let (depth, index) = self.locate(box_id)?;
        let b = self.levels[depth][index];
        let mut stack = vec![StackFrameInfo {
            location_id: b.loc,
            box_id,
        }];
        for d in (0..depth).rev() {
            // the parent is the last box at depth d starting at or before b
            let level = &self.levels[d];
            let i = level.partition_point(|p| p.x1 <= b.x1).saturating_sub(1);
            stack.push(StackFrameInfo {
                location_id: level[i].loc,
                box_id: self.depth_start[d] + i as u32,
            });
        }
        stack.reverse();
        Some(FlameBoxDetails {
            box_id,
            location_id: b.loc,
            x1: b.x1,
            x2: b.x2,
            depth: depth as u32,
            self_value: b.self_value,
            total_value: b.x2 - b.x1,
            stack,
        })
    }
}
