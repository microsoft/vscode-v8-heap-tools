//! Call-tree model for V8 `.cpuprofile` and `.heapprofile` files.
//!
//! [`CallTreeModel`] parses a profile once and answers the paged queries of
//! the visualizer protocol (`CallTreeMethods` in vscode-js-profile-core's
//! `model/protocol.ts`): top-down/bottom-up trees, flame chart boxes,
//! per-location statistics, callers/callees and editor annotations.
//!
//! All totals are recursion-safe: a sample is never counted twice for the
//! same row or location (microsoft/vscode-js-profile-visualizer#173).
//!
//! Filtering is query-agnostic here: callers evaluate their query once per
//! location and pass the resulting mask to [`CallTreeModel::set_filter`].

mod cpu_stream;
mod flame;
mod fxhash;
mod json;
mod locations;
mod parse;
pub mod path;
mod profile;
mod stats;
pub mod trace;
mod views;

use std::cell::OnceCell;
use std::rc::Rc;

pub use flame::{
    FlameBoxDetails, FlameBoxes, FlameMode, FlameQuery, StackFrameInfo, AGGREGATE_ID_BIT,
};
pub use locations::{Category, LocationTable, SourceLocation};
pub use profile::ProfileKind;
pub use stats::{AnnotationRow, CallerCalleeRow, LocationStats};
pub use views::{ChildrenResult, SortBy, TreeRow, TreeView};

use flame::FlameGraph;
use profile::Profile;
use stats::BasenameIndex;
use views::Views;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The input is not a valid profile.
    Parse(String),
    /// An argument (id, enum value, ...) is out of range.
    InvalidArgument(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Parse(e) => write!(f, "failed to parse profile: {e}"),
            Error::InvalidArgument(e) => write!(f, "invalid argument: {e}"),
        }
    }
}

impl std::error::Error for Error {}

/// Protocol `ICallTreeInfo`, minus the location table (see
/// [`CallTreeModel::locations`]).
#[derive(Debug, Clone, PartialEq)]
pub struct CallTreeInfo {
    pub kind: ProfileKind,
    /// Duration in µs (CPU) or total sampled bytes (heap).
    pub total: f64,
    pub start_time: Option<f64>,
    pub end_time: Option<f64>,
    pub has_timeline: bool,
    pub root_path: Option<String>,
    pub node_count: usize,
    pub sample_count: usize,
}

/// Incremental `.cpuprofile` parser: feed the file in chunks of any size
/// with [`write`](Self::write), then call [`finish`](Self::finish). Only the
/// item being parsed is buffered, so the file never needs to be in memory
/// at once.
#[derive(Debug, Default)]
pub struct CpuProfileParser(cpu_stream::CpuProfileStream);

impl CpuProfileParser {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn write(&mut self, chunk: &[u8]) -> Result<(), Error> {
        self.0.write(chunk)
    }

    pub fn finish(self) -> Result<CallTreeModel, Error> {
        Profile::from_raw_cpu_profile(self.0.finish()?).map(CallTreeModel::new)
    }
}

/// Incremental `.heapprofile` parser with the same interface as
/// [`CpuProfileParser`]. Sampling heap profiles are small, so this one
/// buffers the chunks and parses them in [`finish`](Self::finish).
#[derive(Debug, Default)]
pub struct HeapProfileParser(Vec<u8>);

impl HeapProfileParser {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn write(&mut self, chunk: &[u8]) -> Result<(), Error> {
        self.0.extend_from_slice(chunk);
        Ok(())
    }

    pub fn finish(self) -> Result<CallTreeModel, Error> {
        CallTreeModel::from_heap_profile(&self.0)
    }
}
/// A parsed profile plus lazily built views and indices.
///
/// The profile and its immutable indices are reference counted:
/// [`share`](Self::share) makes another handle on the same data with its own
/// view state (filter, expanded bottom-up rows), e.g. one per client. Handles
/// are not `Send`.
#[derive(Debug)]
pub struct CallTreeModel {
    profile: Rc<Profile>,
    views: Views,
    chronological: Rc<OnceCell<FlameGraph>>,
    left_heavy: Rc<OnceCell<FlameGraph>>,
    basenames: Rc<OnceCell<BasenameIndex>>,
}

impl CallTreeModel {
    pub(crate) fn new(profile: Profile) -> Self {
        let model = CallTreeModel {
            profile: Rc::new(profile),
            views: Views::default(),
            chronological: Rc::default(),
            left_heavy: Rc::default(),
            basenames: Rc::default(),
        };
        // The merged top-down tree is O(nodes) and backs the top-down view,
        // filtering and the left-heavy flame; build it (and the name order)
        // up front so the first `children` call stays fast. The bottom-up
        // view is expanded lazily.
        model.views.prepare(&model.profile);
        model
    }

    pub(crate) fn profile(&self) -> &Profile {
        &self.profile
    }

    /// Another handle on the same profile data, with fresh view state (no
    /// filter, nothing expanded). Cheap: nothing is copied or rebuilt.
    pub fn share(&self) -> CallTreeModel {
        CallTreeModel {
            profile: self.profile.clone(),
            views: self.views.share(&self.profile),
            chronological: self.chronological.clone(),
            left_heavy: self.left_heavy.clone(),
            basenames: self.basenames.clone(),
        }
    }

    /// Parses a `.cpuprofile` (CDP `Profiler.Profile`).
    pub fn from_cpu_profile(bytes: &[u8]) -> Result<Self, Error> {
        Profile::from_cpu_profile(bytes).map(Self::new)
    }

    /// Parses a `.heapprofile` (CDP `HeapProfiler.SamplingHeapProfile`).
    pub fn from_heap_profile(bytes: &[u8]) -> Result<Self, Error> {
        Profile::from_heap_profile(bytes).map(Self::new)
    }

    pub fn kind(&self) -> ProfileKind {
        self.profile.kind
    }

    pub fn info(&self) -> CallTreeInfo {
        let p = &self.profile;
        let cpu = p.kind == ProfileKind::Cpu;
        CallTreeInfo {
            kind: p.kind,
            total: p.total,
            start_time: cpu.then_some(p.start_time),
            end_time: cpu.then_some(p.end_time),
            has_timeline: cpu && !p.samples.node.is_empty(),
            root_path: p.root_path.clone(),
            node_count: p.node_count(),
            sample_count: p.raw_sample_count,
        }
    }

    pub fn locations(&self) -> &LocationTable {
        &self.profile.locations
    }

    /// Sets (`Some(mask)`, one entry per location) or clears the filter.
    /// Returns the number of matching locations.
    pub fn set_filter(&mut self, location_matches: Option<Vec<bool>>) -> Result<usize, Error> {
        if let Some(m) = &location_matches {
            if m.len() != self.profile.locations.len() {
                return Err(Error::InvalidArgument(format!(
                    "filter mask has {} entries, expected {}",
                    m.len(),
                    self.profile.locations.len()
                )));
            }
        }
        Ok(self.views.set_filter(location_matches))
    }

    /// The active filter's per-location mask.
    pub fn filter(&self) -> Option<&[bool]> {
        self.views.filter.as_ref().map(|f| f.loc_match.as_slice())
    }

    /// Children of `parent` (`None` for the roots) in `view`, after filtering
    /// and sorting, paged by `offset`/`limit`.
    pub fn children(
        &mut self,
        view: TreeView,
        parent: Option<u32>,
        sort: SortBy,
        offset: usize,
        limit: usize,
    ) -> Result<ChildrenResult, Error> {
        self.views
            .children(&self.profile, view, parent, sort, offset, limit)
    }

    /// Row ids from the root down to (and including) `id`.
    pub fn ancestors(&mut self, view: TreeView, id: u32) -> Result<Vec<u32>, Error> {
        self.views.ancestors(&self.profile, view, id)
    }

    fn flame_graph(&self, mode: FlameMode) -> Result<&FlameGraph, Error> {
        match mode {
            FlameMode::Chronological => {
                if self.profile.kind != ProfileKind::Cpu {
                    return Err(Error::InvalidArgument(
                        "the chronological flame is only available for CPU profiles".into(),
                    ));
                }
                Ok(self
                    .chronological
                    .get_or_init(|| FlameGraph::chronological(&self.profile)))
            }
            FlameMode::LeftHeavy => Ok(self
                .left_heavy
                .get_or_init(|| FlameGraph::left_heavy(self.views.top_down(&self.profile)))),
        }
    }

    /// Boxes for a range + level-of-detail query, sorted by (depth, x1).
    pub fn flame(&self, query: &FlameQuery) -> Result<FlameBoxes, Error> {
        Ok(self.flame_graph(query.mode)?.query(query, self.filter()))
    }

    pub fn flame_box_details(
        &self,
        mode: FlameMode,
        box_id: u32,
    ) -> Result<Option<FlameBoxDetails>, Error> {
        Ok(self.flame_graph(mode)?.details(box_id))
    }

    /// Self, recursion-safe total and position ticks of a location.
    pub fn location_stats(&self, location_id: u32) -> Option<LocationStats> {
        stats::location_stats(&self.profile, location_id)
    }

    pub fn callers(&self, location_id: u32, sort: SortBy, limit: usize) -> Vec<CallerCalleeRow> {
        stats::callers(&self.profile, location_id, sort, limit)
    }

    pub fn callees(&self, location_id: u32, sort: SortBy, limit: usize) -> Vec<CallerCalleeRow> {
        stats::callees(&self.profile, location_id, sort, limit)
    }

    /// Per-location rows for every location whose `callFrame.url` or source
    /// path has the same basename as `basename` (a path is reduced to its
    /// basename first). Values are the location's self, recursion-safe total
    /// and position ticks.
    pub fn annotations_for_basename(&self, basename: &str) -> Vec<AnnotationRow> {
        self.basenames
            .get_or_init(|| BasenameIndex::build(&self.profile))
            .annotations(&self.profile, basename)
    }
}
