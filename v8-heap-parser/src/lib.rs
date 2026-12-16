//! Parser and analyzer for V8 heap snapshots (`.heapsnapshot` files).
//!
//! The snapshot is parsed incrementally with [`SnapshotParser`] (or the
//! [`parse_reader`]/[`parse_slice`] helpers) into a compact, columnar
//! [`HeapSnapshot`]. Building the snapshot computes the same indices as
//! Chrome DevTools — retainers, dominators, retained sizes, distances, class
//! names and class aggregates — so numbers match the DevTools Memory panel.
//!
//! ```no_run
//! let file = std::fs::File::open("my.heapsnapshot").unwrap();
//! let snapshot = v8_heap_parser::parse_reader(std::io::BufReader::new(file)).unwrap();
//! for group in snapshot.aggregates().groups().iter().take(10) {
//!     println!(
//!         "{} x{} retained {}",
//!         snapshot.class_key_name(group.key),
//!         group.count,
//!         group.retained_size
//!     );
//! }
//! ```

mod classes;
mod dominators;
mod error;
mod json;
mod parser;
mod snapshot;
mod strings;
mod view;

#[cfg(test)]
mod tests;

pub use classes::{Aggregates, ClassGroup};
pub use error::{Error, Result};
pub use parser::{parse_reader, parse_slice, Clock, ReadError, SnapshotParser};
pub use snapshot::{
    EdgeType, HeapSnapshot, NodeType, BASE_SYSTEM_DISTANCE, DOM_ATTACHED, DOM_DETACHED,
    DOM_UNKNOWN, NO_DISTANCE,
};
pub use view::{retainer_graph, Page, Pager, RetainerStep, SortBy};
