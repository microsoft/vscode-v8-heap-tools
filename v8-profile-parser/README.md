# v8-profile-parser

Parses V8 CPU profiles (`.cpuprofile`, CDP `Profiler.Profile`) and sampling
heap profiles (`.heapprofile`, CDP `HeapProfiler.SamplingHeapProfile`) into a
queryable call-tree model. It backs the `CallTreeModel` exposed to JavaScript
by `v8-profile-wasm`, which implements the `CallTreeMethods` of the
[vscode-js-profile-visualizer protocol](https://github.com/microsoft/vscode-js-profile-visualizer/blob/main/packages/vscode-js-profile-core/src/model/protocol.ts).

```rust
use v8_profile_parser::{CallTreeModel, FlameMode, FlameQuery, SortBy, TreeView};

let mut model = CallTreeModel::from_cpu_profile(&std::fs::read("profile.cpuprofile")?)?;
let info = model.info();
let roots = model.children(TreeView::BottomUp, None, SortBy::SelfValue, 0, 100)?;
let boxes = model.flame(&FlameQuery {
    mode: FlameMode::LeftHeavy,
    start: 0.0,
    end: info.total,
    min_width: info.total / 2000.0,
})?;
```

## API

| Method | Protocol |
| --- | --- |
| `from_cpu_profile(&[u8])`, `from_heap_profile(&[u8])` | `fromCpuProfile` / `fromHeapProfile` |
| `CpuProfileParser`/`HeapProfileParser`: `new()`, `write(chunk)`, `finish()` | same names in wasm (see Large profiles) |
| `info()`, `locations()` | `getInfo` (`ICallTreeInfo`, `ILocationTable`) |
| `set_filter(Option<Vec<bool>>)` | `setFilter`: takes one match flag per location; the wasm crate evaluates the `QueryExpr` |
| `children(view, parent, sort, offset, limit)` | `getChildren` (`None` = roots) |
| `ancestors(view, id)` | `getAncestors` |
| `flame(&FlameQuery)`, `flame_box_details(mode, box_id)` | `getFlame`, `getFlameBoxDetails` |
| `location_stats(id)` | `getLocationStats` |
| `callers(id, sort, limit)`, `callees(id, sort, limit)` | `getCallers`, `getCallees` |
| `annotations_for_basename(name)` | `getAnnotationsForBasename` |

Values are microseconds for CPU profiles and bytes for heap profiles.

## Semantics

- **Locations.** Taken from js-debug's `$vscode.locations` when present (nodes
  refer to them by `locationId`). Otherwise they're deduplicated call frames
  (functionName, url, scriptId, line, column), and the source location is the
  call frame's url converted to a path (`file:///` URLs become paths), as in
  vscode-js-profile-core. The best `src` follows `getBestLocation` (with a
  `rootPath`, the first on-disk candidate gets a `relativePath`); `src` is
  `None` when the best candidate has no path (e.g. `(program)`). Empty
  function names are shown as `(anonymous)`.
- **Categories.** System: `lineNumber < 0`, a parenthesized name such as
  `(program)`, `(idle)`, `(garbage collector)` or `(root)`, an empty url
  (native code), or a runtime-internal url (`node:`, `internal/`,
  `chrome-extension:`, `extensions::`). Module: url or source path containing
  `node_modules`, or no source location. User: everything else.
- **The `(root)` node** (a root named `(root)` with no self value) is not
  shown: its children are the roots of the views and the flame chart.
- **Deep stacks.** Nothing recurses per stack frame: the heap profile's nested
  `head` tree is parsed by an iterative scanner (serde only parses the shallow
  leaves, with serde_json's default recursion limit), and all tree, view and
  flame algorithms use explicit stacks. Heap profiles deeper than 10,000
  frames are rejected with `Error::Parse`. CPU profiles store nodes flat, so
  they have no depth cap. On wasm, recursion is limited by both the 1 MiB
  shadow stack and V8's native stack; serde-style recursive parsing failed
  at about 4,500 frames, which is why it isn't used for the tree.
- **Sample times** follow the existing visualizer semantics: `timeDeltas[0]`
  is the gap before the first sample, sample `i` lasts `timeDeltas[i + 1]`
  (until the next sample), and the last sample lasts until `endTime`. Like
  DevTools, samples are first stably sorted by timestamp, so the negative
  deltas found in some Chrome traces never produce negative durations.
  Profiles without `samples`/`timeDeltas` spread the duration over
  `hitCount`s and have no timeline. `info().total` is `endTime - startTime`.
- **Recursion-safe totals** (fixes
  [#173](https://github.com/microsoft/vscode-js-profile-visualizer/issues/173)).
  Nodes are numbered in preorder, so a subtree is an index range. The total of
  any set of nodes (a location, a bottom-up row, a caller/callee) only counts
  nodes not inside the subtree of another node in the set, so each sample is
  counted once. A location's total is the time of all samples whose stack
  contains it.
- **Top-down** merges siblings with the same location; it's built once, in
  O(nodes). **Bottom-up** roots are locations with self value; children are
  callers. A row for the caller path `L0 <- L1 <- ... <- Lk` has the self value
  of `L0` along that path and the time of samples whose stack contains the
  contiguous frames `Lk -> ... -> L0`. Bottom-up rows are built lazily as they
  are expanded. Row ids are stable for the life of the model.
- **Sorting.** `SelfValue` and `Total` sort descending, `Name` ascending
  (case-insensitive); ties are broken by the other value, name, then row id.
- **Filtering.** A row is visible if its location matches, a descendant (in
  that view) matches, or an ancestor matches (a matching row shows its whole
  subtree, like the old `entireSubtree` behavior). `matches` is set on every
  row while a filter is active and is true only for actual matches; `total`
  counts visible children. `childCount` ignores the filter.
- **Flame charts.** Chronological (CPU only) merges consecutive samples that
  share a stack prefix (by location); a sample whose whole stack is
  `(garbage collector)` is drawn on top of the previous sample's stack. Left
  heavy lays out the merged top-down tree with children sorted by total
  descending, placing a node's self value like a child, before the first child
  smaller than it (as `buildLeftHeavyColumns` does). Boxes are computed once
  per mode, sorted by (depth, x1); queries walk down from the visible roots and
  skip the children of boxes narrower than `min_width`. `max_depth` is the
  largest 0-based box depth; a box's total is its width.
- **Callers/callees** of `L`, aggregated by location: for caller `C`, self is
  `L`'s self value when called directly by `C`, total is the time of samples
  containing `C -> L`; for callee `K`, self is `K`'s self value when called by
  `L`, total the time of samples containing `L -> K`.
- **Annotations.** All locations whose `callFrame.url` or source path has the
  given basename (a full path is reduced to its basename), each with the
  location's self value, recursion-safe total and position ticks (sum of
  `positionTicks[].ticks` of its nodes). Line-level position-tick entries are
  not returned: `IAnnotationRow` has no line field, so they would need
  synthetic locations.

## Large profiles

`CpuProfileParser` parses a `.cpuprofile` incrementally: feed it chunks of any
size, then call `finish`. It walks the top-level object with a resumable state
machine and only buffers the item being parsed (a node object, a number, or a
top-level value such as `$vscode`), so the file never has to be in memory at
once. Call frames are interned as nodes arrive, and nodes are stored as
compact fixed-size records. `from_cpu_profile` parses a whole buffer in a
single serde pass instead, which is faster but needs the bytes in memory.
`HeapProfileParser` has the same interface but buffers the chunks (sampling
heap profiles are small).

Measured in wasm (Node, `v8-profile-wasm/test/load-bench.mjs`) for
`fixtures/huge.cpuprofile` (462 MB, 1.9M nodes; generate it with
`node fixtures/generate.mjs huge-cpu`):

| | load | peak wasm memory | process RSS |
| --- | --- | --- | --- |
| `fromCpuProfile` (bytes read in JS, copied into wasm) | 2.5 s | 688 MB | 1.24 GB |
| `CpuProfileParser`, 4 MB chunks | 2.9 s | 226 MB | 0.46 GB |

The first chronological flame query adds about 170 MB for this profile
(4.7M boxes of 32 bytes each).
## Benchmark

```sh
cargo run --release -p v8-profile-parser --example bench -- fixtures/tsc-large.cpuprofile
```
