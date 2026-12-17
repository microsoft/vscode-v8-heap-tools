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
## Performance traces

`trace::TraceParser` (`new`, `write(chunk)`, `finish`) parses Trace Event
Format files into a `trace::TraceModel`, implementing the `TraceMethods` of
the protocol. Supported inputs are DevTools Performance panel exports
(`{metadata, traceEvents}`), plain event arrays, chrome://tracing output, and
Node.js `--trace-event-categories` output, gzipped or not. The parser is a
streaming push parser:
- gzip is detected by its magic bytes and inflated on the fly (pure-Rust
  `miniz_oxide`);
- unknown top-level keys are skipped without buffering;
- trailing commas and unterminated arrays are accepted;
- only the event being parsed is buffered.

Events are stored compactly: names and categories are interned, and `args`
are kept only for the events that need them.

| Method | Protocol |
| --- | --- |
| `info()` | `getInfo` (`ITraceInfo`) |
| `track(&TrackQuery)`, `track_box_details(thread, box)` | `getTrack`, `getTrackBoxDetails` |
| `summary(start, end, thread)`, `activity(thread, start, end, buckets)` | `getSummary`, `getActivity` |
| `call_tree(thread, start, end)` | `selectCallTree` (a shared `CallTreeModel`, cached per range) |
| `set_filter(Option<TraceFilter>)` | `setFilter` (the wasm crate evaluates the `QueryExpr`) |

Times are µs relative to the earliest event in the trace. DevTools uses
`TracingStartedInBrowser` instead, so its relative times differ by a constant
offset; absolute timestamps agree.

Semantics follow DevTools' trace engine (`front_end/models/trace`):
- **Main thread.** `TracingStartedInBrowser` frames give the main frame and its
  renderer's `CrRendererMain`, falling back to the busiest thread.
- **Thread kinds and labels.** Thread kinds, labels and order follow the
  DevTools tracks.
- **Merged hierarchy.** JS frames from `Profile`/`ProfileChunk` samples are
  nested under trace events, ported from `SamplesIntegrator`. The JS stack is
  locked inside JS invocation events, reset by `RunTask`/`RunMicrotasks`, and
  GC samples reuse the previous stack.
- **Ill-nested events.** `B`/`E` pairs are matched by name. An unmatched `E`
  is dropped and an unclosed `B` gets duration 0 (as in DevTools); children
  are clamped into their parents.
- **Categories.** Categories follow DevTools' `EventUICategory` table, except
  that GC is a category of its own. Unknown events count as System.
- **Warnings and markers.** These follow the DevTools rules:
  - long tasks are `RunTask` events over 50 ms;
  - forced reflows are `Layout`/`UpdateLayoutTree` inside JS, totalling
    ≥ 30 ms per task;
  - LCP is the latest candidate;
  - user timing marks and measures are paired LIFO;
  - EventTiming interactions are grouped and de-nested exactly as in
    `UserInteractionsHandler`.
- **CPU profiles.** There is one CPU profile per thread; when a thread has
  several, the one with the most samples is used. Sample times are the
  `Profile` event's `ts` plus the cumulative `timeDeltas`.

`fixtures/devtools-trace-reference.mjs` runs DevTools' own trace engine on
`fixtures/chrome-page.json.gz` and writes `fixtures/chrome-page.devtools.json`.
The `devtools_parity` test checks that the following match that reference:
- the main thread;
- busy time and category totals;
- page-load markers;
- marks, measures and long tasks;
- interaction phases;
- the forced-reflow count.

Measured in wasm (Node, `v8-profile-wasm/test/trace-bench.mjs`, streaming in
4 MB chunks, on a loaded machine). The synthetic traces are made with
`node fixtures/generate-trace.mjs huge-trace [--copies N]`:

| trace | events | load | peak wasm memory | `getTrack` 2000 px | range `selectCallTree` |
| --- | --- | --- | --- | --- | --- |
| `chrome-page.json.gz` (3.2 MB inflated) | 12.9k | 82 ms | 4 MB | 0.8 ms | 0.3 ms |
| synthetic, 32 copies (100 MB) | 413k | 1.5 s | 66 MB | 3.5 ms | 1.1 ms |
| synthetic, 161 copies (503 MB) | 2.08M | 8.0 s | 316 MB | 2.6 ms | 3.8 ms |

## Benchmark

```sh
cargo run --release -p v8-profile-parser --example bench -- fixtures/tsc-large.cpuprofile
```
