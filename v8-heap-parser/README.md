# v8-heap-parser

[![crates.io](https://img.shields.io/crates/v/v8-heap-parser.svg)](https://crates.io/crates/v8-heap-parser)
[![Documentation](https://docs.rs/v8-heap-parser/badge.svg)](https://docs.rs/v8-heap-parser)
[![BSD-3-Clause](https://img.shields.io/crates/l/v8-heap-parser.svg)](./LICENSE)

A pure-Rust library to parse and analyze V8 heap snapshots (`.heapsnapshot`). Its analysis is a port of Chrome DevTools' heap snapshot worker, so self sizes, retained sizes, distances, class names (including `Detached <div>`-style names for detached DOM nodes) and summary aggregates match the DevTools Memory panel. WebAssembly bindings live in the `v8-profile-wasm` crate of this repository.

## Usage

The parser is incremental: feed chunks of any size, then call `finish()`, which validates the input and builds all indices. Malformed or truncated input yields an `Error`, never a panic.

```rust
use v8_heap_parser::{Pager, SnapshotParser, SortBy};

let mut parser = SnapshotParser::new();
for chunk in chunks {
    parser.write(chunk)?;
}
let snapshot = parser.finish()?;

// Summary view: classes sorted by retained size, first page.
let aggregates = snapshot.aggregates();
let mut pager = Pager::new();
let page = pager.class_groups(&snapshot, aggregates, SortBy::RetainedSize, 0, 50);
for &g in &page.items {
    let group = &aggregates.groups()[g as usize];
    println!("{} x{} {}", snapshot.class_key_name(group.key), group.count, group.retained_size);
}
```

`parse_reader` and `parse_slice` are convenience wrappers. Nodes are addressed by index (`u32`); see `HeapSnapshot` for per-node accessors (`node_name`, `class_name`, `self_size`, `retained_size`, `distance`, `dominator`, `is_detached`, `edges`, `retainers`, ...), `HeapSnapshot::aggregate` for filtered class aggregates, `Pager` for sorted paging, and `retainer_graph` for retainer BFS.

Data is stored in compact columns, about 105 bytes per node including edges for typical snapshots. An 870 MB snapshot with 12M nodes needs about 1.3 GB once parsed, and wasm memory peaks at about 1.6 GB while parsing, well within wasm32's 4 GB address space. (The previous petgraph-based `@vscode/v8-heap-parser` 0.1 ran out of memory on the same snapshot.) `fixtures/devtools-reference.mjs` runs DevTools' own implementation to produce the reference numbers the tests compare against.

## Contributing

This project welcomes contributions and suggestions. Most contributions require you to agree to a
Contributor License Agreement (CLA) declaring that you have the right to, and actually do, grant us
the rights to use your contribution. For details, visit https://cla.microsoft.com.

When you submit a pull request, a CLA-bot will automatically determine whether you need to provide
a CLA and decorate the PR appropriately (e.g., label, comment). Simply follow the instructions
provided by the bot. You will only need to do this once across all repos using our CLA.

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or
contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.
