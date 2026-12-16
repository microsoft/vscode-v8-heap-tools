# @vscode/v8-profile-wasm

WebAssembly models for V8 profiles: CPU profiles (`.cpuprofile`), sampling heap profiles (`.heapprofile`) and heap snapshots (`.heapsnapshot`). It wraps the [`v8-profile-parser`](../v8-profile-parser) and [`v8-heap-parser`](../v8-heap-parser) crates and powers the model worker of [vscode-js-profile-visualizer](https://github.com/microsoft/vscode-js-profile-visualizer).

The package is built with wasm-bindgen's `web` target and has no dependencies. It works in browsers, Web Workers and Node.js (including worker threads).

## Usage

Instantiate the module once, synchronously from its bytes or a compiled `WebAssembly.Module`, or asynchronously with the default export:

```js
import { readFileSync } from 'node:fs';
import init, { initSync, CallTreeModel, HeapSnapshotParser } from '@vscode/v8-profile-wasm';

const wasmUrl = new URL(import.meta.resolve('@vscode/v8-profile-wasm/pkg/v8_profile_wasm_bg.wasm'));
initSync({ module: readFileSync(wasmUrl) });
// or, in a browser: await init({ module_or_path: urlOfTheWasmFile });

// CPU and heap profiles
const cpu = CallTreeModel.fromCpuProfile(bytes); // or CallTreeModel.fromHeapProfile(bytes)
const info = cpu.getInfo(); // totals and the location table
const roots = cpu.getChildren(/* TreeView.BottomUp */ 1, -1, /* SortBy.Self */ 0, 0, 100);
const boxes = cpu.getFlame({ mode: /* FlameMode.LeftHeavy */ 1, start: 0, end: info.total, minWidth: info.total / 2000 });
cpu.free();

// Heap snapshots are parsed incrementally, so the file never has to be in memory as a whole
const parser = new HeapSnapshotParser();
for await (const chunk of stream) parser.write(chunk);
const snapshot = parser.finish(); // consumes the parser; throws on malformed input
snapshot.getClassGroups(0, 100, /* HeapSortBy.RetainedSize */ 1);
snapshot.free();
```

Every method returns plain, structured-cloneable objects, so results can be passed straight to `postMessage`, and bulk numeric data uses typed arrays. Errors, including malformed input, are thrown as JS `Error`s. Call `free()` when you're done with a model, because its memory isn't garbage collected.

The method names, arguments and result shapes are documented in the visualizer's [`protocol.ts`](https://github.com/microsoft/vscode-js-profile-visualizer/blob/main/packages/vscode-js-profile-core/src/model/protocol.ts) (`CallTreeMethods` and `HeapSnapshotMethods`), which also defines the numeric enums and the `QueryExpr` filter AST accepted by `setFilter`.

## Building

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked   # must match the wasm-bindgen version in Cargo.toml
node build.mjs          # release build into pkg/ (--dev for a debug build)
node --test test/       # tests against the built package
```

`npm pack` and `npm publish` build the package first, through `prepack`.
