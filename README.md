# vscode-v8-heap-tools

Rust libraries, a CLI and WebAssembly bindings for analyzing V8 profiles: heap snapshots (`.heapsnapshot`), CPU profiles (`.cpuprofile`) and sampling heap profiles (`.heapprofile`). They power the profile visualizers in [vscode-js-profile-visualizer](https://github.com/microsoft/vscode-js-profile-visualizer) and give programmatic and command-line access to the data you'd normally see in the browser DevTools.

| Path | Kind | Description |
| --- | --- | --- |
| [`v8-heap-parser`](./v8-heap-parser) | Rust crate | Streaming heap snapshot parser with DevTools-compatible analysis: retained sizes, dominators, distances, class names (including detached DOM nodes) and summary aggregates. |
| [`v8-profile-parser`](./v8-profile-parser) | Rust crate | Parses CPU profiles and sampling heap profiles into a queryable call-tree model. |
| [`v8-heap-cli`](./v8-heap-cli) | CLI (`v8-heap`) | Summarizes a `.heapsnapshot` from the command line, e.g. in CI leak checks. |
| [`v8-profile-wasm`](./v8-profile-wasm) | npm package `@vscode/v8-profile-wasm` | WebAssembly bindings for both parsers, used by the visualizers' model worker. |

## The npm package

`@vscode/v8-profile-wasm` is built with wasm-bindgen's `web` target, so it works in Node worker threads, browser Web Workers and the web playground alike:

```js
import { initSync, HeapSnapshotParser } from '@vscode/v8-profile-wasm';

initSync({ module: wasmBytes }); // contents of v8_profile_wasm_bg.wasm
const parser = new HeapSnapshotParser();
for (const chunk of chunks) parser.write(chunk); // stream; the file never has to be in memory
const snapshot = parser.finish();
snapshot.getClassGroups(0, 100, /* HeapSortBy.RetainedSize */ 1);
```

Method names and result shapes follow the protocol in vscode-js-profile-visualizer (`packages/vscode-js-profile-core/src/model/protocol.ts`).

## Development

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# wasm package: needs the wasm32-unknown-unknown target and wasm-bindgen-cli 0.2.130
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
node v8-profile-wasm/build.mjs        # outputs v8-profile-wasm/pkg
node --test "v8-profile-wasm/test/*.test.mjs"
```

Fixtures live in `fixtures/`. Larger ones are generated and gitignored, and tests that need them skip themselves. `node fixtures/generate.mjs` writes `medium.heapsnapshot` and `large.heapprofile`. Add `--tsc <path to typescript/bin/tsc> [--project <tsconfig>]` to also write `tsc-large.cpuprofile`. See the header of the script for the other fixtures, such as `large.heapsnapshot`. `fixtures/devtools-reference.mjs` runs Chrome DevTools' own heap snapshot code to produce the reference numbers that the heap parser is tested against.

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
