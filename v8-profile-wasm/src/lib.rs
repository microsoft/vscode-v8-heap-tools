//! WebAssembly bindings exposing the profile models to JavaScript.
//!
//! Module ownership:
//!  - `query`: shared query AST + evaluation (see protocol `QueryExpr`).
//!  - `call_tree`: `.cpuprofile` / `.heapprofile` bindings over `v8-profile-parser`.
//!  - `heap`: `.heapsnapshot` bindings over `v8-heap-parser`.
//!  - `trace`: performance trace bindings over `v8_profile_parser::trace`.
//!
//! Bindings return plain JS objects whose shapes match the TS protocol in
//! vscode-js-profile-visualizer (`packages/vscode-js-profile-core/src/model/protocol.ts`).

use wasm_bindgen::prelude::*;

pub mod call_tree;
pub mod heap;
pub mod query;
pub mod trace;

#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
}
