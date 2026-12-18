//! Performance trace bindings over `v8_profile_parser::trace`.
//!
//! Method names and result shapes follow `TraceMethods` in the TS protocol
//! (vscode-js-profile-core/src/model/protocol.ts). Bulk numeric fields are
//! real typed arrays.
//!
//! `selectCallTree` is per client in the protocol. The binding exposes
//! `callTree(threadId, start?, end?)`, which returns a new JS-owned
//! `CallTreeModel` handle sharing the (cached) call tree data via `Rc`, with
//! its own filter and view state; the worker keeps one handle per client and
//! routes that client's `callTree.*` calls to it. `getCallTreeInfo` is the
//! `ICallTreeInfo` that `selectCallTree` returns. Likewise `share()` returns
//! another `TraceModel` handle with its own filter (`setFilter` is per
//! client).

use std::borrow::Cow;

use js_sys::{
    Array, Float32Array, Float64Array, Object, Reflect, Uint16Array, Uint32Array, Uint8Array,
};
use serde::{Deserialize, Serialize};
use v8_profile_parser::trace as model;
use wasm_bindgen::prelude::*;

use crate::call_tree::{location_mask, locations_to_js, CallTreeModel};
use crate::query::{check_js_query_depth, Query, QueryExpr, QueryTarget};

fn to_js<T: Serialize + ?Sized>(value: &T) -> Result<JsValue, JsError> {
    let serializer = serde_wasm_bindgen::Serializer::new()
        .serialize_maps_as_objects(true)
        .serialize_missing_as_null(true);
    value
        .serialize(&serializer)
        .map_err(|e| JsError::new(&e.to_string()))
}

fn err(e: v8_profile_parser::Error) -> JsError {
    JsError::new(&e.to_string())
}

fn set(obj: &Object, key: &str, value: &JsValue) -> Result<(), JsError> {
    Reflect::set(obj, &JsValue::from_str(key), value)
        .map(|_| ())
        .map_err(|_| JsError::new("failed to set property"))
}

/// Incremental trace parser: `write` successive chunks of the file (plain or
/// gzipped JSON), then `finish` to get the model.
#[wasm_bindgen]
pub struct TraceParser {
    inner: Option<model::TraceParser>,
}

impl Default for TraceParser {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl TraceParser {
    #[wasm_bindgen(constructor)]
    pub fn new() -> TraceParser {
        TraceParser {
            inner: Some(model::TraceParser::new()),
        }
    }

    pub fn write(&mut self, chunk: &[u8]) -> Result<(), JsError> {
        let p = self
            .inner
            .as_mut()
            .ok_or_else(|| JsError::new("parser already failed"))?;
        if let Err(e) = p.write(chunk) {
            // The parser state is undefined after an error; refuse further input.
            self.inner = None;
            return Err(err(e));
        }
        Ok(())
    }

    pub fn finish(self) -> Result<TraceModel, JsError> {
        let p = self
            .inner
            .ok_or_else(|| JsError::new("parser already failed"))?;
        p.finish().map(|inner| TraceModel { inner }).map_err(err)
    }
}

/// An event name as seen by the query language.
struct NameTarget<'a>(&'a str);

impl QueryTarget for NameTarget<'_> {
    fn any_text(&self, f: &mut dyn FnMut(&str) -> bool) -> bool {
        f(self.0)
    }

    fn string_prop(&self, name: &str) -> Option<Cow<'_, str>> {
        matches!(name, "function" | "name").then_some(Cow::Borrowed(self.0))
    }

    fn number_prop(&self, _name: &str) -> Option<f64> {
        None
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct JsTrackQuery {
    thread_id: u32,
    start: f64,
    end: f64,
    min_width: f64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct MatchCount {
    match_count: usize,
}

/// A parsed performance trace. See `TraceMethods` in the protocol.
#[wasm_bindgen]
pub struct TraceModel {
    inner: model::TraceModel,
}

#[wasm_bindgen]
impl TraceModel {
    /// Parses a whole trace held in memory (plain or gzipped JSON).
    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<TraceModel, JsError> {
        model::TraceModel::parse(bytes)
            .map(|inner| TraceModel { inner })
            .map_err(err)
    }

    /// Another handle on the same trace with its own filter.
    pub fn share(&self) -> TraceModel {
        TraceModel {
            inner: self.inner.share(),
        }
    }

    /// `ITraceInfo`.
    #[wasm_bindgen(js_name = getInfo)]
    pub fn get_info(&self) -> Result<JsValue, JsError> {
        let value = to_js(self.inner.info())?;
        set(value.unchecked_ref(), "kind", &JsValue::from_str("trace"))?;
        Ok(value)
    }

    /// `ITrackBoxes` for an `ITrackQuery`.
    #[wasm_bindgen(js_name = getTrack)]
    pub fn get_track(&self, query: JsValue) -> Result<JsValue, JsError> {
        let q: JsTrackQuery =
            serde_wasm_bindgen::from_value(query).map_err(|e| JsError::new(&e.to_string()))?;
        let b = self
            .inner
            .track(&model::TrackQuery {
                thread_id: q.thread_id,
                start: q.start,
                end: q.end,
                min_width: q.min_width,
            })
            .map_err(err)?;
        let obj = Object::new();
        set(&obj, "x1", &Float64Array::from(&b.x1[..]))?;
        set(&obj, "x2", &Float64Array::from(&b.x2[..]))?;
        set(&obj, "depth", &Uint16Array::from(&b.depth[..]))?;
        set(&obj, "kind", &Uint8Array::from(&b.kind[..]))?;
        set(&obj, "category", &Uint8Array::from(&b.category[..]))?;
        set(&obj, "nameIndex", &Uint32Array::from(&b.name_index[..]))?;
        let names: Array = b.names.iter().map(|n| JsValue::from_str(n)).collect();
        set(&obj, "names", &names)?;
        set(&obj, "locationId", &Uint32Array::from(&b.location_id[..]))?;
        set(&obj, "boxId", &Uint32Array::from(&b.box_id[..]))?;
        set(&obj, "flags", &Uint8Array::from(&b.flags[..]))?;
        set(&obj, "maxDepth", &JsValue::from_f64(b.max_depth as f64))?;
        Ok(obj.into())
    }

    /// `ITrackBoxDetails | null`.
    #[wasm_bindgen(js_name = getTrackBoxDetails)]
    pub fn get_track_box_details(&self, thread_id: u32, box_id: u32) -> Result<JsValue, JsError> {
        match self
            .inner
            .track_box_details(thread_id, box_id)
            .map_err(err)?
        {
            Some(d) => to_js(&d),
            None => Ok(JsValue::NULL),
        }
    }

    /// `ITraceSummary` over `[start, end)` for a thread, or all threads.
    #[wasm_bindgen(js_name = getSummary)]
    pub fn get_summary(
        &self,
        start: f64,
        end: f64,
        thread_id: Option<u32>,
    ) -> Result<JsValue, JsError> {
        let s = self.inner.summary(start, end, thread_id).map_err(err)?;
        let obj = Object::new();
        set(&obj, "start", &JsValue::from_f64(s.start))?;
        set(&obj, "end", &JsValue::from_f64(s.end))?;
        if let Some(t) = s.thread_id {
            set(&obj, "threadId", &JsValue::from_f64(t as f64))?;
        }
        set(&obj, "categories", &Float64Array::from(&s.categories[..]))?;
        set(&obj, "topEvents", &to_js(&s.top_events)?)?;
        Ok(obj.into())
    }

    /// `ITraceActivity`.
    #[wasm_bindgen(js_name = getActivity)]
    pub fn get_activity(
        &self,
        thread_id: u32,
        start: f64,
        end: f64,
        buckets: u32,
    ) -> Result<JsValue, JsError> {
        let a = self
            .inner
            .activity(thread_id, start, end, buckets)
            .map_err(err)?;
        let obj = Object::new();
        set(&obj, "start", &JsValue::from_f64(a.start))?;
        set(&obj, "end", &JsValue::from_f64(a.end))?;
        set(&obj, "buckets", &JsValue::from_f64(a.buckets as f64))?;
        set(
            &obj,
            "categoryCount",
            &JsValue::from_f64(a.category_count as f64),
        )?;
        set(&obj, "values", &Float32Array::from(&a.values[..]))?;
        Ok(obj.into())
    }

    /// A new `CallTreeModel` handle for the thread's CPU samples, optionally
    /// restricted to `[start, end)` (µs relative to the trace start). Its
    /// locationIds match the JS frames returned by `getTrack`.
    #[wasm_bindgen(js_name = callTree)]
    pub fn call_tree(
        &self,
        thread_id: u32,
        start: Option<f64>,
        end: Option<f64>,
    ) -> Result<CallTreeModel, JsError> {
        self.inner
            .call_tree(thread_id, start, end)
            .map(CallTreeModel::from_inner)
            .map_err(err)
    }

    /// The `ICallTreeInfo` that `selectCallTree(threadId, start?, end?)` returns.
    #[wasm_bindgen(js_name = getCallTreeInfo)]
    pub fn get_call_tree_info(
        &self,
        thread_id: u32,
        start: Option<f64>,
        end: Option<f64>,
    ) -> Result<JsValue, JsError> {
        self.call_tree(thread_id, start, end)?.get_info()
    }

    /// `ILocationTable` of the thread's call tree (empty for threads without
    /// samples), to resolve JS frame `locationId`s without a selection.
    #[wasm_bindgen(js_name = getThreadLocations)]
    pub fn get_thread_locations(&self, thread_id: u32) -> Result<JsValue, JsError> {
        match self.inner.thread_locations(thread_id).map_err(err)? {
            Some(t) => locations_to_js(t),
            None => locations_to_js(&Default::default()),
        }
    }

    /// Flags boxes whose event name, or (for JS frames) location, matches the
    /// query; null/undefined clears. Returns `{ matchCount }`: the number of
    /// matching event names plus matching JS locations across threads.
    #[wasm_bindgen(js_name = setFilter)]
    pub fn set_filter(&mut self, filter: JsValue) -> Result<JsValue, JsError> {
        let filter = if filter.is_null() || filter.is_undefined() {
            None
        } else {
            check_js_query_depth(&filter).map_err(|e| JsError::new(&e))?;
            let expr: QueryExpr =
                serde_wasm_bindgen::from_value(filter).map_err(|e| JsError::new(&e.to_string()))?;
            let query = Query::compile(&expr).map_err(|e| JsError::new(&e))?;
            Some(trace_filter(&self.inner, &query))
        };
        let match_count = self.inner.set_filter(filter);
        to_js(&MatchCount { match_count })
    }
}

/// Evaluates the query once per event name and once per JS location of each
/// thread with samples.
pub(crate) fn trace_filter(m: &model::TraceModel, query: &Query) -> model::TraceFilter {
    let names = m
        .event_names()
        .iter()
        .map(|n| query.matches(&NameTarget(n)))
        .collect();
    let locations = m
        .info()
        .threads
        .iter()
        .map(|t| {
            m.thread_call_tree(t.id)
                .map(|tree| location_mask(tree, query))
        })
        .collect();
    model::TraceFilter { names, locations }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_by_name_and_location() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../fixtures/chrome-page.json.gz"
        );
        let m = model::TraceModel::parse(&std::fs::read(path).unwrap()).unwrap();
        let q = Query::compile(
            &serde_json::from_str::<QueryExpr>(
                r#"{"type":"text","value":"layout","regex":false,"caseSensitive":false}"#,
            )
            .unwrap(),
        )
        .unwrap();
        let f = trace_filter(&m, &q);
        let names: Vec<&str> = m
            .event_names()
            .iter()
            .zip(&f.names)
            .filter(|(_, &b)| b)
            .map(|(n, _)| &**n)
            .collect();
        assert!(
            names.contains(&"Layout") && names.contains(&"UpdateLayoutTree"),
            "{names:?}"
        );
        let q = Query::compile(
            &serde_json::from_str::<QueryExpr>(
                r#"{"type":"compare","property":"function","op":"=","value":"fib","caseSensitive":true}"#,
            )
            .unwrap(),
        )
        .unwrap();
        let f = trace_filter(&m, &q);
        let main = m.info().default_thread_id as usize;
        assert!(f.locations[main].as_ref().unwrap().iter().any(|&b| b));
        assert!(f.names.iter().all(|&b| !b));
    }
}
