//! Call tree bindings: `.cpuprofile` / `.heapprofile` over `v8-profile-parser`.
//!
//! Method names and result shapes follow `CallTreeMethods` in the TS protocol
//! (vscode-js-profile-core/src/model/protocol.ts). Bulk numeric fields are
//! real typed arrays; everything else is plain objects/arrays.

use std::borrow::Cow;

use js_sys::{
    Array, Float64Array, Int32Array, Object, Reflect, Uint16Array, Uint32Array, Uint8Array,
};
use serde::{Deserialize, Serialize};
use v8_profile_parser as parser;
use v8_profile_parser::{FlameMode, FlameQuery, LocationTable, ProfileKind, SortBy, TreeView};
use wasm_bindgen::prelude::*;

use crate::query::{check_js_query_depth, Query, QueryExpr, QueryTarget};

fn to_js<T: Serialize + ?Sized>(value: &T) -> Result<JsValue, JsError> {
    let serializer = serde_wasm_bindgen::Serializer::new()
        .serialize_maps_as_objects(true)
        .serialize_missing_as_null(true);
    value
        .serialize(&serializer)
        .map_err(|e| JsError::new(&e.to_string()))
}

fn err(e: parser::Error) -> JsError {
    JsError::new(&e.to_string())
}

fn set(obj: &Object, key: &str, value: &JsValue) -> Result<(), JsError> {
    Reflect::set(obj, &JsValue::from_str(key), value)
        .map(|_| ())
        .map_err(|_| JsError::new("failed to set property"))
}

/// A location as seen by the query language.
pub(crate) struct LocationTarget<'a> {
    model: &'a parser::CallTreeModel,
    id: usize,
}

impl QueryTarget for LocationTarget<'_> {
    fn any_text(&self, f: &mut dyn FnMut(&str) -> bool) -> bool {
        let t = self.model.locations();
        f(&t.function_name[self.id]) || f(&t.url[self.id]) || t.src_path(self.id).is_some_and(f)
    }

    fn string_prop(&self, name: &str) -> Option<Cow<'_, str>> {
        let t = self.model.locations();
        match name {
            "function" => Some(Cow::Borrowed(&t.function_name[self.id])),
            "url" => Some(Cow::Borrowed(&t.url[self.id])),
            "path" => Some(Cow::Borrowed(t.query_path(self.id))),
            _ => None,
        }
    }

    fn number_prop(&self, name: &str) -> Option<f64> {
        let cpu = self.model.kind() == ProfileKind::Cpu;
        let stats = || self.model.location_stats(self.id as u32);
        match name {
            "line" => Some(self.model.locations().display_line(self.id) as f64),
            "id" => Some(self.id as f64),
            "selfTime" if cpu => stats().map(|s| s.self_value),
            "totalTime" if cpu => stats().map(|s| s.total_value),
            "selfSize" if !cpu => stats().map(|s| s.self_value),
            "totalSize" if !cpu => stats().map(|s| s.total_value),
            _ => None,
        }
    }
}

/// Evaluates the query once per location.
pub(crate) fn location_mask(model: &parser::CallTreeModel, query: &Query) -> Vec<bool> {
    (0..model.locations().len())
        .map(|id| query.matches(&LocationTarget { model, id }))
        .collect()
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct JsFlameQuery {
    mode: u32,
    start: f64,
    end: f64,
    min_width: f64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct MatchCount {
    match_count: usize,
}

pub(crate) fn locations_to_js(t: &LocationTable) -> Result<JsValue, JsError> {
    let obj = Object::new();
    set(&obj, "functionName", &to_js(&t.function_name)?)?;
    set(&obj, "url", &to_js(&t.url)?)?;
    set(&obj, "lineNumber", &Int32Array::from(&t.line_number[..]))?;
    set(
        &obj,
        "columnNumber",
        &Int32Array::from(&t.column_number[..]),
    )?;
    let category: Vec<u8> = t.category.iter().map(|&c| c as u8).collect();
    set(&obj, "category", &Uint8Array::from(&category[..]))?;
    set(&obj, "src", &to_js(&t.src)?)?;
    Ok(obj.into())
}

/// Incremental `.cpuprofile` parser: `write` successive chunks of the file,
/// then `finish` to get the model. Only the item being parsed is buffered in
/// wasm memory.
#[wasm_bindgen]
#[derive(Default)]
pub struct CpuProfileParser {
    inner: parser::CpuProfileParser,
}

#[wasm_bindgen]
impl CpuProfileParser {
    #[wasm_bindgen(constructor)]
    pub fn new() -> CpuProfileParser {
        CpuProfileParser::default()
    }

    pub fn write(&mut self, chunk: &[u8]) -> Result<(), JsError> {
        self.inner.write(chunk).map_err(err)
    }

    pub fn finish(self) -> Result<CallTreeModel, JsError> {
        self.inner
            .finish()
            .map(|inner| CallTreeModel { inner })
            .map_err(err)
    }
}

/// Incremental `.heapprofile` parser (same interface as `CpuProfileParser`;
/// buffers the chunks, since sampling heap profiles are small).
#[wasm_bindgen]
#[derive(Default)]
pub struct HeapProfileParser {
    inner: parser::HeapProfileParser,
}

#[wasm_bindgen]
impl HeapProfileParser {
    #[wasm_bindgen(constructor)]
    pub fn new() -> HeapProfileParser {
        HeapProfileParser::default()
    }

    pub fn write(&mut self, chunk: &[u8]) -> Result<(), JsError> {
        self.inner.write(chunk).map_err(err)
    }

    pub fn finish(self) -> Result<CallTreeModel, JsError> {
        self.inner
            .finish()
            .map(|inner| CallTreeModel { inner })
            .map_err(err)
    }
}
#[wasm_bindgen]
pub struct CallTreeModel {
    inner: parser::CallTreeModel,
}

impl CallTreeModel {
    /// Wraps a model handle created elsewhere (e.g. a trace thread's call tree).
    pub(crate) fn from_inner(inner: parser::CallTreeModel) -> Self {
        CallTreeModel { inner }
    }
}

#[wasm_bindgen]
impl CallTreeModel {
    #[wasm_bindgen(js_name = fromCpuProfile)]
    pub fn from_cpu_profile(bytes: &[u8]) -> Result<CallTreeModel, JsError> {
        parser::CallTreeModel::from_cpu_profile(bytes)
            .map(|inner| CallTreeModel { inner })
            .map_err(err)
    }

    #[wasm_bindgen(js_name = fromHeapProfile)]
    pub fn from_heap_profile(bytes: &[u8]) -> Result<CallTreeModel, JsError> {
        parser::CallTreeModel::from_heap_profile(bytes)
            .map(|inner| CallTreeModel { inner })
            .map_err(err)
    }

    /// `ICallTreeInfo`.
    #[wasm_bindgen(js_name = getInfo)]
    pub fn get_info(&self) -> Result<JsValue, JsError> {
        let info = self.inner.info();
        let obj = Object::new();
        let kind = match info.kind {
            ProfileKind::Cpu => "cpuprofile",
            ProfileKind::Heap => "heapprofile",
        };
        set(&obj, "kind", &JsValue::from_str(kind))?;
        set(&obj, "total", &JsValue::from_f64(info.total))?;
        if let Some(s) = info.start_time {
            set(&obj, "startTime", &JsValue::from_f64(s))?;
        }
        if let Some(e) = info.end_time {
            set(&obj, "endTime", &JsValue::from_f64(e))?;
        }
        set(&obj, "hasTimeline", &JsValue::from_bool(info.has_timeline))?;
        if let Some(r) = &info.root_path {
            set(&obj, "rootPath", &JsValue::from_str(r))?;
        }
        set(
            &obj,
            "nodeCount",
            &JsValue::from_f64(info.node_count as f64),
        )?;
        set(
            &obj,
            "sampleCount",
            &JsValue::from_f64(info.sample_count as f64),
        )?;
        set(&obj, "locations", &locations_to_js(self.inner.locations())?)?;
        Ok(obj.into())
    }

    /// Sets (or clears, with null/undefined) the filter. Returns `{ matchCount }`.
    #[wasm_bindgen(js_name = setFilter)]
    pub fn set_filter(&mut self, filter: JsValue) -> Result<JsValue, JsError> {
        let mask = if filter.is_null() || filter.is_undefined() {
            None
        } else {
            check_js_query_depth(&filter).map_err(|e| JsError::new(&e))?;
            let expr: QueryExpr =
                serde_wasm_bindgen::from_value(filter).map_err(|e| JsError::new(&e.to_string()))?;
            let query = Query::compile(&expr).map_err(|e| JsError::new(&e))?;
            Some(location_mask(&self.inner, &query))
        };
        let match_count = self.inner.set_filter(mask).map_err(err)?;
        to_js(&MatchCount { match_count })
    }

    /// `ITreeChildrenResult`. A negative `parentId` (-1) means the roots.
    #[wasm_bindgen(js_name = getChildren)]
    pub fn get_children(
        &mut self,
        view: u32,
        parent_id: i32,
        sort: u32,
        offset: u32,
        limit: u32,
    ) -> Result<JsValue, JsError> {
        let view = TreeView::try_from(view).map_err(err)?;
        let sort = SortBy::try_from(sort).map_err(err)?;
        let parent = u32::try_from(parent_id).ok();
        let result = self
            .inner
            .children(view, parent, sort, offset as usize, limit as usize)
            .map_err(err)?;
        to_js(&result)
    }

    /// Row ids from the root down to (and including) `id`, as a plain array.
    #[wasm_bindgen(js_name = getAncestors)]
    pub fn get_ancestors(&mut self, view: u32, id: u32) -> Result<JsValue, JsError> {
        let view = TreeView::try_from(view).map_err(err)?;
        let ids = self.inner.ancestors(view, id).map_err(err)?;
        Ok(ids.into_iter().map(JsValue::from).collect::<Array>().into())
    }

    /// `IFlameBoxes` for an `IFlameQuery`.
    #[wasm_bindgen(js_name = getFlame)]
    pub fn get_flame(&self, query: JsValue) -> Result<JsValue, JsError> {
        let q: JsFlameQuery =
            serde_wasm_bindgen::from_value(query).map_err(|e| JsError::new(&e.to_string()))?;
        let query = FlameQuery {
            mode: FlameMode::try_from(q.mode).map_err(err)?,
            start: q.start,
            end: q.end,
            min_width: q.min_width,
        };
        let f = self.inner.flame(&query).map_err(err)?;
        let obj = Object::new();
        set(&obj, "x1", &Float64Array::from(&f.x1[..]))?;
        set(&obj, "x2", &Float64Array::from(&f.x2[..]))?;
        set(&obj, "depth", &Uint16Array::from(&f.depth[..]))?;
        set(&obj, "locationId", &Uint32Array::from(&f.location_id[..]))?;
        set(&obj, "boxId", &Uint32Array::from(&f.box_id[..]))?;
        if let Some(m) = &f.matches {
            set(&obj, "matches", &Uint8Array::from(&m[..]))?;
        }
        if let Some(a) = &f.aggregate {
            set(&obj, "aggregate", &Uint8Array::from(&a[..]))?;
        }
        set(&obj, "maxDepth", &JsValue::from_f64(f.max_depth as f64))?;
        set(&obj, "total", &JsValue::from_f64(f.total))?;
        Ok(obj.into())
    }

    /// `IFlameBoxDetails | null`.
    #[wasm_bindgen(js_name = getFlameBoxDetails)]
    pub fn get_flame_box_details(&self, mode: u32, box_id: u32) -> Result<JsValue, JsError> {
        let mode = FlameMode::try_from(mode).map_err(err)?;
        match self.inner.flame_box_details(mode, box_id).map_err(err)? {
            Some(d) => to_js(&d),
            None => Ok(JsValue::NULL),
        }
    }

    /// `ILocationStats[]`; unknown ids are skipped.
    #[wasm_bindgen(js_name = getLocationStats)]
    pub fn get_location_stats(&self, location_ids: Vec<u32>) -> Result<JsValue, JsError> {
        let stats: Vec<_> = location_ids
            .into_iter()
            .filter_map(|id| self.inner.location_stats(id))
            .collect();
        to_js(&stats)
    }

    /// `ICallerCalleeRow[]`.
    #[wasm_bindgen(js_name = getCallers)]
    pub fn get_callers(&self, location_id: u32, sort: u32, limit: u32) -> Result<JsValue, JsError> {
        let sort = SortBy::try_from(sort).map_err(err)?;
        to_js(&self.inner.callers(location_id, sort, limit as usize))
    }

    /// `ICallerCalleeRow[]`.
    #[wasm_bindgen(js_name = getCallees)]
    pub fn get_callees(&self, location_id: u32, sort: u32, limit: u32) -> Result<JsValue, JsError> {
        let sort = SortBy::try_from(sort).map_err(err)?;
        to_js(&self.inner.callees(location_id, sort, limit as usize))
    }

    /// `IAnnotationRow[]` for every location whose url or source path has the
    /// given basename.
    #[wasm_bindgen(js_name = getAnnotationsForBasename)]
    pub fn get_annotations_for_basename(&self, basename: &str) -> Result<JsValue, JsError> {
        to_js(&self.inner.annotations_for_basename(basename))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> parser::CallTreeModel {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../fixtures/issue173-recursion.cpuprofile.gz"
        );
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(
            &mut flate2::read::GzDecoder::new(std::fs::File::open(path).unwrap()),
            &mut bytes,
        )
        .unwrap();
        parser::CallTreeModel::from_cpu_profile(&bytes).unwrap()
    }

    fn mask(m: &parser::CallTreeModel, json: &str) -> Vec<bool> {
        let q = Query::compile(&serde_json::from_str::<QueryExpr>(json).unwrap()).unwrap();
        location_mask(m, &q)
    }

    fn names(m: &parser::CallTreeModel, mask: &[bool]) -> Vec<String> {
        let t = m.locations();
        (0..t.len())
            .filter(|&i| mask[i])
            .map(|i| t.function_name[i].clone())
            .collect()
    }

    #[test]
    fn query_properties() {
        let m = model();
        let fac = mask(
            &m,
            r#"{"type":"compare","property":"function","op":"=","value":"fac","caseSensitive":true}"#,
        );
        assert_eq!(names(&m, &fac), vec!["fac"]);
        let text = mask(
            &m,
            r#"{"type":"text","value":"FAC","regex":false,"caseSensitive":false}"#,
        );
        assert!(names(&m, &text).contains(&"fac".to_string()));
        let fac_id = fac.iter().position(|&b| b).unwrap();
        let line = m.locations().display_line(fac_id);
        let by_line = mask(
            &m,
            &format!(
                r#"{{"type":"and","exprs":[{{"type":"compare","property":"line","op":"=","value":{line},"caseSensitive":false}},{{"type":"compare","property":"id","op":"=","value":{fac_id},"caseSensitive":false}}]}}"#
            ),
        );
        assert_eq!(names(&m, &by_line), vec!["fac"]);
        let total = m.location_stats(fac_id as u32).unwrap().total_value;
        let by_total = mask(
            &m,
            &format!(
                r#"{{"type":"compare","property":"totalTime","op":">=","value":{total},"caseSensitive":false}}"#
            ),
        );
        assert!(by_total[fac_id]);
        let size = mask(
            &m,
            r#"{"type":"compare","property":"selfSize","op":">=","value":0,"caseSensitive":false}"#,
        );
        assert!(
            size.iter().all(|&b| !b),
            "heap properties don't apply to CPU profiles"
        );
        let path = mask(
            &m,
            r#"{"type":"compare","property":"path","op":"~","value":"\\.js$","caseSensitive":false}"#,
        );
        assert!(path[fac_id]);
    }
}
