//! Heap snapshot bindings over `v8-heap-parser`. Method names and result
//! shapes match `HeapSnapshotMethods` in the TS protocol
//! (vscode-js-profile-core/src/model/protocol.ts).

use std::borrow::Cow;

use serde::Serialize;
use v8_heap_parser::{
    retainer_graph, Aggregates, EdgeType, NodeType, Pager, SnapshotParser, SortBy,
};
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

#[cfg(target_arch = "wasm32")]
fn now() -> f64 {
    js_sys::Date::now()
}

/// Protocol `NodeType`.
fn node_type_code(t: NodeType) -> u8 {
    match t {
        NodeType::Hidden => 0,
        NodeType::Array => 1,
        NodeType::String => 2,
        NodeType::Object => 3,
        NodeType::Code => 4,
        NodeType::Closure => 5,
        NodeType::RegExp => 6,
        NodeType::Number => 7,
        NodeType::Native => 8,
        NodeType::Synthetic => 9,
        NodeType::ConcatString => 10,
        NodeType::SlicedString => 11,
        NodeType::BigInt => 12,
        NodeType::ObjectShape => 13,
        _ => 14,
    }
}

/// Protocol `EdgeType`.
fn edge_type_code(t: EdgeType) -> u8 {
    match t {
        EdgeType::Context => 0,
        EdgeType::Element => 1,
        EdgeType::Property => 2,
        EdgeType::Internal => 3,
        EdgeType::Hidden => 4,
        EdgeType::Shortcut => 5,
        EdgeType::Weak => 6,
        EdgeType::Invisible => 7,
        _ => 8,
    }
}

fn sort_by(sort: u32) -> SortBy {
    SortBy::from_index(sort).unwrap_or(SortBy::RetainedSize)
}

/// Converts a JS number argument to a count, clamping negatives/NaN to 0.
fn count(v: f64) -> usize {
    if v.is_nan() || v <= 0.0 {
        0
    } else if v >= usize::MAX as f64 {
        usize::MAX
    } else {
        v as usize
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct InfoOut {
    kind: &'static str,
    node_count: f64,
    edge_count: f64,
    total_size: f64,
    root_index: f64,
    detached_count: f64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ClassGroupRow<'a> {
    index: u32,
    name: &'a str,
    count: f64,
    self_size: f64,
    retained_size: f64,
    distance: f64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct NodeRow<'a> {
    index: u32,
    id: f64,
    name: Cow<'a, str>,
    #[serde(rename = "type")]
    typ: u8,
    self_size: f64,
    retained_size: f64,
    distance: f64,
    child_count: f64,
    detached: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct EdgeRow<'a> {
    index: u32,
    id: f64,
    name: Cow<'a, str>,
    #[serde(rename = "type")]
    typ: u8,
    self_size: f64,
    retained_size: f64,
    distance: f64,
    child_count: f64,
    detached: bool,
    edge_name: Cow<'a, str>,
    edge_type: u8,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct RetainerPathNode<'a> {
    index: u32,
    retains_index: u32,
    edge_name: Cow<'a, str>,
    edge_type: u8,
    id: f64,
    name: Cow<'a, str>,
    #[serde(rename = "type")]
    typ: u8,
    self_size: f64,
    retained_size: f64,
    distance: f64,
}

#[derive(Serialize)]
struct Paged<T> {
    rows: Vec<T>,
    total: f64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct MatchCount {
    match_count: f64,
}

#[derive(Serialize)]
struct Timing<'a> {
    phase: &'a str,
    ms: f64,
}

/// Incremental heap snapshot parser: call `write` with successive chunks of
/// the file, then `finish` to build the model.
#[wasm_bindgen]
pub struct HeapSnapshotParser {
    inner: SnapshotParser,
}

impl Default for HeapSnapshotParser {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl HeapSnapshotParser {
    #[wasm_bindgen(constructor)]
    pub fn new() -> HeapSnapshotParser {
        let inner = SnapshotParser::new();
        #[cfg(target_arch = "wasm32")]
        let inner = inner.with_clock(now);
        HeapSnapshotParser { inner }
    }

    pub fn write(&mut self, chunk: &[u8]) -> Result<(), JsError> {
        self.inner
            .write(chunk)
            .map_err(|e| JsError::new(&e.to_string()))
    }

    pub fn finish(self) -> Result<HeapSnapshot, JsError> {
        let snapshot = self
            .inner
            .finish()
            .map_err(|e| JsError::new(&e.to_string()))?;
        Ok(HeapSnapshot::new(snapshot))
    }
}

/// A parsed heap snapshot. See `HeapSnapshotMethods` in the protocol.
#[wasm_bindgen]
pub struct HeapSnapshot {
    snap: v8_heap_parser::HeapSnapshot,
    filtered: Option<Aggregates>,
    pager: Pager,
}

struct NodeTarget<'a> {
    snap: &'a v8_heap_parser::HeapSnapshot,
    index: u32,
}

impl QueryTarget for NodeTarget<'_> {
    fn any_text(&self, f: &mut dyn FnMut(&str) -> bool) -> bool {
        f(self.snap.class_name(self.index)) || f(&self.snap.node_name(self.index))
    }

    fn string_prop(&self, name: &str) -> Option<Cow<'_, str>> {
        match name {
            "name" => Some(self.snap.node_name(self.index)),
            "type" => Some(Cow::Borrowed(self.snap.node_type_name(self.index))),
            _ => None,
        }
    }

    fn number_prop(&self, name: &str) -> Option<f64> {
        let s = self.snap;
        let i = self.index;
        Some(match name {
            "id" => f64::from(s.node_id(i)),
            "selfSize" => s.self_size(i) as f64,
            "retainedSize" => s.retained_size(i) as f64,
            "distance" => f64::from(s.distance(i)),
            "detached" => f64::from(u8::from(s.is_detached(i))),
            _ => return None,
        })
    }
}

impl HeapSnapshot {
    pub fn new(snap: v8_heap_parser::HeapSnapshot) -> Self {
        HeapSnapshot {
            snap,
            filtered: None,
            pager: Pager::new(),
        }
    }

    /// The underlying Rust model.
    pub fn model(&self) -> &v8_heap_parser::HeapSnapshot {
        &self.snap
    }

    fn node_index(&self, v: f64) -> Option<u32> {
        (v.fract() == 0.0 && v >= 0.0 && v < self.snap.node_count() as f64).then_some(v as u32)
    }

    fn node_row(&self, i: u32) -> NodeRow<'_> {
        let s = &self.snap;
        NodeRow {
            index: i,
            id: f64::from(s.node_id(i)),
            name: s.node_name(i),
            typ: node_type_code(s.node_type(i)),
            self_size: s.self_size(i) as f64,
            retained_size: s.retained_size(i) as f64,
            distance: f64::from(s.distance(i)),
            child_count: s.visible_edges(i).count() as f64,
            detached: s.is_detached(i),
        }
    }

    fn edge_row(&self, edge: u32, node: u32) -> EdgeRow<'_> {
        let n = self.node_row(node);
        EdgeRow {
            index: n.index,
            id: n.id,
            name: n.name,
            typ: n.typ,
            self_size: n.self_size,
            retained_size: n.retained_size,
            distance: n.distance,
            child_count: n.child_count,
            detached: n.detached,
            edge_name: self.snap.edge_display_name(edge),
            edge_type: edge_type_code(self.snap.edge_type(edge)),
        }
    }

    /// Applies (or clears) a filter; returns the number of matching nodes.
    pub fn set_filter_expr(&mut self, expr: Option<&QueryExpr>) -> Result<usize, String> {
        let Some(expr) = expr else {
            self.pager.clear();
            self.filtered = None;
            return Ok(self.snap.aggregates().node_count());
        };
        let query = Query::compile(expr)?;
        self.pager.clear();
        let snap = &self.snap;
        let aggs = snap.aggregate(|index| query.matches(&NodeTarget { snap, index }));
        let n = aggs.node_count();
        self.filtered = Some(aggs);
        Ok(n)
    }
}

#[wasm_bindgen]
impl HeapSnapshot {
    #[wasm_bindgen(js_name = getInfo)]
    pub fn get_info(&self) -> Result<JsValue, JsError> {
        let s = &self.snap;
        to_js(&InfoOut {
            kind: "heapsnapshot",
            node_count: s.node_count() as f64,
            edge_count: s.edge_count() as f64,
            total_size: s.total_size() as f64,
            root_index: f64::from(s.root_index()),
            detached_count: s.detached_count() as f64,
        })
    }

    /// Sets (or clears, with `null`) the filter applied to class groups and
    /// class members. Returns `{ matchCount }`, the number of matching nodes.
    #[wasm_bindgen(js_name = setFilter)]
    pub fn set_filter(&mut self, filter: JsValue) -> Result<JsValue, JsError> {
        let expr: Option<QueryExpr> = if filter.is_null() || filter.is_undefined() {
            None
        } else {
            // Bound nesting before serde-wasm-bindgen recurses over it.
            check_js_query_depth(&filter).map_err(|e| JsError::new(&e))?;
            Some(serde_wasm_bindgen::from_value(filter).map_err(|e| JsError::new(&e.to_string()))?)
        };
        let n = self
            .set_filter_expr(expr.as_ref())
            .map_err(|e| JsError::new(&e))?;
        to_js(&MatchCount {
            match_count: n as f64,
        })
    }

    #[wasm_bindgen(js_name = getClassGroups)]
    pub fn get_class_groups(
        &mut self,
        offset: f64,
        limit: f64,
        sort: u32,
    ) -> Result<JsValue, JsError> {
        let snap = &self.snap;
        let aggs = self.filtered.as_ref().unwrap_or_else(|| snap.aggregates());
        let page = self
            .pager
            .class_groups(snap, aggs, sort_by(sort), count(offset), count(limit));
        let rows: Vec<ClassGroupRow> = page
            .items
            .iter()
            .map(|&g| {
                let g = &aggs.groups()[g as usize];
                ClassGroupRow {
                    index: g.key,
                    name: snap.class_key_name(g.key),
                    count: f64::from(g.count),
                    self_size: g.self_size as f64,
                    retained_size: g.retained_size as f64,
                    distance: f64::from(g.distance),
                }
            })
            .collect();
        to_js(&Paged {
            rows,
            total: page.total as f64,
        })
    }

    #[wasm_bindgen(js_name = getClassMembers)]
    pub fn get_class_members(
        &mut self,
        group_index: f64,
        offset: f64,
        limit: f64,
        sort: u32,
    ) -> Result<JsValue, JsError> {
        let snap = &self.snap;
        let aggs = self.filtered.as_ref().unwrap_or_else(|| snap.aggregates());
        let key = (group_index.fract() == 0.0
            && group_index >= 0.0
            && group_index <= f64::from(u32::MAX))
        .then_some(group_index as u32);
        let page = key.and_then(|key| {
            self.pager
                .class_members(snap, aggs, key, sort_by(sort), count(offset), count(limit))
        });
        let (items, total) = page.map(|p| (p.items, p.total)).unwrap_or_default();
        let rows: Vec<NodeRow> = items.iter().map(|&i| self.node_row(i)).collect();
        to_js(&Paged {
            rows,
            total: total as f64,
        })
    }

    #[wasm_bindgen(js_name = getNodeChildren)]
    pub fn get_node_children(
        &mut self,
        node_index: f64,
        offset: f64,
        limit: f64,
        sort: u32,
    ) -> Result<JsValue, JsError> {
        let Some(node) = self.node_index(node_index) else {
            return to_js(&Paged::<()> {
                rows: vec![],
                total: 0.0,
            });
        };
        let page =
            self.pager
                .children(&self.snap, node, sort_by(sort), count(offset), count(limit));
        let rows: Vec<EdgeRow> = page
            .items
            .iter()
            .map(|&e| self.edge_row(e, self.snap.edge_target(e)))
            .collect();
        to_js(&Paged {
            rows,
            total: page.total as f64,
        })
    }

    #[wasm_bindgen(js_name = getRetainers)]
    pub fn get_retainers(
        &mut self,
        node_index: f64,
        offset: f64,
        limit: f64,
        sort: u32,
    ) -> Result<JsValue, JsError> {
        let Some(node) = self.node_index(node_index) else {
            return to_js(&Paged::<()> {
                rows: vec![],
                total: 0.0,
            });
        };
        let page =
            self.pager
                .retainers(&self.snap, node, sort_by(sort), count(offset), count(limit));
        let rows: Vec<EdgeRow> = page
            .items
            .iter()
            .map(|&slot| {
                self.edge_row(self.snap.retainer_edge(slot), self.snap.retainer_node(slot))
            })
            .collect();
        to_js(&Paged {
            rows,
            total: page.total as f64,
        })
    }

    #[wasm_bindgen(js_name = getRetainerGraph)]
    pub fn get_retainer_graph(
        &self,
        node_index: f64,
        max_depth: f64,
        max_nodes: f64,
    ) -> Result<JsValue, JsError> {
        let Some(node) = self.node_index(node_index) else {
            return to_js(&Vec::<()>::new());
        };
        let s = &self.snap;
        let depth = u32::try_from(count(max_depth)).unwrap_or(u32::MAX);
        let steps = retainer_graph(s, node, depth, count(max_nodes));
        let rows: Vec<RetainerPathNode> = steps
            .iter()
            .map(|st| RetainerPathNode {
                index: st.node,
                retains_index: st.retains,
                edge_name: st
                    .edge
                    .map(|e| s.edge_display_name(e))
                    .unwrap_or(Cow::Borrowed("")),
                edge_type: edge_type_code(st.edge.map_or(EdgeType::Internal, |e| s.edge_type(e))),
                id: f64::from(s.node_id(st.node)),
                name: s.node_name(st.node),
                typ: node_type_code(s.node_type(st.node)),
                self_size: s.self_size(st.node) as f64,
                retained_size: s.retained_size(st.node) as f64,
                distance: f64::from(s.distance(st.node)),
            })
            .collect();
        to_js(&rows)
    }

    #[wasm_bindgen(js_name = getNode)]
    pub fn get_node(&self, node_index: f64) -> Result<JsValue, JsError> {
        match self.node_index(node_index) {
            Some(i) => to_js(&self.node_row(i)),
            None => Ok(JsValue::NULL),
        }
    }

    /// Finds a node by its "@id".
    #[wasm_bindgen(js_name = findById)]
    pub fn find_by_id(&self, id: f64) -> Result<JsValue, JsError> {
        let found = (id.fract() == 0.0 && id >= 0.0)
            .then(|| self.snap.find_by_id(id as u64))
            .flatten();
        match found {
            Some(i) => to_js(&self.node_row(i)),
            None => Ok(JsValue::NULL),
        }
    }

    /// Not part of the protocol: phase timings (ms) recorded while loading.
    #[wasm_bindgen(js_name = getTimings)]
    pub fn get_timings(&self) -> Result<JsValue, JsError> {
        let t: Vec<Timing> = self
            .snap
            .timings()
            .iter()
            .map(|(phase, ms)| Timing { phase, ms: *ms })
            .collect();
        to_js(&t)
    }

    /// Not part of the protocol: approximate bytes used by the model.
    #[wasm_bindgen(js_name = memoryUsage)]
    pub fn memory_usage(&self) -> f64 {
        self.snap.memory_usage() as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(name: &str) -> HeapSnapshot {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../fixtures")
            .join(name);
        let mut p = HeapSnapshotParser::new();
        for chunk in std::fs::read(path).unwrap().chunks(4096) {
            p.inner.write(chunk).unwrap();
        }
        HeapSnapshot::new(p.inner.finish().unwrap())
    }

    fn expr(json: &str) -> QueryExpr {
        serde_json::from_str(json).unwrap()
    }

    fn filter(h: &mut HeapSnapshot, json: &str) -> Result<usize, String> {
        h.set_filter_expr(Some(&expr(json)))
    }

    #[test]
    fn filter_text_matches_name_and_class() {
        let mut h = load("dom-detached.heapsnapshot");
        let all = h.set_filter_expr(None).unwrap();
        assert_eq!(all, h.model().aggregates().node_count());

        // Class name match; only matching groups remain.
        let n = filter(
            &mut h,
            r#"{"type":"text","value":"detached <","regex":false,"caseSensitive":false}"#,
        )
        .unwrap();
        assert_eq!(n, 2);
        assert_eq!(h.filtered.as_ref().unwrap().groups().len(), 2);

        // Node name (not class name) match: `{a, b}` is in class "Object".
        let n = filter(
            &mut h,
            r#"{"type":"text","value":"{a, b}","regex":false,"caseSensitive":true}"#,
        )
        .unwrap();
        assert_eq!(n, 1);
    }

    #[test]
    fn filter_properties() {
        let mut h = load("dom-detached.heapsnapshot");
        let n = filter(
            &mut h,
            r#"{"type":"and","exprs":[
                {"type":"compare","property":"type","op":"=","value":"native","caseSensitive":false},
                {"type":"compare","property":"detached","op":"=","value":1,"caseSensitive":false}]}"#,
        )
        .unwrap();
        assert_eq!(n, 2);
        let n = filter(
            &mut h,
            r#"{"type":"compare","property":"retainedSize","op":">=","value":280,"caseSensitive":false}"#,
        )
        .unwrap();
        assert_eq!(n, 3);
        let n = filter(
            &mut h,
            r#"{"type":"compare","property":"id","op":"=","value":47,"caseSensitive":false}"#,
        )
        .unwrap();
        assert_eq!(n, 1);
        // Group sizes reflect only the matching members.
        let g = &h.filtered.as_ref().unwrap().groups()[0];
        assert_eq!((g.count, g.self_size, g.retained_size), (1, 48, 48));

        assert!(filter(
            &mut h,
            r#"{"type":"text","value":"(","regex":true,"caseSensitive":false}"#
        )
        .is_err());
    }

    #[test]
    fn filtered_class_members() {
        let mut h = load("dom-detached.heapsnapshot");
        let n = filter(
            &mut h,
            r#"{"type":"compare","property":"selfSize","op":">=","value":40,"caseSensitive":false}"#,
        )
        .unwrap();
        let aggs = h.filtered.take().unwrap();
        let mut seen = 0;
        for g in aggs.groups() {
            let page = h
                .pager
                .class_members(&h.snap, &aggs, g.key, SortBy::SelfSize, 0, usize::MAX)
                .unwrap();
            assert_eq!(page.total, g.count as usize);
            assert!(page.items.iter().all(|&i| h.snap.self_size(i) >= 40));
            seen += page.total;
        }
        assert_eq!(seen, n);
        // Groups with no matching member are omitted, so their members too.
        let foo = h.model().class_key(h.model().find_by_id(39).unwrap());
        assert!(h
            .pager
            .class_members(&h.snap, &aggs, foo, SortBy::SelfSize, 0, 10)
            .is_none());
    }

    #[test]
    fn protocol_codes() {
        assert_eq!(node_type_code(NodeType::ObjectShape), 13);
        assert_eq!(node_type_code(NodeType::Symbol), 14);
        assert_eq!(edge_type_code(EdgeType::Weak), 6);
        assert_eq!(count(-1.0), 0);
        assert_eq!(count(f64::INFINITY), usize::MAX);
        assert_eq!(count(f64::NAN), 0);
    }
}
