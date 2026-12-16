//! The indexed heap snapshot model. All per-node and per-edge data is kept
//! in flat columns indexed by node ordinal ("node index") or edge ordinal.
//!
//! The analysis is a port of Chrome DevTools' `HeapSnapshot.ts`
//! (devtools-frontend `front_end/entrypoints/heap_snapshot_worker`), so that
//! sizes, distances and class names match what DevTools shows.

use std::{borrow::Cow, collections::HashMap, ops::Range, sync::OnceLock};

use regex_lite::Regex;

use crate::{
    classes::{self, Aggregates, ClassTable},
    dominators,
    error::{Error, Result},
    parser::Clock,
    strings::{js_len, js_parse_int, StringTable},
};

/// V8 heap node types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum NodeType {
    Hidden,
    Array,
    String,
    Object,
    Code,
    Closure,
    RegExp,
    Number,
    Native,
    Synthetic,
    ConcatString,
    SlicedString,
    Symbol,
    BigInt,
    ObjectShape,
    Other,
}

impl NodeType {
    fn from_name(s: &str) -> Self {
        match s {
            "hidden" => Self::Hidden,
            "array" => Self::Array,
            "string" => Self::String,
            "object" => Self::Object,
            "code" => Self::Code,
            "closure" => Self::Closure,
            "regexp" => Self::RegExp,
            "number" => Self::Number,
            "native" => Self::Native,
            "synthetic" => Self::Synthetic,
            "concatenated string" => Self::ConcatString,
            "sliced string" => Self::SlicedString,
            "symbol" => Self::Symbol,
            "bigint" => Self::BigInt,
            "object shape" => Self::ObjectShape,
            _ => Self::Other,
        }
    }
}

/// V8 heap edge types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum EdgeType {
    Context,
    Element,
    Property,
    Internal,
    Hidden,
    Shortcut,
    Weak,
    Invisible,
    Other,
}

impl EdgeType {
    fn from_name(s: &str) -> Self {
        match s {
            "context" => Self::Context,
            "element" => Self::Element,
            "property" => Self::Property,
            "internal" => Self::Internal,
            "hidden" => Self::Hidden,
            "shortcut" => Self::Shortcut,
            "weak" => Self::Weak,
            "invisible" => Self::Invisible,
            _ => Self::Other,
        }
    }

    /// Whether `name_or_index` refers to the strings table (DevTools'
    /// `hasStringName` before the shortcut special case).
    pub fn has_string_name(self) -> bool {
        !matches!(self, EdgeType::Element | EdgeType::Hidden)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Context => "context",
            Self::Element => "element",
            Self::Property => "property",
            Self::Internal => "internal",
            Self::Hidden => "hidden",
            Self::Shortcut => "shortcut",
            Self::Weak => "weak",
            Self::Invisible => "invisible",
            Self::Other => "other",
        }
    }
}

/// DOM link state of a node (`detachedness` field).
pub const DOM_UNKNOWN: u8 = 0;
pub const DOM_ATTACHED: u8 = 1;
pub const DOM_DETACHED: u8 = 2;

pub(crate) const FLAG_DETACHED_DOM_TREE_NODE: u8 = 2;
pub(crate) const FLAG_PAGE_OBJECT: u8 = 4;

/// DevTools' `baseSystemDistance`.
pub const BASE_SYSTEM_DISTANCE: i32 = 100_000_000;
/// DevTools' `noDistance`: the node is unreachable without weak edges.
pub const NO_DISTANCE: i32 = -5;

/// Columns as parsed from the file, before indexing.
#[derive(Default)]
pub(crate) struct RawSnapshot {
    pub node_type: Vec<u8>,
    pub node_name: Vec<u32>,
    pub node_id: Vec<u32>,
    pub self_size: Vec<u32>,
    pub first_edge: Vec<u32>,
    pub detachedness: Vec<u8>,
    pub edge_type: Vec<u8>,
    pub edge_name: Vec<u32>,
    pub edge_to: Vec<u32>,
    pub strings: StringTable,
    /// `[node ordinal, script id, line, column]`
    pub locations: Vec<[u32; 4]>,
    pub has_detachedness: bool,
    pub node_type_names: Vec<String>,
    pub edge_type_names: Vec<String>,
    pub extra_native_bytes: u64,
    pub root: u32,
}

/// A simple fixed-size bit set.
#[derive(Default)]
pub(crate) struct BitSet(Vec<u64>);

impl BitSet {
    pub fn new(len: usize) -> Self {
        BitSet(vec![0; len.div_ceil(64)])
    }

    #[inline]
    pub fn get(&self, i: usize) -> bool {
        self.0
            .get(i / 64)
            .is_some_and(|w| w & (1u64 << (i % 64)) != 0)
    }

    #[inline]
    pub fn set(&mut self, i: usize) {
        if let Some(w) = self.0.get_mut(i / 64) {
            *w |= 1u64 << (i % 64);
        }
    }

    pub fn heap_size(&self) -> usize {
        self.0.capacity() * 8
    }
}

/// A parsed and fully indexed V8 heap snapshot.
pub struct HeapSnapshot {
    pub(crate) strings: StringTable,
    node_type_names: Vec<String>,
    node_kinds: Vec<NodeType>,
    edge_type_names: Vec<String>,
    edge_kinds: Vec<EdgeType>,

    pub(crate) node_type: Vec<u8>,
    pub(crate) node_name: Vec<u32>,
    node_id: Vec<u32>,
    pub(crate) self_size: Vec<u32>,
    pub(crate) first_edge: Vec<u32>,
    detachedness: Vec<u8>,
    flags: Vec<u8>,

    pub(crate) edge_type: Vec<u8>,
    pub(crate) edge_name: Vec<u32>,
    pub(crate) edge_to: Vec<u32>,

    first_retainer: Vec<u32>,
    retainer_node: Vec<u32>,
    retainer_edge: Vec<u32>,
    essential: BitSet,

    dominator: Vec<u32>,
    pub(crate) retained: Vec<u64>,
    pub(crate) distance: Vec<i32>,
    pub(crate) first_dominated: Vec<u32>,
    pub(crate) dominated: Vec<u32>,

    pub(crate) classes: ClassTable,
    aggregates: Aggregates,

    root: u32,
    extra_native_bytes: u64,
    detached_count: usize,
    timings: Vec<(&'static str, f64)>,
    /// Length of the strictly increasing prefix of `node_id`.
    sorted_id_prefix: usize,
    /// Sorted `(id, node index)` for nodes after that prefix, built on first use.
    id_tail_index: OnceLock<Vec<(u32, u32)>>,
}

/// Recognizes WeakMap ephemeron edge names, which look like
/// `"12 / part of key (Foo @123) -> value (Bar @456) pair in WeakMap (table @789)"`.
pub(crate) struct WeakMapNames {
    re: Regex,
    /// 0: unknown, 1: not a WeakMap edge name, 2: is one.
    state: Vec<u8>,
}

pub(crate) struct WeakMapEdge<'a> {
    pub duplicated_part: &'a str,
    pub table_id: f64,
}

impl WeakMapNames {
    pub fn new(string_count: usize) -> Self {
        WeakMapNames {
            re: Regex::new(
                r"^\d+(?P<dup> / part of key \(.*? @\d+\) -> value \(.*? @\d+\) pair in WeakMap \(table @(?P<table>\d+)\))$",
            )
            .expect("valid regex"),
            state: vec![0; string_count],
        }
    }

    pub fn parse<'a>(&mut self, strings: &'a StringTable, index: u32) -> Option<WeakMapEdge<'a>> {
        let i = index as usize;
        if self.state.get(i).copied().unwrap_or(1) == 1 {
            return None;
        }
        let s = strings.get(index);
        if !s.contains(" pair in WeakMap (table @") {
            self.state[i] = 1;
            return None;
        }
        let Some(caps) = self.re.captures(s) else {
            self.state[i] = 1;
            return None;
        };
        self.state[i] = 2;
        let dup = caps.name("dup")?;
        let table = caps.name("table")?;
        Some(WeakMapEdge {
            duplicated_part: &s[dup.start()..dup.end()],
            table_id: js_parse_int(table.as_str()).unwrap_or(f64::NAN),
        })
    }
}

struct Timer {
    clock: Option<Clock>,
    last: f64,
    timings: Vec<(&'static str, f64)>,
}

impl Timer {
    fn lap(&mut self, name: &'static str) {
        if let Some(c) = self.clock {
            let now = c();
            self.timings.push((name, now - self.last));
            self.last = now;
        }
    }
}

impl HeapSnapshot {
    pub(crate) fn build(mut raw: RawSnapshot, clock: Option<Clock>, parse_ms: f64) -> Result<Self> {
        let mut timer = Timer {
            clock,
            last: clock.map(|c| c()).unwrap_or(0.0),
            timings: if clock.is_some() {
                vec![("parse", parse_ms)]
            } else {
                vec![]
            },
        };

        let n = raw.node_type.len();
        if n == 0 {
            return Err(Error::invalid("snapshot has no nodes"));
        }
        if n >= u32::MAX as usize - 1 {
            return Err(Error::TooLarge("too many nodes".into()));
        }
        let column_ok = raw.node_name.len() == n
            && raw.node_id.len() == n
            && raw.self_size.len() == n
            && raw.first_edge.len() == n + 1
            && (!raw.has_detachedness || raw.detachedness.len() == n);
        if !column_ok {
            return Err(Error::invalid("node array has an inconsistent length"));
        }
        let m = raw.edge_type.len();
        if raw.edge_name.len() != m || raw.edge_to.len() != m {
            return Err(Error::invalid("edge array has an inconsistent length"));
        }
        if raw.first_edge[n] as usize != m {
            return Err(Error::invalid(format!(
                "nodes reference {} edges but the snapshot has {m}",
                raw.first_edge[n]
            )));
        }
        if raw.root as usize >= n {
            return Err(Error::invalid("root_index out of range"));
        }
        if let Some(bad) = raw.edge_to.iter().find(|&&t| t as usize >= n) {
            return Err(Error::invalid(format!("edge points to missing node {bad}")));
        }
        let string_count = raw.strings.len();
        if raw.node_name.iter().any(|&s| s as usize >= string_count) {
            return Err(Error::invalid("node name out of range"));
        }

        let node_kinds: Vec<NodeType> = raw
            .node_type_names
            .iter()
            .map(|s| NodeType::from_name(s))
            .collect();
        // DevTools appends an "invisible" edge type after the snapshot's own.
        let mut edge_type_names = raw.edge_type_names;
        edge_type_names.push("invisible".to_string());
        let edge_kinds: Vec<EdgeType> = edge_type_names
            .iter()
            .map(|s| EdgeType::from_name(s))
            .collect();
        for (t, name) in raw.edge_type.iter().zip(&raw.edge_name) {
            let kind = edge_kinds
                .get(*t as usize)
                .copied()
                .unwrap_or(EdgeType::Other);
            if kind.has_string_name() && *name as usize >= string_count {
                return Err(Error::invalid("edge name out of range"));
            }
        }

        // Columns grew geometrically while parsing; release the slack.
        raw.node_type.shrink_to_fit();
        raw.node_name.shrink_to_fit();
        raw.node_id.shrink_to_fit();
        raw.self_size.shrink_to_fit();
        raw.first_edge.shrink_to_fit();
        raw.detachedness.shrink_to_fit();
        raw.edge_type.shrink_to_fit();
        raw.edge_name.shrink_to_fit();
        raw.edge_to.shrink_to_fit();
        raw.locations.shrink_to_fit();

        let detachedness = if raw.has_detachedness {
            raw.detachedness
        } else {
            vec![0; n]
        };

        let mut s = HeapSnapshot {
            strings: raw.strings,
            node_type_names: raw.node_type_names,
            node_kinds,
            edge_type_names,
            edge_kinds,
            node_type: raw.node_type,
            node_name: raw.node_name,
            node_id: raw.node_id,
            self_size: raw.self_size,
            first_edge: raw.first_edge,
            detachedness,
            flags: Vec::new(),
            edge_type: raw.edge_type,
            edge_name: raw.edge_name,
            edge_to: raw.edge_to,
            first_retainer: Vec::new(),
            retainer_node: Vec::new(),
            retainer_edge: Vec::new(),
            essential: BitSet::default(),
            dominator: Vec::new(),
            retained: Vec::new(),
            distance: Vec::new(),
            first_dominated: Vec::new(),
            dominated: Vec::new(),
            classes: ClassTable::default(),
            aggregates: Aggregates::default(),
            root: raw.root,
            extra_native_bytes: raw.extra_native_bytes,
            detached_count: 0,
            timings: Vec::new(),
            sorted_id_prefix: 0,
            id_tail_index: OnceLock::new(),
        };
        s.sorted_id_prefix = 1 + s.node_id.windows(2).take_while(|w| w[0] < w[1]).count();
        timer.lap("validate");

        s.build_retainers();
        timer.lap("retainers");

        if raw.has_detachedness {
            s.propagate_dom_state();
        } else {
            s.legacy_detachedness();
        }
        s.calculate_flags();
        timer.lap("dom state and flags");

        let mut weak_maps = WeakMapNames::new(s.strings.len());
        s.essential = s.essential_edges(&mut weak_maps);
        timer.lap("essential edges");

        s.calculate_shallow_sizes();
        timer.lap("shallow sizes");

        let (dominator, retained) = dominators::dominators_and_retained_sizes(&s);
        s.dominator = dominator;
        s.retained = retained;
        timer.lap("dominators and retained sizes");

        let (first_dominated, dominated) = dominators::dominated_nodes(&s.dominator, s.root);
        s.first_dominated = first_dominated;
        s.dominated = dominated;
        timer.lap("dominated nodes");

        s.distance = s.calculate_distances(&mut weak_maps);
        drop(weak_maps);
        timer.lap("distances");

        s.classes = classes::build_class_table(&s, raw.locations);
        timer.lap("class names");

        s.aggregates = classes::aggregate(&s, None::<fn(u32) -> bool>);
        timer.lap("aggregates");

        s.strings.shrink_to_fit();
        s.timings = timer.timings;
        Ok(s)
    }

    // ---------------------------------------------------------------------
    // Accessors
    // ---------------------------------------------------------------------

    pub fn node_count(&self) -> usize {
        self.node_type.len()
    }

    pub fn edge_count(&self) -> usize {
        self.edge_type.len()
    }

    /// Ordinal of the synthetic root node.
    pub fn root_index(&self) -> u32 {
        self.root
    }

    /// DevTools' "Total": root retained size plus `extra_native_bytes`.
    pub fn total_size(&self) -> u64 {
        self.retained_size(self.root) + self.extra_native_bytes
    }

    /// Number of detached DOM nodes (native nodes in the detached state).
    pub fn detached_count(&self) -> usize {
        self.detached_count
    }

    /// Phase timings in milliseconds, recorded while building the snapshot.
    pub fn timings(&self) -> &[(&'static str, f64)] {
        &self.timings
    }

    #[inline]
    fn idx(i: u32) -> usize {
        i as usize
    }

    pub fn node_id(&self, i: u32) -> u32 {
        self.node_id[Self::idx(i)]
    }

    #[inline]
    pub fn node_type(&self, i: u32) -> NodeType {
        self.node_kinds
            .get(self.node_type[Self::idx(i)] as usize)
            .copied()
            .unwrap_or(NodeType::Other)
    }

    /// The node type as named in the snapshot, e.g. `"object"`.
    pub fn node_type_name(&self, i: u32) -> &str {
        self.node_type_names
            .get(self.node_type[Self::idx(i)] as usize)
            .map(String::as_str)
            .unwrap_or("")
    }

    /// The raw node name (with DevTools' "Detached " prefix applied to
    /// detached DOM nodes).
    pub fn raw_name(&self, i: u32) -> &str {
        self.strings.get(self.node_name[Self::idx(i)])
    }

    /// Self size as DevTools reports it (after attributing the size of owned
    /// internal arrays to their owner).
    pub fn self_size(&self, i: u32) -> u64 {
        u64::from(self.self_size[Self::idx(i)])
    }

    pub fn retained_size(&self, i: u32) -> u64 {
        self.retained[Self::idx(i)]
    }

    /// Distance from the root, as in DevTools. Nodes not reachable from user
    /// roots have distances at or above [`BASE_SYSTEM_DISTANCE`]; nodes
    /// only reachable through weak edges have [`NO_DISTANCE`].
    pub fn distance(&self, i: u32) -> i32 {
        self.distance[Self::idx(i)]
    }

    /// Immediate dominator. The root dominates itself.
    pub fn dominator(&self, i: u32) -> u32 {
        self.dominator[Self::idx(i)]
    }

    /// Nodes immediately dominated by `i`.
    pub fn dominated(&self, i: u32) -> &[u32] {
        let i = Self::idx(i);
        &self.dominated[self.first_dominated[i] as usize..self.first_dominated[i + 1] as usize]
    }

    /// The propagated DOM link state ([`DOM_UNKNOWN`], [`DOM_ATTACHED`] or
    /// [`DOM_DETACHED`]).
    pub fn detachedness(&self, i: u32) -> u8 {
        self.detachedness[Self::idx(i)] & 3
    }

    /// Whether this is a detached DOM node (DevTools' `detachedDOMTreeNode`).
    pub fn is_detached(&self, i: u32) -> bool {
        self.flags[Self::idx(i)] & FLAG_DETACHED_DOM_TREE_NODE != 0
    }

    /// Class (summary group) key of the node.
    pub fn class_key(&self, i: u32) -> u32 {
        self.classes.node_key[Self::idx(i)]
    }

    /// DevTools class name, e.g. `"Object"`, `"(string)"`, `"{a, b}"` or
    /// `"Detached <div>"`.
    pub fn class_name(&self, i: u32) -> &str {
        self.class_key_name(self.class_key(i))
    }

    pub fn class_key_name(&self, key: u32) -> &str {
        self.classes.key_name(key)
    }

    /// Number of distinct class keys. Keys are `0..class_key_count()`.
    pub fn class_key_count(&self) -> usize {
        self.classes.key_count()
    }

    /// Node name as DevTools displays it: concatenated strings are flattened
    /// and plain objects get a `{prop, ...}` preview.
    pub fn node_name(&self, i: u32) -> Cow<'_, str> {
        match self.node_type(i) {
            NodeType::ConcatString => Cow::Owned(self.cons_string_name(i)),
            NodeType::Object if self.raw_name(i) == "Object" => {
                Cow::Owned(self.plain_object_name(i))
            }
            _ => Cow::Borrowed(self.raw_name(i)),
        }
    }

    pub fn edges(&self, i: u32) -> Range<u32> {
        let i = Self::idx(i);
        self.first_edge[i]..self.first_edge[i + 1]
    }

    pub fn edges_len(&self, i: u32) -> u32 {
        let r = self.edges(i);
        r.end - r.start
    }

    #[inline]
    pub fn edge_target(&self, e: u32) -> u32 {
        self.edge_to[e as usize]
    }

    #[inline]
    pub fn edge_type(&self, e: u32) -> EdgeType {
        self.edge_kinds
            .get(self.edge_type[e as usize] as usize)
            .copied()
            .unwrap_or(EdgeType::Other)
    }

    /// The edge type as named in the snapshot, e.g. `"property"`.
    pub fn edge_type_name(&self, e: u32) -> &str {
        self.edge_type_names
            .get(self.edge_type[e as usize] as usize)
            .map(String::as_str)
            .unwrap_or("")
    }

    /// The edge name as in DevTools' `Edge.name()`: the property name for
    /// string-named edges, or the index for element and hidden edges.
    pub fn edge_name(&self, e: u32) -> Cow<'_, str> {
        let t = self.edge_type(e);
        let raw = self.edge_name[e as usize];
        if !t.has_string_name() {
            return Cow::Owned(raw.to_string());
        }
        let name = self.strings.get(raw);
        if t == EdgeType::Shortcut {
            if let Some(n) = js_parse_int(name) {
                return Cow::Owned(format_js_number(n));
            }
        }
        Cow::Borrowed(name)
    }

    /// Whether the edge name refers to a string (DevTools `hasStringName`).
    pub fn edge_has_string_name(&self, e: u32) -> bool {
        let t = self.edge_type(e);
        if t == EdgeType::Shortcut {
            return js_parse_int(self.strings.get(self.edge_name[e as usize])).is_none();
        }
        t.has_string_name()
    }

    /// The edge name as shown in DevTools' object grids: `[3]` for
    /// elements, `(empty)` for empty names, and the plain name otherwise.
    pub fn edge_display_name(&self, e: u32) -> Cow<'_, str> {
        let name = self.edge_name(e);
        if name.is_empty() {
            return Cow::Borrowed("(empty)");
        }
        if self.edge_type(e) == EdgeType::Element {
            return Cow::Owned(format!("[{name}]"));
        }
        name
    }

    /// Whether the edge is considered when computing dominators.
    pub fn is_essential_edge(&self, e: u32) -> bool {
        self.essential.get(e as usize)
    }

    /// Range of retainer slots for node `i`; see [`Self::retainer_node`].
    pub fn retainers(&self, i: u32) -> Range<u32> {
        let i = Self::idx(i);
        self.first_retainer[i]..self.first_retainer[i + 1]
    }

    pub fn retainer_node(&self, slot: u32) -> u32 {
        self.retainer_node[slot as usize]
    }

    pub fn retainer_edge(&self, slot: u32) -> u32 {
        self.retainer_edge[slot as usize]
    }

    /// Outgoing edges shown in DevTools' containment views (non-invisible).
    pub fn visible_edges(&self, i: u32) -> impl Iterator<Item = u32> + '_ {
        self.edges(i)
            .filter(move |&e| self.edge_type(e) != EdgeType::Invisible)
    }

    /// Retainer slots shown in DevTools' retainers view: excludes weak and
    /// invisible edges and edges from the root.
    pub fn visible_retainers(&self, i: u32) -> impl Iterator<Item = u32> + '_ {
        self.retainers(i).filter(move |&r| {
            let e = self.retainer_edge(r);
            let t = self.edge_type(e);
            t != EdgeType::Invisible && t != EdgeType::Weak && self.retainer_node(r) != self.root
        })
    }

    #[cfg(test)]
    pub(crate) fn sorted_id_prefix_for_test(&self) -> usize {
        self.sorted_id_prefix
    }

    /// Finds a node by its V8 object id (`@123`) in O(log n).
    ///
    /// V8 assigns increasing ids, so nodes normally form a sorted prefix,
    /// sometimes followed by a short unsorted tail (e.g. V8's synthetic
    /// number nodes or embedder nodes). The prefix is binary searched; the
    /// tail gets a sorted index built on first use. As in DevTools, the
    /// first node with a duplicated id wins.
    pub fn find_by_id(&self, id: u64) -> Option<u32> {
        let id = u32::try_from(id).ok()?;
        let prefix = &self.node_id[..self.sorted_id_prefix];
        if let Ok(p) = prefix.binary_search(&id) {
            return Some(p as u32);
        }
        if self.sorted_id_prefix == self.node_id.len() {
            return None;
        }
        let tail = self.id_tail_index.get_or_init(|| {
            let mut v: Vec<(u32, u32)> = (self.sorted_id_prefix..self.node_id.len())
                .map(|i| (self.node_id[i], i as u32))
                .collect();
            v.sort_unstable();
            v
        });
        let p = tail.partition_point(|&(x, _)| x < id);
        tail.get(p).filter(|&&(x, _)| x == id).map(|&(_, i)| i)
    }
    /// Class aggregates over all nodes (the DevTools summary view).
    pub fn aggregates(&self) -> &Aggregates {
        &self.aggregates
    }

    /// Class aggregates over nodes matching `filter`. Groups without any
    /// matching node are omitted.
    pub fn aggregate(&self, filter: impl Fn(u32) -> bool) -> Aggregates {
        classes::aggregate(self, Some(filter))
    }

    /// Approximate heap memory used by the model, in bytes.
    pub fn memory_usage(&self) -> usize {
        fn v<T>(x: &Vec<T>) -> usize {
            x.capacity() * std::mem::size_of::<T>()
        }
        self.strings.heap_size()
            + v(&self.node_type)
            + v(&self.node_name)
            + v(&self.node_id)
            + v(&self.self_size)
            + v(&self.first_edge)
            + v(&self.detachedness)
            + v(&self.flags)
            + v(&self.edge_type)
            + v(&self.edge_name)
            + v(&self.edge_to)
            + v(&self.first_retainer)
            + v(&self.retainer_node)
            + v(&self.retainer_edge)
            + self.essential.heap_size()
            + v(&self.dominator)
            + v(&self.retained)
            + v(&self.distance)
            + v(&self.first_dominated)
            + v(&self.dominated)
            + self.classes.heap_size()
            + self.aggregates.heap_size()
            + self.id_tail_index.get().map_or(0, |v| v.capacity() * 8)
    }

    // ---------------------------------------------------------------------
    // Indexing (ported from DevTools HeapSnapshot.ts)
    // ---------------------------------------------------------------------

    #[inline]
    fn edge_kind_raw(&self, raw: u8) -> EdgeType {
        self.edge_kinds
            .get(raw as usize)
            .copied()
            .unwrap_or(EdgeType::Other)
    }

    fn is_user_root(&self, i: u32) -> bool {
        self.node_type(i) != NodeType::Synthetic || self.is_document_dom_trees_root(i)
    }

    fn is_document_dom_trees_root(&self, i: u32) -> bool {
        self.node_type(i) == NodeType::Synthetic && self.raw_name(i) == "(Document DOM trees)"
    }

    /// `HeapSnapshot.buildRetainers`.
    fn build_retainers(&mut self) {
        let n = self.node_count();
        let m = self.edge_count();
        let mut first = vec![0u32; n + 1];
        for &t in &self.edge_to {
            first[t as usize] += 1;
        }
        let mut acc = 0u32;
        for f in first.iter_mut() {
            let c = *f;
            *f = acc;
            acc += c;
        }
        // `first[n]` is now m; fill using a moving cursor per node.
        let mut cursor = first.clone();
        let mut nodes = vec![0u32; m];
        let mut edges = vec![0u32; m];
        for src in 0..n {
            for e in self.first_edge[src]..self.first_edge[src + 1] {
                let t = self.edge_to[e as usize] as usize;
                let slot = cursor[t] as usize;
                cursor[t] += 1;
                nodes[slot] = src as u32;
                edges[slot] = e;
            }
        }
        self.first_retainer = first;
        self.retainer_node = nodes;
        self.retainer_edge = edges;
    }

    /// Old snapshots without `detachedness`: native nodes named
    /// `Detached ...` are detached.
    fn legacy_detachedness(&mut self) {
        for i in 0..self.node_count() as u32 {
            if self.node_type(i) == NodeType::Native && self.raw_name(i).starts_with("Detached ") {
                self.detachedness[i as usize] = DOM_DETACHED;
            }
        }
    }

    /// `HeapSnapshot.propagateDOMState`: attached state propagates to all
    /// reachable native nodes, then detached state to the remaining ones.
    /// Detached nodes are renamed to `Detached <name>`.
    fn propagate_dom_state(&mut self) {
        struct State {
            visited: Vec<bool>,
            attached: Vec<u32>,
            detached: Vec<u32>,
            renamed: HashMap<u32, u32>,
        }

        impl State {
            fn process(&mut self, s: &mut HeapSnapshot, ord: u32, state: u8) {
                let o = ord as usize;
                if self.visited[o] {
                    return;
                }
                self.visited[o] = true;
                // Embedder (DOM) nodes are native; state isn't propagated through JS.
                if s.node_type(ord) != NodeType::Native {
                    return;
                }
                s.detachedness[o] = (s.detachedness[o] & !3) | state;
                if state == DOM_ATTACHED {
                    self.attached.push(ord);
                } else if state == DOM_DETACHED {
                    let old = s.node_name[o];
                    let new = *self.renamed.entry(old).or_insert_with(|| {
                        let name = format!("Detached {}", s.strings.get(old));
                        s.strings.push(&name)
                    });
                    s.node_name[o] = new;
                    self.detached.push(ord);
                }
            }
        }

        let n = self.node_count();
        let mut st = State {
            visited: vec![false; n],
            attached: Vec::new(),
            detached: Vec::new(),
            renamed: HashMap::new(),
        };

        for ord in 0..n as u32 {
            let state = self.detachedness[ord as usize] & 3;
            if state != DOM_UNKNOWN {
                st.process(self, ord, state);
            }
        }

        let propagates =
            |t: EdgeType| !matches!(t, EdgeType::Hidden | EdgeType::Invisible | EdgeType::Weak);
        while let Some(ord) = st.attached.pop() {
            for e in self.edges(ord) {
                if propagates(self.edge_type(e)) {
                    st.process(self, self.edge_target(e), DOM_ATTACHED);
                }
            }
        }
        while let Some(ord) = st.detached.pop() {
            if self.detachedness(ord) == DOM_ATTACHED {
                continue;
            }
            for e in self.edges(ord) {
                if propagates(self.edge_type(e)) {
                    st.process(self, self.edge_target(e), DOM_DETACHED);
                }
            }
        }
    }

    /// `JSHeapSnapshot.calculateFlags` (detached DOM tree nodes and
    /// page-owned objects; the "can be queried" flag is not needed).
    fn calculate_flags(&mut self) {
        let n = self.node_count();
        let mut flags = vec![0u8; n];
        let mut detached_count = 0;
        for (i, flag) in flags.iter_mut().enumerate() {
            if self.node_type(i as u32) == NodeType::Native
                && self.detachedness[i] & 3 == DOM_DETACHED
            {
                *flag |= FLAG_DETACHED_DOM_TREE_NODE;
                detached_count += 1;
            }
        }
        self.detached_count = detached_count;

        // markPageOwnedNodes
        let mut stack: Vec<u32> = Vec::new();
        for e in self.edges(self.root) {
            let t = self.edge_type(e);
            let target = self.edge_target(e);
            if t == EdgeType::Element {
                if !self.is_document_dom_trees_root(target) {
                    continue;
                }
            } else if t != EdgeType::Shortcut {
                continue;
            }
            stack.push(target);
            flags[target as usize] |= FLAG_PAGE_OBJECT;
        }
        while let Some(ord) = stack.pop() {
            for e in self.edges(ord) {
                let child = self.edge_target(e);
                if flags[child as usize] & FLAG_PAGE_OBJECT != 0 {
                    continue;
                }
                if self.edge_type(e) == EdgeType::Weak {
                    continue;
                }
                stack.push(child);
                flags[child as usize] |= FLAG_PAGE_OBJECT;
            }
        }
        self.flags = flags;
    }

    /// `HeapSnapshot.initEssentialEdges` / `computeIsEssentialEdge`.
    fn essential_edges(&self, weak_maps: &mut WeakMapNames) -> BitSet {
        let mut bits = BitSet::new(self.edge_count());
        for node in 0..self.node_count() as u32 {
            let node_page = self.flags[node as usize] & FLAG_PAGE_OBJECT != 0;
            for e in self.edges(node) {
                let t = self.edge_type(e);
                if t == EdgeType::Internal {
                    if let Some(m) = weak_maps.parse(&self.strings, self.edge_name[e as usize]) {
                        if f64::from(self.node_id(node)) == m.table_id {
                            continue;
                        }
                    }
                }
                if t == EdgeType::Weak {
                    continue;
                }
                let child = self.edge_target(e);
                if child == node {
                    continue;
                }
                if node != self.root {
                    if t == EdgeType::Shortcut {
                        continue;
                    }
                    let child_page = self.flags[child as usize] & FLAG_PAGE_OBJECT != 0;
                    if child_page && !node_page {
                        continue;
                    }
                }
                bits.set(e as usize);
            }
        }
        bits
    }

    /// `JSHeapSnapshot.calculateShallowSizes`: moves the size of hidden and
    /// array nodes owned by a single object into that object.
    fn calculate_shallow_sizes(&mut self) {
        let has_user_roots = self
            .edges(self.root)
            .any(|e| self.is_user_root(self.edge_target(e)));
        if !has_user_roots {
            return;
        }
        const UNVISITED: u32 = u32::MAX;
        const MULTIPLE_OWNERS: u32 = u32::MAX - 1;
        let n = self.node_count();
        let mut owners = vec![0u32; n];
        let mut worklist: Vec<u32> = Vec::new();
        for (i, owner) in owners.iter_mut().enumerate() {
            let t = self.node_type(i as u32);
            if t == NodeType::Hidden
                || t == NodeType::Array
                || (t == NodeType::Native
                    && self.raw_name(i as u32) == "system / ExternalStringData")
            {
                *owner = UNVISITED;
            } else {
                *owner = i as u32;
                worklist.push(i as u32);
            }
        }
        while let Some(id) = worklist.pop() {
            let owner = owners[id as usize];
            for e in self.edges(id) {
                if self.edge_type(e) == EdgeType::Weak {
                    continue;
                }
                let target = self.edge_target(e);
                let current = owners[target as usize];
                if current == UNVISITED {
                    owners[target as usize] = owner;
                    worklist.push(target);
                } else if current == target || current == owner || current == MULTIPLE_OWNERS {
                    // no change
                } else {
                    owners[target as usize] = MULTIPLE_OWNERS;
                    worklist.push(target);
                }
            }
        }
        for (i, &owner) in owners.iter().enumerate() {
            if owner == UNVISITED || owner == MULTIPLE_OWNERS || owner as usize == i {
                continue;
            }
            if self.node_type(owner) == NodeType::Synthetic || owner == self.root {
                continue;
            }
            let size = self.self_size[i];
            self.self_size[i] = 0;
            let o = owner as usize;
            self.self_size[o] = self.self_size[o].saturating_add(size);
        }
    }

    /// `JSHeapSnapshot.calculateDistances`.
    fn calculate_distances(&self, weak_maps: &mut WeakMapNames) -> Vec<i32> {
        let n = self.node_count();
        let mut distances = vec![NO_DISTANCE; n];
        let mut queue: Vec<u32> = Vec::with_capacity(n);
        let mut pending_ephemerons: std::collections::HashSet<&str> = Default::default();

        for e in self.edges(self.root) {
            let node = self.edge_target(e);
            if self.is_user_root(node) {
                distances[node as usize] = 1;
                queue.push(node);
            }
        }
        let had_user_roots = !queue.is_empty();
        self.bfs(
            &mut queue,
            &mut distances,
            weak_maps,
            &mut pending_ephemerons,
        );

        distances[self.root as usize] = if had_user_roots {
            BASE_SYSTEM_DISTANCE
        } else {
            0
        };
        queue.clear();
        queue.push(self.root);
        self.bfs(
            &mut queue,
            &mut distances,
            weak_maps,
            &mut pending_ephemerons,
        );
        distances
    }

    fn bfs<'a>(
        &'a self,
        queue: &mut Vec<u32>,
        distances: &mut [i32],
        weak_maps: &mut WeakMapNames,
        pending: &mut std::collections::HashSet<&'a str>,
    ) {
        let mut index = 0;
        while index < queue.len() {
            let node = queue[index];
            index += 1;
            let distance = distances[node as usize].saturating_add(1);
            let node_type = self.node_type(node);
            for e in self.edges(node) {
                let t = self.edge_kind_raw(self.edge_type[e as usize]);
                if t == EdgeType::Weak {
                    continue;
                }
                let child = self.edge_target(e);
                if distances[child as usize] != NO_DISTANCE {
                    continue;
                }
                if !self.distance_filter(node, node_type, e, t, weak_maps, pending) {
                    continue;
                }
                distances[child as usize] = distance;
                queue.push(child);
            }
        }
    }

    /// The edge filter from `JSHeapSnapshot.calculateDistances`.
    fn distance_filter<'a>(
        &'a self,
        node: u32,
        node_type: NodeType,
        e: u32,
        t: EdgeType,
        weak_maps: &mut WeakMapNames,
        pending: &mut std::collections::HashSet<&'a str>,
    ) -> bool {
        if node_type == NodeType::Hidden
            && t.has_string_name()
            && self.strings.get(self.edge_name[e as usize]) == "sloppy_function_map"
            && self.raw_name(node) == "system / NativeContext"
        {
            return false;
        }
        if node_type == NodeType::Array && self.raw_name(node) == "(map descriptors)" {
            let index = js_parse_int(&self.edge_name(e)).unwrap_or(f64::NAN);
            return index < 2.0 || index % 3.0 != 1.0;
        }
        if t == EdgeType::Internal {
            if let Some(m) = weak_maps.parse(&self.strings, self.edge_name[e as usize]) {
                if !pending.remove(m.duplicated_part) {
                    pending.insert(m.duplicated_part);
                    return false;
                }
            }
        }
        true
    }

    // ---------------------------------------------------------------------
    // Names (JSHeapSnapshotNode)
    // ---------------------------------------------------------------------

    fn find_internal_edge(&self, node: u32, name: &str) -> Option<u32> {
        self.edges(node).find(|&e| {
            self.edge_type(e) == EdgeType::Internal
                && self.strings.get(self.edge_name[e as usize]) == name
        })
    }

    /// `JSHeapSnapshotNode.consStringName`.
    fn cons_string_name(&self, node: u32) -> String {
        let mut stack = vec![node];
        let mut name = String::new();
        let mut len = 0;
        // Guards against cyclic cons strings in corrupt snapshots.
        let mut budget = 1 << 16;
        while let Some(i) = stack.pop() {
            if len >= 1024 || budget == 0 {
                break;
            }
            budget -= 1;
            if self.node_type(i) != NodeType::ConcatString {
                let s = self.raw_name(i);
                len += js_len(s);
                name.push_str(s);
                continue;
            }
            let first = self
                .find_internal_edge(i, "first")
                .map(|e| self.edge_target(e));
            let second = self
                .find_internal_edge(i, "second")
                .map(|e| self.edge_target(e));
            // DevTools uses node index 0 when an edge is missing.
            stack.push(second.unwrap_or(0));
            stack.push(first.unwrap_or(0));
        }
        name
    }

    /// `JSHeapSnapshotNode.#plainObjectName`.
    fn plain_object_name(&self, node: u32) -> String {
        let range = self.edges(node);
        let mut start = String::from("{");
        let mut start_len = 1;
        let mut end_parts: Vec<String> = Vec::new();
        let mut end_len = 1; // "}"
        let (mut from_start, mut from_end) = (range.start as i64, range.end as i64 - 1);
        let mut next_from_end = false;
        while from_start <= from_end {
            let e = if next_from_end { from_end } else { from_start } as u32;
            if self.edge_type(e) != EdgeType::Property || self.edge_name(e) == "__proto__" {
                if next_from_end {
                    from_end -= 1;
                } else {
                    from_start += 1;
                }
                continue;
            }
            let formatted = format_property_name(&self.edge_name(e));
            let flen = js_len(&formatted);
            if start_len > 1 && start_len + end_len + flen > 100 {
                break;
            }
            if next_from_end {
                from_end -= 1;
                if end_len > 1 {
                    end_len += 2;
                }
                end_len += flen;
                end_parts.push(formatted);
            } else {
                from_start += 1;
                if start_len > 1 {
                    start.push_str(", ");
                    start_len += 2;
                }
                start.push_str(&formatted);
                start_len += flen;
            }
            next_from_end = !next_from_end;
        }
        if from_start <= from_end {
            start.push_str(", …");
        }
        if !end_parts.is_empty() {
            start.push_str(", ");
            for (i, p) in end_parts.iter().rev().enumerate() {
                if i > 0 {
                    start.push_str(", ");
                }
                start.push_str(p);
            }
        }
        start.push('}');
        start
    }
}

/// `JSHeapSnapshotNode.formatPropertyName`: quotes names containing
/// characters that would make a `{a, b}` preview ambiguous.
pub(crate) fn format_property_name(name: &str) -> String {
    if name.contains([',', '\'', '"', '{', '}']) {
        serde_json::to_string(name).unwrap_or_else(|_| name.to_string())
    } else {
        name.to_string()
    }
}

/// Formats a number like JavaScript's `String(n)` for integral values.
fn format_js_number(n: f64) -> String {
    if n.fract() == 0.0 && n.abs() < 1e21 {
        format!("{}", n as i128)
    } else {
        n.to_string()
    }
}
