//! Streaming `.heapsnapshot` parser. Feed bytes with [`SnapshotParser::write`]
//! and call [`SnapshotParser::finish`] to validate and index the snapshot.

use serde::Deserialize;

use crate::{
    error::{Error, Result},
    json::{Handler, Lexer, Number},
    snapshot::{HeapSnapshot, RawSnapshot},
};

/// Optional clock used to report phase timings, in milliseconds.
pub type Clock = fn() -> f64;

/// Maximum nesting inside the `snapshot` header object.
const MAX_HEADER_DEPTH: usize = 64;

#[derive(Deserialize)]
struct Header {
    meta: Meta,
    root_index: Option<u64>,
    node_count: Option<u64>,
    edge_count: Option<u64>,
    extra_native_bytes: Option<f64>,
}

#[derive(Deserialize)]
struct Meta {
    node_fields: Vec<String>,
    node_types: Vec<serde_json::Value>,
    edge_fields: Vec<String>,
    edge_types: Vec<serde_json::Value>,
    #[serde(default)]
    location_fields: Vec<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NodeRole {
    Type,
    Name,
    Id,
    SelfSize,
    EdgeCount,
    Detachedness,
    Ignore,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EdgeRole {
    Type,
    Name,
    ToNode,
    Ignore,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LocationRole {
    Object,
    Script,
    Line,
    Column,
    Ignore,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Target {
    Root,
    Skip,
    Header,
    Nodes,
    Edges,
    Locations,
    Strings,
}

struct Layout {
    /// Counts declared in the header (untrusted; `usize::MAX` if absent).
    declared_nodes: usize,
    declared_edges: usize,
    node_roles: Vec<NodeRole>,
    has_detachedness: bool,
    edge_roles: Vec<EdgeRole>,
    location_roles: Vec<LocationRole>,
    node_field_count: u64,
    node_type_names: Vec<String>,
    edge_type_names: Vec<String>,
    root_index: u64,
    extra_native_bytes: u64,
}

/// Incremental builder of a `serde_json::Value`, used for the small
/// `snapshot` header object.
#[derive(Default)]
struct ValueBuilder {
    stack: Vec<(serde_json::Value, Option<String>)>,
    result: Option<serde_json::Value>,
}

impl ValueBuilder {
    fn open(&mut self, v: serde_json::Value) {
        self.stack.push((v, None));
    }

    fn close(&mut self) {
        if let Some((v, _)) = self.stack.pop() {
            self.insert(v);
        }
    }

    fn insert(&mut self, v: serde_json::Value) {
        match self.stack.last_mut() {
            None => self.result = Some(v),
            Some((serde_json::Value::Object(m), k)) => {
                m.insert(k.take().unwrap_or_default(), v);
            }
            Some((serde_json::Value::Array(a), _)) => a.push(v),
            Some(_) => {}
        }
    }

    fn key(&mut self, k: &[u8]) {
        if let Some((_, key)) = self.stack.last_mut() {
            *key = Some(String::from_utf8_lossy(k).into_owned());
        }
    }
}

/// A push parser for V8 heap snapshots.
///
/// ```
/// let mut p = v8_heap_parser::SnapshotParser::new();
/// # let bytes: &[u8] = include_bytes!("../../fixtures/issue183-crash.heapsnapshot");
/// for chunk in bytes.chunks(64 * 1024) {
///     p.write(chunk)?;
/// }
/// let snapshot = p.finish()?;
/// assert!(snapshot.node_count() > 0);
/// # Ok::<(), v8_heap_parser::Error>(())
/// ```
pub struct SnapshotParser {
    lexer: Lexer,
    sink: Sink,
    clock: Option<Clock>,
    started_at: f64,
    failed: Option<Error>,
}

struct Sink {
    targets: Vec<Target>,
    root_key: Option<Target>,
    header: ValueBuilder,
    layout: Option<Layout>,
    seen: [bool; 4],
    raw: RawSnapshot,
    field: usize,
    location_row: [u32; 4],
}

impl Default for SnapshotParser {
    fn default() -> Self {
        Self::new()
    }
}

impl SnapshotParser {
    pub fn new() -> Self {
        SnapshotParser {
            lexer: Lexer::new(),
            sink: Sink {
                targets: Vec::new(),
                root_key: None,
                header: ValueBuilder::default(),
                layout: None,
                seen: [false; 4],
                raw: RawSnapshot::default(),
                field: 0,
                location_row: [0; 4],
            },
            clock: default_clock(),
            started_at: 0.0,
            failed: None,
        }
        .started()
    }

    fn started(mut self) -> Self {
        self.started_at = self.clock.map(|c| c()).unwrap_or(0.0);
        self
    }

    /// Sets the clock used for phase timings (see [`HeapSnapshot::timings`]).
    /// On native targets this defaults to a monotonic clock; on wasm there is
    /// no default, so timings are zero unless a clock is provided.
    pub fn with_clock(mut self, clock: Clock) -> Self {
        self.clock = Some(clock);
        self.started_at = clock();
        self
    }

    /// Feeds the next chunk of the file.
    pub fn write(&mut self, chunk: &[u8]) -> Result<()> {
        if let Some(e) = &self.failed {
            return Err(e.clone());
        }
        let r = self.lexer.feed(chunk, &mut self.sink);
        if let Err(e) = &r {
            self.failed = Some(e.clone());
        }
        r
    }

    #[cfg(test)]
    pub(crate) fn reserved_column_bytes(&self) -> usize {
        let r = &self.sink.raw;
        r.node_type.capacity()
            + r.detachedness.capacity()
            + r.edge_type.capacity()
            + 4 * (r.node_name.capacity()
                + r.node_id.capacity()
                + r.self_size.capacity()
                + r.first_edge.capacity()
                + r.edge_name.capacity()
                + r.edge_to.capacity())
    }

    /// Completes parsing and builds all indices (dominators, retained sizes,
    /// distances, class aggregates).
    pub fn finish(mut self) -> Result<HeapSnapshot> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        self.lexer.end(&mut self.sink)?;
        let layout = self
            .sink
            .layout
            .take()
            .ok_or_else(|| Error::invalid("missing \"snapshot\" metadata"))?;
        for (seen, name) in self.sink.seen.iter().zip(["nodes", "edges", "strings"]) {
            if !seen {
                return Err(Error::invalid(format!("missing \"{name}\"")));
            }
        }
        let mut raw = std::mem::take(&mut self.sink.raw);
        raw.has_detachedness = layout.has_detachedness;
        raw.node_type_names = layout.node_type_names;
        raw.edge_type_names = layout.edge_type_names;
        raw.extra_native_bytes = layout.extra_native_bytes;
        if !layout.root_index.is_multiple_of(layout.node_field_count) {
            return Err(Error::invalid("root_index is not a node index"));
        }
        raw.root = u32::try_from(layout.root_index / layout.node_field_count)
            .map_err(|_| Error::invalid("root_index out of range"))?;
        let parse_ms = self.clock.map(|c| c() - self.started_at).unwrap_or(0.0);
        HeapSnapshot::build(raw, self.clock, parse_ms)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn default_clock() -> Option<Clock> {
    fn now() -> f64 {
        use std::sync::OnceLock;
        use std::time::Instant;
        static START: OnceLock<Instant> = OnceLock::new();
        START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0
    }
    Some(now)
}

#[cfg(target_arch = "wasm32")]
fn default_clock() -> Option<Clock> {
    None
}

fn type_list(types: &[serde_json::Value], fields: &[String], what: &str) -> Result<Vec<String>> {
    let offset = fields
        .iter()
        .position(|f| f == "type")
        .ok_or_else(|| Error::invalid(format!("{what} fields have no \"type\"")))?;
    let list = types
        .get(offset)
        .and_then(|v| v.as_array())
        .ok_or_else(|| Error::invalid(format!("{what} types are not an array")))?;
    let names: Vec<String> = list
        .iter()
        .map(|v| v.as_str().unwrap_or_default().to_string())
        .collect();
    if names.len() > 250 {
        return Err(Error::invalid(format!("too many {what} types")));
    }
    Ok(names)
}

fn to_u32(v: u64, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::invalid(format!("{what} value {v} out of range")))
}

impl Sink {
    /// Grows `v` so that `needed` more elements fit. Header counts are
    /// untrusted, so they only cap the usual geometric growth (to avoid
    /// over-allocating the last step); nothing is reserved up front.
    #[inline]
    fn grow<T>(v: &mut Vec<T>, needed: usize, declared: usize) {
        if v.capacity() - v.len() >= needed {
            return;
        }
        let len = v.len();
        let min = len + needed;
        let doubled = len.saturating_mul(2).max(4096);
        // Use the declared count only while it's still plausible.
        let target = if min <= declared {
            doubled.min(declared)
        } else {
            doubled
        };
        v.reserve_exact(target.max(min) - len);
    }

    fn set_header(&mut self) -> Result<()> {
        let value = self
            .header
            .result
            .take()
            .ok_or_else(|| Error::invalid("empty snapshot header"))?;
        let header: Header = serde_json::from_value(value)
            .map_err(|e| Error::invalid(format!("bad snapshot metadata: {e}")))?;
        let meta = &header.meta;

        let node_roles: Vec<NodeRole> = meta
            .node_fields
            .iter()
            .map(|f| match f.as_str() {
                "type" => NodeRole::Type,
                "name" => NodeRole::Name,
                "id" => NodeRole::Id,
                "self_size" => NodeRole::SelfSize,
                "edge_count" => NodeRole::EdgeCount,
                "detachedness" => NodeRole::Detachedness,
                _ => NodeRole::Ignore,
            })
            .collect();
        for (role, name) in [
            (NodeRole::Type, "type"),
            (NodeRole::Name, "name"),
            (NodeRole::Id, "id"),
            (NodeRole::SelfSize, "self_size"),
            (NodeRole::EdgeCount, "edge_count"),
        ] {
            if node_roles.iter().filter(|r| **r == role).count() != 1 {
                return Err(Error::invalid(format!(
                    "node field {name:?} missing or repeated"
                )));
            }
        }
        let has_detachedness = node_roles.contains(&NodeRole::Detachedness);
        if node_roles
            .iter()
            .filter(|r| **r == NodeRole::Detachedness)
            .count()
            > 1
        {
            return Err(Error::invalid("node field \"detachedness\" repeated"));
        }

        let edge_roles: Vec<EdgeRole> = meta
            .edge_fields
            .iter()
            .map(|f| match f.as_str() {
                "type" => EdgeRole::Type,
                "name_or_index" => EdgeRole::Name,
                "to_node" => EdgeRole::ToNode,
                _ => EdgeRole::Ignore,
            })
            .collect();
        for (role, name) in [
            (EdgeRole::Type, "type"),
            (EdgeRole::Name, "name_or_index"),
            (EdgeRole::ToNode, "to_node"),
        ] {
            if edge_roles.iter().filter(|r| **r == role).count() != 1 {
                return Err(Error::invalid(format!(
                    "edge field {name:?} missing or repeated"
                )));
            }
        }

        let location_roles = meta
            .location_fields
            .iter()
            .map(|f| match f.as_str() {
                "object_index" => LocationRole::Object,
                "script_id" => LocationRole::Script,
                "line" => LocationRole::Line,
                "column" => LocationRole::Column,
                _ => LocationRole::Ignore,
            })
            .collect();

        let node_type_names = type_list(&meta.node_types, &meta.node_fields, "node")?;
        let edge_type_names = type_list(&meta.edge_types, &meta.edge_fields, "edge")?;

        let declared = |n: Option<u64>| {
            n.and_then(|n| usize::try_from(n).ok())
                .unwrap_or(usize::MAX)
        };

        self.layout = Some(Layout {
            declared_nodes: declared(header.node_count),
            declared_edges: declared(header.edge_count),
            node_field_count: node_roles.len() as u64,
            node_roles,
            has_detachedness,
            edge_roles,
            location_roles,
            node_type_names,
            edge_type_names,
            root_index: header.root_index.unwrap_or(0),
            extra_native_bytes: header
                .extra_native_bytes
                .filter(|b| b.is_finite() && *b > 0.0)
                .map(|b| b as u64)
                .unwrap_or(0),
        });
        Ok(())
    }

    /// Determines the target of a value about to start.
    fn child_target(&mut self, is_container: bool) -> Result<Target> {
        let Some(top) = self.targets.last().copied() else {
            return if is_container {
                Ok(Target::Root)
            } else {
                Err(Error::invalid("expected a JSON object"))
            };
        };
        Ok(match top {
            Target::Root => {
                let t = self.root_key.take().unwrap_or(Target::Skip);
                if !is_container && t != Target::Skip {
                    return Err(Error::invalid(format!("{t:?} should be a container")));
                }
                t
            }
            Target::Skip => Target::Skip,
            Target::Header => Target::Header,
            Target::Nodes | Target::Edges | Target::Locations | Target::Strings => {
                if is_container {
                    return Err(Error::invalid("unexpected nested container"));
                }
                top
            }
        })
    }

    fn open(&mut self, is_object: bool) -> Result<()> {
        let t = self.child_target(true)?;
        match t {
            Target::Root if !is_object => return Err(Error::invalid("expected a JSON object")),
            Target::Header => {
                if self.targets.last() == Some(&Target::Root) && !is_object {
                    return Err(Error::invalid("\"snapshot\" should be an object"));
                }
                // The header is small and shallow; bounding its depth keeps
                // serde's recursive conversion (and drop) off deep input.
                if self.header.stack.len() >= MAX_HEADER_DEPTH {
                    return Err(Error::invalid("snapshot metadata is nested too deeply"));
                }
                self.header.open(if is_object {
                    serde_json::Value::Object(Default::default())
                } else {
                    serde_json::Value::Array(Vec::new())
                });
            }
            Target::Nodes | Target::Edges | Target::Locations | Target::Strings => {
                if is_object {
                    return Err(Error::invalid(format!("{t:?} should be an array")));
                }
                let slot = match t {
                    Target::Nodes => 0,
                    Target::Edges => 1,
                    Target::Strings => 2,
                    _ => 3,
                };
                if self.seen[slot] {
                    return Err(Error::invalid(format!("duplicate {t:?}")));
                }
                self.seen[slot] = true;
                if t != Target::Strings && self.layout.is_none() {
                    return Err(Error::invalid(
                        "the \"snapshot\" metadata must precede nodes, edges and locations",
                    ));
                }
                if t == Target::Nodes {
                    self.raw.first_edge.push(0);
                }
                self.field = 0;
            }
            _ => {}
        }
        self.targets.push(t);
        Ok(())
    }

    fn close(&mut self) -> Result<()> {
        let t = self.targets.pop();
        match t {
            Some(Target::Header) => {
                self.header.close();
                if self.targets.last() == Some(&Target::Root) {
                    if self.layout.is_some() {
                        return Err(Error::invalid("duplicate \"snapshot\""));
                    }
                    self.set_header()?;
                }
            }
            Some(t @ (Target::Nodes | Target::Edges | Target::Locations)) if self.field != 0 => {
                return Err(Error::invalid(format!("{t:?} has a truncated row")));
            }
            _ => {}
        }
        Ok(())
    }

    fn other_number(&mut self, n: Number) -> Result<()> {
        let t = self.child_target(false)?;
        match (t, n) {
            (Target::Nodes, Number::UInt(v)) => self.node_value(v),
            (Target::Edges, Number::UInt(v)) => self.edge_value(v),
            (Target::Locations, Number::UInt(v)) => self.location_value(v),
            (Target::Locations, Number::Float(_)) => self.location_value(u64::from(u32::MAX)),
            (Target::Header, Number::UInt(v)) => {
                self.header.insert(serde_json::Value::from(v));
                Ok(())
            }
            (Target::Header, Number::Float(f)) => {
                self.header.insert(serde_json::Value::from(f));
                Ok(())
            }
            (Target::Skip, _) => Ok(()),
            (t, n) => Err(Error::invalid(format!("unexpected number {n:?} in {t:?}"))),
        }
    }

    fn node_values(&mut self, values: &[u64]) -> Result<()> {
        let Some(layout) = self.layout.as_ref() else {
            return Err(Error::invalid("missing metadata"));
        };
        let roles = &layout.node_roles[..];
        let raw = &mut self.raw;
        // Upper bound on the rows touched by this batch.
        let rows = values.len() / roles.len() + 1;
        let declared = layout.declared_nodes;
        Self::grow(&mut raw.node_type, rows, declared);
        Self::grow(&mut raw.node_name, rows, declared);
        Self::grow(&mut raw.node_id, rows, declared);
        Self::grow(&mut raw.self_size, rows, declared);
        Self::grow(&mut raw.first_edge, rows, declared.saturating_add(1));
        if layout.has_detachedness {
            Self::grow(&mut raw.detachedness, rows, declared);
        }
        let mut field = self.field;
        for &v in values {
            match roles[field] {
                NodeRole::Type => raw
                    .node_type
                    .push(u8::try_from(v).map_err(|_| Error::invalid("node type out of range"))?),
                NodeRole::Name => raw.node_name.push(to_u32(v, "node name")?),
                NodeRole::Id => raw.node_id.push(to_u32(v, "node id")?),
                NodeRole::SelfSize => raw.self_size.push(to_u32(v, "self size")?),
                NodeRole::EdgeCount => {
                    let total = u64::from(*raw.first_edge.last().unwrap_or(&0)).saturating_add(v);
                    let total = u32::try_from(total)
                        .map_err(|_| Error::TooLarge("more than 2^32 edges".into()))?;
                    raw.first_edge.push(total);
                }
                NodeRole::Detachedness => raw.detachedness.push((v & 3) as u8),
                NodeRole::Ignore => {}
            }
            field += 1;
            if field == roles.len() {
                field = 0;
            }
        }
        self.field = field;
        if raw.node_type.len() >= u32::MAX as usize {
            return Err(Error::TooLarge("more than 2^32 - 1 nodes".into()));
        }
        Ok(())
    }

    fn edge_values(&mut self, values: &[u64]) -> Result<()> {
        let Some(layout) = self.layout.as_ref() else {
            return Err(Error::invalid("missing metadata"));
        };
        let roles = &layout.edge_roles[..];
        let nfc = layout.node_field_count;
        let raw = &mut self.raw;
        let rows = values.len() / roles.len() + 1;
        let declared = layout.declared_edges;
        Self::grow(&mut raw.edge_type, rows, declared);
        Self::grow(&mut raw.edge_name, rows, declared);
        Self::grow(&mut raw.edge_to, rows, declared);
        let mut field = self.field;
        for &v in values {
            match roles[field] {
                EdgeRole::Type => raw
                    .edge_type
                    .push(u8::try_from(v).map_err(|_| Error::invalid("edge type out of range"))?),
                EdgeRole::Name => raw.edge_name.push(to_u32(v, "edge name")?),
                EdgeRole::ToNode => {
                    let ordinal = v / nfc;
                    if ordinal * nfc != v {
                        return Err(Error::invalid(format!("invalid to_node {v}")));
                    }
                    raw.edge_to.push(to_u32(ordinal, "to_node")?);
                }
                EdgeRole::Ignore => {}
            }
            field += 1;
            if field == roles.len() {
                field = 0;
            }
        }
        self.field = field;
        Ok(())
    }

    fn node_value(&mut self, v: u64) -> Result<()> {
        self.node_values(&[v])
    }

    fn edge_value(&mut self, v: u64) -> Result<()> {
        self.edge_values(&[v])
    }

    fn location_value(&mut self, v: u64) -> Result<()> {
        let Some(layout) = self.layout.as_ref() else {
            return Err(Error::invalid("missing metadata"));
        };
        if layout.location_roles.is_empty() {
            return Ok(());
        }
        let v32 = u32::try_from(v).unwrap_or(u32::MAX);
        match layout.location_roles[self.field] {
            LocationRole::Object => self.location_row[0] = v32,
            LocationRole::Script => self.location_row[1] = v32,
            LocationRole::Line => self.location_row[2] = v32,
            LocationRole::Column => self.location_row[3] = v32,
            LocationRole::Ignore => {}
        }
        self.field += 1;
        if self.field == layout.location_roles.len() {
            self.field = 0;
            let row = self.location_row;
            if u64::from(row[0]).is_multiple_of(layout.node_field_count) {
                let ordinal = (u64::from(row[0]) / layout.node_field_count) as u32;
                self.raw.locations.push([ordinal, row[1], row[2], row[3]]);
            }
            self.location_row = [0; 4];
        }
        Ok(())
    }
}

impl Handler for Sink {
    fn start_object(&mut self) -> Result<()> {
        self.open(true)
    }

    fn end_object(&mut self) -> Result<()> {
        self.close()
    }

    fn start_array(&mut self) -> Result<()> {
        self.open(false)
    }

    fn end_array(&mut self) -> Result<()> {
        self.close()
    }

    fn key(&mut self, key: &[u8]) -> Result<()> {
        match self.targets.last() {
            Some(Target::Root) => {
                self.root_key = Some(match key {
                    b"snapshot" => Target::Header,
                    b"nodes" => Target::Nodes,
                    b"edges" => Target::Edges,
                    b"strings" => Target::Strings,
                    b"locations" => Target::Locations,
                    _ => Target::Skip,
                });
            }
            Some(Target::Header) => self.header.key(key),
            _ => {}
        }
        Ok(())
    }

    fn string(&mut self, s: &[u8]) -> Result<()> {
        match self.child_target(false)? {
            Target::Strings => {
                self.raw.strings.push_bytes(s);
            }
            Target::Header => self.header.insert(serde_json::Value::String(
                String::from_utf8_lossy(s).into_owned(),
            )),
            Target::Skip => {}
            t => return Err(Error::invalid(format!("unexpected string in {t:?}"))),
        }
        Ok(())
    }

    fn integers(&mut self, values: &[u64]) -> Result<()> {
        match self.targets.last() {
            Some(Target::Nodes) => self.node_values(values),
            Some(Target::Edges) => self.edge_values(values),
            _ => values
                .iter()
                .try_for_each(|&v| self.other_number(Number::UInt(v))),
        }
    }

    #[inline]
    fn number(&mut self, n: Number) -> Result<()> {
        if let Number::UInt(v) = n {
            match self.targets.last() {
                Some(Target::Nodes) => return self.node_value(v),
                Some(Target::Edges) => return self.edge_value(v),
                _ => {}
            }
        }
        self.other_number(n)
    }

    fn literal(&mut self) -> Result<()> {
        match self.child_target(false)? {
            Target::Skip => Ok(()),
            Target::Header => {
                self.header.insert(serde_json::Value::Null);
                Ok(())
            }
            t => Err(Error::invalid(format!("unexpected literal in {t:?}"))),
        }
    }
}

/// Parses a complete snapshot from a reader, streaming it in chunks.
pub fn parse_reader(mut r: impl std::io::Read) -> std::result::Result<HeapSnapshot, ReadError> {
    let mut p = SnapshotParser::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = match r.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(ReadError::Io(e)),
        };
        p.write(&buf[..n])?;
    }
    Ok(p.finish()?)
}

/// Parses a complete snapshot held in memory.
pub fn parse_slice(bytes: &[u8]) -> Result<HeapSnapshot> {
    let mut p = SnapshotParser::new();
    p.write(bytes)?;
    p.finish()
}

/// Error from [`parse_reader`].
#[derive(Debug)]
pub enum ReadError {
    Io(std::io::Error),
    Parse(Error),
}

impl From<Error> for ReadError {
    fn from(e: Error) -> Self {
        ReadError::Parse(e)
    }
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReadError::Io(e) => write!(f, "could not read snapshot: {e}"),
            ReadError::Parse(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for ReadError {}
