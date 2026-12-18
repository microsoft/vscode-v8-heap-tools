//! Streaming `.cpuprofile` parser.
//!
//! [`CpuProfileStream`] accepts the file in arbitrary chunks. It walks the
//! top-level object with a small resumable state machine and only buffers the
//! item currently being read (one node object, one number, or a top-level
//! value such as `$vscode`), so the whole JSON text never needs to be in
//! memory. Each node object is then parsed by serde, and call frames are
//! interned as they arrive, so per-node storage is a few fixed-size columns.

use std::borrow::Cow;
use std::hash::{Hash, Hasher};

use serde::{de, de::DeserializeSeed, Deserialize, Deserializer};

use crate::fxhash::{FxHashMap, FxHasher};
use crate::parse::{RawCallFrame, RawVscode};
use crate::Error;

/// Deduplicated call frames (by functionName, url, scriptId, line, column).
#[derive(Debug, Default, Clone)]
pub(crate) struct FrameTable {
    pub frames: Vec<RawCallFrame<'static>>,
    by_hash: FxHashMap<u64, u32>,
    /// Next frame with the same hash (collision chain), `u32::MAX` if none.
    next: Vec<u32>,
}

impl FrameTable {
    fn hash(cf: &RawCallFrame) -> u64 {
        let mut h = FxHasher::default();
        (
            &*cf.function_name,
            &*cf.url,
            &*cf.script_id,
            cf.line_number,
            cf.column_number,
        )
            .hash(&mut h);
        h.finish()
    }

    fn same(a: &RawCallFrame, b: &RawCallFrame) -> bool {
        a.line_number == b.line_number
            && a.column_number == b.column_number
            && a.function_name == b.function_name
            && a.url == b.url
            && a.script_id == b.script_id
    }

    pub fn intern(&mut self, cf: &RawCallFrame) -> u32 {
        let h = Self::hash(cf);
        let head = self.by_hash.get(&h).copied();
        let mut cur = head.unwrap_or(u32::MAX);
        while cur != u32::MAX {
            if Self::same(&self.frames[cur as usize], cf) {
                return cur;
            }
            cur = self.next[cur as usize];
        }
        let id = self.frames.len() as u32;
        self.frames.push(cf.to_owned_frame());
        self.next.push(head.unwrap_or(u32::MAX));
        self.by_hash.insert(h, id);
        id
    }
}

/// One `Profiler.ProfileNode` (fixed-size part).
#[derive(Debug, Clone, Copy)]
pub(crate) struct RawNode {
    pub id: i64,
    /// Index into the frame table.
    pub frame: u32,
    pub hit_count: u32,
    /// Sum of `positionTicks[].ticks`.
    pub ticks: u32,
    /// End of this node's ids in `RawNodes::children`.
    pub children_end: u32,
}

/// `Profiler.ProfileNode`s. One array of fixed-size records plus a shared
/// children array keeps memory compact and avoids fragmenting the heap with
/// many growing vectors; the rarely used `parent` / `locationId` fields are
/// stored sparsely.
#[derive(Debug, Default, Clone)]
pub(crate) struct RawNodes {
    pub nodes: Vec<RawNode>,
    pub children: Vec<i64>,
    pub frames: FrameTable,
    /// (node index, parent id) for nodes using the `parent` encoding.
    pub parents: Vec<(u32, i64)>,
    /// (node index, `$vscode` location id), sorted by node index.
    pub location_ids: Vec<(u32, i64)>,
}

impl RawNodes {
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn children_of(&self, i: usize) -> &[i64] {
        let start = if i == 0 {
            0
        } else {
            self.nodes[i - 1].children_end
        };
        &self.children[start as usize..self.nodes[i].children_end as usize]
    }

    pub fn call_frame(&self, i: usize) -> &RawCallFrame<'static> {
        &self.frames.frames[self.nodes[i].frame as usize]
    }
}
/// `Profiler.Profile`.
#[derive(Debug, Default, Clone)]
pub(crate) struct RawCpuProfile {
    pub nodes: RawNodes,
    pub start_time: f64,
    pub end_time: f64,
    pub samples: Option<Vec<i64>>,
    pub time_deltas: Option<Vec<f64>>,
    pub vscode: Option<RawVscode<'static>>,
}

#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "camelCase")]
enum NodeField {
    Id,
    CallFrame,
    HitCount,
    Children,
    Parent,
    PositionTicks,
    LocationId,
    #[serde(other)]
    Other,
}

/// Parses one node object, appending it to the columns.
struct NodeSeed<'x>(&'x mut RawNodes);

impl<'de> de::DeserializeSeed<'de> for NodeSeed<'_> {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_map(self)
    }
}

impl<'de> de::Visitor<'de> for NodeSeed<'_> {
    type Value = ();
    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("a profile node")
    }
    fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let out = self.0;
        let (mut id, mut frame, mut hit_count, mut parent, mut ticks, mut location_id) =
            (None, None, None, None, 0.0, None);
        while let Some(key) = map.next_key::<NodeField>()? {
            match key {
                NodeField::Id => id = Some(map.next_value::<i64>()?),
                NodeField::CallFrame => {
                    let cf = map.next_value::<RawCallFrame<'de>>()?;
                    frame = Some(out.frames.intern(&cf));
                }
                NodeField::HitCount => hit_count = map.next_value::<Option<f64>>()?,
                NodeField::Children => map.next_value_seed(IdsSeed(&mut out.children))?,
                NodeField::Parent => parent = map.next_value::<Option<i64>>()?,
                NodeField::PositionTicks => ticks = map.next_value_seed(TicksSeed)?,
                NodeField::LocationId => location_id = map.next_value::<Option<i64>>()?,
                NodeField::Other => {
                    map.next_value::<de::IgnoredAny>()?;
                }
            }
        }
        let (Some(id), Some(frame)) = (id, frame) else {
            return Err(de::Error::missing_field(if id.is_none() {
                "id"
            } else {
                "callFrame"
            }));
        };
        let index = out.nodes.len() as u32;
        if let Some(p) = parent {
            out.parents.push((index, p));
        }
        if let Some(l) = location_id {
            out.location_ids.push((index, l));
        }
        out.nodes.push(RawNode {
            id,
            frame,
            hit_count: hit_count.unwrap_or(0.0) as u32,
            ticks: ticks as u32,
            children_end: out.children.len() as u32,
        });
        Ok(())
    }
}

/// Deserializes the `nodes` array straight into [`RawNodes`].
fn deserialize_nodes<'de, D: Deserializer<'de>>(d: D) -> Result<RawNodes, D::Error> {
    struct V;
    impl<'de> de::Visitor<'de> for V {
        type Value = RawNodes;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("an array of profile nodes")
        }
        fn visit_unit<E: de::Error>(self) -> Result<RawNodes, E> {
            Ok(RawNodes::default())
        }
        fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<RawNodes, A::Error> {
            let mut out = RawNodes::default();
            while seq.next_element_seed(NodeSeed(&mut out))?.is_some() {}
            Ok(out)
        }
    }
    d.deserialize_any(V)
}

/// Appends an array of ids (or nothing for `null`) to a shared vector.
struct IdsSeed<'x>(&'x mut Vec<i64>);

impl<'de> de::DeserializeSeed<'de> for IdsSeed<'_> {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_any(self)
    }
}

impl<'de> de::Visitor<'de> for IdsSeed<'_> {
    type Value = ();
    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("an array of node ids")
    }
    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }
    fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while let Some(id) = seq.next_element::<i64>()? {
            self.0.push(id);
        }
        Ok(())
    }
}

/// `Profiler.PositionTickInfo`.
#[derive(Deserialize)]
struct RawPositionTick {
    #[serde(default)]
    ticks: f64,
}

/// Sums `positionTicks[].ticks` without allocating.
struct TicksSeed;

impl<'de> de::DeserializeSeed<'de> for TicksSeed {
    type Value = f64;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<f64, D::Error> {
        d.deserialize_any(self)
    }
}

impl<'de> de::Visitor<'de> for TicksSeed {
    type Value = f64;
    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("an array of position ticks")
    }
    fn visit_unit<E: de::Error>(self) -> Result<f64, E> {
        Ok(0.0)
    }
    fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<f64, A::Error> {
        let mut sum = 0.0;
        while let Some(t) = seq.next_element::<RawPositionTick>()? {
            sum += t.ticks;
        }
        Ok(sum)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Field {
    Nodes,
    Samples,
    TimeDeltas,
    StartTime,
    EndTime,
    Vscode,
    Other,
}

#[derive(Debug, Clone, Copy)]
enum State {
    /// Before the top-level `{`.
    Start,
    /// In the top-level object, after `{` (`first`) or after a value.
    Top { first: bool },
    /// Expecting a top-level key.
    Key,
    /// After `"key":`.
    Value(Field),
    /// Inside the `nodes`/`samples`/`timeDeltas` array.
    Array { field: Field, first: bool },
    /// Expecting an array element (after `[` or `,`).
    Element(Field),
    /// After the top-level `}`.
    Done,
}

/// Resumable scan of one JSON value: lets an item split across chunks be
/// scanned once instead of from its start on every chunk.
#[derive(Debug, Default, Clone, Copy)]
struct ValueScan {
    /// Bytes of the item already scanned (0 = not started).
    offset: usize,
    depth: u32,
    in_string: bool,
    escaped: bool,
    /// The value is a string scalar (ends at its closing quote).
    string: bool,
}

impl ValueScan {
    /// Scans the value starting at `data[0]`. Returns its length once
    /// complete, or `None` if more input is needed.
    fn scan(&mut self, data: &[u8], eof: bool) -> Option<usize> {
        let mut i = self.offset;
        if i == 0 {
            match data.first()? {
                b'{' | b'[' => self.depth = 1,
                b'"' => {
                    self.string = true;
                    self.in_string = true;
                }
                _ => {
                    // number / literal: ends at the next delimiter
                    let end = data.iter().position(|b| {
                        matches!(b, b',' | b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r')
                    });
                    return match end {
                        Some(e) => Some(e),
                        None if eof => Some(data.len()),
                        None => None,
                    };
                }
            }
            i = 1;
        }
        while i < data.len() {
            if self.in_string && !self.escaped {
                // Most bytes are string contents: skip to the next quote or
                // backslash in one go.
                match data[i..].iter().position(|&b| b == b'"' || b == b'\\') {
                    Some(k) => i += k,
                    None => {
                        i = data.len();
                        break;
                    }
                }
            }
            let b = data[i];
            i += 1;
            if self.in_string {
                if self.escaped {
                    self.escaped = false;
                } else if b == b'\\' {
                    self.escaped = true;
                } else if b == b'"' {
                    self.in_string = false;
                    if self.string {
                        return Some(i);
                    }
                }
                continue;
            }
            match b {
                b'"' => self.in_string = true,
                b'{' | b'[' => self.depth += 1,
                b'}' | b']' => {
                    self.depth -= 1;
                    if self.depth == 0 {
                        return Some(i);
                    }
                }
                _ => {}
            }
        }
        self.offset = i;
        None
    }
}

/// Incremental `.cpuprofile` parser.
#[derive(Debug)]
pub(crate) struct CpuProfileStream {
    out: RawCpuProfile,
    state: State,
    /// Unconsumed input (only the item in progress, at most a chunk).
    buf: Vec<u8>,
    scan: ValueScan,
    /// Bytes consumed so far, for error positions.
    consumed: u64,
    saw_nodes: bool,
}

impl Default for CpuProfileStream {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuProfileStream {
    pub fn new() -> Self {
        CpuProfileStream {
            out: RawCpuProfile::default(),
            state: State::Start,
            buf: Vec::new(),
            scan: ValueScan::default(),
            consumed: 0,
            saw_nodes: false,
        }
    }

    pub fn write(&mut self, chunk: &[u8]) -> Result<(), Error> {
        if self.buf.is_empty() {
            // Fast path: parse straight from the caller's chunk and only keep
            // the unfinished tail.
            let n = self.pump(chunk, false)?;
            self.buf.extend_from_slice(&chunk[n..]);
        } else {
            let mut buf = std::mem::take(&mut self.buf);
            buf.extend_from_slice(chunk);
            let n = self.pump(&buf, false)?;
            buf.drain(..n);
            self.buf = buf;
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<RawCpuProfile, Error> {
        let buf = std::mem::take(&mut self.buf);
        let n = self.pump(&buf, true)?;
        if !matches!(self.state, State::Done) {
            return Err(Error::Parse("unexpected end of profile".into()));
        }
        if !self.saw_nodes {
            return Err(Error::Parse("missing field `nodes`".into()));
        }
        if buf[n..].iter().any(|b| !b.is_ascii_whitespace()) {
            return Err(self.error("trailing characters", n));
        }
        Ok(self.out)
    }

    /// Parses a whole profile held in memory in a single serde pass (faster
    /// than streaming, which scans each node before parsing it).
    pub fn parse(bytes: &[u8]) -> Result<RawCpuProfile, Error> {
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct Whole<'a> {
            #[serde(deserialize_with = "deserialize_nodes")]
            nodes: RawNodes,
            #[serde(default)]
            start_time: f64,
            #[serde(default)]
            end_time: f64,
            #[serde(default)]
            samples: Option<Vec<i64>>,
            #[serde(default)]
            time_deltas: Option<Vec<f64>>,
            #[serde(default, borrow, rename = "$vscode")]
            vscode: Option<RawVscode<'a>>,
        }
        // serde_json's default recursion limit (128) stays on.
        let w: Whole = serde_json::from_slice(bytes).map_err(|e| Error::Parse(e.to_string()))?;
        Ok(RawCpuProfile {
            nodes: w.nodes,
            start_time: w.start_time,
            end_time: w.end_time,
            samples: w.samples,
            time_deltas: w.time_deltas,
            vscode: w.vscode.map(RawVscode::into_owned),
        })
    }

    fn error(&self, msg: impl std::fmt::Display, pos: usize) -> Error {
        Error::Parse(format!("{msg} at byte {}", self.consumed + pos as u64))
    }

    /// Consumes as much of `data` as possible; returns the bytes consumed.
    fn pump(&mut self, data: &[u8], eof: bool) -> Result<usize, Error> {
        let mut pos = 0;
        let consumed = |s: &mut Self, pos: usize| {
            s.consumed += pos as u64;
            Ok(pos)
        };
        loop {
            while pos < data.len() && data[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if matches!(self.state, State::Done) {
                return consumed(self, pos);
            }
            if pos == data.len() {
                return consumed(self, pos);
            }
            let c = data[pos];
            self.state = match self.state {
                State::Start => {
                    if c != b'{' {
                        return Err(self.error("expected `{`", pos));
                    }
                    pos += 1;
                    State::Top { first: true }
                }
                State::Top { first } => match c {
                    b'}' => {
                        pos += 1;
                        State::Done
                    }
                    b',' if !first => {
                        pos += 1;
                        State::Key
                    }
                    _ if first => State::Key,
                    _ => return Err(self.error("expected `,` or `}`", pos)),
                },
                State::Key => {
                    if c != b'"' {
                        return Err(self.error("expected a key", pos));
                    }
                    // key string, optional whitespace, then `:`
                    let mut scan = ValueScan::default();
                    let Some(len) = scan.scan(&data[pos..], eof) else {
                        return consumed(self, pos);
                    };
                    let mut colon = pos + len;
                    while colon < data.len() && data[colon].is_ascii_whitespace() {
                        colon += 1;
                    }
                    if colon == data.len() {
                        return consumed(self, pos);
                    }
                    if data[colon] != b':' {
                        return Err(self.error("expected `:`", colon));
                    }
                    let key: Cow<str> = serde_json::from_slice(&data[pos..pos + len])
                        .map_err(|e| self.error(e, pos))?;
                    pos = colon + 1;
                    State::Value(match key.as_ref() {
                        "nodes" => {
                            self.saw_nodes = true;
                            Field::Nodes
                        }
                        "samples" => Field::Samples,
                        "timeDeltas" => Field::TimeDeltas,
                        "startTime" => Field::StartTime,
                        "endTime" => Field::EndTime,
                        "$vscode" => Field::Vscode,
                        _ => Field::Other,
                    })
                }
                State::Value(field @ (Field::Nodes | Field::Samples | Field::TimeDeltas))
                    if c == b'[' =>
                {
                    pos += 1;
                    match field {
                        Field::Samples => self.out.samples = Some(Vec::new()),
                        Field::TimeDeltas => self.out.time_deltas = Some(Vec::new()),
                        _ => {}
                    }
                    State::Array { field, first: true }
                }
                State::Value(field) => {
                    let Some(len) = self.scan.scan(&data[pos..], eof) else {
                        return consumed(self, pos);
                    };
                    self.scan = ValueScan::default();
                    let span = &data[pos..pos + len];
                    match field {
                        Field::StartTime => self.out.start_time = self.number(span, pos)?,
                        Field::EndTime => self.out.end_time = self.number(span, pos)?,
                        Field::Vscode => {
                            let v: Option<RawVscode> =
                                serde_json::from_slice(span).map_err(|e| self.error(e, pos))?;
                            self.out.vscode = v.map(|v| v.into_owned());
                        }
                        Field::Nodes | Field::Samples | Field::TimeDeltas => {
                            // only `null` is valid here
                            serde_json::from_slice::<()>(span).map_err(|e| self.error(e, pos))?;
                        }
                        Field::Other => {}
                    }
                    pos += len;
                    State::Top { first: false }
                }
                State::Array { field, first } => match c {
                    b']' => {
                        pos += 1;
                        State::Top { first: false }
                    }
                    b',' if !first => {
                        pos += 1;
                        State::Element(field)
                    }
                    _ if first => State::Element(field),
                    _ => return Err(self.error("expected `,` or `]`", pos)),
                },
                State::Element(field) => {
                    let Some(len) = self.scan.scan(&data[pos..], eof) else {
                        return consumed(self, pos);
                    };
                    self.scan = ValueScan::default();
                    let span = &data[pos..pos + len];
                    match field {
                        Field::Nodes => {
                            let mut de = serde_json::Deserializer::from_slice(span);
                            NodeSeed(&mut self.out.nodes)
                                .deserialize(&mut de)
                                .and_then(|_| de.end())
                                .map_err(|e| self.error(e, pos))?;
                        }
                        Field::Samples => {
                            let v = self.integer(span, pos)?;
                            self.out.samples.as_mut().unwrap().push(v);
                        }
                        _ => {
                            let v = self.number(span, pos)?;
                            self.out.time_deltas.as_mut().unwrap().push(v);
                        }
                    }
                    pos += len;
                    State::Array {
                        field,
                        first: false,
                    }
                }
                State::Done => unreachable!(),
            };
        }
    }

    fn number(&self, span: &[u8], pos: usize) -> Result<f64, Error> {
        std::str::from_utf8(span)
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .ok_or_else(|| self.error("expected a number", pos))
    }

    fn integer(&self, span: &[u8], pos: usize) -> Result<i64, Error> {
        std::str::from_utf8(span)
            .ok()
            .and_then(|s| s.parse::<i64>().ok())
            .ok_or_else(|| self.error("expected an integer", pos))
    }
}

impl RawCallFrame<'_> {
    pub(crate) fn to_owned_frame(&self) -> RawCallFrame<'static> {
        RawCallFrame {
            function_name: Cow::Owned(self.function_name.to_string()),
            script_id: Cow::Owned(self.script_id.to_string()),
            url: Cow::Owned(self.url.to_string()),
            line_number: self.line_number,
            column_number: self.column_number,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PROFILE: &str = r#" {"startTime" : 5, "nodes": [
        {"id":1,"callFrame":{"functionName":"(root)","scriptId":"0","url":"","lineNumber":-1,"columnNumber":-1},"children":[2,3]},
        {"id":2,"callFrame":{"functionName":"a\"b","scriptId":1,"url":"x.js","lineNumber":1,"columnNumber":2},"positionTicks":[{"line":2,"ticks":3}],"extra":{"k":["]}"]}},
        {"id":3,"callFrame":{"functionName":"a\"b","scriptId":1,"url":"x.js","lineNumber":1,"columnNumber":2},"locationId":0}
      ], "unknown": [[1],{"a":"}"}], "samples":[2,3,2],"timeDeltas":[1,2.5,-0.5],"endTime":10.5,
      "$vscode":{"rootPath":"/r","locations":[]}} "#;

    fn check(p: &RawCpuProfile) {
        let col = |f: fn(&RawNode) -> i64| p.nodes.nodes.iter().map(f).collect::<Vec<_>>();
        assert_eq!(col(|n| n.id), vec![1, 2, 3]);
        assert_eq!(
            p.nodes.frames.frames.len(),
            2,
            "identical call frames are interned"
        );
        assert_eq!(col(|n| n.frame as i64), vec![0, 1, 1]);
        assert_eq!(p.nodes.call_frame(1).function_name, "a\"b");
        assert_eq!(p.nodes.call_frame(1).script_id, "1");
        assert_eq!(p.nodes.children_of(0), &[2, 3]);
        assert!(p.nodes.children_of(1).is_empty());
        assert_eq!(col(|n| n.ticks as i64), vec![0, 3, 0]);
        assert_eq!(p.nodes.location_ids, vec![(2, 0)]);
        assert!(p.nodes.parents.is_empty());
        assert_eq!(p.samples.as_deref(), Some(&[2, 3, 2][..]));
        assert_eq!(p.time_deltas.as_deref(), Some(&[1.0, 2.5, -0.5][..]));
        assert_eq!((p.start_time, p.end_time), (5.0, 10.5));
        assert_eq!(p.vscode.as_ref().unwrap().root_path.as_deref(), Some("/r"));
    }

    #[test]
    fn parses_in_one_piece_and_in_every_chunking() {
        check(&CpuProfileStream::parse(PROFILE.as_bytes()).unwrap());
        for size in 1..=17 {
            let mut s = CpuProfileStream::new();
            for chunk in PROFILE.as_bytes().chunks(size) {
                s.write(chunk).unwrap();
            }
            check(&s.finish().unwrap());
        }
    }

    #[test]
    fn rejects_malformed_input() {
        for bad in [
            "",
            "[]",
            "{}",
            r#"{"nodes":[{"id":1}]}"#,
            r#"{"nodes":[{"callFrame":{}}]}"#,
            r#"{"nodes":[] "samples":[]}"#,
            r#"{"samples":[1,x]}"#,
            r#"{"nodes":[]"#,
            r#"{"nodes":[]} x"#,
        ] {
            assert!(CpuProfileStream::parse(bad.as_bytes()).is_err(), "{bad}");
        }
    }
}
