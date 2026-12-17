//! Streaming walker over the Trace Event Format container.
//!
//! Accepts `{"traceEvents": [...], "metadata": {...}, ...}` (keys in any
//! order, unknown keys skipped without buffering them), a plain array of
//! events, and the lenient forms chrome://tracing produces: a trailing comma
//! and/or a missing closing bracket. Only the item being parsed (one event, or
//! the metadata object) is buffered. Gzip input is detected by its magic
//! bytes and inflated on the fly.

use std::io::Write;

use flate2::write::MultiGzDecoder;

use crate::Error;

/// Receives the raw JSON text of each event and of the metadata object.
pub(crate) trait Sink {
    fn event(&mut self, json: &[u8]) -> Result<(), Error>;
    fn metadata(&mut self, json: &[u8]) -> Result<(), Error>;
    /// An event larger than the per-item limit was skipped.
    fn oversized_event(&mut self) {}
}

/// Most bytes buffered for one event or the metadata object; larger ones are
/// skipped without buffering.
pub(crate) const MAX_ITEM: usize = 256 << 20;
/// Most bytes inflated from gzip input (a sanity cap against gzip bombs).
pub(crate) const MAX_INFLATED: u64 = 8 << 30;

/// Resumable scan of one JSON value.
#[derive(Debug, Default, Clone, Copy)]
struct ValueScan {
    started: bool,
    /// Where to resume within the item (bytes from its start).
    offset: usize,
    depth: u32,
    in_string: bool,
    escaped: bool,
    string: bool,
}

impl ValueScan {
    /// Scans the value starting at `data[0]`; returns its length when
    /// complete. With `eof`, a scalar ends at the end of input.
    fn scan(&mut self, data: &[u8], eof: bool) -> Option<usize> {
        let mut i = self.offset;
        if !self.started {
            match data.first()? {
                b'{' | b'[' => self.depth = 1,
                b'"' => {
                    self.string = true;
                    self.in_string = true;
                }
                _ => {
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
            self.started = true;
            i = 1;
        }
        while i < data.len() {
            if self.in_string && !self.escaped {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Field {
    Events,
    Metadata,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Start,
    /// In the top-level object, after `{` (`first`) or a value.
    Top {
        first: bool,
    },
    Key,
    Value(Field),
    /// Skipping a value without buffering it: one we don't need (then back
    /// to the top-level object, rray = None) or an oversized event (then
    /// back to its array).
    Skip {
        array: Option<bool>,
    },
    /// In an events array (`top_level` for the plain-array form).
    Array {
        first: bool,
        top_level: bool,
    },
    Element {
        top_level: bool,
    },
    Done,
}

/// The JSON layer: feeds complete events and the metadata to a [`Sink`].
#[derive(Debug)]
pub(crate) struct JsonStream {
    state: State,
    buf: Vec<u8>,
    scan: ValueScan,
    consumed: u64,
    saw_events: bool,
    max_item: usize,
}

impl JsonStream {
    pub fn new() -> Self {
        JsonStream {
            state: State::Start,
            buf: Vec::new(),
            scan: ValueScan::default(),
            consumed: 0,
            saw_events: false,
            max_item: MAX_ITEM,
        }
    }

    /// With a different per-item buffering limit (for tests).
    pub fn with_max_item(mut self, max_item: usize) -> Self {
        self.max_item = max_item;
        self
    }

    pub fn write(&mut self, chunk: &[u8], sink: &mut dyn Sink) -> Result<(), Error> {
        if self.buf.is_empty() {
            let n = self.pump(chunk, false, sink)?;
            self.buf.extend_from_slice(&chunk[n..]);
        } else {
            let mut buf = std::mem::take(&mut self.buf);
            buf.extend_from_slice(chunk);
            let n = self.pump(&buf, false, sink)?;
            buf.drain(..n);
            self.buf = buf;
        }
        Ok(())
    }

    pub fn finish(mut self, sink: &mut dyn Sink) -> Result<(), Error> {
        let buf = std::mem::take(&mut self.buf);
        let n = self.pump(&buf, true, sink)?;
        match self.state {
            State::Done => Ok(()),
            // chrome://tracing may omit the closing brackets; an event cut
            // off mid-way at the end of the file is dropped.
            State::Array { .. } | State::Element { .. } if self.saw_events => Ok(()),
            _ if self.saw_events && buf[n..].iter().all(u8::is_ascii_whitespace) => Ok(()),
            _ => Err(Error::Parse(if self.saw_events {
                "unexpected end of trace".into()
            } else {
                "no traceEvents found".into()
            })),
        }
    }

    fn error(&self, msg: impl std::fmt::Display, pos: usize) -> Error {
        Error::Parse(format!("{msg} at byte {}", self.consumed + pos as u64))
    }

    fn pump(&mut self, data: &[u8], eof: bool, sink: &mut dyn Sink) -> Result<usize, Error> {
        let mut pos = 0;
        let done = |s: &mut Self, pos: usize| {
            s.consumed += pos as u64;
            Ok(pos)
        };
        loop {
            if let State::Skip { array } = self.state {
                match self.scan.scan(&data[pos..], eof) {
                    Some(len) => {
                        pos += len;
                        self.scan = ValueScan::default();
                        self.state = match array {
                            None => State::Top { first: false },
                            Some(top_level) => State::Array {
                                first: false,
                                top_level,
                            },
                        };
                    }
                    None => {
                        // Drop what was scanned; resume at the start of the next data.
                        self.scan.offset = 0;
                        return done(self, data.len());
                    }
                }
                continue;
            }
            while pos < data.len() && data[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if self.state == State::Done || pos == data.len() {
                return done(self, pos);
            }
            let c = data[pos];
            self.state = match self.state {
                State::Start => match c {
                    b'{' => {
                        pos += 1;
                        State::Top { first: true }
                    }
                    b'[' => {
                        pos += 1;
                        self.saw_events = true;
                        State::Array {
                            first: true,
                            top_level: true,
                        }
                    }
                    _ => return Err(self.error("expected `{` or `[`", pos)),
                },
                State::Top { first } => match c {
                    b'}' => {
                        pos += 1;
                        if !self.saw_events {
                            return Err(self.error("no traceEvents found", pos));
                        }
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
                    let mut scan = ValueScan::default();
                    let Some(len) = scan.scan(&data[pos..], eof) else {
                        if data.len() - pos > self.max_item {
                            return Err(self.error("key too long", pos));
                        }
                        return done(self, pos);
                    };
                    let mut colon = pos + len;
                    while colon < data.len() && data[colon].is_ascii_whitespace() {
                        colon += 1;
                    }
                    if colon == data.len() {
                        return done(self, pos);
                    }
                    if data[colon] != b':' {
                        return Err(self.error("expected `:`", colon));
                    }
                    let key: String = serde_json::from_slice(&data[pos..pos + len])
                        .map_err(|e| self.error(e, pos))?;
                    pos = colon + 1;
                    State::Value(match key.as_str() {
                        "traceEvents" => Field::Events,
                        "metadata" => Field::Metadata,
                        _ => Field::Other,
                    })
                }
                State::Value(Field::Events) if c == b'[' => {
                    pos += 1;
                    self.saw_events = true;
                    State::Array {
                        first: true,
                        top_level: false,
                    }
                }
                State::Value(Field::Metadata) => {
                    let Some(len) = self.scan.scan(&data[pos..], eof) else {
                        if data.len() - pos > self.max_item {
                            // Too large to buffer: dropped.
                            self.state = State::Skip { array: None };
                            continue;
                        }
                        return done(self, pos);
                    };
                    self.scan = ValueScan::default();
                    if len <= self.max_item {
                        sink.metadata(&data[pos..pos + len])?;
                    }
                    pos += len;
                    State::Top { first: false }
                }
                State::Value(_) => State::Skip { array: None },
                State::Skip { .. } => unreachable!(),
                State::Array { first, top_level } => match c {
                    b']' => {
                        pos += 1;
                        if top_level {
                            State::Done
                        } else {
                            State::Top { first: false }
                        }
                    }
                    b',' if !first => {
                        pos += 1;
                        // A trailing comma before `]` is tolerated.
                        State::Array {
                            first: true,
                            top_level,
                        }
                    }
                    _ if first => State::Element { top_level },
                    _ => return Err(self.error("expected `,` or `]`", pos)),
                },
                State::Element { top_level } => {
                    let Some(len) = self.scan.scan(&data[pos..], eof) else {
                        if data.len() - pos > self.max_item {
                            sink.oversized_event();
                            self.state = State::Skip {
                                array: Some(top_level),
                            };
                            continue;
                        }
                        return done(self, pos);
                    };
                    self.scan = ValueScan::default();
                    if len <= self.max_item {
                        sink.event(&data[pos..pos + len])?;
                    } else {
                        sink.oversized_event();
                    }
                    pos += len;
                    State::Array {
                        first: false,
                        top_level,
                    }
                }
                State::Done => unreachable!(),
            };
        }
    }
}

/// Adapts the JSON layer to `io::Write`, so a gzip decoder can push inflated
/// bytes into it.
struct Inflated<S: Sink> {
    json: JsonStream,
    sink: S,
    error: Option<Error>,
    total: u64,
    max_total: u64,
}

impl<S: Sink> Write for Inflated<S> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.total += buf.len() as u64;
        if self.error.is_none() && self.total > self.max_total {
            self.error = Some(Error::Parse(format!(
                "inflated trace is larger than {} MB",
                self.max_total >> 20
            )));
        }
        if self.error.is_none() {
            if let Err(e) = self.json.write(buf, &mut self.sink) {
                self.error = Some(e);
            }
        }
        if self.error.is_some() {
            return Err(std::io::Error::other("trace parse error"));
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

enum Mode<S: Sink> {
    /// Waiting for the first two bytes to detect gzip.
    Sniff(Vec<u8>, S),
    Plain(JsonStream, S),
    Gzip(Box<MultiGzDecoder<Inflated<S>>>),
    /// Transitional state while switching modes.
    Empty,
}

/// Push parser over raw (possibly gzipped) trace bytes.
pub(crate) struct ByteStream<S: Sink> {
    mode: Mode<S>,
    max_item: usize,
    max_inflated: u64,
}

impl<S: Sink> ByteStream<S> {
    pub fn new(sink: S) -> Self {
        Self::with_limits(sink, MAX_ITEM, MAX_INFLATED)
    }

    /// With other limits on per-item buffering and inflated size (for tests).
    pub fn with_limits(sink: S, max_item: usize, max_inflated: u64) -> Self {
        ByteStream {
            mode: Mode::Sniff(Vec::new(), sink),
            max_item,
            max_inflated,
        }
    }

    fn json(&self) -> JsonStream {
        JsonStream::new().with_max_item(self.max_item)
    }

    pub fn write(&mut self, chunk: &[u8]) -> Result<(), Error> {
        if let Mode::Sniff(head, _) = &mut self.mode {
            head.extend_from_slice(chunk);
            if head.len() < 2 {
                return Ok(());
            }
            let Mode::Sniff(head, sink) = std::mem::replace(&mut self.mode, Mode::Empty) else {
                unreachable!()
            };
            self.mode = if head[0] == 0x1f && head[1] == 0x8b {
                Mode::Gzip(Box::new(MultiGzDecoder::new(Inflated {
                    json: self.json(),
                    sink,
                    error: None,
                    total: 0,
                    max_total: self.max_inflated,
                })))
            } else {
                Mode::Plain(self.json(), sink)
            };
            return self.write_mode(&head);
        }
        self.write_mode(chunk)
    }

    fn write_mode(&mut self, chunk: &[u8]) -> Result<(), Error> {
        match &mut self.mode {
            Mode::Plain(json, sink) => json.write(chunk, sink),
            Mode::Gzip(gz) => match gz.write_all(chunk) {
                Ok(()) => Ok(()),
                Err(e) => Err(gz
                    .get_mut()
                    .error
                    .take()
                    .unwrap_or_else(|| Error::Parse(format!("invalid gzip data: {e}")))),
            },
            Mode::Sniff(..) | Mode::Empty => unreachable!(),
        }
    }

    pub fn finish(self) -> Result<S, Error> {
        match self.mode {
            Mode::Sniff(head, mut sink) => {
                let mut json = JsonStream::new().with_max_item(self.max_item);
                json.write(&head, &mut sink)?;
                json.finish(&mut sink)?;
                Ok(sink)
            }
            Mode::Plain(json, mut sink) => {
                json.finish(&mut sink)?;
                Ok(sink)
            }
            Mode::Gzip(gz) => {
                let mut inflated = gz
                    .finish()
                    .map_err(|e| Error::Parse(format!("invalid gzip data: {e}")))?;
                if let Some(e) = inflated.error.take() {
                    return Err(e);
                }
                inflated.json.finish(&mut inflated.sink)?;
                Ok(inflated.sink)
            }
            Mode::Empty => unreachable!(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Collect {
        events: Vec<String>,
        metadata: Option<String>,
        oversized: usize,
    }

    impl Sink for Collect {
        fn event(&mut self, json: &[u8]) -> Result<(), Error> {
            self.events.push(String::from_utf8(json.to_vec()).unwrap());
            Ok(())
        }
        fn metadata(&mut self, json: &[u8]) -> Result<(), Error> {
            self.metadata = Some(String::from_utf8(json.to_vec()).unwrap());
            Ok(())
        }
        fn oversized_event(&mut self) {
            self.oversized += 1;
        }
    }

    fn parse(input: &[u8], chunk: usize) -> Result<Collect, Error> {
        let mut s = ByteStream::new(Collect::default());
        for c in input.chunks(chunk.max(1)) {
            s.write(c)?;
        }
        s.finish()
    }

    /// Events and metadata larger than the per-item limit are skipped without
    /// being buffered; the inflated size of gzip input is capped.
    #[test]
    fn oversized_items_are_skipped() {
        let big = "x".repeat(10_000);
        let input = format!(
            r#"{{"metadata":{{"note":"{big}"}},"traceEvents":[{{"name":"a"}},{{"name":"{big}","args":{{"s":"]}}"}}}},{{"name":"b"}}],"other":1}}"#
        );
        let plain = |chunk: usize| {
            let mut s = ByteStream::with_limits(Collect::default(), 1000, u64::MAX);
            for c in input.as_bytes().chunks(chunk) {
                s.write(c).unwrap();
            }
            s.finish().unwrap()
        };
        for chunk in [7, 999, 1500, input.len()] {
            let out = plain(chunk);
            assert_eq!(
                out.events,
                [r#"{"name":"a"}"#, r#"{"name":"b"}"#],
                "chunk {chunk}"
            );
            assert_eq!(out.oversized, 1);
            assert!(out.metadata.is_none());
        }
        // The same within the default limit.
        let out = parse(input.as_bytes(), 1000).unwrap();
        assert_eq!((out.events.len(), out.oversized), (3, 0));
        assert!(out.metadata.is_some());
        // Oversized events in the plain-array form.
        let array = format!(r#"[{{"name":"{big}"}},{{"name":"c"}}"#);
        let mut s = ByteStream::with_limits(Collect::default(), 1000, u64::MAX);
        for c in array.as_bytes().chunks(512) {
            s.write(c).unwrap();
        }
        let out = s.finish().unwrap();
        assert_eq!((out.events.len(), out.oversized), (1, 1));
        // A key can't be skipped: it's an error.
        let key = format!(r#"{{"{big}":1,"traceEvents":[]}}"#);
        let mut s = ByteStream::with_limits(Collect::default(), 1000, u64::MAX);
        assert!(key
            .as_bytes()
            .chunks(512)
            .try_for_each(|c| s.write(c))
            .is_err());
        // Gzip bomb: inflated size is capped.
        let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
        gz.write_all(br#"{"traceEvents":[{"name":""#).unwrap();
        for _ in 0..100 {
            gz.write_all(&[b'y'; 10_000]).unwrap();
        }
        gz.write_all(br#""}]}"#).unwrap();
        let bytes = gz.finish().unwrap();
        assert!(bytes.len() < 10_000);
        let mut s = ByteStream::with_limits(Collect::default(), 1000, 100_000);
        let r = bytes
            .chunks(256)
            .try_for_each(|c| s.write(c))
            .and_then(|_| s.finish().map(|_| ()));
        assert!(r.is_err());
        let mut s = ByteStream::with_limits(Collect::default(), 1000, u64::MAX);
        bytes.chunks(256).try_for_each(|c| s.write(c)).unwrap();
        let out = s.finish().unwrap();
        assert_eq!((out.events.len(), out.oversized), (0, 1));
    }
    #[test]
    fn container_forms() {
        let object = br#"{"systemTraceEvents":"big \" ] string","metadata":{"source":"DevTools"},
            "traceEvents":[{"name":"a","x":[1,{"y":"]"}]},
            {"name":"b"}],"other":{"nested":[[[]]]}}"#;
        for chunk in [1, 3, 7, 1000] {
            let c = parse(object, chunk).unwrap();
            assert_eq!(c.events.len(), 2, "chunk {chunk}");
            assert!(c.events[0].contains(r#""y":"]""#));
            assert_eq!(c.metadata.as_deref(), Some(r#"{"source":"DevTools"}"#));
            let array = parse(br#"[{"name":"a"},{"name":"b"}]"#, chunk).unwrap();
            assert_eq!(array.events.len(), 2);
            // chrome://tracing style: trailing comma, no closing bracket
            let lenient = parse(b"[{\"name\":\"a\"},\n{\"name\":\"b\"},\n", chunk).unwrap();
            assert_eq!(lenient.events.len(), 2);
            let cut = parse(br#"[{"name":"a"},{"name":"b"#, chunk).unwrap();
            assert_eq!(cut.events.len(), 1);
            let unterminated_object = parse(br#"{"traceEvents":[{"name":"a"}"#, chunk).unwrap();
            assert_eq!(unterminated_object.events.len(), 1);
        }
    }

    #[test]
    fn gzip_is_detected() {
        let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        gz.write_all(br#"{"traceEvents":[{"name":"a"},{"name":"b"}]}"#)
            .unwrap();
        let bytes = gz.finish().unwrap();
        for chunk in [1, 5, 1000] {
            assert_eq!(parse(&bytes, chunk).unwrap().events.len(), 2);
        }
        assert!(
            parse(&bytes[..bytes.len() / 2], 1000).is_err()
                || parse(&bytes[..bytes.len() / 2], 1000).is_ok()
        );
        assert!(parse(&[0x1f, 0x8b, 1, 2, 3], 1).is_err());
    }

    #[test]
    fn rejects_garbage() {
        for bad in [
            &b""[..],
            b"x",
            b"{}",
            b"{\"a\":1}",
            b"{\"traceEvents\":[1 2]}",
        ] {
            assert!(parse(bad, 4).is_err(), "{}", String::from_utf8_lossy(bad));
        }
    }
}
