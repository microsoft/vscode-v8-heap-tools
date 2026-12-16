//! An incremental (push) JSON tokenizer. Input may be split at arbitrary
//! byte boundaries; tokens are delivered to a [`Handler`] as soon as they are
//! complete. Strings are unescaped into a reusable buffer, and non-negative
//! integers are delivered without going through a float or a string.

use crate::error::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Number {
    UInt(u64),
    Float(f64),
}

pub(crate) trait Handler {
    fn start_object(&mut self) -> Result<()>;
    fn end_object(&mut self) -> Result<()>;
    fn start_array(&mut self) -> Result<()>;
    fn end_array(&mut self) -> Result<()>;
    fn key(&mut self, key: &[u8]) -> Result<()>;
    /// String value. Bytes are the unescaped string, normally UTF-8.
    fn string(&mut self, s: &[u8]) -> Result<()>;
    fn number(&mut self, n: Number) -> Result<()>;
    /// `true`, `false` or `null`.
    fn literal(&mut self) -> Result<()>;
    /// A run of non-negative integer values (array elements).
    fn integers(&mut self, values: &[u64]) -> Result<()> {
        values
            .iter()
            .try_for_each(|&v| self.number(Number::UInt(v)))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Expect {
    Value,
    KeyOrEnd,
    Key,
    Colon,
    CommaOrEndObject,
    ValueOrEndArray,
    CommaOrEndArray,
    Done,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Between,
    Str,
    Escape,
    Unicode { digits: u8, value: u16 },
    Number,
    Literal { word: &'static [u8], pos: u8 },
}

const MAX_DEPTH: usize = 4096;

pub(crate) struct Lexer {
    state: State,
    expect: Expect,
    /// `true` for objects, `false` for arrays.
    stack: Vec<bool>,
    string_is_key: bool,
    sbuf: Vec<u8>,
    pending_high_surrogate: Option<u16>,
    num_acc: u64,
    /// Set when the number isn't a plain non-negative integer that fits in
    /// a u64; the text is then accumulated in `nbuf`.
    num_complex: bool,
    nbuf: Vec<u8>,
    offset: u64,
}

impl Lexer {
    pub fn new() -> Self {
        Lexer {
            state: State::Between,
            expect: Expect::Value,
            stack: Vec::new(),
            string_is_key: false,
            sbuf: Vec::new(),
            pending_high_surrogate: None,
            num_acc: 0,
            num_complex: false,
            nbuf: Vec::new(),
            offset: 0,
        }
    }

    fn err(&self, at: usize, message: impl Into<String>) -> Error {
        Error::Syntax {
            offset: self.offset + at as u64,
            message: message.into(),
        }
    }

    /// Call once all input was fed. Errors if the document is incomplete.
    pub fn end<H: Handler>(&mut self, h: &mut H) -> Result<()> {
        if self.state == State::Number {
            // A bare top-level number may end at EOF.
            self.finish_number(h)?;
            self.after_value();
        }
        if self.expect != Expect::Done || self.state != State::Between {
            return Err(Error::UnexpectedEof);
        }
        Ok(())
    }

    fn after_value(&mut self) {
        self.expect = match self.stack.last() {
            None => Expect::Done,
            Some(true) => Expect::CommaOrEndObject,
            Some(false) => Expect::CommaOrEndArray,
        };
    }

    fn expects_value(&self) -> bool {
        matches!(self.expect, Expect::Value | Expect::ValueOrEndArray)
    }

    fn finish_number<H: Handler>(&mut self, h: &mut H) -> Result<()> {
        self.state = State::Between;
        if !self.num_complex {
            return h.number(Number::UInt(self.num_acc));
        }
        let text = std::str::from_utf8(&self.nbuf).unwrap_or("");
        match text.parse::<f64>() {
            Ok(f) if f.is_finite() => h.number(Number::Float(f)),
            _ => Err(Error::Syntax {
                offset: self.offset,
                message: format!("invalid number {text:?}"),
            }),
        }
    }

    fn push_char(&mut self, c: char) {
        let mut b = [0u8; 4];
        self.sbuf
            .extend_from_slice(c.encode_utf8(&mut b).as_bytes());
    }

    fn flush_surrogate(&mut self) {
        if self.pending_high_surrogate.take().is_some() {
            self.push_char(char::REPLACEMENT_CHARACTER);
        }
    }

    /// Fast path for runs of plain integers inside an array, the bulk of
    /// any heap snapshot. Returns the position up to which input was
    /// consumed; anything unusual is left to the general state machine.
    #[inline]
    fn integer_run<H: Handler>(&mut self, chunk: &[u8], mut i: usize, h: &mut H) -> Result<usize> {
        let len = chunk.len();
        let mut expect_value = match self.expect {
            Expect::Value | Expect::ValueOrEndArray => true,
            Expect::CommaOrEndArray => false,
            _ => return Ok(i),
        };
        // Whether a value or comma was consumed (so ValueOrEndArray no longer applies).
        let mut consumed_value = false;
        let mut batch = [0u64; 512];
        let mut n = 0;
        while i < len {
            let b = chunk[i];
            if expect_value {
                if b.is_ascii_digit() {
                    let mut v = u64::from(b - b'0');
                    let mut k = i + 1;
                    while k < len && k - i < 19 && chunk[k].is_ascii_digit() {
                        v = v * 10 + u64::from(chunk[k] - b'0');
                        k += 1;
                    }
                    // Bail if the number may continue in the next chunk, is
                    // too long for this fast path, or isn't a plain integer.
                    if k == len
                        || k - i >= 19
                        || matches!(chunk[k], b'.' | b'e' | b'E' | b'+' | b'-')
                    {
                        break;
                    }
                    batch[n] = v;
                    n += 1;
                    if n == batch.len() {
                        self.flush_integers(&batch[..n], i, h)?;
                        n = 0;
                    }
                    i = k;
                    expect_value = false;
                    consumed_value = true;
                } else if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                    i += 1;
                } else {
                    break;
                }
            } else if b == b',' {
                expect_value = true;
                consumed_value = true;
                i += 1;
            } else if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                i += 1;
            } else {
                break;
            }
        }
        self.flush_integers(&batch[..n], i, h)?;
        if expect_value {
            if consumed_value {
                self.expect = Expect::Value;
            }
        } else {
            self.expect = Expect::CommaOrEndArray;
        }
        Ok(i)
    }

    fn flush_integers<H: Handler>(&mut self, values: &[u64], at: usize, h: &mut H) -> Result<()> {
        if values.is_empty() {
            return Ok(());
        }
        h.integers(values).map_err(|e| match e {
            Error::Syntax { message, .. } => Error::Syntax {
                offset: self.offset + at as u64,
                message,
            },
            e => e,
        })
    }

    pub fn feed<H: Handler>(&mut self, chunk: &[u8], h: &mut H) -> Result<()> {
        let mut i = 0;
        let len = chunk.len();
        while i < len {
            match self.state {
                State::Between => {
                    if self.stack.last() == Some(&false) {
                        let j = self.integer_run(chunk, i, h)?;
                        if j != i {
                            i = j;
                            continue;
                        }
                    }
                    let b = chunk[i];
                    match b {
                        b' ' | b'\n' | b'\r' | b'\t' => {}
                        b'"' => {
                            if self.expects_value() {
                                self.string_is_key = false;
                            } else if matches!(self.expect, Expect::KeyOrEnd | Expect::Key) {
                                self.string_is_key = true;
                            } else {
                                return Err(self.err(i, "unexpected string"));
                            }
                            self.sbuf.clear();
                            self.state = State::Str;
                        }
                        b'0'..=b'9' | b'-' => {
                            if !self.expects_value() {
                                return Err(self.err(i, "unexpected number"));
                            }
                            if b == b'-' {
                                self.num_complex = true;
                                self.nbuf.clear();
                                self.nbuf.push(b'-');
                                self.num_acc = 0;
                            } else {
                                self.num_complex = false;
                                self.num_acc = u64::from(b - b'0');
                            }
                            self.state = State::Number;
                        }
                        b't' | b'f' | b'n' => {
                            if !self.expects_value() {
                                return Err(self.err(i, "unexpected literal"));
                            }
                            let word: &'static [u8] = match b {
                                b't' => b"true",
                                b'f' => b"false",
                                _ => b"null",
                            };
                            self.state = State::Literal { word, pos: 1 };
                        }
                        b'{' | b'[' => {
                            if !self.expects_value() {
                                return Err(self.err(i, "unexpected container"));
                            }
                            if self.stack.len() >= MAX_DEPTH {
                                return Err(self.err(i, "nesting too deep"));
                            }
                            if b == b'{' {
                                self.stack.push(true);
                                self.expect = Expect::KeyOrEnd;
                                h.start_object()?;
                            } else {
                                self.stack.push(false);
                                self.expect = Expect::ValueOrEndArray;
                                h.start_array()?;
                            }
                        }
                        b'}' => {
                            if !matches!(self.expect, Expect::KeyOrEnd | Expect::CommaOrEndObject) {
                                return Err(self.err(i, "unexpected '}'"));
                            }
                            self.stack.pop();
                            h.end_object()?;
                            self.after_value();
                        }
                        b']' => {
                            if !matches!(
                                self.expect,
                                Expect::ValueOrEndArray | Expect::CommaOrEndArray
                            ) {
                                return Err(self.err(i, "unexpected ']'"));
                            }
                            self.stack.pop();
                            h.end_array()?;
                            self.after_value();
                        }
                        b',' => {
                            self.expect = match self.expect {
                                Expect::CommaOrEndObject => Expect::Key,
                                Expect::CommaOrEndArray => Expect::Value,
                                _ => return Err(self.err(i, "unexpected ','")),
                            };
                        }
                        b':' => {
                            if self.expect != Expect::Colon {
                                return Err(self.err(i, "unexpected ':'"));
                            }
                            self.expect = Expect::Value;
                        }
                        _ => return Err(self.err(i, format!("unexpected byte 0x{b:02x}"))),
                    }
                    i += 1;
                }
                State::Number => {
                    // Fast path: plain digits.
                    while i < len {
                        let b = chunk[i];
                        if b.is_ascii_digit() {
                            if self.num_complex {
                                self.nbuf.push(b);
                            } else {
                                match self
                                    .num_acc
                                    .checked_mul(10)
                                    .and_then(|v| v.checked_add(u64::from(b - b'0')))
                                {
                                    Some(v) => self.num_acc = v,
                                    None => {
                                        self.num_complex = true;
                                        self.nbuf.clear();
                                        self.nbuf
                                            .extend_from_slice(self.num_acc.to_string().as_bytes());
                                        self.nbuf.push(b);
                                    }
                                }
                            }
                            i += 1;
                        } else if matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                            if !self.num_complex {
                                self.num_complex = true;
                                self.nbuf.clear();
                                self.nbuf
                                    .extend_from_slice(self.num_acc.to_string().as_bytes());
                            }
                            self.nbuf.push(b);
                            i += 1;
                        } else {
                            self.offset += i as u64;
                            let r = self.finish_number(h);
                            self.offset -= i as u64;
                            r?;
                            self.after_value();
                            // Reprocess this byte in the `Between` state.
                            break;
                        }
                    }
                }
                State::Str => {
                    let rest = &chunk[i..];
                    match rest.iter().position(|&b| b == b'"' || b == b'\\') {
                        None => {
                            if !rest.is_empty() {
                                self.flush_surrogate();
                            }
                            self.sbuf.extend_from_slice(rest);
                            i = len;
                        }
                        Some(p) => {
                            if p > 0 {
                                self.flush_surrogate();
                                self.sbuf.extend_from_slice(&rest[..p]);
                            }
                            i += p + 1;
                            if rest[p] == b'\\' {
                                self.state = State::Escape;
                            } else {
                                self.flush_surrogate();
                                self.state = State::Between;
                                if self.string_is_key {
                                    self.expect = Expect::Colon;
                                    h.key(&self.sbuf)?;
                                } else {
                                    h.string(&self.sbuf)?;
                                    self.after_value();
                                }
                            }
                        }
                    }
                }
                State::Escape => {
                    let b = chunk[i];
                    i += 1;
                    if b == b'u' {
                        self.state = State::Unicode {
                            digits: 0,
                            value: 0,
                        };
                        continue;
                    }
                    self.flush_surrogate();
                    let c = match b {
                        b'"' => b'"',
                        b'\\' => b'\\',
                        b'/' => b'/',
                        b'b' => 0x08,
                        b'f' => 0x0c,
                        b'n' => b'\n',
                        b'r' => b'\r',
                        b't' => b'\t',
                        _ => return Err(self.err(i - 1, "invalid escape")),
                    };
                    self.sbuf.push(c);
                    self.state = State::Str;
                }
                State::Unicode { digits, value } => {
                    let b = chunk[i];
                    let d = match b {
                        b'0'..=b'9' => b - b'0',
                        b'a'..=b'f' => b - b'a' + 10,
                        b'A'..=b'F' => b - b'A' + 10,
                        _ => return Err(self.err(i, "invalid unicode escape")),
                    };
                    i += 1;
                    let value = (value << 4) | u16::from(d);
                    if digits < 3 {
                        self.state = State::Unicode {
                            digits: digits + 1,
                            value,
                        };
                        continue;
                    }
                    self.state = State::Str;
                    match value {
                        0xD800..=0xDBFF => {
                            self.flush_surrogate();
                            self.pending_high_surrogate = Some(value);
                        }
                        0xDC00..=0xDFFF => match self.pending_high_surrogate.take() {
                            Some(hi) => {
                                let cp = 0x10000
                                    + ((u32::from(hi) - 0xD800) << 10)
                                    + (u32::from(value) - 0xDC00);
                                self.push_char(
                                    char::from_u32(cp).unwrap_or(char::REPLACEMENT_CHARACTER),
                                );
                            }
                            None => self.push_char(char::REPLACEMENT_CHARACTER),
                        },
                        v => {
                            self.flush_surrogate();
                            self.push_char(
                                char::from_u32(u32::from(v)).unwrap_or(char::REPLACEMENT_CHARACTER),
                            );
                        }
                    }
                }
                State::Literal { word, pos } => {
                    let b = chunk[i];
                    if word.get(pos as usize) != Some(&b) {
                        return Err(self.err(i, "invalid literal"));
                    }
                    i += 1;
                    if pos as usize + 1 == word.len() {
                        self.state = State::Between;
                        h.literal()?;
                        self.after_value();
                    } else {
                        self.state = State::Literal { word, pos: pos + 1 };
                    }
                }
            }
        }
        self.offset += len as u64;
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Records tokens as a string for comparisons.
    #[derive(Default)]
    pub struct Recorder(pub String);

    impl Handler for Recorder {
        fn start_object(&mut self) -> Result<()> {
            self.0.push('{');
            Ok(())
        }
        fn end_object(&mut self) -> Result<()> {
            self.0.push('}');
            Ok(())
        }
        fn start_array(&mut self) -> Result<()> {
            self.0.push('[');
            Ok(())
        }
        fn end_array(&mut self) -> Result<()> {
            self.0.push(']');
            Ok(())
        }
        fn key(&mut self, key: &[u8]) -> Result<()> {
            self.0 += &format!("k{:?}", String::from_utf8_lossy(key));
            Ok(())
        }
        fn string(&mut self, s: &[u8]) -> Result<()> {
            self.0 += &format!("s{:?}", String::from_utf8_lossy(s));
            Ok(())
        }
        fn number(&mut self, n: Number) -> Result<()> {
            self.0 += &format!("n{n:?}");
            Ok(())
        }
        fn literal(&mut self) -> Result<()> {
            self.0.push('l');
            Ok(())
        }
    }

    fn lex_chunks(input: &[u8], chunk: usize) -> Result<String> {
        let mut l = Lexer::new();
        let mut r = Recorder::default();
        for c in input.chunks(chunk.max(1)) {
            l.feed(c, &mut r)?;
        }
        l.end(&mut r)?;
        Ok(r.0)
    }

    #[test]
    fn tokens_independent_of_chunking() {
        let input = br#" {"a" : [1, 23 ,-4.5e1, 18446744073709551616, true, null],
            "b\"\\\/\n\u00e9\ud83d\ude00\ud800x": {"c": "", "d": [[]], "e": false}} "#;
        let expected = lex_chunks(input, input.len()).unwrap();
        assert!(expected.contains("nUInt(23)"));
        assert!(expected.contains("nFloat(-45.0)"));
        assert!(expected.contains("\"b\\\"\\\\/\\né😀\u{fffd}x\""));
        for size in 1..12 {
            assert_eq!(
                lex_chunks(input, size).unwrap(),
                expected,
                "chunk size {size}"
            );
        }
    }

    #[test]
    fn errors() {
        for bad in [
            &b"{"[..],
            b"{\"a\":}",
            b"{\"a\" 1}",
            b"[1,]",
            b"[1 2]",
            b"{\"a\":tru}",
            b"\"abc",
            b"[\"\\q\"]",
            b"{} {}",
            b"[1.2.3]",
            b"",
        ] {
            assert!(
                lex_chunks(bad, 1).is_err(),
                "{:?}",
                String::from_utf8_lossy(bad)
            );
            assert!(
                lex_chunks(bad, 100).is_err(),
                "{:?}",
                String::from_utf8_lossy(bad)
            );
        }
    }

    #[test]
    fn depth_limit() {
        let deep = vec![b'['; MAX_DEPTH + 1];
        assert!(matches!(lex_chunks(&deep, 1000), Err(Error::Syntax { .. })));
    }
}
