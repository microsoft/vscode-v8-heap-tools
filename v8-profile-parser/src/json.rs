//! A minimal, non-recursive JSON scanner.
//!
//! Used for the recursive `head` tree of heap profiles: nesting there is one
//! level per stack frame, so recursive descent (as serde does) could overflow
//! the stack on deep profiles. The scanner only finds value boundaries; leaf
//! values are still parsed (and validated) by serde_json.

use std::borrow::Cow;

use crate::Error;

pub(crate) struct Scanner<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Scanner<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Scanner { bytes, pos: 0 }
    }

    pub fn error(&self, msg: &str) -> Error {
        Error::Parse(format!("{msg} at byte {}", self.pos))
    }

    fn ws(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.bytes.get(self.pos) {
            self.pos += 1;
        }
    }

    /// Consumes `c` (after whitespace) if it is next.
    pub fn eat(&mut self, c: u8) -> bool {
        self.ws();
        if self.bytes.get(self.pos) == Some(&c) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    pub fn expect(&mut self, c: u8) -> Result<(), Error> {
        if self.eat(c) {
            Ok(())
        } else {
            Err(self.error(&format!("expected `{}`", c as char)))
        }
    }

    /// Requires that only whitespace remains.
    pub fn end(&mut self) -> Result<(), Error> {
        self.ws();
        if self.pos == self.bytes.len() {
            Ok(())
        } else {
            Err(self.error("trailing characters"))
        }
    }

    /// Scans a string starting at the current position (which must be `"`)
    /// and returns its span including the quotes.
    fn string(&mut self) -> Result<&'a [u8], Error> {
        let start = self.pos;
        self.pos += 1;
        while let Some(&b) = self.bytes.get(self.pos) {
            self.pos += 1;
            match b {
                b'"' => return Ok(&self.bytes[start..self.pos]),
                b'\\' => self.pos += 1,
                _ => {}
            }
        }
        Err(self.error("unterminated string"))
    }

    /// Reads an object key and the following `:`.
    pub fn key(&mut self) -> Result<Cow<'a, str>, Error> {
        self.ws();
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(self.error("expected a key"));
        }
        let span = self.string()?;
        let inner = &span[1..span.len() - 1];
        let key = if inner.contains(&b'\\') {
            Cow::Owned(
                serde_json::from_slice::<String>(span).map_err(|e| self.error(&e.to_string()))?,
            )
        } else {
            Cow::Borrowed(std::str::from_utf8(inner).map_err(|_| self.error("invalid UTF-8"))?)
        };
        self.expect(b':')?;
        Ok(key)
    }

    /// Skips any value (iteratively) and returns its span.
    pub fn value(&mut self) -> Result<&'a [u8], Error> {
        self.ws();
        let start = self.pos;
        match self.bytes.get(self.pos) {
            None => return Err(self.error("expected a value")),
            Some(b'"') => {
                self.string()?;
            }
            Some(b'{' | b'[') => {
                let mut depth = 0usize;
                loop {
                    match self.bytes.get(self.pos) {
                        None => return Err(self.error("unterminated value")),
                        Some(b'"') => {
                            self.string()?;
                            continue;
                        }
                        Some(b'{' | b'[') => depth += 1,
                        Some(b'}' | b']') => {
                            depth -= 1;
                            if depth == 0 {
                                self.pos += 1;
                                break;
                            }
                        }
                        _ => {}
                    }
                    self.pos += 1;
                }
            }
            Some(_) => {
                while let Some(&b) = self.bytes.get(self.pos) {
                    if matches!(b, b',' | b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r') {
                        break;
                    }
                    self.pos += 1;
                }
            }
        }
        Ok(&self.bytes[start..self.pos])
    }

    /// Parses the next value with serde_json (which validates it).
    pub fn parse<T: serde::Deserialize<'a>>(&mut self) -> Result<T, Error> {
        let span = self.value()?;
        serde_json::from_slice(span).map_err(|e| self.error(&e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skips_nested_values_and_strings() {
        let mut s = Scanner::new(br#" {"a":[1,{"b":"}]\""}],"c":2} "#);
        let span = s.value().unwrap();
        assert_eq!(span, br#"{"a":[1,{"b":"}]\""}],"c":2}"#);
        s.end().unwrap();
        assert!(Scanner::new(b"[[1]").value().is_err());
        assert!(Scanner::new(b"\"abc").value().is_err());
    }
}
