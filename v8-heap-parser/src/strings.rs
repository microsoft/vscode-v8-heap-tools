/// A compact, append-only table of strings stored in a single buffer.
pub(crate) struct StringTable {
    data: String,
    /// `offsets[i]..offsets[i + 1]` is the range of string `i` in `data`.
    offsets: Vec<usize>,
}

impl Default for StringTable {
    fn default() -> Self {
        Self::new()
    }
}

impl StringTable {
    pub fn new() -> Self {
        StringTable {
            data: String::new(),
            offsets: vec![0],
        }
    }

    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    pub fn get(&self, index: u32) -> &str {
        let i = index as usize;
        match (self.offsets.get(i), self.offsets.get(i + 1)) {
            (Some(&s), Some(&e)) => &self.data[s..e],
            _ => "",
        }
    }

    pub fn push(&mut self, s: &str) -> u32 {
        self.data.push_str(s);
        self.offsets.push(self.data.len());
        (self.offsets.len() - 2) as u32
    }

    /// Appends a string from raw bytes, replacing invalid UTF-8.
    pub fn push_bytes(&mut self, b: &[u8]) -> u32 {
        match std::str::from_utf8(b) {
            Ok(s) => self.push(s),
            Err(_) => self.push(&String::from_utf8_lossy(b)),
        }
    }

    pub fn shrink_to_fit(&mut self) {
        self.data.shrink_to_fit();
        self.offsets.shrink_to_fit();
    }

    pub fn heap_size(&self) -> usize {
        self.data.capacity() + self.offsets.capacity() * std::mem::size_of::<usize>()
    }
}

/// Number of UTF-16 code units in `s`, i.e. JavaScript's `s.length`.
pub(crate) fn js_len(s: &str) -> usize {
    if s.is_ascii() {
        s.len()
    } else {
        s.chars().map(char::len_utf16).sum()
    }
}

/// Compares strings like JavaScript's `<` operator (by UTF-16 code units).
pub(crate) fn js_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    if a.is_ascii() && b.is_ascii() {
        return a.cmp(b);
    }
    a.encode_utf16().cmp(b.encode_utf16())
}

/// JavaScript's `parseInt(s, 10)`, returning `None` for `NaN`.
pub(crate) fn js_parse_int(s: &str) -> Option<f64> {
    let s = s.trim_start();
    let (neg, digits) = match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    let mut value = 0f64;
    let mut any = false;
    for b in digits.bytes() {
        if !b.is_ascii_digit() {
            break;
        }
        any = true;
        value = value * 10.0 + f64::from(b - b'0');
    }
    any.then_some(if neg { -value } else { value })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table() {
        let mut t = StringTable::new();
        assert_eq!(t.push("a"), 0);
        assert_eq!(t.push_bytes(b"bc"), 1);
        assert_eq!(t.push(""), 2);
        assert_eq!(t.get(1), "bc");
        assert_eq!(t.get(2), "");
        assert_eq!(t.get(99), "");
        assert_eq!(t.len(), 3);
    }

    #[test]
    fn parse_int() {
        assert_eq!(js_parse_int("12"), Some(12.0));
        assert_eq!(js_parse_int(" -3 / x"), Some(-3.0));
        assert_eq!(js_parse_int("x1"), None);
        assert_eq!(js_parse_int(""), None);
    }

    #[test]
    fn utf16() {
        assert_eq!(js_len("a😀"), 3);
        // Astral characters are surrogate pairs (0xD83D...), which sort
        // before high BMP characters in UTF-16 order.
        assert_eq!(js_cmp("\u{ff5e}", "😀"), std::cmp::Ordering::Greater);
        assert_eq!(js_cmp("\u{e000}", "😀"), std::cmp::Ordering::Greater);
    }
}
