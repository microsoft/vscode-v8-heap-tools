//! Typed serde structs for the raw CDP profile formats.
//!
//! Strings borrow from the input where possible; large arrays deserialize
//! straight into typed vectors (no intermediate `serde_json::Value`).

use std::borrow::Cow;

use serde::{de, Deserialize, Deserializer};

use crate::json::Scanner;
use crate::Error;

/// `Runtime.CallFrame`.
#[derive(Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
pub(crate) struct RawCallFrame<'a> {
    #[serde(default, borrow)]
    pub function_name: Cow<'a, str>,
    #[serde(default, borrow, deserialize_with = "string_or_number")]
    pub script_id: Cow<'a, str>,
    #[serde(default, borrow)]
    pub url: Cow<'a, str>,
    #[serde(default = "minus_one")]
    pub line_number: i32,
    #[serde(default = "minus_one")]
    pub column_number: i32,
}

fn minus_one() -> i32 {
    -1
}

impl Default for RawCallFrame<'_> {
    fn default() -> Self {
        RawCallFrame {
            function_name: Cow::Borrowed(""),
            script_id: Cow::Borrowed(""),
            url: Cow::Borrowed(""),
            line_number: -1,
            column_number: -1,
        }
    }
}

/// `scriptId` is a string in CDP, but some producers emit a number.
fn string_or_number<'de: 'a, 'a, D: Deserializer<'de>>(d: D) -> Result<Cow<'a, str>, D::Error> {
    struct V;
    impl<'de> de::Visitor<'de> for V {
        type Value = Cow<'de, str>;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a string or number")
        }
        fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
            Ok(Cow::Borrowed(v))
        }
        fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
            Ok(Cow::Owned(v.to_string()))
        }
        fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
            Ok(Cow::Owned(v))
        }
        fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
            Ok(Cow::Owned(v.to_string()))
        }
        fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
            Ok(Cow::Owned(v.to_string()))
        }
        fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
            Ok(Cow::Owned(v.to_string()))
        }
        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(Cow::Borrowed(""))
        }
    }
    d.deserialize_any(V)
}

/// `HeapProfiler.SamplingHeapProfileNode` tree, flattened in document order
/// (= preorder) by an iterative parser: no recursion per stack frame while
/// parsing, and no owned recursive tree (or recursive drop) afterwards.
#[derive(Debug, Default)]
pub(crate) struct RawHeapNodes<'a> {
    pub call_frame: Vec<RawCallFrame<'a>>,
    pub self_size: Vec<f64>,
    pub location_id: Vec<Option<i64>>,
    /// Index of the parent node, `u32::MAX` for the head.
    pub parent: Vec<u32>,
}

impl RawHeapNodes<'_> {
    pub fn len(&self) -> usize {
        self.self_size.len()
    }
}

/// Maximum stack depth (frames) accepted in a heap profile tree.
pub(crate) const MAX_TREE_DEPTH: usize = 10_000;

/// Parses a node object (and all its descendants) iteratively.
fn parse_heap_tree<'a>(s: &mut Scanner<'a>) -> Result<RawHeapNodes<'a>, Error> {
    enum Step {
        /// Expecting a node object.
        Node,
        /// Inside the current node's object, after `{` (first) or a value.
        Keys { first: bool },
        /// Inside the current node's `children` array, after a child.
        AfterChild,
    }
    let mut out = RawHeapNodes::default();
    // Open nodes from the head down: (index, has callFrame).
    let mut open: Vec<(u32, bool)> = Vec::new();
    let mut step = Step::Node;
    loop {
        step = match step {
            Step::Node => {
                s.expect(b'{')?;
                if open.len() >= MAX_TREE_DEPTH {
                    return Err(s.error(&format!(
                        "heap profile stacks deeper than {MAX_TREE_DEPTH} frames are not supported"
                    )));
                }
                out.call_frame.push(RawCallFrame::default());
                out.self_size.push(0.0);
                out.location_id.push(None);
                out.parent.push(open.last().map_or(u32::MAX, |o| o.0));
                open.push((out.len() as u32 - 1, false));
                Step::Keys { first: true }
            }
            Step::Keys { first } => {
                if s.eat(b'}') {
                    let (_, has_call_frame) = open.pop().unwrap();
                    if !has_call_frame {
                        return Err(s.error("missing field `callFrame`"));
                    }
                    if open.is_empty() {
                        return Ok(out);
                    }
                    Step::AfterChild
                } else {
                    if !first {
                        s.expect(b',')?;
                    }
                    let key = s.key()?;
                    let (index, has_call_frame) = open.last_mut().unwrap();
                    let i = *index as usize;
                    match key.as_ref() {
                        "children" => {
                            if s.eat(b'[') {
                                if s.eat(b']') {
                                    Step::Keys { first: false }
                                } else {
                                    Step::Node
                                }
                            } else {
                                s.parse::<()>()?; // null
                                Step::Keys { first: false }
                            }
                        }
                        "callFrame" => {
                            out.call_frame[i] = s.parse()?;
                            *has_call_frame = true;
                            Step::Keys { first: false }
                        }
                        "selfSize" => {
                            out.self_size[i] = s.parse::<Option<f64>>()?.unwrap_or(0.0);
                            Step::Keys { first: false }
                        }
                        "locationId" => {
                            out.location_id[i] = s.parse()?;
                            Step::Keys { first: false }
                        }
                        _ => {
                            s.value()?;
                            Step::Keys { first: false }
                        }
                    }
                }
            }
            Step::AfterChild => {
                if s.eat(b',') {
                    Step::Node
                } else {
                    s.expect(b']')?;
                    Step::Keys { first: false }
                }
            }
        };
    }
}
/// `HeapProfiler.SamplingHeapProfileSample`.
#[derive(Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
pub(crate) struct RawHeapSample {
    #[allow(dead_code)]
    #[serde(default)]
    pub size: f64,
    #[allow(dead_code)]
    #[serde(default)]
    pub node_id: i64,
}

/// `HeapProfiler.SamplingHeapProfile`.
#[derive(Debug)]
pub(crate) struct RawHeapProfile<'a> {
    pub head: RawHeapNodes<'a>,
    pub samples: Vec<RawHeapSample>,
    pub vscode: Option<RawVscode<'a>>,
}
/// The `$vscode` annotations added by js-debug.
#[derive(Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
pub(crate) struct RawVscode<'a> {
    #[serde(default)]
    pub root_path: Option<String>,
    #[serde(default, borrow)]
    pub locations: Vec<RawAnnotationLocation<'a>>,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
pub(crate) struct RawAnnotationLocation<'a> {
    #[serde(borrow)]
    pub call_frame: RawCallFrame<'a>,
    #[serde(default)]
    pub locations: Vec<RawSourceLocation>,
}

/// A DAP source location. Line and column are 1-based.
#[derive(Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
pub(crate) struct RawSourceLocation {
    #[serde(default)]
    pub line_number: f64,
    #[serde(default)]
    pub column_number: f64,
    #[serde(default)]
    pub source: RawSource,
}

#[derive(Deserialize, Debug, Default, Clone)]
#[serde(rename_all = "camelCase")]
pub(crate) struct RawSource {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub source_reference: Option<f64>,
}

impl RawVscode<'_> {
    pub(crate) fn into_owned(self) -> RawVscode<'static> {
        RawVscode {
            root_path: self.root_path,
            locations: self
                .locations
                .into_iter()
                .map(|l| RawAnnotationLocation {
                    call_frame: l.call_frame.to_owned_frame(),
                    locations: l.locations,
                })
                .collect(),
        }
    }
}
pub(crate) fn parse_heap_profile(bytes: &[u8]) -> Result<RawHeapProfile<'_>, Error> {
    let mut s = Scanner::new(bytes);
    let (mut head, mut samples, mut vscode) = (None, Vec::new(), None);
    s.expect(b'{')?;
    let mut first = true;
    while !s.eat(b'}') {
        if !first {
            s.expect(b',')?;
        }
        first = false;
        match s.key()?.as_ref() {
            "head" => head = Some(parse_heap_tree(&mut s)?),
            "samples" => samples = s.parse::<Option<Vec<RawHeapSample>>>()?.unwrap_or_default(),
            "$vscode" => vscode = s.parse()?,
            _ => {
                s.value()?;
            }
        }
    }
    s.end()?;
    Ok(RawHeapProfile {
        head: head.ok_or_else(|| Error::Parse("missing field `head`".into()))?,
        samples,
        vscode,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heap_tree_is_flattened_in_preorder() {
        let cf = |n: &str| {
            format!(
                r#"{{"functionName":"{n}","scriptId":"1","url":"","lineNumber":0,"columnNumber":0}}"#
            )
        };
        let json = format!(
            r#"{{"x":[[{{}}]],"head":{{"children":[{{"callFrame":{a},"selfSize":3,"children":[]}},{{"callFrame":{b},"children":[{{"callFrame":{c},"selfSize":1,"extra":{{"y":[1]}}}}]}}],"callFrame":{r},"selfSize":0}},"samples":[{{"size":1,"nodeId":2,"ordinal":1}}]}}"#,
            a = cf("a"),
            b = cf("b"),
            c = cf("c"),
            r = cf("(root)")
        );
        let p = parse_heap_profile(json.as_bytes()).unwrap();
        let names: Vec<&str> = p
            .head
            .call_frame
            .iter()
            .map(|c| c.function_name.as_ref())
            .collect();
        assert_eq!(names, ["(root)", "a", "b", "c"]);
        assert_eq!(p.head.parent, [u32::MAX, 0, 0, 2]);
        assert_eq!(p.head.self_size, [0.0, 3.0, 0.0, 1.0]);
        assert_eq!(p.samples.len(), 1);
        assert!(parse_heap_profile(br#"{"head":{"children":[]}}"#).is_err());
        assert!(parse_heap_profile(br#"{"head":{"callFrame":{},"children":[}"#).is_err());
        assert!(parse_heap_profile(br#"{"samples":[]}"#).is_err());
    }
}
