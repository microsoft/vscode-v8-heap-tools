//! Query AST shared by all models. Mirrors `QueryExpr` in the TS protocol
//! (vscode-js-profile-core/src/model/protocol.ts). The webview parses the
//! user's query into this AST; models evaluate it against their own items
//! by implementing [`QueryTarget`].

use std::borrow::Cow;

use regex_lite::{Regex, RegexBuilder};
use serde::Deserialize;

#[derive(Deserialize, Debug, Clone)]
#[serde(untagged)]
pub enum QueryValue {
    Number(f64),
    String(String),
}

#[derive(Deserialize, Debug, Clone)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum QueryExpr {
    Text {
        value: String,
        regex: bool,
        #[serde(rename = "caseSensitive")]
        case_sensitive: bool,
    },
    Compare {
        property: String,
        op: String,
        value: QueryValue,
        #[serde(rename = "caseSensitive")]
        case_sensitive: bool,
    },
    And {
        exprs: Vec<QueryExpr>,
    },
    Or {
        exprs: Vec<QueryExpr>,
    },
    Not {
        expr: Box<QueryExpr>,
    },
}

/// Something a query can be evaluated against.
pub trait QueryTarget {
    /// Calls `f` with each string that free-text search applies to. Should
    /// stop and return true as soon as `f` returns true.
    fn any_text(&self, f: &mut dyn FnMut(&str) -> bool) -> bool;
    fn string_prop(&self, name: &str) -> Option<Cow<'_, str>>;
    fn number_prop(&self, name: &str) -> Option<f64>;
}

#[derive(Debug, Clone, Copy)]
enum Op {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Match,
}

enum StrMatcher {
    /// Lowercased needle when case-insensitive.
    Contains {
        needle: String,
        case_sensitive: bool,
    },
    Regex(Regex),
}

impl StrMatcher {
    fn new(value: &str, regex: bool, case_sensitive: bool) -> Result<Self, String> {
        if regex {
            RegexBuilder::new(value)
                .case_insensitive(!case_sensitive)
                .build()
                .map(StrMatcher::Regex)
                .map_err(|e| e.to_string())
        } else {
            Ok(StrMatcher::Contains {
                needle: if case_sensitive {
                    value.to_string()
                } else {
                    value.to_lowercase()
                },
                case_sensitive,
            })
        }
    }

    fn is_match(&self, haystack: &str) -> bool {
        match self {
            StrMatcher::Regex(r) => r.is_match(haystack),
            StrMatcher::Contains {
                needle,
                case_sensitive: true,
            } => haystack.contains(needle.as_str()),
            StrMatcher::Contains { needle, .. } => {
                if haystack.is_ascii() && needle.is_ascii() {
                    contains_ascii_ci(haystack.as_bytes(), needle.as_bytes())
                } else {
                    haystack.to_lowercase().contains(needle.as_str())
                }
            }
        }
    }
}

fn contains_ascii_ci(haystack: &[u8], needle_lower: &[u8]) -> bool {
    if needle_lower.is_empty() {
        return true;
    }
    haystack.windows(needle_lower.len()).any(|w| {
        w.iter()
            .zip(needle_lower)
            .all(|(a, b)| a.to_ascii_lowercase() == *b)
    })
}

enum Compiled {
    Text(StrMatcher),
    CompareNum {
        property: String,
        op: Op,
        value: f64,
    },
    CompareStr {
        property: String,
        op: Op,
        value: String,
        case_sensitive: bool,
        matcher: Option<StrMatcher>,
    },
    And(Vec<Compiled>),
    Or(Vec<Compiled>),
    Not(Box<Compiled>),
}

/// Maximum nesting of `and`/`or`/`not` expressions.
pub const MAX_QUERY_DEPTH: usize = 64;

/// Checks the nesting depth of a JS `QueryExpr` iteratively, before it is
/// deserialized (deserialization recurses once per level).
pub fn check_js_query_depth(value: &wasm_bindgen::JsValue) -> Result<(), String> {
    let mut stack = vec![(value.clone(), 1usize)];
    while let Some((v, depth)) = stack.pop() {
        if !v.is_object() {
            continue;
        }
        if depth > MAX_QUERY_DEPTH {
            return Err(format!(
                "query is nested more than {MAX_QUERY_DEPTH} levels deep"
            ));
        }
        let get = |k: &str| {
            js_sys::Reflect::get(&v, &k.into()).unwrap_or(wasm_bindgen::JsValue::UNDEFINED)
        };
        stack.push((get("expr"), depth + 1));
        let exprs = get("exprs");
        if js_sys::Array::is_array(&exprs) {
            stack.extend(js_sys::Array::from(&exprs).iter().map(|e| (e, depth + 1)));
        }
    }
    Ok(())
}

/// A compiled, ready-to-evaluate query.
pub struct Query(Compiled);

impl Query {
    /// Compiles the query. Fails for expressions nested deeper than
    /// [`MAX_QUERY_DEPTH`], which keeps compilation and evaluation recursion
    /// bounded.
    pub fn compile(expr: &QueryExpr) -> Result<Query, String> {
        compile(expr, 1).map(Query)
    }

    pub fn matches(&self, target: &dyn QueryTarget) -> bool {
        eval(&self.0, target)
    }
}

fn parse_op(op: &str) -> Result<Op, String> {
    Ok(match op {
        "=" | "==" => Op::Eq,
        "!=" => Op::Ne,
        "<" => Op::Lt,
        "<=" => Op::Le,
        ">" => Op::Gt,
        ">=" => Op::Ge,
        "~" | "~=" => Op::Match,
        _ => return Err(format!("unknown operator {op}")),
    })
}

fn compile(expr: &QueryExpr, depth: usize) -> Result<Compiled, String> {
    if depth > MAX_QUERY_DEPTH {
        return Err(format!(
            "query is nested more than {MAX_QUERY_DEPTH} levels deep"
        ));
    }
    let sub = |e: &QueryExpr| compile(e, depth + 1);
    Ok(match expr {
        QueryExpr::Text {
            value,
            regex,
            case_sensitive,
        } => Compiled::Text(StrMatcher::new(value, *regex, *case_sensitive)?),
        QueryExpr::Compare {
            property,
            op,
            value,
            case_sensitive,
        } => {
            let op = parse_op(op)?;
            match value {
                QueryValue::Number(n) if !matches!(op, Op::Match) => Compiled::CompareNum {
                    property: property.clone(),
                    op,
                    value: *n,
                },
                QueryValue::Number(n) => Compiled::CompareStr {
                    property: property.clone(),
                    op,
                    value: n.to_string(),
                    case_sensitive: *case_sensitive,
                    matcher: Some(StrMatcher::new(&n.to_string(), true, *case_sensitive)?),
                },
                QueryValue::String(s) => Compiled::CompareStr {
                    property: property.clone(),
                    op,
                    value: if *case_sensitive {
                        s.clone()
                    } else {
                        s.to_lowercase()
                    },
                    case_sensitive: *case_sensitive,
                    matcher: if matches!(op, Op::Match) {
                        Some(StrMatcher::new(s, true, *case_sensitive)?)
                    } else {
                        None
                    },
                },
            }
        }
        QueryExpr::And { exprs } => Compiled::And(exprs.iter().map(sub).collect::<Result<_, _>>()?),
        QueryExpr::Or { exprs } => Compiled::Or(exprs.iter().map(sub).collect::<Result<_, _>>()?),
        QueryExpr::Not { expr } => Compiled::Not(Box::new(sub(expr)?)),
    })
}

fn cmp<T: PartialOrd>(op: Op, a: T, b: T) -> bool {
    match op {
        Op::Eq => a == b,
        Op::Ne => a != b,
        Op::Lt => a < b,
        Op::Le => a <= b,
        Op::Gt => a > b,
        Op::Ge => a >= b,
        Op::Match => false,
    }
}

fn eval(c: &Compiled, t: &dyn QueryTarget) -> bool {
    match c {
        Compiled::Text(m) => t.any_text(&mut |s| m.is_match(s)),
        Compiled::CompareNum {
            property,
            op,
            value,
        } => match t.number_prop(property) {
            Some(n) => cmp(*op, n, *value),
            None => false,
        },
        Compiled::CompareStr {
            property,
            op,
            value,
            case_sensitive,
            matcher,
        } => {
            let Some(s) = t.string_prop(property) else {
                // allow string comparisons against numeric props, e.g. `line = "12"`
                return match (t.number_prop(property), value.parse::<f64>()) {
                    (Some(n), Ok(v)) => cmp(*op, n, v),
                    _ => false,
                };
            };
            if let Some(m) = matcher {
                return m.is_match(&s);
            }
            if *case_sensitive {
                cmp(*op, s.as_ref(), value.as_str())
            } else {
                cmp(*op, s.to_lowercase().as_str(), value.as_str())
            }
        }
        Compiled::And(v) => v.iter().all(|c| eval(c, t)),
        Compiled::Or(v) => v.iter().any(|c| eval(c, t)),
        Compiled::Not(c) => !eval(c, t),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct T {
        name: &'static str,
        n: f64,
    }

    impl QueryTarget for T {
        fn any_text(&self, f: &mut dyn FnMut(&str) -> bool) -> bool {
            f(self.name)
        }
        fn string_prop(&self, name: &str) -> Option<Cow<'_, str>> {
            (name == "name").then_some(Cow::Borrowed(self.name))
        }
        fn number_prop(&self, name: &str) -> Option<f64> {
            (name == "n").then_some(self.n)
        }
    }

    fn q(json: &str) -> Query {
        Query::compile(&serde_json::from_str::<QueryExpr>(json).unwrap()).unwrap()
    }

    #[test]
    fn text_ci() {
        let t = T {
            name: "FooBar",
            n: 3.0,
        };
        assert!(
            q(r#"{"type":"text","value":"oba","regex":false,"caseSensitive":false}"#).matches(&t)
        );
        assert!(
            !q(r#"{"type":"text","value":"oba","regex":false,"caseSensitive":true}"#).matches(&t)
        );
        assert!(
            q(r#"{"type":"text","value":"^Foo","regex":true,"caseSensitive":true}"#).matches(&t)
        );
    }

    #[test]
    fn nesting_is_capped() {
        let nested = |depth: usize| {
            let leaf = r#"{"type":"text","value":"x","regex":false,"caseSensitive":false}"#;
            let mut s = leaf.to_string();
            for _ in 1..depth {
                s = format!(r#"{{"type":"not","expr":{s}}}"#);
            }
            serde_json::from_str::<QueryExpr>(&s).unwrap()
        };
        assert!(Query::compile(&nested(MAX_QUERY_DEPTH)).is_ok());
        assert!(Query::compile(&nested(MAX_QUERY_DEPTH + 1)).is_err());
    }

    #[test]
    fn compare_and_logic() {
        let t = T {
            name: "FooBar",
            n: 3.0,
        };
        assert!(q(r#"{"type":"and","exprs":[{"type":"compare","property":"n","op":">","value":2,"caseSensitive":false},{"type":"not","expr":{"type":"compare","property":"name","op":"=","value":"x","caseSensitive":false}}]}"#).matches(&t));
        assert!(q(r#"{"type":"compare","property":"name","op":"=","value":"foobar","caseSensitive":false}"#).matches(&t));
        assert!(!q(
            r#"{"type":"compare","property":"missing","op":"=","value":1,"caseSensitive":false}"#
        )
        .matches(&t));
    }
}
