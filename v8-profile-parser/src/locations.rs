//! The location table: one entry per unique function + position.
//!
//! Locations come from js-debug's `$vscode.locations` annotations when
//! present; otherwise they are derived by deduplicating call frames on
//! (functionName, url, scriptId, lineNumber, columnNumber), as
//! `ensureSourceLocations` does in vscode-js-profile-core.

use serde::Serialize;

use crate::fxhash::FxHashMap;
use crate::parse::{RawCallFrame, RawSourceLocation, RawVscode};
use crate::path::{maybe_file_url_to_path, proper_relative};

/// Mirrors the protocol `Category` enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[repr(u8)]
pub enum Category {
    System = 0,
    User = 1,
    Module = 2,
    Deemphasized = 3,
}

/// Protocol `ISourceLocationLite`. Line and column are 1-based.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceLocation {
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub relative_path: Option<String>,
    pub line_number: i32,
    pub column_number: i32,
}

/// Columnar location table; the index is the `locationId`.
#[derive(Debug, Default, Clone)]
pub struct LocationTable {
    /// Display name; empty names are replaced with `(anonymous)`.
    pub function_name: Vec<String>,
    pub url: Vec<String>,
    pub script_id: Vec<String>,
    /// 0-based, -1 if unknown.
    pub line_number: Vec<i32>,
    /// 0-based, -1 if unknown.
    pub column_number: Vec<i32>,
    pub category: Vec<Category>,
    /// Best source location. `None` when there is no candidate with a
    /// non-empty path (e.g. `(program)`).
    pub src: Vec<Option<SourceLocation>>,
}

impl LocationTable {
    pub fn len(&self) -> usize {
        self.function_name.len()
    }

    pub fn is_empty(&self) -> bool {
        self.function_name.is_empty()
    }

    /// `path` as used by the query language: `relativePath`, else the url.
    pub fn query_path(&self, id: usize) -> &str {
        self.src[id]
            .as_ref()
            .and_then(|s| s.relative_path.as_deref())
            .unwrap_or(&self.url[id])
    }

    /// 1-based line: the source line if known, else `callFrame.lineNumber + 1`.
    pub fn display_line(&self, id: usize) -> i32 {
        match &self.src[id] {
            Some(s) => s.line_number,
            None => self.line_number[id] + 1,
        }
    }

    /// Path of the best source location, if any.
    pub fn src_path(&self, id: usize) -> Option<&str> {
        self.src[id].as_ref().map(|s| s.path.as_str())
    }
}

/// URL prefixes of runtime-internal scripts.
const INTERNAL_URL_PREFIXES: &[&str] = &["node:", "internal/", "chrome-extension:", "extensions::"];

/// Categorizes a location (extends `categorize` from vscode-js-profile-core):
/// - System: synthetic frames (`lineNumber < 0`, or a parenthesized name such
///   as `(program)`/`(idle)`/`(garbage collector)`/`(root)`), native frames
///   (empty url) and runtime internals (`node:`, `internal/`, extensions).
/// - Module: url or source path inside `node_modules`, or no source.
/// - User: everything else.
fn categorize(cf: &RawCallFrame, src: Option<&SourceLocation>) -> Category {
    let name = cf.function_name.as_ref();
    let synthetic_name =
        name.len() > 2 && name.starts_with('(') && name.ends_with(')') && name != "(anonymous)";
    if cf.line_number < 0
        || synthetic_name
        || cf.url.is_empty()
        || INTERNAL_URL_PREFIXES.iter().any(|p| cf.url.starts_with(p))
    {
        Category::System
    } else if cf.url.contains("node_modules") || src.is_none_or(|s| s.path.contains("node_modules"))
    {
        Category::Module
    } else {
        Category::User
    }
}

struct Candidate {
    path: Option<String>,
    name: Option<String>,
    source_reference: f64,
    line_number: i32,
    column_number: i32,
}

impl From<&RawSourceLocation> for Candidate {
    fn from(l: &RawSourceLocation) -> Self {
        Candidate {
            path: l.source.path.clone(),
            name: l.source.name.clone(),
            source_reference: l.source.source_reference.unwrap_or(0.0),
            line_number: l.line_number as i32,
            column_number: l.column_number as i32,
        }
    }
}

/// Port of `getBestLocation` + `addRelativeDiskPath`: with a root path, the
/// first candidate on disk whose relative path is non-empty wins; otherwise
/// the first candidate.
fn best_location(root_path: Option<&str>, candidates: &[Candidate]) -> Option<SourceLocation> {
    let to_lite = |c: &Candidate, relative_path: Option<String>| SourceLocation {
        path: c
            .path
            .clone()
            .or_else(|| c.name.clone())
            .unwrap_or_default(),
        relative_path,
        line_number: c.line_number,
        column_number: c.column_number,
    };
    if let Some(root) = root_path.filter(|r| !r.is_empty()) {
        for c in candidates {
            if let Some(path) = c.path.as_deref().filter(|p| !p.is_empty()) {
                if c.source_reference == 0.0 {
                    let rel = proper_relative(root, path);
                    if !rel.is_empty() {
                        return Some(to_lite(c, Some(rel)));
                    }
                }
            }
        }
    }
    candidates.first().map(|c| to_lite(c, None))
}

type Key<'a> = (&'a str, &'a str, &'a str, i32, i32);

/// Builds the location table while the raw profile (whose strings it
/// borrows for deduplication) is alive.
pub(crate) struct LocationBuilder<'a> {
    table: LocationTable,
    keys: FxHashMap<Key<'a>, u32>,
    root_path: Option<String>,
    /// Number of `$vscode` locations at the start of the table.
    annotated: usize,
}

impl<'a> LocationBuilder<'a> {
    pub fn new(vscode: Option<&'a RawVscode<'a>>) -> Self {
        let mut b = LocationBuilder {
            table: LocationTable::default(),
            keys: FxHashMap::default(),
            root_path: vscode.and_then(|v| v.root_path.clone()),
            annotated: 0,
        };
        if let Some(v) = vscode {
            for loc in &v.locations {
                let candidates: Vec<Candidate> =
                    loc.locations.iter().map(Candidate::from).collect();
                let id = b.push(&loc.call_frame, &candidates);
                b.keys.entry(key(&loc.call_frame)).or_insert(id);
            }
            b.annotated = b.table.len();
        }
        b
    }

    pub fn root_path(&self) -> Option<&str> {
        self.root_path.as_deref()
    }

    /// Resolves the location of a node: its `locationId` if it refers to an
    /// annotated location, else a location deduplicated from its call frame.
    pub fn resolve(&mut self, location_id: Option<i64>, cf: &'a RawCallFrame<'a>) -> u32 {
        if let Some(id) = location_id {
            if id >= 0 && (id as usize) < self.annotated {
                return id as u32;
            }
        }
        if let Some(&id) = self.keys.get(&key(cf)) {
            return id;
        }
        let candidates = [Candidate {
            path: Some(maybe_file_url_to_path(&cf.url)),
            name: None,
            source_reference: 0.0,
            line_number: cf.line_number.saturating_add(1),
            column_number: cf.column_number.saturating_add(1),
        }];
        let id = self.push(cf, &candidates);
        self.keys.insert(key(cf), id);
        id
    }

    fn push(&mut self, cf: &RawCallFrame, candidates: &[Candidate]) -> u32 {
        let src =
            best_location(self.root_path.as_deref(), candidates).filter(|s| !s.path.is_empty());
        let t = &mut self.table;
        let id = t.len() as u32;
        t.category.push(categorize(cf, src.as_ref()));
        t.function_name.push(if cf.function_name.is_empty() {
            "(anonymous)".to_string()
        } else {
            cf.function_name.to_string()
        });
        t.url.push(cf.url.to_string());
        t.script_id.push(cf.script_id.to_string());
        t.line_number.push(cf.line_number);
        t.column_number.push(cf.column_number);
        t.src.push(src);
        id
    }

    pub fn finish(self) -> LocationTable {
        self.table
    }
}

fn key<'a>(cf: &'a RawCallFrame<'a>) -> Key<'a> {
    (
        &cf.function_name,
        &cf.url,
        &cf.script_id,
        cf.line_number,
        cf.column_number,
    )
}
