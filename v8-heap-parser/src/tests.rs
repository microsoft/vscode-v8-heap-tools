use std::{fs, io::Read, path::Path};

use serde::Deserialize;

use crate::*;

fn fixture(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("fixtures")
        .join(name)
}

/// Reads a fixture, falling back to its gzipped copy (large fixtures are stored as .gz).
fn read_fixture(path: impl AsRef<Path>) -> std::io::Result<Vec<u8>> {
    let path = path.as_ref();
    if path.exists() {
        return fs::read(path);
    }
    let mut gz = path.as_os_str().to_owned();
    gz.push(".gz");
    let mut out = Vec::new();
    flate2::read::GzDecoder::new(fs::File::open(gz)?).read_to_end(&mut out)?;
    Ok(out)
}

fn parse_chunked(bytes: &[u8], mut next_len: impl FnMut() -> usize) -> Result<HeapSnapshot> {
    let mut p = SnapshotParser::new();
    let mut rest = bytes;
    while !rest.is_empty() {
        let n = next_len().clamp(1, rest.len());
        p.write(&rest[..n])?;
        rest = &rest[n..];
    }
    p.finish()
}

/// Small deterministic PRNG (xorshift) for chunk sizes.
fn rng(seed: u64) -> impl FnMut() -> usize {
    let mut x = seed;
    move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % 4096) as usize + 1
    }
}

#[derive(Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
struct Reference {
    node_count: usize,
    edge_count: usize,
    root_index: u32,
    total_size: u64,
    detached_count: usize,
    class_groups: Vec<RefGroup>,
    nodes: Vec<RefNode>,
}

#[derive(Deserialize, Debug, PartialEq, Eq, Clone, PartialOrd, Ord)]
#[serde(rename_all = "camelCase")]
struct RefGroup {
    name: String,
    count: u32,
    self_size: u64,
    retained_size: u64,
    distance: i32,
}

#[derive(Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
struct RefNode {
    ordinal: u32,
    id: u32,
    name: String,
    class_name: String,
    #[serde(rename = "type")]
    typ: String,
    self_size: u64,
    retained_size: u64,
    distance: i32,
    dominator_id: u32,
    detached: bool,
    edge_count: usize,
    edges: Vec<RefEdge>,
    retainer_count: usize,
}

#[derive(Deserialize, Debug, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
struct RefEdge {
    name: String,
    #[serde(rename = "type")]
    typ: String,
    to_id: u32,
}

/// Compares the snapshot with numbers produced by DevTools itself (see
/// fixtures/devtools-reference.mjs).
fn assert_devtools_parity(snapshot_file: &Path, reference_file: &Path) {
    let reference: Reference =
        serde_json::from_slice(&read_fixture(reference_file).unwrap()).unwrap();
    let s = parse_slice(&read_fixture(snapshot_file).unwrap()).unwrap();

    assert_eq!(s.node_count(), reference.node_count);
    assert_eq!(s.edge_count(), reference.edge_count);
    assert_eq!(s.root_index(), reference.root_index);
    assert_eq!(s.total_size(), reference.total_size);
    assert_eq!(s.detached_count(), reference.detached_count);

    let mut ours: Vec<RefGroup> = s
        .aggregates()
        .groups()
        .iter()
        .map(|g| RefGroup {
            name: s.class_key_name(g.key).to_string(),
            count: g.count,
            self_size: g.self_size,
            retained_size: g.retained_size,
            distance: g.distance,
        })
        .collect();
    let mut theirs = reference.class_groups.clone();
    ours.sort();
    theirs.sort();
    for (a, b) in ours.iter().zip(&theirs) {
        assert_eq!(a, b);
    }
    assert_eq!(ours.len(), theirs.len(), "number of class groups");

    for r in &reference.nodes {
        let i = r.ordinal;
        let ctx = format!("node {i} (@{})", r.id);
        assert_eq!(s.node_id(i), r.id, "{ctx}");
        assert_eq!(s.node_name(i), r.name, "{ctx}");
        assert_eq!(s.class_name(i), r.class_name, "{ctx}");
        assert_eq!(s.node_type_name(i), r.typ, "{ctx}");
        assert_eq!(s.self_size(i), r.self_size, "{ctx}");
        assert_eq!(s.retained_size(i), r.retained_size, "{ctx}");
        assert_eq!(s.distance(i), r.distance, "{ctx}");
        assert_eq!(s.node_id(s.dominator(i)), r.dominator_id, "{ctx}");
        assert_eq!(s.is_detached(i), r.detached, "{ctx}");
        let edges: Vec<u32> = s.visible_edges(i).collect();
        assert_eq!(edges.len(), r.edge_count, "{ctx}");
        for (&e, re) in edges.iter().zip(&r.edges) {
            assert_eq!(
                RefEdge {
                    name: s.edge_name(e).into_owned(),
                    typ: s.edge_type_name(e).to_string(),
                    to_id: s.node_id(s.edge_target(e)),
                },
                *re,
                "{ctx}"
            );
        }
        // DevTools' retainingEdgesFilter (which also hides weak edges and the root).
        let devtools_retainers = s
            .visible_retainers(i)
            .filter(|&r| {
                s.edge_type(s.retainer_edge(r)) != EdgeType::Weak
                    && s.retainer_node(r) != s.root_index()
            })
            .count();
        assert_eq!(devtools_retainers, r.retainer_count, "{ctx}");
    }
}

#[test]
fn devtools_parity_dom_fixture() {
    assert_devtools_parity(
        &fixture("dom-detached.heapsnapshot"),
        &fixture("dom-detached.devtools.json"),
    );
}

#[test]
fn devtools_parity_issue183() {
    assert_devtools_parity(
        &fixture("issue183-crash.heapsnapshot"),
        &fixture("issue183-crash.devtools.json"),
    );
}

#[test]
fn devtools_parity_basic() {
    assert_devtools_parity(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("test/basic.heapsnapshot"),
        &fixture("basic.devtools.json"),
    );
}

/// Runs only when the (gitignored) medium fixture and its reference exist:
/// `node fixtures/generate.mjs` and
/// `node fixtures/devtools-reference.mjs fixtures/medium.heapsnapshot target/devtools/medium.devtools.json`.
#[test]
fn devtools_parity_medium_if_present() {
    let snap = fixture("medium.heapsnapshot");
    let reference =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/devtools/medium.devtools.json");
    if snap.exists() && reference.exists() {
        assert_devtools_parity(&snap, &reference);
    }
}

#[test]
fn issue183_fixture_loads() {
    let s = parse_slice(&read_fixture(fixture("issue183-crash.heapsnapshot")).unwrap()).unwrap();
    assert_eq!(s.node_count(), 17716);
    assert!(s.total_size() > 0);
    assert!(!s.aggregates().groups().is_empty());
}

#[test]
fn chunk_boundaries_do_not_matter() {
    let summary = |s: &HeapSnapshot| {
        (0..s.node_count() as u32)
            .map(|i| {
                (
                    s.node_id(i),
                    s.node_name(i).into_owned(),
                    s.retained_size(i),
                    s.distance(i),
                )
            })
            .collect::<Vec<_>>()
    };

    let bytes = read_fixture(fixture("dom-detached.heapsnapshot")).unwrap();
    let expected = summary(&parse_slice(&bytes).unwrap());
    assert_eq!(summary(&parse_chunked(&bytes, || 1).unwrap()), expected);
    for seed in 1..20 {
        let mut r = rng(seed);
        let small = move || r() % 17 + 1;
        assert_eq!(summary(&parse_chunked(&bytes, small).unwrap()), expected);
    }

    let bytes = read_fixture(fixture("issue183-crash.heapsnapshot")).unwrap();
    let expected = summary(&parse_slice(&bytes).unwrap());
    for seed in 1..4 {
        assert_eq!(
            summary(&parse_chunked(&bytes, rng(seed)).unwrap()),
            expected
        );
    }
}

fn mini(strings: &str) -> String {
    format!(
        r#"{{"snapshot":{{"meta":{{"node_fields":["type","name","id","self_size","edge_count"],
        "node_types":[["hidden","array","string","object","code","closure","regexp","number","native","synthetic"]],
        "edge_fields":["type","name_or_index","to_node"],
        "edge_types":[["context","element","property","internal","hidden","shortcut","weak"]]}},
        "node_count":2,"edge_count":1}},
        "nodes":[9,0,1,0,1, 3,1,3,10,0],
        "edges":[2,2,5],
        "unknown":{{"deep":[[{{"x":"\"]}}"}}]],"n":-1.5e3,"t":true}},
        "strings":{strings}}}"#
    )
}

#[test]
fn strings_with_escapes_and_unknown_fields() {
    let json = mini(r#"["", "Obj\u00e9ct \ud83d\ude00 \"q\" \\ \n", "pr\/op"]"#);
    for chunk in [1, 2, 3, 7, json.len()] {
        let s = parse_chunked(json.as_bytes(), || chunk).unwrap();
        assert_eq!(s.raw_name(1), "Objéct 😀 \"q\" \\ \n");
        assert_eq!(s.edge_name(0), "pr/op");
        assert_eq!(s.retained_size(0), 10);
    }
}

#[test]
fn garbage_and_truncated_input_error() {
    let good = mini(r#"["", "a", "b"]"#);
    assert!(parse_slice(good.as_bytes()).is_ok());

    // Every truncation is an error, never a panic.
    for cut in 0..good.len() {
        assert!(
            parse_slice(&good.as_bytes()[..cut]).is_err(),
            "truncated at {cut}"
        );
    }

    let file = read_fixture(fixture("issue183-crash.heapsnapshot")).unwrap();
    for cut in [0, 1, 100, 1000, file.len() / 2, file.len() - 2] {
        assert!(parse_slice(&file[..cut]).is_err());
    }

    let bad_inputs = [
        "[]".to_string(),
        "garbage".to_string(),
        "{}".to_string(),
        // to_node out of range
        good.replace(r#""edges":[2,2,5]"#, r#""edges":[2,2,500]"#),
        // to_node not a multiple of the node field count
        good.replace(r#""edges":[2,2,5]"#, r#""edges":[2,2,4]"#),
        // edge count mismatch
        good.replace(r#""edges":[2,2,5]"#, r#""edges":[]"#),
        // partial node row
        good.replace("3,1,3,10,0]", "3,1,3,10]"),
        // name out of range
        good.replace("3,1,3,10,0]", "3,99,3,10,0]"),
        // edge name out of range
        good.replace(r#""edges":[2,2,5]"#, r#""edges":[2,99,5]"#),
        // negative, fractional and huge values
        good.replace("3,1,3,10,0]", "3,1,3,-10,0]"),
        good.replace("3,1,3,10,0]", "3,1,3,1.5,0]"),
        good.replace("3,1,3,10,0]", "3,1,3,99999999999999999999999,0]"),
        // root_index out of range
        good.replace(r#""node_count":2"#, r#""root_index":50,"node_count":2"#),
        // nodes before metadata
        r#"{"nodes":[1],"snapshot":{}}"#.to_string(),
        // missing required fields
        good.replace(r#""id","#, r#""idx","#),
        good.replace(r#""strings":"#, r#""strings2":"#),
        // wrong container types
        good.replace(r#""nodes":["#, r#""nodes":{"a":["#)
            .replace("3,1,3,10,0]", "3,1,3,10,0]}"),
        good.replace(r#""edges":[2,2,5]"#, r#""edges":[2,[2],5]"#),
        format!("{good} trailing"),
    ];
    for bad in &bad_inputs {
        for chunk in [1, 5, bad.len().max(1)] {
            assert!(parse_chunked(bad.as_bytes(), || chunk).is_err(), "{bad}");
        }
    }

    // A parser that failed keeps failing.
    let mut p = SnapshotParser::new();
    assert!(p.write(b"{]").is_err());
    assert!(p.write(b"}").is_err());
    assert!(p.finish().is_err());
}

#[test]
fn random_garbage_never_panics() {
    let base = read_fixture(fixture("dom-detached.heapsnapshot")).unwrap();
    let mut r = rng(42);
    for _ in 0..500 {
        let mut b = base.clone();
        for _ in 0..(r() % 8 + 1) {
            let pos = (r() * 7919) % b.len();
            b[pos] = b"0123456789,[]{}\":-ae"[r() % 20];
        }
        let _ = parse_slice(&b);
    }
}

#[test]
fn root_in_the_middle() {
    // The root is the second node; DevTools (and the old parser) required
    // it to be first or last.
    let json = r#"{"snapshot":{"meta":{"node_fields":["type","name","id","self_size","edge_count"],
        "node_types":[["hidden","array","string","object","code","closure","regexp","number","native","synthetic"]],
        "edge_fields":["type","name_or_index","to_node"],
        "edge_types":[["context","element","property","internal","hidden","shortcut","weak"]]},
        "root_index":5},
        "nodes":[3,1,3,10,1, 9,0,1,0,1, 3,1,5,7,0],
        "edges":[2,2,10, 2,2,0],
        "strings":["", "A", "p"]}"#;
    let s = parse_slice(json.as_bytes()).unwrap();
    assert_eq!(s.root_index(), 1);
    assert_eq!(s.retained_size(1), 17);
    assert_eq!(s.retained_size(0), 17);
    assert_eq!(s.dominator(2), 0);
    assert_eq!(s.dominated(1), &[0]);
}

#[test]
fn find_by_id_sorted_and_unsorted() {
    // Ids are normally increasing, except for a short tail of nodes that V8
    // appends at the end.
    let s = parse_slice(&read_fixture(fixture("issue183-crash.heapsnapshot")).unwrap()).unwrap();
    assert_eq!(s.sorted_id_prefix_for_test(), 17627);
    for i in (0..s.node_count() as u32).step_by(7) {
        assert_eq!(s.find_by_id(u64::from(s.node_id(i))), Some(i));
    }
    let max = (0..s.node_count() as u32)
        .map(|i| s.node_id(i))
        .max()
        .unwrap();
    assert_eq!(s.find_by_id(u64::from(max) + 1), None);
    assert_eq!(s.find_by_id(u64::MAX), None);

    // Unsorted and duplicated ids; the first node with a given id wins.
    let json = r#"{"snapshot":{"meta":{"node_fields":["type","name","id","self_size","edge_count"],
        "node_types":[["hidden","array","string","object","code","closure","regexp","number","native","synthetic"]],
        "edge_fields":["type","name_or_index","to_node"],
        "edge_types":[["context","element","property","internal","hidden","shortcut","weak"]]}},
        "nodes":[9,0,9,0,0, 3,1,5,7,0, 3,1,7,7,0, 3,1,5,7,0],
        "edges":[],
        "strings":["", "A"]}"#;
    let s = parse_slice(json.as_bytes()).unwrap();
    assert_eq!(s.sorted_id_prefix_for_test(), 1);
    assert_eq!(s.find_by_id(9), Some(0));
    assert_eq!(s.find_by_id(7), Some(2));
    assert_eq!(s.find_by_id(5), Some(1));
    assert_eq!(s.find_by_id(1), None);
}

#[test]
fn detached_dom_classification() {
    let s = parse_slice(&read_fixture(fixture("dom-detached.heapsnapshot")).unwrap()).unwrap();
    let by_id = |id| s.find_by_id(id).unwrap();
    // Explicitly detached, and the native child it propagates to.
    assert_eq!(s.node_name(by_id(13)), "Detached <div id=\"leak\">");
    assert_eq!(s.class_name(by_id(13)), "Detached <div>");
    assert!(s.is_detached(by_id(13)));
    assert_eq!(s.class_name(by_id(17)), "Detached <span>");
    assert!(s.is_detached(by_id(17)));
    // Not propagated through weak/hidden edges or through JS objects.
    for id in [19, 21, 25] {
        assert!(!s.is_detached(by_id(id)));
        assert!(!s.class_name(by_id(id)).starts_with("Detached"));
    }
    // Attached wins over detached.
    assert_eq!(s.detachedness(by_id(27)), DOM_ATTACHED);
    assert_eq!(s.class_name(by_id(27)), "<b>");
    assert_eq!(s.detached_count(), 2);
}

#[test]
fn legacy_detached_names() {
    // Without a detachedness field, native nodes named "Detached ..." are detached.
    let json = r#"{"snapshot":{"meta":{"node_fields":["type","name","id","self_size","edge_count"],
        "node_types":[["hidden","array","string","object","code","closure","regexp","number","native","synthetic"]],
        "edge_fields":["type","name_or_index","to_node"],
        "edge_types":[["context","element","property","internal","hidden","shortcut","weak"]]}},
        "nodes":[9,0,1,0,2, 8,1,3,10,0, 8,2,5,10,0],
        "edges":[2,3,5, 2,3,10],
        "strings":["", "Detached HTMLDivElement", "HTMLDivElement", "p"]}"#;
    let s = parse_slice(json.as_bytes()).unwrap();
    assert!(s.is_detached(1));
    assert!(!s.is_detached(2));
    assert_eq!(s.class_name(1), "Detached HTMLDivElement");
    assert_eq!(s.detached_count(), 1);
}

#[test]
fn paging_and_sorting() {
    let s = parse_slice(&read_fixture(fixture("issue183-crash.heapsnapshot")).unwrap()).unwrap();
    let aggs = s.aggregates();
    let mut pager = Pager::new();
    for sort in [
        SortBy::SelfSize,
        SortBy::RetainedSize,
        SortBy::Name,
        SortBy::Count,
        SortBy::Distance,
    ] {
        let all = pager.class_groups(&s, aggs, sort, 0, usize::MAX);
        assert_eq!(all.total, aggs.groups().len());
        let paged: Vec<u32> = (0..all.total)
            .step_by(7)
            .flat_map(|o| pager.class_groups(&s, aggs, sort, o, 7).items)
            .collect();
        assert_eq!(paged, all.items);
    }
    let top = pager
        .class_groups(&s, aggs, SortBy::RetainedSize, 0, 1)
        .items[0];
    let g = &aggs.groups()[top as usize];
    assert!(aggs
        .groups()
        .iter()
        .all(|o| o.retained_size <= g.retained_size));

    // Members: partial selection (first page) agrees with the full sort.
    let biggest = aggs.groups().iter().max_by_key(|g| g.count).unwrap();
    for sort in [
        SortBy::SelfSize,
        SortBy::RetainedSize,
        SortBy::Name,
        SortBy::Distance,
    ] {
        let mut fresh = Pager::new();
        let first = fresh
            .class_members(&s, aggs, biggest.key, sort, 0, 50)
            .unwrap();
        let all = fresh
            .class_members(&s, aggs, biggest.key, sort, 0, usize::MAX)
            .unwrap();
        assert_eq!(first.total, biggest.count as usize);
        assert_eq!(&all.items[..50], &first.items[..]);
        let deep = fresh
            .class_members(&s, aggs, biggest.key, sort, 100, 25)
            .unwrap();
        assert_eq!(&all.items[100..125], &deep.items[..]);
    }
    assert!(pager
        .class_members(&s, aggs, u32::MAX, SortBy::Name, 0, 1)
        .is_none());

    let root = s.root_index();
    let children = pager.children(&s, root, SortBy::RetainedSize, 0, 100);
    assert_eq!(children.total, s.edges_len(root) as usize);
    let sizes: Vec<u64> = children
        .items
        .iter()
        .map(|&e| s.retained_size(s.edge_target(e)))
        .collect();
    assert!(sizes.windows(2).all(|w| w[0] >= w[1]));
}

#[test]
fn filtered_aggregates() {
    let s = parse_slice(&read_fixture(fixture("dom-detached.heapsnapshot")).unwrap()).unwrap();
    let aggs = s.aggregate(|i| s.class_name(i) == "Foo");
    assert_eq!(aggs.groups().len(), 3);
    assert_eq!(aggs.node_count(), 3);
    let total: u64 = aggs.groups().iter().map(|g| g.retained_size).sum();
    assert_eq!(total, 64 + 16 + 16);

    // Nested same-class objects are not double counted.
    let aggs = s.aggregate(|i| s.node_type(i) == NodeType::String);
    let strings = aggs
        .groups()
        .iter()
        .find(|g| s.class_key_name(g.key) == "(string)")
        .unwrap();
    assert_eq!((strings.count, strings.retained_size), (2, 40));
}

#[test]
fn edge_display_names() {
    let s = parse_slice(&read_fixture(fixture("dom-detached.heapsnapshot")).unwrap()).unwrap();
    let names: Vec<String> = s
        .edges(s.root_index())
        .map(|e| s.edge_display_name(e).into_owned())
        .collect();
    assert_eq!(names, ["1", "[1]", "[2]"]);
    let div = s.find_by_id(13).unwrap();
    let names: Vec<String> = s
        .edges(div)
        .map(|e| s.edge_display_name(e).into_owned())
        .collect();
    assert_eq!(names, ["child", "w", "1", "self", "b"]);
}

#[test]
fn retainer_graph_bfs() {
    let s = parse_slice(&read_fixture(fixture("dom-detached.heapsnapshot")).unwrap()).unwrap();
    let span = s.find_by_id(17).unwrap();
    let g = retainer_graph(&s, span, 10, 100);
    let ids: Vec<(u32, u32)> = g
        .iter()
        .map(|st| (s.node_id(st.node), s.node_id(st.retains)))
        .collect();
    // span <- div(leak) <- Holder <- Window <- {a, b} (via __proto__); the
    // root is never included.
    assert_eq!(ids, [(17, 17), (13, 17), (9, 13), (3, 9), (35, 3)]);
    assert_eq!(retainer_graph(&s, span, 1, 100).len(), 2);
    assert_eq!(retainer_graph(&s, span, 10, 2).len(), 2);
    // Weak retainers are not essential.
    assert_eq!(
        retainer_graph(&s, s.find_by_id(19).unwrap(), 10, 100).len(),
        1
    );
}

#[test]
fn timings_and_names() {
    let s = parse_slice(&read_fixture(fixture("dom-detached.heapsnapshot")).unwrap()).unwrap();
    let names: Vec<&str> = s.timings().iter().map(|t| t.0).collect();
    assert!(names.contains(&"parse"));
    assert!(names.contains(&"dominators and retained sizes"));
    assert!(s.memory_usage() > 0);
    assert_eq!(s.node_name(s.find_by_id(31).unwrap()), "hello world");
    assert_eq!(s.node_name(s.find_by_id(35).unwrap()), "{a, b}");
}

#[test]
fn declared_counts_do_not_reserve_memory() {
    // A tiny file claiming 230M nodes and 1G edges must not reserve memory
    // for them: on wasm that memory is never returned (crashing later loads).
    let json = mini(r#"["", "a", "b"]"#).replace(
        r#""node_count":2,"edge_count":1"#,
        r#""node_count":230000000,"edge_count":1000000000"#,
    );
    let (head, tail) = json.split_at(json.find("3,1,3,10,0]").unwrap());
    let mut p = SnapshotParser::new();
    p.write(head.as_bytes()).unwrap();
    assert!(
        p.reserved_column_bytes() < 1 << 20,
        "{}",
        p.reserved_column_bytes()
    );
    p.write(tail.as_bytes()).unwrap();
    assert!(p.reserved_column_bytes() < 1 << 20);
    let s = p.finish().unwrap();
    assert_eq!(s.node_count(), 2);
    assert!(s.memory_usage() < 1 << 20);

    // Growth stays geometric when the declared counts are too small.
    let bytes = read_fixture(fixture("issue183-crash.heapsnapshot")).unwrap();
    let text = String::from_utf8(bytes).unwrap();
    let lying = text.replacen(r#""node_count":17716"#, r#""node_count":3"#, 1);
    assert_ne!(lying, text);
    assert_eq!(parse_slice(lying.as_bytes()).unwrap().node_count(), 17716);
}

#[test]
fn deeply_nested_header_is_an_error() {
    let deep = format!("{}{}", "[".repeat(3000), "]".repeat(3000));
    let json = mini(r#"["", "a", "b"]"#).replace(
        r#""edge_fields":"#,
        &format!(r#""extra":{deep},"edge_fields":"#),
    );
    // Run on a small stack to catch any recursion over the nesting.
    let r = std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(move || parse_slice(json.as_bytes()).map(|_| ()))
        .unwrap()
        .join()
        .unwrap();
    assert!(matches!(r, Err(Error::Invalid(m)) if m.contains("nested too deeply")));

    // Deep nesting outside the header is skipped iteratively.
    let json = mini(r#"["", "a", "b"]"#)
        .replace(r#""unknown":"#, &format!(r#""unknown2":{deep},"unknown":"#));
    let r = std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(move || parse_slice(json.as_bytes()).map(|s| s.node_count()))
        .unwrap()
        .join()
        .unwrap();
    assert_eq!(r, Ok(2));
}

#[test]
fn retainers_include_root_and_weak_edges() {
    let s = parse_slice(&read_fixture(fixture("dom-detached.heapsnapshot")).unwrap()).unwrap();
    let mut pager = Pager::new();
    // Window is retained by the root's shortcut edge, which establishes its distance.
    let window = s.find_by_id(3).unwrap();
    let page = pager.retainers(&s, window, SortBy::Distance, 0, 10);
    let retainers: Vec<u32> = page
        .items
        .iter()
        .map(|&r| s.node_id(s.retainer_node(r)))
        .collect();
    assert_eq!(page.total, 3);
    assert!(retainers.contains(&1), "{retainers:?}");
    // A node retained only weakly still lists its weak retainer.
    let weak = s.find_by_id(19).unwrap();
    let page = pager.retainers(&s, weak, SortBy::RetainedSize, 0, 10);
    assert_eq!(page.total, 1);
    assert_eq!(s.edge_type(s.retainer_edge(page.items[0])), EdgeType::Weak);

    // Every node at distance 1 lists the root among its retainers, and weak
    // retainers sort after strong ones.
    let s = parse_slice(&read_fixture(fixture("issue183-crash.heapsnapshot")).unwrap()).unwrap();
    let mut mixed = 0;
    for i in 0..s.node_count() as u32 {
        let page = pager.retainers(&s, i, SortBy::RetainedSize, 0, usize::MAX);
        let nodes: Vec<u32> = page.items.iter().map(|&r| s.retainer_node(r)).collect();
        if s.distance(i) == 1 {
            assert!(nodes.contains(&s.root_index()), "node {i}");
        }
        let weak: Vec<bool> = page
            .items
            .iter()
            .map(|&r| s.edge_type(s.retainer_edge(r)) == EdgeType::Weak)
            .collect();
        assert!(weak.windows(2).all(|w| w[0] <= w[1]), "node {i}");
        if weak.first() == Some(&false) && weak.last() == Some(&true) {
            mixed += 1;
        }
    }
    assert!(mixed > 0);
}
