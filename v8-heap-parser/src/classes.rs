//! Class names and per-class aggregates (DevTools' summary view):
//! `calculateObjectNames`, `inferInterfaceDefinitions`,
//! `applyInterfaceDefinitions`, `buildAggregates` and
//! `calculateClassesRetainedSize`.

use std::collections::HashMap;

use crate::{
    snapshot::{format_property_name, BitSet, EdgeType, HeapSnapshot, NodeType},
    strings::{js_cmp, js_len, StringTable},
};

const MIN_INTERFACE_PROPERTY_COUNT: usize = 1;
const MAX_INTERFACE_NAME_LENGTH: usize = 120;
const MIN_OBJECT_COUNT_PER_INTERFACE: usize = 2;
const MIN_OBJECT_PROPORTION_PER_INTERFACE: usize = 1000;

/// Class keys: a class name plus, for `object` nodes with a known
/// constructor location, that location (DevTools `classKeyInternal`).
#[derive(Default)]
pub(crate) struct ClassTable {
    names: StringTable,
    key_name: Vec<u32>,
    key_location: Vec<Option<[u32; 3]>>,
    pub node_key: Vec<u32>,
}

impl ClassTable {
    pub fn key_name(&self, key: u32) -> &str {
        self.key_name
            .get(key as usize)
            .map(|&n| self.names.get(n))
            .unwrap_or("")
    }

    pub fn key_count(&self) -> usize {
        self.key_name.len()
    }

    pub fn heap_size(&self) -> usize {
        self.names.heap_size()
            + self.key_name.capacity() * 4
            + self.key_location.capacity() * 16
            + self.node_key.capacity() * 4
    }
}

struct Interner {
    names: StringTable,
    map: HashMap<String, u32>,
}

impl Interner {
    fn intern(&mut self, s: &str) -> u32 {
        if let Some(&i) = self.map.get(s) {
            return i;
        }
        let i = self.names.push(s);
        self.map.insert(s.to_string(), i);
        i
    }
}

struct InterfaceDefinition {
    name: String,
    properties: Vec<String>,
}

/// `inferInterfaceDefinitions`: names for common plain-object shapes.
fn infer_interface_definitions(s: &HeapSnapshot) -> Vec<InterfaceDefinition> {
    struct Candidate {
        def: InterfaceDefinition,
        count: usize,
    }
    let mut candidates: Vec<Candidate> = Vec::new();
    let mut by_name: HashMap<String, usize> = HashMap::new();
    let mut total = 0usize;
    for node in 0..s.node_count() as u32 {
        if !is_plain_object(s, node) {
            continue;
        }
        total += 1;
        let mut name = String::from("{");
        let mut name_len = 1;
        let mut properties = Vec::new();
        for e in s.edges(node) {
            if s.edge_type(e) != EdgeType::Property {
                continue;
            }
            let edge_name = s.edge_name(e);
            if edge_name == "__proto__" {
                continue;
            }
            let formatted = format_property_name(&edge_name);
            let flen = js_len(&formatted);
            if name_len > MIN_INTERFACE_PROPERTY_COUNT
                && name_len + flen > MAX_INTERFACE_NAME_LENGTH
            {
                break;
            }
            if name_len != 1 {
                name.push_str(", ");
                name_len += 2;
            }
            name.push_str(&formatted);
            name_len += flen;
            properties.push(edge_name.into_owned());
        }
        if properties.is_empty() {
            continue;
        }
        name.push('}');
        match by_name.get(&name) {
            Some(&i) => candidates[i].count += 1,
            None => {
                by_name.insert(name.clone(), candidates.len());
                candidates.push(Candidate {
                    def: InterfaceDefinition { name, properties },
                    count: 1,
                });
            }
        }
    }
    // Stable, like Array.prototype.sort.
    candidates.sort_by_key(|c| std::cmp::Reverse(c.count));
    let min_count = (MIN_OBJECT_COUNT_PER_INTERFACE as f64)
        .max(total as f64 / MIN_OBJECT_PROPORTION_PER_INTERFACE as f64);
    candidates
        .into_iter()
        .take_while(|c| c.count as f64 >= min_count)
        .map(|c| c.def)
        .collect()
}

fn is_plain_object(s: &HeapSnapshot, node: u32) -> bool {
    s.node_type(node) == NodeType::Object && s.raw_name(node) == "Object"
}

#[derive(Clone, Copy)]
struct MatchInfo {
    name: usize,
    property_count: usize,
    index: usize,
}

fn better_match(a: Option<MatchInfo>, b: Option<MatchInfo>) -> Option<MatchInfo> {
    match (a, b) {
        (Some(a), None) => Some(a),
        (None, b) => b,
        (Some(a), Some(b)) => {
            if a.property_count > b.property_count {
                Some(a)
            } else if b.property_count > a.property_count {
                Some(b)
            } else if a.index <= b.index {
                Some(a)
            } else {
                Some(b)
            }
        }
    }
}

struct TreeNode {
    next: HashMap<String, usize>,
    match_info: Option<MatchInfo>,
    greatest_next: Option<String>,
}

/// `applyInterfaceDefinitions`: returns, for each plain object, the index
/// of the interface it is categorized as (or `None` to stay "Object").
fn apply_interface_definitions(
    s: &HeapSnapshot,
    defs: &[InterfaceDefinition],
    mut assign: impl FnMut(u32, usize),
) {
    if defs.is_empty() {
        return;
    }
    let mut tree = vec![TreeNode {
        next: HashMap::new(),
        match_info: None,
        greatest_next: None,
    }];
    for (index, def) in defs.iter().enumerate() {
        let mut props = def.properties.clone();
        props.sort_by(|a, b| js_cmp(a, b));
        let mut current = 0;
        for p in &props {
            let next = match tree[current].next.get(p) {
                Some(&n) => n,
                None => {
                    let n = tree.len();
                    tree.push(TreeNode {
                        next: HashMap::new(),
                        match_info: None,
                        greatest_next: None,
                    });
                    let cur = &mut tree[current];
                    cur.next.insert(p.clone(), n);
                    if cur
                        .greatest_next
                        .as_deref()
                        .is_none_or(|g| js_cmp(g, p).is_lt())
                    {
                        cur.greatest_next = Some(p.clone());
                    }
                    n
                }
            };
            current = next;
        }
        if tree[current].match_info.is_none() {
            tree[current].match_info = Some(MatchInfo {
                name: index,
                property_count: props.len(),
                index,
            });
        }
    }

    let mut properties: Vec<std::borrow::Cow<'_, str>> = Vec::new();
    let mut states: Vec<usize> = Vec::new();
    let mut snapshot_states: Vec<usize> = Vec::new();
    for node in 0..s.node_count() as u32 {
        if !is_plain_object(s, node) {
            continue;
        }
        properties.clear();
        properties.extend(
            s.edges(node)
                .filter(|&e| s.edge_type(e) == EdgeType::Property)
                .map(|e| s.edge_name(e)),
        );
        properties.sort_by(|a, b| js_cmp(a, b));

        states.clear();
        states.push(0);
        // The fallback "Object" match has property count 0 and index ∞.
        let mut best: Option<MatchInfo> = better_match(
            Some(MatchInfo {
                name: usize::MAX,
                property_count: 0,
                index: usize::MAX,
            }),
            tree[0].match_info,
        );
        for p in &properties {
            snapshot_states.clear();
            snapshot_states.extend_from_slice(&states);
            for &state in &snapshot_states {
                let t = &tree[state];
                if t.greatest_next
                    .as_deref()
                    .is_none_or(|g| js_cmp(p, g).is_ge())
                {
                    states.retain(|&x| x != state);
                }
                if let Some(&next) = t.next.get(p.as_ref()) {
                    if !states.contains(&next) {
                        states.push(next);
                    }
                    best = better_match(best, tree[next].match_info);
                }
            }
        }
        if let Some(m) = best {
            if m.name != usize::MAX {
                assign(node, m.name);
            }
        }
    }
}

/// `calculateObjectNames` + interface definitions + class keys.
pub(crate) fn build_class_table(s: &HeapSnapshot, mut locations: Vec<[u32; 4]>) -> ClassTable {
    let n = s.node_count();
    let mut interner = Interner {
        names: StringTable::new(),
        map: HashMap::new(),
    };
    let hidden = interner.intern("(system)");
    let code = interner.intern("(compiled code)");
    let function = interner.intern("Function");
    let regexp = interner.intern("RegExp");
    let mut by_type: HashMap<String, u32> = HashMap::new();
    // Raw string index -> class name id, for names used verbatim.
    let mut raw_cache: HashMap<u32, u32> = HashMap::new();

    let mut class_name = vec![0u32; n];
    for (i, slot) in class_name.iter_mut().enumerate() {
        let node = i as u32;
        *slot = match s.node_type(node) {
            NodeType::Hidden => hidden,
            NodeType::Object | NodeType::Native => {
                let raw_index = s.node_name[i];
                if let Some(&c) = raw_cache.get(&raw_index) {
                    c
                } else {
                    let name = s.raw_name(node);
                    let c = if name.starts_with('<') {
                        match name.find(' ') {
                            Some(sp) => interner.intern(&format!("{}>", &name[..sp])),
                            None => interner.intern(name),
                        }
                    } else if let Some(rest) = name.strip_prefix("Detached <") {
                        match rest.find(' ') {
                            Some(sp) => interner.intern(&format!("{}>", &name[..10 + sp])),
                            None => interner.intern(name),
                        }
                    } else {
                        interner.intern(name)
                    };
                    raw_cache.insert(raw_index, c);
                    c
                }
            }
            NodeType::Code => code,
            NodeType::Closure => function,
            NodeType::RegExp => regexp,
            _ => {
                let t = s.node_type_name(node);
                match by_type.get(t) {
                    Some(&c) => c,
                    None => {
                        let c = interner.intern(&format!("({t})"));
                        by_type.insert(t.to_string(), c);
                        c
                    }
                }
            }
        };
    }
    drop(raw_cache);

    let defs = infer_interface_definitions(s);
    let def_names: Vec<u32> = defs.iter().map(|d| interner.intern(&d.name)).collect();
    apply_interface_definitions(s, &defs, |node, def| {
        class_name[node as usize] = def_names[def];
    });

    // Locations, last entry wins (DevTools builds a Map).
    locations.sort_by_key(|l| l[0]);
    let mut table = ClassTable {
        names: interner.names,
        key_name: Vec::new(),
        key_location: Vec::new(),
        node_key: vec![0; n],
    };
    let mut plain_keys: Vec<u32> = vec![u32::MAX; table.names.len()];
    let mut located_keys: HashMap<(u32, [u32; 3]), u32> = HashMap::new();
    let mut loc_i = 0;
    for (i, &name) in class_name.iter().enumerate() {
        let mut location = None;
        if s.node_type(i as u32) == NodeType::Object {
            while loc_i < locations.len() && (locations[loc_i][0] as usize) < i {
                loc_i += 1;
            }
            let mut j = loc_i;
            while j < locations.len() && locations[j][0] as usize == i {
                let l = locations[j];
                location = Some([l[1], l[2], l[3]]);
                j += 1;
            }
        }
        let key = match location {
            None => {
                let k = &mut plain_keys[name as usize];
                if *k == u32::MAX {
                    *k = table.key_name.len() as u32;
                    table.key_name.push(name);
                    table.key_location.push(None);
                }
                *k
            }
            Some(loc) => *located_keys.entry((name, loc)).or_insert_with(|| {
                table.key_name.push(name);
                table.key_location.push(Some(loc));
                (table.key_name.len() - 1) as u32
            }),
        };
        table.node_key[i] = key;
    }
    table
}

/// Aggregated statistics for one class.
#[derive(Debug, Clone)]
pub struct ClassGroup {
    /// Stable class key (see [`HeapSnapshot::class_key_name`]).
    pub key: u32,
    pub count: u32,
    pub self_size: u64,
    /// Retained size of the class without double-counting objects retained
    /// by other objects of the same class.
    pub retained_size: u64,
    /// Minimum distance of any member.
    pub distance: i32,
    members: (u32, u32),
}

/// Class groups and their members. Only nodes with non-zero self size are
/// counted, as in DevTools.
#[derive(Default)]
pub struct Aggregates {
    groups: Vec<ClassGroup>,
    by_key: HashMap<u32, u32>,
    members: Vec<u32>,
    matched: usize,
}

impl Aggregates {
    /// Groups, ordered by key.
    pub fn groups(&self) -> &[ClassGroup] {
        &self.groups
    }

    pub fn group(&self, key: u32) -> Option<&ClassGroup> {
        self.by_key.get(&key).map(|&i| &self.groups[i as usize])
    }

    /// Member node indices of a group, in node order.
    pub fn members(&self, g: &ClassGroup) -> &[u32] {
        &self.members[g.members.0 as usize..g.members.1 as usize]
    }

    /// Total number of aggregated nodes.
    pub fn node_count(&self) -> usize {
        self.matched
    }

    pub(crate) fn heap_size(&self) -> usize {
        self.groups.capacity() * std::mem::size_of::<ClassGroup>()
            + self.members.capacity() * 4
            + self.by_key.capacity() * 12
    }
}

/// `buildAggregates` + `calculateClassesRetainedSize`.
pub(crate) fn aggregate(s: &HeapSnapshot, filter: Option<impl Fn(u32) -> bool>) -> Aggregates {
    let n = s.node_count();
    let keys = s.classes.key_count();
    let mut count = vec![0u32; keys];
    let mut self_size = vec![0u64; keys];
    let mut distance = vec![i32::MAX; keys];
    let mut matches = filter.as_ref().map(|_| BitSet::new(n));

    for i in 0..n as u32 {
        let size = s.self_size(i);
        if size == 0 {
            continue;
        }
        if let (Some(f), Some(m)) = (&filter, &mut matches) {
            if !f(i) {
                continue;
            }
            m.set(i as usize);
        }
        let k = s.class_key(i) as usize;
        count[k] += 1;
        self_size[k] += size;
        distance[k] = distance[k].min(s.distance(i));
    }
    let is_match =
        |i: u32| s.self_size(i) != 0 && matches.as_ref().is_none_or(|m| m.get(i as usize));

    // Retained sizes: walk the dominator tree, adding a node's retained size
    // unless an ancestor of the same class was already added.
    let mut retained = vec![0u64; keys];
    let mut seen = vec![false; keys];
    let root = s.root_index();
    let mut list: Vec<u32> = vec![root];
    let mut sizes: Vec<usize> = vec![usize::MAX];
    let mut class_stack: Vec<u32> = Vec::new();
    while let Some(node) = list.pop() {
        let key = s.class_key(node);
        let dominated = s.dominated(node);
        if !seen[key as usize] && is_match(node) {
            retained[key as usize] += s.retained_size(node);
            if !dominated.is_empty() {
                seen[key as usize] = true;
                sizes.push(list.len());
                class_stack.push(key);
            }
        }
        list.extend_from_slice(dominated);
        let l = list.len();
        while sizes.last() == Some(&l) {
            sizes.pop();
            if let Some(k) = class_stack.pop() {
                seen[k as usize] = false;
            }
        }
    }

    let mut groups = Vec::new();
    let mut by_key = HashMap::new();
    let mut offset = 0u32;
    for k in 0..keys {
        if count[k] == 0 {
            continue;
        }
        by_key.insert(k as u32, groups.len() as u32);
        groups.push(ClassGroup {
            key: k as u32,
            count: count[k],
            self_size: self_size[k],
            retained_size: retained[k],
            distance: distance[k],
            members: (offset, offset + count[k]),
        });
        offset += count[k];
    }
    let mut cursor: Vec<u32> = vec![0; keys];
    for g in &groups {
        cursor[g.key as usize] = g.members.0;
    }
    let mut members = vec![0u32; offset as usize];
    for i in 0..n as u32 {
        if !is_match(i) {
            continue;
        }
        let c = &mut cursor[s.class_key(i) as usize];
        members[*c as usize] = i;
        *c += 1;
    }
    Aggregates {
        groups,
        by_key,
        members,
        matched: offset as usize,
    }
}
