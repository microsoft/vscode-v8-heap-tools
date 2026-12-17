//! Dominator tree and retained sizes (`HeapSnapshot.calculateDominatorsAndRetainedSizes`
//! and `buildDominatedNodes` in DevTools).

use crate::snapshot::HeapSnapshot;

/// Lengauer-Tarjan over essential edges, exactly as DevTools does it,
/// including its handling of nodes unreachable from the root. Returns the
/// immediate dominator and retained size of each node.
pub(crate) fn dominators_and_retained_sizes(s: &HeapSnapshot) -> (Vec<u32>, Vec<u64>) {
    let node_count = s.node_count();
    // 1-based vertex numbering; 0 is "none".
    let len = node_count + 1;
    let mut parent = vec![0u32; len];
    let mut ancestor = vec![0u32; len];
    let mut vertex = vec![0u32; len];
    let mut label = vec![0u32; len];
    let mut semi = vec![0u32; len];
    let mut next_edge = vec![0u32; len];
    let mut n: u32 = 0;

    let r = s.root_index() + 1;

    {
        let mut dfs = |root: u32,
                       n: &mut u32,
                       parent: &mut [u32],
                       vertex: &mut [u32],
                       label: &mut [u32],
                       semi: &mut [u32]| {
            next_edge[(root - 1) as usize] = s.edges(root - 1).start;
            let mut v = root;
            while v != 0 {
                let vu = v as usize;
                if semi[vu] == 0 {
                    *n += 1;
                    semi[vu] = *n;
                    vertex[*n as usize] = v;
                    label[vu] = v;
                }
                let mut v_next = parent[vu];
                let vo = v - 1;
                let end = s.edges(vo).end;
                while next_edge[vo as usize] < end {
                    let e = next_edge[vo as usize];
                    if s.is_essential_edge(e) {
                        let wo = s.edge_target(e);
                        let w = wo + 1;
                        if semi[w as usize] == 0 {
                            parent[w as usize] = v;
                            next_edge[wo as usize] = s.edges(wo).start;
                            v_next = w;
                            break;
                        }
                    }
                    next_edge[vo as usize] += 1;
                }
                v = v_next;
            }
        };

        dfs(r, &mut n, &mut parent, &mut vertex, &mut label, &mut semi);

        if (n as usize) < node_count {
            // Orphans: nodes with only weak (non-essential) retainers.
            for v in 1..=node_count as u32 {
                if semi[v as usize] == 0 && has_only_weak_retainers(s, v - 1) {
                    parent[v as usize] = r;
                    dfs(v, &mut n, &mut parent, &mut vertex, &mut label, &mut semi);
                }
            }
        }
    }

    if (n as usize) < node_count {
        // Remaining unreachable nodes (e.g. cliques retaining each other)
        // are visited individually from the root.
        for v in 1..=node_count as u32 {
            if semi[v as usize] == 0 {
                parent[v as usize] = r;
                n += 1;
                semi[v as usize] = n;
                vertex[n as usize] = v;
                label[v as usize] = v;
            }
        }
    }

    // The DFS is done; reuse its edge cursors as the compression stack.
    let mut stack = next_edge;
    let mut compress = |v: u32, ancestor: &mut [u32], label: &mut [u32], semi: &[u32]| {
        let mut v = v;
        let mut sp = 0usize;
        while ancestor[ancestor[v as usize] as usize] != 0 {
            sp += 1;
            stack[sp] = v;
            v = ancestor[v as usize];
        }
        while sp > 0 {
            let w = stack[sp] as usize;
            sp -= 1;
            let aw = ancestor[w] as usize;
            if semi[label[aw] as usize] < semi[label[w] as usize] {
                label[w] = label[aw];
            }
            ancestor[w] = ancestor[aw];
        }
    };
    let mut evaluate = |v: u32, ancestor: &mut [u32], label: &mut [u32], semi: &[u32]| -> u32 {
        if ancestor[v as usize] == 0 {
            return v;
        }
        compress(v, ancestor, label, semi);
        label[v as usize]
    };

    let mut dom = vec![0u32; len];
    // Buckets as intrusive linked lists: each vertex is in at most one.
    let mut bucket_head = vec![0u32; len];
    let mut bucket_next = vec![0u32; len];

    for i in (2..=n).rev() {
        let w = vertex[i as usize];
        let wo = w - 1;
        let mut orphan = true;
        for slot in s.retainers(wo) {
            if !s.is_essential_edge(s.retainer_edge(slot)) {
                continue;
            }
            orphan = false;
            let v = s.retainer_node(slot) + 1;
            let u = evaluate(v, &mut ancestor, &mut label, &semi);
            if semi[u as usize] < semi[w as usize] {
                semi[w as usize] = semi[u as usize];
            }
        }
        if orphan {
            semi[w as usize] = semi[r as usize];
        }

        let b = vertex[semi[w as usize] as usize] as usize;
        bucket_next[w as usize] = bucket_head[b];
        bucket_head[b] = w;
        // link(parent[w], w)
        let pw = parent[w as usize];
        ancestor[w as usize] = pw;

        let mut v = bucket_head[pw as usize];
        bucket_head[pw as usize] = 0;
        while v != 0 {
            let next = bucket_next[v as usize];
            let u = evaluate(v, &mut ancestor, &mut label, &semi);
            dom[v as usize] = if semi[u as usize] < semi[v as usize] {
                u
            } else {
                pw
            };
            v = next;
        }
    }
    drop(bucket_head);
    drop(bucket_next);
    drop(ancestor);
    drop(label);
    drop(parent);

    dom[0] = r;
    dom[r as usize] = r;
    for i in 2..=n {
        let w = vertex[i as usize] as usize;
        if dom[w] != vertex[semi[w] as usize] {
            dom[w] = dom[dom[w] as usize];
        }
    }

    let mut dominators = vec![0u32; node_count];
    let mut retained = vec![0u64; node_count];
    for ord in 0..node_count {
        dominators[ord] = dom[ord + 1] - 1;
        retained[ord] = s.self_size(ord as u32);
    }
    for i in (2..=n).rev() {
        let ord = (vertex[i as usize] - 1) as usize;
        let d = dominators[ord] as usize;
        retained[d] += retained[ord];
    }
    (dominators, retained)
}

fn has_only_weak_retainers(s: &HeapSnapshot, ord: u32) -> bool {
    !s.retainers(ord)
        .any(|slot| s.is_essential_edge(s.retainer_edge(slot)))
}

/// Builds the dominator tree's child lists as CSR arrays. Unlike DevTools,
/// this works wherever the root is (DevTools requires it to be first or
/// last, and an `assert` there was one cause of crashes in the old parser).
pub(crate) fn dominated_nodes(dominators: &[u32], root: u32) -> (Vec<u32>, Vec<u32>) {
    let n = dominators.len();
    let mut first = vec![0u32; n + 1];
    for (ord, &d) in dominators.iter().enumerate() {
        if ord as u32 != root {
            first[d as usize] += 1;
        }
    }
    let mut acc = 0u32;
    for f in first.iter_mut() {
        let c = *f;
        *f = acc;
        acc += c;
    }
    let mut cursor = first.clone();
    let mut dominated = vec![0u32; acc as usize];
    for (ord, &d) in dominators.iter().enumerate() {
        if ord as u32 != root {
            let slot = &mut cursor[d as usize];
            dominated[*slot as usize] = ord as u32;
            *slot += 1;
        }
    }
    (first, dominated)
}
