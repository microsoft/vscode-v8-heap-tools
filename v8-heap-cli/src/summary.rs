use std::fmt::Write;

use crate::cli::{Format, SortBy};
use num_format::{Locale, ToFormattedString};
use serde_json::json;
use v8_heap_parser::{ClassGroup, HeapSnapshot};

/// Something printable in the summary tree: a class group or a node.
enum Item<'a> {
    Group(&'a ClassGroup),
    Node(u32),
}

impl Item<'_> {
    fn id(&self, graph: &HeapSnapshot) -> u64 {
        match self {
            Item::Group(g) => u64::from(g.key),
            Item::Node(i) => u64::from(graph.node_id(*i)),
        }
    }

    fn children(&self, graph: &HeapSnapshot) -> Vec<u32> {
        match self {
            Item::Group(g) => graph.aggregates().members(g).to_vec(),
            Item::Node(i) => graph
                .visible_edges(*i)
                .map(|e| graph.edge_target(e))
                .collect(),
        }
    }

    fn name(&self, graph: &HeapSnapshot) -> String {
        match self {
            Item::Group(g) => graph.class_key_name(g.key).to_string(),
            Item::Node(i) => graph.node_name(*i).into_owned(),
        }
    }

    fn retained_size(&self, graph: &HeapSnapshot) -> u64 {
        match self {
            Item::Group(g) => g.retained_size,
            Item::Node(i) => graph.retained_size(*i),
        }
    }

    fn shallow_size(&self, graph: &HeapSnapshot) -> u64 {
        match self {
            Item::Group(g) => g.self_size,
            Item::Node(i) => graph.self_size(*i),
        }
    }
}

pub enum QueryOpt {
    Top(usize),
    Id(u64),
    Name(String),
}

impl QueryOpt {
    fn test(&self, order_index: usize, graph: &HeapSnapshot, item: &Item) -> bool {
        match self {
            QueryOpt::Top(n) => order_index < *n,
            QueryOpt::Id(i) => *i == item.id(graph),
            QueryOpt::Name(n) => item.name(graph) == *n,
        }
    }
}

pub struct SummaryOptions<'a> {
    /// Sort order
    pub sort_by: SortBy,
    /// Output format.
    pub format: Format,
    /// Graph to display
    pub graph: &'a HeapSnapshot,
    /// List of queries to apply at each level of the graph.
    pub query: Vec<QueryOpt>,
    /// Hide retained sizes.
    pub no_retained: bool,
}

pub fn print_summary(opts: &SummaryOptions) -> String {
    let groups = opts
        .graph
        .aggregates()
        .groups()
        .iter()
        .map(Item::Group)
        .collect::<Vec<_>>();

    let mut output = String::with_capacity(1024);
    if let Format::Json = opts.format {
        output.push('[');
    }
    print_summary_inner(opts, &groups, 0, &mut output);
    if let Format::Json = opts.format {
        output.push_str("]\n");
    }
    output
}

fn format_print_node(
    opts: &SummaryOptions,
    order_index: usize,
    item: &Item,
    depth: usize,
    output: &mut String,
    num_children: usize,
) {
    let graph = opts.graph;
    let retained = if opts.no_retained {
        0
    } else {
        item.retained_size(graph)
    };
    match opts.format {
        Format::Json => {
            if order_index > 0 {
                output.push(',');
            }
            write!(
                output,
                "{}",
                json!({
                  "name": item.name(graph),
                  "self_size": item.shallow_size(graph),
                  "retained_size": retained,
                  "id": item.id(graph),
                })
            )
            .unwrap();
        }
        Format::Text => {
            let name = item.name(graph);
            for _ in 0..depth {
                output.push('\t');
            }

            output.push_str(&format!("{}. ", order_index + 1));
            if name.chars().count() > 50 {
                output.extend(name.chars().take(50));
                output.push('…');
            } else {
                output.push_str(&name);
            }
            output.push_str(" self size ");
            output.push_str(&item.shallow_size(graph).to_formatted_string(&Locale::en));
            if !opts.no_retained {
                output.push_str(" / retained size ");
                output.push_str(&retained.to_formatted_string(&Locale::en));
            }

            if num_children > 0 {
                output.push_str(&format!(" x{}", num_children));
            }
            output.push_str(&format!(" @ {}\n", item.id(graph)));
        }
    }
}

fn print_summary_inner(opts: &SummaryOptions, items: &[Item], depth: usize, output: &mut String) {
    let graph = opts.graph;
    let mut order = (0..items.len()).collect::<Vec<_>>();
    match opts.sort_by {
        SortBy::ShallowSize => {
            order.sort_by_key(|&i| std::cmp::Reverse(items[i].shallow_size(graph)))
        }
        SortBy::RetainedSize => {
            order.sort_by_key(|&i| std::cmp::Reverse(items[i].retained_size(graph)))
        }
    }

    let Some(this_query) = opts.query.get(depth) else {
        return;
    };

    let mut order_index = 0;
    for (i, &index) in order.iter().enumerate() {
        let item = &items[index];
        if !this_query.test(i, graph, item) {
            continue;
        }

        let children = item.children(graph);
        format_print_node(opts, order_index, item, depth, output, children.len());
        order_index += 1;

        if depth + 1 < opts.query.len() && !children.is_empty() {
            let children: Vec<Item> = children.into_iter().map(Item::Node).collect();
            if let Format::Json = opts.format {
                output.pop(); // remove last '}'
                output.push_str(",\"children\":[");
            }
            print_summary_inner(opts, &children, depth + 1, output);
            if let Format::Json = opts.format {
                output.push_str("]}");
            }
        }
    }
}
