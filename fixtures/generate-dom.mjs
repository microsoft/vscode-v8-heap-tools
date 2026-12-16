// Writes fixtures/dom-detached.heapsnapshot: a small, hand-built snapshot in
// the shape Chrome produces for pages with DOM nodes. It exercises detached
// DOM propagation (heap-tools#17), shallow-size attribution, WeakMap
// ephemeron edges, constructor locations, plain-object names, concatenated
// strings and unreachable nodes. Run: node fixtures/generate-dom.mjs
import { writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const nodeTypes = [
  'hidden', 'array', 'string', 'object', 'code', 'closure', 'regexp', 'number', 'native',
  'synthetic', 'concatenated string', 'sliced string', 'symbol', 'bigint', 'object shape',
];
const edgeTypes = ['context', 'element', 'property', 'internal', 'hidden', 'shortcut', 'weak'];
const nodeFields = ['type', 'name', 'id', 'self_size', 'edge_count', 'trace_node_id', 'detachedness'];

const strings = [];
const str = s => {
  let i = strings.indexOf(s);
  if (i === -1) i = strings.push(s) - 1;
  return i;
};

// [type, name, selfSize, detachedness, edges: [type, nameOrIndex, target][]]
const nodes = [
  /* 0 */ ['synthetic', '', 0, 0, [['shortcut', '1', 1], ['element', 1, 2], ['element', 2, 3]]],
  /* 1 */ ['object', 'Window / https://example.com', 100, 0, [
    ['property', 'leak', 4], ['property', 'doc', 5], ['property', 'foo1', 19], ['property', 'foo2', 20],
    ['property', 'foo3', 21], ['internal', 'table', 22], ['property', 'listener', 11],
  ]],
  /* 2 */ ['synthetic', '(GC roots)', 0, 0, [['element', 1, 1]]],
  /* 3 */ ['synthetic', '(Document DOM trees)', 0, 0, [['element', 1, 5]]],
  /* 4 */ ['object', 'Holder', 32, 0, [['property', 'el', 6], ['property', 'str', 15], ['property', 'data', 17]]],
  /* 5 */ ['native', 'HTMLDocument', 200, 1, [['internal', 'child', 7]]],
  /* 6 */ ['native', '<div id="leak">', 80, 2, [
    ['internal', 'child', 8], ['weak', 'w', 9], ['hidden', 1, 10], ['property', 'self', 11], ['internal', 'b', 13],
  ]],
  /* 7 */ ['native', '<div>', 80, 1, [['internal', 'shared', 13]]],
  /* 8 */ ['native', '<span>', 40, 0, [['internal', 'b', 13]]],
  /* 9 */ ['native', '<span class="x">', 40, 0, []],
  /* 10 */ ['native', 'Text', 24, 0, []],
  /* 11 */ ['closure', 'listener', 64, 0, [['property', 'node', 12]]],
  /* 12 */ ['native', '<p>', 30, 0, []],
  /* 13 */ ['native', '<b>', 10, 0, []],
  /* 14 */ ['string', 'hello', 20, 0, []],
  /* 15 */ ['concatenated string', '', 32, 0, [['internal', 'first', 14], ['internal', 'second', 16]]],
  /* 16 */ ['string', ' world', 20, 0, []],
  /* 17 */ ['object', 'Object', 24, 0, [
    ['property', 'a', 14], ['property', 'b', 16], ['property', '__proto__', 1], ['internal', 'elements', 18],
  ]],
  /* 18 */ ['array', '', 64, 0, []],
  /* 19 */ ['object', 'Foo', 16, 0, [
    ['internal', '2 / part of key (Foo @39) -> value (Bar @47) pair in WeakMap (table @45)', 23],
  ]],
  /* 20 */ ['object', 'Foo', 16, 0, []],
  /* 21 */ ['object', 'Foo', 16, 0, []],
  /* 22 */ ['hidden', 'system / EphemeronHashTable', 40, 0, [
    ['internal', '1 / part of key (Foo @39) -> value (Bar @47) pair in WeakMap (table @45)', 23],
  ]],
  /* 23 */ ['object', 'Bar', 48, 0, []],
  /* 24 */ ['object', 'Cycle', 8, 0, [['property', 'next', 25]]],
  /* 25 */ ['object', 'Cycle', 8, 0, [['property', 'next', 24]]],
];

const flatNodes = [];
const flatEdges = [];
nodes.forEach(([type, name, size, det, edges], i) => {
  flatNodes.push(nodeTypes.indexOf(type), str(name), i * 2 + 1, size, edges.length, 0, det);
  for (const [t, n, to] of edges) {
    const numeric = t === 'element' || t === 'hidden';
    flatEdges.push(edgeTypes.indexOf(t), numeric ? n : str(n), to * nodeFields.length);
  }
});

const snapshot = {
  snapshot: {
    meta: {
      node_fields: nodeFields,
      node_types: [nodeTypes, 'string', 'number', 'number', 'number', 'number', 'number'],
      edge_fields: ['type', 'name_or_index', 'to_node'],
      edge_types: [edgeTypes, 'string_or_number', 'node'],
      trace_function_info_fields: ['function_id', 'name', 'script_name', 'script_id', 'line', 'column'],
      trace_node_fields: ['id', 'function_info_index', 'count', 'size', 'children'],
      sample_fields: ['timestamp_us', 'last_assigned_id'],
      location_fields: ['object_index', 'script_id', 'line', 'column'],
    },
    node_count: nodes.length,
    edge_count: flatEdges.length / 3,
    trace_function_count: 0,
  },
  nodes: flatNodes,
  edges: flatEdges,
  trace_function_infos: [],
  trace_tree: [],
  samples: [],
  locations: [19 * 7, 1, 10, 2, 20 * 7, 1, 20, 4, 11 * 7, 1, 30, 0],
  strings,
};

const out = join(dirname(fileURLToPath(import.meta.url)), 'dom-detached.heapsnapshot');
writeFileSync(out, JSON.stringify(snapshot));
console.log('wrote', out);
