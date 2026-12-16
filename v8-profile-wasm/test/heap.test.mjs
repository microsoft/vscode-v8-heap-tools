// Checks the heap snapshot bindings against the TS protocol shapes
// (vscode-js-profile-core/src/model/protocol.ts, "Heap snapshot model").
//
//   node --test v8-profile-wasm/test/heap.test.mjs
//
// Builds the package first unless SKIP_BUILD=1.
import assert from 'node:assert/strict';
import { execSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { dirname, join } from 'node:path';
import { before, describe, it } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const pkg = join(here, '..', 'pkg');
const fixtures = join(here, '..', '..', 'fixtures');
// Large fixtures are stored gzipped.
const fixture = name =>
  existsSync(join(fixtures, name))
    ? readFileSync(join(fixtures, name))
    : gunzipSync(readFileSync(join(fixtures, name + '.gz')));

const HeapSortBy = { SelfSize: 0, RetainedSize: 1, Name: 2, Count: 3, Distance: 4 };

let wasm;

before(async () => {
  if (process.env.SKIP_BUILD !== '1' || !existsSync(join(pkg, 'v8_profile_wasm_bg.wasm'))) {
    execSync('node build.mjs', { cwd: join(here, '..'), stdio: 'inherit' });
  }
  wasm = await import(pathToFileURL(join(pkg, 'v8_profile_wasm.js')).href);
  wasm.initSync({ module: readFileSync(join(pkg, 'v8_profile_wasm_bg.wasm')) });
});

function load(name, chunkSize = 64 * 1024) {
  const bytes = fixture(name);
  const parser = new wasm.HeapSnapshotParser();
  for (let i = 0; i < bytes.length; i += chunkSize) {
    parser.write(bytes.subarray(i, i + chunkSize));
  }
  return parser.finish();
}

const nodeRowKeys = [
  'index', 'id', 'name', 'type', 'selfSize', 'retainedSize', 'distance', 'childCount', 'detached',
].sort();
const edgeRowKeys = [...nodeRowKeys, 'edgeName', 'edgeType'].sort();

function assertNodeRow(row, keys = nodeRowKeys) {
  assert.deepEqual(Object.keys(row).sort(), keys);
  for (const k of keys) {
    const expected = k === 'name' || k === 'edgeName' ? 'string' : k === 'detached' ? 'boolean' : 'number';
    assert.equal(typeof row[k], expected, k);
  }
}

describe('heap snapshot bindings', () => {
  it('loads the issue #183 snapshot', () => {
    const s = load('issue183-crash.heapsnapshot', 777);
    const ref = JSON.parse(fixture('issue183-crash.devtools.json'));
    assert.deepEqual(s.getInfo(), {
      kind: 'heapsnapshot',
      nodeCount: ref.nodeCount,
      edgeCount: ref.edgeCount,
      totalSize: ref.totalSize,
      rootIndex: ref.rootIndex,
      detachedCount: ref.detachedCount,
    });
    const groups = s.getClassGroups(0, 5, HeapSortBy.RetainedSize);
    assert.equal(groups.total, ref.classGroups.length);
    assert.deepEqual(
      groups.rows.map(({ index, ...rest }) => (assert.equal(typeof index, 'number'), rest)),
      ref.classGroups.slice(0, 5),
    );
    s.free();
  });

  it('reports errors instead of crashing', () => {
    const p = new wasm.HeapSnapshotParser();
    p.write(fixture('issue183-crash.heapsnapshot').subarray(0, 1000));
    assert.throws(() => p.finish(), /unexpected end/);
    const q = new wasm.HeapSnapshotParser();
    assert.throws(() => q.write(new TextEncoder().encode('{"snapshot": [}')), /invalid/);
  });

  it('matches protocol shapes', () => {
    const s = load('dom-detached.heapsnapshot', 3);
    const info = s.getInfo();
    assert.equal(info.detachedCount, 2);

    const groups = s.getClassGroups(0, 100, HeapSortBy.Name);
    for (const g of groups.rows) {
      assert.deepEqual(Object.keys(g).sort(), ['count', 'distance', 'index', 'name', 'retainedSize', 'selfSize']);
    }
    const detached = groups.rows.find(g => g.name === 'Detached <div>');
    assert.deepEqual(detached, { ...detached, count: 1, selfSize: 80, retainedSize: 144, distance: 3 });

    const members = s.getClassMembers(detached.index, 0, 10, HeapSortBy.RetainedSize);
    assert.equal(members.total, 1);
    assertNodeRow(members.rows[0]);
    assert.equal(members.rows[0].name, 'Detached <div id="leak">');
    assert.equal(members.rows[0].detached, true);
    assert.equal(members.rows[0].type, 8 /* Native */);

    const children = s.getNodeChildren(members.rows[0].index, 0, 10, HeapSortBy.Name);
    assert.equal(children.total, 5);
    children.rows.forEach(r => assertNodeRow(r, edgeRowKeys));
    assert.deepEqual(children.rows.map(r => r.edgeName), ['b', 'child', 'self', 'w', '1']);

    const root = s.getNodeChildren(info.rootIndex, 0, 10, HeapSortBy.Name);
    assert.deepEqual(root.rows.map(r => [r.edgeName, r.edgeType]), [['1', 5], ['[1]', 1], ['[2]', 1]]);

    const retainers = s.getRetainers(members.rows[0].index, 0, 10, HeapSortBy.RetainedSize);
    assert.deepEqual(retainers.rows.map(r => [r.name, r.edgeName]), [['Holder', 'el']]);

    // All incoming edges are listed, including the root's (which sets the
    // distance) and weak ones (sorted last).
    const window = s.findById(3);
    const windowRetainers = s.getRetainers(window.index, 0, 10, HeapSortBy.Distance);
    assert.equal(windowRetainers.total, 3);
    assert.ok(windowRetainers.rows.some(r => r.index === info.rootIndex && r.edgeType === 5 /* Shortcut */));
    const weakOnly = s.getRetainers(s.findById(19).index, 0, 10, HeapSortBy.Name);
    assert.deepEqual(weakOnly.rows.map(r => [r.edgeName, r.edgeType]), [['w', 6 /* Weak */]]);

    const graph = s.getRetainerGraph(children.rows[1].index, 10, 100);
    assert.deepEqual(Object.keys(graph[0]).sort(), [
      'distance', 'edgeName', 'edgeType', 'id', 'index', 'name', 'retainedSize', 'retainsIndex', 'selfSize', 'type',
    ]);
    assert.equal(graph[0].retainsIndex, graph[0].index);
    assert.deepEqual(graph.map(g => g.id), [17, 13, 9, 3, 35]);

    assert.equal(s.getNode(-1), null);
    assert.equal(s.getNode(1e9), null);
    assert.equal(s.findById(123456), null);
    assert.equal(s.findById(47).name, 'Bar');
    assertNodeRow(s.getNode(0));
    assert.deepEqual(s.getNodeChildren(1e9, 0, 10, 0), { rows: [], total: 0 });
    assert.deepEqual(s.getClassMembers(1e9, 0, 10, 0), { rows: [], total: 0 });
    s.free();
  });

  it('filters class groups', () => {
    const s = load('dom-detached.heapsnapshot');
    const all = s.getClassGroups(0, 1000, 0).total;
    assert.deepEqual(
      s.setFilter({ type: 'text', value: 'detached', regex: false, caseSensitive: false }),
      { matchCount: 2 },
    );
    const groups = s.getClassGroups(0, 1000, HeapSortBy.Count);
    assert.deepEqual(groups.rows.map(g => g.name).sort(), ['Detached <div>', 'Detached <span>']);
    s.setFilter({ type: 'compare', property: 'selfSize', op: '>=', value: 80, caseSensitive: false });
    assert.ok(s.getClassGroups(0, 1000, 0).rows.every(g => g.selfSize >= 80 * g.count));
    s.setFilter({
      type: 'and',
      exprs: [
        { type: 'compare', property: 'type', op: '=', value: 'object', caseSensitive: false },
        { type: 'not', expr: { type: 'compare', property: 'name', op: '~', value: '^Foo$', caseSensitive: true } },
      ],
    });
    assert.ok(!s.getClassGroups(0, 1000, 0).rows.some(g => g.name === 'Foo'));
    assert.throws(() => s.setFilter({ type: 'text', value: '(', regex: true, caseSensitive: false }));
    let deep = { type: 'text', value: 'a', regex: false, caseSensitive: false };
    for (let i = 0; i < 100_000; i++) deep = { type: 'not', expr: deep };
    assert.throws(() => s.setFilter(deep));
    // All nodes with a non-zero self size.
    assert.equal(s.setFilter(null).matchCount, 21);
    assert.equal(s.getClassGroups(0, 1000, 0).total, all);
    s.free();
  });
});
