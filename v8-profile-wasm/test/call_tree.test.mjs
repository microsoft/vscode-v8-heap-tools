// Checks the call tree bindings against the TS protocol shapes
// (vscode-js-profile-core/src/model/protocol.ts).
//
//   node --test v8-profile-wasm/test/call_tree.test.mjs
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

const TreeView = { TopDown: 0, BottomUp: 1 };
const SortBy = { Self: 0, Total: 1, Name: 2 };
const FlameMode = { Chronological: 0, LeftHeavy: 1 };

let CallTreeModel;
let CpuProfileParser;
let HeapProfileParser;

before(async () => {
  if (!process.env.SKIP_BUILD) {
    execSync(`node ${join(here, '..', 'build.mjs')}`, { stdio: 'inherit' });
  }
  const mod = await import(pathToFileURL(join(pkg, 'v8_profile_wasm.js')).href);
  mod.initSync({ module: readFileSync(join(pkg, 'v8_profile_wasm_bg.wasm')) });
  ({ CallTreeModel, CpuProfileParser, HeapProfileParser } = mod);
});

const isPlainObject = v => v !== null && typeof v === 'object' && Object.getPrototypeOf(v) === Object.prototype;

function checkInfo(info, kind) {
  assert.ok(isPlainObject(info));
  assert.equal(info.kind, kind);
  for (const k of ['total', 'nodeCount', 'sampleCount']) assert.equal(typeof info[k], 'number', k);
  assert.equal(typeof info.hasTimeline, 'boolean');
  if (kind === 'cpuprofile') {
    assert.equal(typeof info.startTime, 'number');
    assert.equal(typeof info.endTime, 'number');
  } else {
    assert.ok(!('startTime' in info) && !('endTime' in info));
    assert.equal(info.hasTimeline, false);
  }
  const l = info.locations;
  assert.ok(Array.isArray(l.functionName) && Array.isArray(l.url) && Array.isArray(l.src));
  assert.ok(l.lineNumber instanceof Int32Array);
  assert.ok(l.columnNumber instanceof Int32Array);
  assert.ok(l.category instanceof Uint8Array);
  const n = l.functionName.length;
  for (const arr of [l.url, l.lineNumber, l.columnNumber, l.category, l.src]) assert.equal(arr.length, n);
  for (let i = 0; i < n; i++) {
    assert.equal(typeof l.functionName[i], 'string');
    assert.ok(l.functionName[i].length > 0);
    assert.equal(typeof l.url[i], 'string');
    assert.ok(l.category[i] <= 3);
    const s = l.src[i];
    if (s !== null) {
      assert.ok(isPlainObject(s));
      assert.equal(typeof s.path, 'string');
      assert.equal(typeof s.lineNumber, 'number');
      assert.equal(typeof s.columnNumber, 'number');
      assert.ok(s.relativePath === undefined || typeof s.relativePath === 'string');
      if (s.relativePath === undefined) assert.ok(!('relativePath' in s));
    }
  }
  return n;
}

function checkRow(row, filtered) {
  assert.ok(isPlainObject(row));
  for (const k of ['id', 'locationId', 'selfValue', 'totalValue', 'childCount']) {
    assert.equal(typeof row[k], 'number', k);
  }
  if (filtered) assert.equal(typeof row.matches, 'boolean');
  else assert.ok(!('matches' in row));
}

function checkFlame(f, filtered) {
  assert.ok(f.x1 instanceof Float64Array);
  assert.ok(f.x2 instanceof Float64Array);
  assert.ok(f.depth instanceof Uint16Array);
  assert.ok(f.locationId instanceof Uint32Array);
  assert.ok(f.boxId instanceof Uint32Array);
  const n = f.x1.length;
  for (const a of [f.x2, f.depth, f.locationId, f.boxId]) assert.equal(a.length, n);
  if (filtered) {
    assert.ok(f.matches instanceof Uint8Array);
    assert.equal(f.matches.length, n);
  } else {
    assert.ok(!('matches' in f));
  }
  assert.equal(typeof f.maxDepth, 'number');
  assert.equal(typeof f.total, 'number');
  for (let i = 1; i < n; i++) {
    assert.ok(f.depth[i - 1] < f.depth[i] || (f.depth[i - 1] === f.depth[i] && f.x1[i - 1] <= f.x1[i]));
  }
}

describe('cpuprofile', () => {
  let model;
  let info;
  before(() => {
    model = CallTreeModel.fromCpuProfile(fixture('issue173-recursion.cpuprofile'));
    info = model.getInfo();
  });

  it('getInfo matches ICallTreeInfo', () => {
    checkInfo(info, 'cpuprofile');
    assert.equal(info.hasTimeline, true);
    assert.equal(info.total, info.endTime - info.startTime);
  });

  it('getChildren / getAncestors', () => {
    for (const view of [TreeView.TopDown, TreeView.BottomUp]) {
      const roots = model.getChildren(view, -1, SortBy.Total, 0, 50);
      assert.ok(isPlainObject(roots));
      assert.equal(typeof roots.total, 'number');
      assert.ok(Array.isArray(roots.rows) && roots.rows.length <= 50);
      roots.rows.forEach(r => checkRow(r, false));
      const parent = roots.rows.find(r => r.childCount > 0);
      const child = model.getChildren(view, parent.id, SortBy.Self, 0, 100);
      assert.equal(child.total, parent.childCount);
      const anc = model.getAncestors(view, child.rows[0].id);
      assert.ok(Array.isArray(anc));
      assert.deepEqual(anc, [parent.id, child.rows[0].id]);
    }
    assert.throws(() => model.getChildren(TreeView.TopDown, 1e9, SortBy.Total, 0, 1));
  });

  it('#173: fac total is recursion-safe', () => {
    const fac = info.locations.functionName.indexOf('fac');
    const [stats] = model.getLocationStats([fac]);
    assert.deepEqual(Object.keys(stats).sort(), ['locationId', 'selfValue', 'ticks', 'totalValue']);
    assert.ok(stats.totalValue <= info.total, `${stats.totalValue} > ${info.total}`);
    // reference: sum of durations of samples whose stack contains fac
    const raw = JSON.parse(fixture('issue173-recursion.cpuprofile'));
    const parent = new Map();
    const byId = new Map(raw.nodes.map(n => [n.id, n]));
    for (const n of raw.nodes) for (const c of n.children ?? []) parent.set(c, n.id);
    const duration = raw.endTime - raw.startTime;
    let expected = 0;
    let remaining = duration - raw.timeDeltas[0];
    raw.samples.forEach((s, i) => {
      const d = i + 1 < raw.timeDeltas.length ? raw.timeDeltas[i + 1] : remaining;
      remaining -= i + 1 < raw.timeDeltas.length ? d : 0;
      for (let id = s; id !== undefined; id = parent.get(id)) {
        if (byId.get(id).callFrame.functionName === 'fac') {
          expected += d;
          break;
        }
      }
    });
    assert.ok(Math.abs(stats.totalValue - expected) < 1e-6, `${stats.totalValue} != ${expected}`);
  });

  it('setFilter + filtered rows', () => {
    const r = model.setFilter({ type: 'compare', property: 'function', op: '=', value: 'fac', caseSensitive: true });
    assert.deepEqual(Object.keys(r), ['matchCount']);
    assert.equal(r.matchCount, 1);
    const roots = model.getChildren(TreeView.TopDown, -1, SortBy.Total, 0, 100);
    assert.ok(roots.total >= 1);
    roots.rows.forEach(row => checkRow(row, true));
    const f = model.getFlame({ mode: FlameMode.LeftHeavy, start: 0, end: info.total, minWidth: 0 });
    checkFlame(f, true);
    assert.ok(f.matches.some(m => m === 1));
    assert.throws(() => model.setFilter({ type: 'text', value: '(', regex: true, caseSensitive: true }));
    assert.deepEqual(model.setFilter(null), { matchCount: 0 });
    checkRow(model.getChildren(TreeView.TopDown, -1, SortBy.Total, 0, 1).rows[0], false);
  });

  it('getFlame / getFlameBoxDetails', () => {
    for (const mode of [FlameMode.Chronological, FlameMode.LeftHeavy]) {
      const f = model.getFlame({ mode, start: 0, end: info.total, minWidth: info.total / 2000 });
      checkFlame(f, false);
      assert.ok(f.x1.length > 0);
      const d = model.getFlameBoxDetails(mode, f.boxId[f.boxId.length - 1]);
      assert.ok(isPlainObject(d));
      for (const k of ['boxId', 'locationId', 'x1', 'x2', 'depth', 'selfValue', 'totalValue']) {
        assert.equal(typeof d[k], 'number', k);
      }
      assert.ok(Array.isArray(d.stack));
      assert.equal(d.stack.length, d.depth + 1);
      assert.deepEqual(Object.keys(d.stack[0]).sort(), ['boxId', 'locationId']);
      assert.equal(model.getFlameBoxDetails(mode, 0xffffffff), null);
    }
  });

  it('getCallers / getCallees / getAnnotationsForBasename', () => {
    const fac = info.locations.functionName.indexOf('fac');
    for (const rows of [model.getCallers(fac, SortBy.Total, 10), model.getCallees(fac, SortBy.Total, 10)]) {
      assert.ok(Array.isArray(rows) && rows.length > 0);
      for (const r of rows) assert.deepEqual(Object.keys(r).sort(), ['locationId', 'selfValue', 'totalValue']);
    }
    const url = info.locations.url[fac];
    const ann = model.getAnnotationsForBasename(url.split(/[\\/]/).pop());
    assert.ok(ann.some(a => a.locationId === fac));
    for (const a of ann) {
      assert.deepEqual(Object.keys(a).sort(), ['locationId', 'selfValue', 'ticks', 'totalValue']);
    }
  });
});

describe('heapprofile', () => {
  it('matches the protocol', () => {
    const model = CallTreeModel.fromHeapProfile(fixture('small.heapprofile'));
    const info = model.getInfo();
    checkInfo(info, 'heapprofile');
    const roots = model.getChildren(TreeView.BottomUp, -1, SortBy.Self, 0, 10);
    roots.rows.forEach(r => checkRow(r, false));
    const f = model.getFlame({ mode: FlameMode.LeftHeavy, start: 0, end: info.total, minWidth: 0 });
    checkFlame(f, false);
    assert.ok(Math.abs(f.total - info.total) < 1e-6);
    assert.throws(() => model.getFlame({ mode: FlameMode.Chronological, start: 0, end: 1, minWidth: 0 }));
    const size = model.setFilter({ type: 'compare', property: 'selfSize', op: '>', value: 0, caseSensitive: false });
    assert.ok(size.matchCount > 0);
  });

  it('rejects invalid input', () => {
    assert.throws(() => CallTreeModel.fromHeapProfile(new TextEncoder().encode('{}')));
    assert.throws(() => CallTreeModel.fromCpuProfile(new TextEncoder().encode('nope')));
  });
});

describe('large profile', { skip: !existsSync(join(fixtures, 'tsc-large.cpuprofile')) }, () => {
  it('loads and answers queries', () => {
    const model = CallTreeModel.fromCpuProfile(fixture('tsc-large.cpuprofile'));
    const info = model.getInfo();
    checkInfo(info, 'cpuprofile');
    const f = model.getFlame({ mode: FlameMode.Chronological, start: 0, end: info.total, minWidth: info.total / 2000 });
    checkFlame(f, false);
    assert.ok(f.maxDepth > 100);
  });
});

describe('deep profiles', () => {
  const heapChain = depth => {
    let s = '';
    for (let i = 0; i < depth; i++) {
      s += `{"callFrame":{"functionName":"f${i % 7}","scriptId":"1","url":"a.js","lineNumber":${i % 7},"columnNumber":0},"selfSize":${i === depth - 1 ? 64 : 1},"id":${i + 1},"children":[`;
    }
    return new TextEncoder().encode(`{"head":${s}${']}'.repeat(depth)},"samples":[]}`);
  };
  const cpuChain = depth => {
    const nodes = [];
    for (let id = 1; id <= depth; id++) {
      nodes.push({
        id,
        callFrame: { functionName: `f${id % 5}`, scriptId: '1', url: 'a.js', lineNumber: id % 5, columnNumber: 0 },
        ...(id < depth ? { children: [id + 1] } : {}),
      });
    }
    const p = { nodes, startTime: 0, endTime: 100, samples: [depth, depth >> 1, depth, 2], timeDeltas: [0, 10, 20, 30] };
    return new TextEncoder().encode(JSON.stringify(p));
  };
  const exercise = (model, depth) => {
    const info = model.getInfo();
    assert.equal(info.nodeCount, depth);
    for (const view of [TreeView.TopDown, TreeView.BottomUp]) {
      let parent = -1;
      let last;
      // Walking every bottom-up level of a self-recursive chain is quadratic
      // by nature (each caller row covers ~depth/5 chains), so stop at 2,000.
      for (let i = 0; i < (view === TreeView.TopDown ? depth : 2000); i++) {
        const { rows } = model.getChildren(view, parent, SortBy.Total, 0, 1);
        if (!rows.length) break;
        parent = last = rows[0].id;
      }
      assert.ok(model.getAncestors(view, last).length >= 1000);
    }
    for (const mode of info.hasTimeline ? [FlameMode.Chronological, FlameMode.LeftHeavy] : [FlameMode.LeftHeavy]) {
      const f = model.getFlame({ mode, start: 0, end: info.total, minWidth: 0 });
      assert.equal(f.maxDepth, depth - 1);
      assert.equal(model.getFlameBoxDetails(mode, f.boxId[f.boxId.length - 1]).stack.length, depth);
    }
    model.setFilter({ type: 'text', value: 'f1', regex: false, caseSensitive: true });
    model.getChildren(TreeView.BottomUp, -1, SortBy.Total, 0, 10);
    model.free();
  };

  it('loads a 5,000-deep heap profile', () => exercise(CallTreeModel.fromHeapProfile(heapChain(5000)), 5000));

  it('rejects a 20,000-deep heap profile without corrupting the instance', () => {
    assert.throws(() => CallTreeModel.fromHeapProfile(heapChain(20000)), /deeper than 10000 frames/);
    const info = CallTreeModel.fromHeapProfile(fixture('small.heapprofile')).getInfo();
    assert.equal(info.kind, 'heapprofile');
  });

  it('loads 5,000- and 20,000-deep CPU profiles', () => {
    for (const depth of [5000, 20000]) exercise(CallTreeModel.fromCpuProfile(cpuChain(depth)), depth);
  });
});
describe('filtering', () => {
  it('shows the whole subtree of a matching row', () => {
    const model = CallTreeModel.fromCpuProfile(fixture('issue173-recursion.cpuprofile'));
    model.setFilter({ type: 'compare', property: 'function', op: '=', value: 'doStuff', caseSensitive: true });
    // find the doStuff row in the top-down view
    const queue = [-1];
    let row;
    while (!row && queue.length) {
      const { rows } = model.getChildren(TreeView.TopDown, queue.shift(), SortBy.Total, 0, 1000);
      row = rows.find(r => r.matches);
      queue.push(...rows.map(r => r.id));
    }
    assert.ok(row && row.childCount > 0);
    const kids = model.getChildren(TreeView.TopDown, row.id, SortBy.Total, 0, 1000);
    assert.equal(kids.total, row.childCount);
    assert.ok(kids.rows.every(r => r.matches === false));
    model.free();
  });

  it('rejects deeply nested queries', () => {
    const model = CallTreeModel.fromCpuProfile(fixture('small.cpuprofile'));
    let q = { type: 'text', value: 'x', regex: false, caseSensitive: false };
    for (let i = 0; i < 10000; i++) q = { type: 'not', expr: q };
    assert.throws(() => model.setFilter(q), /nested more than 64/);
    assert.equal(model.setFilter({ type: 'not', expr: { type: 'text', value: 'x', regex: false, caseSensitive: false } }).matchCount > 0, true);
    model.free();
  });
});
describe('streaming parsers', () => {
  const chunked = (Parser, bytes, size) => {
    const p = new Parser();
    for (let i = 0; i < bytes.length; i += size) p.write(bytes.subarray(i, i + size));
    return p.finish();
  };
  const summary = m => {
    const info = m.getInfo();
    return JSON.stringify([info.total, info.nodeCount, info.locations.functionName, m.getChildren(TreeView.BottomUp, -1, SortBy.Total, 0, 20)]);
  };

  it('CpuProfileParser matches fromCpuProfile', () => {
    const bytes = fixture('issue173-recursion.cpuprofile');
    const expected = summary(CallTreeModel.fromCpuProfile(bytes));
    for (const size of [1, 13, 65536]) assert.equal(summary(chunked(CpuProfileParser, bytes, size)), expected);
  });

  it('HeapProfileParser matches fromHeapProfile', () => {
    const bytes = fixture('small.heapprofile');
    assert.equal(summary(chunked(HeapProfileParser, bytes, 1000)), summary(CallTreeModel.fromHeapProfile(bytes)));
  });

  it('reports truncated input', () => {
    const p = new CpuProfileParser();
    p.write(new TextEncoder().encode('{"nodes":[{"id":1'));
    assert.throws(() => p.finish(), /unexpected end/);
  });
});