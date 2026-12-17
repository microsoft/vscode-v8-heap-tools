// Checks the performance trace bindings against the TS protocol shapes
// (TraceMethods in vscode-js-profile-core/src/model/protocol.ts).
//
//   node --test v8-profile-wasm/test/trace.test.mjs
//
// Builds the package first unless SKIP_BUILD=1.
import assert from 'node:assert/strict';
import { execSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { before, describe, it } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { gunzipSync } from 'node:zlib';

const here = dirname(fileURLToPath(import.meta.url));
const pkg = join(here, '..', 'pkg');
const fixtures = join(here, '..', '..', 'fixtures');
const fixture = name => readFileSync(join(fixtures, name));

const TraceCategoryCount = 9;
const MarkerKind = { Navigation: 0, FCP: 2, LCP: 3, DCL: 4, Load: 5, UserMark: 6, UserMeasure: 7, Interaction: 9, LongTask: 10 };
const BoxKind = { Event: 0, JsFrame: 1 };

let wasm;
let TraceModel;
let TraceParser;

before(async () => {
  if (!process.env.SKIP_BUILD) {
    execSync(`node ${join(here, '..', 'build.mjs')}`, { stdio: 'inherit' });
  }
  const mod = await import(pathToFileURL(join(pkg, 'v8_profile_wasm.js')).href);
  wasm = mod.initSync({ module: readFileSync(join(pkg, 'v8_profile_wasm_bg.wasm')) });
  ({ TraceModel, TraceParser } = mod);
});

const isPlainObject = v => v !== null && typeof v === 'object' && Object.getPrototypeOf(v) === Object.prototype;

function parseChunked(bytes, size) {
  const p = new TraceParser();
  for (let i = 0; i < bytes.length; i += size) {
    p.write(bytes.subarray(i, i + size));
  }
  return p.finish();
}

function checkInfo(info) {
  assert.ok(isPlainObject(info));
  assert.equal(info.kind, 'trace');
  assert.ok(['devtools', 'chrome', 'node', 'vscode', 'unknown'].includes(info.source));
  for (const k of ['start', 'duration', 'defaultThreadId', 'eventCount']) assert.equal(typeof info[k], 'number', k);
  assert.ok(info.url === undefined || typeof info.url === 'string');
  assert.ok(Array.isArray(info.threads) && info.threads.length > 0);
  info.threads.forEach((t, i) => {
    assert.equal(t.id, i);
    for (const k of ['pid', 'tid', 'eventCount', 'busyTime']) assert.equal(typeof t[k], 'number', k);
    for (const k of ['name', 'processName', 'label']) assert.equal(typeof t[k], 'string', k);
    assert.ok(['main', 'worker', 'compositor', 'raster', 'gpu', 'browser', 'node', 'other'].includes(t.kind));
    assert.equal(typeof t.hasSamples, 'boolean');
  });
  assert.ok(Array.isArray(info.markers));
  info.markers.forEach((m, i) => {
    assert.equal(m.id, i);
    assert.equal(typeof m.kind, 'number');
    assert.equal(typeof m.name, 'string');
    assert.equal(typeof m.ts, 'number');
    assert.ok(m.dur === undefined || typeof m.dur === 'number');
    assert.ok(m.threadId === undefined || typeof m.threadId === 'number');
    if (m.kind === MarkerKind.Interaction) {
      assert.deepEqual(Object.keys(m.interaction).sort(), ['inputDelay', 'presentationDelay', 'processingDuration', 'type']);
    } else {
      assert.ok(!('interaction' in m));
    }
  });
}

function checkTrack(t) {
  for (const k of ['x1', 'x2']) assert.ok(t[k] instanceof Float64Array, k);
  assert.ok(t.depth instanceof Uint16Array);
  for (const k of ['kind', 'category', 'flags']) assert.ok(t[k] instanceof Uint8Array, k);
  for (const k of ['nameIndex', 'locationId', 'boxId']) assert.ok(t[k] instanceof Uint32Array, k);
  assert.ok(Array.isArray(t.names));
  assert.equal(typeof t.maxDepth, 'number');
  const n = t.x1.length;
  for (const k of ['x2', 'depth', 'kind', 'category', 'nameIndex', 'locationId', 'boxId', 'flags']) assert.equal(t[k].length, n, k);
  for (let i = 0; i < n; i++) {
    assert.ok(t.nameIndex[i] < t.names.length);
    assert.equal(t.locationId[i] === 0xffffffff, t.kind[i] === BoxKind.Event);
    if (i > 0) assert.ok(t.depth[i - 1] < t.depth[i] || (t.depth[i - 1] === t.depth[i] && t.x1[i - 1] <= t.x1[i]));
  }
}

describe('chrome trace', () => {
  let model;
  let info;
  before(() => {
    model = TraceModel.fromBytes(fixture('chrome-page.json.gz'));
    info = model.getInfo();
  });

  it('getInfo matches ITraceInfo', () => {
    checkInfo(info);
    assert.equal(info.source, 'devtools');
    const main = info.threads[info.defaultThreadId];
    assert.equal(main.kind, 'main');
    assert.ok(main.label.startsWith('Main — http://127.0.0.1:'));
    assert.ok(main.hasSamples);
    const kinds = new Set(info.markers.map(m => m.kind));
    for (const k of [MarkerKind.FCP, MarkerKind.LCP, MarkerKind.DCL, MarkerKind.Load, MarkerKind.UserMeasure, MarkerKind.Interaction, MarkerKind.LongTask]) {
      assert.ok(kinds.has(k), `marker kind ${k}`);
    }
  });

  it('streams gzip in chunks', () => {
    const chunked = parseChunked(fixture('chrome-page.json.gz'), 4096).getInfo();
    assert.deepEqual(chunked, info);
    const plain = gunzipSync(fixture('chrome-page.json.gz'));
    assert.deepEqual(parseChunked(plain, 65536).getInfo(), info);
  });

  it('getTrack / getTrackBoxDetails', () => {
    const main = info.defaultThreadId;
    const t = model.getTrack({ threadId: main, start: 0, end: info.duration, minWidth: info.duration / 2000 });
    checkTrack(t);
    assert.ok(t.x1.length > 100);
    const frame = [...t.kind.keys()].find(i => t.kind[i] === BoxKind.JsFrame);
    const d = model.getTrackBoxDetails(main, t.boxId[frame]);
    assert.ok(isPlainObject(d));
    for (const k of ['boxId', 'threadId', 'kind', 'category', 'start', 'duration', 'selfTime', 'depth']) assert.equal(typeof d[k], 'number', k);
    assert.equal(d.kind, BoxKind.JsFrame);
    assert.equal(d.locationId, t.locationId[frame]);
    assert.equal(d.stack.length, d.depth + 1);
    assert.deepEqual(Object.keys(d.stack[0]).sort(), ['boxId', 'kind', 'name']);
    const long = [...t.flags.keys()].find(i => t.flags[i] & 1);
    const ld = model.getTrackBoxDetails(main, t.boxId[long]);
    assert.match(ld.warning, /^Long task took/);
    assert.equal(typeof ld.traceCategory, 'string');
    assert.ok(ld.args === undefined || Array.isArray(ld.args));
    const layout = [...t.nameIndex.keys()].find(i => t.names[t.nameIndex[i]] === 'Layout');
    const layoutDetails = model.getTrackBoxDetails(main, t.boxId[layout]);
    assert.ok(layoutDetails.args.every(a => typeof a.key === 'string' && typeof a.value === 'string'));
    assert.equal(model.getTrackBoxDetails(main, 0xffffffff), null);
    assert.throws(() => model.getTrack({ threadId: 1e6, start: 0, end: 1, minWidth: 0 }));
  });

  it('getSummary / getActivity', () => {
    const main = info.threads[info.defaultThreadId];
    const s = model.getSummary(0, info.duration, main.id);
    assert.ok(s.categories instanceof Float64Array);
    assert.equal(s.categories.length, TraceCategoryCount);
    assert.equal(s.threadId, main.id);
    const busy = s.categories.reduce((a, v, i) => (i === 7 ? a : a + v), 0);
    assert.ok(Math.abs(busy - main.busyTime) < 1e-6 * main.busyTime);
    for (const e of s.topEvents) assert.deepEqual(Object.keys(e).sort(), ['category', 'count', 'name', 'selfTime']);
    const all = model.getSummary(0, info.duration);
    assert.ok(!('threadId' in all));
    const a = model.getActivity(main.id, 0, info.duration, 100);
    assert.ok(a.values instanceof Float32Array);
    assert.equal(a.values.length, 100 * TraceCategoryCount);
    assert.equal(a.categoryCount, TraceCategoryCount);
    assert.ok(a.values.every(v => v >= 0 && v <= 1));
  });

  it('callTree handles and getCallTreeInfo', () => {
    const main = info.defaultThreadId;
    const ctInfo = model.getCallTreeInfo(main);
    assert.equal(ctInfo.kind, 'cpuprofile');
    assert.ok(ctInfo.locations.lineNumber instanceof Int32Array);
    const half = model.getCallTreeInfo(main, 0, info.duration / 2);
    assert.ok(half.total < ctInfo.total);
    assert.deepEqual(half.locations.functionName, ctInfo.locations.functionName, 'same location table');
    // Per-client handles: independent filters on shared data.
    const a = model.callTree(main);
    const b = model.callTree(main);
    a.setFilter({ type: 'compare', property: 'function', op: '=', value: 'fib', caseSensitive: true });
    const ra = a.getChildren(0, -1, 1, 0, 100);
    const rb = b.getChildren(0, -1, 1, 0, 100);
    assert.ok(ra.rows.every(r => typeof r.matches === 'boolean'));
    assert.ok(rb.rows.every(r => !('matches' in r)));
    a.free();
    assert.ok(b.getChildren(1, -1, 0, 0, 5).rows.length > 0, 'freeing one handle keeps the shared data');
    b.free();
    const noSamples = info.threads.find(t => !t.hasSamples);
    assert.throws(() => model.callTree(noSamples.id));
  });

  it('aggregates narrow boxes; getThreadLocations; open-ended call trees', () => {
    const main = info.defaultThreadId;
    const t = model.getTrack({ threadId: main, start: 0, end: info.duration, minWidth: info.duration / 100 });
    checkTrack(t);
    const runs = [...t.flags.keys()].filter(i => t.flags[i] & 8);
    assert.ok(runs.length > 0);
    for (const i of runs) {
      assert.ok(t.boxId[i] >= 0x80000000);
      assert.equal(t.kind[i], BoxKind.Event);
      assert.match(t.names[t.nameIndex[i]], /^\(\d+ (events|JS frames)\)$/);
    }
    const d = model.getTrackBoxDetails(main, t.boxId[runs[0]]);
    assert.equal(d.boxId, t.boxId[runs[0]]);
    assert.equal(d.start, t.x1[runs[0]]);
    assert.ok(d.args.length >= 2);
    const locations = model.getThreadLocations(main);
    assert.ok(locations.lineNumber instanceof Int32Array);
    assert.deepEqual(locations.functionName, model.getCallTreeInfo(main).locations.functionName);
    const noSamples = info.threads.find(x => !x.hasSamples);
    assert.equal(model.getThreadLocations(noSamples.id).functionName.length, 0);
    const open = model.getCallTreeInfo(main, undefined, info.duration / 2);
    assert.ok(Number.isFinite(open.total) && open.total > 0);
    assert.equal(open.total, model.getCallTreeInfo(main, 0, info.duration / 2).total);
    assert.ok(Number.isFinite(model.getCallTreeInfo(main, info.duration / 2, undefined).total));
    // CPU flame aggregates use the same id bit and an `aggregate` mask.
    const tree = model.callTree(main);
    const ct = tree.getInfo();
    const f = tree.getFlame({ mode: 0, start: 0, end: ct.total, minWidth: ct.total / 50 });
    assert.ok(f.aggregate instanceof Uint8Array && f.aggregate.length === f.x1.length);
    const k = f.aggregate.indexOf(1);
    assert.ok(k >= 0 && f.boxId[k] >= 0x80000000);
    assert.equal(tree.getFlameBoxDetails(0, f.boxId[k]), null);
    tree.free();
  });

  it('setFilter flags matches per handle', () => {
    const main = info.defaultThreadId;
    const other = model.share();
    const r = model.setFilter({ type: 'text', value: 'layout', regex: false, caseSensitive: false });
    assert.deepEqual(Object.keys(r), ['matchCount']);
    assert.ok(r.matchCount >= 2);
    const t = model.getTrack({ threadId: main, start: 0, end: info.duration, minWidth: 0 });
    const matched = [...t.flags.keys()].filter(i => t.flags[i] & 4).map(i => t.names[t.nameIndex[i]]);
    assert.ok(matched.length > 0 && matched.every(n => /layout/i.test(n)));
    const o = other.getTrack({ threadId: main, start: 0, end: info.duration, minWidth: 0 });
    assert.ok(o.flags.every(f => !(f & 4)));
    assert.throws(() => model.setFilter({ type: 'text', value: '(', regex: true, caseSensitive: true }));
    assert.deepEqual(model.setFilter(null), { matchCount: 0 });
    other.free();
  });
});

describe('other trace formats', () => {
  it('node trace', () => {
    const m = TraceModel.fromBytes(fixture('node-trace.json'));
    const info = m.getInfo();
    checkInfo(info);
    assert.equal(info.source, 'node');
    assert.ok(info.threads.every(t => t.kind === 'node'));
    checkTrack(m.getTrack({ threadId: info.defaultThreadId, start: 0, end: info.duration, minWidth: 0 }));
  });

  it('legacy array trace', () => {
    const m = TraceModel.fromBytes(fixture('chrome-array.json'));
    const info = m.getInfo();
    checkInfo(info);
    assert.equal(info.threads[info.defaultThreadId].kind, 'main');
  });
});

describe('untrusted input', () => {
  it('rejects or tolerates corrupt input without trapping', () => {
    const base = fixture('chrome-array.json');
    let seed = 12345;
    const rand = n => {
      seed = (seed * 1103515245 + 12345) & 0x7fffffff;
      return seed % n;
    };
    for (let i = 0; i < 60; i++) {
      const bytes = new Uint8Array(base.subarray(0, rand(base.length)));
      for (let k = 0; k < 4; k++) bytes[rand(bytes.length || 1)] = rand(256);
      try {
        const m = TraceModel.fromBytes(bytes);
        const info = m.getInfo();
        for (const t of info.threads) {
          m.getTrack({ threadId: t.id, start: -1e308, end: 1e308, minWidth: 0 });
          m.getSummary(0, info.duration, t.id);
          m.getActivity(t.id, 0, info.duration, 1e9);
        }
        m.free();
      } catch (e) {
        assert.ok(e instanceof Error);
      }
    }
    // ('[' alone is accepted: an empty, unterminated chrome://tracing array.)
    for (const bad of ['', '{', '{"traceEvents":7}', '\x1f\x8bxx', '{"traceEvents":[1 2]}']) {
      assert.throws(() => TraceModel.fromBytes(new TextEncoder().encode(bad)));
    }
    const p = new TraceParser();
    assert.throws(() => p.write(new TextEncoder().encode('{"traceEvents":[1 2')));
    assert.throws(() => p.write(new TextEncoder().encode(']}')), /already failed/);
    // Deeply nested args and huge declared values.
    const deep = `[{"name":"X","ph":"X","pid":1,"tid":1,"ts":1,"dur":5,"args":${'['.repeat(50000)}${']'.repeat(50000)}},` +
      '{"name":"RunTask","ph":"X","pid":1,"tid":1,"ts":1e308,"dur":1e308}]';
    const m = TraceModel.fromBytes(new TextEncoder().encode(deep));
    m.getInfo();
    // The instance still works afterwards.
    assert.equal(TraceModel.fromBytes(fixture('node-trace.json')).getInfo().source, 'node');
    assert.ok(wasm.memory.buffer.byteLength > 0);
  });
});
