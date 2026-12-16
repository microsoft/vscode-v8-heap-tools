// Generates fixtures for tests and the playground.
//
//   node fixtures/generate.mjs            gitignored large fixtures: medium.heapsnapshot,
//                                         large.heapprofile, and tsc-large.cpuprofile when
//                                         --tsc <path to typescript/bin/tsc> [--project <tsconfig>] is given
//   node fixtures/generate.mjs small      regenerate the committed small.* fixtures
//   node --max-old-space-size=16384 fixtures/generate.mjs large-heap
//   node fixtures/generate.mjs huge-cpu [--copies N]   fixtures/huge.cpuprofile (from tsc-large)
import { Session } from 'node:inspector/promises';
import { writeFileSync, mkdtempSync, readdirSync, copyFileSync, rmSync, readFileSync, openSync, writeSync, closeSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import { writeHeapSnapshot } from 'node:v8';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const dir = dirname(fileURLToPath(import.meta.url));

// `node --max-old-space-size=16384 fixtures/generate.mjs large-heap` writes
// only fixtures/large.heapsnapshot (~1 GB, gitignored) for memory testing.
if (process.argv.includes('large-heap')) {
  class Item { constructor(i, parent) { this.id = i; this.label = 'item ' + (i % 100000); this.parent = parent; this.tags = [i, i + 1]; } }
  class Bucket { constructor() { this.items = []; this.index = new Map(); } }
  const buckets = [];
  for (let b = 0; b < 2000; b++) {
    const bucket = new Bucket();
    let parent = null;
    for (let i = 0; i < 1500; i++) {
      const item = new Item(b * 1500 + i, parent);
      bucket.items.push(item);
      if (i % 3 === 0) bucket.index.set('k' + i, item);
      parent = i % 50 === 0 ? null : item;
    }
    buckets.push(bucket);
  }
  globalThis.__buckets = buckets;
  writeHeapSnapshot(join(dir, 'large.heapsnapshot'));
  console.log('done');
  process.exit(0);
}

// `node fixtures/generate.mjs huge-cpu [--copies N]` writes fixtures/huge.cpuprofile
// (~470 MB with the default 30 copies, gitignored) for load testing
// (microsoft/vscode#223565). It scales fixtures/tsc-large.cpuprofile: every copy
// gets remapped node ids and its own script urls (so locations are distinct too),
// and the copies' samples run one after the other.
if (process.argv.includes('huge-cpu')) {
  const copiesIndex = process.argv.indexOf('--copies');
  const copies = copiesIndex === -1 ? 30 : Number(process.argv[copiesIndex + 1]);
  const src = JSON.parse(readFileSync(join(dir, 'tsc-large.cpuprofile'), 'utf8'));
  const root = src.nodes.find(n => n.callFrame.functionName === '(root)');
  const stride = Math.max(...src.nodes.map(n => n.id));
  const fd = openSync(join(dir, 'huge.cpuprofile'), 'w');
  let buf = '';
  const out = s => {
    buf += s;
    if (buf.length > 1 << 24) { writeSync(fd, buf); buf = ''; }
  };
  const mapId = (id, k) => (id === root.id ? id : id + k * stride);
  const rootChildren = [];
  for (let k = 0; k < copies; k++) for (const c of root.children) rootChildren.push(mapId(c, k));
  out(`{"nodes":[${JSON.stringify({ ...root, children: rootChildren })}`);
  for (let k = 0; k < copies; k++) {
    for (const n of src.nodes) {
      if (n === root) continue;
      const url = n.callFrame.url.startsWith('file:') ? `${n.callFrame.url}?copy=${k}` : n.callFrame.url;
      const node = { ...n, id: mapId(n.id, k), callFrame: { ...n.callFrame, url } };
      if (n.children) node.children = n.children.map(c => mapId(c, k));
      out(',' + JSON.stringify(node));
    }
  }
  const duration = src.endTime - src.startTime;
  out(`],"startTime":${src.startTime},"endTime":${src.startTime + copies * duration},"samples":[`);
  for (let k = 0; k < copies; k++) out((k ? ',' : '') + src.samples.map(s => mapId(s, k)).join(','));
  out('],"timeDeltas":[');
  for (let k = 0; k < copies; k++) {
    // the first delta of each later copy bridges the end of the previous one
    const lastSample = src.timeDeltas.reduce((a, b) => a + b, 0);
    const deltas = k ? [duration - lastSample + src.timeDeltas[0], ...src.timeDeltas.slice(1)] : src.timeDeltas;
    out((k ? ',' : '') + deltas.join(','));
  }
  out(']}');
  writeSync(fd, buf);
  closeSync(fd);
  console.log('done');
  process.exit(0);
}
const session = new Session();
session.connect();

// A workload with recursion, async, closures, many distinct functions.
function fib(n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
const makers = Array.from({ length: 200 }, (_, i) => new Function('x', `return function f${i}(y){ let s=0; for(let k=0;k<y;k++) s+=Math.sqrt(k*x+${i}); return s; }`)(i));
class Widget { constructor(i) { this.id = i; this.name = 'w' + i; this.children = []; this.data = new Array(i % 50).fill(i); } }
const retained = [];
function buildTree(depth, breadth) { const w = new Widget(depth * breadth); if (depth > 0) for (let i = 0; i < breadth; i++) w.children.push(buildTree(depth - 1, breadth)); return w; }
async function asyncWork(n) { for (let i = 0; i < n; i++) { await new Promise(r => setImmediate(r)); makers[i % makers.length](2000); } }
function workload(scale) {
  for (let i = 0; i < 30 * scale; i++) fib(18);
  for (let i = 0; i < 2000 * scale; i++) makers[i % makers.length](500);
  for (let i = 0; i < 5 * scale; i++) retained.push(buildTree(4, 4));
  const s = []; for (let i = 0; i < 20000 * scale; i++) s.push(JSON.stringify({ i, v: 'x'.repeat(i % 30) }));
  return s.length;
}

async function cpu(name, scale, interval) {
  await session.post('Profiler.enable');
  await session.post('Profiler.setSamplingInterval', { interval });
  await session.post('Profiler.start');
  workload(scale);
  await asyncWork(200 * scale);
  const { profile } = await session.post('Profiler.stop');
  writeFileSync(join(dir, name), JSON.stringify(profile));
}

async function heapProfile(name, scale) {
  await session.post('HeapProfiler.enable');
  await session.post('HeapProfiler.startSampling', { samplingInterval: 1024 });
  workload(scale);
  const { profile } = await session.post('HeapProfiler.stopSampling');
  writeFileSync(join(dir, name), JSON.stringify(profile));
}

if (process.argv.includes('small')) {
  await cpu('small.cpuprofile', 1, 100);
  await heapProfile('small.heapprofile', 1);
} else {
  // A realistic, deep CPU profile: the TypeScript compiler type-checking its own declarations.
  const tscIndex = process.argv.indexOf('--tsc');
  if (tscIndex !== -1) {
    const tsc = process.argv[tscIndex + 1];
    const out = mkdtempSync(join(tmpdir(), 'cpuprof-'));
    const projectIndex = process.argv.indexOf('--project');
    const target = projectIndex !== -1
      ? ['-p', process.argv[projectIndex + 1]]
      : ['--target', 'es2022', '--types', 'node', join(dirname(tsc), '..', 'lib', 'typescript.d.ts')];
    spawnSync(process.execPath, ['--cpu-prof', '--cpu-prof-dir=' + out, '--cpu-prof-interval=100', tsc, '--noEmit', ...target], { stdio: 'inherit' });
    // copy rather than rename: the temp dir may be on another drive/filesystem
    copyFileSync(join(out, readdirSync(out)[0]), join(dir, 'tsc-large.cpuprofile'));
    rmSync(out, { recursive: true, force: true });
  }
  await heapProfile('large.heapprofile', 10);
  for (let i = 0; i < 40; i++) retained.push(buildTree(5, 5));
  writeHeapSnapshot(join(dir, 'medium.heapsnapshot'));
}
session.disconnect();
console.log('done');
