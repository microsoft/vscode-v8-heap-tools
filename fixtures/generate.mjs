// Generates realistic fixtures for tests/playground. Run: node fixtures/generate.mjs
import { Session } from 'node:inspector/promises';
import { writeFileSync } from 'node:fs';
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

await cpu('small.cpuprofile', 1, 100);
await cpu('large.cpuprofile', 25, 50);
await heapProfile('small.heapprofile', 1);
await heapProfile('large.heapprofile', 10);
for (let i = 0; i < 40; i++) retained.push(buildTree(5, 5));
writeHeapSnapshot(join(dir, 'medium.heapsnapshot'));
session.disconnect();
console.log('done');
