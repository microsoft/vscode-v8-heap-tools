// Loads a heap snapshot through the wasm package and reports load time,
// wasm memory and query latencies.
//
//   node v8-profile-wasm/test/heap-bench.mjs fixtures/medium.heapsnapshot
//
// Build the package first with `node v8-profile-wasm/build.mjs`.
import { createReadStream, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const pkg = join(dirname(fileURLToPath(import.meta.url)), '..', 'pkg');
const wasm = await import(pathToFileURL(join(pkg, 'v8_profile_wasm.js')).href);
const exports = wasm.initSync({ module: readFileSync(join(pkg, 'v8_profile_wasm_bg.wasm')) });
const file = process.argv[2];

const time = (label, fn) => {
  const t = performance.now();
  const r = fn();
  console.log(`  ${label}: ${(performance.now() - t).toFixed(1)} ms`);
  return r;
};

const start = performance.now();
const parser = new wasm.HeapSnapshotParser();
let bytes = 0;
for await (const chunk of createReadStream(file, { highWaterMark: 1 << 20 })) {
  parser.write(chunk);
  bytes += chunk.length;
}
const snapshot = parser.finish();
const info = snapshot.getInfo();
console.log(`${file}: ${(bytes / 1e6).toFixed(1)} MB, ${info.nodeCount} nodes, ${info.edgeCount} edges`);
for (const { phase, ms } of snapshot.getTimings()) {
  console.log(`  ${phase.padEnd(32)} ${ms.toFixed(0).padStart(7)} ms`);
}
console.log(`  total load: ${(performance.now() - start).toFixed(0)} ms`);
console.log(`  model memory: ${(snapshot.memoryUsage() / 1e6).toFixed(1)} MB`);
console.log(`  wasm memory: ${(exports.memory.buffer.byteLength / 1e6).toFixed(1)} MB`);

const groups = time('getClassGroups(0, 100, RetainedSize)', () => snapshot.getClassGroups(0, 100, 1));
const biggest = snapshot.getClassGroups(0, 1, 3 /* Count */).rows[0];
console.log(`  largest group: ${biggest.name} x${biggest.count} (of ${groups.total} groups)`);
for (const [name, sort] of [['RetainedSize', 1], ['SelfSize', 0], ['Distance', 4], ['Name', 2]]) {
  time(`getClassMembers ${name} first page`, () => snapshot.getClassMembers(biggest.index, 0, 100, sort));
  time(`getClassMembers ${name} offset 100000`, () => snapshot.getClassMembers(biggest.index, 100000, 100, sort));
  time(`getClassMembers ${name} offset 100100`, () => snapshot.getClassMembers(biggest.index, 100100, 100, sort));
}
const filtered = time('setFilter(text "Array")', () =>
  snapshot.setFilter({ type: 'text', value: 'Array', regex: false, caseSensitive: false }),
);
console.log(`  matchCount: ${filtered.matchCount}`);
time('getClassGroups filtered', () => snapshot.getClassGroups(0, 100, 1));
time('getRetainerGraph', () => snapshot.getRetainerGraph(snapshot.getClassMembers(biggest.index, 0, 1, 1).rows[0].index, 20, 200));
console.log(`  wasm memory after queries: ${(exports.memory.buffer.byteLength / 1e6).toFixed(1)} MB`);
