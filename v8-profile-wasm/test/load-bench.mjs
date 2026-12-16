// Measures loading a profile in wasm: time and peak wasm memory.
//   node v8-profile-wasm/test/load-bench.mjs <file> [bytes|stream] [chunkMB]
// `bytes` reads the whole file in JS and passes it to fromCpuProfile /
// fromHeapProfile (copied into wasm memory). `stream` feeds chunks to
// CpuProfileParser / HeapProfileParser, so the file never sits in wasm memory.
// Run each mode in a fresh process: wasm memory never shrinks, so its final
// size is the peak.
import { closeSync, openSync, readFileSync, readSync, statSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const pkg = join(here, '..', 'pkg');
const [file, mode = 'bytes', chunkMb = '4'] = process.argv.slice(2);
const mod = await import(pathToFileURL(join(pkg, 'v8_profile_wasm.js')).href);
const wasm = mod.initSync({ module: readFileSync(join(pkg, 'v8_profile_wasm_bg.wasm')) });
const heap = file.endsWith('.heapprofile');
const size = statSync(file).size;
const mb = n => (n / 2 ** 20).toFixed(0) + ' MB';
const before = wasm.memory.buffer.byteLength;

const t0 = performance.now();
let model;
let readMs = 0;
if (mode === 'bytes') {
  const bytes = readFileSync(file);
  readMs = performance.now() - t0;
  model = heap ? mod.CallTreeModel.fromHeapProfile(bytes) : mod.CallTreeModel.fromCpuProfile(bytes);
} else {
  const parser = heap ? new mod.HeapProfileParser() : new mod.CpuProfileParser();
  const chunk = Buffer.alloc(Number(chunkMb) * 2 ** 20);
  const fd = openSync(file, 'r');
  for (let n; (n = readSync(fd, chunk, 0, chunk.length, null)) > 0; ) parser.write(chunk.subarray(0, n));
  closeSync(fd);
  model = parser.finish();
}
const loadMs = performance.now() - t0;
const afterLoad = wasm.memory.buffer.byteLength;
const info = model.getInfo();
const t1 = performance.now();
model.getChildren(1, -1, 1, 0, 100);
const buMs = performance.now() - t1;
const t2 = performance.now();
model.getFlame({ mode: 0, start: 0, end: info.total, minWidth: info.total / 2000 });
const flameMs = performance.now() - t2;
const peak = wasm.memory.buffer.byteLength;
console.log(
  JSON.stringify({
    file: file.split(/[\\/]/).pop(),
    mode,
    size: mb(size),
    loadMs: Math.round(loadMs),
    readMs: Math.round(readMs),
    peakWasmLoad: mb(afterLoad),
    peakWasmLoadVsFile: +(afterLoad / size).toFixed(2),
    peakWasmAfterQueries: mb(peak),
    wasmBeforeLoad: mb(before),
    rss: mb(process.memoryUsage().rss),
    nodes: info.nodeCount,
    locations: info.locations.functionName.length,
    firstBottomUpMs: Math.round(buMs),
    firstChronoFlameMs: Math.round(flameMs),
  }),
);