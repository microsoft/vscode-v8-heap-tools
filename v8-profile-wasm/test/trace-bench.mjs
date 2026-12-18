// Measures loading a trace in wasm (streamed in chunks through TraceParser, as
// the TS worker does) and the main queries: time and peak wasm memory.
//   node v8-profile-wasm/test/trace-bench.mjs <file> [chunkMB]
// Loads 3 times and reports the fastest (the machine may be noisy); query times are
// the median of 9 runs after a first, cold one. Wasm memory never shrinks, so its
// final size is the peak.
import { closeSync, openSync, readFileSync, readSync, statSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const pkg = join(here, '..', 'pkg');
const [file, chunkMb = '4'] = process.argv.slice(2);
const mod = await import(pathToFileURL(join(pkg, 'v8_profile_wasm.js')).href);
const wasm = mod.initSync({ module: readFileSync(join(pkg, 'v8_profile_wasm_bg.wasm')) });
const mb = n => (n / 2 ** 20).toFixed(0) + ' MB';
const time = fn => {
  const t = performance.now();
  const r = fn();
  return [r, +(performance.now() - t).toFixed(2)];
};
const median = fn => {
  const xs = Array.from({ length: 9 }, () => time(fn)[1]).sort((a, b) => a - b);
  return xs[4];
};

const load = () => {
  const t0 = performance.now();
  const parser = new mod.TraceParser();
  const chunk = Buffer.alloc(Number(chunkMb) * 2 ** 20);
  const fd = openSync(file, 'r');
  for (let n; (n = readSync(fd, chunk, 0, chunk.length, null)) > 0; ) parser.write(chunk.subarray(0, n));
  closeSync(fd);
  const model = parser.finish();
  return [model, performance.now() - t0];
};
const loads = [];
let model;
for (let i = 0; i < 3; i++) {
  model?.free();
  let ms;
  [model, ms] = load();
  loads.push(Math.round(ms));
}
const loadMs = Math.min(...loads);
const afterLoad = wasm.memory.buffer.byteLength;

const [info, infoMs] = time(() => model.getInfo());
const thread = info.defaultThreadId;
const end = info.duration;
const [, firstTrackMs] = time(() => model.getTrack({ threadId: thread, start: 0, end, minWidth: end / 2000 }));
const trackMs = median(() => model.getTrack({ threadId: thread, start: 0, end, minWidth: end / 2000 }));
const zoomMs = median(() =>
  model.getTrack({ threadId: thread, start: end / 3, end: end / 3 + end / 50, minWidth: end / 50 / 2000 }),
);
const [, summaryMs] = time(() => model.getSummary(0, end));
let summaryWorstMs = 0;
for (let i = 0; i < 20; i++) {
  const a = Math.random() * end;
  const b = a + Math.random() * (end - a);
  summaryWorstMs = Math.max(summaryWorstMs, time(() => model.getSummary(a, b))[1], time(() => model.getSummary(a, b, thread))[1]);
}
const [, activityMs] = time(() => model.getActivity(thread, 0, end, 1000));
let n = 0;
const rangeTreeMs = median(() => {
  // distinct ranges so the cache doesn't answer
  const s = (end / 10) * (n++ % 5);
  model.getCallTreeInfo(thread, s, s + end / 10 + n);
});
const [, fullTreeMs] = time(() => model.getCallTreeInfo(thread));

console.log(
  JSON.stringify({
    file: file.split(/[\\/]/).pop(),
    size: mb(statSync(file).size),
    events: info.eventCount,
    threads: info.threads.length,
    loadMs,
    loadRuns: loads,
    peakWasmLoad: mb(afterLoad),
    peakWasmAfterQueries: mb(wasm.memory.buffer.byteLength),
    rss: mb(process.memoryUsage().rss),
    infoMs,
    firstTrackMs,
    trackMs,
    zoomTrackMs: zoomMs,
    summaryAllMs: summaryMs,
    summaryMainMs: median(() => model.getSummary(0, end, thread)),
    summaryWorstMs,
    activityMs,
    rangeCallTreeMs: rangeTreeMs,
    fullCallTreeMs: fullTreeMs,
  }),
);
