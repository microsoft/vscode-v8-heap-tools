// Generates performance trace fixtures (Trace Event Format) for tests and the
// playground. Dependency-free; needs Node >= 22 (global WebSocket) and, for the
// Chrome traces, a Chromium-based browser.
//
//   node fixtures/generate-trace.mjs              chrome-page.json.gz, chrome-array.json, node-trace.json(.gz)
//   node fixtures/generate-trace.mjs chrome       only the Chrome traces
//   node fixtures/generate-trace.mjs node         only the Node.js trace
//   node fixtures/generate-trace.mjs huge-trace [--copies N]
//                                                 fixtures/huge-trace.json (~500 MB, gitignored), made by
//                                                 repeating chrome-page.json.gz N times along the time axis
//
// The browser is taken from $CHROME, else the newest Playwright Chromium
// (PLAYWRIGHT_BROWSERS_PATH or the default cache), else a system Chrome/Edge.
import { spawn, spawnSync } from 'node:child_process';
import * as fs from 'node:fs';
import { createServer } from 'node:http';
import { homedir, tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as zlib from 'node:zlib';

const dir = dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const what = args.find(a => !a.startsWith('--')) ?? 'all';
const sleep = ms => new Promise(r => setTimeout(r, ms));

// The categories the DevTools Performance panel records with
// (devtools-frontend TimelineController#categoriesForRecording:
// Trace.Types.Events.DefaultCategories + OptionalCategories.JsSampling), plus
// `latencyInfo`, which older DevTools versions also recorded.
const CATEGORIES = [
  'blink.console',
  'blink.user_timing',
  'loading',
  'devtools.timeline',
  'disabled-by-default-devtools.target-rundown',
  'disabled-by-default-devtools.timeline.frame',
  'disabled-by-default-devtools.timeline.stack',
  'disabled-by-default-devtools.timeline',
  'disabled-by-default-devtools.v8-source-rundown-sources',
  'disabled-by-default-devtools.v8-source-rundown',
  'disabled-by-default-layout_shift.debug',
  'disabled-by-default-v8.inspector',
  'disabled-by-default-v8.cpu_profiler.hires',
  'disabled-by-default-lighthouse',
  'v8.execute',
  'v8',
  'cppgc',
  'navigation',
  'rail',
  'disabled-by-default-v8.cpu_profiler',
  'latencyInfo',
];

// ---------------------------------------------------------------------------
// Browser discovery and a minimal CDP client
// ---------------------------------------------------------------------------

function findChrome() {
  if (process.env.CHROME) {
    return process.env.CHROME;
  }
  const win = process.platform === 'win32';
  const mac = process.platform === 'darwin';
  const cache =
    process.env.PLAYWRIGHT_BROWSERS_PATH ||
    (win
      ? join(process.env.LOCALAPPDATA || '', 'ms-playwright')
      : mac
        ? join(homedir(), 'Library', 'Caches', 'ms-playwright')
        : join(homedir(), '.cache', 'ms-playwright'));
  const candidates = [];
  if (fs.existsSync(cache)) {
    // Prefer the headless shell: it has no browser UI renderers, so traces are smaller.
    const byVersion = (a, b) => Number(b.split('-').pop()) - Number(a.split('-').pop());
    const entries = fs.readdirSync(cache);
    for (const v of entries.filter(d => /^chromium_headless_shell-\d+$/.test(d)).sort(byVersion)) {
      candidates.push(
        join(cache, v, 'chrome-headless-shell-win64', 'chrome-headless-shell.exe'),
        join(cache, v, 'chrome-win', 'headless_shell.exe'),
        join(cache, v, 'chrome-headless-shell-linux64', 'chrome-headless-shell'),
        join(cache, v, 'chrome-linux', 'headless_shell'),
        join(cache, v, 'chrome-headless-shell-mac-arm64', 'chrome-headless-shell'),
        join(cache, v, 'chrome-headless-shell-mac-x64', 'chrome-headless-shell'),
      );
    }
    const versions = entries.filter(d => /^chromium-\d+$/.test(d)).sort(byVersion);
    for (const v of versions) {
      candidates.push(
        join(cache, v, 'chrome-win64', 'chrome.exe'),
        join(cache, v, 'chrome-win', 'chrome.exe'),
        join(cache, v, 'chrome-linux64', 'chrome'),
        join(cache, v, 'chrome-linux', 'chrome'),
        join(cache, v, 'chrome-mac-arm64', 'Chromium.app', 'Contents', 'MacOS', 'Chromium'),
        join(cache, v, 'chrome-mac', 'Chromium.app', 'Contents', 'MacOS', 'Chromium'),
      );
    }
  }
  if (win) {
    for (const base of [process.env['PROGRAMFILES(X86)'], process.env.PROGRAMFILES, process.env.LOCALAPPDATA]) {
      if (base) {
        candidates.push(
          join(base, 'Google', 'Chrome', 'Application', 'chrome.exe'),
          join(base, 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
        );
      }
    }
  } else if (mac) {
    candidates.push(
      '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
      '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
      '/Applications/Chromium.app/Contents/MacOS/Chromium',
    );
  } else {
    for (const name of ['google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser', 'microsoft-edge']) {
      const r = spawnSync('which', [name], { encoding: 'utf8' });
      if (r.status === 0) {
        candidates.push(r.stdout.trim());
      }
    }
  }
  const found = candidates.find(c => c && fs.existsSync(c));
  if (!found) {
    throw new Error('No Chromium-based browser found. Set CHROME=<path to chrome executable>.');
  }
  return found;
}

async function launchBrowser() {
  const exe = findChrome();
  const profile = fs.mkdtempSync(join(tmpdir(), 'trace-gen-'));
  const child = spawn(
    exe,
    [
      /headless|shell/i.test(exe) ? '--headless' : '--headless=new',
      '--remote-debugging-port=0',
      `--user-data-dir=${profile}`,
      '--no-first-run',
      '--no-default-browser-check',
      '--window-size=1200,800',
      'about:blank',
    ],
    { stdio: 'ignore' },
  );
  const portFile = join(profile, 'DevToolsActivePort');
  for (let i = 0; i < 200 && !fs.existsSync(portFile); i++) {
    await sleep(50);
  }
  await sleep(50);
  const [port, path] = fs.readFileSync(portFile, 'utf8').trim().split('\n');
  const ws = new WebSocket(`ws://127.0.0.1:${port}${path}`);
  await new Promise((resolve, reject) => {
    ws.onopen = resolve;
    ws.onerror = reject;
  });
  let nextId = 1;
  const pending = new Map();
  const listeners = new Map();
  ws.onmessage = ({ data }) => {
    const msg = JSON.parse(data);
    if (msg.id && pending.has(msg.id)) {
      const { resolve, reject } = pending.get(msg.id);
      pending.delete(msg.id);
      msg.error ? reject(new Error(`${msg.error.message} (${msg.error.code})`)) : resolve(msg.result);
    } else if (msg.method) {
      for (const fn of listeners.get(msg.method) ?? []) {
        fn(msg.params, msg.sessionId);
      }
    }
  };
  const cdp = {
    exe,
    send(method, params = {}, sessionId) {
      const id = nextId++;
      ws.send(JSON.stringify({ id, method, params, sessionId }));
      return new Promise((resolve, reject) => pending.set(id, { resolve, reject }));
    },
    once(method, filter = () => true) {
      return new Promise(resolve => {
        const fn = (params, sessionId) => {
          if (filter(params, sessionId)) {
            listeners.get(method).delete(fn);
            resolve(params);
          }
        };
        if (!listeners.has(method)) {
          listeners.set(method, new Set());
        }
        listeners.get(method).add(fn);
      });
    },
    async close() {
      try {
        await cdp.send('Browser.close');
      } catch {
        // already gone
      }
      ws.close();
      await new Promise(r => (child.exitCode !== null ? r() : child.once('exit', r)));
      fs.rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
    },
  };
  return cdp;
}

// ---------------------------------------------------------------------------
// The page under test
// ---------------------------------------------------------------------------

const PAGE = `<!doctype html>
<html><head><meta charset="utf-8"><title>Trace fixture</title>
<style>
  body { font: 14px sans-serif; margin: 20px; }
  #box { width: 120px; height: 40px; background: #4a90d9; transition: none; }
  .tile { display: inline-block; width: 30px; height: 30px; margin: 2px; background: hsl(var(--h), 70%, 60%); }
  .tile.on { transform: rotate(10deg); box-shadow: 0 0 6px #333; }
  #list div { padding: 2px; border-bottom: 1px solid #ddd; }
</style></head>
<body>
  <h1>Trace fixture page</h1>
  <button id="go" style="width:160px;height:50px">Do work</button>
  <input id="text" style="width:200px;height:30px" placeholder="type here">
  <div id="box">box</div>
  <div id="tiles"></div>
  <div id="list"></div>
  <script src="app.js"></script>
</body></html>`;

const APP = `'use strict';
function fib(n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
function busy(ms) { const end = performance.now() + ms; let x = 0; while (performance.now() < end) x += fib(12); return x; }

performance.mark('app-start');
console.timeStamp('app-start-stamp');

const tiles = document.getElementById('tiles');
for (let i = 0; i < 120; i++) {
  const t = document.createElement('div');
  t.className = 'tile';
  t.style.setProperty('--h', String((i * 37) % 360));
  tiles.appendChild(t);
}

// Heavy recursive JS inside a timer, wrapped in user timing marks/measures.
setTimeout(function heavyRecursion() {
  performance.mark('fib-start');
  fib(27);
  performance.mark('fib-end');
  performance.measure('fib(27)', 'fib-start', 'fib-end');
}, 60);

// A chain of microtasks.
setTimeout(function microtaskChain() {
  let p = Promise.resolve(0);
  for (let i = 0; i < 300; i++) p = p.then(v => v + fib(11));
  p.then(v => console.timeStamp('microtasks-done'));
}, 160);

// Layout thrashing: interleaved style writes and layout reads (forced reflows).
setTimeout(function layoutThrash() {
  console.time('thrash');
  const box = document.getElementById('box');
  for (let i = 0; i < 400; i++) {
    box.style.width = (100 + (i % 60)) + 'px';
    void box.offsetHeight;
  }
  console.timeEnd('thrash');
  performance.measure('thrash', { start: performance.now() - 5, duration: 5 });
}, 260);

// Style recalcs and paints: animate tiles in rAF for a while.
let frames = 0;
requestAnimationFrame(function animate() {
  const all = tiles.children;
  for (let i = frames % 4; i < all.length; i += 4) all[i].classList.toggle('on');
  if (++frames < 60) requestAnimationFrame(animate);
});

// A dedicated worker doing CPU work.
const worker = new Worker('worker.js');
worker.onmessage = e => { document.getElementById('box').textContent = 'worker ' + e.data; };
setTimeout(() => worker.postMessage(29), 100);

// One long task (> 200ms).
setTimeout(function longTask() {
  performance.mark('long-task-start');
  busy(260);
  performance.measure('long task', 'long-task-start');
}, 600);

// Allocation churn, so the trace contains GC events.
setTimeout(function allocate() {
  let keep = [];
  for (let i = 0; i < 200000; i++) {
    keep.push({ i, s: 'item ' + i, a: [i, i + 1, i + 2] });
    if (keep.length > 50000) keep = [];
  }
}, 450);

// Input handlers (EventTiming interactions).
let clicks = 0;
document.getElementById('go').addEventListener('click', function onClick() {
  busy(80);
  const list = document.getElementById('list');
  const row = document.createElement('div');
  row.textContent = 'click ' + (++clicks);
  list.prepend(row);
  void list.offsetHeight;
});
document.getElementById('text').addEventListener('keydown', function onKeyDown(e) {
  busy(25);
  document.getElementById('box').textContent = 'key ' + e.key;
});
document.getElementById('text').addEventListener('input', function onInput() {
  busy(10);
});
`;

const WORKER = `'use strict';
function fib(n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
function work(n) { let total = 0; for (let i = 0; i < 3; i++) total += fib(n - i); return total; }
onmessage = e => postMessage(work(e.data));
`;

function serve() {
  const files = {
    '/': ['text/html', PAGE],
    '/app.js': ['text/javascript', APP],
    '/worker.js': ['text/javascript', WORKER],
  };
  const server = createServer((req, res) => {
    const f = files[req.url];
    if (!f) {
      res.writeHead(404).end();
      return;
    }
    res.writeHead(200, { 'content-type': f[0], 'cache-control': 'no-store' }).end(f[1]);
  });
  return new Promise(resolve =>
    server.listen(0, '127.0.0.1', () => resolve({ server, url: `http://127.0.0.1:${server.address().port}/` })),
  );
}

// ---------------------------------------------------------------------------
// Recording
// ---------------------------------------------------------------------------

/** Writes a trace the way DevTools saves it: metadata first, one event per line. */
function devtoolsFormat(metadata, events) {
  return `{"metadata": ${JSON.stringify(metadata, null, 2)},\n"traceEvents": [\n${events
    .map(e => '  ' + JSON.stringify(e))
    .join(',\n')}\n]}\n`;
}

async function recordChrome() {
  const { server, url } = await serve();
  const cdp = await launchBrowser();
  console.log(`browser: ${cdp.exe}`);
  try {
    const { targetId } = await cdp.send('Target.createTarget', { url: 'about:blank' });
    const { sessionId } = await cdp.send('Target.attachToTarget', { targetId, flatten: true });
    await cdp.send('Page.enable', {}, sessionId);
    await cdp.send('Runtime.enable', {}, sessionId);

    const recordingStart = Date.now();
    // Like DevTools, trace through the page target's session: that is what makes
    // Chrome emit TracingStartedInBrowser with the page's frame tree.
    await cdp.send(
      'Tracing.start',
      {
        transferMode: 'ReturnAsStream',
        streamFormat: 'json',
        traceConfig: { recordMode: 'recordUntilFull', includedCategories: CATEGORIES, excludedCategories: ['*'] },
      },
      sessionId,
    );
    const loaded = cdp.once('Page.loadEventFired', (_, s) => s === sessionId);
    await cdp.send('Page.navigate', { url }, sessionId);
    await loaded;

    const center = async selector => {
      const { result } = await cdp.send(
        'Runtime.evaluate',
        {
          expression: `JSON.stringify((r => ({x: r.x + r.width / 2, y: r.y + r.height / 2}))(document.querySelector('${selector}').getBoundingClientRect()))`,
          returnByValue: true,
        },
        sessionId,
      );
      return JSON.parse(result.value);
    };
    const click = async ({ x, y }) => {
      for (const type of ['mouseMoved', 'mousePressed', 'mouseReleased']) {
        await cdp.send('Input.dispatchMouseEvent', { type, x, y, button: type === 'mouseMoved' ? 'none' : 'left', clickCount: 1 }, sessionId);
      }
    };
    const key = async ch => {
      const code = 'Key' + ch.toUpperCase();
      const vk = ch.toUpperCase().charCodeAt(0);
      await cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', key: ch, code, text: ch, windowsVirtualKeyCode: vk }, sessionId);
      await cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', key: ch, code, windowsVirtualKeyCode: vk }, sessionId);
    };

    await sleep(300);
    const button = await center('#go');
    await click(button);
    await sleep(250);
    await click(button);
    await sleep(200);
    await click(await center('#text'));
    for (const ch of 'abc') {
      await sleep(120);
      await key(ch);
    }
    await sleep(Math.max(0, 2600 - (Date.now() - recordingStart)));

    const complete = cdp.once('Tracing.tracingComplete');
    await cdp.send('Tracing.end', {}, sessionId);
    const { stream } = await complete;
    let text = '';
    for (;;) {
      const chunk = await cdp.send('IO.read', { handle: stream, size: 1 << 20 }, sessionId);
      text += chunk.base64Encoded ? Buffer.from(chunk.data, 'base64').toString('utf8') : chunk.data;
      if (chunk.eof) {
        break;
      }
    }
    await cdp.send('IO.close', { handle: stream }, sessionId);
    const parsed = JSON.parse(text);
    const events = Array.isArray(parsed) ? parsed : parsed.traceEvents;
    const metadata = {
      source: 'DevTools',
      startTime: new Date(recordingStart).toJSON(),
      dataOrigin: 'TraceEvents',
      hostDPR: 1,
    };
    return { metadata, events };
  } finally {
    await cdp.close();
    server.close();
  }
}

function writeFixture(name, text) {
  const path = join(dir, name);
  if (name.endsWith('.gz')) {
    fs.writeFileSync(path, zlib.gzipSync(text, { level: 9 }));
  } else {
    fs.writeFileSync(path, text);
  }
  console.log(`${name}: ${(fs.statSync(path).size / 1024).toFixed(0)} KB (${(text.length / 1024).toFixed(0)} KB uncompressed)`);
}

/**
 * A small legacy plain-array trace: the metadata events plus everything on
 * the page's main renderer thread during the long task.
 */
function arrayVariant(events) {
  const mainPids = new Set(
    events.filter(e => e.name === 'TracingStartedInBrowser').flatMap(e => (e.args?.data?.frames ?? []).map(f => f.processId)),
  );
  const main = events.find(e => e.ph === 'M' && e.name === 'thread_name' && e.args?.name === 'CrRendererMain' && mainPids.has(e.pid));
  const longTask = events.find(e => e.name === 'RunTask' && main && e.pid === main.pid && e.tid === main.tid && e.dur > 200_000);
  if (!main || !longTask) {
    throw new Error('main thread or long task not found');
  }
  const [from, to] = [longTask.ts - 5_000, longTask.ts + longTask.dur + 5_000];
  return events.filter(
    e =>
      e.ph === 'M' ||
      (e.pid === main.pid &&
        e.tid === main.tid &&
        ((e.ph === 'X' && e.ts >= from && e.ts + (e.dur ?? 0) <= to && (e.dur ?? 0) > 1000) ||
          (e.ph === 'I' && e.ts >= from && e.ts <= to))),
  );
}

async function chrome() {
  const { metadata, events } = await recordChrome();
  const names = new Set(events.map(e => e.name));
  for (const required of ['ProfileChunk', 'EventTiming', 'Layout', 'firstContentfulPaint', 'MarkLoad', 'TimeStamp']) {
    if (!names.has(required)) {
      console.warn(`warning: no ${required} events recorded`);
    }
  }
  writeFixture('chrome-page.json.gz', devtoolsFormat(metadata, events));
  const array = arrayVariant(events);
  writeFixture('chrome-array.json', '[\n' + array.map(e => JSON.stringify(e)).join(',\n') + '\n]\n');
}

// ---------------------------------------------------------------------------
// Node.js
// ---------------------------------------------------------------------------

const NODE_WORKLOAD = `
const { performance } = require('node:perf_hooks');
const fs = require('node:fs');
const self = process.execPath;
function fib(n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
performance.mark('start');
let total = 0;
for (let i = 0; i < 5; i++) total += fib(24);
performance.mark('fib-done');
performance.measure('fib', 'start', 'fib-done');
let pending = 20;
for (let i = 0; i < 20; i++) {
  setTimeout(() => {
    total += fib(18);
    fs.stat(self, () => {
      Promise.resolve().then(() => { total += fib(15); });
      if (--pending === 0) { performance.measure('timers', 'fib-done'); console.log('done', total); }
    });
  }, i * 10);
}
`;

// The categories requested for the Node.js fixture. `node.perf.usertiming`
// adds user timing marks/measures (performance.mark/measure). Note: Node (as
// of v26) emits no Profile/ProfileChunk events for disabled-by-default-v8.cpu_profiler,
// so Node traces have no CPU samples.
const NODE_CATEGORIES = 'v8,node,node.async_hooks,node.perf,node.perf.usertiming,disabled-by-default-v8.cpu_profiler';

function node() {
  const out = fs.mkdtempSync(join(tmpdir(), 'node-trace-'));
  const r = spawnSync(
    process.execPath,
    ['--trace-event-categories', NODE_CATEGORIES, '--trace-event-file-pattern', 'trace.${rotation}.log', '-e', NODE_WORKLOAD],
    // A relative file pattern keeps local paths out of the recorded exec_args.
    { stdio: 'inherit', cwd: out },
  );
  if (r.status !== 0) {
    throw new Error('node workload failed');
  }
  const file = fs.readdirSync(out).find(f => f.startsWith('trace.'));
  const text = fs.readFileSync(join(out, file), 'utf8');
  fs.rmSync(out, { recursive: true, force: true });
  const events = JSON.parse(text).traceEvents;
  const chunks = events.filter(e => e.name === 'ProfileChunk').length;
  console.log(`node: ${events.length} events, ${chunks} ProfileChunk events`);
  writeFixture(text.length > 100 * 1024 ? 'node-trace.json.gz' : 'node-trace.json', text);
}

// ---------------------------------------------------------------------------
// Huge synthetic trace
// ---------------------------------------------------------------------------

/** Repeats chrome-page along the time axis, remapping async/profile ids per copy. */
function hugeTrace() {
  const copiesIndex = args.indexOf('--copies');
  const source = JSON.parse(zlib.gunzipSync(fs.readFileSync(join(dir, 'chrome-page.json.gz'))).toString('utf8'));
  const events = source.traceEvents;
  const timed = events.filter(e => e.ph !== 'M' && e.ts > 0);
  const min = Math.min(...timed.map(e => e.ts));
  const max = Math.max(...timed.map(e => e.ts + (e.dur ?? 0)));
  const span = max - min + 10_000;
  const lines = events.map(e => JSON.stringify(e));
  const size = lines.reduce((a, l) => a + l.length + 2, 0);
  const copies = copiesIndex === -1 ? Math.ceil((500 << 20) / size) : Number(args[copiesIndex + 1]);
  const fd = fs.openSync(join(dir, 'huge-trace.json'), 'w');
  let buf = `{"metadata": ${JSON.stringify(source.metadata)},\n"traceEvents": [\n`;
  let first = true;
  const flush = () => {
    fs.writeSync(fd, buf);
    buf = '';
  };
  const remapId = (id, k) => (typeof id === 'string' ? `${id}-${k}` : id + k * 1e9);
  // CPU profiles continue across copies (DevTools keeps one profile per
  // thread): later copies drop the Profile event and the already declared
  // nodes, and the first delta of a copy spans the gap since the previous one.
  const profileKey = e => `${e.pid}:${e.id}`;
  const profileDeltaSum = new Map();
  for (const e of events) {
    if (e.name === 'ProfileChunk') {
      const sum = (e.args?.data?.timeDeltas ?? []).reduce((a, b) => a + b, 0);
      profileDeltaSum.set(profileKey(e), (profileDeltaSum.get(profileKey(e)) ?? 0) + sum);
    }
  }
  for (let k = 0; k < copies; k++) {
    const firstChunk = new Set();
    for (const e of events) {
      if (k > 0 && (e.ph === 'M' || e.name === 'TracingStartedInBrowser' || e.name === 'Profile')) {
        continue;
      }
      let out = e;
      if (k > 0 && e.name === 'ProfileChunk') {
        const data = structuredClone(e.args.data);
        if (data.cpuProfile) delete data.cpuProfile.nodes;
        if (!firstChunk.has(profileKey(e)) && data.timeDeltas?.length) {
          firstChunk.add(profileKey(e));
          data.timeDeltas[0] += span - profileDeltaSum.get(profileKey(e));
        }
        out = { ...e, ts: e.ts + k * span, args: { ...e.args, data } };
      } else if (k > 0) {
        out = { ...e, ts: e.ts > 0 ? e.ts + k * span : e.ts };
        if (e.id !== undefined) out.id = remapId(e.id, k);
        if (e.id2) out.id2 = Object.fromEntries(Object.entries(e.id2).map(([s, v]) => [s, remapId(v, k)]));
      }
      buf += (first ? '  ' : ',\n  ') + JSON.stringify(out);
      first = false;
      if (buf.length > 1 << 24) flush();
    }
  }
  buf += '\n]}\n';
  flush();
  fs.closeSync(fd);
  console.log(`huge-trace.json: ${copies} copies, ${(fs.statSync(join(dir, 'huge-trace.json')).size / 2 ** 20).toFixed(0)} MB`);
}

if (what === 'huge-trace') {
  hugeTrace();
} else {
  if (what === 'all' || what === 'chrome') {
    await chrome();
  }
  if (what === 'all' || what === 'node') {
    node();
  }
}
