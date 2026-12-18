// Runs Chrome DevTools' own trace engine (models/trace from devtools-frontend)
// over a trace and dumps reference numbers that the Rust implementation in
// v8-profile-parser (src/trace) is compared against.
//
// Usage:
//   node fixtures/devtools-trace-reference.mjs <trace.json[.gz]> [out.json]
//
// Requirements: the same as fixtures/devtools-reference.mjs (the
// chrome-devtools-frontend npm package, downloaded on demand into
// target/devtools, and the `typescript` package to transpile it).

import { execSync } from 'node:child_process';
import * as fs from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, relative } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import * as zlib from 'node:zlib';

const DEVTOOLS_VERSION = '1.0.1763861';

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, '..');
const work = join(root, 'target', 'devtools');

const [input, output] = process.argv.slice(2);
if (!input) {
  console.error('usage: node fixtures/devtools-trace-reference.mjs <trace.json[.gz]> [out.json]');
  process.exit(1);
}

function devtoolsDir() {
  if (process.env.DEVTOOLS_FRONTEND) {
    return process.env.DEVTOOLS_FRONTEND;
  }
  const pkg = join(work, 'package');
  if (!fs.existsSync(join(pkg, 'front_end'))) {
    fs.mkdirSync(work, { recursive: true });
    execSync(`npm pack chrome-devtools-frontend@${DEVTOOLS_VERSION}`, { cwd: work, stdio: 'inherit' });
    execSync(`tar -xzf chrome-devtools-frontend-${DEVTOOLS_VERSION}.tgz`, { cwd: work, stdio: 'inherit' });
  }
  return pkg;
}

function loadTypescript() {
  const candidates = [
    process.env.TYPESCRIPT,
    join(root, 'node_modules', 'typescript'),
    join(root, '..', 'vscode-js-profile-visualizer', 'node_modules', 'typescript'),
  ].filter(Boolean);
  for (const c of candidates) {
    if (fs.existsSync(join(c, 'package.json'))) {
      return createRequire(join(c, 'package.json'))(c);
    }
  }
  return createRequire(import.meta.url)('typescript');
}

const IMPORT_RE = /(?:\bfrom\s*|\bimport\s*\(?\s*)'(\.[^']+)\.js'/g;

// Modules replaced with minimal stand-ins so the engine runs in plain Node.
const STUBS = {
  'core/i18n/i18n.ts': `
    const pick = (a, b) => (typeof b === 'string' ? b : a);
    const fmt = (s, v) => (v ? String(s).replace(/\\{(\\w+)\\}/g, (_, k) => String(v[k])) : s);
    export const i18n = new Proxy({}, {
      get: (_, k) => {
        if (k === 'registerUIStrings') return () => (s, v) => fmt(s, v);
        if (k === 'getLocalizedString' || k === 'getLazilyComputedLocalizedString') return (_, s, v) => () => fmt(s, v);
        if (String(k).includes('Lazy')) return (a, b) => () => pick(a, b);
        return (...args) => args[1] ?? args[0];
      },
    });
    export const TimeUtilities = { millisToString: ms => ms + ' ms', preciseMillisToString: ms => ms + ' ms', formatMicroSecondsAsSeconds: us => us / 1e6 + ' s', formatMicroSecondsTime: us => us + ' us' };
    export const ByteUtilities = { bytesToString: b => b + ' B' };
  `,
  // The npm package doesn't ship the generated CDP protocol module. Enum
  // members are string values equal to their names (Network.ResourcePriority.VeryHigh === 'VeryHigh').
  'generated/protocol.ts': `
    const domain = () => new Proxy({}, { get: (_, e) => new Proxy({}, { get: (_, m) => m }) });
    export const Accessibility = domain(), Animation = domain(), Audits = domain(), CSS = domain(), DOM = domain(),
      Debugger = domain(), Emulation = domain(), Input = domain(), Log = domain(), Network = domain(), Page = domain(),
      Preload = domain(), Runtime = domain(), Security = domain(), Storage = domain(), Target = domain(), Tracing = domain();
  `,
};

function transpile(frontEnd, outDir, entry) {
  const marker = join(outDir, '.done');
  if (fs.existsSync(marker)) {
    return;
  }
  const ts = loadTypescript();
  const seen = new Set();
  const queue = [join(frontEnd, entry)];
  const enqueueImports = (file, src) => {
    for (const m of src.matchAll(IMPORT_RE)) {
      queue.push(join(dirname(file), m[1] + '.ts'));
    }
  };
  while (queue.length) {
    const file = queue.pop();
    if (seen.has(file)) continue;
    seen.add(file);
    const outFile = join(outDir, relative(frontEnd, file)).replace(/\.ts$/, '.js');
    fs.mkdirSync(dirname(outFile), { recursive: true });
    const stub = STUBS[relative(frontEnd, file).replaceAll('\\', '/')];
    if (stub) {
      fs.writeFileSync(outFile, stub);
      continue;
    }
    if (!fs.existsSync(file)) {
      const js = file.replace(/\.ts$/, '.js');
      if (!fs.existsSync(js)) {
        fs.writeFileSync(outFile, 'export {};\n');
        continue;
      }
      const src = fs.readFileSync(js, 'utf8');
      fs.writeFileSync(outFile, src);
      enqueueImports(file, src);
      continue;
    }
    const src = fs.readFileSync(file, 'utf8');
    const { outputText } = ts.transpileModule(src, {
      fileName: file,
      compilerOptions: {
        target: ts.ScriptTarget.ES2022,
        module: ts.ModuleKind.ESNext,
        preserveConstEnums: true,
        isolatedModules: true,
        useDefineForClassFields: true,
      },
    });
    fs.writeFileSync(outFile, outputText);
    enqueueImports(file, src);
  }
  fs.writeFileSync(marker, '');
}

const frontEnd = join(devtoolsDir(), 'front_end');
const outDir = join(work, 'out-trace');
transpile(frontEnd, outDir, join('models', 'trace', 'trace.ts'));

// Minimal browser globals some modules touch at import time.
globalThis.window ??= globalThis;
globalThis.location ??= new URL('devtools://devtools/bundled/devtools_app.html');
globalThis.localStorage ??= { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.self ??= globalThis;

const Trace = await import(pathToFileURL(join(outDir, 'models', 'trace', 'trace.js')).href);

const bytes = fs.readFileSync(input);
const text = (bytes[0] === 0x1f && bytes[1] === 0x8b ? zlib.gunzipSync(bytes) : bytes).toString('utf8');
const json = JSON.parse(text);
const events = Array.isArray(json) ? json : json.traceEvents;
const metadata = Array.isArray(json) ? {} : json.metadata ?? {};

const model = Trace.TraceModel.Model.createWithAllHandlers();
await model.parse(events, { metadata, isFreshRecording: false });
const parsed = model.parsedTrace(0).data ?? model.parsedTrace(0);

const min = parsed.Meta.traceBounds.min;
const rel = ts => ts - min;

// Main thread of the main frame.
let main = null;
for (const [pid, process] of parsed.Renderer.processes) {
  if (!process.isOnMainFrame) continue;
  for (const [tid, thread] of process.threads) {
    if (thread.name === 'CrRendererMain') {
      main = { pid, tid, thread };
    }
  }
}

// Self time per category over the main thread's tree.
const categories = {};
let busy = 0;
if (main) {
  const tree = main.thread.tree;
  const walk = node => {
    const style = Trace.Styles.getEventStyle(node.entry.name);
    const cat = style?.category?.name ?? 'other';
    categories[cat] = (categories[cat] ?? 0) + (node.selfTime ?? 0);
    for (const c of node.children) walk(c);
  };
  for (const r of tree.roots) {
    busy += r.entry.dur ?? 0;
    walk(r);
  }
}

const page = parsed.PageLoadMetrics.allMarkerEvents.map(e => ({ name: e.name, ts: rel(e.ts) }));
const interactions = parsed.UserInteractions.interactionEventsWithNoNesting.map(i => ({
  type: i.type,
  ts: rel(i.ts),
  dur: i.dur,
  inputDelay: i.inputDelay,
  processingDuration: i.mainThreadHandling,
  presentationDelay: i.presentationDelay,
}));
const measures = parsed.UserTimings.performanceMeasures.map(e => ({ name: e.name, ts: rel(e.ts), dur: e.dur }));
const marks = parsed.UserTimings.performanceMarks.map(e => ({ name: e.name, ts: rel(e.ts) }));
const longTasks = [...(parsed.Warnings.perWarning.get('LONG_TASK') ?? [])].map(e => ({ ts: rel(e.ts), dur: e.dur }));
const forcedReflows = (parsed.Warnings.perWarning.get('FORCED_REFLOW') ?? []).length;
const layoutShifts = (parsed.LayoutShifts.clusters ?? []).flatMap(c => c.events).map(e => ({
  ts: rel(e.ts),
  score: e.args.data.weighted_score_delta,
}));
const profileCalls = main ? main.thread.entries.filter(e => e.name === 'ProfileCall').length : 0;

const result = {
  traceBounds: { min, range: parsed.Meta.traceBounds.range },
  mainFrameURL: parsed.Meta.mainFrameURL,
  mainThread: main && { pid: main.pid, tid: main.tid, entries: main.thread.entries.length, profileCalls },
  mainThreadBusy: busy,
  mainThreadCategories: categories,
  pageLoadMarkers: page,
  interactions,
  measures,
  marks,
  longTasks,
  forcedReflows,
  layoutShifts,
};
const out = JSON.stringify(result, null, 2);
if (output) {
  fs.writeFileSync(output, out);
} else {
  console.log(out);
}
