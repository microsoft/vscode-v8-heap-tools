// Runs Chrome DevTools' own heap snapshot processing (JSHeapSnapshot from
// devtools-frontend) over a .heapsnapshot and dumps reference numbers that the
// Rust implementation in v8-heap-parser is tested against.
//
// Usage:
//   node fixtures/devtools-reference.mjs <file.heapsnapshot[.gz]> [out.json[.gz]]
//
// Requirements:
//   - The `chrome-devtools-frontend` npm package, extracted. By default this
//     downloads the pinned version below with `npm pack` into
//     target/devtools. Override with DEVTOOLS_FRONTEND=<path to package dir>.
//   - The `typescript` package, used to transpile the DevTools sources. Set
//     TYPESCRIPT=<path to typescript package dir> if it can't be resolved.
//
// The transpiled DevTools sources are cached in target/devtools/out.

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
  console.error('usage: node fixtures/devtools-reference.mjs <file.heapsnapshot> [out.json]');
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

// Modules replaced with minimal stand-ins so the worker runs in plain Node.
const STUBS = {
  // Only used to format progress strings and UI labels.
  'core/i18n/i18n.ts': `
    const pick = (a, b) => (typeof b === 'string' ? b : a);
    export const i18n = new Proxy({}, {
      get: (_, k) => (String(k).includes('Lazy') ? (a, b) => () => pick(a, b) : pick),
    });
  `,
  // Avoid pulling in CodeMirror; only BalancedJSONTokenizer is needed.
  'core/text_utils/text_utils.ts': `export * as TextUtils from './TextUtils.js';\n`,
};

/** Transpiles the transitive imports of the heap snapshot worker to plain JS. */
function transpile(frontEnd, outDir) {
  const marker = join(outDir, '.done');
  if (fs.existsSync(marker)) {
    return;
  }
  const ts = loadTypescript();
  const seen = new Set();
  const queue = [join(frontEnd, 'entrypoints', 'heap_snapshot_worker', 'HeapSnapshotLoader.ts')];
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
      enqueueImports(file, stub);
      continue;
    }
    if (!fs.existsSync(file)) {
      // Plain JS sources (third_party) are copied as-is.
      const src = fs.readFileSync(file.replace(/\.ts$/, '.js'), 'utf8');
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
const outDir = join(work, 'out');
transpile(frontEnd, outDir);

const workerDir = join(outDir, 'entrypoints', 'heap_snapshot_worker');
const { HeapSnapshotLoader } = await import(pathToFileURL(join(workerDir, 'HeapSnapshotLoader.js')).href);
const { SecondaryInitManager } = await import(pathToFileURL(join(workerDir, 'HeapSnapshot.js')).href);

const origWarn = console.warn;
console.warn = () => {}; // unreachable-node problem reports
const loader = new HeapSnapshotLoader(undefined);
const raw = fs.createReadStream(input, { highWaterMark: 1 << 20 });
const stream = (input.endsWith('.gz') ? raw.pipe(zlib.createGunzip()) : raw).setEncoding('utf8');
for await (const chunk of stream) {
  loader.write(chunk);
}
loader.close();
const channel = new MessageChannel();
new SecondaryInitManager(channel.port2);
const snapshot = await loader.buildSnapshot(channel.port1);
channel.port1.close();
channel.port2.close();
console.warn = origWarn;

// --- dump ----------------------------------------------------------------

const nodeFieldCount = snapshot.nodeFieldCount;
const nodeCount = snapshot.nodeCount;
const node = snapshot.createNode(0);

// Detached DOM nodes, as highlighted by DevTools.
const isDetached = n => (snapshot.flagsOfNode(n) & snapshot.nodeFlags.detachedDOMTreeNode) !== 0;
let detachedCount = 0;
for (let i = 0; i < nodeCount; i++) {
  node.nodeIndex = i * nodeFieldCount;
  if (isDetached(node)) detachedCount++;
}

const aggregates = snapshot.aggregatesWithFilter({});
const classGroups = Object.values(aggregates)
  .map(a => ({
    name: a.name,
    count: a.count,
    selfSize: a.self,
    retainedSize: a.maxRet,
    distance: a.distance,
  }))
  .sort(
    (a, b) =>
      b.retainedSize - a.retainedSize ||
      b.selfSize - a.selfSize ||
      b.count - a.count ||
      (a.name < b.name ? -1 : a.name > b.name ? 1 : 0),
  );

const containment = snapshot.containmentEdgesFilter();
const retaining = snapshot.retainingEdgesFilter();

function describeNode(ordinal) {
  const n = snapshot.createNode(ordinal * nodeFieldCount);
  const edges = [];
  for (let it = n.edges(); it.hasNext(); it.next()) {
    const e = it.item();
    if (!containment(e)) continue;
    edges.push({ name: e.name(), type: e.type(), toId: e.node().id() });
  }
  let retainers = 0;
  for (let it = n.retainers(); it.hasNext(); it.next()) {
    if (retaining(it.item())) retainers++;
  }
  return {
    ordinal,
    id: n.id(),
    name: n.name(),
    className: n.className(),
    type: n.type(),
    selfSize: n.selfSize(),
    retainedSize: n.retainedSize(),
    distance: n.distance(),
    dominatorId: snapshot.createNode(n.dominatorIndex()).id(),
    detachedness: n.detachedness(),
    detached: isDetached(n),
    edgeCount: edges.length,
    edges: edges.slice(0, 20),
    retainerCount: retainers,
  };
}

// A deterministic sample of nodes, plus the largest retainers and some detached nodes.
const sampled = new Set([snapshot.rootNodeIndex / nodeFieldCount]);
const step = Math.max(1, Math.floor(nodeCount / 60));
for (let i = 0; i < nodeCount; i += step) sampled.add(i);
const bySize = Array.from({ length: nodeCount }, (_, i) => i).sort(
  (a, b) => snapshot.retainedSizes[b] - snapshot.retainedSizes[a] || a - b,
);
for (const o of bySize.slice(0, 20)) sampled.add(o);
for (let i = 0; i < nodeCount && sampled.size < 120; i++) {
  node.nodeIndex = i * nodeFieldCount;
  if (isDetached(node)) sampled.add(i);
}

const result = {
  generator: `chrome-devtools-frontend@${DEVTOOLS_VERSION}`,
  nodeCount,
  edgeCount: snapshot.containmentEdges.length / snapshot.edgeFieldsCount,
  rootIndex: snapshot.rootNodeIndex / nodeFieldCount,
  totalSize: snapshot.totalSize,
  detachedCount,
  classGroups,
  nodes: [...sampled].sort((a, b) => a - b).map(describeNode),
};

const json = JSON.stringify(result, null, 1);
if (output) {
  const text = json + '\n';
  fs.writeFileSync(output, output.endsWith('.gz') ? zlib.gzipSync(text, { level: 9 }) : text);
} else {
  process.stdout.write(json + '\n');
}
