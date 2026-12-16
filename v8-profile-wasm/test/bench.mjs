// Times the call tree bindings in wasm (Node). Build the package first:
//   node v8-profile-wasm/build.mjs && node v8-profile-wasm/test/bench.mjs [profile]
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const pkg = join(here, '..', 'pkg');
const file = process.argv[2] ?? join(here, '..', '..', 'fixtures', 'tsc-large.cpuprofile');
const mod = await import(pathToFileURL(join(pkg, 'v8_profile_wasm.js')).href);
mod.initSync({ module: readFileSync(join(pkg, 'v8_profile_wasm_bg.wasm')) });

const time = (label, fn, runs = 1) => {
  let best = Infinity;
  let result;
  for (let i = 0; i < runs; i++) {
    const start = performance.now();
    result = fn();
    best = Math.min(best, performance.now() - start);
  }
  console.log(`${label.padEnd(44)} ${best.toFixed(2).padStart(8)} ms${runs > 1 ? ` (best of ${runs})` : ''}`);
  return result;
};

const bytes = readFileSync(file);
const heap = file.endsWith('.heapprofile');
const load = () => (heap ? mod.CallTreeModel.fromHeapProfile(bytes) : mod.CallTreeModel.fromCpuProfile(bytes));
time('build model (cold)', load);
time('build model', () => load().free(), 5);
const model = load();
const info = time('getInfo', () => model.getInfo(), 3);
console.log(`  nodes=${info.nodeCount} samples=${info.sampleCount} locations=${info.locations.functionName.length}`);

for (const [name, view] of [['TopDown', 0], ['BottomUp', 1]]) {
  const roots = time(`${name} getChildren roots (first)`, () => model.getChildren(view, -1, 1, 0, 100));
  time(`${name} getChildren roots (other sort)`, () => model.getChildren(view, -1, 0, 0, 100));
  time(`${name} getChildren roots (page 2)`, () => model.getChildren(view, -1, 0, 100, 100), 5);
  let id = roots.rows.find(r => r.childCount > 0).id;
  time(`${name} expand 10 levels (10 calls)`, () => {
    for (let i = 0; i < 10; i++) {
      const kids = model.getChildren(view, id, 1, 0, 100);
      if (!kids.rows.length) break;
      id = kids.rows[0].id;
    }
  });
}

for (const [name, mode] of info.hasTimeline ? [['Chronological', 0], ['LeftHeavy', 1]] : [['LeftHeavy', 1]]) {
  const q = { mode, start: 0, end: info.total, minWidth: info.total / 2000 };
  time(`${name} getFlame 2000px (first, builds boxes)`, () => model.getFlame(q));
  const f = time(`${name} getFlame 2000px`, () => model.getFlame(q), 10);
  console.log(`  boxes=${f.x1.length} maxDepth=${f.maxDepth}`);
  time(`${name} getFlame 10% zoom`, () => model.getFlame({ ...q, start: info.total * 0.4, end: info.total * 0.5, minWidth: info.total / 20000 }), 10);
  time(`${name} getFlameBoxDetails`, () => model.getFlameBoxDetails(mode, f.boxId[f.boxId.length - 1]), 10);
}

const filter = { type: 'text', value: 'check', regex: false, caseSensitive: false };
const { matchCount } = time('setFilter (text)', () => model.setFilter(filter), 5);
console.log(`  matchCount=${matchCount}`);
time('TopDown getChildren roots (filtered)', () => model.getChildren(0, -1, 1, 0, 100));
time('BottomUp getChildren roots (filtered)', () => model.getChildren(1, -1, 1, 0, 100));
time('getFlame 2000px (filtered)', () => model.getFlame({ mode: 1, start: 0, end: info.total, minWidth: info.total / 2000 }), 5);
model.setFilter(null);
const top = model.getChildren(1, -1, 0, 0, 1).rows[0].locationId;
time('getCallers + getCallees', () => [model.getCallers(top, 1, 100), model.getCallees(top, 1, 100)], 5);
time('getLocationStats (all)', () => model.getLocationStats([...info.locations.functionName.keys()]), 3);
time('getAnnotationsForBasename (first)', () => model.getAnnotationsForBasename('checker.ts'));
