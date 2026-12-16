// Builds the wasm package into ./pkg using cargo + wasm-bindgen (--target web).
// The `web` target exposes `initSync({ module })`, which works in Node worker
// threads, browser Web Workers and the playground alike.
import { execSync } from 'node:child_process';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, '..');
const profile = process.argv.includes('--dev') ? 'dev' : 'release';
const outDir = profile === 'dev' ? 'debug' : 'release';
const run = cmd => execSync(cmd, { stdio: 'inherit', cwd: root });

run(`cargo build -p v8-profile-wasm --target wasm32-unknown-unknown --profile ${profile}`);
run(
  `wasm-bindgen --target web --out-dir ${join(here, 'pkg')} ` +
    join(root, 'target', 'wasm32-unknown-unknown', outDir, 'v8_profile_wasm.wasm'),
);
