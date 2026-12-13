// Packages a built `xiangqix_engine.wasm` into the release layout consumed by apps.
//
//   node scripts/package-wasm.mjs <wasm-path> <variant: scalar|simd128> [out-dir]
//
// Emits:
//   <out-dir>/xiangqix_engine.wasm         raw module
//   <out-dir>/xiangqix_engine.wasm.br      Brotli q11 (WeChat WXWebAssembly accepts .wasm.br)
//   <out-dir>/wasm.json                    abi/features/sha256/bytes/exports/net pins
//   <out-dir>/sdk/xiangqix_engine_worker.ts
//
// Fails the build when the artifact is outside the size budget or the ABI does not match
// `docs/wasm-abi.json`.
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import { auditWeappMvp } from './audit-mvp.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, '..');

const [wasmArg, variant = 'scalar', outArg] = process.argv.slice(2);
if (!wasmArg) {
  console.error('usage: node scripts/package-wasm.mjs <wasm-path> <scalar|simd128> [out-dir]');
  process.exit(2);
}
if (!['scalar', 'simd128', 'weapp-mvp-i32'].includes(variant)) {
  console.error(`unknown variant: ${variant}`);
  process.exit(2);
}

const outDir = path.resolve(outArg || path.join(repoRoot, 'dist/wasm', variant));
const wasmPath = path.resolve(wasmArg);
const wasm = fs.readFileSync(wasmPath);

// Size budget: the mini-program main package hoists this .wasm.br, so keep it small and fail loudly.
const MAX_RAW_BYTES = 640 * 1024;
const MAX_BROTLI_BYTES = 140 * 1024;
if (wasm.length > MAX_RAW_BYTES) {
  console.error(`[package-wasm] raw ${wasm.length} B exceeds budget ${MAX_RAW_BYTES} B`);
  process.exit(1);
}

const br = zlib.brotliCompressSync(wasm, {
  params: {
    [zlib.constants.BROTLI_PARAM_QUALITY]: 11,
    [zlib.constants.BROTLI_PARAM_SIZE_HINT]: wasm.length,
  },
});
if (br.length > MAX_BROTLI_BYTES) {
  console.error(`[package-wasm] brotli ${br.length} B exceeds budget ${MAX_BROTLI_BYTES} B`);
  process.exit(1);
}

const sha256 = (buf) => crypto.createHash('sha256').update(buf).digest('hex');

// Structural check against the published ABI contract.
const specFile = variant === 'weapp-mvp-i32' ? 'docs/wasm-abi-weapp.json' : 'docs/wasm-abi.json';
const spec = JSON.parse(fs.readFileSync(path.join(repoRoot, specFile), 'utf8'));
const module = new WebAssembly.Module(wasm);
const imports = WebAssembly.Module.imports(module);
const exportsList = WebAssembly.Module.exports(module).map((e) => e.name);

const expectedImports = spec.imports.map((i) => `${i.module}.${i.name}`).sort();
const actualImports = imports.map((i) => `${i.module}.${i.name}`).sort();
if (JSON.stringify(expectedImports) !== JSON.stringify(actualImports)) {
  console.error(`[package-wasm] import mismatch: expected ${expectedImports} got ${actualImports}`);
  process.exit(1);
}
const expectedExports = spec.exports.map((e) => e.name).sort();
const actualExports = exportsList.filter((n) => n !== 'memory').sort();
if (JSON.stringify(expectedExports) !== JSON.stringify(actualExports)) {
  console.error(`[package-wasm] export mismatch: expected ${expectedExports} got ${actualExports}`);
  process.exit(1);
}

if (variant === 'weapp-mvp-i32') {
  const audit = auditWeappMvp(wasm);
  if (!audit.ok) {
    console.error('[package-wasm] weapp-mvp-i32 MVP audit failed:', JSON.stringify(audit));
    process.exit(1);
  }
  console.log('[package-wasm] MVP audit ok: 0xfc=0, sign-ext=0, simd=0, i64_boundary=0');
}

const nets = {
  default: {
    file: 'xiangqix_v6_0_small.xqnn',
    bytes: 2074060,
    sha256: '95cdd76f07c04d04777da08e558321f11e9da517e5e7648b59a79617d1e82172',
    url: 'https://github.com/zpjio/xiangqix-engine/releases/download/v7.0.0/xiangqix_v6_0_small.xqnn',
    role: 'web-and-miniprogram-default',
  },
  deep: {
    file: 'xiangqix_v7_0.xqnn',
    bytes: 7930060,
    sha256: '668065445f8c3ec21bc7c40cfc349a5717a114a4e8840d6e3fb168a6039b94c6',
    url: 'https://github.com/zpjio/xiangqix-engine/releases/download/v7.0.0/xiangqix_v7_0.xqnn',
    role: 'desktop-flagship-and-mobile-deep-tier',
  },
};

const manifest = {
  abiVersion: spec.abiVersion,
  variant,
  features: variant === 'simd128' ? ['simd128'] : [],
  engineRef: process.env.GITHUB_REF_NAME || null,
  engineCommit: process.env.GITHUB_SHA || null,
  wasm: { file: 'xiangqix_engine.wasm', bytes: wasm.length, sha256: sha256(wasm) },
  wasmBr: { file: 'xiangqix_engine.wasm.br', bytes: br.length, sha256: sha256(br) },
  imports: spec.imports.map((i) => ({
    module: i.module,
    name: i.name,
    signature: i.signature,
    required: i.required !== false,
  })),
  exports: exportsList.filter((n) => n !== 'memory'),
  nets,
};

fs.mkdirSync(path.join(outDir, 'sdk'), { recursive: true });
fs.writeFileSync(path.join(outDir, 'xiangqix_engine.wasm'), wasm);
fs.writeFileSync(path.join(outDir, 'xiangqix_engine.wasm.br'), br);
fs.writeFileSync(path.join(outDir, 'wasm.json'), `${JSON.stringify(manifest, null, 2)}\n`);
fs.copyFileSync(
  path.join(repoRoot, 'sdk/web/xiangqix_engine_worker.ts'),
  path.join(outDir, 'sdk/xiangqix_engine_worker.ts')
);

console.log(
  `[package-wasm] ${variant}: raw ${wasm.length} B, brotli ${br.length} B, abi ${spec.abiVersion}, sha256 ${manifest.wasm.sha256.slice(0, 12)}…`
);
