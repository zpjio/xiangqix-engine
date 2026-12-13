// WebAssembly ABI smoke test for `xiangqix_engine.wasm` (ABI v4).
//
//   node tests/wasm_smoke.mjs [path/to/xiangqix_engine.wasm]
//
// Optional environment:
//   XQ_NET         path to a `.xqnn` weights file (default: xiangqix_v6_0_small.xqnn if found)
//   XQ_NET_DEEP    path to the flagship `.xqnn` (optional, checked for load compatibility)
//
// Exits non-zero on any assertion failure. Run by the release workflow before publishing, and
// usable locally after `pnpm --filter @xiangqix/app build:engine-wasm`.
import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import { auditWeappMvp } from '../scripts/audit-mvp.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, '..');
const wasmPath = process.argv[2] || path.join(repoRoot, 'target/wasm32-unknown-unknown/release/xiangqix_engine.wasm');
const specPath = path.join(repoRoot, 'docs/wasm-abi.json');

const START_FEN = 'rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1';
const MID_FEN = 'r1bakab1r/9/1cn4c1/p1p1p1p1p/9/9/P1P1P1P1P/1CN4C1/9/R1BAKAB1R w - - 0 1';

let failures = 0;
let checks = 0;

function check(cond, label, detail = '') {
  checks += 1;
  if (cond) return true;
  failures += 1;
  console.error(`  FAIL  ${label}${detail ? ` — ${detail}` : ''}`);
  return false;
}

function findNet(...candidates) {
  for (const candidate of candidates) {
    if (candidate && fs.existsSync(candidate)) return candidate;
  }
  return null;
}

const wasmBytes = fs.readFileSync(wasmPath);
const module = new WebAssembly.Module(wasmBytes);
const clock = () => performance.now();
const instance = await WebAssembly.instantiate(module, { env: { xiangqix_now_ms: clock } });
const x = instance.exports;
const abi = x.xiangqix_wasm_abi_version();
const specFile = abi === 5 ? 'docs/wasm-abi-weapp.json' : 'docs/wasm-abi.json';
const spec = JSON.parse(fs.readFileSync(path.join(repoRoot, specFile), 'utf8'));

console.log(`wasm: ${wasmPath} (${wasmBytes.length} B, ABI v${abi})`);

// ---- 1. Module contract: imports + exports must match docs/wasm-abi.json --------------
const imports = WebAssembly.Module.imports(module).map((i) => `${i.module}.${i.name}`);
const expectedImports = spec.imports.map((i) => `${i.module}.${i.name}`);
check(
  JSON.stringify(imports.sort()) === JSON.stringify(expectedImports.sort()),
  'import list matches wasm-abi.json',
  `expected ${expectedImports.join(',')} got ${imports.join(',')}`
);

const exportNames = WebAssembly.Module.exports(module).map((e) => e.name).filter((n) => n !== 'memory');
const expectedExports = spec.exports.map((e) => e.name);
check(
  JSON.stringify(exportNames.sort()) === JSON.stringify(expectedExports.slice().sort()),
  'export list matches wasm-abi.json',
  extraOrMissing(exportNames, expectedExports)
);
check(!exportNames.some((n) => n.startsWith('xq_')), 'legacy xq_* exports are gone');

function extraOrMissing(actual, expected) {
  const missing = expected.filter((n) => !actual.includes(n));
  const extra = actual.filter((n) => !expected.includes(n));
  return `missing=[${missing}] extra=[${extra}]`;
}

// ---- 2. Instantiate with the mandatory clock import --------------------------------
check(abi === spec.abiVersion, 'abi_version matches spec', `abi=${abi} spec=${spec.abiVersion}`);
check(typeof x.xiangqix_wasm_nnue_state() === 'number', 'nnue_state returns a number');
if (abi === 5) {
  const mvpAudit = auditWeappMvp(wasmBytes);
  check(mvpAudit.ok, 'ABI v5 satisfies strict WebAssembly 1.0 MVP + zero-i64 boundary', JSON.stringify(mvpAudit));
}

// ---- helpers ----------------------------------------------------------------------
const encoder = new TextEncoder();
const decoder = new TextDecoder();

let outCap = 65536;
let outPtr = abi === 5 ? x.xiangqix_wasm_alloc(outCap) : 0;

function callInto(fn) {
  let n = fn(outPtr, outCap);
  if (n < 0) {
    const needed = -n;
    x.xiangqix_wasm_dealloc(outPtr, outCap);
    outCap = Math.max(needed + 4096, outCap * 2);
    outPtr = x.xiangqix_wasm_alloc(outCap);
    n = fn(outPtr, outCap);
  }
  if (n < 0) throw new Error(`callInto buffer error: ${n}`);
  return JSON.parse(decoder.decode(new Uint8Array(x.memory.buffer, outPtr, n)));
}

function unpack(packed) {
  const ptr = Number(packed >> 32n);
  const len = Number(packed & 0xffff_ffffn);
  try {
    return JSON.parse(decoder.decode(new Uint8Array(x.memory.buffer, ptr, len)));
  } finally {
    x.xiangqix_wasm_dealloc(ptr, len);
  }
}

function withUtf8(text, fn) {
  const bytes = encoder.encode(text);
  const ptr = x.xiangqix_wasm_alloc(bytes.length);
  try {
    new Uint8Array(x.memory.buffer, ptr, bytes.length).set(bytes);
    return fn(ptr, bytes.length);
  } finally {
    x.xiangqix_wasm_dealloc(ptr, bytes.length);
  }
}

function search(fen, { depth = 0, movetime = 0, nodes = 0, multipv = 1, skill = 20 } = {}) {
  const started = performance.now();
  const result = withUtf8(fen, (ptr, len) =>
    abi === 5
      ? callInto((op, oc) => x.xiangqix_wasm_search_into(ptr, len, depth, movetime, Number(nodes), multipv, skill, op, oc))
      : unpack(x.xiangqix_wasm_search_json(ptr, len, depth, BigInt(movetime), BigInt(nodes), multipv, skill))
  );
  return { result, wallMs: performance.now() - started };
}

function loadNnue(file) {
  const bytes = fs.readFileSync(file);
  const ptr = x.xiangqix_wasm_alloc(bytes.length);
  try {
    new Uint8Array(x.memory.buffer, ptr, bytes.length).set(bytes);
    return x.xiangqix_wasm_load_nnue_bytes(ptr, bytes.length);
  } finally {
    x.xiangqix_wasm_dealloc(ptr, bytes.length);
  }
}

// ---- 3. Hash + HCE search (no weights) --------------------------------------------
check(x.xiangqix_wasm_set_hash_mb(32) === 0, 'set_hash_mb(32) succeeds');

const hce = search(START_FEN, { depth: 6, multipv: 3 });
check(hce.result.ok === true, 'HCE search returns ok', JSON.stringify(hce.result).slice(0, 160));
check(Array.isArray(hce.result.lines) && hce.result.lines.length === 3, 'multipv=3 returns 3 lines', `lines=${hce.result.lines?.length}`);
check(Boolean(hce.result.bestmove) && hce.result.bestmove !== '0000', 'bestmove is non-empty', hce.result.bestmove);
check(hce.result.lines?.[0]?.pv?.length > 0, 'top line carries a pv');
check((hce.result.lines?.[0]?.nps ?? 0) >= 0, 'top line carries nps');
check(hce.result.nnue === false, 'HCE search reports nnue=false');

// ---- 4. Time control: the live clock must actually stop the search ----------------
const timed = search(MID_FEN, { depth: 0, movetime: 120 });
check(timed.result.ok === true, 'movetime search returns ok');
// movetime=120 minus default move_overhead gives hard=90ms; u64 clock truncation can exit at ~89.x ms.
check(
  timed.wallMs >= 70 && timed.wallMs <= 900,
  'movetime=120 bounds wall clock',
  `wall=${timed.wallMs.toFixed(0)}ms (a static clock would never stop)`
);
check((timed.result.elapsedMs ?? 0) > 0, 'engine reports elapsedMs > 0', String(timed.result.elapsedMs));

// ---- 5. Error envelope ------------------------------------------------------------
const bad = x.xiangqix_wasm_load_nnue_bytes(x.xiangqix_wasm_alloc(64), 64);
check(bad < 0, 'garbage weights are rejected', `rc=${bad}`);
const lastError =
  abi === 5
    ? callInto((op, oc) => x.xiangqix_wasm_last_error_into(op, oc))
    : unpack(x.xiangqix_wasm_last_error_json());
check(typeof lastError.message === 'string' && lastError.message.length > 0, 'last_error_json carries a message');
const badSearch = search('not-a-fen', { depth: 2 });
check(badSearch.result.ok === false && typeof badSearch.result.code === 'number', 'invalid FEN returns structured error');

// ---- 6. NNUE (optional, needs a weights file) -------------------------------------
const netFile =
  process.env.XQ_NET ||
  findNet(
    path.join(repoRoot, '../xiangqix/apps/desktop/public/nets/xiangqix_v6_0_small.xqnn'),
    path.join(repoRoot, 'tests/assets/xiangqix_v6_0_small.xqnn')
  );

if (!netFile) {
  console.log('  SKIP  NNUE checks (set XQ_NET=/path/to/*.xqnn to enable)');
} else {
  const rc = loadNnue(netFile);
  check(rc === 0, `load ${path.basename(netFile)} succeeds`, `rc=${rc}`);
  check(x.xiangqix_wasm_nnue_state() === 1, 'nnue_state reports active after load');
  const nnueSearch = search(START_FEN, { depth: 8 });
  check(nnueSearch.result.ok === true && nnueSearch.result.nnue === true, 'NNUE search reports nnue=true');
  check(Boolean(nnueSearch.result.bestmove), 'NNUE search returns a bestmove');

  const explained = withUtf8(START_FEN, (ptr, len) =>
    abi === 5
      ? callInto((op, oc) => x.xiangqix_wasm_explain_into(ptr, len, op, oc))
      : unpack(x.xiangqix_wasm_explain_json(ptr, len))
  );
  check(explained.ok === true, 'explain returns ok');

  const reviewed = withUtf8(START_FEN, (fenPtr, fenLen) =>
    withUtf8(nnueSearch.result.bestmove, (uciPtr, uciLen) =>
      abi === 5
        ? callInto((op, oc) => x.xiangqix_wasm_review_move_into(fenPtr, fenLen, uciPtr, uciLen, 6, op, oc))
        : unpack(x.xiangqix_wasm_review_move_json(fenPtr, fenLen, uciPtr, uciLen, 6))
    )
  );
  check(reviewed.ok === true, 'review_move returns ok', JSON.stringify(reviewed).slice(0, 120));

  const deep = process.env.XQ_NET_DEEP;
  if (deep && fs.existsSync(deep)) {
    const deepRc = loadNnue(deep);
    check(deepRc === 0, `load ${path.basename(deep)} succeeds`, `rc=${deepRc}`);
    const deepSearch = search(START_FEN, { depth: 8 });
    check(deepSearch.result.ok === true && deepSearch.result.nnue === true, 'flagship net searches with nnue=true');
  }
}

// ---- summary ----------------------------------------------------------------------
console.log(`\n${checks - failures}/${checks} checks passed`);
if (failures > 0) {
  console.error(`${failures} check(s) failed`);
  process.exit(1);
}
