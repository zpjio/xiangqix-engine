/**
 * Zero-dependency TypeScript WebAssembly SDK for `xiangqix_engine.wasm` (ABI v4).
 * Designed to run inside a standard WebWorker (no COOP/COEP headers required).
 *
 * The module's only import is the host clock `env.xiangqix_now_ms`; it is polled inside the
 * search loop, so `movetime` limits terminate the search. Pass `() => performance.now()`.
 */

/** ABI version this SDK is written against; instantiation fails fast on any mismatch. */
export const SUPPORTED_ABI_VERSION = 4;

export interface WasmEngineExports {
  memory: WebAssembly.Memory;
  xiangqix_wasm_abi_version(): number;
  xiangqix_wasm_alloc(len: number): number;
  xiangqix_wasm_dealloc(ptr: number, len: number): void;
  xiangqix_wasm_set_clock_ms(nowMs: bigint): void;
  xiangqix_wasm_nnue_state(): number;
  xiangqix_wasm_last_error_json(): bigint;
  xiangqix_wasm_request_stop(): void;
  xiangqix_wasm_set_hash_mb(mb: number): number;
  xiangqix_wasm_set_limit_strength(enabled: number, elo: number): number;
  xiangqix_wasm_load_nnue_bytes(ptr: number, len: number): number;
  xiangqix_wasm_load_book_bytes(ptr: number, len: number): number;
  xiangqix_wasm_load_pack_bytes(ptr: number, len: number, keyPtr: number): number;
  xiangqix_wasm_search_json(
    fenPtr: number,
    fenLen: number,
    depth: number,
    movetimeMs: bigint,
    nodes: bigint,
    multipv: number,
    skill: number,
  ): bigint;
  xiangqix_wasm_explain_json(fenPtr: number, fenLen: number): bigint;
  xiangqix_wasm_review_move_json(
    fenPtr: number,
    fenLen: number,
    uciPtr: number,
    uciLen: number,
    depth: number,
  ): bigint;
}

export interface WasmSearchLine {
  multipv: number;
  depth: number;
  seldepth: number;
  scoreCp: number;
  mateIn: number | null;
  wdl: [number, number, number];
  nodes: number;
  nps: number;
  hashfull: number;
  timeMs: number;
  pv: string[];
}

export type WasmSearchResult =
  | { ok: true; bestmove: string; ponder: string | null; depth: number; seldepth: number; scoreCp: number; mateIn: number | null; nodes: number; elapsedMs: number; nnue: boolean; lines: WasmSearchLine[] }
  | { ok: false; code: number; message: string };

export interface SearchOptions {
  /** Hard depth cap, 0 = unlimited. */
  depth?: number;
  /** Wall-clock budget in ms, 0 = unlimited. Requires a live `env.xiangqix_now_ms`. */
  movetimeMs?: number;
  /** Node budget, 0 = unlimited. */
  nodes?: number;
  /** Number of reported lines, clamped to 1..=10. */
  multipv?: number;
  /** 0..=20, 20 = full strength. */
  skill?: number;
}

const encoder = new TextEncoder();
const decoder = new TextDecoder();

export class XiangqiXWasmEngine {
  private constructor(private readonly exports: WasmEngineExports) {}

  static async instantiate(
    wasmBytes: BufferSource,
    imports: { now: () => number } = {
      now: () => (typeof performance !== 'undefined' ? performance.now() : Date.now()),
    },
  ): Promise<XiangqiXWasmEngine> {
    const { instance } = await WebAssembly.instantiate(wasmBytes, {
      // Mandatory in ABI v4: without a live clock `movetime` can never expire.
      env: { xiangqix_now_ms: imports.now },
    });
    const exports = instance.exports as unknown as WasmEngineExports;
    const abi = exports.xiangqix_wasm_abi_version();
    if (abi !== SUPPORTED_ABI_VERSION) {
      throw new Error(
        `xiangqix_engine.wasm ABI ${abi} does not match SDK ABI ${SUPPORTED_ABI_VERSION}`,
      );
    }
    return new XiangqiXWasmEngine(exports);
  }

  private withUtf8<T>(text: string, fn: (ptr: number, len: number) => T): T {
    const bytes = encoder.encode(text);
    const ptr = this.exports.xiangqix_wasm_alloc(bytes.length);
    try {
      new Uint8Array(this.exports.memory.buffer, ptr, bytes.length).set(bytes);
      return fn(ptr, bytes.length);
    } finally {
      this.exports.xiangqix_wasm_dealloc(ptr, bytes.length);
    }
  }

  private decodePackedJson<T>(packed: bigint): T {
    const ptr = Number(packed >> 32n);
    const len = Number(packed & 0xffff_ffffn);
    try {
      const slice = new Uint8Array(this.exports.memory.buffer, ptr, len);
      return JSON.parse(decoder.decode(slice)) as T;
    } finally {
      this.exports.xiangqix_wasm_dealloc(ptr, len);
    }
  }

  /** Last failure reported by the engine, as `{code,message}`. */
  lastError(): { code: number; message: string } {
    return this.decodePackedJson(this.exports.xiangqix_wasm_last_error_json());
  }

  private throwLastError(what: string, rc: number): never {
    const { message } = this.lastError();
    throw new Error(`${what} failed (rc=${rc})${message ? `: ${message}` : ''}`);
  }

  get abiVersion(): number {
    return this.exports.xiangqix_wasm_abi_version();
  }

  /** True when NNUE weights are loaded and enabled. */
  get nnueActive(): boolean {
    return this.exports.xiangqix_wasm_nnue_state() === 1;
  }

  setHashMb(mb: number): void {
    const rc = this.exports.xiangqix_wasm_set_hash_mb(mb);
    if (rc !== 0) this.throwLastError('setHashMb', rc);
  }

  setLimitStrength(enabled: boolean, elo: number): void {
    this.exports.xiangqix_wasm_set_limit_strength(enabled ? 1 : 0, Math.max(800, Math.min(2800, elo)));
  }

  /** Cooperative cancel; only effective when the host can call this concurrently. */
  requestStop(): void {
    this.exports.xiangqix_wasm_request_stop();
  }

  loadNnueBytes(bytes: Uint8Array): void {
    const ptr = this.exports.xiangqix_wasm_alloc(bytes.length);
    try {
      new Uint8Array(this.exports.memory.buffer, ptr, bytes.length).set(bytes);
      const rc = this.exports.xiangqix_wasm_load_nnue_bytes(ptr, bytes.length);
      if (rc !== 0) this.throwLastError('loadNnueBytes', rc);
    } finally {
      this.exports.xiangqix_wasm_dealloc(ptr, bytes.length);
    }
  }

  loadPackBytes(packBytes: Uint8Array, key32: Uint8Array): void {
    if (key32.length !== 32) throw new Error('key32 must be exactly 32 bytes');
    const dataPtr = this.exports.xiangqix_wasm_alloc(packBytes.length);
    const keyPtr = this.exports.xiangqix_wasm_alloc(32);
    try {
      new Uint8Array(this.exports.memory.buffer, dataPtr, packBytes.length).set(packBytes);
      new Uint8Array(this.exports.memory.buffer, keyPtr, 32).set(key32);
      const rc = this.exports.xiangqix_wasm_load_pack_bytes(dataPtr, packBytes.length, keyPtr);
      if (rc !== 0) this.throwLastError('loadPackBytes', rc);
    } finally {
      this.exports.xiangqix_wasm_dealloc(dataPtr, packBytes.length);
      this.exports.xiangqix_wasm_dealloc(keyPtr, 32);
    }
  }

  search(fen: string, opts: SearchOptions = {}): WasmSearchResult {
    return this.withUtf8(fen, (ptr, len) =>
      this.decodePackedJson<WasmSearchResult>(
        this.exports.xiangqix_wasm_search_json(
          ptr,
          len,
          Math.max(0, Math.floor(opts.depth ?? 0)),
          BigInt(Math.max(0, Math.floor(opts.movetimeMs ?? 0))),
          BigInt(Math.max(0, Math.floor(opts.nodes ?? 0))),
          Math.max(1, Math.min(10, Math.floor(opts.multipv ?? 1))),
          Math.max(0, Math.min(20, Math.floor(opts.skill ?? 20))),
        ),
      ),
    );
  }

  explainPosition(fen: string): unknown {
    return this.withUtf8(fen, (ptr, len) =>
      this.decodePackedJson(this.exports.xiangqix_wasm_explain_json(ptr, len)),
    );
  }

  reviewMove(fen: string, playedUci: string, depth = 6): unknown {
    return this.withUtf8(fen, (fPtr, fLen) =>
      this.withUtf8(playedUci, (uPtr, uLen) =>
        this.decodePackedJson(this.exports.xiangqix_wasm_review_move_json(fPtr, fLen, uPtr, uLen, depth)),
      ),
    );
  }
}
