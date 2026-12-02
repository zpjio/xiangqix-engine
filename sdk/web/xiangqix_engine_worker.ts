/**
 * Zero-dependency TypeScript WebAssembly SDK for `xiangqix_engine.wasm` (ABI v3, SIMD128).
 * Designed to run inside a standard WebWorker (no COOP/COEP headers required).
 */

export interface WasmEngineExports {
  memory: WebAssembly.Memory;
  xiangqix_wasm_abi_version(): number;
  xiangqix_wasm_alloc(len: number): number;
  xiangqix_wasm_dealloc(ptr: number, len: number): void;
  xiangqix_wasm_set_clock_ms(nowMs: bigint): void;
  xiangqix_wasm_set_limit_strength(enabled: number, elo: number): number;
  xiangqix_wasm_load_nnue_bytes(ptr: number, len: number): number;
  xiangqix_wasm_load_book_bytes(ptr: number, len: number): number;
  xiangqix_wasm_load_pack_bytes(ptr: number, len: number, keyPtr: number): number;
  xiangqix_wasm_search_json(fenPtr: number, fenLen: number, depth: number, nodes: bigint): bigint;
  xiangqix_wasm_explain_json(fenPtr: number, fenLen: number): bigint;
  xiangqix_wasm_review_move_json(
    fenPtr: number,
    fenLen: number,
    uciPtr: number,
    uciLen: number,
    depth: number,
  ): bigint;
}

const encoder = new TextEncoder();
const decoder = new TextDecoder();

export class XiangqiXWasmEngine {
  private constructor(private readonly exports: WasmEngineExports) {}

  static async instantiate(wasmBytes: BufferSource): Promise<XiangqiXWasmEngine> {
    const { instance } = await WebAssembly.instantiate(wasmBytes, {});
    const exports = instance.exports as unknown as WasmEngineExports;
    const abi = exports.xiangqix_wasm_abi_version();
    if (abi < 2) {
      throw new Error(`Unsupported xiangqix_engine.wasm ABI version: ${abi}`);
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

  private syncClock(): void {
    const ms = BigInt(Math.floor(typeof performance !== 'undefined' ? performance.now() : Date.now()));
    this.exports.xiangqix_wasm_set_clock_ms(ms);
  }

  setLimitStrength(enabled: boolean, elo: number): void {
    this.exports.xiangqix_wasm_set_limit_strength(enabled ? 1 : 0, Math.max(800, Math.min(2800, elo)));
  }

  loadNnueBytes(bytes: Uint8Array): void {
    const ptr = this.exports.xiangqix_wasm_alloc(bytes.length);
    try {
      new Uint8Array(this.exports.memory.buffer, ptr, bytes.length).set(bytes);
      const rc = this.exports.xiangqix_wasm_load_nnue_bytes(ptr, bytes.length);
      if (rc !== 0) throw new Error(`loadNnueBytes failed: ${rc}`);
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
      if (rc !== 0) throw new Error(`loadPackBytes failed: ${rc}`);
    } finally {
      this.exports.xiangqix_wasm_dealloc(dataPtr, packBytes.length);
      this.exports.xiangqix_wasm_dealloc(keyPtr, 32);
    }
  }

  search(fen: string, opts: { depth?: number; nodes?: number } = {}): unknown {
    this.syncClock();
    return this.withUtf8(fen, (ptr, len) => {
      const packed = this.exports.xiangqix_wasm_search_json(
        ptr,
        len,
        opts.depth ?? 6,
        BigInt(opts.nodes ?? 0),
      );
      return this.decodePackedJson(packed);
    });
  }

  explainPosition(fen: string): unknown {
    return this.withUtf8(fen, (ptr, len) =>
      this.decodePackedJson(this.exports.xiangqix_wasm_explain_json(ptr, len)),
    );
  }

  reviewMove(fen: string, playedUci: string, depth = 6): unknown {
    this.syncClock();
    return this.withUtf8(fen, (fPtr, fLen) =>
      this.withUtf8(playedUci, (uPtr, uLen) =>
        this.decodePackedJson(this.exports.xiangqix_wasm_review_move_json(fPtr, fLen, uPtr, uLen, depth)),
      ),
    );
  }
}
