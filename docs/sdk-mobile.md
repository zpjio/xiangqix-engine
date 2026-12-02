# XiangqiX Engine Mobile & Native C-ABI SDK Guide (ABI v2)

`xiangqix-engine` publishes static (`.a`) and shared (`.so` / `.dylib` / `.dll`) libraries together with `include/xiangqix_engine.h`. Every `extern "C"` entrypoint is guarded by `catch_unwind` and returns `XQ_ERR_PANIC (-99)` rather than unwinding across FFI.

## 1. Memory-Safe Lifecycle (C99)

```c
#include "xiangqix_engine.h"

XiangqiEngineHandle *eng = xiangqix_engine_create(32, 2);
// Load bundled .xqnn / .xqbook directly from app memory (zero temp files)
xiangqix_engine_load_nnue_bytes(eng, nnue_ptr, nnue_len);
xiangqix_engine_load_book_bytes(eng, book_ptr, book_len);

// Enable human-calibrated sparring at 1650 Elo
xiangqix_engine_set_limit_strength(eng, 1, 1650);
xiangqix_engine_set_position(eng, "startpos");

char bestmove[16];
int32_t score_cp = 0;
xiangqix_engine_search(eng, 0, 800, bestmove, sizeof(bestmove), &score_cp);
xiangqix_engine_destroy(eng);
```

## 2. iOS (Swift + Static Library / XCFramework)

1. Add `libxiangqix_engine.a` (from Release `xiangqix-engine-ios-arm64`) and `include/xiangqix_engine.h` to your Xcode target's Bridging Header or `module.modulemap`.
2. Load bundled `.xqnn` / `.xqbook` via `Data(contentsOf: bundleUrl)` and pass `data.withUnsafeBytes` directly to `xiangqix_engine_load_nnue_bytes` / `xiangqix_engine_load_book_bytes`.
3. Call `xiangqix_engine_search_streaming` on a background `DispatchQueue` and cancel anytime from the UI thread with `xiangqix_engine_stop(handle)`.

## 3. Android (Kotlin + JNI)

1. Place `libxiangqix_engine.so` under `app/src/main/jniLibs/arm64-v8a/` (and `armeabi-v7a/`).
2. Read `assets/xiangqix_v5_0.xqnn` into a `ByteArray` / `DirectByteBuffer` and pass to `xiangqix_engine_load_nnue_bytes`.
3. Query explainable review payloads with the two-call buffer probe pattern:
   - First call `xiangqix_engine_explain_position_json(handle, NULL, 0, &required)` to obtain exact UTF-8 byte length;
   - Allocate buffer and call again to populate the JSON string (`PositionReport` / `MoveReview`).
