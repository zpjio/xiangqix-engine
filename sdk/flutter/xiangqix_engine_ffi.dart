/// Clean-room Flutter / Dart FFI binding for `xiangqix-engine` C-ABI v3.
///
/// Works on Android (`libxiangqix_engine.so`), iOS (`DynamicLibrary.process()` with
/// `libxiangqix_engine.a`), macOS (`libxiangqix_engine.dylib`), Linux, and Windows.
/// Run `search()` / `reviewMove()` inside a background Dart `Isolate` to keep UI at 120 FPS.

import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';
import 'package:ffi/ffi.dart';

typedef _AbiVersionNative = Uint32 Function();
typedef _AbiVersionDart = int Function();

typedef _CreateNative = Pointer<Void> Function(Size hashMb, Size threads);
typedef _CreateDart = Pointer<Void> Function(int hashMb, int threads);

typedef _DestroyNative = Void Function(Pointer<Void> handle);
typedef _DestroyDart = void Function(Pointer<Void> handle);

typedef _SetPosNative = Int32 Function(Pointer<Void> handle, Pointer<Utf8> fen);
typedef _SetPosDart = int Function(Pointer<Void> handle, Pointer<Utf8> fen);

typedef _StopNative = Int32 Function(Pointer<Void> handle);
typedef _StopDart = int Function(Pointer<Void> handle);

typedef _SetLimitStrengthNative = Int32 Function(Pointer<Void> handle, Int32 enabled, Uint16 elo);
typedef _SetLimitStrengthDart = int Function(Pointer<Void> handle, int enabled, int elo);

typedef _LoadBytesNative = Int32 Function(Pointer<Void> handle, Pointer<Uint8> data, Size len);
typedef _LoadBytesDart = int Function(Pointer<Void> handle, Pointer<Uint8> data, int len);

typedef _LoadPackNative = Int32 Function(
    Pointer<Void> handle, Pointer<Uint8> data, Size len, Pointer<Uint8> key32);
typedef _LoadPackDart = int Function(
    Pointer<Void> handle, Pointer<Uint8> data, int len, Pointer<Uint8> key32);

typedef _SearchNative = Int32 Function(Pointer<Void> handle, Uint32 depth, Uint64 movetimeMs,
    Pointer<Utf8> outBestmove, Size outCap, Pointer<Int32> outScoreCp);
typedef _SearchDart = int Function(Pointer<Void> handle, int depth, int movetimeMs,
    Pointer<Utf8> outBestmove, int outCap, Pointer<Int32> outScoreCp);

typedef _ExplainJsonNative = Int32 Function(
    Pointer<Void> handle, Pointer<Utf8> outBuf, Size outCap, Pointer<Size> outReq);
typedef _ExplainJsonDart = int Function(
    Pointer<Void> handle, Pointer<Utf8> outBuf, int outCap, Pointer<Size> outReq);

typedef _ReviewMoveJsonNative = Int32 Function(
    Pointer<Void> handle,
    Pointer<Utf8> playedUci,
    Uint32 depth,
    Uint64 movetimeMs,
    Pointer<Utf8> outBuf,
    Size outCap,
    Pointer<Size> outReq);
typedef _ReviewMoveJsonDart = int Function(
    Pointer<Void> handle,
    Pointer<Utf8> playedUci,
    int depth,
    int movetimeMs,
    Pointer<Utf8> outBuf,
    int outCap,
    Pointer<Size> outReq);

class XiangqiXEngineFfi {
  static const int expectedAbiVersion = 3;
  static const int xqOk = 0;

  late final DynamicLibrary _lib;
  late final _AbiVersionDart _abiVersion;
  late final _CreateDart _create;
  late final _DestroyDart _destroy;
  late final _SetPosDart _setPosition;
  late final _StopDart _stop;
  late final _SetLimitStrengthDart _setLimitStrength;
  late final _LoadBytesDart _loadNnueBytes;
  late final _LoadBytesDart _loadBookBytes;
  late final _LoadPackDart _loadPackBytes;
  late final _SearchDart _search;
  late final _ExplainJsonDart _explainJson;
  late final _ReviewMoveJsonDart _reviewMoveJson;

  Pointer<Void>? _handle;

  XiangqiXEngineFfi({int hashMb = 32, int threads = 2, DynamicLibrary? library}) {
    _lib = library ?? _openDefaultLibrary();
    _abiVersion = _lib.lookupFunction<_AbiVersionNative, _AbiVersionDart>('xiangqix_engine_abi_version');
    if (_abiVersion() < 2) {
      throw StateError('Unsupported XiangqiX Engine ABI version: ${_abiVersion()}');
    }
    _create = _lib.lookupFunction<_CreateNative, _CreateDart>('xiangqix_engine_create');
    _destroy = _lib.lookupFunction<_DestroyNative, _DestroyDart>('xiangqix_engine_destroy');
    _setPosition = _lib.lookupFunction<_SetPosNative, _SetPosDart>('xiangqix_engine_set_position');
    _stop = _lib.lookupFunction<_StopNative, _StopDart>('xiangqix_engine_stop');
    _setLimitStrength = _lib.lookupFunction<_SetLimitStrengthNative, _SetLimitStrengthDart>(
        'xiangqix_engine_set_limit_strength');
    _loadNnueBytes =
        _lib.lookupFunction<_LoadBytesNative, _LoadBytesDart>('xiangqix_engine_load_nnue_bytes');
    _loadBookBytes =
        _lib.lookupFunction<_LoadBytesNative, _LoadBytesDart>('xiangqix_engine_load_book_bytes');
    _loadPackBytes =
        _lib.lookupFunction<_LoadPackNative, _LoadPackDart>('xiangqix_engine_load_pack_bytes');
    _search = _lib.lookupFunction<_SearchNative, _SearchDart>('xiangqix_engine_search');
    _explainJson = _lib.lookupFunction<_ExplainJsonNative, _ExplainJsonDart>(
        'xiangqix_engine_explain_position_json');
    _reviewMoveJson = _lib.lookupFunction<_ReviewMoveJsonNative, _ReviewMoveJsonDart>(
        'xiangqix_engine_review_move_json');

    _handle = _create(hashMb, threads);
    if (_handle == null || _handle == nullptr) {
      throw StateError('Failed to allocate XiangqiXEngineHandle');
    }
  }

  static DynamicLibrary _openDefaultLibrary() {
    if (Platform.isIOS) return DynamicLibrary.process();
    if (Platform.isAndroid || Platform.isLinux) {
      return DynamicLibrary.open('libxiangqix_engine.so');
    }
    if (Platform.isMacOS) return DynamicLibrary.open('libxiangqix_engine.dylib');
    if (Platform.isWindows) return DynamicLibrary.open('xiangqix_engine.dll');
    throw UnsupportedError('Unsupported platform: ${Platform.operatingSystem}');
  }

  Pointer<Void> get _ptr {
    final h = _handle;
    if (h == null || h == nullptr) throw StateError('XiangqiXEngineFfi already disposed');
    return h;
  }

  void setLimitStrength({required bool enabled, required int elo}) {
    final rc = _setLimitStrength(_ptr, enabled ? 1 : 0, elo.clamp(800, 2800));
    if (rc != xqOk) throw StateError('setLimitStrength failed: $rc');
  }

  void loadNnueBytes(Uint8List bytes) {
    final ptr = calloc<Uint8>(bytes.length);
    try {
      ptr.asTypedList(bytes.length).setAll(0, bytes);
      final rc = _loadNnueBytes(_ptr, ptr, bytes.length);
      if (rc != xqOk) throw StateError('loadNnueBytes failed: $rc');
    } finally {
      calloc.free(ptr);
    }
  }

  void loadBookBytes(Uint8List bytes) {
    final ptr = calloc<Uint8>(bytes.length);
    try {
      ptr.asTypedList(bytes.length).setAll(0, bytes);
      final rc = _loadBookBytes(_ptr, ptr, bytes.length);
      if (rc != xqOk) throw StateError('loadBookBytes failed: $rc');
    } finally {
      calloc.free(ptr);
    }
  }

  /// Decrypts and loads an encrypted `.xqpack` asset directly into memory (never touches disk).
  void loadPackBytes(Uint8List packBytes, Uint8List key32) {
    if (key32.length != 32) throw ArgumentError('key32 must be exactly 32 bytes');
    final dataPtr = calloc<Uint8>(packBytes.length);
    final keyPtr = calloc<Uint8>(32);
    try {
      dataPtr.asTypedList(packBytes.length).setAll(0, packBytes);
      keyPtr.asTypedList(32).setAll(0, key32);
      final rc = _loadPackBytes(_ptr, dataPtr, packBytes.length, keyPtr);
      if (rc != xqOk) throw StateError('loadPackBytes failed: $rc');
    } finally {
      calloc.free(dataPtr);
      calloc.free(keyPtr);
    }
  }

  ({String bestmove, int scoreCp}) search(String fen, {int depth = 0, int movetimeMs = 800}) {
    final fenPtr = fen.toNativeUtf8();
    final outPtr = calloc<Uint8>(16).cast<Utf8>();
    final scorePtr = calloc<Int32>(1);
    try {
      final setRc = _setPosition(_ptr, fenPtr);
      if (setRc != xqOk) throw StateError('setPosition failed: $setRc');
      final rc = _search(_ptr, depth, movetimeMs, outPtr, 16, scorePtr);
      if (rc != xqOk) throw StateError('search failed: $rc');
      return (bestmove: outPtr.toDartString(), scoreCp: scorePtr.value);
    } finally {
      calloc.free(fenPtr);
      calloc.free(outPtr);
      calloc.free(scorePtr);
    }
  }

  String explainPositionJson(String fen) {
    final fenPtr = fen.toNativeUtf8();
    final reqPtr = calloc<Size>(1);
    try {
      if (_setPosition(_ptr, fenPtr) != xqOk) throw StateError('invalid FEN');
      _explainJson(_ptr, nullptr, 0, reqPtr);
      final needed = reqPtr.value;
      final buf = calloc<Uint8>(needed).cast<Utf8>();
      try {
        final rc = _explainJson(_ptr, buf, needed, reqPtr);
        if (rc != xqOk) throw StateError('explainPositionJson failed: $rc');
        return buf.toDartString();
      } finally {
        calloc.free(buf);
      }
    } finally {
      calloc.free(fenPtr);
      calloc.free(reqPtr);
    }
  }

  String reviewMoveJson(String fen, String playedUci, {int depth = 8, int movetimeMs = 0}) {
    final fenPtr = fen.toNativeUtf8();
    final mvPtr = playedUci.toNativeUtf8();
    final reqPtr = calloc<Size>(1);
    try {
      if (_setPosition(_ptr, fenPtr) != xqOk) throw StateError('invalid FEN');
      _reviewMoveJson(_ptr, mvPtr, depth, movetimeMs, nullptr, 0, reqPtr);
      final needed = reqPtr.value;
      final buf = calloc<Uint8>(needed).cast<Utf8>();
      try {
        final rc = _reviewMoveJson(_ptr, mvPtr, depth, movetimeMs, buf, needed, reqPtr);
        if (rc != xqOk) throw StateError('reviewMoveJson failed: $rc');
        return buf.toDartString();
      } finally {
        calloc.free(buf);
      }
    } finally {
      calloc.free(fenPtr);
      calloc.free(mvPtr);
      calloc.free(reqPtr);
    }
  }

  void stop() {
    if (_handle != null && _handle != nullptr) {
      _stop(_handle!);
    }
  }

  void dispose() {
    if (_handle != null && _handle != nullptr) {
      _destroy(_handle!);
      _handle = null;
    }
  }
}
