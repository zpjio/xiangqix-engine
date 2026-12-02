/* Generated from src/ffi.rs for XiangqiX Engine C-ABI (ABI v3). */

#ifndef XIANGQIX_ENGINE_H
#define XIANGQIX_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XQ_ABI_VERSION 3u

#define XQ_OK 0
#define XQ_ERR_NULL_PTR (-1)
#define XQ_ERR_INVALID_UTF8 (-2)
#define XQ_ERR_INVALID_FEN (-3)
#define XQ_ERR_ILLEGAL_MOVE (-4)
#define XQ_ERR_BUFFER_TOO_SMALL (-5)
#define XQ_ERR_INVALID_OPTION (-6)
#define XQ_ERR_PANIC (-99)

typedef struct XiangqiEngineHandle XiangqiEngineHandle;

typedef struct XiangqiSearchInfo {
    uint32_t depth;
    uint32_t seldepth;
    uint32_t multipv;
    int32_t score_cp;
    int32_t mate_in;
    uint32_t wdl_win;
    uint32_t wdl_draw;
    uint32_t wdl_loss;
    uint64_t nodes;
    uint64_t nps;
    uint32_t hashfull;
    uint64_t time_ms;
    const char *pv_uci;
} XiangqiSearchInfo;

typedef void (*XiangqiInfoCallback)(const XiangqiSearchInfo *info, void *user_data);

uint32_t xiangqix_engine_abi_version(void);
const char *xiangqix_engine_version(void);

XiangqiEngineHandle *xiangqix_engine_create(size_t hash_mb, size_t threads);
void xiangqix_engine_destroy(XiangqiEngineHandle *handle);

int32_t xiangqix_engine_new_game(XiangqiEngineHandle *handle);
int32_t xiangqix_engine_set_position(XiangqiEngineHandle *handle, const char *fen_cstr);
int32_t xiangqix_engine_apply_move(XiangqiEngineHandle *handle, const char *uci_move_cstr);
int32_t xiangqix_engine_stop(const XiangqiEngineHandle *handle);

int32_t xiangqix_engine_search(
    XiangqiEngineHandle *handle,
    uint32_t depth,
    uint64_t movetime_ms,
    char *out_bestmove,
    size_t out_cap,
    int32_t *out_score_cp
);

int32_t xiangqix_engine_search_streaming(
    XiangqiEngineHandle *handle,
    uint32_t depth,
    uint64_t movetime_ms,
    XiangqiInfoCallback on_info,
    void *user_data,
    char *out_bestmove,
    size_t out_cap,
    int32_t *out_score_cp
);

int32_t xiangqix_engine_move_to_chinese(
    const XiangqiEngineHandle *handle,
    const char *uci_move_cstr,
    char *out_chinese,
    size_t out_cap
);

int32_t xiangqix_engine_chinese_to_move(
    XiangqiEngineHandle *handle,
    const char *chinese_cstr,
    char *out_uci,
    size_t out_cap
);

int32_t xiangqix_engine_eval(const XiangqiEngineHandle *handle);

int32_t xiangqix_engine_set_option(
    XiangqiEngineHandle *handle,
    const char *name_cstr,
    const char *value_cstr
);

int32_t xiangqix_engine_get_fen(
    const XiangqiEngineHandle *handle,
    char *out_fen,
    size_t out_cap
);

int32_t xiangqix_engine_set_limit_strength(
    XiangqiEngineHandle *handle,
    int32_t enabled,
    uint16_t elo
);

int32_t xiangqix_engine_load_nnue_bytes(
    XiangqiEngineHandle *handle,
    const uint8_t *data,
    size_t len
);

int32_t xiangqix_engine_load_book_bytes(
    XiangqiEngineHandle *handle,
    const uint8_t *data,
    size_t len
);

int32_t xiangqix_engine_load_pack_bytes(
    XiangqiEngineHandle *handle,
    const uint8_t *data,
    size_t len,
    const uint8_t *key_32
);

int32_t xiangqix_engine_set_tablebase_path(
    XiangqiEngineHandle *handle,
    const char *path_cstr
);

int32_t xiangqix_engine_explain_position_json(
    const XiangqiEngineHandle *handle,
    char *out_buf,
    size_t out_cap,
    size_t *out_required
);

int32_t xiangqix_engine_review_move_json(
    XiangqiEngineHandle *handle,
    const char *played_uci_cstr,
    uint32_t depth,
    uint64_t movetime_ms,
    char *out_buf,
    size_t out_cap,
    size_t *out_required
);

#ifdef __cplusplus
}
#endif

#endif /* XIANGQIX_ENGINE_H */
