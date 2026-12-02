#include "xiangqix_engine.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void on_info(const XiangqiSearchInfo *info, void *user_data) {
    uint32_t *count = (uint32_t *)user_data;
    assert(info != NULL);
    assert(info->pv_uci != NULL);
    assert(info->wdl_win + info->wdl_draw + info->wdl_loss == 1000);
    (*count)++;
}

int main(void) {
    assert(xiangqix_engine_abi_version() == XQ_ABI_VERSION);
    assert(XQ_ABI_VERSION == 3);
    const char *ver = xiangqix_engine_version();
    assert(ver != NULL && strlen(ver) >= 5);

    XiangqiEngineHandle *h = xiangqix_engine_create(8, 1);
    assert(h != NULL);

    /* ABI v3: tablebase & xqpack null/invalid argument checks */
    assert(xiangqix_engine_set_tablebase_path(h, "/nonexistent/path/to/endgame.xqtb") != XQ_OK);
    assert(xiangqix_engine_load_pack_bytes(h, NULL, 0, NULL) == XQ_ERR_NULL_PTR);

    assert(xiangqix_engine_set_option(h, "Use NNUE", "false") == XQ_OK);
    assert(xiangqix_engine_set_limit_strength(h, 1, 1450) == XQ_OK);
    assert(xiangqix_engine_set_position(h, "startpos") == XQ_OK);

    char bestmove[16] = {0};
    int32_t score_cp = 0;
    uint32_t cb_count = 0;
    int32_t rc = xiangqix_engine_search_streaming(
        h, 3, 0, on_info, &cb_count, bestmove, sizeof(bestmove), &score_cp
    );
    assert(rc == XQ_OK);
    assert(strlen(bestmove) == 4);

    assert(xiangqix_engine_set_limit_strength(h, 0, 2800) == XQ_OK);
    assert(xiangqix_engine_set_position(h, "4k4/9/9/9/4r4/9/4R4/9/9/3K5 w - - 0 1") == XQ_OK);

    size_t req = 0;
    assert(xiangqix_engine_explain_position_json(h, NULL, 0, &req) == XQ_ERR_BUFFER_TOO_SMALL);
    assert(req > 32);
    char *json_buf = (char *)malloc(req);
    assert(json_buf != NULL);
    assert(xiangqix_engine_explain_position_json(h, json_buf, req, &req) == XQ_OK);
    assert(strstr(json_buf, "\"motifs\":[") != NULL);
    assert(strstr(json_buf, "\"openingNameZh\":") != NULL);
    free(json_buf);

    size_t rev_req = 0;
    assert(xiangqix_engine_review_move_json(h, "e3a3", 3, 0, NULL, 0, &rev_req) == XQ_ERR_BUFFER_TOO_SMALL);
    char *rev_buf = (char *)malloc(rev_req);
    assert(rev_buf != NULL);
    assert(xiangqix_engine_review_move_json(h, "e3a3", 3, 0, rev_buf, rev_req, &rev_req) == XQ_OK);
    assert(strstr(rev_buf, "\"bestUci\":\"e3e5\"") != NULL);
    free(rev_buf);

    xiangqix_engine_destroy(h);
    printf("ffi_smoke passed (engine %s, abi v%u, bestmove=%s)\n", ver, xiangqix_engine_abi_version(), bestmove);
    return 0;
}
