// Reference logits from llama.cpp for a token-id sequence.
//
//   llama_ref MODEL.gguf IDS.u32 OUT.f32 [n_ctx]
//
// Reads u32 LE token ids, decodes them in one batch on the Metal backend,
// writes the last position's logits (f32 LE, n_vocab values) to OUT.f32 and
// prints the top-5 tokens. Used to verify vein's own forward pass.
#include "llama.h"
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

namespace {
struct Cleanup {
    llama_batch_ext * batch = nullptr;
    llama_context * ctx = nullptr;
    llama_model * model = nullptr;
    bool backend = false;
    ~Cleanup() {
        if (batch) llama_batch_ext_free(batch);
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
        if (backend) llama_backend_free();
    }
};

bool parse_positive(const char * s, int & out) {
    char * end = nullptr;
    errno = 0;
    const long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v <= 0 || v > INT_MAX) return false;
    out = static_cast<int>(v);
    return true;
}
}  // namespace

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s MODEL.gguf IDS.u32 OUT.f32 [n_ctx]\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    const char * ids_path = argv[2];
    const char * out_path = argv[3];
    int n_ctx = 512;
    bool gen_mode = false;
    int n_gen = 0;
    if (argc >= 5) {
        if (strcmp(argv[4], "gen") == 0) {
            gen_mode = true;
            if (argc < 6 || !parse_positive(argv[5], n_gen)) {
                fprintf(stderr, "gen needs a positive token count: %s MODEL.gguf IDS.u32 OUT.f32 gen N\n", argv[0]);
                return 2;
            }
            n_ctx = 64;
        } else if (!parse_positive(argv[4], n_ctx)) {
            fprintf(stderr, "n_ctx must be a positive integer, got '%s'\n", argv[4]);
            return 2;
        }
    }

    FILE * f = fopen(ids_path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", ids_path); return 1; }
    if (fseek(f, 0, SEEK_END) != 0) { fprintf(stderr, "cannot seek %s\n", ids_path); fclose(f); return 1; }
    const long sz = ftell(f);
    if (sz < 0 || sz % 4 != 0) {
        fprintf(stderr, "%s: size %ld is not a multiple of 4\n", ids_path, sz);
        fclose(f);
        return 1;
    }
    if (fseek(f, 0, SEEK_SET) != 0) { fprintf(stderr, "cannot seek %s\n", ids_path); fclose(f); return 1; }
    std::vector<llama_token> ids(static_cast<size_t>(sz / 4));
    if (!ids.empty() && fread(ids.data(), 4, ids.size(), f) != ids.size()) {
        fprintf(stderr, "short read from %s\n", ids_path);
        fclose(f);
        return 1;
    }
    if (fclose(f) != 0) { fprintf(stderr, "cannot close %s\n", ids_path); return 1; }
    if (ids.empty()) { fprintf(stderr, "no tokens\n"); return 1; }
    if (ids.size() > UINT32_MAX) { fprintf(stderr, "too many tokens\n"); return 1; }

    Cleanup cleanup;
    llama_backend_init();
    cleanup.backend = true;
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    cleanup.model = llama_model_load_from_file(model_path, mp);
    if (!cleanup.model) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(cleanup.model);
    if (!vocab) { fprintf(stderr, "model has no vocabulary\n"); return 1; }
    const int n_vocab = llama_vocab_n_tokens(vocab);
    if (n_vocab <= 0) { fprintf(stderr, "empty vocabulary\n"); return 1; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = static_cast<uint32_t>(ids.size());
    cp.n_ubatch = static_cast<uint32_t>(ids.size());
    cp.no_perf = true;
    cleanup.ctx = llama_init_from_model(cleanup.model, cp);
    if (!cleanup.ctx) { fprintf(stderr, "context failed\n"); return 1; }

    cleanup.batch = llama_batch_ext_init(cleanup.ctx);
    if (!cleanup.batch) { fprintf(stderr, "batch init failed\n"); return 1; }
    llama_batch_ext_clear(cleanup.batch);
    for (size_t i = 0; i < ids.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(cleanup.batch, 0, ids[i]);
        if (idx < 0) { fprintf(stderr, "batch add failed at token %zu\n", i); return 1; }
        const llama_pos pos = (llama_pos)i;
        llama_batch_ext_set_pos(cleanup.batch, idx, &pos);
    }
    llama_batch_ext_set_output_logits(cleanup.batch, static_cast<int32_t>(ids.size()) - 1, true);
    if (llama_process(cleanup.ctx, LLAMA_PROCESS_TYPE_DECODE, cleanup.batch)) {
        fprintf(stderr, "decode failed\n");
        return 1;
    }
    const float * logits = llama_get_logits_ith(cleanup.ctx, static_cast<int32_t>(ids.size()) - 1);
    if (!logits) { fprintf(stderr, "no logits\n"); return 1; }

    if (gen_mode) {
        printf("generated:");
        llama_pos pos = (llama_pos)ids.size();
        for (int g = 0; g < n_gen; ++g) {
            int best = 0;
            for (int i = 1; i < n_vocab; ++i) if (logits[i] > logits[best]) best = i;
            printf(" %d", best);
            llama_batch_ext_clear(cleanup.batch);
            const int32_t idx = llama_batch_ext_add_token(cleanup.batch, 0, best);
            if (idx < 0) { fprintf(stderr, "batch add failed at generation %d\n", g); return 1; }
            llama_batch_ext_set_pos(cleanup.batch, idx, &pos);
            llama_batch_ext_set_output_logits(cleanup.batch, 0, true);
            if (llama_process(cleanup.ctx, LLAMA_PROCESS_TYPE_DECODE, cleanup.batch)) {
                fprintf(stderr, "decode failed at generation %d\n", g);
                return 1;
            }
            logits = llama_get_logits_ith(cleanup.ctx, 0);
            if (!logits) { fprintf(stderr, "no logits at generation %d\n", g); return 1; }
            pos++;
        }
        printf("\n");
        return 0;
    }

    FILE * o = fopen(out_path, "wb");
    if (!o) { fprintf(stderr, "cannot write %s\n", out_path); return 1; }
    const bool wrote = fwrite(logits, sizeof(float), static_cast<size_t>(n_vocab), o) == static_cast<size_t>(n_vocab);
    const bool closed = fclose(o) == 0;
    if (!wrote || !closed) { fprintf(stderr, "short write to %s\n", out_path); return 1; }

    std::vector<int> order(n_vocab);
    for (int i = 0; i < n_vocab; ++i) order[i] = i;
    const int top = n_vocab < 5 ? n_vocab : 5;
    std::partial_sort(order.begin(), order.begin() + top, order.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    printf("n_tokens=%zu n_vocab=%d\n", ids.size(), n_vocab);
    for (int i = 0; i < top; ++i) {
        printf("top%d id=%d logit=%.6f\n", i, order[i], logits[order[i]]);
    }
    return 0;
}
