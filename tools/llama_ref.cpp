// Reference logits from llama.cpp for a token-id sequence.
//
//   llama_ref MODEL.gguf IDS.u32 OUT.f32 [n_ctx]
//
// Reads u32 LE token ids, decodes them in one batch on the Metal backend,
// writes the last position's logits (f32 LE, n_vocab values) to OUT.f32 and
// prints the top-5 tokens. Used to verify vein's own forward pass.
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s MODEL.gguf IDS.u32 OUT.f32 [n_ctx]\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    const char * ids_path = argv[2];
    const char * out_path = argv[3];
    int n_ctx = argc >= 5 ? atoi(argv[4]) : 512;

    FILE * f = fopen(ids_path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", ids_path); return 1; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<llama_token> ids(sz / 4);
    if (fread(ids.data(), 4, ids.size(), f) != ids.size()) { fprintf(stderr, "short read\n"); return 1; }
    fclose(f);
    if (ids.empty()) { fprintf(stderr, "no tokens\n"); return 1; }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (argc >= 6 && strcmp(argv[4], "gen") == 0) ? 64 : n_ctx;
    cp.n_batch = (uint32_t)ids.size();
    cp.n_ubatch = (uint32_t)ids.size();
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    llama_batch_ext_clear(batch);
    for (size_t i = 0; i < ids.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, ids[i]);
        const llama_pos pos = (llama_pos)i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    llama_batch_ext_set_output_logits(batch, (int32_t)ids.size() - 1, true);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
        fprintf(stderr, "decode failed\n");
        return 1;
    }
    const float * logits = llama_get_logits_ith(ctx, (int32_t)ids.size() - 1);
    if (!logits) { fprintf(stderr, "no logits\n"); return 1; }

    if (argc >= 6 && strcmp(argv[4], "gen") == 0) {
        int n_gen = atoi(argv[5]);
        printf("generated:");
        llama_pos pos = (llama_pos)ids.size();
        for (int g = 0; g < n_gen; ++g) {
            int best = 0;
            for (int i = 1; i < n_vocab; ++i) if (logits[i] > logits[best]) best = i;
            printf(" %d", best);
            llama_batch_ext_clear(batch);
            const int32_t idx = llama_batch_ext_add_token(batch, 0, best);
            llama_batch_ext_set_pos(batch, idx, &pos);
            llama_batch_ext_set_output_logits(batch, 0, true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { fprintf(stderr, "decode failed\n"); return 1; }
            logits = llama_get_logits_ith(ctx, 0);
            pos++;
        }
        printf("\n");
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    FILE * o = fopen(out_path, "wb");
    if (!o) { fprintf(stderr, "cannot write %s\n", out_path); return 1; }
    fwrite(logits, sizeof(float), (size_t)n_vocab, o);
    fclose(o);

    std::vector<int> order(n_vocab);
    for (int i = 0; i < n_vocab; ++i) order[i] = i;
    std::partial_sort(order.begin(), order.begin() + 5, order.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    printf("n_tokens=%zu n_vocab=%d\n", ids.size(), n_vocab);
    for (int i = 0; i < 5; ++i) {
        printf("top%d id=%d logit=%.6f\n", i, order[i], logits[order[i]]);
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
