// Dump named intermediate tensors from llama.cpp for a token sequence.
//
//   llama_dump MODEL.gguf IDS.u32 OUTDIR NAME_SUBSTR [NAME_SUBSTR ...]
//
// Writes each matching tensor's raw bytes to OUTDIR/<name>.bin and prints its
// shape. Used to compare vein's forward pass layer by layer.
#include "llama.h"
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct Ctx {
    std::vector<std::string> filters;
    std::string outdir;
    int dumped = 0;
};

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    Ctx * c = (Ctx *)ud;
    if (ask) return true;
    if (!t || !t->name) return true;
    std::string name(t->name);
    bool match = false;
    for (auto & f : c->filters) {
        if (name.find(f) != std::string::npos) { match = true; break; }
    }
    if (!match) return true;
    size_t n = ggml_nbytes(t);
    std::vector<unsigned char> buf(n);
    ggml_backend_tensor_get(t, buf.data(), 0, n);
    std::string path = c->outdir + "/" + name + ".bin";
    for (auto & ch : path) if (ch == '/') ch = '/';
    FILE * f = fopen(path.c_str(), "wb");
    if (f) { fwrite(buf.data(), 1, n, f); fclose(f); }
    printf("dumped %s type=%s ne=[%lld,%lld,%lld,%lld] bytes=%zu\n", t->name, ggml_type_name(t->type),
           (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3], n);
    c->dumped++;
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s MODEL.gguf IDS.u32 OUTDIR NAME_SUBSTR...\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    const char * ids_path = argv[2];
    Ctx c;
    c.outdir = argv[3];
    for (int i = 4; i < argc; ++i) c.filters.push_back(argv[i]);

    FILE * f = fopen(ids_path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", ids_path); return 1; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<llama_token> ids(sz / 4);
    if (fread(ids.data(), 4, ids.size(), f) != ids.size()) return 1;
    fclose(f);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = (uint32_t)ids.size();
    cp.n_ubatch = (uint32_t)ids.size();
    cp.no_perf = true;
    cp.cb_eval = cb;
    cp.cb_eval_user_data = &c;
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
    printf("dumped %d tensors\n", c.dumped);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
