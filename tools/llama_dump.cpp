// Dump named intermediate tensors from llama.cpp for a token sequence.
//
//   llama_dump MODEL.gguf IDS.u32 OUTDIR NAME_SUBSTR [NAME_SUBSTR ...]
//
// Writes each matching tensor's raw bytes to OUTDIR/<name>.bin and prints its
// shape. Used to compare vein's forward pass layer by layer.
#include "llama.h"
#include "ggml.h"
#include "llama_dump_args.h"
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct Ctx {
    std::vector<std::string> filters;
    std::string outdir;
    int dumped = 0;
    int failed = 0;
};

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
}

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
    const size_t n = ggml_nbytes(t);
    std::vector<unsigned char> buf(n);
    ggml_backend_tensor_get(t, buf.data(), 0, n);
    std::string safe = name;
    for (char & ch : safe) {
        if (ch == '/' || ch == '\\' || ch == '\0') ch = '_';
    }
    std::string path = c->outdir + "/" + safe + ".bin";
    FILE * f = fopen(path.c_str(), "wb");
    bool ok = false;
    if (f) {
        ok = fwrite(buf.data(), 1, n, f) == n;
        if (fclose(f) != 0) ok = false;
    }
    if (!ok) {
        fprintf(stderr, "cannot write %s\n", path.c_str());
        c->failed++;
        return true;
    }
    printf("dumped %s type=%s ne=[%lld,%lld,%lld,%lld] bytes=%zu\n", t->name, ggml_type_name(t->type),
           (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3], n);
    c->dumped++;
    return true;
}

int main(int argc, char ** argv) {
    DumpArgs args;
    std::string arg_error;
    if (!parse_dump_args(argc, argv, args, arg_error)) {
        if (arg_error == "usage") {
            fprintf(stderr, "usage: %s MODEL.gguf IDS.u32 OUTDIR NAME_SUBSTR...\n", argv[0]);
            return 2;
        }
        fprintf(stderr, "%s\n", arg_error.c_str());
        return 2;
    }
    const char * model_path = args.model_path.c_str();
    const char * ids_path = args.ids_path.c_str();
    Ctx c;
    c.outdir = args.outdir;
    c.filters = args.filters;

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
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = static_cast<uint32_t>(ids.size());
    cp.n_ubatch = static_cast<uint32_t>(ids.size());
    cp.no_perf = true;
    cp.cb_eval = cb;
    cp.cb_eval_user_data = &c;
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
    printf("dumped %d tensors\n", c.dumped);
    return c.failed == 0 ? 0 : 1;
}
