// Reference dequantization from upstream ggml, for the R03 model-vs-code cross-check.
//
// usage: ggml-dequant FORMAT INPUT.bin
//
// FORMAT is q4k, q5k, q6k or q8_0, where INPUT.bin is a flat sequence of whole
// blocks, or f16, where it is a flat sequence of little-endian binary16 bit
// patterns. Writes one 8-hex-digit f32 bit pattern per element, block-major, so
// the caller can compare bit-exact against its own decode without depending on
// printf float formatting.
//
// The block structs are opaque here on purpose: only the byte size and the
// entry point matter, which keeps this harness independent of ggml's headers
// and of the version it was linked against.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern float ggml_fp16_to_fp32(uint16_t h);
extern void dequantize_row_q4_K(const void *x, float *y, int64_t k);
extern void dequantize_row_q5_K(const void *x, float *y, int64_t k);
extern void dequantize_row_q6_K(const void *x, float *y, int64_t k);
extern void dequantize_row_q8_0(const void *x, float *y, int64_t k);

typedef void (*dequant_fn)(const void *, float *, int64_t);

static int resolve(const char *name, size_t *block_bytes, int64_t *elems, dequant_fn *fn) {
    if (strcmp(name, "q4k") == 0) { *block_bytes = 144; *elems = 256; *fn = dequantize_row_q4_K; return 0; }
    if (strcmp(name, "q5k") == 0) { *block_bytes = 176; *elems = 256; *fn = dequantize_row_q5_K; return 0; }
    if (strcmp(name, "q6k") == 0) { *block_bytes = 210; *elems = 256; *fn = dequantize_row_q6_K; return 0; }
    if (strcmp(name, "q8_0") == 0) { *block_bytes = 34; *elems = 32; *fn = dequantize_row_q8_0; return 0; }
    return -1;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s FORMAT BLOCKS.bin\n", argv[0]);
        return 2;
    }
    size_t block_bytes = 0;
    int64_t elems = 0;
    dequant_fn fn = NULL;
    const int halves = strcmp(argv[1], "f16") == 0;
    if (!halves) {
        if (resolve(argv[1], &block_bytes, &elems, &fn) != 0) {
            fprintf(stderr, "unknown format: %s\n", argv[1]);
            return 2;
        }
    } else {
        block_bytes = 2;
        elems = 1;
    }

    FILE *f = fopen(argv[2], "rb");
    if (!f) { perror("open"); return 2; }
    if (fseek(f, 0, SEEK_END) != 0) { perror("seek"); fclose(f); return 2; }
    long size = ftell(f);
    if (size < 0 || (size_t)size % block_bytes != 0) {
        fprintf(stderr, "file size %ld is not a whole number of %zu-byte blocks\n", size, block_bytes);
        fclose(f);
        return 2;
    }
    rewind(f);
    unsigned char *data = malloc((size_t)size ? (size_t)size : 1);
    if (!data) { fclose(f); return 2; }
    if (fread(data, 1, (size_t)size, f) != (size_t)size) { perror("read"); free(data); fclose(f); return 2; }
    fclose(f);

    if (halves) {
        for (size_t i = 0; i < (size_t)size / 2; ++i) {
            uint16_t h = (uint16_t)(data[2 * i] | (data[2 * i + 1] << 8));
            float v = ggml_fp16_to_fp32(h);
            uint32_t bits;
            memcpy(&bits, &v, sizeof bits);
            printf("%08x\n", bits);
        }
        free(data);
        return 0;
    }

    float *out = malloc(sizeof(float) * (size_t)elems);
    if (!out) { free(data); return 2; }
    size_t blocks = (size_t)size / block_bytes;
    for (size_t b = 0; b < blocks; ++b) {
        fn((const void *)(data + b * block_bytes), out, elems);
        for (int64_t i = 0; i < elems; ++i) {
            uint32_t bits;
            memcpy(&bits, &out[i], sizeof bits);
            printf("%08x\n", bits);
        }
    }
    free(out);
    free(data);
    return 0;
}
