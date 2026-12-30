"""End-to-end Qwen3.5-0.8B prefill/decode benchmark on ROCm/gfx1151.

Compares the native transformers PyTorch fallback with Hub kernels loaded through
the official `kernels`/`transformers` kernelize path:

  native  transformers fallback (no kernelize)
  vein    this repo's `vein-gdn-rocm` kernel (LocalLayerRepository or Hub
          LayerRepository)
  atlas   transformers 5.27's default `Qwen3_5GatedDeltaNet` mapping, which on
          gfx1151 resolves to `Atlas-Inference/gdn` (optional comparison)

Usage:
  VEIN_GDN_ROCM_LOCAL_REPO=/path/to/variant_dir \\
      python benchmarks/qwen35_e2e.py --model Qwen/Qwen3.5-0.8B \\
      --backends native,atlas,vein
"""

import argparse
import os
import statistics
import time
from pathlib import Path

import torch

DEVICE = "cuda"


def _load_backend(model_dir, backend):
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = (
        Qwen3_5ForConditionalGeneration.from_pretrained(model_dir, dtype=torch.bfloat16)
        .to(DEVICE)
        .eval()
    )
    if backend == "native":
        return tokenizer, model, {}

    from kernels import (
        Device,
        LocalLayerRepository,
        Mode,
        ROCMProperties,
        get_kernelized_layers,
        use_kernel_mapping,
    )

    if backend == "atlas":
        model.set_use_kernels(True, mode=Mode.INFERENCE)
    elif backend == "vein":
        from transformers.integrations.hub_kernels import (
            kernelize as hf_kernelize,
            register_kernel_mapping_transformers,
        )

        local = os.environ.get("VEIN_GDN_ROCM_LOCAL_REPO")
        if local:
            repo = LocalLayerRepository(
                repo_path=Path(local), layer_name="Qwen3_5GatedDeltaNet"
            )
        else:
            from kernels import LayerRepository

            repo = LayerRepository(
                repo_id=os.environ.get("VEIN_GDN_ROCM_REPO", "huaxel/vein-gdn-rocm"),
                layer_name="Qwen3_5GatedDeltaNet",
                version=int(os.environ.get("VEIN_GDN_ROCM_VERSION", "1")),
                trust_remote_code=True,
            )
        register_kernel_mapping_transformers()
        device = Device(
            type="rocm", properties=ROCMProperties(min_capability=115, max_capability=115)
        )
        with use_kernel_mapping({"Qwen3_5GatedDeltaNet": {device: repo}}):
            hf_kernelize(model, mode=Mode.INFERENCE)
    else:
        raise ValueError(f"unknown backend: {backend}")

    info = get_kernelized_layers(model)
    return tokenizer, model, {name: str(layer.repo) for name, layer in info.layers.items()}


def greedy_run(model, prompt_ids, n_decode):
    """One prefill + n_decode-1 greedy decode steps; return timings and tokens."""
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache(config=model.config)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(input_ids=prompt_ids, cache=cache, use_cache=True)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0

    next_id = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    tokens = [int(next_id.item())]
    decode_s = 0.0
    for _ in range(max(n_decode - 1, 0)):
        t0 = time.perf_counter()
        out = model(input_ids=next_id, cache=cache, use_cache=True)
        torch.cuda.synchronize()
        decode_s += time.perf_counter() - t0
        next_id = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tokens.append(int(next_id.item()))
    return prefill_s, decode_s, tokens


def benchmark(model, prompt_ids, n_decode, repeats=3):
    # Warm up kernels and GEMM algorithm selection at the measured prompt length
    # (first prefill at a new sequence length can otherwise include autotune cost).
    greedy_run(model, prompt_ids, min(n_decode, 4))
    prefill_ms = []
    decode_tok_s = []
    tokens_ref = None
    for _ in range(repeats):
        prefill_s, decode_s, tokens = greedy_run(model, prompt_ids, n_decode)
        prefill_ms.append(prefill_s * 1e3)
        decode_tok_s.append((n_decode - 1) / decode_s if decode_s > 0 else float("inf"))
        if tokens_ref is None:
            tokens_ref = tokens
        else:
            assert tokens == tokens_ref, "greedy tokens changed between repeats"
    return (
        statistics.median(prefill_ms),
        (min(prefill_ms), max(prefill_ms)),
        statistics.median(decode_tok_s),
        (min(decode_tok_s), max(decode_tok_s)),
        tokens_ref,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--prompt-repeat", type=int, default=8)
    parser.add_argument("--decode-tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--backends", default="native,vein", help="comma-separated: native,atlas,vein"
    )
    args = parser.parse_args()
    if args.prompt_repeat < 0 or args.decode_tokens < 1 or args.repeats < 1:
        parser.error("prompt-repeat must be >= 0; decode-tokens and repeats must be >= 1")

    if not torch.cuda.is_available() or torch.version.hip is None:
        raise SystemExit("benchmark needs a ROCm PyTorch build with a GPU")

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    if not backends:
        parser.error("--backends must list at least one backend")
    unknown = [b for b in backends if b not in ("native", "atlas", "vein")]
    if unknown:
        parser.error(f"unknown backend(s): {', '.join(unknown)}")
    prompt = "The quick brown fox jumps over the lazy dog. " * args.prompt_repeat

    results = {}
    token_sequences = {}
    prompt_tokens = None
    for backend in backends:
        tokenizer, model, layers = _load_backend(args.model, backend)
        prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(DEVICE)
        prompt_tokens = prompt_ids.shape[1]
        gdn_layers = sum(name.endswith("linear_attn") for name in layers)
        print(
            f"backend={backend:6s} dtype=bfloat16 prompt_tokens={prompt_tokens} "
            f"decode_tokens={args.decode_tokens} gdn_kernel_layers={gdn_layers}"
        )
        if backend != "native":
            sample = {
                k: v for k, v in layers.items() if k.endswith("linear_attn")
            }
            if sample:
                first_key = next(iter(sample))
                print(f"  layer repo: {sample[first_key]}")
        with torch.inference_mode():
            (
                prefill_ms,
                prefill_range,
                decode_tok_s,
                decode_range,
                tokens,
            ) = benchmark(model, prompt_ids, args.decode_tokens, args.repeats)
        results[backend] = (prefill_ms, decode_tok_s)
        token_sequences[backend] = tokens
        print(
            f"  prefill median={prefill_ms:7.2f} ms (range {prefill_range[0]:.1f}-{prefill_range[1]:.1f})  "
            f"decode median={decode_tok_s:6.2f} tok/s (range {decode_range[0]:.1f}-{decode_range[1]:.1f})"
        )
        del model
        torch.cuda.empty_cache()

    ref = token_sequences[backends[0]]
    for backend in backends[1:]:
        other = token_sequences[backend]
        common = 0
        while common < min(len(ref), len(other)) and ref[common] == other[common]:
            common += 1
        print(
            f"greedy match vs {backends[0]}: {backend} common_prefix={common}/{len(ref)}"
        )

    if "native" in results:
        base_pf, base_dec = results["native"]
        for backend in backends:
            if backend == "native":
                continue
            pf, dec = results[backend]
            print(
                f"{backend}: prefill {base_pf / pf:.2f}x, "
                f"decode {dec / base_dec:.2f}x vs native"
            )


if __name__ == "__main__":
    main()
