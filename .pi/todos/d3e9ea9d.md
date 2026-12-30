{
  "id": "d3e9ea9d",
  "title": "RF-06: Audit and shrink the 416 ms DenseF16GEMM share",
  "tags": [
    "roofline",
    "rf-06",
    "strix-halo",
    "prefill",
    "dense"
  ],
  "status": "closed",
  "created_at": "2026-12-30T13:49:38.232Z",
  "updated_at": "2026-12-30T14:49:08.913Z"
}

Group B / Strix Halo ROCm. Dense is 64.2% of prefill FLOPs. Per-shape profile (ssm_in, attn_in, ssm_out, hc_*, shared expert); promote eligible shapes to W8A8 int8 WMMA or faster grouped-raster Blood dense. Acceptance: KL <= 0.02 at N=4096, top-1 parity, >=1% end-to-end gain. Keep Gufo specialized kernels unless >1% payoff. See docs/roofline.md RF-06, BACKLOG item 11.

Audit 2026-12-30 on pp4096 3-pass trace (493.6 ms/pass dense): ssm_in 172.0 ms (35.9 TF), hc_mix_to 64.3 (20.8), pure q8f16reg ssm_out 50.3 (41.0), HcDown 47.7 (28.1), pure W8A8 46.8 (29.4), attn_in 44.8 (34.5), small_f16 router+ssm_ab 38.6 (5.3), pure sh_down/attn_up 13.3 (~29.6), PLE 7.4, indexer 7.1, other 1.3. A/B disabling pure-Blood q8f16reg for k<=512 (Gufo RegWGemm fallback): 1077.5 vs 1081.4 ms (0.36% noise), logits hash identical 2827740460930782018; per-kernel 13.8 vs 13.3 ms/pass, so keep pure small-K. No existing shape promotion clears >=1%; kill criterion applied: keep Gufo HcMix/HcDown/attn_in/small_f16 and pure ssm_out/sh_*/m>=512 W8A8. Further dense gains need structural work on hc_mix_to/small_f16 or native W8A8. Recorded in docs/roofline.md §1 and BACKLOG item 15.
