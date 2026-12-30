{
  "id": "dd37ddc8",
  "title": "RF-11: Unify continuous prefill/decode chunk mixing on Strix Halo",
  "tags": [
    "roofline",
    "rf-11",
    "strix-halo",
    "serving",
    "scheduling"
  ],
  "status": "open",
  "created_at": "2026-12-30T13:49:38.834Z",
  "updated_at": "2026-12-30T13:49:38.835Z"
}

Group D / Strix Halo ROCm. Cover cached suffixes, <96, and >4,096 busy prompts without stalling decode slots. Acceptance: live test_busy_packed_prefill_overlaps_active_decode on quiet GPU + replenishing mixed-load bench (steady_tps, agg_tps, p95 ITL, tail_s); output hashes identical to solo. Never regress solo decode latency or slot isolation. See docs/roofline.md RF-11, BACKLOG items 12/14.
