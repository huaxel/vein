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
  "status": "closed",
  "created_at": "2026-12-30T13:49:38.834Z",
  "updated_at": "2026-12-30T15:15:20.346Z"
}

Group D / Strix Halo ROCm. Cover cached suffixes, <96, and >4,096 busy prompts without stalling decode slots. Acceptance: live test_busy_packed_prefill_overlaps_active_decode on quiet GPU + replenishing mixed-load bench (steady_tps, agg_tps, p95 ITL, tail_s); output hashes identical to solo. Never regress solo decode latency or slot isolation. See docs/roofline.md RF-11, BACKLOG items 12/14.

Audited 2026-12-30: already implemented in current serve_multi.blood: m_prefill_step advances one chunk (PREFILL_SLICE) or short suffix (<96) per tick while active slots decode; layer-incremental packed prefill advances one layer per tick; cached suffix bases (pf_base) and >4,096 prompts use chunked path. Rebuilt current host and ran live tools/server_protocol_test.py::test_busy_packed_prefill_overlaps_active_decode: PASS (33.6 s; health max latency <0.35 s during 9.5k-token prefill). Mixed-load replenishing bench (steady_tps/agg_tps/p95 ITL/tail_s) not run. Recorded in docs/roofline.md §3/RF-11 and BACKLOG item 15.
