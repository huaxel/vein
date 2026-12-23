//! Rust control for vein's Blood sampler port: runs Gufo's own
//! `gufo_sampling_greedy` (gufo 072d5398) over the same rows and penalties
//! files, with the same cases and timing method as `vein sampler-bench`.
//!
//! usage: gufo-sampler-bench DIR [vocab] [reps] [topk]
//! (greedy writes DIR/tokens.rust.u32; topk writes DIR/topk.rust.bin)
use gufo_logit_sampler::{
    GufoSamplingConfig, GufoSamplingOutput, GufoSamplingPenalty, GufoSamplingProbability,
    GufoSamplingStatus,
};
use std::ffi::c_void;
use std::time::Instant;

// The crate's C ABI (#[unsafe(no_mangle)] in src/abi.rs), called exactly as
// Gufo's C++ sampler calls it through include/gufo/logit_sampler.h.
unsafe extern "C" {
    fn gufo_sampling_greedy(
        config: *const GufoSamplingConfig,
        logits: *const f32,
        len: usize,
        penalties: *const GufoSamplingPenalty,
        penalty_count: usize,
        mask: *const u8,
        mask_len: usize,
        token: *mut u32,
    ) -> GufoSamplingStatus;
    fn gufo_sampling_selected_distribution(
        config: *const GufoSamplingConfig,
        logits: *const f32,
        len: usize,
        penalties: *const GufoSamplingPenalty,
        penalty_count: usize,
        out: *const GufoSamplingOutput,
    ) -> GufoSamplingStatus;
    fn gufo_sampling_sample(
        entries: *const GufoSamplingProbability,
        len: usize,
        rng_state: *mut u64,
        token: *mut u32,
    ) -> GufoSamplingStatus;
}

/// Gufo's C++ EntrySink: appends to a caller vector.
unsafe extern "C" fn append(
    context: *mut c_void,
    entries: *const GufoSamplingProbability,
    len: usize,
) -> bool {
    // SAFETY: context is the &mut Vec passed below; entries holds len values.
    let out = unsafe { &mut *(context as *mut Vec<GufoSamplingProbability>) };
    out.extend_from_slice(unsafe { std::slice::from_raw_parts(entries, len) });
    true
}

/// Gufo's Qwen4 defaults (PresetDefaults(kQwen38)) as SamplerState::Sample
/// runs them: Distribution() -> selected_distribution, then sample.
fn topk_bench(dir: &str, rows: &[f32], vocab: usize, pens: &[GufoSamplingPenalty], reps: usize) {
    let n_rows = rows.len() / vocab;
    let cases = [
        ("qwen-thinking", 1.0f32, 0.95f32, 0.0f32, false),
        ("qwen-nothink", 0.7, 0.8, 1.5, true),
    ];
    let mut digest: Vec<u8> = Vec::new();
    let mut dist: Vec<GufoSamplingProbability> = Vec::with_capacity(256);
    for (name, temperature, top_p, presence, use_p) in cases {
        let config = GufoSamplingConfig {
            temperature,
            top_k: 20,
            top_p,
            min_p: 0.0,
            min_keep: 0,
            repeat_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: presence,
        };
        let p: &[GufoSamplingPenalty] = if use_p { pens } else { &[] };
        let mut times: Vec<f64> = Vec::new();
        let mut tok_sum = 0u64;
        for rep in 0..reps {
            let last = rep + 1 == reps;
            let mut state: u64 = 0x5EED;
            tok_sum = 0;
            let t0 = Instant::now();
            for r in 0..n_rows {
                let row = &rows[r * vocab..(r + 1) * vocab];
                dist.clear();
                let out = GufoSamplingOutput {
                    context: &mut dist as *mut Vec<GufoSamplingProbability> as *mut c_void,
                    append: Some(append),
                };
                let mut tok = 0u32;
                // SAFETY: every pointer is valid for its length.
                unsafe {
                    let s = gufo_sampling_selected_distribution(
                        &config,
                        row.as_ptr(),
                        row.len(),
                        if p.is_empty() { std::ptr::null() } else { p.as_ptr() },
                        p.len(),
                        &out,
                    );
                    assert!(matches!(s, GufoSamplingStatus::Ok), "distribution failed");
                    let s = gufo_sampling_sample(dist.as_ptr(), dist.len(), &mut state, &mut tok);
                    assert!(matches!(s, GufoSamplingStatus::Ok), "sample failed");
                }
                tok_sum += u64::from(tok);
                if last {
                    digest.extend_from_slice(&tok.to_le_bytes());
                    digest.extend_from_slice(&(dist.len() as u32).to_le_bytes());
                    for e in &dist {
                        digest.extend_from_slice(&e.token.to_le_bytes());
                        digest.extend_from_slice(&e.value.to_bits().to_le_bytes());
                    }
                }
            }
            times.push(t0.elapsed().as_nanos() as f64 / n_rows as f64);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "rust topk case={name} rows={n_rows} reps={reps} median_ns_per_token={:.0} min_ns_per_token={:.0} token_sum={tok_sum}",
            times[times.len() / 2],
            times[0]
        );
    }
    std::fs::write(format!("{dir}/topk.rust.bin"), digest).unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = &args[1];
    let vocab: usize = args.get(2).map_or(248_320, |v| v.parse().unwrap());
    let reps: usize = args.get(3).map_or(15, |v| v.parse().unwrap());
    let raw = std::fs::read(format!("{dir}/rows.f32")).unwrap();
    let rows: Vec<f32> =
        raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let praw = std::fs::read(format!("{dir}/penalties.u32")).unwrap();
    let pens: Vec<GufoSamplingPenalty> = praw
        .chunks_exact(12)
        .map(|b| GufoSamplingPenalty {
            token: u32::from_le_bytes(b[0..4].try_into().unwrap()),
            generated_count: u32::from_le_bytes(b[4..8].try_into().unwrap()),
            repeated: u32::from_le_bytes(b[8..12].try_into().unwrap()),
        })
        .collect();
    if args.get(4).map(String::as_str) == Some("topk") {
        topk_bench(dir, &rows, vocab, &pens, reps);
        return;
    }
    let n_rows = rows.len() / vocab;
    // name, repeat, frequency, presence, use penalties: same as sampler_cases()
    let cases = [
        ("plain", 1.0f32, 0.0f32, 0.0f32, false),
        ("qwen-presence", 1.0, 0.0, 1.5, true),
        ("all-penalties", 1.3, 0.2, 1.5, true),
    ];
    let mut tokens_out: Vec<u8> = Vec::new();
    for (name, rp, fp, pp, use_p) in cases {
        let config = GufoSamplingConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            min_keep: 0,
            repeat_penalty: rp,
            frequency_penalty: fp,
            presence_penalty: pp,
        };
        let p: &[GufoSamplingPenalty] = if use_p { &pens } else { &[] };
        let mut times: Vec<f64> = Vec::new();
        let mut chosen: Vec<u32> = Vec::new();
        for _ in 0..reps {
            chosen.clear();
            let t0 = Instant::now();
            for r in 0..n_rows {
                let row = &rows[r * vocab..(r + 1) * vocab];
                let mut tok = 0u32;
                // SAFETY: every pointer is valid for its length.
                let status = unsafe {
                    gufo_sampling_greedy(
                        &config,
                        row.as_ptr(),
                        row.len(),
                        if p.is_empty() { std::ptr::null() } else { p.as_ptr() },
                        p.len(),
                        std::ptr::null(),
                        0,
                        &mut tok,
                    )
                };
                assert!(matches!(status, GufoSamplingStatus::Ok), "greedy failed");
                chosen.push(tok);
            }
            times.push(t0.elapsed().as_nanos() as f64 / n_rows as f64);
        }
        for t in &chosen {
            tokens_out.extend_from_slice(&t.to_le_bytes());
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let sum: u64 = chosen.iter().map(|&t| u64::from(t)).sum();
        println!(
            "rust greedy case={name} rows={n_rows} reps={reps} median_ns_per_token={:.0} min_ns_per_token={:.0} token_sum={sum}",
            times[times.len() / 2],
            times[0]
        );
    }
    std::fs::write(format!("{dir}/tokens.rust.u32"), tokens_out).unwrap();
}
