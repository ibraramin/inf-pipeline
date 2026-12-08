//! Prefill gate: the blocked prefill path must produce the same logits as
//! feeding the prompt token by token.
//!
//! Run with:
//! `cargo test --release -p inf-engine --test prefill_batch -- --ignored --nocapture`
//!
//! Requires the pinned assets at `models/Qwen3-0.6B-Q4_K_M.gguf` and
//! `models/Qwen3-0.6B-tokenizer.json` (see `scripts/fetch-models.sh`).
//!
//! The batched path calls the same fused dot for every `(row, token)` pair as
//! the decode path, in the same block order, so the logits are expected to be
//! bit-identical and the gate asserts exact equality. A future micro-kernel
//! that changes the accumulation order (e.g. a register-blocked GEMM) must
//! either preserve exact equality or deliberately re-negotiate this gate.

use std::path::{Path, PathBuf};
use std::time::Instant;

use inf_engine::parity::{argmax, cosine};
use inf_engine::{Qwen3Engine, TokenizerAdapter};

const MODEL: &str = "models/Qwen3-0.6B-Q4_K_M.gguf";
const TOKENIZER: &str = "models/Qwen3-0.6B-tokenizer.json";

const PROMPTS: &[&str] = &[
    "The capital of France is",
    "def fibonacci(n):",
    "Explain in plain language how a computer executes a program: the CPU \
     fetches an instruction, decodes it, and produces output. Keep it under \
     two hundred words and do not use lists.",
];

/// Integration tests run from the crate directory; anchor to the workspace.
fn asset(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
}

#[test]
#[ignore = "model prefill gate: run in release mode with the pinned Q4_K_M image"]
fn batched_prefill_matches_per_token_decode() {
    let model = asset(MODEL);
    let tokenizer_path = asset(TOKENIZER);
    assert!(
        model.exists(),
        "missing {MODEL}; run scripts/fetch-models.sh --only qwen3-0.6b-q4_k_m"
    );
    assert!(
        tokenizer_path.exists(),
        "missing {TOKENIZER}; run scripts/fetch-models.sh --only qwen3-0.6b-tokenizer"
    );

    let tokenizer = TokenizerAdapter::from_file(&tokenizer_path).unwrap();
    let engine = Qwen3Engine::load(&model).unwrap();

    let mut prompts: Vec<String> = PROMPTS.iter().map(|p| (*p).to_string()).collect();
    // A ~300-token prompt: the prefill win grows with prompt length because the
    // per-token path re-streams every weight row for each token.
    prompts.push("Explain how a CPU fetches, decodes and executes an instruction, ".repeat(20));

    let mut min_cos = 1.0f32;
    let mut mismatches = 0usize;
    for (index, prompt) in prompts.iter().enumerate() {
        let ids = tokenizer.encode(prompt, false).unwrap();
        let batched_start = Instant::now();
        let batched = engine.prefill(&ids).unwrap();
        let batched_time = batched_start.elapsed();
        let stepwise_start = Instant::now();
        let stepwise = engine.prefill_all(&ids).unwrap();
        let stepwise_time = stepwise_start.elapsed();

        let reference = stepwise.last().expect("non-empty prompt");
        let cos = cosine(&batched, reference).unwrap();
        if argmax(&batched) != argmax(reference) {
            mismatches += 1;
        }
        // Exact equality is the contract: both paths run the same fused dot for
        // every (row, token) pair in the same block order, so batched prefill
        // must not merely be close, it must be bit-identical.
        if batched != *reference {
            mismatches += 1;
        }
        min_cos = min_cos.min(cos);
        println!(
            "prompt {} ({} tokens): batched vs per-token cosine {cos:.9}, top-1 {}; \
             batched {:.1} ms vs stepwise {:.1} ms ({:.2}x)",
            index + 1,
            ids.len(),
            if argmax(&batched) == argmax(reference) {
                "match"
            } else {
                "MISMATCH"
            },
            batched_time.as_secs_f64() * 1e3,
            stepwise_time.as_secs_f64() * 1e3,
            stepwise_time.as_secs_f64() / batched_time.as_secs_f64().max(1e-9),
        );

        // Every prefix must match the stepwise logits at that position: this
        // catches a cache-append order or position-offset regression that only
        // shows up mid-prompt. Prefix re-runs are quadratic, so keep them to
        // short prompts.
        for k in 1..ids.len().min(40) {
            let prefix = engine.prefill(&ids[..k]).unwrap();
            let prefix_cos = cosine(&prefix, &stepwise[k - 1]).unwrap();
            if argmax(&prefix) != argmax(&stepwise[k - 1]) {
                mismatches += 1;
            }
            if prefix != stepwise[k - 1] {
                mismatches += 1;
            }
            min_cos = min_cos.min(prefix_cos);
        }
    }

    println!(
        "prefill gate: min cosine {min_cos:.9} (floor 0.99999), exact/top-1 mismatches {mismatches}"
    );
    assert!(min_cos >= 0.99999, "min prefill cosine {min_cos} < 0.99999");
    assert_eq!(
        mismatches, 0,
        "batched prefill must be bit-identical to per-token decode: {mismatches} mismatches"
    );
}
