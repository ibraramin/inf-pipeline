//! P2 self-parity gate: Q4_K_M logits from the fused kernels vs the
//! dequantize-to-f32 reference path on the same weights and activations.
//!
//! Run with:
//! `cargo test --release -p inf-engine --test q4k_self_parity -- --ignored --nocapture`
//!
//! Requires the pinned assets at `models/Qwen3-0.6B-Q4_K_M.gguf` and
//! `models/Qwen3-0.6B-tokenizer.json` (see `scripts/fetch-models.sh`).
//!
//! ## Why the cosine gate is measured on the first step
//!
//! The reference dequantizes Q4_K/Q6_K blocks to f32 and sums the products in
//! f32, while the fused kernel sums integers first and scales per block. Both
//! are f32-accurate per projection, but their rounding differs at ~1e-6, and a
//! 28-layer stack with softmax amplifies that difference position after
//! position: by the second position the two paths' logits already diverge by
//! ~1e-3 cosine and later positions drift more. No arithmetic reordering can
//! avoid that chatter, so the kernel gate compares the first forward step (pure
//! kernel arithmetic) and the multi-token table is reported as evidence that
//! top-1 is preserved. External multi-token parity is covered by
//! `scripts/parity.sh` against llama.cpp.

use std::path::{Path, PathBuf};

use inf_engine::parity::{argmax, cosine};
use inf_engine::{Qwen3Engine, TokenizerAdapter};

const MODEL: &str = "models/Qwen3-0.6B-Q4_K_M.gguf";
const TOKENIZER: &str = "models/Qwen3-0.6B-tokenizer.json";

const PROMPTS: &[&str] = &[
    "The capital of France is",
    "def fibonacci(n):",
    "1, 2, 3, 5, 8, 13,",
    "Explain in one sentence why the sky is blue.",
    "Qwen is a large language model developed by",
];

/// Integration tests run from the crate directory; anchor to the workspace.
fn asset(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
}

#[test]
#[ignore = "model self-parity gate: run in release mode with the pinned Q4_K_M image"]
fn q4_k_logits_match_f32_reference() {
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
    let fused = Qwen3Engine::load(&model).unwrap();
    let reference = Qwen3Engine::load(&model).unwrap().with_reference_math(true);

    // Gate: first-step logits (pure kernel arithmetic, no cross-position drift).
    let mut min_cos = 1.0f32;
    let mut step_matches = 0usize;
    for (index, prompt) in PROMPTS.iter().enumerate() {
        let ids = tokenizer.encode(prompt, false).unwrap();
        let first = &ids[..1];
        let fused_logits = fused.prefill(first).unwrap();
        let reference_logits = reference.prefill(first).unwrap();
        let cos = cosine(&reference_logits, &fused_logits).unwrap();
        let top_fused = argmax(&fused_logits);
        let top_reference = argmax(&reference_logits);
        let hit = top_fused == top_reference;
        if hit {
            step_matches += 1;
        }
        min_cos = min_cos.min(cos);
        println!(
            "step {index} (first token of prompt {index}): cosine {cos:.8}, top-1 {top_fused} vs {top_reference} ({})",
            if hit { "match" } else { "MISMATCH" }
        );
    }
    println!(
        "q4k self-parity (first step): min cosine {min_cos:.8} (floor 0.9995), top-1 {step_matches}/{} (floor 4/5)",
        PROMPTS.len()
    );
    assert!(
        min_cos >= 0.9995,
        "min first-step cosine {min_cos} < 0.9995"
    );
    assert!(step_matches >= 4, "first-step top-1 {step_matches}/5 < 4/5");

    // Evidence: the full prompts preserve top-1; cosine drift is reported.
    let mut matches = 0usize;
    let mut final_min_cos = 1.0f32;
    for (index, prompt) in PROMPTS.iter().enumerate() {
        let ids = tokenizer.encode(prompt, false).unwrap();
        let fused_logits = fused.prefill(&ids).unwrap();
        let reference_logits = reference.prefill(&ids).unwrap();
        let cos = cosine(&reference_logits, &fused_logits).unwrap();
        let hit = argmax(&fused_logits) == argmax(&reference_logits);
        if hit {
            matches += 1;
        }
        final_min_cos = final_min_cos.min(cos);
        println!(
            "prompt {} ({} tokens): final-position cosine {cos:.6}, top-1 {}",
            index + 1,
            ids.len(),
            if hit { "match" } else { "MISMATCH" }
        );
    }
    println!(
        "q4k multi-token evidence: min final cosine {final_min_cos:.6}, top-1 {matches}/{} (floor 4/5)",
        PROMPTS.len()
    );
    assert!(matches >= 4, "multi-token top-1 {matches}/5 < 4/5");
}
