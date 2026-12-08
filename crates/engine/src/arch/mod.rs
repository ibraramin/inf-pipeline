//! Architecture runtimes.
//!
//! P1 ships the dense Qwen3 runtime; Phase 3 adds the Qwen3.5 hybrid
//! (`qwen35`) runtime alongside it.

pub mod qwen3;
pub mod qwen35;

pub use qwen3::{Qwen3Config, Qwen3Engine, Qwen3Error, Qwen3Session};
pub use qwen35::{Qwen35Config, Qwen35Engine, Qwen35Error, Qwen35Session};
