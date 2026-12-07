//! `inf` — the Inf-Pipeline command-line interface.
//!
//! Phase 1 adds `inf run`, `inf serve`, `inf embed`, `inf bench` and `inf eval`.
//! Phase 0 only reports versions so the workspace has a runnable binary and the
//! CI can prove the toolchain end to end.

fn main() {
    println!(
        "inf {} (engine {})",
        env!("CARGO_PKG_VERSION"),
        inf_engine::VERSION
    );
    println!("status: phase 0 scaffold — see docs/plans/0001-roadmap.md");
}
