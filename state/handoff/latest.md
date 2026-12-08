# Session handoff — 2026-12-08 (Session 3, diagnosis + safeguards)

## Objective

Diagnose the 2026-12-07/08 OpenCode output failure, add safeguards so it
cannot silently repeat, restore the project into `Inf-Pipeline-Fixed`, and leave
P1 ready to resume without losing the Session 1 engine WIP.

## Phase

P1 — Engine foundations + Qwen3 dense. **Partial**: safeguards and restore are
done; `inf-engine` is still red because four modules are unimplemented.

## Decisions made

- **Root cause**: the model's chain of thought quoted the Qwen3 reasoning
  sentinels while implementing the chat template; the serving layer matched the
  sentinel as its reasoning delimiter and exposed the rest of the CoT as the
  visible answer. That answer then collapsed into a repetition loop. Evidence:
  a 566,607-byte `text` part with zlib 0.010 and `Emit.` repeated 7,309 times;
  six splits across two sessions all land on the sentinel.
- **Live guard**: `scripts/agent/repetition_guard.py` (stdlib only) detects the
  loop from low zlib plus repeated lines/chunks. Default interrupt:
  `opencode api POST /api/session/<id>/interrupt` (the live route; the SDK calls
  the operation `abort`). Calibrated on the real artifacts, verified against a
  fake session.
- **Output cap**: `opencode-go/deepseek-v4.1-flash` gets `limit.output = 32768`
  in `~/.config/opencode/opencode.json` (backup kept). Applies on next start;
  no mid-session reload.
- **Sentinel convention**: never write the raw Qwen think-open/think-close
  sentinels in prose/docs/source; use `concat!` fragments in Rust or escaped
  notation in docs (`docs/AGENT-SAFEGUARDS.md`).
- **Restore strategy**: copied `../Inf-Pipeline` into `Inf-Pipeline-Fixed`
  (history + docs/state + engine WIP; 1.3 GB weights symlinked) instead of
  re-deriving from the docs.
- **Deferred**: pruning the 16 GB opencode DB (event table ~9.3 GB) is an
  optional maintenance task, not P1 work.

## Verification

| Claim | Command | Observed |
|---|---|---|
| 566 KB artifact is detected | `python3 scripts/agent/repetition_guard.py --check-file /var/tmp/opencode/diag/bigpart.json` | exit 1; `RUNAWAY: line-repeat 1489 (zlib 0.010)` |
| 110 KB artifact is detected | `python3 scripts/agent/repetition_guard.py --check-file /var/tmp/opencode/diag/bigpart2.json` | exit 1; `RUNAWAY: line-repeat 950 (zlib 0.070)` |
| normal code is not flagged | `python3 scripts/agent/repetition_guard.py --check-file crates/engine/src/gguf.rs` | exit 0; `clean (zlib 0.2668)` |
| normal README is not flagged | `python3 scripts/agent/repetition_guard.py --check-file README.md` | exit 0; `clean (zlib 0.5055)` |
| watcher aborts a live fake session | fake SQLite session + `--watch --strikes 1 --abort-cmd "touch <marker>"` | `RUNAWAY 1/1`; marker created; exit 0 |
| real interrupt route exists | `opencode api POST /api/session/ses_dada78e39ffe1ZH2YRoZj113pz/interrupt` | `{"interrupted":false}` |
| output cap written and valid JSON | config edit + `json.load` | `{'context': 1048576, 'output': 32768}`; backup `opencode.pre-safeguard-20261208T181908.json` |
| repo restored with history | `rsync` + `git log --oneline -3` | `a71c0fb chore: ignore downloaded tokenizer assets` |
| no raw sentinels in the tree | Python scan of tracked text | 0 files |
| engine still red (unchanged) | `cargo check -p inf-engine` | E0583 for `arch`, `chat`, `parity`, `tokenizer` |

## Risks and blockers

- **Blocker**: `inf-engine` does not compile until the four modules land. This is
  the first action of the next session.
- The guard detects after ~4 KiB; the 32k output cap is the independent hard
  bound and applies on the next start.
- The guard's default interrupt depends on the local opencode API; if the
  server is down it alerts but cannot stop generation.
- The 16 GB opencode DB can slow session load; prune + VACUUM is optional.
- The Session 1 engine WIP remains uncommitted on purpose (non-compiling).

## Uncommitted files

```
M  Cargo.lock
M  crates/engine/Cargo.toml
M  crates/engine/src/lib.rs
?? crates/engine/src/gguf.rs
?? crates/engine/src/kv_cache.rs
?? crates/engine/src/ops.rs
?? crates/engine/src/quant.rs
?? crates/engine/src/sampling.rs
```

`models/*.gguf` and the tokenizer JSON are git-ignored and symlinked to
`../Inf-Pipeline/models/`.

## Next actions

1. Start a fresh session in `/home/shafin/Opencode/Inf-Pipeline-Fixed`; read
   `state/session-state.json`, this file, `docs/activeContext.md`,
   `docs/AGENT-SAFEGUARDS.md`.
2. Restart the live guard for the new session:
   `setsid nohup python3 scripts/agent/repetition_guard.py --watch --session "$OPENCODE_SESSION_ID" --baseline --strikes 2 ...`
3. Write `crates/engine/src/{tokenizer,chat,parity}.rs`, `arch/mod.rs`,
   `arch/qwen3.rs`; run `cargo test -p inf-engine`; commit.
4. Add `tools/oracle/logits.cpp` + `scripts/parity.sh`; run the P1 gate
   (cosine ≥ 0.999, top-1 ≥ 4/5) and the 200-string tokenizer differential.
5. Finish P1 (embedding/reranker modes, `inf run`, coherent 200-token
   generation), then close the work-burst.
6. Optional: prune the opencode event table + VACUUM after a backup.

## Signposts for the next session

- Plan: `docs/plans/0001-roadmap.md` → **P1 — Engine foundations + Qwen3 dense**
- Spec: `docs/specs/0001-product-spec.md` §3.1, §4
- Architecture: `docs/ARCHITECTURE.md` → engine pipeline, `qwen3` section
- Last commit: `a71c0fb` (before this EOL commit; use `git log -1` for the EOL hash)
- Read first: `state/session-state.json`, this file, `docs/activeContext.md`,
  `docs/AGENT-SAFEGUARDS.md`
- Oracle checkout: `/var/tmp/opencode/llama.cpp` at `5c28615` (built CPU-only)
- Assets: model weights and tokenizer JSON are symlinked under `models/`
- Working tree: engine WIP uncommitted and red; do not discard it
- Guard: restart the watcher at session start; output cap 32768 is active after
  the next start/reload
