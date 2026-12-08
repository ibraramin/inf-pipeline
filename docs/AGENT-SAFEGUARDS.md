# Agent output safeguards

Updated 2026-12-08. Owner: orchestrator.

## Failure mode (2026-12-07/08)

Two sessions degenerated while implementing the Qwen3 chat template. The model
quoted the Qwen3 reasoning sentinels inside its own chain of thought; the
serving layer matched the sentinel as its reasoning delimiter, exposed the rest
of the CoT as the visible answer, and the answer collapsed into a repetition
loop.

Evidence (`session_part`, type `text`):

| session | part size | zlib | top repeated line |
|---|---|---|---|
| `ses_dada78e39ffe1ZH2YRoZj113pz` | 566,607 B | 0.010 | `Emit.` 7,309x |
| same | 109,994 B | 0.070 | `Emit.` 1,046x |
| same | 83,534 B | 0.214 | `Emit.` 1,109x |
| `ses_daaaf3597ffeQybHPHXCG1SxR0` | 150,839 B | 0.353 | `Emit.` 29x |

## Safeguard 1: live repetition guard

`scripts/agent/repetition_guard.py` — stdlib only.

```bash
# one-shot checks (exit 1 = runaway)
python3 scripts/agent/repetition_guard.py --check-file /var/tmp/opencode/diag/bigpart.json
python3 scripts/agent/repetition_guard.py --check-file README.md

# live session watch (2 consecutive detections, then interrupt)
python3 scripts/agent/repetition_guard.py --watch \
  --session "$OPENCODE_SESSION_ID" --baseline --strikes 2
```

Thresholds (tail = last 16 KiB, minimum 4 KiB of text):

- zlib ratio < 0.25 and a line repeated >= 200 times;
- zlib ratio < 0.20 and a 64-char chunk repeated >= 10 times;
- zlib ratio < 0.08.

The default interrupt is `opencode api POST /api/session/<id>/interrupt`
(the live route; the SDK calls the operation `abort`). Override with
`--abort-cmd`; `{session}` is substituted.

## Safeguard 2: model output cap

`~/.config/opencode/opencode.json` → `opencode-go/deepseek-v4.1-flash` →
`limit.output = 32768` (backup kept under `~/.config/opencode/backups/`).
The commandcode entry already had the same cap. Takes effect on the next
start/reload; do not reload mid-session.

## Safeguard 3: sentinel convention

Never write the raw Qwen think-open/think-close sentinels in prose, docs or
source. In Rust use `concat!("<", "think", ">")` fragments so the raw token
never appears in the file; in docs use escaped notation. Those sentinels can
terminate the agent's own reasoning channel and spill CoT into the answer.

## Verification (2026-12-08)

| Check | Result |
|---|---|
| 566 KB real artifact | `RUNAWAY: line-repeat 1489 (zlib 0.010)` |
| 110 KB real artifact | `RUNAWAY: line-repeat 950 (zlib 0.070)` |
| `crates/engine/src/gguf.rs` | `clean (zlib 0.2668)` |
| `README.md` | `clean (zlib 0.5055)` |
| fake session + watcher | detected, abort command ran, marker created |
| `POST /api/session/<closed>/interrupt` | `{"interrupted":false}` |

Limit: detection begins after ~4 KiB of runaway output; the first delta is
still streamed. The model-output cap is the independent hard bound.
