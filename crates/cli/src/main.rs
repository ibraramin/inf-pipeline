//! `inf` — the Inf-Pipeline command-line interface.
//!
//! P1 ships the two local modes the engine needs to prove itself:
//!
//! - `inf run` — ChatML prompt → prefill → incremental decode with the pinned
//!   sampler, stopping at `im_end`/`endoftext`.
//! - `inf embed` — last-token-pooled, L2-normalized embeddings with the official
//!   `Instruct: ...\nQuery:` prefix, plus cosine comparisons for sanity checks.
//!
//! No argument-parsing dependency: the flag set is small and stable, and the
//! engine workspace keeps its dependency budget for the inference path.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use sha2::{Digest, Sha256};

use inf_engine::chat::visible_answer;
use inf_engine::parity::cosine;
use inf_engine::sampling::{sample, Rng, SamplerParams};
use inf_engine::{
    truncate_embedding, Model, Qwen3Engine, RerankIds, TokenizerAdapter, RERANK_DEFAULT_INSTRUCTION,
};
use inf_rag::{
    answer_with_citations, breadcrumb, build_judge_prompt, chunk_doc, faithfulness_mean,
    hybrid_search, ingest_path, load_golden, mmr_select, parse_judge_score, precision_at_k,
    recall_at_k, reciprocal_rank, AbstainReason, AnswerOutcome, ChunkerConfig, CitationGenerator,
    EvalKind, GoldChunkRef, HybridHit, RagStore, RetrievedChunk, SourceFormat, MIN_TOP_COSINE,
};

/// CLI failure: a plain message (exit 1) or a usage error (exit 2).
#[derive(Debug)]
enum CliError {
    Message(String),
    Usage(String),
}

impl From<String> for CliError {
    fn from(message: String) -> Self {
        Self::Message(message)
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(CliError::Message(message)) => {
            eprintln!("inf: {message}");
            ExitCode::FAILURE
        }
        Err(CliError::Usage(message)) => {
            eprintln!("inf: {message}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<(), CliError> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    match argv.first().map(String::as_str) {
        None | Some("version") | Some("--version") | Some("-V") => {
            println!(
                "inf {} (engine {})",
                env!("CARGO_PKG_VERSION"),
                inf_engine::VERSION
            );
            println!("capabilities: {}", inf_engine::CAPABILITIES.join(", "));
            Ok(())
        }
        Some("config") => cmd_config(&argv[1..]),
        Some("run") => cmd_run(&argv[1..]).map_err(CliError::from),
        Some("--selftest") => cmd_selftest(&argv[1..]).map_err(CliError::from),
        Some("embed") => cmd_embed(&argv[1..]).map_err(CliError::from),
        Some("ingest") => cmd_ingest(&argv[1..]),
        Some("search") => cmd_search(&argv[1..]),
        Some("ask") => cmd_ask(&argv[1..]),
        Some("eval") => cmd_eval(&argv[1..]),
        Some("help") | Some("--help") | Some("-h") => {
            usage();
            Ok(())
        }
        Some(other) => Err(CliError::Message(format!(
            "unknown command {other:?}; try `inf help`"
        ))),
    }
}

fn usage() {
    println!(
        "inf {} — local inference for Qwen3 dense models\n\
         \n\
         USAGE:\n\
         \x20 inf run   --model M --tokenizer T --prompt TEXT [options]\n\
         \x20 inf embed --model M --tokenizer T --text TEXT [options]\n\
         \x20 inf ingest --embedding-model M --tokenizer T --db PATH FILE... [options]\n\
         \x20 inf search --embedding-model M --tokenizer T --db PATH --query TEXT [options]\n\
         \x20 inf ask --chat-model M --chat-tokenizer T --embedding-model M --tokenizer T --db PATH --query TEXT [options]\n\
         \x20 inf eval --golden PATH --corpus DIR --embedding-model M --tokenizer T [--chat-model M --chat-tokenizer T] --out DIR [options]\n\
         \x20 inf eval --judge-report PATH --judge-model M --judge-tokenizer T [--out DIR]\n\
         \x20 inf version\n\
         \x20 inf config validate [--file PATH]\n\
         \x20 inf config export [--file PATH] [--json]\n\
         \x20 inf config import PATH [--merge] [--file PATH]\n\
         \x20 inf config reset [--section NAME] [--file PATH]\n\
         \x20 inf config get KEY [--file PATH]\n\
         \x20 inf config set KEY VALUE [--file PATH]\n\
         \x20 inf --selftest [--models-dir DIR] [--max-tokens N] [--skip-generation]\n\
         \n\
         selftest options:\n\
         \x20 --models-dir DIR    bundled models dir (default: INF_MODELS_DIR or probed)\n\
         \x20 --max-tokens N       generation tokens, 1..=16 (default 2)\n\
         \x20 --skip-generation    verify manifest files only, skip generation\n\
         \n\
         config options:\n\
         \x20 --file PATH          config file (default: INF_CONFIG, exe-adjacent\n\
         \x20                      config.toml if present, else per-user config)\n\
         \x20 --json               export as JSON with the auth token redacted\n\
         \x20 --merge              import: deep-merge onto the target config\n\
         \x20 --section NAME       reset: reset one section (or ui.keybindings)\n\
         \x20 Writes back up the previous file to <PATH>.bak first.\n\
         \n\
         run options:\n\
         \x20 --system TEXT        system turn (default: Qwen assistant prompt)\n\
         \x20 --max-tokens N       default 1024\n\
         \x20 --temp F             temperature, 0 = greedy (default 0.7)\n\
         \x20 --top-k N            default 40, 0 disables\n\
         \x20 --top-p F            default 0.9, 1.0 disables\n\
         \x20 --min-p F            default 0.05\n\
         \x20 --seed N             sampler seed\n\
         \x20 --thinking           enable the reasoning block\n\
         \x20 --backend NAME       cpu (default) or wgpu (run only)\n\
         \x20 --text-out PATH      write the visible answer to PATH\n\
         \n\
         embed options:\n\
         \x20 --instruction TEXT   prefix queries with `Instruct: TEXT`\n\
         \x20 --dims N             Matryoshka truncation, re-normalized (default full)\n\
         \x20 --compare TEXT       print cosine similarity against TEXT (repeatable)\n\
         \n\
         ingest options:\n\
         \x20 --chunk-max-chars N     chunk size budget in chars (default 1400)\n\
         \x20 --chunk-overlap-chars N chunk overlap in chars (default 180)\n\
         \x20 The embedding model id recorded in the db is the embedding model\n\
         \x20 file stem (e.g. Qwen3-Embedding-0.6B-Q8_0). One embedding model\n\
         \x20 + chunker config per database: a mismatch is refused (exit 1).\n\
         \x20 The db is created if absent. Files whose sha256 is already in\n\
         \x20 the db are skipped. A per-file error is printed to stderr and\n\
         \x20 remaining files still run; the command exits 1 at the end if\n\
         \x20 any file failed.\n\
         \n\
         search options:\n\
         \x20 --limit N           max hits (default 8; 0 prints no results — with --rerank-model no reranker is loaded)\n\
         \x20 --instruction TEXT  embedding query instruction (default: web-search retrieval)\n\
         \x20 --rerank-model PATH Qwen3 reranker GGUF; opt-in cross-encoder reranking\n\
         \x20 --rerank-pool N     rerank candidate pool size (default 30; must be >= 1)\n\
         \x20 --mmr-lambda F      MMR relevance/diversity tradeoff in [0, 1] (default 0.7)\n\
         \x20 With --rerank-model, the printed `score` remains the RRF fusion\n\
         \x20 score; ordering is rerank+MMR and each hit prints its rerank score.\n\
         \x20 --rerank-pool/--mmr-lambda are validated always but only applied\n\
         \x20 with --rerank-model.\n\
         \x20 --instruction applies to the embedding query only; reranking always\n\
         \x20 uses the reranker's default instruction. --tokenizer must be the\n\
         \x20 Qwen3 tokenizer matching both (embedding and rerank) models.\n\
         \x20 The db must already exist (run `inf ingest` first); `:memory:`\n\
         \x20 is not supported for search.\n\
         \n\
         ask options:\n\
         \x20 --limit N           retrieved sources (default 8)\n\
         \x20 --instruction TEXT  embedding query instruction (default: web-search retrieval)\n\
         \x20 --rerank-model PATH --rerank-pool N --mmr-lambda F  as for search\n\
         \x20 --max-answer-tokens N  chat generation cap (default 220; must be >= 1;\n\
         \x20 fixed seed 42; differs from inf run default)\n\
         \x20 --chat-model/--chat-tokenizer are the generator (loaded only when\n\
         \x20 sources are retrieved); --embedding-model/--tokenizer embed the query.\n\
         \x20 Answered output prints the answer plus a `Sources:` list of validated\n\
         \x20 verbatim quotes; when no validly-quoted source survives validation\n\
         \x20 it prints an abstention line.\n\
         \n\
         eval options:\n\
         \x20 --limit N           retrieved hits recorded per question (default 8);\n\
         \x20 --limit below 5 is raised to 5 for recall@5 measurement\n\
         \x20 --ask-limit N       chunks fed to the generator (default 4)\n\
         \x20 --rerank-model PATH --rerank-pool N --mmr-lambda F  as for search\n\
         \x20 --instruction TEXT  embedding query instruction (default: web-search retrieval)\n\
         \x20 --max-questions N   run only the first N questions (report marked partial;\n\
         \x20 a partial run can never PASS)\n\
         \x20 --skip-generation   retrieval-only mode (chat model not required)\n\
         \x20 Fresh mode ingests the corpus (sorted by file name) into a fresh\n\
         \x20 OUT/index.sqlite (a pre-existing file there is deleted first; a\n\
         \x20 directory there is refused; the index persists for inspection)\n\
         \x20 and writes OUT/report.json + report.md.\n\
         \x20 Exit 0 only when every measured gate metric passes (recall@5>=0.85,\n\
         \x20 MRR>=0.70, citation>=0.95, abstention>=0.80, faithfulness>=0.85 when\n\
         \x20 judged); without a judge pass the verdict is\n\
         \x20 PARTIAL_FAITHFULNESS_NOT_MEASURED and the exit code is 1.\n\
         \x20 Judge mode (--judge-report report.json with --judge-model/\n\
         \x20 --judge-tokenizer) scores a saved report with the judge chat model\n\
         \x20 and rewrites report.json + report.md beside it. Fresh-run flags\n\
         \x20 are rejected in judge mode (including --limit/--ask-limit/\n\
         \x20 --instruction/--rerank-*); it runs no generation.\n\
         \n\
         Output: `inf run` prints the answer; `inf embed` prints a JSON vector, or\n\
         `cosine VALUE<TAB>TEXT` lines when --compare is used. Stats go to stderr.\n\
         `inf ingest` prints one `ingested`/`skip` line per file; `inf search`\n\
         prints one ranked hit line per result (or `no results`).",
        env!("CARGO_PKG_VERSION")
    );
}

fn take_value(args: &[String], index: &mut usize, flag: &str) -> Result<String, String> {
    *index += 1;
    args.get(*index)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_f32(flag: &str, raw: &str) -> Result<f32, String> {
    raw.parse::<f32>()
        .map_err(|e| format!("bad value for {flag}: {raw:?} ({e})"))
}

fn parse_f64(flag: &str, raw: &str) -> Result<f64, String> {
    raw.parse::<f64>()
        .map_err(|e| format!("bad value for {flag}: {raw:?} ({e})"))
}

fn parse_usize(flag: &str, raw: &str) -> Result<usize, String> {
    raw.parse::<usize>()
        .map_err(|e| format!("bad value for {flag}: {raw:?} ({e})"))
}

fn parse_u64(flag: &str, raw: &str) -> Result<u64, String> {
    raw.parse::<u64>()
        .map_err(|e| format!("bad value for {flag}: {raw:?} ({e})"))
}

/// Parsed `inf config` invocation (shared flag set for every subcommand).
#[derive(Debug, Default)]
struct ConfigCliArgs {
    positionals: Vec<String>,
    file: Option<PathBuf>,
    section: Option<String>,
    json: bool,
    merge: bool,
}

impl ConfigCliArgs {
    fn parse(args: &[String]) -> Result<Self, CliError> {
        let mut parsed = Self::default();
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--file" => {
                    parsed.file = Some(PathBuf::from(
                        take_value(args, &mut i, "--file").map_err(CliError::Usage)?,
                    ))
                }
                "--section" => {
                    parsed.section =
                        Some(take_value(args, &mut i, "--section").map_err(CliError::Usage)?)
                }
                "--json" => parsed.json = true,
                "--merge" => parsed.merge = true,
                other if other.starts_with("--") => {
                    return Err(CliError::Usage(format!("unknown argument {other:?}")));
                }
                other => parsed.positionals.push(other.to_string()),
            }
            i += 1;
        }
        Ok(parsed)
    }
}

fn config_target_path(explicit: &Option<PathBuf>) -> PathBuf {
    explicit
        .clone()
        .unwrap_or_else(|| inf_config::resolve_config_path(None))
}

fn config_load_file_or_default(path: &Path) -> Result<inf_config::Config, CliError> {
    if path.exists() {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))
            .map_err(CliError::from)?;
        inf_config::Config::from_toml_str(&text).map_err(|e| CliError::Message(e.to_string()))
    } else {
        Ok(inf_config::Config::default())
    }
}

fn config_write(path: &Path, config: &inf_config::Config) -> Result<(), CliError> {
    inf_config::write_with_backup(path, config)
        .map_err(|e| format!("cannot write {}: {e}", path.display()))
        .map_err(CliError::from)?;
    println!("config written to {}", path.display());
    Ok(())
}

fn cmd_config(args: &[String]) -> Result<(), CliError> {
    let subcommand = args
        .first()
        .ok_or_else(|| {
            CliError::Usage(
                "inf config: missing subcommand (validate|export|import|reset|get|set)".to_string(),
            )
        })?
        .as_str();
    let parsed = ConfigCliArgs::parse(&args[1..])?;
    match subcommand {
        "validate" => {
            if !parsed.positionals.is_empty()
                || parsed.section.is_some()
                || parsed.json
                || parsed.merge
            {
                return Err(CliError::Usage(
                    "usage: inf config validate [--file PATH]".to_string(),
                ));
            }
            let path = config_target_path(&parsed.file);
            let config = if path.exists() {
                let text = fs::read_to_string(&path)
                    .map_err(|e| format!("cannot read {}: {e}", path.display()))
                    .map_err(CliError::from)?;
                inf_config::Config::from_toml_str(&text)
                    .map_err(|e| CliError::Message(e.to_string()))?
            } else if parsed.file.is_some() {
                return Err(CliError::Message(format!(
                    "config file not found: {}",
                    path.display()
                )));
            } else {
                inf_config::Config::default()
            };
            config
                .validate()
                .map_err(|e| CliError::Message(e.to_string()))?;
            println!("config OK: {}", path.display());
            Ok(())
        }
        "export" => {
            if !parsed.positionals.is_empty() || parsed.section.is_some() || parsed.merge {
                return Err(CliError::Usage(
                    "usage: inf config export [--file PATH] [--json]".to_string(),
                ));
            }
            let (config, _path) = inf_config::load_effective(parsed.file.clone())
                .map_err(|e| CliError::Message(e.to_string()))?;
            if parsed.json {
                let text = serde_json::to_string_pretty(&config.export_json_redacted())
                    .map_err(|e| CliError::Message(e.to_string()))?;
                println!("{text}");
            } else {
                let mut redacted = config.clone();
                redacted.server.auth_token = String::new();
                print!("{}", redacted.to_toml_string());
            }
            Ok(())
        }
        "import" => {
            if parsed.positionals.len() != 1 || parsed.section.is_some() || parsed.json {
                return Err(CliError::Usage(
                    "usage: inf config import PATH [--merge] [--file PATH]".to_string(),
                ));
            }
            let source = PathBuf::from(&parsed.positionals[0]);
            let source_text = fs::read_to_string(&source)
                .map_err(|e| format!("cannot read {}: {e}", source.display()))
                .map_err(CliError::from)?;
            let target = config_target_path(&parsed.file);
            // Non-merge validates the overlay document on its own before
            // touching the target. With --merge the source is NOT
            // pre-validated in isolation (a partial overlay may only be
            // valid once merged); only the merged result is validated.
            if !parsed.merge {
                inf_config::Config::from_toml_str(&source_text)
                    .map_err(|e| CliError::Message(e.to_string()))?;
            }
            let mut config = if parsed.merge {
                let base_text = if target.exists() {
                    fs::read_to_string(&target)
                        .map_err(|e| format!("cannot read {}: {e}", target.display()))
                        .map_err(CliError::from)?
                } else {
                    inf_config::Config::default().to_toml_string()
                };
                let merged = inf_config::merge_toml_strs(&base_text, &source_text)
                    .map_err(|e| CliError::Message(e.to_string()))?;
                inf_config::Config::from_toml_str(&merged)
                    .map_err(|e| CliError::Message(e.to_string()))?
            } else {
                inf_config::Config::from_toml_str(&source_text)
                    .map_err(|e| CliError::Message(e.to_string()))?
            };
            // Export blanks the token, so an import carrying "" / "***"
            // must not destroy the target's existing token.
            if target.exists() && matches!(config.server.auth_token.as_str(), "" | "***") {
                let existing = config_load_file_or_default(&target)?;
                if !existing.server.auth_token.is_empty() {
                    config.server.auth_token = existing.server.auth_token;
                    config
                        .validate()
                        .map_err(|e| CliError::Message(e.to_string()))?;
                }
            }
            config_write(&target, &config)
        }
        "reset" => {
            if !parsed.positionals.is_empty() || parsed.json || parsed.merge {
                return Err(CliError::Usage(
                    "usage: inf config reset [--section NAME] [--file PATH]".to_string(),
                ));
            }
            let target = config_target_path(&parsed.file);
            let mut config = config_load_file_or_default(&target)?;
            match &parsed.section {
                Some(section) => config
                    .reset_section(section)
                    .map_err(|e| CliError::Message(e.to_string()))?,
                None => config = inf_config::Config::default(),
            }
            config_write(&target, &config)
        }
        "get" => {
            if parsed.positionals.len() != 1
                || parsed.section.is_some()
                || parsed.json
                || parsed.merge
            {
                return Err(CliError::Usage(
                    "usage: inf config get KEY [--file PATH]".to_string(),
                ));
            }
            let (config, _path) = inf_config::load_effective(parsed.file.clone())
                .map_err(|e| CliError::Message(e.to_string()))?;
            let key = &parsed.positionals[0];
            match config.get_key(key) {
                Some(value) => {
                    // Never print the raw token: `get server.auth_token`
                    // would otherwise echo the secret to the terminal/log.
                    // Table-valued gets (e.g. `get server`) go through the
                    // same line redactor as diagnostics.
                    if key == "server.auth_token" {
                        println!("\"***\"");
                    } else {
                        println!("{}", inf_config::redact_secrets(&value.to_string()));
                    }
                    Ok(())
                }
                None => Err(CliError::Message(format!(
                    "unknown config key '{key}' (not found)"
                ))),
            }
        }
        "set" => {
            if parsed.positionals.len() != 2
                || parsed.section.is_some()
                || parsed.json
                || parsed.merge
            {
                return Err(CliError::Usage(
                    "usage: inf config set KEY VALUE [--file PATH]".to_string(),
                ));
            }
            let target = config_target_path(&parsed.file);
            let mut config = config_load_file_or_default(&target)?;
            config
                .set_key(&parsed.positionals[0], &parsed.positionals[1])
                .map_err(|e| CliError::Message(e.to_string()))?;
            config_write(&target, &config)
        }
        other => Err(CliError::Usage(format!(
            "inf config: unknown subcommand {other:?} (validate|export|import|reset|get|set)"
        ))),
    }
}

/// Parsed `inf run` invocation.
#[derive(Debug)]
struct RunArgs {
    model: PathBuf,
    tokenizer: PathBuf,
    prompt: String,
    system: Option<String>,
    thinking: bool,
    max_tokens: usize,
    sampler: SamplerParams,
    backend: String,
    text_out: Option<PathBuf>,
}

impl RunArgs {
    fn parse(args: &[String]) -> Result<Self, String> {
        let mut model = None;
        let mut tokenizer = None;
        let mut prompt = None;
        let mut system = None;
        let mut thinking = false;
        let mut max_tokens = 1024usize;
        let mut text_out = None;
        let mut backend = "cpu".to_string();
        // Canonical config defaults (docs/CONFIG.md [sampling]); the engine
        // SamplerParams::default() keeps its own top_k/min_p for other callers.
        let mut sampler = SamplerParams {
            top_k: 40,
            min_p: 0.05,
            ..SamplerParams::default()
        };

        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--model" => model = Some(PathBuf::from(take_value(args, &mut i, "--model")?)),
                "--tokenizer" => {
                    tokenizer = Some(PathBuf::from(take_value(args, &mut i, "--tokenizer")?))
                }
                "--prompt" => prompt = Some(take_value(args, &mut i, "--prompt")?),
                "--system" => system = Some(take_value(args, &mut i, "--system")?),
                "--max-tokens" => {
                    max_tokens =
                        parse_usize("--max-tokens", &take_value(args, &mut i, "--max-tokens")?)?
                }
                "--temp" => {
                    sampler.temperature = parse_f32("--temp", &take_value(args, &mut i, "--temp")?)?
                }
                "--top-k" => {
                    sampler.top_k = parse_usize("--top-k", &take_value(args, &mut i, "--top-k")?)?
                }
                "--top-p" => {
                    sampler.top_p = parse_f32("--top-p", &take_value(args, &mut i, "--top-p")?)?
                }
                "--min-p" => {
                    sampler.min_p = parse_f32("--min-p", &take_value(args, &mut i, "--min-p")?)?
                }
                "--seed" => {
                    sampler.seed = parse_u64("--seed", &take_value(args, &mut i, "--seed")?)?
                }
                "--thinking" => thinking = true,
                "--backend" => {
                    let value = take_value(args, &mut i, "--backend")?;
                    match value.as_str() {
                        "cpu" | "wgpu" => backend = value,
                        other => {
                            return Err(format!(
                                "bad value for --backend: {other:?} (expected cpu or wgpu)"
                            ))
                        }
                    }
                }
                "--text-out" => {
                    text_out = Some(PathBuf::from(take_value(args, &mut i, "--text-out")?))
                }
                other => return Err(format!("unknown argument {other:?}")),
            }
            i += 1;
        }

        Ok(Self {
            model: model.ok_or("--model is required")?,
            tokenizer: tokenizer.ok_or("--tokenizer is required")?,
            prompt: prompt.ok_or("--prompt is required")?,
            system,
            thinking,
            max_tokens,
            sampler,
            backend,
            text_out,
        })
    }
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    let args = RunArgs::parse(args)?;
    let model = if args.backend == "wgpu" {
        let backend = std::sync::Arc::new(
            inf_engine::WgpuBackend::new()
                .map_err(|e| format!("cannot create wgpu backend: {e}"))?,
        );
        eprintln!(
            "backend: wgpu ({})",
            inf_engine::Backend::info(&*backend).device_name
        );
        Model::load_with_backend(&args.model, Some(backend))
    } else {
        Model::load(&args.model)
    }
    .map_err(|e| format!("cannot load {}: {e}", args.model.display()))?;
    let tokenizer = TokenizerAdapter::from_file(&args.tokenizer)
        .map_err(|e| format!("cannot load {}: {e}", args.tokenizer.display()))?;

    let mut template = model.chat_template().thinking(args.thinking);
    if let Some(system) = &args.system {
        template = template.with_system(Some(system.clone()));
    }
    let rendered = template.render_prompt(&args.prompt);
    let prompt_ids = tokenizer
        .encode_prompt(&rendered)
        .map_err(|e| format!("prompt encode failed: {e}"))?;
    if prompt_ids.is_empty() {
        return Err("prompt encoded to zero tokens".to_string());
    }
    let limit = model.context_length();
    if prompt_ids.len() >= limit {
        return Err(format!(
            "prompt is {} tokens, context limit is {limit}",
            prompt_ids.len()
        ));
    }
    let max_tokens = args.max_tokens.min(limit - prompt_ids.len());

    let mut rng = Rng::new(args.sampler.seed);
    let mut session = model.new_session();
    let request_started = Instant::now();
    let mut logits = session
        .prefill(&prompt_ids)
        .map_err(|e| format!("prefill failed: {e}"))?;
    let prefill_elapsed = request_started.elapsed();
    let stop = [tokenizer.special().im_end, tokenizer.special().endoftext];

    let started = Instant::now();
    let mut generated = Vec::with_capacity(max_tokens);
    let mut stop_reason = "max_tokens";
    let mut ttft_elapsed = None;
    for _ in 0..max_tokens {
        let next = sample(&logits, &args.sampler, &mut rng);
        if ttft_elapsed.is_none() {
            ttft_elapsed = Some(request_started.elapsed());
        }
        if stop.contains(&next) {
            stop_reason = "stop_token";
            break;
        }
        generated.push(next);
        logits = session
            .decode(next)
            .map_err(|e| format!("decode failed at token {}: {e}", generated.len()))?;
    }
    let elapsed = started.elapsed();

    let raw = tokenizer
        .decode(&generated, true)
        .map_err(|e| format!("decode failed: {e}"))?;
    let answer = visible_answer(&raw);
    print!("{answer}");
    if !answer.ends_with('\n') {
        println!();
    }
    if let Some(path) = &args.text_out {
        fs::write(path, answer).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    }

    let fallbacks = model.cpu_fallback_count();
    if fallbacks > 0 {
        eprintln!("backend: {fallbacks} CPU fallback matvec(s) (see log above)");
    }
    let seconds = elapsed.as_secs_f64().max(1e-9);
    eprintln!(
        "inf run: prompt {} tokens, generated {} tokens, stop {stop_reason}, {:.2} tok/s, prefill {:.3} s, ttft {:.3} s",
        prompt_ids.len(),
        generated.len(),
        generated.len() as f64 / seconds,
        prefill_elapsed.as_secs_f64(),
        ttft_elapsed.unwrap_or(prefill_elapsed).as_secs_f64()
    );
    Ok(())
}

/// Parsed `inf --selftest` invocation.
#[derive(Debug, PartialEq)]
struct SelftestArgs {
    models_dir: Option<PathBuf>,
    max_tokens: usize,
    skip_generation: bool,
}

impl SelftestArgs {
    fn parse(args: &[String]) -> Result<Self, String> {
        let mut models_dir = None;
        let mut max_tokens = 2usize;
        let mut skip_generation = false;
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--models-dir" => {
                    models_dir = Some(PathBuf::from(take_value(args, &mut i, "--models-dir")?))
                }
                "--max-tokens" => {
                    max_tokens =
                        parse_usize("--max-tokens", &take_value(args, &mut i, "--max-tokens")?)?;
                    if !(1..=16).contains(&max_tokens) {
                        return Err(format!(
                            "bad value for --max-tokens: {max_tokens} (must be >= 1 and <= 16)"
                        ));
                    }
                }
                "--skip-generation" => skip_generation = true,
                other => return Err(format!("unknown argument {other:?}")),
            }
            i += 1;
        }
        Ok(Self {
            models_dir,
            max_tokens,
            skip_generation,
        })
    }
}

#[derive(Debug, Clone, Default, serde::Deserialize)]
struct SelftestManifestEntry {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    role: Option<String>,
    #[serde(default)]
    file: Option<String>,
    #[serde(default)]
    bundle: bool,
    #[serde(default)]
    size_bytes: Option<u64>,
    #[serde(default)]
    sha256: Option<String>,
}

#[derive(Debug, Clone, Default, serde::Deserialize)]
struct SelftestManifest {
    #[serde(default)]
    models: Vec<SelftestManifestEntry>,
    #[serde(default)]
    optional: Vec<SelftestManifestEntry>,
}

fn parse_selftest_manifest(text: &str) -> Result<SelftestManifest, String> {
    serde_json::from_str(text).map_err(|e| format!("invalid manifest.json: {e}"))
}

fn selftest_bundle_entries(manifest: &SelftestManifest) -> Vec<SelftestManifestEntry> {
    manifest
        .models
        .iter()
        .chain(manifest.optional.iter())
        .filter(|entry| entry.bundle)
        .cloned()
        .collect()
}

fn selftest_bytes_to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

#[allow(dead_code)] // exercised by unit tests; file hashing streams instead
fn sha256_hex_of_bytes(data: &[u8]) -> String {
    selftest_bytes_to_hex(&Sha256::digest(data))
}

fn sha256_digest_to_hex(digest: &[u8]) -> String {
    selftest_bytes_to_hex(digest)
}

fn sha256_hex_of_file(path: &Path) -> Result<String, String> {
    let mut file =
        fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(sha256_digest_to_hex(&hasher.finalize()))
}

fn verify_selftest_bundle(
    models_dir: &Path,
    bundle: &[SelftestManifestEntry],
) -> Result<(), String> {
    if bundle.is_empty() {
        return Err("selftest failed: no bundled entries in manifest.json".to_string());
    }
    let mut failures: Vec<String> = Vec::new();
    for entry in bundle {
        let Some(file) = entry.file.as_deref().filter(|f| !f.is_empty()) else {
            failures.push(format!(
                "{}: missing file field",
                entry.id.as_deref().unwrap_or("<unknown>")
            ));
            continue;
        };
        let path = models_dir.join(file);
        let metadata = match fs::metadata(&path) {
            Ok(metadata) => metadata,
            Err(e) => {
                failures.push(format!("{file}: cannot stat {}: {e}", path.display()));
                continue;
            }
        };
        if let Some(expected_size) = entry.size_bytes {
            if metadata.len() != expected_size {
                failures.push(format!(
                    "{file}: size mismatch (expected {expected_size} bytes, got {})",
                    metadata.len()
                ));
                continue;
            }
        }
        let Some(expected_sha) = entry.sha256.as_deref().filter(|s| !s.is_empty()) else {
            failures.push(format!("{file}: missing sha256 field"));
            continue;
        };
        match sha256_hex_of_file(&path) {
            Ok(actual) if actual.eq_ignore_ascii_case(expected_sha) => {
                println!("selftest ok {file} sha256 verified");
            }
            Ok(actual) => failures.push(format!(
                "{file}: sha256 mismatch (expected {}, got {actual})",
                expected_sha.to_lowercase()
            )),
            Err(e) => failures.push(format!("{file}: {e}")),
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(format!("selftest failed: {}", failures.join("; ")))
    }
}

fn selftest_probe_candidates(exe_dir: &Path, env_dir: Option<&str>) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(dir) = env_dir.filter(|d| !d.is_empty()) {
        candidates.push(PathBuf::from(dir));
    }
    candidates.push(exe_dir.join("models"));
    candidates.push(exe_dir.join("../share/inf-pipeline/models"));
    candidates.push(exe_dir.join("resources/models"));
    candidates.push(PathBuf::from("models"));
    candidates.push(exe_dir.join("../../models"));
    candidates
}

fn pick_selftest_models_dir(candidates: &[PathBuf]) -> Result<PathBuf, String> {
    for candidate in candidates {
        if candidate.join("manifest.json").is_file() {
            return Ok(candidate.clone());
        }
    }
    let probed = candidates
        .iter()
        .map(|p| p.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    Err(format!(
        "selftest failed: no models directory containing manifest.json found; probed: {probed}"
    ))
}

fn resolve_selftest_models_dir(explicit: &Option<PathBuf>) -> Result<PathBuf, String> {
    if let Some(dir) = explicit {
        return Ok(dir.clone());
    }
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));
    let env_dir = std::env::var("INF_MODELS_DIR").ok();
    let candidates = selftest_probe_candidates(&exe_dir, env_dir.as_deref());
    pick_selftest_models_dir(&candidates)
}

fn find_selftest_chat_file(bundle: &[SelftestManifestEntry]) -> Option<String> {
    bundle
        .iter()
        .find(|e| e.role.as_deref() == Some("chat-default"))
        .or_else(|| {
            bundle.iter().find(|e| {
                e.id.as_deref()
                    .is_some_and(|id| id.to_lowercase().contains("0.8b-chat"))
            })
        })
        .and_then(|e| e.file.clone())
}

fn find_selftest_tokenizer_file(bundle: &[SelftestManifestEntry]) -> Option<String> {
    bundle
        .iter()
        .find(|e| e.file.as_deref() == Some("Qwen3.5-0.8B-tokenizer.json"))
        .or_else(|| {
            bundle
                .iter()
                .find(|e| e.role.as_deref() == Some("tokenizer"))
        })
        .or_else(|| {
            bundle.iter().find(|e| {
                e.file
                    .as_deref()
                    .is_some_and(|f| f.to_lowercase().contains("tokenizer") && f.ends_with(".json"))
            })
        })
        .and_then(|e| e.file.clone())
}

fn selftest_generate(
    models_dir: &Path,
    bundle: &[SelftestManifestEntry],
    max_tokens: usize,
) -> Result<usize, String> {
    let chat_file = find_selftest_chat_file(bundle)
        .ok_or("selftest generation: no bundled chat model in manifest.json")?;
    let tokenizer_file = find_selftest_tokenizer_file(bundle)
        .ok_or("selftest generation: no bundled tokenizer in manifest.json")?;
    let model_path = models_dir.join(&chat_file);
    let tokenizer_path = models_dir.join(&tokenizer_file);
    let model = Model::load(&model_path)
        .map_err(|e| format!("cannot load {}: {e}", model_path.display()))?;
    let tokenizer = TokenizerAdapter::from_file(&tokenizer_path)
        .map_err(|e| format!("cannot load {}: {e}", tokenizer_path.display()))?;
    let sampler = SamplerParams {
        temperature: 0.0,
        top_k: 40,
        top_p: 0.9,
        min_p: 0.05,
        seed: 42,
    };
    let template = model.chat_template().thinking(false);
    let rendered = template.render_prompt("Hello");
    let prompt_ids = tokenizer
        .encode_prompt(&rendered)
        .map_err(|e| format!("prompt encode failed: {e}"))?;
    if prompt_ids.is_empty() {
        return Err("prompt encoded to zero tokens".to_string());
    }
    let limit = model.context_length();
    if prompt_ids.len() >= limit {
        return Err(format!(
            "prompt is {} tokens, context limit is {limit}",
            prompt_ids.len()
        ));
    }
    let max_tokens = max_tokens.min(limit - prompt_ids.len());
    let mut rng = Rng::new(sampler.seed);
    let mut session = model.new_session();
    let mut logits = session
        .prefill(&prompt_ids)
        .map_err(|e| format!("prefill failed: {e}"))?;
    let stop = [tokenizer.special().im_end, tokenizer.special().endoftext];
    let mut generated_count = 0usize;
    for _ in 0..max_tokens {
        let next = sample(&logits, &sampler, &mut rng);
        if stop.contains(&next) {
            break;
        }
        generated_count += 1;
        logits = session
            .decode(next)
            .map_err(|e| format!("decode failed at token {generated_count}: {e}"))?;
    }
    Ok(generated_count)
}

/// A selftest whose first sampled token is a stop token generated
/// nothing — that is a FAIL, not a pass with 0 tokens (panel R1 #2).
fn require_selftest_tokens(generated: usize) -> Result<(), String> {
    if generated == 0 {
        Err("selftest generation produced 0 tokens (first token was a stop token)".to_string())
    } else {
        Ok(())
    }
}

fn cmd_selftest(args: &[String]) -> Result<(), String> {
    let args = SelftestArgs::parse(args)?;
    let models_dir = resolve_selftest_models_dir(&args.models_dir)?;
    let manifest_path = models_dir.join("manifest.json");
    let text = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("cannot read {}: {e}", manifest_path.display()))?;
    let manifest = parse_selftest_manifest(&text)?;
    let bundle = selftest_bundle_entries(&manifest);
    verify_selftest_bundle(&models_dir, &bundle)?;
    if !args.skip_generation {
        let generated = selftest_generate(&models_dir, &bundle, args.max_tokens)?;
        require_selftest_tokens(generated)?;
        println!("selftest generation: {generated} tokens");
    }
    println!("SELFTEST OK");
    Ok(())
}

/// Parsed `inf embed` invocation.
#[derive(Debug, PartialEq)]
struct EmbedArgs {
    model: PathBuf,
    tokenizer: PathBuf,
    text: String,
    instruction: Option<String>,
    dims: usize,
    compare: Vec<String>,
}

impl EmbedArgs {
    fn parse(args: &[String]) -> Result<Self, String> {
        let mut model = None;
        let mut tokenizer = None;
        let mut text = None;
        let mut instruction = None;
        let mut dims = 0usize;
        let mut compare = Vec::new();

        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--model" => model = Some(PathBuf::from(take_value(args, &mut i, "--model")?)),
                "--tokenizer" => {
                    tokenizer = Some(PathBuf::from(take_value(args, &mut i, "--tokenizer")?))
                }
                "--text" => text = Some(take_value(args, &mut i, "--text")?),
                "--instruction" => instruction = Some(take_value(args, &mut i, "--instruction")?),
                "--dims" => dims = parse_usize("--dims", &take_value(args, &mut i, "--dims")?)?,
                "--compare" => compare.push(take_value(args, &mut i, "--compare")?),
                other => return Err(format!("unknown argument {other:?}")),
            }
            i += 1;
        }

        Ok(Self {
            model: model.ok_or("--model is required")?,
            tokenizer: tokenizer.ok_or("--tokenizer is required")?,
            text: text.ok_or("--text is required")?,
            instruction,
            dims,
            compare,
        })
    }
}

fn cmd_embed(args: &[String]) -> Result<(), String> {
    let args = EmbedArgs::parse(args)?;
    // Embedding and reranking are Qwen3 dense modes; the hybrid runtime has no
    // embedding head.
    let engine = Qwen3Engine::load(&args.model)
        .map_err(|e| format!("cannot load {}: {e}", args.model.display()))?;
    let tokenizer = TokenizerAdapter::from_file(&args.tokenizer)
        .map_err(|e| format!("cannot load {}: {e}", args.tokenizer.display()))?;

    let started = Instant::now();
    let embedding = match &args.instruction {
        Some(instruction) => engine.embed_query(&tokenizer, instruction, &args.text),
        None => engine.embed_text(&tokenizer, &args.text),
    }
    .map_err(|e| format!("embedding failed: {e}"))?;
    let vector = truncate_embedding(&embedding, args.dims);
    let elapsed = started.elapsed();

    if args.compare.is_empty() {
        let mut out = String::with_capacity(vector.len() * 10 + 32);
        out.push_str(&format!("{{\"dims\":{},\"vector\":[", vector.len()));
        for (index, value) in vector.iter().enumerate() {
            if index > 0 {
                out.push(',');
            }
            let _ = write!(out, "{value:.7}");
        }
        out.push_str("]}");
        println!("{out}");
    } else {
        for text in &args.compare {
            let other = engine
                .embed_text(&tokenizer, text)
                .map_err(|e| format!("embedding failed: {e}"))?;
            let other = truncate_embedding(&other, args.dims);
            let score = cosine(&vector, &other).map_err(|e| e.to_string())?;
            println!("cosine {score:.6}\t{text}");
        }
    }

    let seconds = elapsed.as_secs_f64().max(1e-9);
    eprintln!("inf embed: dims {}, {:.3} s", vector.len(), seconds);
    Ok(())
}

/// Embedding model id recorded in the store: the model file stem, e.g.
/// `Qwen3-Embedding-0.6B-Q8_0` for `Qwen3-Embedding-0.6B-Q8_0.gguf`.
fn embedding_model_id(model: &std::path::Path) -> String {
    model
        .file_stem()
        .and_then(|stem| stem.to_str())
        .map(str::to_string)
        .unwrap_or_else(|| model.to_string_lossy().into_owned())
}

/// One-config-per-database gate: a database records at most one embedding
/// model id and one chunker config string in its manifest. Absent entries
/// (fresh db) always pass; present entries must equal the requested values,
/// otherwise an error naming both the recorded and requested values is
/// returned.
fn check_db_compatibility(
    existing_model: Option<&str>,
    existing_chunker: Option<&str>,
    stem: &str,
    chunker: &str,
) -> Result<(), String> {
    if let Some(existing) = existing_model {
        if existing != stem {
            return Err(format!(
                "embedding model mismatch: database was created with embedding model {existing} \
                 but --embedding-model stem is {stem} (one embedding model per database)"
            ));
        }
    }
    if let Some(existing) = existing_chunker {
        if existing != chunker {
            return Err(format!(
                "chunker config mismatch: database was created with chunker {existing} \
                 but requested chunker is {chunker} (one chunker config per database)"
            ));
        }
    }
    Ok(())
}

/// Search-side model guard: if the database manifest records an embedding
/// model id different from the requested model file stem, refuse the search
/// (vectors from another model must not be silently mixed). Absent manifest
/// entry → proceed as today.
fn model_mismatch(existing: Option<&str>, stem: &str) -> Option<String> {
    match existing {
        Some(db_stem) if db_stem != stem => Some(format!(
            "database was embedded with model '{db_stem}', not '{stem}' (refusing mixed-model search)"
        )),
        _ => None,
    }
}

/// Parsed `inf ingest` invocation.
#[derive(Debug, PartialEq)]
struct IngestArgs {
    embedding_model: PathBuf,
    tokenizer: PathBuf,
    db: PathBuf,
    chunk_max_chars: usize,
    chunk_overlap_chars: usize,
    files: Vec<PathBuf>,
}

impl IngestArgs {
    fn parse(args: &[String]) -> Result<Self, String> {
        let defaults = ChunkerConfig::default();
        let mut embedding_model = None;
        let mut tokenizer = None;
        let mut db = None;
        let mut chunk_max_chars = defaults.max_chars;
        let mut chunk_overlap_chars = defaults.overlap_chars;
        let mut files = Vec::new();

        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--embedding-model" => {
                    embedding_model = Some(PathBuf::from(take_value(
                        args,
                        &mut i,
                        "--embedding-model",
                    )?))
                }
                "--tokenizer" => {
                    tokenizer = Some(PathBuf::from(take_value(args, &mut i, "--tokenizer")?))
                }
                "--db" => db = Some(PathBuf::from(take_value(args, &mut i, "--db")?)),
                "--chunk-max-chars" => {
                    chunk_max_chars = parse_usize(
                        "--chunk-max-chars",
                        &take_value(args, &mut i, "--chunk-max-chars")?,
                    )?
                }
                "--chunk-overlap-chars" => {
                    chunk_overlap_chars = parse_usize(
                        "--chunk-overlap-chars",
                        &take_value(args, &mut i, "--chunk-overlap-chars")?,
                    )?
                }
                other if other.starts_with("--") => {
                    return Err(format!("unknown argument {other:?}"))
                }
                other => files.push(PathBuf::from(other)),
            }
            i += 1;
        }

        if files.is_empty() {
            return Err("at least one FILE is required".to_string());
        }
        Ok(Self {
            embedding_model: embedding_model.ok_or("--embedding-model is required")?,
            tokenizer: tokenizer.ok_or("--tokenizer is required")?,
            db: db.ok_or("--db is required")?,
            chunk_max_chars,
            chunk_overlap_chars,
            files,
        })
    }
}

/// Outcome of ingesting one file via [`ingest_one_file`].
enum IngestOutcome {
    Inserted {
        doc_id: i64,
        blocks: usize,
        chunks: usize,
    },
    SkippedDuplicate,
}

/// Ingest one file: parse, dedupe by sha256, chunk, embed ALL chunks, then
/// insert atomically. Shared by `inf ingest` and `inf eval` (identical
/// per-file behaviour, including the embed-before-write atomicity).
fn ingest_one_file(
    store: &mut RagStore,
    engine: &Qwen3Engine,
    tokenizer: &TokenizerAdapter,
    model_id: &str,
    config: &ChunkerConfig,
    chunker_str: &str,
    path: &Path,
) -> Result<IngestOutcome, String> {
    let doc = ingest_path(path).map_err(|e| format!("error {}: {e}", path.display()))?;
    if store
        .has_document_with_sha256(&doc.source_sha256)
        .map_err(|e| e.to_string())?
    {
        return Ok(IngestOutcome::SkippedDuplicate);
    }
    let chunks = chunk_doc(&doc, config);
    // Embed ALL chunks before any store write for this file: an embedding
    // failure leaves no partial document behind.
    let mut embeddings = Vec::with_capacity(chunks.len());
    for draft in &chunks {
        let vector = engine
            .embed_text(tokenizer, &draft.contextual_text)
            .map_err(|e| format!("embedding failed: {e}"))?;
        embeddings.push(vector);
    }
    let doc_id = store
        .insert_document_with_embeddings(
            &doc.title,
            &path.display().to_string(),
            doc.format.as_str(),
            &doc.source_sha256,
            &chunks,
            model_id,
            &embeddings,
            chunker_str,
        )
        .map_err(|e| e.to_string())?;
    Ok(IngestOutcome::Inserted {
        doc_id,
        blocks: doc.blocks.len(),
        chunks: chunks.len(),
    })
}

/// Ingest files into the store at `--db` (created if absent).
///
/// Concurrent ingest processes on one database are unsupported: the
/// sha256 dedupe check-then-insert sequence is not atomic across processes,
/// so two racing ingests of the same file can both insert it.
fn cmd_ingest(args: &[String]) -> Result<(), CliError> {
    let args = IngestArgs::parse(args).map_err(CliError::Usage)?;
    // Open the store FIRST and fail fast on a one-config-per-database
    // mismatch, before any engine loading or embedding work.
    let mut store = RagStore::open(&args.db)
        .map_err(|e| format!("cannot open {}: {e}", args.db.display()))
        .map_err(CliError::from)?;
    let config = ChunkerConfig {
        max_chars: args.chunk_max_chars,
        overlap_chars: args.chunk_overlap_chars,
    };
    let chunker_str = format!(
        "max_chars={};overlap_chars={}",
        config.max_chars, config.overlap_chars
    );
    // Model id recorded with every embedding: the model file stem
    // (e.g. Qwen3-Embedding-0.6B-Q8_0).
    let model_id = embedding_model_id(&args.embedding_model);
    let existing_model = store
        .get_manifest("embedding_model")
        .map_err(|e| e.to_string())
        .map_err(CliError::from)?;
    let existing_chunker = store
        .get_manifest("chunker")
        .map_err(|e| e.to_string())
        .map_err(CliError::from)?;
    check_db_compatibility(
        existing_model.as_deref(),
        existing_chunker.as_deref(),
        &model_id,
        &chunker_str,
    )
    .map_err(CliError::from)?;

    // Engine/tokenizer construction mirrors cmd_embed exactly.
    let engine = Qwen3Engine::load(&args.embedding_model)
        .map_err(|e| format!("cannot load {}: {e}", args.embedding_model.display()))
        .map_err(CliError::from)?;
    let tokenizer = TokenizerAdapter::from_file(&args.tokenizer)
        .map_err(|e| format!("cannot load {}: {e}", args.tokenizer.display()))
        .map_err(CliError::from)?;

    let mut failures = 0usize;
    for path in &args.files {
        let result = ingest_one_file(
            &mut store,
            &engine,
            &tokenizer,
            &model_id,
            &config,
            &chunker_str,
            path,
        );
        match result {
            Ok(IngestOutcome::SkippedDuplicate) => {
                println!("skip (duplicate sha256) {}", path.display());
            }
            Ok(IngestOutcome::Inserted { blocks, chunks, .. }) => {
                println!(
                    "ingested {}: {} blocks, {} chunks",
                    path.display(),
                    blocks,
                    chunks
                );
            }
            Err(message) => {
                eprintln!("{message}");
                failures += 1;
            }
        }
    }
    if failures > 0 {
        return Err(CliError::Message(format!(
            "ingest: {failures} file(s) failed"
        )));
    }
    Ok(())
}

/// Default embedding query instruction for `inf search` (official
/// `Instruct: ...\nQuery:` format, applied by `embed_query`).
const SEARCH_DEFAULT_INSTRUCTION: &str =
    "Given a web search query, retrieve relevant passages that answer the query";

/// Parsed `inf search` invocation.
#[derive(Debug, PartialEq)]
struct SearchArgs {
    embedding_model: PathBuf,
    tokenizer: PathBuf,
    db: PathBuf,
    query: String,
    limit: usize,
    instruction: String,
    rerank_model: Option<PathBuf>,
    rerank_pool: usize,
    mmr_lambda: f64,
}

impl SearchArgs {
    fn parse(args: &[String]) -> Result<Self, String> {
        let mut embedding_model = None;
        let mut tokenizer = None;
        let mut db = None;
        let mut query = None;
        let mut limit = 8usize;
        let mut instruction = SEARCH_DEFAULT_INSTRUCTION.to_string();
        let mut rerank_model = None;
        let mut rerank_pool = 30usize;
        let mut mmr_lambda = 0.7f64;

        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--embedding-model" => {
                    embedding_model = Some(PathBuf::from(take_value(
                        args,
                        &mut i,
                        "--embedding-model",
                    )?))
                }
                "--tokenizer" => {
                    tokenizer = Some(PathBuf::from(take_value(args, &mut i, "--tokenizer")?))
                }
                "--db" => db = Some(PathBuf::from(take_value(args, &mut i, "--db")?)),
                "--query" => query = Some(take_value(args, &mut i, "--query")?),
                "--limit" => limit = parse_usize("--limit", &take_value(args, &mut i, "--limit")?)?,
                "--instruction" => instruction = take_value(args, &mut i, "--instruction")?,
                "--rerank-model" => {
                    rerank_model = Some(PathBuf::from(take_value(args, &mut i, "--rerank-model")?))
                }
                "--rerank-pool" => {
                    rerank_pool =
                        parse_usize("--rerank-pool", &take_value(args, &mut i, "--rerank-pool")?)?
                }
                "--mmr-lambda" => {
                    mmr_lambda =
                        parse_f64("--mmr-lambda", &take_value(args, &mut i, "--mmr-lambda")?)?
                }
                other => return Err(format!("unknown argument {other:?}")),
            }
            i += 1;
        }

        if rerank_pool == 0 {
            return Err("--rerank-pool must be >= 1".to_string());
        }
        if !(0.0..=1.0).contains(&mmr_lambda) {
            return Err(format!(
                "bad value for --mmr-lambda: {mmr_lambda} (must be in [0, 1])"
            ));
        }

        Ok(Self {
            embedding_model: embedding_model.ok_or("--embedding-model is required")?,
            tokenizer: tokenizer.ok_or("--tokenizer is required")?,
            db: db.ok_or("--db is required")?,
            query: query.ok_or("--query is required")?,
            limit,
            instruction,
            rerank_model,
            rerank_pool,
            mmr_lambda,
        })
    }
}

/// Render one search hit line:
/// `<rank>. chunk <id> score <rrf:.6> [<breadcrumb>] (<ranks>) <snippet>`.
///
/// The bracketed breadcrumb is omitted entirely when both title and heading
/// path are empty; when the heading path already starts with the title it is
/// shown alone (no duplicated title). The parenthesised ranks suffix lists
/// only the parts present (`fts #n`, `vec #n`, `cos <score:.4>`) and is
/// omitted when none are present. A `rerank <score:.3>` suffix follows the
/// ranks suffix when the hit carries a rerank score. The snippet is the
/// first 200 characters of `text` with newlines collapsed to spaces.
fn format_hit(rank: usize, hit: &HybridHit, title: &str, heading_path: &str, text: &str) -> String {
    let breadcrumb = if title.is_empty() {
        heading_path.to_string()
    } else if heading_path.is_empty()
        || heading_path == title
        || heading_path.starts_with(&format!("{title} > "))
    {
        if heading_path.is_empty() {
            title.to_string()
        } else {
            heading_path.to_string()
        }
    } else {
        format!("{title} > {heading_path}")
    };
    let mut parts: Vec<String> = Vec::new();
    if let Some(fts_rank) = hit.fts_rank {
        parts.push(format!("fts #{fts_rank}"));
    }
    if let Some(vector_rank) = hit.vector_rank {
        parts.push(format!("vec #{vector_rank}"));
    }
    if let Some(vector_score) = hit.vector_score {
        parts.push(format!("cos {vector_score:.4}"));
    }
    let snippet: String = text.chars().take(200).collect();
    let snippet = snippet.replace(['\n', '\r'], " ");
    let mut line = format!("{rank}. chunk {} score {:.6}", hit.chunk_id, hit.rrf_score);
    if !breadcrumb.is_empty() {
        line.push_str(&format!(" [{breadcrumb}]"));
    }
    if !parts.is_empty() {
        line.push_str(&format!(" ({})", parts.join(", ")));
    }
    if let Some(rerank_score) = hit.rerank_score {
        line.push_str(&format!(" rerank {rerank_score:.3}"));
    }
    line.push(' ');
    line.push_str(&snippet);
    line
}

/// Why MMR diversification was skipped in favour of pure rerank order.
#[derive(Debug, PartialEq)]
enum RerankFallback {
    /// A pooled chunk has no usable embedding (absent, or recorded under a
    /// different model than the database model).
    MissingEmbedding,
    /// A pooled chunk's embedding dimensionality differs from the expected
    /// dimensionality (`embedding_dims` manifest entry, else the dims of
    /// the first pooled embedding present).
    DimsMismatch(usize),
}

/// Pure ordering decision for rerank-scored pooled hits (no store access).
///
/// `embeddings` maps chunk id → its embedding for the database model
/// (`None`/absent = missing or wrong-model embedding). When every pooled
/// chunk has an embedding whose dims match `expected_dims` (or, if `None`,
/// the dims of the first pooled embedding present), returns the MMR order
/// over `(chunk_id, rerank_score, embedding)`. Otherwise returns pure
/// rerank order (score descending, chunk id ascending on ties) and the
/// fallback reason, so the caller can note it on stderr. At most `limit`
/// ids are returned either way.
fn mmr_or_rerank_order(
    hits: &[HybridHit],
    embeddings: &HashMap<i64, Option<Vec<f32>>>,
    expected_dims: Option<usize>,
    mmr_lambda: f64,
    limit: usize,
) -> (Vec<i64>, Option<RerankFallback>) {
    let expected = expected_dims.or_else(|| {
        hits.iter().find_map(|hit| {
            embeddings
                .get(&hit.chunk_id)
                .and_then(|embedding| embedding.as_ref())
                .map(|vector| vector.len())
        })
    });

    let mut fallback: Option<RerankFallback> = None;
    for hit in hits {
        match embeddings.get(&hit.chunk_id) {
            Some(Some(vector)) => {
                if let Some(expected) = expected {
                    if vector.len() != expected && fallback.is_none() {
                        fallback = Some(RerankFallback::DimsMismatch(expected));
                    }
                }
            }
            _ => {
                if fallback.is_none() {
                    fallback = Some(RerankFallback::MissingEmbedding);
                }
            }
        }
    }

    if fallback.is_some() {
        let mut ordered: Vec<&HybridHit> = hits.iter().collect();
        ordered.sort_by(|a, b| {
            b.rerank_score
                .unwrap_or(f32::NEG_INFINITY)
                .partial_cmp(&a.rerank_score.unwrap_or(f32::NEG_INFINITY))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.chunk_id.cmp(&b.chunk_id))
        });
        let ids: Vec<i64> = ordered
            .into_iter()
            .take(limit)
            .map(|hit| hit.chunk_id)
            .collect();
        return (ids, fallback);
    }

    let candidates: Vec<(i64, f64, Vec<f32>)> = hits
        .iter()
        .filter_map(|hit| {
            embeddings
                .get(&hit.chunk_id)
                .and_then(|embedding| embedding.clone())
                .map(|vector| {
                    (
                        hit.chunk_id,
                        f64::from(hit.rerank_score.unwrap_or(0.0)),
                        vector,
                    )
                })
        })
        .collect();
    (mmr_select(&candidates, mmr_lambda, limit), None)
}

/// Order rerank-scored pooled hits for output via [`mmr_or_rerank_order`],
/// fetching each pooled chunk's embedding (for the database model) from the
/// store first. Embeddings from another model must not be mixed into MMR,
/// so they count as missing there. Expected dims come from the manifest's
/// `embedding_dims` when present.
fn rerank_order(
    store: &RagStore,
    hits: Vec<HybridHit>,
    model_id: &str,
    mmr_lambda: f64,
    limit: usize,
) -> Result<Vec<HybridHit>, String> {
    let mut embeddings: HashMap<i64, Option<Vec<f32>>> = HashMap::new();
    for hit in &hits {
        let chunk = store
            .get_chunk(hit.chunk_id)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("chunk {} not found", hit.chunk_id))?;
        let embedding = match chunk.embedding {
            Some(vector) if chunk.embedding_model.as_deref() == Some(model_id) => Some(vector),
            _ => None,
        };
        embeddings.insert(hit.chunk_id, embedding);
    }
    let expected_dims = store
        .get_manifest("embedding_dims")
        .map_err(|e| e.to_string())?
        .and_then(|raw| raw.parse::<usize>().ok());

    let (order, fallback) =
        mmr_or_rerank_order(&hits, &embeddings, expected_dims, mmr_lambda, limit);
    if let Some(reason) = fallback {
        let detail = match reason {
            RerankFallback::MissingEmbedding => {
                format!("missing embedding for model {model_id} on pooled chunk(s)")
            }
            RerankFallback::DimsMismatch(expected) => format!(
                "embedding dims mismatch (expected {expected} dims for model {model_id}) \
                 on pooled chunk(s)"
            ),
        };
        eprintln!("rerank: MMR skipped ({detail}); using pure rerank order");
    }

    let mut by_id: HashMap<i64, HybridHit> = hits.into_iter().map(|h| (h.chunk_id, h)).collect();
    Ok(order
        .into_iter()
        .filter_map(|id| by_id.remove(&id))
        .collect())
}

/// Loaded embedding (+ optional rerank) engines for retrieval. Shared by
/// `inf search`, `inf ask`, and `inf eval` (eval loads once for all questions
/// instead of once per question via `retrieve_hits`).
struct Retriever {
    engine: Qwen3Engine,
    tokenizer: TokenizerAdapter,
    model_id: String,
    rerank_engine: Option<Qwen3Engine>,
    rerank_ids: Option<RerankIds>,
}

impl Retriever {
    /// Load the embedding engine/tokenizer (mirroring cmd_embed/cmd_ingest)
    /// and, when requested, the reranker.
    fn load(
        embedding_model: &Path,
        tokenizer_path: &Path,
        rerank_model: Option<&Path>,
    ) -> Result<Self, CliError> {
        let engine = Qwen3Engine::load(embedding_model)
            .map_err(|e| format!("cannot load {}: {e}", embedding_model.display()))
            .map_err(CliError::from)?;
        let tokenizer = TokenizerAdapter::from_file(tokenizer_path)
            .map_err(|e| format!("cannot load {}: {e}", tokenizer_path.display()))
            .map_err(CliError::from)?;
        Self::from_loaded(
            engine,
            tokenizer,
            embedding_model_id(embedding_model),
            rerank_model,
        )
    }

    /// Build a retriever from already-loaded engines (eval reuses its ingest
    /// engine), loading only the optional reranker.
    fn from_loaded(
        engine: Qwen3Engine,
        tokenizer: TokenizerAdapter,
        model_id: String,
        rerank_model: Option<&Path>,
    ) -> Result<Self, CliError> {
        // Opt-in reranker: loaded like cmd_embed/cmd_ingest engines. `Qwen3Engine`
        // construction rejects any non-qwen3 architecture, so a wrong-arch
        // --rerank-model fails cleanly here before any search work.
        let rerank_engine = match rerank_model {
            Some(path) => Some(
                Qwen3Engine::load(path)
                    .map_err(|e| format!("cannot load rerank model {}: {e}", path.display()))
                    .map_err(CliError::from)?,
            ),
            None => None,
        };
        let rerank_ids = match &rerank_engine {
            Some(_) => Some(
                RerankIds::from_tokenizer(&tokenizer)
                    .map_err(|e| CliError::from(format!("cannot resolve reranker tokens: {e}")))?,
            ),
            None => None,
        };
        Ok(Self {
            engine,
            tokenizer,
            model_id,
            rerank_engine,
            rerank_ids,
        })
    }

    /// Hybrid (+ optional rerank/MMR) retrieval for one query. Without
    /// reranking the result list is exactly the hybrid-search order.
    fn retrieve(
        &self,
        store: &RagStore,
        query: &str,
        instruction: &str,
        limit: usize,
        rerank_pool: usize,
        mmr_lambda: f64,
    ) -> Result<Vec<HybridHit>, CliError> {
        let query_embedding = self
            .engine
            .embed_query(&self.tokenizer, instruction, query)
            .map_err(|e| format!("embedding failed: {e}"))
            .map_err(CliError::from)?;
        // With reranking, fuse a wider pool first; without it, behaviour and
        // output are unchanged (pool limit == requested limit).
        let pool_limit = if self.rerank_engine.is_some() {
            rerank_pool.max(limit)
        } else {
            limit
        };
        let mut hits = hybrid_search(
            store,
            query,
            &query_embedding,
            &self.model_id,
            50,
            50,
            pool_limit,
        )
        .map_err(|e| e.to_string())
        .map_err(CliError::from)?;

        if let (Some(rerank_engine), Some(rerank_ids)) = (&self.rerank_engine, &self.rerank_ids) {
            if !hits.is_empty() {
                // Score each pooled chunk on its RAW text (not the contextual
                // embedding text): the cross-encoder judges the passage itself.
                let started = Instant::now();
                for hit in &mut hits {
                    let chunk = store
                        .get_chunk(hit.chunk_id)
                        .map_err(|e| e.to_string())
                        .map_err(CliError::from)?
                        .ok_or_else(|| {
                            CliError::Message(format!("chunk {} not found", hit.chunk_id))
                        })?;
                    let score = rerank_engine
                        .rerank_with_ids(
                            &self.tokenizer,
                            rerank_ids,
                            RERANK_DEFAULT_INSTRUCTION,
                            query,
                            &chunk.text,
                        )
                        .map_err(|e| format!("reranking failed: {e}"))
                        .map_err(CliError::from)?;
                    hit.rerank_score = Some(score);
                }
                let scored = hits.len();
                eprintln!(
                    "rerank: scored {scored} chunks in {:.3} s",
                    started.elapsed().as_secs_f64()
                );

                hits = rerank_order(store, hits, &self.model_id, mmr_lambda, limit)
                    .map_err(CliError::from)?;
            }
        }

        Ok(hits)
    }
}

/// Shared retrieval for `inf search` and `inf ask`: load the embedding
/// engine/tokenizer (mirroring cmd_embed/cmd_ingest), optionally load and
/// apply the reranker (pool + MMR, stderr timing), and return fused hits.
/// Without reranking the result list is exactly the hybrid-search order.
#[allow(clippy::too_many_arguments)]
fn retrieve_hits(
    store: &RagStore,
    embedding_model: &Path,
    tokenizer_path: &Path,
    query: &str,
    instruction: &str,
    limit: usize,
    rerank_model: Option<&Path>,
    rerank_pool: usize,
    mmr_lambda: f64,
) -> Result<Vec<HybridHit>, CliError> {
    let retriever = Retriever::load(embedding_model, tokenizer_path, rerank_model)?;
    retriever.retrieve(store, query, instruction, limit, rerank_pool, mmr_lambda)
}

/// Materialise retrieved chunks (with document titles for breadcrumbs).
fn materialise_chunks(
    store: &RagStore,
    hits: &[HybridHit],
) -> Result<Vec<RetrievedChunk>, CliError> {
    let mut retrieved: Vec<RetrievedChunk> = Vec::with_capacity(hits.len());
    for hit in hits {
        let chunk = store
            .get_chunk(hit.chunk_id)
            .map_err(|e| e.to_string())
            .map_err(CliError::from)?
            .ok_or_else(|| CliError::Message(format!("chunk {} not found", hit.chunk_id)))?;
        let title = store
            .document_title(chunk.doc_id)
            .map_err(|e| e.to_string())
            .map_err(CliError::from)?
            .unwrap_or_default();
        retrieved.push(RetrievedChunk {
            chunk_id: chunk.id,
            title,
            heading_path: chunk.heading_path.clone(),
            text: chunk.text.clone(),
            vector_score: hit.vector_score,
        });
    }
    Ok(retrieved)
}

fn cmd_search(args: &[String]) -> Result<(), CliError> {
    let args = SearchArgs::parse(args).map_err(CliError::Usage)?;
    // Search requires an existing database file; never create one here
    // (`:memory:` is therefore unsupported for search).
    if !args.db.is_file() {
        return Err(CliError::Message(format!(
            "database not found or not a regular file: {} (run 'inf ingest' first)",
            args.db.display()
        )));
    }
    // Open the store and refuse a mixed-model search BEFORE loading the
    // engine or embedding the query (fail fast).
    let store = RagStore::open(&args.db)
        .map_err(|e| format!("cannot open {}: {e}", args.db.display()))
        .map_err(CliError::from)?;
    let model_id = embedding_model_id(&args.embedding_model);
    let existing_model = store
        .get_manifest("embedding_model")
        .map_err(|e| e.to_string())
        .map_err(CliError::from)?;
    if let Some(message) = model_mismatch(existing_model.as_deref(), &model_id) {
        return Err(CliError::Message(message));
    }
    // `--limit 0` prints no results; with reranking requested, short-circuit
    // before loading the reranker (or embedding engine) so an empty result
    // costs no model work.
    if args.rerank_model.is_some() && args.limit == 0 {
        println!("no results");
        return Ok(());
    }
    let hits = retrieve_hits(
        &store,
        &args.embedding_model,
        &args.tokenizer,
        &args.query,
        &args.instruction,
        args.limit,
        args.rerank_model.as_deref(),
        args.rerank_pool,
        args.mmr_lambda,
    )?;

    if hits.is_empty() {
        println!("no results");
        return Ok(());
    }
    for (index, hit) in hits.iter().enumerate() {
        let chunk = store
            .get_chunk(hit.chunk_id)
            .map_err(|e| e.to_string())
            .map_err(CliError::from)?
            .ok_or_else(|| CliError::Message(format!("chunk {} not found", hit.chunk_id)))?;
        let title = store
            .document_title(chunk.doc_id)
            .map_err(|e| e.to_string())
            .map_err(CliError::from)?
            .unwrap_or_default();
        println!(
            "{}",
            format_hit(index + 1, hit, &title, &chunk.heading_path, &chunk.text)
        );
    }
    Ok(())
}

/// Abstention line printed to stdout by `inf ask` whenever no validated
/// answer survives (including when no sources were retrieved).
const ASK_ABSTAIN_LINE: &str = "I don't know — the retrieved sources do not answer this question.";

/// Parsed `inf ask` invocation.
#[derive(Debug, PartialEq)]
struct AskArgs {
    chat_model: PathBuf,
    chat_tokenizer: PathBuf,
    embedding_model: PathBuf,
    tokenizer: PathBuf,
    db: PathBuf,
    query: String,
    limit: usize,
    instruction: String,
    rerank_model: Option<PathBuf>,
    rerank_pool: usize,
    mmr_lambda: f64,
    max_answer_tokens: usize,
}

impl AskArgs {
    fn parse(args: &[String]) -> Result<Self, String> {
        let mut chat_model = None;
        let mut chat_tokenizer = None;
        let mut embedding_model = None;
        let mut tokenizer = None;
        let mut db = None;
        let mut query = None;
        let mut limit = 8usize;
        let mut instruction = SEARCH_DEFAULT_INSTRUCTION.to_string();
        let mut rerank_model = None;
        let mut rerank_pool = 30usize;
        let mut mmr_lambda = 0.7f64;
        let mut max_answer_tokens = 220usize;

        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--chat-model" => {
                    chat_model = Some(PathBuf::from(take_value(args, &mut i, "--chat-model")?))
                }
                "--chat-tokenizer" => {
                    chat_tokenizer =
                        Some(PathBuf::from(take_value(args, &mut i, "--chat-tokenizer")?))
                }
                "--embedding-model" => {
                    embedding_model = Some(PathBuf::from(take_value(
                        args,
                        &mut i,
                        "--embedding-model",
                    )?))
                }
                "--tokenizer" => {
                    tokenizer = Some(PathBuf::from(take_value(args, &mut i, "--tokenizer")?))
                }
                "--db" => db = Some(PathBuf::from(take_value(args, &mut i, "--db")?)),
                "--query" => query = Some(take_value(args, &mut i, "--query")?),
                "--limit" => limit = parse_usize("--limit", &take_value(args, &mut i, "--limit")?)?,
                "--instruction" => instruction = take_value(args, &mut i, "--instruction")?,
                "--rerank-model" => {
                    rerank_model = Some(PathBuf::from(take_value(args, &mut i, "--rerank-model")?))
                }
                "--rerank-pool" => {
                    rerank_pool =
                        parse_usize("--rerank-pool", &take_value(args, &mut i, "--rerank-pool")?)?
                }
                "--mmr-lambda" => {
                    mmr_lambda =
                        parse_f64("--mmr-lambda", &take_value(args, &mut i, "--mmr-lambda")?)?
                }
                "--max-answer-tokens" => {
                    max_answer_tokens = parse_usize(
                        "--max-answer-tokens",
                        &take_value(args, &mut i, "--max-answer-tokens")?,
                    )?
                }
                other => return Err(format!("unknown argument {other:?}")),
            }
            i += 1;
        }

        if rerank_pool == 0 {
            return Err("--rerank-pool must be >= 1".to_string());
        }
        if !(0.0..=1.0).contains(&mmr_lambda) {
            return Err(format!(
                "bad value for --mmr-lambda: {mmr_lambda} (must be in [0, 1])"
            ));
        }
        if max_answer_tokens == 0 {
            return Err("--max-answer-tokens must be >= 1".to_string());
        }

        Ok(Self {
            chat_model: chat_model.ok_or("--chat-model is required")?,
            chat_tokenizer: chat_tokenizer.ok_or("--chat-tokenizer is required")?,
            embedding_model: embedding_model.ok_or("--embedding-model is required")?,
            tokenizer: tokenizer.ok_or("--tokenizer is required")?,
            db: db.ok_or("--db is required")?,
            query: query.ok_or("--query is required")?,
            limit,
            instruction,
            rerank_model,
            rerank_pool,
            mmr_lambda,
            max_answer_tokens,
        })
    }
}

/// Real [`CitationGenerator`] backed by a loaded chat model. Mirrors
/// `cmd_run` generation (chat template with thinking off — cmd_run's
/// default — prefill, incremental decode, `im_end`/`endoftext` stop,
/// `visible_answer` stripping) with one deliberate difference: the sampler
/// seed is pinned to 42 for reproducibility, whereas `cmd_run` defaults to
/// the engine `SamplerParams::default()` seed. All other sampler defaults
/// match cmd_run (temp 0.7 / top-k 20 / top-p 0.9).
struct ChatGenerator {
    model: Model,
    tokenizer: TokenizerAdapter,
    max_tokens: usize,
    sampler: SamplerParams,
}

impl ChatGenerator {
    fn load(model_path: &Path, tokenizer_path: &Path, max_tokens: usize) -> Result<Self, String> {
        let model = Model::load(model_path)
            .map_err(|e| format!("cannot load {}: {e}", model_path.display()))?;
        let tokenizer = TokenizerAdapter::from_file(tokenizer_path)
            .map_err(|e| format!("cannot load {}: {e}", tokenizer_path.display()))?;
        Ok(Self {
            model,
            tokenizer,
            max_tokens,
            sampler: SamplerParams {
                seed: 42,
                ..SamplerParams::default()
            },
        })
    }
}

impl CitationGenerator for ChatGenerator {
    fn generate(&self, prompt: &str) -> Result<String, String> {
        let template = self.model.chat_template().thinking(false);
        let rendered = template.render_prompt(prompt);
        let prompt_ids = self
            .tokenizer
            .encode_prompt(&rendered)
            .map_err(|e| format!("prompt encode failed: {e}"))?;
        if prompt_ids.is_empty() {
            return Err("prompt encoded to zero tokens".to_string());
        }
        let limit = self.model.context_length();
        if prompt_ids.len() >= limit {
            return Err(format!(
                "prompt is {} tokens, context limit is {limit}",
                prompt_ids.len()
            ));
        }
        let max_tokens = self.max_tokens.min(limit - prompt_ids.len());

        let mut rng = Rng::new(self.sampler.seed);
        let mut session = self.model.new_session();
        let mut logits = session
            .prefill(&prompt_ids)
            .map_err(|e| format!("prefill failed: {e}"))?;
        let stop = [
            self.tokenizer.special().im_end,
            self.tokenizer.special().endoftext,
        ];

        let mut generated = Vec::with_capacity(max_tokens);
        for _ in 0..max_tokens {
            let next = sample(&logits, &self.sampler, &mut rng);
            if stop.contains(&next) {
                break;
            }
            generated.push(next);
            logits = session
                .decode(next)
                .map_err(|e| format!("decode failed at token {}: {e}", generated.len()))?;
        }
        let raw = self
            .tokenizer
            .decode(&generated, true)
            .map_err(|e| format!("decode failed: {e}"))?;
        Ok(visible_answer(&raw).trim().to_string())
    }
}

fn print_ask_abstention(reason: AbstainReason) {
    println!("{ASK_ABSTAIN_LINE}");
    let label = match reason {
        AbstainReason::NoSources => "no sources retrieved",
        AbstainReason::NoValidCitations => "no valid citations",
        AbstainReason::ModelAbstained => "model abstained",
        AbstainReason::LowRelevance => "retrieved sources below relevance threshold",
    };
    eprintln!("ask: abstained ({label})");
}

fn cmd_ask(args: &[String]) -> Result<(), CliError> {
    let args = AskArgs::parse(args).map_err(CliError::Usage)?;
    if !args.db.is_file() {
        return Err(CliError::Message(format!(
            "database not found or not a regular file: {} (run 'inf ingest' first)",
            args.db.display()
        )));
    }
    let store = RagStore::open(&args.db)
        .map_err(|e| format!("cannot open {}: {e}", args.db.display()))
        .map_err(CliError::from)?;
    let model_id = embedding_model_id(&args.embedding_model);
    let existing_model = store
        .get_manifest("embedding_model")
        .map_err(|e| e.to_string())
        .map_err(CliError::from)?;
    if let Some(message) = model_mismatch(existing_model.as_deref(), &model_id) {
        return Err(CliError::Message(message));
    }
    // No sources requested: abstain before loading the reranker, embedding
    // engine, or chat model (intentional — no model files are touched).
    if args.limit == 0 {
        println!("{ASK_ABSTAIN_LINE}");
        eprintln!("ask: abstained (limit 0)");
        return Ok(());
    }

    let hits = retrieve_hits(
        &store,
        &args.embedding_model,
        &args.tokenizer,
        &args.query,
        &args.instruction,
        args.limit,
        args.rerank_model.as_deref(),
        args.rerank_pool,
        args.mmr_lambda,
    )?;

    // Materialise retrieved chunks (with document titles for breadcrumbs).
    let retrieved = materialise_chunks(&store, &hits)?;

    // No sources: abstain without loading (or calling) the chat model.
    if retrieved.is_empty() {
        print_ask_abstention(AbstainReason::NoSources);
        return Ok(());
    }

    let generator = ChatGenerator::load(
        &args.chat_model,
        &args.chat_tokenizer,
        args.max_answer_tokens,
    )
    .map_err(CliError::from)?;
    let outcome =
        answer_with_citations(&generator, &args.query, &retrieved).map_err(CliError::from)?;

    match outcome {
        AnswerOutcome::Answered {
            text,
            citations,
            dropped_sentences,
        } => {
            println!("{text}");
            println!();
            println!("Sources:");
            for (id, quote) in &citations {
                let crumb = retrieved
                    .iter()
                    .find(|c| c.chunk_id == *id)
                    .map(|c| breadcrumb(&c.title, &c.heading_path))
                    .unwrap_or_default();
                let quote_one_line = quote.split_whitespace().collect::<Vec<_>>().join(" ");
                if crumb.is_empty() {
                    println!("[{id}] — \"{quote_one_line}\"");
                } else {
                    println!("[{id}] {crumb} — \"{quote_one_line}\"");
                }
            }
            if dropped_sentences > 0 {
                eprintln!("citations: dropped {dropped_sentences} unsupported sentence(s)");
            }
        }
        AnswerOutcome::Abstained { reason } => print_ask_abstention(reason),
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// `inf eval` — golden-set evaluation (P6b increment 2)
// ---------------------------------------------------------------------------

use serde::{Deserialize, Serialize};

/// Roadmap P6 gate thresholds.
const GATE_RECALL_AT_5: f64 = 0.85;
const GATE_MRR: f64 = 0.70;
const GATE_CITATION: f64 = 0.95;
const GATE_FAITHFULNESS: f64 = 0.85;
const GATE_ABSTENTION: f64 = 0.80;
/// Generation cap for judge scoring (a score line is short).
const JUDGE_MAX_TOKENS: usize = 128;
/// Verdict strings recorded in the report.
const VERDICT_PASS: &str = "PASS";
const VERDICT_FAIL: &str = "FAIL";
const VERDICT_PARTIAL: &str = "PARTIAL_FAITHFULNESS_NOT_MEASURED";
/// Partial run (truncated question set) that otherwise passes: never PASS.
const VERDICT_PARTIAL_RUN: &str = "PARTIAL";

/// Parsed `inf eval` invocation (fresh run or judge pass; see `parse`).
#[derive(Debug, PartialEq)]
struct EvalArgs {
    golden: Option<PathBuf>,
    corpus: Option<PathBuf>,
    embedding_model: Option<PathBuf>,
    tokenizer: Option<PathBuf>,
    chat_model: Option<PathBuf>,
    chat_tokenizer: Option<PathBuf>,
    instruction: String,
    rerank_model: Option<PathBuf>,
    rerank_pool: usize,
    mmr_lambda: f64,
    limit: usize,
    ask_limit: usize,
    max_questions: Option<usize>,
    skip_generation: bool,
    judge_model: Option<PathBuf>,
    judge_tokenizer: Option<PathBuf>,
    judge_report: Option<PathBuf>,
    out: Option<PathBuf>,
}

impl EvalArgs {
    fn parse(args: &[String]) -> Result<Self, String> {
        let mut golden = None;
        let mut corpus = None;
        let mut embedding_model = None;
        let mut tokenizer = None;
        let mut chat_model = None;
        let mut chat_tokenizer = None;
        let mut instruction = SEARCH_DEFAULT_INSTRUCTION.to_string();
        let mut rerank_model = None;
        let mut rerank_pool = 30usize;
        let mut mmr_lambda = 0.7f64;
        let mut limit = 8usize;
        let mut ask_limit = 4usize;
        let mut max_questions = None;
        let mut skip_generation = false;
        let mut judge_model = None;
        let mut judge_tokenizer = None;
        let mut judge_report = None;
        let mut out = None;
        // Presence-tracked fresh-run flags (rejected in judge mode, G4).
        let mut explicit_limit = false;
        let mut explicit_ask_limit = false;
        let mut explicit_instruction = false;
        let mut explicit_rerank_model = false;
        let mut explicit_rerank_pool = false;
        let mut explicit_mmr_lambda = false;

        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--golden" => golden = Some(PathBuf::from(take_value(args, &mut i, "--golden")?)),
                "--corpus" => corpus = Some(PathBuf::from(take_value(args, &mut i, "--corpus")?)),
                "--embedding-model" => {
                    embedding_model = Some(PathBuf::from(take_value(
                        args,
                        &mut i,
                        "--embedding-model",
                    )?))
                }
                "--tokenizer" => {
                    tokenizer = Some(PathBuf::from(take_value(args, &mut i, "--tokenizer")?))
                }
                "--chat-model" => {
                    chat_model = Some(PathBuf::from(take_value(args, &mut i, "--chat-model")?))
                }
                "--chat-tokenizer" => {
                    chat_tokenizer =
                        Some(PathBuf::from(take_value(args, &mut i, "--chat-tokenizer")?))
                }
                "--instruction" => {
                    explicit_instruction = true;
                    instruction = take_value(args, &mut i, "--instruction")?
                }
                "--rerank-model" => {
                    explicit_rerank_model = true;
                    rerank_model = Some(PathBuf::from(take_value(args, &mut i, "--rerank-model")?))
                }
                "--rerank-pool" => {
                    explicit_rerank_pool = true;
                    rerank_pool =
                        parse_usize("--rerank-pool", &take_value(args, &mut i, "--rerank-pool")?)?
                }
                "--mmr-lambda" => {
                    explicit_mmr_lambda = true;
                    mmr_lambda =
                        parse_f64("--mmr-lambda", &take_value(args, &mut i, "--mmr-lambda")?)?
                }
                "--limit" => {
                    explicit_limit = true;
                    limit = parse_usize("--limit", &take_value(args, &mut i, "--limit")?)?
                }
                "--ask-limit" => {
                    explicit_ask_limit = true;
                    ask_limit =
                        parse_usize("--ask-limit", &take_value(args, &mut i, "--ask-limit")?)?
                }
                "--max-questions" => {
                    max_questions = Some(parse_usize(
                        "--max-questions",
                        &take_value(args, &mut i, "--max-questions")?,
                    )?);
                }
                "--skip-generation" => skip_generation = true,
                "--judge-model" => {
                    judge_model = Some(PathBuf::from(take_value(args, &mut i, "--judge-model")?))
                }
                "--judge-tokenizer" => {
                    judge_tokenizer = Some(PathBuf::from(take_value(
                        args,
                        &mut i,
                        "--judge-tokenizer",
                    )?))
                }
                "--judge-report" => {
                    judge_report = Some(PathBuf::from(take_value(args, &mut i, "--judge-report")?))
                }
                "--out" => out = Some(PathBuf::from(take_value(args, &mut i, "--out")?)),
                other => return Err(format!("unknown argument {other:?}")),
            }
            i += 1;
        }

        if rerank_pool == 0 {
            return Err("--rerank-pool must be >= 1".to_string());
        }
        if !(0.0..=1.0).contains(&mmr_lambda) {
            return Err(format!(
                "bad value for --mmr-lambda: {mmr_lambda} (must be in [0, 1])"
            ));
        }
        if limit == 0 {
            return Err("--limit must be >= 1".to_string());
        }
        if ask_limit == 0 {
            return Err("--ask-limit must be >= 1".to_string());
        }
        if matches!(max_questions, Some(0)) {
            return Err("--max-questions must be >= 1".to_string());
        }

        if judge_report.is_some() {
            // Judge pass over a saved report; no generation, no fresh inputs.
            if skip_generation {
                return Err(
                    "--skip-generation cannot be combined with --judge-report (judge mode scores an existing report)"
                        .to_string(),
                );
            }
            if judge_model.is_none() {
                return Err("--judge-model is required with --judge-report".to_string());
            }
            if judge_tokenizer.is_none() {
                return Err("--judge-tokenizer is required with --judge-report".to_string());
            }
            for (present, flag) in [
                (&golden, "--golden"),
                (&corpus, "--corpus"),
                (&embedding_model, "--embedding-model"),
                (&tokenizer, "--tokenizer"),
                (&chat_model, "--chat-model"),
                (&chat_tokenizer, "--chat-tokenizer"),
            ] {
                if present.is_some() {
                    return Err(format!(
                        "{flag} cannot be combined with --judge-report (judge mode scores an existing report)"
                    ));
                }
            }
            if max_questions.is_some() {
                return Err("--max-questions cannot be combined with --judge-report".to_string());
            }
            for (present, flag) in [
                (explicit_limit, "--limit"),
                (explicit_ask_limit, "--ask-limit"),
                (explicit_instruction, "--instruction"),
                (explicit_rerank_model, "--rerank-model"),
                (explicit_rerank_pool, "--rerank-pool"),
                (explicit_mmr_lambda, "--mmr-lambda"),
            ] {
                if present {
                    return Err(format!(
                        "{flag} cannot be combined with --judge-report (fresh-run flags are rejected in judge mode)"
                    ));
                }
            }
            match judge_report
                .as_ref()
                .and_then(|path| path.file_name())
                .and_then(|n| n.to_str())
            {
                Some("report.json") => {}
                _ => {
                    return Err(
                        "--judge-report must name a report.json file (judge mode rewrites it beside itself)"
                            .to_string(),
                    )
                }
            }
        } else {
            // Fresh run.
            if judge_model.is_some() {
                return Err(
                    "--judge-model requires --judge-report (judge is a separate pass over a saved report)"
                        .to_string(),
                );
            }
            if judge_tokenizer.is_some() {
                return Err(
                    "--judge-tokenizer requires --judge-report (judge is a separate pass over a saved report)"
                        .to_string(),
                );
            }
            if golden.is_none() {
                return Err("--golden is required".to_string());
            }
            if corpus.is_none() {
                return Err("--corpus is required".to_string());
            }
            if embedding_model.is_none() {
                return Err("--embedding-model is required".to_string());
            }
            if tokenizer.is_none() {
                return Err("--tokenizer is required".to_string());
            }
            if out.is_none() {
                return Err("--out is required".to_string());
            }
            if !skip_generation {
                if chat_model.is_none() {
                    return Err(
                        "--chat-model is required unless --skip-generation is given".to_string()
                    );
                }
                if chat_tokenizer.is_none() {
                    return Err(
                        "--chat-tokenizer is required unless --skip-generation is given"
                            .to_string(),
                    );
                }
            }
        }

        Ok(Self {
            golden,
            corpus,
            embedding_model,
            tokenizer,
            chat_model,
            chat_tokenizer,
            instruction,
            rerank_model,
            rerank_pool,
            mmr_lambda,
            limit,
            ask_limit,
            max_questions,
            skip_generation,
            judge_model,
            judge_tokenizer,
            judge_report,
            out,
        })
    }
}

/// One validated citation recorded in a report question.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct CitationEntry {
    id: i64,
    quote: String,
}

/// Per-question eval record (stored in report.json; judge mode loads it).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct QuestionReport {
    id: String,
    kind: EvalKind,
    question: String,
    /// Retrieved chunk ids in final ranking order.
    retrieved: Vec<i64>,
    /// Resolved gold chunk ids.
    gold: Vec<i64>,
    gold_chunks: Vec<GoldChunkRef>,
    /// "answered" | "abstained" | "error" | "not_run" (--skip-generation).
    outcome: String,
    abstain_reason: Option<String>,
    error: Option<String>,
    answer_text: Option<String>,
    citations: Vec<CitationEntry>,
    recall_at_5: Option<f64>,
    #[serde(default)]
    context_precision_at_5: Option<f64>,
    reciprocal_rank: Option<f64>,
    /// Judge faithfulness score for this question, when judged.
    faithfulness: Option<f64>,
    judge_raw: Option<String>,
}

/// Per-kind aggregate metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct KindMetrics {
    kind: EvalKind,
    count: usize,
    recall_at_5: Option<f64>,
    #[serde(default)]
    context_precision_at_5: Option<f64>,
    mrr: Option<f64>,
    answered: usize,
    abstained: usize,
    #[serde(default)]
    errors: usize,
}

/// Aggregate eval metrics. `None` means not measured for this run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct MetricsReport {
    recall_at_5: Option<f64>,
    mrr: Option<f64>,
    /// % answered questions with >= 1 citation (mechanical, by construction).
    citation_validity: Option<f64>,
    faithfulness: Option<f64>,
    /// Judge scores successfully parsed (judge pass only).
    #[serde(default)]
    faithfulness_scored: usize,
    /// Answered questions whose judge output was unparsed/errored (count 0.0).
    #[serde(default)]
    faithfulness_unparsed: usize,
    /// Gold-based context precision proxy at 5 (not a gate metric).
    #[serde(default)]
    context_precision_at_5: Option<f64>,
    abstention_rate: Option<f64>,
    answered_but_unanswerable: usize,
    /// Questions whose generation (or judge generation) errored.
    #[serde(default)]
    errors: usize,
    per_kind: Vec<KindMetrics>,
}

/// Run configuration recorded in the report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct EvalConfigReport {
    golden: Option<String>,
    corpus: Option<String>,
    embedding_model: Option<String>,
    tokenizer: Option<String>,
    chat_model: Option<String>,
    chunker: String,
    #[serde(default)]
    instruction: String,
    limit: usize,
    /// Effective ranking depth used for metrics: max(limit, 5).
    #[serde(default)]
    ranking_limit: usize,
    ask_limit: usize,
    /// Relevance-gate floor recorded for this run (`None` in reports written
    /// before the gate existed; the judge pass preserves the field).
    #[serde(default)]
    min_top_cosine: Option<f32>,
    rerank_model: Option<String>,
    rerank_pool: usize,
    mmr_lambda: f64,
    skip_generation: bool,
    judge_model: Option<String>,
    judge_tokenizer: Option<String>,
    max_questions: Option<usize>,
    questions_total: usize,
    questions_run: usize,
}

/// The eval report (report.json).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct EvalReport {
    version: u32,
    partial: bool,
    verdict: String,
    config: EvalConfigReport,
    metrics: MetricsReport,
    questions: Vec<QuestionReport>,
}

fn kind_label(kind: EvalKind) -> &'static str {
    kind.as_str()
}

/// Effective ranking depth for metrics: at least 5 so recall@5 is honest
/// even when --limit < 5 (G2).
fn ranking_limit_for(limit: usize) -> usize {
    limit.max(5)
}

fn mean(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        None
    } else {
        Some(values.iter().sum::<f64>() / values.len() as f64)
    }
}

/// Aggregate metrics over recorded questions. `generation_run` is false for
/// retrieval-only runs (citation/abstention then unmeasured). Macro averages
/// cover answerable + multi_hop questions (non-empty gold).
fn compute_metrics(questions: &[QuestionReport], generation_run: bool) -> MetricsReport {
    let gold_questions: Vec<&QuestionReport> =
        questions.iter().filter(|q| !q.gold.is_empty()).collect();
    let recall = mean(
        &gold_questions
            .iter()
            .filter_map(|q| q.recall_at_5)
            .collect::<Vec<_>>(),
    );
    let mrr = mean(
        &gold_questions
            .iter()
            .filter_map(|q| q.reciprocal_rank)
            .collect::<Vec<_>>(),
    );
    let context_precision = mean(
        &gold_questions
            .iter()
            .filter_map(|q| q.context_precision_at_5)
            .collect::<Vec<_>>(),
    );
    let errors = questions.iter().filter(|q| q.outcome == "error").count();

    let answered: Vec<&QuestionReport> = questions
        .iter()
        .filter(|q| q.outcome == "answered")
        .collect();
    let citation_validity = if generation_run && !answered.is_empty() {
        let with_citation = answered.iter().filter(|q| !q.citations.is_empty()).count();
        Some(with_citation as f64 / answered.len() as f64)
    } else {
        None
    };

    let unanswerable: Vec<&QuestionReport> = questions
        .iter()
        .filter(|q| q.kind == EvalKind::Unanswerable)
        .collect();
    let abstention_rate = if generation_run && !unanswerable.is_empty() {
        let abstained = unanswerable
            .iter()
            .filter(|q| q.outcome == "abstained")
            .count();
        Some(abstained as f64 / unanswerable.len() as f64)
    } else {
        None
    };
    let answered_but_unanswerable = unanswerable
        .iter()
        .filter(|q| q.outcome == "answered")
        .count();

    let mut per_kind = Vec::new();
    for kind in [
        EvalKind::Answerable,
        EvalKind::MultiHop,
        EvalKind::Unanswerable,
    ] {
        let group: Vec<&QuestionReport> = questions.iter().filter(|q| q.kind == kind).collect();
        let gold_group: Vec<&QuestionReport> = group
            .iter()
            .filter(|q| !q.gold.is_empty())
            .copied()
            .collect();
        per_kind.push(KindMetrics {
            kind,
            count: group.len(),
            recall_at_5: mean(
                &gold_group
                    .iter()
                    .filter_map(|q| q.recall_at_5)
                    .collect::<Vec<_>>(),
            ),
            mrr: mean(
                &gold_group
                    .iter()
                    .filter_map(|q| q.reciprocal_rank)
                    .collect::<Vec<_>>(),
            ),
            context_precision_at_5: mean(
                &gold_group
                    .iter()
                    .filter_map(|q| q.context_precision_at_5)
                    .collect::<Vec<_>>(),
            ),
            answered: group.iter().filter(|q| q.outcome == "answered").count(),
            abstained: group.iter().filter(|q| q.outcome == "abstained").count(),
            errors: group.iter().filter(|q| q.outcome == "error").count(),
        });
    }

    MetricsReport {
        recall_at_5: recall,
        mrr,
        citation_validity,
        faithfulness: None,
        faithfulness_scored: 0,
        faithfulness_unparsed: 0,
        context_precision_at_5: context_precision,
        abstention_rate,
        answered_but_unanswerable,
        errors,
        per_kind,
    }
}

/// Verdict from measured metrics and the partial flag: FAIL if any measured
/// metric misses its gate; PASS only when faithfulness was measured and
/// passes and the run was not partial. A partial run that otherwise passes
/// is PARTIAL; faithfulness-unmeasured partial runs stay
/// PARTIAL_FAITHFULNESS_NOT_MEASURED.
fn eval_verdict(metrics: &MetricsReport, partial: bool) -> String {
    let measured_fails = [
        (metrics.recall_at_5, GATE_RECALL_AT_5),
        (metrics.mrr, GATE_MRR),
        (metrics.citation_validity, GATE_CITATION),
        (metrics.faithfulness, GATE_FAITHFULNESS),
        (metrics.abstention_rate, GATE_ABSTENTION),
    ]
    .iter()
    .any(|(value, gate)| value.is_some_and(|v| v < *gate));
    if measured_fails {
        return VERDICT_FAIL.to_string();
    }
    if metrics.faithfulness.is_none() {
        return VERDICT_PARTIAL.to_string();
    }
    if partial {
        return VERDICT_PARTIAL_RUN.to_string();
    }
    VERDICT_PASS.to_string()
}

fn fmt_opt(value: Option<f64>) -> String {
    value.map_or_else(|| "not_measured".to_string(), |v| format!("{v:.4}"))
}

fn md_escape(text: &str) -> String {
    text.replace('\\', "\\\\")
        .replace('|', "\\|")
        .replace(['\n', '\r'], " ")
}

/// Render report.md: config block, metrics vs gate thresholds, per-kind
/// breakdown, per-question rows.
fn render_report_md(report: &EvalReport) -> String {
    let cfg = &report.config;
    let m = &report.metrics;
    let mut out = String::new();
    out.push_str("# inf eval report\n\n");
    out.push_str(&format!("Verdict: **{}**\n\n", report.verdict));
    out.push_str(&format!(
        "Partial run (questions truncated): {}\n\n",
        report.partial
    ));

    out.push_str("## Config\n\n");
    out.push_str("| field | value |\n|---|---|\n");
    let rows: Vec<(&str, String)> = vec![
        ("golden", cfg.golden.clone().unwrap_or_default()),
        ("corpus", cfg.corpus.clone().unwrap_or_default()),
        (
            "embedding_model",
            cfg.embedding_model.clone().unwrap_or_default(),
        ),
        ("tokenizer", cfg.tokenizer.clone().unwrap_or_default()),
        (
            "chat_model",
            cfg.chat_model.clone().unwrap_or_else(|| "none".to_string()),
        ),
        ("chunker", cfg.chunker.clone()),
        ("limit", cfg.limit.to_string()),
        ("ask_limit", cfg.ask_limit.to_string()),
        (
            "min_top_cosine",
            cfg.min_top_cosine
                .map(|v| v.to_string())
                .unwrap_or_else(|| "none".to_string()),
        ),
        ("ranking_limit", cfg.ranking_limit.to_string()),
        ("instruction", cfg.instruction.clone()),
        (
            "rerank_model",
            cfg.rerank_model
                .clone()
                .unwrap_or_else(|| "none".to_string()),
        ),
        ("rerank_pool", cfg.rerank_pool.to_string()),
        ("mmr_lambda", format!("{}", cfg.mmr_lambda)),
        ("skip_generation", cfg.skip_generation.to_string()),
        (
            "judge_model",
            cfg.judge_model
                .clone()
                .unwrap_or_else(|| "none".to_string()),
        ),
        (
            "judge_tokenizer",
            cfg.judge_tokenizer.clone().unwrap_or_default(),
        ),
        (
            "max_questions",
            cfg.max_questions
                .map_or_else(|| "none".to_string(), |n| n.to_string()),
        ),
        ("questions_total", cfg.questions_total.to_string()),
        ("questions_run", cfg.questions_run.to_string()),
    ];
    for (key, value) in rows {
        out.push_str(&format!("| {key} | {} |\n", md_escape(&value)));
    }

    out.push_str("\n## Metrics vs gate thresholds\n\n");
    out.push_str("| metric | value | threshold | measured | pass |\n|---|---|---|---|---|\n");
    let metric_rows: [(&str, Option<f64>, f64); 5] = [
        ("recall@5", m.recall_at_5, GATE_RECALL_AT_5),
        ("mrr", m.mrr, GATE_MRR),
        (
            "citation_validity (mechanical: answered with >=1 citation)",
            m.citation_validity,
            GATE_CITATION,
        ),
        ("faithfulness", m.faithfulness, GATE_FAITHFULNESS),
        ("abstention_rate", m.abstention_rate, GATE_ABSTENTION),
    ];
    for (name, value, gate) in metric_rows {
        let (measured, pass) = match value {
            Some(v) => ("yes", if v >= gate { "yes" } else { "no" }),
            None => ("no", "n/a"),
        };
        out.push_str(&format!(
            "| {name} | {} | {gate:.2} | {measured} | {pass} |\n",
            fmt_opt(value)
        ));
    }
    out.push_str(&format!(
        "| context_precision@5 (gold-based proxy, not gated) | {} | \u{2014} | {} | n/a |\n",
        fmt_opt(m.context_precision_at_5),
        if m.context_precision_at_5.is_some() {
            "yes"
        } else {
            "no"
        }
    ));
    out.push_str(&format!(
        "\nAnswered-but-unanswerable questions: {}\n",
        m.answered_but_unanswerable
    ));
    out.push_str(&format!(
        "Generation errors: {} (per-kind in breakdown below)\nFaithfulness: scored={} unparsed={} (denominator = answered questions; unparsed count 0.0)\n",
        m.errors, m.faithfulness_scored, m.faithfulness_unparsed
    ));

    out.push_str("\n## Per-kind breakdown\n\n");
    out.push_str(
        "| kind | count | recall@5 | context_precision@5 | mrr | answered | abstained | errors |\n|---|---|---|---|---|---|---|---|\n",
    );
    for k in &m.per_kind {
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} | {} |\n",
            kind_label(k.kind),
            k.count,
            fmt_opt(k.recall_at_5),
            fmt_opt(k.context_precision_at_5),
            fmt_opt(k.mrr),
            k.answered,
            k.abstained,
            k.errors
        ));
    }

    out.push_str("\n## Per-question results\n\n");
    out.push_str(
        "| id | kind | outcome | recall@5 | rr | faithfulness | citations | answer |\n|---|---|---|---|---|---|---|---|\n",
    );
    for q in &report.questions {
        let answer = q
            .answer_text
            .clone()
            .unwrap_or_else(|| q.abstain_reason.clone().unwrap_or_default());
        let answer: String = answer.chars().take(120).collect();
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} | {} |\n",
            md_escape(&q.id),
            kind_label(q.kind),
            md_escape(&q.outcome),
            fmt_opt(q.recall_at_5),
            fmt_opt(q.reciprocal_rank),
            fmt_opt(q.faithfulness),
            q.citations.len(),
            md_escape(&answer)
        ));
    }
    out
}

/// Write `report.json` + `report.md` into `out_dir` (created if absent).
fn write_report(out_dir: &Path, report: &EvalReport) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("cannot create {}: {e}", out_dir.display()))?;
    let json = serde_json::to_string_pretty(report)
        .map_err(|e| format!("cannot serialise report: {e}"))?;
    let json_path = out_dir.join("report.json");
    fs::write(&json_path, format!("{json}\n"))
        .map_err(|e| format!("cannot write {}: {e}", json_path.display()))?;
    let md_path = out_dir.join("report.md");
    fs::write(&md_path, render_report_md(report))
        .map_err(|e| format!("cannot write {}: {e}", md_path.display()))?;
    Ok(())
}

/// Print the stdout summary lines and map the verdict to the exit result:
/// Ok only for PASS; FAIL/PARTIAL return a Message error (exit 1).
fn finish_eval(report: &EvalReport) -> Result<(), CliError> {
    let m = &report.metrics;
    println!(
        "eval: verdict={} partial={} questions={}/{}",
        report.verdict, report.partial, report.config.questions_run, report.config.questions_total
    );
    println!(
        "eval: recall@5={} mrr={} context_precision@5={} citation_validity={} faithfulness={} abstention_rate={} answered_but_unanswerable={} errors={}",
        fmt_opt(m.recall_at_5),
        fmt_opt(m.mrr),
        fmt_opt(m.context_precision_at_5),
        fmt_opt(m.citation_validity),
        fmt_opt(m.faithfulness),
        fmt_opt(m.abstention_rate),
        m.answered_but_unanswerable,
        m.errors
    );
    if report.verdict == VERDICT_PASS {
        Ok(())
    } else {
        Err(CliError::Message(format!(
            "eval verdict {} (see report.json/report.md)",
            report.verdict
        )))
    }
}

fn abstain_reason_label(reason: AbstainReason) -> &'static str {
    match reason {
        AbstainReason::NoSources => "no_sources",
        AbstainReason::NoValidCitations => "no_valid_citations",
        AbstainReason::ModelAbstained => "model_abstained",
        AbstainReason::LowRelevance => "low_relevance",
    }
}

fn cmd_eval(args: &[String]) -> Result<(), CliError> {
    let args = EvalArgs::parse(args).map_err(CliError::Usage)?;
    if args.judge_report.is_some() {
        cmd_eval_judge(&args)
    } else {
        cmd_eval_fresh(&args)
    }
}

/// Resolve gold `(doc file name, ordinal)` references to stored chunk ids:
/// look the document up by ingest map (falling back to
/// `document_id_by_source_path` on `corpus_dir/doc`), then find the chunk
/// with the matching ordinal.
fn resolve_gold(
    store: &RagStore,
    doc_id_by_name: &HashMap<String, i64>,
    corpus_dir: &Path,
    refs: &[GoldChunkRef],
) -> Result<Vec<i64>, CliError> {
    let mut ids = Vec::with_capacity(refs.len());
    for gold_ref in refs {
        let source_path = corpus_dir.join(&gold_ref.doc);
        let doc_id = match doc_id_by_name.get(&gold_ref.doc) {
            Some(id) => Some(*id),
            None => store
                .document_id_by_source_path(&source_path.display().to_string())
                .map_err(|e| e.to_string())
                .map_err(CliError::from)?,
        }
        .ok_or_else(|| {
            CliError::Message(format!(
                "gold doc {:?} was not ingested from {}",
                gold_ref.doc,
                corpus_dir.display()
            ))
        })?;
        let chunks = store
            .chunks_for_doc(doc_id)
            .map_err(|e| e.to_string())
            .map_err(CliError::from)?;
        let chunk = chunks
            .iter()
            .find(|c| c.ordinal == gold_ref.chunk)
            .ok_or_else(|| {
                CliError::Message(format!(
                    "gold chunk {}#{} not found (doc has {} chunks)",
                    gold_ref.doc,
                    gold_ref.chunk,
                    chunks.len()
                ))
            })?;
        ids.push(chunk.id);
    }
    Ok(ids)
}

/// Fresh eval run: ingest the corpus into a fresh `OUT/index.sqlite`, run
/// retrieval (+ generation unless skipped) for each golden question, and
/// write OUT/report.json + report.md.
fn cmd_eval_fresh(args: &EvalArgs) -> Result<(), CliError> {
    let golden_path = args.golden.clone().expect("validated by parse");
    let corpus_dir = args.corpus.clone().expect("validated by parse");
    let embedding_model = args.embedding_model.clone().expect("validated by parse");
    let tokenizer_path = args.tokenizer.clone().expect("validated by parse");
    let out_dir = args.out.clone().expect("validated by parse");

    let started = Instant::now();
    let golden = load_golden(&golden_path)
        .map_err(|e| format!("cannot load golden {}: {e}", golden_path.display()))
        .map_err(CliError::from)?;
    let questions_total = golden.questions.len();
    let run_questions: Vec<_> = match args.max_questions {
        Some(n) => golden.questions.iter().take(n).collect(),
        None => golden.questions.iter().collect(),
    };
    let partial = run_questions.len() < questions_total;

    if !corpus_dir.is_dir() {
        return Err(CliError::Message(format!(
            "corpus is not a directory: {}",
            corpus_dir.display()
        )));
    }
    // Corpus docs sorted by file name; unsupported files are skipped.
    let mut corpus_files: Vec<PathBuf> = Vec::new();
    let entries = fs::read_dir(&corpus_dir)
        .map_err(|e| format!("cannot read corpus {}: {e}", corpus_dir.display()))
        .map_err(CliError::from)?;
    for entry in entries {
        let entry = entry
            .map_err(|e| format!("cannot read corpus entry: {e}"))
            .map_err(CliError::from)?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default();
        if SourceFormat::from_extension(ext).is_some() {
            corpus_files.push(path);
        } else {
            eprintln!("eval: skipping unsupported corpus file {}", path.display());
        }
    }
    corpus_files.sort_by_key(|p| {
        p.file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    });

    // Fresh index at exactly OUT/index.sqlite: refuse a directory there,
    // delete a pre-existing file (and sqlite sidecars) first.
    fs::create_dir_all(&out_dir)
        .map_err(|e| format!("cannot create {}: {e}", out_dir.display()))
        .map_err(CliError::from)?;
    let db_path = out_dir.join("index.sqlite");
    if db_path.is_dir() {
        return Err(CliError::Message(format!(
            "refusing to use {} as the eval index: it is a directory",
            db_path.display()
        )));
    }
    for candidate in [
        db_path.clone(),
        PathBuf::from(format!("{}-wal", db_path.display())),
        PathBuf::from(format!("{}-shm", db_path.display())),
        PathBuf::from(format!("{}-journal", db_path.display())),
    ] {
        if candidate.is_file() {
            fs::remove_file(&candidate)
                .map_err(|e| format!("cannot remove {}: {e}", candidate.display()))
                .map_err(CliError::from)?;
        }
    }
    let mut store = RagStore::open(&db_path)
        .map_err(|e| format!("cannot open {}: {e}", db_path.display()))
        .map_err(CliError::from)?;

    let config = ChunkerConfig::default();
    let chunker_str = format!(
        "max_chars={};overlap_chars={}",
        config.max_chars, config.overlap_chars
    );
    let model_id = embedding_model_id(&embedding_model);
    let engine = Qwen3Engine::load(&embedding_model)
        .map_err(|e| format!("cannot load {}: {e}", embedding_model.display()))
        .map_err(CliError::from)?;
    let tokenizer = TokenizerAdapter::from_file(&tokenizer_path)
        .map_err(|e| format!("cannot load {}: {e}", tokenizer_path.display()))
        .map_err(CliError::from)?;

    let mut doc_id_by_name: HashMap<String, i64> = HashMap::new();
    for path in &corpus_files {
        let file_name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        match ingest_one_file(
            &mut store,
            &engine,
            &tokenizer,
            &model_id,
            &config,
            &chunker_str,
            path,
        ) {
            Ok(IngestOutcome::Inserted { doc_id, .. }) => {
                doc_id_by_name.insert(file_name, doc_id);
            }
            Ok(IngestOutcome::SkippedDuplicate) => {
                eprintln!("eval: skip (duplicate sha256) {}", path.display());
            }
            Err(message) => {
                return Err(CliError::Message(message));
            }
        }
    }

    let ranking_limit = ranking_limit_for(args.limit);
    // Reuse the ingest engine/tokenizer for retrieval (no second load).
    let retriever = Retriever::from_loaded(
        engine,
        tokenizer,
        model_id.clone(),
        args.rerank_model.as_deref(),
    )?;

    // Chat generator loads lazily on the first question with sources
    // (mirrors cmd_ask: no sources -> no model load).
    let mut generator: Option<ChatGenerator> = None;

    let mut question_reports: Vec<QuestionReport> = Vec::with_capacity(run_questions.len());
    for q in &run_questions {
        eprintln!("eval: {} ({})", q.id, q.question);
        let gold_ids = if q.gold.is_empty() {
            Vec::new()
        } else {
            resolve_gold(&store, &doc_id_by_name, &corpus_dir, &q.gold)?
        };
        let hits = retriever.retrieve(
            &store,
            &q.question,
            &args.instruction,
            ranking_limit,
            args.rerank_pool,
            args.mmr_lambda,
        )?;
        let hit_ids: Vec<i64> = hits.iter().map(|h| h.chunk_id).collect();
        let (recall_q, rr_q, precision_q) = if gold_ids.is_empty() {
            (None, None, None)
        } else {
            (
                Some(recall_at_k(&hit_ids, &gold_ids, 5)),
                Some(reciprocal_rank(&hit_ids, &gold_ids)),
                Some(precision_at_k(&hit_ids, &gold_ids, 5)),
            )
        };
        let mut report_q = QuestionReport {
            id: q.id.clone(),
            kind: q.kind,
            question: q.question.clone(),
            retrieved: hit_ids,
            gold: gold_ids.clone(),
            gold_chunks: q.gold.clone(),
            outcome: "not_run".to_string(),
            abstain_reason: None,
            error: None,
            answer_text: None,
            citations: Vec::new(),
            recall_at_5: recall_q,
            context_precision_at_5: precision_q,
            reciprocal_rank: rr_q,
            faithfulness: None,
            judge_raw: None,
        };

        if !args.skip_generation {
            let ask_hits: Vec<HybridHit> = hits.iter().take(args.ask_limit).cloned().collect();
            let ask_chunks = materialise_chunks(&store, &ask_hits)?;
            if ask_chunks.is_empty() {
                report_q.outcome = "abstained".to_string();
                report_q.abstain_reason =
                    Some(abstain_reason_label(AbstainReason::NoSources).to_string());
            } else {
                if generator.is_none() {
                    let gen = ChatGenerator::load(
                        args.chat_model.as_ref().expect("validated by parse"),
                        args.chat_tokenizer.as_ref().expect("validated by parse"),
                        220,
                    )
                    .map_err(CliError::from)?;
                    generator = Some(gen);
                }
                let gen = generator.as_ref().expect("just loaded");
                match answer_with_citations(gen, &q.question, &ask_chunks) {
                    Ok(AnswerOutcome::Answered {
                        text, citations, ..
                    }) => {
                        report_q.outcome = "answered".to_string();
                        report_q.answer_text = Some(text);
                        report_q.citations = citations
                            .into_iter()
                            .map(|(id, quote)| CitationEntry { id, quote })
                            .collect();
                    }
                    Ok(AnswerOutcome::Abstained { reason }) => {
                        report_q.outcome = "abstained".to_string();
                        report_q.abstain_reason = Some(abstain_reason_label(reason).to_string());
                    }
                    Err(message) => {
                        eprintln!("eval: generation failed for {}: {message}", q.id);
                        report_q.outcome = "error".to_string();
                        report_q.error = Some(message);
                    }
                }
            }
        }
        question_reports.push(report_q);
    }

    let generation_run = !args.skip_generation;
    let mut metrics = compute_metrics(&question_reports, generation_run);
    metrics.faithfulness = None;
    let verdict = eval_verdict(&metrics, partial);

    let report = EvalReport {
        version: 1,
        partial,
        verdict,
        config: EvalConfigReport {
            golden: Some(golden_path.display().to_string()),
            corpus: Some(corpus_dir.display().to_string()),
            embedding_model: Some(model_id),
            tokenizer: Some(embedding_model_id(&tokenizer_path)),
            chat_model: args.chat_model.as_ref().map(|p| embedding_model_id(p)),
            chunker: chunker_str,
            instruction: args.instruction.clone(),
            limit: args.limit,
            ranking_limit,
            ask_limit: args.ask_limit,
            // Recorded only when generation actually ran (the gate lives in
            // the generation phase); retrieval-only reports record None.
            min_top_cosine: if args.skip_generation {
                None
            } else {
                Some(MIN_TOP_COSINE)
            },
            rerank_model: args.rerank_model.as_ref().map(|p| embedding_model_id(p)),
            rerank_pool: args.rerank_pool,
            mmr_lambda: args.mmr_lambda,
            skip_generation: args.skip_generation,
            judge_model: None,
            judge_tokenizer: None,
            max_questions: args.max_questions,
            questions_total,
            questions_run: run_questions.len(),
        },
        metrics,
        questions: question_reports,
    };

    write_report(&out_dir, &report).map_err(CliError::from)?;
    eprintln!(
        "eval: wrote report in {:.3} s",
        started.elapsed().as_secs_f64()
    );
    finish_eval(&report)
}

/// Recompute aggregate/per-kind `errors` from the final per-question rows
/// (count of rows with `error.is_some()`). Pure over the report value;
/// called by the judge pass after scoring so judge generation errors are
/// reflected in the rewritten aggregates (M1).
fn recompute_error_counts(report: &mut EvalReport) {
    report.metrics.errors = report
        .questions
        .iter()
        .filter(|q| q.error.is_some())
        .count();
    for kind_metrics in &mut report.metrics.per_kind {
        kind_metrics.errors = report
            .questions
            .iter()
            .filter(|q| q.kind == kind_metrics.kind && q.error.is_some())
            .count();
    }
}

/// Judge pass: load a saved report, score every answered question with the
/// judge chat model (seed 42 via `ChatGenerator`), and rewrite report
/// JSON+MD with the faithfulness aggregate.
fn cmd_eval_judge(args: &EvalArgs) -> Result<(), CliError> {
    let judge_report_path = args.judge_report.clone().expect("validated by parse");
    let judge_model = args.judge_model.clone().expect("validated by parse");
    let judge_tokenizer = args.judge_tokenizer.clone().expect("validated by parse");

    let raw = fs::read_to_string(&judge_report_path)
        .map_err(|e| format!("cannot read {}: {e}", judge_report_path.display()))
        .map_err(CliError::from)?;
    let mut report: EvalReport = serde_json::from_str(&raw)
        .map_err(|e| format!("cannot parse {}: {e}", judge_report_path.display()))
        .map_err(CliError::from)?;

    let generator = ChatGenerator::load(&judge_model, &judge_tokenizer, JUDGE_MAX_TOKENS)
        .map_err(CliError::from)?;

    // One slot per answered question; None = unparsed output or generation
    // error, counted as 0.0 by faithfulness_mean (denominator = answered).
    let mut scores: Vec<Option<f64>> = Vec::new();
    for q in &mut report.questions {
        if q.outcome != "answered" {
            continue;
        }
        // Clear any stale score from a previous judge run: a failed or
        // unparsed re-judge must not leave the old faithfulness in place.
        q.faithfulness = None;
        let Some(answer) = q.answer_text.clone() else {
            scores.push(None);
            continue;
        };
        let citations: Vec<(i64, String)> = q
            .citations
            .iter()
            .map(|c| (c.id, c.quote.clone()))
            .collect();
        let prompt = build_judge_prompt(&q.question, &answer, &citations);
        match generator.generate(&prompt) {
            Ok(raw_score) => {
                q.judge_raw = Some(raw_score.clone());
                q.faithfulness = parse_judge_score(&raw_score);
                if q.faithfulness.is_none() {
                    eprintln!(
                        "eval judge: no score parsed for {} (raw: {raw_score:?})",
                        q.id
                    );
                }
                scores.push(q.faithfulness);
            }
            Err(message) => {
                eprintln!("eval judge: generation failed for {}: {message}", q.id);
                q.error = Some(message);
                scores.push(None);
            }
        }
    }
    let (faithfulness, scored, unparsed) = faithfulness_mean(&scores);
    eprintln!(
        "eval judge: scored {scored}/{} answered questions ({unparsed} unparsed, counted 0.0)",
        scores.len()
    );

    report.metrics.faithfulness = if scores.is_empty() {
        None
    } else {
        Some(faithfulness)
    };
    report.metrics.faithfulness_scored = scored;
    report.metrics.faithfulness_unparsed = unparsed;
    recompute_error_counts(&mut report);
    report.config.judge_model = Some(embedding_model_id(&judge_model));
    report.config.judge_tokenizer = Some(embedding_model_id(&judge_tokenizer));
    report.verdict = eval_verdict(&report.metrics, report.partial);

    // report.json + report.md are rewritten BESIDE the judged report.json
    // regardless of --out (parser guarantees the file is named report.json).
    let beside_dir = judge_report_path
        .parent()
        .map(Path::to_path_buf)
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or_else(|| PathBuf::from("."));
    write_report(&beside_dir, &report).map_err(CliError::from)?;
    if let Some(out_dir) = &args.out {
        if out_dir != &beside_dir {
            write_report(out_dir, &report).map_err(CliError::from)?;
        }
    }
    finish_eval(&report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn run_defaults_are_stable() {
        let args = RunArgs::parse(&strings(&[
            "--model",
            "m.gguf",
            "--tokenizer",
            "t.json",
            "--prompt",
            "hi",
        ]))
        .unwrap();
        assert_eq!(args.model, PathBuf::from("m.gguf"));
        assert_eq!(args.max_tokens, 1024);
        assert_eq!(args.sampler.temperature, 0.7);
        assert_eq!(args.sampler.top_k, 40);
        assert_eq!(args.sampler.min_p, 0.05);
        assert_eq!(args.sampler.top_p, 0.9);
        assert_eq!(args.backend, "cpu");
        assert!(!args.thinking);
        assert_eq!(args.system, None);
    }

    #[test]
    fn run_rejects_missing_and_unknown_flags() {
        assert!(RunArgs::parse(&strings(&["--prompt", "hi"])).is_err());
        assert!(RunArgs::parse(&strings(&[
            "--model",
            "m",
            "--tokenizer",
            "t",
            "--prompt",
            "hi",
            "--nope"
        ]))
        .is_err());
        assert!(RunArgs::parse(&strings(&[
            "--model",
            "m",
            "--tokenizer",
            "t",
            "--prompt",
            "hi",
            "--max-tokens",
            "x"
        ]))
        .is_err());
    }

    #[test]
    fn embed_collects_repeated_comparisons() {
        let args = EmbedArgs::parse(&strings(&[
            "--model",
            "m",
            "--tokenizer",
            "t",
            "--text",
            "q",
            "--instruction",
            "task",
            "--dims",
            "256",
            "--compare",
            "a",
            "--compare",
            "b",
        ]))
        .unwrap();
        assert_eq!(args.dims, 256);
        assert_eq!(args.instruction.as_deref(), Some("task"));
        assert_eq!(args.compare, vec!["a".to_string(), "b".to_string()]);
    }

    #[test]
    fn ingest_parses_files_and_chunker_flags() {
        let args = IngestArgs::parse(&strings(&[
            "--embedding-model",
            "models/Qwen3-Embedding-0.6B-Q8_0.gguf",
            "--tokenizer",
            "t.json",
            "--db",
            "idx.sqlite",
            "--chunk-max-chars",
            "900",
            "--chunk-overlap-chars",
            "90",
            "a.md",
            "b.txt",
            "--db",
            "idx.sqlite",
        ]))
        .unwrap();
        assert_eq!(
            args.embedding_model,
            PathBuf::from("models/Qwen3-Embedding-0.6B-Q8_0.gguf")
        );
        assert_eq!(args.db, PathBuf::from("idx.sqlite"));
        assert_eq!(args.chunk_max_chars, 900);
        assert_eq!(args.chunk_overlap_chars, 90);
        assert_eq!(
            args.files,
            vec![PathBuf::from("a.md"), PathBuf::from("b.txt")]
        );
        assert_eq!(
            embedding_model_id(&args.embedding_model),
            "Qwen3-Embedding-0.6B-Q8_0"
        );
    }

    #[test]
    fn ingest_defaults_and_missing_rejection() {
        let args = IngestArgs::parse(&strings(&[
            "--embedding-model",
            "m.gguf",
            "--tokenizer",
            "t.json",
            "--db",
            "d.sqlite",
            "a.md",
        ]))
        .unwrap();
        let defaults = ChunkerConfig::default();
        assert_eq!(args.chunk_max_chars, defaults.max_chars);
        assert_eq!(args.chunk_overlap_chars, defaults.overlap_chars);

        // Missing --db.
        assert!(IngestArgs::parse(&strings(&[
            "--embedding-model",
            "m",
            "--tokenizer",
            "t",
            "a.md",
        ]))
        .is_err());
        // Missing files.
        assert!(IngestArgs::parse(&strings(&[
            "--embedding-model",
            "m",
            "--tokenizer",
            "t",
            "--db",
            "d",
        ]))
        .is_err());
        // Unknown flag.
        assert!(IngestArgs::parse(&strings(&[
            "--embedding-model",
            "m",
            "--tokenizer",
            "t",
            "--db",
            "d",
            "--nope",
            "a.md",
        ]))
        .is_err());
        // Bad numeric chunker flag.
        assert!(IngestArgs::parse(&strings(&[
            "--embedding-model",
            "m",
            "--tokenizer",
            "t",
            "--db",
            "d",
            "--chunk-max-chars",
            "x",
            "a.md",
        ]))
        .is_err());
    }

    #[test]
    fn search_parses_query_and_defaults() {
        let args = SearchArgs::parse(&strings(&[
            "--embedding-model",
            "m.gguf",
            "--tokenizer",
            "t.json",
            "--db",
            "idx.sqlite",
            "--query",
            "how do I bake sourdough?",
        ]))
        .unwrap();
        assert_eq!(args.query, "how do I bake sourdough?");
        assert_eq!(args.limit, 8);
        assert_eq!(args.instruction, SEARCH_DEFAULT_INSTRUCTION);
        assert_eq!(args.rerank_model, None);
        assert_eq!(args.rerank_pool, 30);
        assert_eq!(args.mmr_lambda, 0.7);

        let args = SearchArgs::parse(&strings(&[
            "--embedding-model",
            "m.gguf",
            "--tokenizer",
            "t.json",
            "--db",
            "idx.sqlite",
            "--query",
            "q",
            "--limit",
            "3",
            "--instruction",
            "task",
        ]))
        .unwrap();
        assert_eq!(args.limit, 3);
        assert_eq!(args.instruction, "task");
    }

    #[test]
    fn search_parses_rerank_flags() {
        let args = SearchArgs::parse(&strings(&[
            "--embedding-model",
            "m.gguf",
            "--tokenizer",
            "t.json",
            "--db",
            "idx.sqlite",
            "--query",
            "q",
            "--rerank-model",
            "models/Qwen3-Reranker-0.6B-Q8_0.gguf",
            "--rerank-pool",
            "10",
            "--mmr-lambda",
            "0.5",
            "--limit",
            "4",
        ]))
        .unwrap();
        assert_eq!(
            args.rerank_model,
            Some(PathBuf::from("models/Qwen3-Reranker-0.6B-Q8_0.gguf"))
        );
        assert_eq!(args.rerank_pool, 10);
        assert_eq!(args.mmr_lambda, 0.5);
        assert_eq!(args.limit, 4);

        // Boundary lambda values are accepted.
        for lambda in ["0", "0.0", "1", "1.0"] {
            let args = SearchArgs::parse(&strings(&[
                "--embedding-model",
                "m",
                "--tokenizer",
                "t",
                "--db",
                "d",
                "--query",
                "q",
                "--mmr-lambda",
                lambda,
            ]))
            .unwrap();
            assert!((0.0..=1.0).contains(&args.mmr_lambda));
        }
    }

    #[test]
    fn search_rejects_bad_rerank_flags() {
        let base = [
            "--embedding-model",
            "m",
            "--tokenizer",
            "t",
            "--db",
            "d",
            "--query",
            "q",
        ];
        // Lambda out of range (usage error via parse failure).
        for lambda in ["1.5", "-0.1", "2", "NaN", "inf"] {
            let mut argv: Vec<String> = strings(&base);
            argv.push("--mmr-lambda".to_string());
            argv.push(lambda.to_string());
            assert!(
                SearchArgs::parse(&argv).is_err(),
                "lambda {lambda} must be rejected"
            );
        }
        // Non-numeric lambda.
        let mut argv: Vec<String> = strings(&base);
        argv.push("--mmr-lambda".to_string());
        argv.push("x".to_string());
        assert!(SearchArgs::parse(&argv).is_err());
        // Pool 0 rejected; non-numeric pool rejected.
        for pool in ["0", "x"] {
            let mut argv: Vec<String> = strings(&base);
            argv.push("--rerank-pool".to_string());
            argv.push(pool.to_string());
            assert!(
                SearchArgs::parse(&argv).is_err(),
                "pool {pool} must be rejected"
            );
        }
    }

    #[test]
    fn search_rejects_missing_and_unknown_flags() {
        // Missing --query.
        assert!(SearchArgs::parse(&strings(&[
            "--embedding-model",
            "m",
            "--tokenizer",
            "t",
            "--db",
            "d",
        ]))
        .is_err());
        // Missing --db.
        assert!(SearchArgs::parse(&strings(&[
            "--embedding-model",
            "m",
            "--tokenizer",
            "t",
            "--query",
            "q",
        ]))
        .is_err());
        // Unknown flag.
        assert!(SearchArgs::parse(&strings(&[
            "--embedding-model",
            "m",
            "--tokenizer",
            "t",
            "--db",
            "d",
            "--query",
            "q",
            "--nope",
        ]))
        .is_err());
        // Bad numeric flag.
        assert!(SearchArgs::parse(&strings(&[
            "--embedding-model",
            "m",
            "--tokenizer",
            "t",
            "--db",
            "d",
            "--query",
            "q",
            "--limit",
            "x",
        ]))
        .is_err());
    }

    #[test]
    fn db_compatibility_gate() {
        let chunker = "max_chars=1400;overlap_chars=180";
        // Fresh database: absent entries always pass.
        assert!(check_db_compatibility(None, None, "model-a", chunker).is_ok());
        // Matching recorded config passes.
        assert!(check_db_compatibility(Some("model-a"), Some(chunker), "model-a", chunker).is_ok());
        // Model mismatch names both values.
        let err = check_db_compatibility(Some("model-a"), None, "model-b", chunker).unwrap_err();
        assert!(err.contains("model-a"), "{err}");
        assert!(err.contains("model-b"), "{err}");
        // Chunker mismatch names both values.
        let other = "max_chars=900;overlap_chars=90";
        let err = check_db_compatibility(None, Some(other), "model-a", chunker).unwrap_err();
        assert!(err.contains(other), "{err}");
        assert!(err.contains(chunker), "{err}");
    }

    #[test]
    fn model_mismatch_guard() {
        assert_eq!(model_mismatch(None, "model-a"), None);
        assert_eq!(model_mismatch(Some("model-a"), "model-a"), None);
        let message = model_mismatch(Some("model-a"), "model-b").unwrap();
        assert!(message.contains("model-a"), "{message}");
        assert!(message.contains("model-b"), "{message}");
        assert!(message.contains("refusing mixed-model search"), "{message}");
    }

    fn hit(
        fts_rank: Option<usize>,
        vector_rank: Option<usize>,
        vector_score: Option<f32>,
    ) -> HybridHit {
        HybridHit {
            chunk_id: 7,
            rrf_score: 0.0325,
            fts_rank,
            vector_rank,
            vector_score,
            rerank_score: None,
        }
    }

    #[test]
    fn format_hit_breadcrumb_dedupes_title() {
        // Heading path equal to or descending from the title: no duplication.
        let line = format_hit(
            1,
            &hit(Some(1), Some(1), Some(0.9)),
            "France",
            "France",
            "Paris text.",
        );
        assert!(line.contains("[France]"), "{line}");
        assert!(!line.contains("France > France"), "{line}");
        let line = format_hit(
            1,
            &hit(Some(1), None, None),
            "Sourdough Bread",
            "Sourdough Bread > Baking",
            "text",
        );
        assert!(line.contains("[Sourdough Bread > Baking]"), "{line}");
        // Distinct title/heading join normally.
        let line = format_hit(1, &hit(None, None, None), "Guide", "Install", "text");
        assert!(line.contains("[Guide > Install]"), "{line}");
        // Empty title: heading alone.
        let line = format_hit(1, &hit(None, None, None), "", "Install", "text");
        assert!(line.contains("[Install]"), "{line}");
    }

    #[test]
    fn format_hit_omits_empty_breadcrumb_and_ranks_suffix() {
        // Both empty: no brackets at all.
        let line = format_hit(2, &hit(None, None, None), "", "", "plain snippet");
        assert!(!line.contains('['), "{line}");
        assert!(!line.contains('('), "{line}");
        assert!(
            line.starts_with("2. chunk 7 score 0.032500 plain snippet"),
            "{line}"
        );
        // All ranks present.
        let line = format_hit(1, &hit(Some(2), Some(1), Some(0.9)), "T", "H", "text");
        assert!(line.contains("(fts #2, vec #1, cos 0.9000)"), "{line}");
        // Only FTS present: vec/cos omitted.
        let line = format_hit(1, &hit(Some(3), None, None), "T", "H", "text");
        assert!(line.contains("(fts #3)"), "{line}");
        assert!(!line.contains("vec #"), "{line}");
        assert!(!line.contains("cos "), "{line}");
    }

    #[test]
    fn format_hit_snippet_truncates_and_collapses_newlines() {
        let text = format!("a\nb\r{}", "q".repeat(300));
        let line = format_hit(1, &hit(Some(1), None, None), "T", "H", &text);
        assert!(!line.contains('\n'), "{line}");
        assert!(!line.contains('\r'), "{line}");
        assert!(line.contains("a b "), "{line}");
        // Snippet is the first 200 chars: 4 leading chars (a, \n, b, \r)
        // plus 196 of the q-run.
        assert_eq!(line.matches('q').count(), 196, "{line}");
    }

    #[test]
    fn format_hit_appends_rerank_score_after_ranks() {
        // Without a rerank score the line is unchanged (no "rerank" text).
        let line = format_hit(1, &hit(Some(2), Some(1), Some(0.9)), "T", "H", "text");
        assert!(!line.contains("rerank"), "{line}");

        // With a rerank score: `rerank <score:.3>` after the ranks suffix,
        // before the snippet.
        let mut reranked = hit(Some(2), Some(1), Some(0.9));
        reranked.rerank_score = Some(0.875);
        let line = format_hit(1, &reranked, "T", "H", "text");
        assert!(
            line.contains("(fts #2, vec #1, cos 0.9000) rerank 0.875 text"),
            "{line}"
        );

        // Rerank suffix also appears when no ranks are present.
        let mut only_rerank = hit(None, None, None);
        only_rerank.rerank_score = Some(0.5);
        let line = format_hit(3, &only_rerank, "T", "H", "text");
        assert!(line.contains("rerank 0.500 text"), "{line}");
        assert!(!line.contains('('), "{line}");
    }

    fn rerank_hit(id: i64, score: f32) -> HybridHit {
        HybridHit {
            chunk_id: id,
            rrf_score: 0.0,
            fts_rank: None,
            vector_rank: None,
            vector_score: None,
            rerank_score: Some(score),
        }
    }

    /// Hits 1/2/3 with rerank scores 1.0/0.95/0.9; embeddings [1,0], [1,0],
    /// [0,1] give MMR order [1, 3, 2] at lambda 0.7 (see retrieve tests),
    /// while pure rerank order is [1, 2, 3].
    fn mmr_fixture_hits() -> Vec<HybridHit> {
        vec![rerank_hit(1, 1.0), rerank_hit(2, 0.95), rerank_hit(3, 0.9)]
    }

    #[test]
    fn mmr_or_rerank_applies_mmr_when_all_embeddings_match() {
        // (i) All present with matching dims -> MMR order, no fallback.
        let hits = mmr_fixture_hits();
        let embeddings: HashMap<i64, Option<Vec<f32>>> = [
            (1, Some(vec![1.0, 0.0])),
            (2, Some(vec![1.0, 0.0])),
            (3, Some(vec![0.0, 1.0])),
        ]
        .into_iter()
        .collect();
        let (order, fallback) = mmr_or_rerank_order(&hits, &embeddings, Some(2), 0.7, 3);
        assert_eq!(order, vec![1, 3, 2]);
        assert_eq!(fallback, None);
        // Expected dims derived from the first pooled embedding when the
        // manifest entry is absent: same result.
        let (order, fallback) = mmr_or_rerank_order(&hits, &embeddings, None, 0.7, 3);
        assert_eq!(order, vec![1, 3, 2]);
        assert_eq!(fallback, None);
    }

    #[test]
    fn mmr_or_rerank_falls_back_when_embedding_missing() {
        // (ii) One pooled chunk has no embedding (None) -> pure rerank order.
        let hits = mmr_fixture_hits();
        let embeddings: HashMap<i64, Option<Vec<f32>>> = [
            (1, Some(vec![1.0, 0.0])),
            (2, None),
            (3, Some(vec![0.0, 1.0])),
        ]
        .into_iter()
        .collect();
        let (order, fallback) = mmr_or_rerank_order(&hits, &embeddings, Some(2), 0.7, 3);
        assert_eq!(order, vec![1, 2, 3]);
        assert_eq!(fallback, Some(RerankFallback::MissingEmbedding));
    }

    #[test]
    fn mmr_or_rerank_falls_back_on_dims_mismatch() {
        // (iii) One pooled embedding has the wrong dims -> pure rerank
        // order, whether expected dims come from the manifest (Some(2))
        // or are derived from the first pooled embedding (None -> 2).
        let hits = mmr_fixture_hits();
        let embeddings: HashMap<i64, Option<Vec<f32>>> = [
            (1, Some(vec![1.0, 0.0])),
            (2, Some(vec![1.0, 0.0])),
            (3, Some(vec![0.0, 1.0, 0.0])),
        ]
        .into_iter()
        .collect();
        for expected_dims in [Some(2), None] {
            let (order, fallback) = mmr_or_rerank_order(&hits, &embeddings, expected_dims, 0.7, 3);
            assert_eq!(order, vec![1, 2, 3], "expected_dims={expected_dims:?}");
            assert_eq!(
                fallback,
                Some(RerankFallback::DimsMismatch(2)),
                "expected_dims={expected_dims:?}"
            );
        }
    }

    #[test]
    fn mmr_or_rerank_falls_back_when_embedding_absent_from_map() {
        // (iv) Model-mismatch embeddings are filtered to None by the store
        // wrapper before this helper; an absent map entry (chunk 2 not in
        // the map at all) must fall back the same way.
        let hits = mmr_fixture_hits();
        let embeddings: HashMap<i64, Option<Vec<f32>>> =
            [(1, Some(vec![1.0, 0.0])), (3, Some(vec![0.0, 1.0]))]
                .into_iter()
                .collect();
        let (order, fallback) = mmr_or_rerank_order(&hits, &embeddings, Some(2), 0.7, 3);
        assert_eq!(order, vec![1, 2, 3]);
        assert_eq!(fallback, Some(RerankFallback::MissingEmbedding));
    }

    fn ask_base() -> Vec<String> {
        strings(&[
            "--chat-model",
            "models/Qwen3.5-0.8B-Q4_K_M.gguf",
            "--chat-tokenizer",
            "models/Qwen3.5-0.8B-tokenizer.json",
            "--embedding-model",
            "m.gguf",
            "--tokenizer",
            "t.json",
            "--db",
            "idx.sqlite",
            "--query",
            "How do I bake sourdough bread at home?",
        ])
    }

    #[test]
    fn ask_parses_happy_path_and_defaults() {
        let args = AskArgs::parse(&ask_base()).unwrap();
        assert_eq!(
            args.chat_model,
            PathBuf::from("models/Qwen3.5-0.8B-Q4_K_M.gguf")
        );
        assert_eq!(
            args.chat_tokenizer,
            PathBuf::from("models/Qwen3.5-0.8B-tokenizer.json")
        );
        assert_eq!(args.embedding_model, PathBuf::from("m.gguf"));
        assert_eq!(args.limit, 8);
        assert_eq!(args.max_answer_tokens, 220);
        assert_eq!(args.instruction, SEARCH_DEFAULT_INSTRUCTION);
        assert_eq!(args.rerank_model, None);
        assert_eq!(args.rerank_pool, 30);
        assert_eq!(args.mmr_lambda, 0.7);

        let mut argv = ask_base();
        argv.extend(strings(&[
            "--limit",
            "3",
            "--max-answer-tokens",
            "64",
            "--rerank-model",
            "r.gguf",
            "--rerank-pool",
            "10",
            "--mmr-lambda",
            "0.5",
            "--instruction",
            "task",
        ]));
        let args = AskArgs::parse(&argv).unwrap();
        assert_eq!(args.limit, 3);
        assert_eq!(args.max_answer_tokens, 64);
        assert_eq!(args.rerank_model, Some(PathBuf::from("r.gguf")));
        assert_eq!(args.rerank_pool, 10);
        assert_eq!(args.mmr_lambda, 0.5);
        assert_eq!(args.instruction, "task");
    }

    #[test]
    fn ask_rejects_missing_chat_flags_and_bad_values() {
        // Missing --chat-model.
        let argv: Vec<String> =
            ask_base().iter().skip(2).cloned().collect::<Vec<_>>()[0..].to_vec();
        assert!(AskArgs::parse(&argv).is_err());
        // Missing --chat-tokenizer.
        let mut argv = ask_base();
        argv.drain(2..4);
        assert!(AskArgs::parse(&argv).is_err());
        // --max-answer-tokens 0 rejected; non-numeric rejected.
        for value in ["0", "x"] {
            let mut argv = ask_base();
            argv.extend(strings(&["--max-answer-tokens", value]));
            assert!(AskArgs::parse(&argv).is_err(), "value {value}");
        }
        // Unknown flag rejected.
        let mut argv = ask_base();
        argv.push("--nope".to_string());
        assert!(AskArgs::parse(&argv).is_err());
        // Bad rerank values rejected (same guards as search).
        for extra in ["--rerank-pool", "--mmr-lambda"] {
            let bad = if extra.contains("pool") { "0" } else { "1.5" };
            let mut argv = ask_base();
            argv.extend(strings(&[extra, bad]));
            assert!(AskArgs::parse(&argv).is_err(), "extra {extra}");
        }
    }

    fn eval_fresh_base() -> Vec<String> {
        strings(&[
            "--golden",
            "eval/golden.json",
            "--corpus",
            "eval/corpus",
            "--embedding-model",
            "emb.gguf",
            "--tokenizer",
            "tok.json",
            "--out",
            "eval/reports",
        ])
    }

    #[test]
    fn eval_args_skip_generation_needs_no_chat_model() {
        let mut argv = eval_fresh_base();
        argv.push("--skip-generation".to_string());
        let parsed = EvalArgs::parse(&argv).unwrap();
        assert!(parsed.skip_generation);
        assert_eq!(parsed.limit, 8);
        assert_eq!(parsed.ask_limit, 4);
    }

    #[test]
    fn eval_args_full_mode_requires_chat_model_and_out() {
        // Missing chat model without --skip-generation.
        assert!(EvalArgs::parse(&eval_fresh_base()).is_err());
        // Missing --out.
        let mut argv = strings(&[
            "--golden",
            "g.json",
            "--corpus",
            "c",
            "--embedding-model",
            "e.gguf",
            "--tokenizer",
            "t.json",
            "--chat-model",
            "c.gguf",
            "--chat-tokenizer",
            "ct.json",
        ]);
        assert!(EvalArgs::parse(&argv).is_err());
        // Happy full mode.
        argv.extend(strings(&["--out", "o", "--max-questions", "6"]));
        let parsed = EvalArgs::parse(&argv).unwrap();
        assert_eq!(parsed.max_questions, Some(6));
    }

    #[test]
    fn eval_args_judge_mode_rules() {
        let judge = strings(&[
            "--judge-report",
            "eval/reports/report.json",
            "--judge-model",
            "j.gguf",
            "--judge-tokenizer",
            "jt.json",
        ]);
        assert!(EvalArgs::parse(&judge).is_ok());
        // --skip-generation + --judge-report combo rejected.
        let mut argv = judge.clone();
        argv.push("--skip-generation".to_string());
        assert!(EvalArgs::parse(&argv).is_err());
        // Judge report without judge model rejected.
        assert!(EvalArgs::parse(&strings(&["--judge-report", "r.json"])).is_err());
        // Judge model without judge report rejected (separate pass only).
        let mut argv = eval_fresh_base();
        argv.push("--skip-generation".to_string());
        argv.extend(strings(&["--judge-model", "j.gguf"]));
        assert!(EvalArgs::parse(&argv).is_err());
        // Fresh-only flags combined with judge report rejected.
        let mut argv = judge.clone();
        argv.extend(strings(&["--golden", "g.json"]));
        assert!(EvalArgs::parse(&argv).is_err());
        // Presence-tracked fresh-run flags rejected in judge mode (G4).
        for extra in [
            strings(&["--limit", "3"]),
            // Explicit default value: presence, not value, is rejected (M2).
            strings(&["--limit", "8"]),
            strings(&["--ask-limit", "2"]),
            strings(&["--instruction", "x"]),
            strings(&["--rerank-model", "r.gguf"]),
            strings(&["--rerank-pool", "10"]),
            strings(&["--mmr-lambda", "0.5"]),
        ] {
            let mut argv = judge.clone();
            argv.extend(extra);
            let err = EvalArgs::parse(&argv).unwrap_err();
            assert!(err.contains("judge mode"), "{err}");
        }
        // Judge report file must be named report.json (G4b).
        let bad_name = strings(&[
            "--judge-report",
            "eval/reports/my-report.json",
            "--judge-model",
            "j.gguf",
            "--judge-tokenizer",
            "jt.json",
        ]);
        let err = EvalArgs::parse(&bad_name).unwrap_err();
        assert!(err.contains("report.json"), "{err}");
    }

    #[test]
    fn eval_args_bad_values_rejected() {
        for extra in [
            strings(&["--limit", "0"]),
            strings(&["--ask-limit", "0"]),
            strings(&["--rerank-pool", "0"]),
            strings(&["--mmr-lambda", "1.5"]),
            strings(&["--max-questions", "0"]),
            strings(&["--nope"]),
        ] {
            let mut argv = eval_fresh_base();
            argv.push("--skip-generation".to_string());
            argv.extend(extra);
            assert!(EvalArgs::parse(&argv).is_err(), "{argv:?}");
        }
        // Missing --golden in fresh mode.
        let argv = strings(&[
            "--corpus",
            "c",
            "--embedding-model",
            "e.gguf",
            "--tokenizer",
            "t.json",
            "--out",
            "o",
            "--skip-generation",
        ]);
        assert!(EvalArgs::parse(&argv).is_err());
    }

    #[test]
    fn eval_verdict_partial_without_faithfulness_and_fail_on_miss() {
        let base = MetricsReport {
            recall_at_5: Some(0.9),
            mrr: Some(0.8),
            citation_validity: Some(1.0),
            faithfulness: None,
            faithfulness_scored: 0,
            faithfulness_unparsed: 0,
            context_precision_at_5: Some(0.5),
            abstention_rate: Some(0.9),
            answered_but_unanswerable: 0,
            errors: 0,
            per_kind: Vec::new(),
        };
        assert_eq!(eval_verdict(&base, false), VERDICT_PARTIAL);
        // Partial + faithfulness-unmeasured stays PARTIAL_FAITHFULNESS_NOT_MEASURED.
        assert_eq!(eval_verdict(&base, true), VERDICT_PARTIAL);
        let mut judged = base.clone();
        judged.faithfulness = Some(0.9);
        assert_eq!(eval_verdict(&judged, false), VERDICT_PASS);
        // Partial runs can never PASS (G5).
        assert_eq!(eval_verdict(&judged, true), VERDICT_PARTIAL_RUN);
        let mut misses = judged.clone();
        misses.faithfulness = Some(0.5);
        assert_eq!(eval_verdict(&misses, false), VERDICT_FAIL);
        assert_eq!(eval_verdict(&misses, true), VERDICT_FAIL);
        let mut low_recall = base;
        low_recall.recall_at_5 = Some(0.5);
        assert_eq!(eval_verdict(&low_recall, false), VERDICT_FAIL);
        // Context precision is not gated: low precision alone never FAILs.
        let mut low_precision = judged.clone();
        low_precision.context_precision_at_5 = Some(0.0);
        assert_eq!(eval_verdict(&low_precision, false), VERDICT_PASS);
    }

    #[allow(clippy::too_many_arguments)]
    fn qrow(
        id: &str,
        kind: EvalKind,
        gold: Vec<i64>,
        outcome: &str,
        recall: Option<f64>,
        rr: Option<f64>,
        precision: Option<f64>,
        citations: usize,
    ) -> QuestionReport {
        QuestionReport {
            id: id.to_string(),
            kind,
            question: format!("q {id}"),
            retrieved: Vec::new(),
            gold,
            gold_chunks: Vec::new(),
            outcome: outcome.to_string(),
            abstain_reason: None,
            error: None,
            answer_text: None,
            citations: (0..citations)
                .map(|i| CitationEntry {
                    id: i as i64 + 1,
                    quote: "quote".to_string(),
                })
                .collect(),
            recall_at_5: recall,
            context_precision_at_5: precision,
            reciprocal_rank: rr,
            faithfulness: None,
            judge_raw: None,
        }
    }

    #[test]
    fn compute_metrics_hand_computed_macro() {
        let rows = vec![
            // Answerable, full hit, answered with citation.
            qrow(
                "q1",
                EvalKind::Answerable,
                vec![10],
                "answered",
                Some(1.0),
                Some(1.0),
                Some(1.0),
                1,
            ),
            // Multi-hop partial: 1/2 gold -> recall 0.5.
            qrow(
                "q2",
                EvalKind::MultiHop,
                vec![20, 21],
                "answered",
                Some(0.5),
                Some(0.5),
                Some(0.2),
                1,
            ),
            // Unanswerable abstained: excluded from recall/MRR/precision.
            qrow(
                "q3",
                EvalKind::Unanswerable,
                vec![],
                "abstained",
                None,
                None,
                None,
                0,
            ),
            // Answerable generation error: counted in errors, excluded from
            // the citation denominator.
            qrow(
                "q4",
                EvalKind::Answerable,
                vec![30],
                "error",
                Some(0.0),
                Some(0.0),
                Some(0.0),
                0,
            ),
        ];
        let m = compute_metrics(&rows, true);
        // Macro over q1,q2,q4: recall (1+0.5+0)/3, mrr same, precision (1+0.2+0)/3.
        assert!((m.recall_at_5.unwrap() - 0.5).abs() < 1e-12, "{m:?}");
        assert!((m.mrr.unwrap() - 0.5).abs() < 1e-12);
        assert!((m.context_precision_at_5.unwrap() - 0.4).abs() < 1e-12);
        // Citation validity over answered only (q1,q2): 2/2.
        assert_eq!(m.citation_validity, Some(1.0));
        assert_eq!(m.abstention_rate, Some(1.0));
        assert_eq!(m.answered_but_unanswerable, 0);
        assert_eq!(m.errors, 1);
        let ans = m
            .per_kind
            .iter()
            .find(|k| k.kind == EvalKind::Answerable)
            .unwrap();
        assert_eq!((ans.count, ans.errors, ans.answered), (2, 1, 1));
        assert_eq!(ans.recall_at_5, Some(0.5));
        let mh = m
            .per_kind
            .iter()
            .find(|k| k.kind == EvalKind::MultiHop)
            .unwrap();
        assert_eq!(mh.recall_at_5, Some(0.5));
        assert_eq!(mh.context_precision_at_5, Some(0.2));
        let un = m
            .per_kind
            .iter()
            .find(|k| k.kind == EvalKind::Unanswerable)
            .unwrap();
        assert_eq!(un.recall_at_5, None);
        assert_eq!(un.abstained, 1);
        // Retrieval-only: generation metrics unmeasured.
        let m2 = compute_metrics(&rows, false);
        assert_eq!(m2.citation_validity, None);
        assert_eq!(m2.abstention_rate, None);
        assert_eq!(m2.errors, 1);
    }

    #[test]
    fn compute_metrics_empty_is_all_null() {
        let m = compute_metrics(&[], true);
        assert_eq!(m.recall_at_5, None);
        assert_eq!(m.mrr, None);
        assert_eq!(m.context_precision_at_5, None);
        assert_eq!(m.citation_validity, None);
        assert_eq!(m.abstention_rate, None);
        assert_eq!(m.errors, 0);
        assert!(m
            .per_kind
            .iter()
            .all(|k| k.count == 0 && k.recall_at_5.is_none()));
    }

    #[test]
    fn resolve_gold_against_in_memory_store() {
        let store = RagStore::open_in_memory().unwrap();
        let draft = |text: &str| inf_rag::ChunkDraft {
            heading_path: String::new(),
            text: text.to_string(),
            contextual_text: text.to_string(),
        };
        let corpus = Path::new("eval/corpus");
        let source_path = corpus.join("fab.md").display().to_string();
        let doc_id = store
            .insert_document(
                "T",
                &source_path,
                "md",
                "sha-fab",
                &[draft("zero"), draft("one"), draft("two")],
            )
            .unwrap();
        let chunks = store.chunks_for_doc(doc_id).unwrap();
        let by_name = HashMap::from([("fab.md".to_string(), doc_id)]);
        let ids = resolve_gold(
            &store,
            &by_name,
            corpus,
            &[
                GoldChunkRef {
                    doc: "fab.md".to_string(),
                    chunk: 1,
                },
                GoldChunkRef {
                    doc: "fab.md".to_string(),
                    chunk: 2,
                },
            ],
        )
        .unwrap();
        assert_eq!(ids, vec![chunks[1].id, chunks[2].id]);
        // Missing ordinal -> Err naming the gold ref.
        let err = resolve_gold(
            &store,
            &by_name,
            corpus,
            &[GoldChunkRef {
                doc: "fab.md".to_string(),
                chunk: 9,
            }],
        )
        .unwrap_err();
        assert!(
            matches!(err, CliError::Message(ref msg) if msg.contains("fab.md#9")),
            "{err:?}"
        );
        // Missing doc -> Err.
        assert!(resolve_gold(
            &store,
            &by_name,
            corpus,
            &[GoldChunkRef {
                doc: "nope.md".to_string(),
                chunk: 0,
            }],
        )
        .is_err());
        // Source-path fallback (empty map) also resolves.
        let ids = resolve_gold(
            &store,
            &HashMap::new(),
            corpus,
            &[GoldChunkRef {
                doc: "fab.md".to_string(),
                chunk: 0,
            }],
        )
        .unwrap();
        assert_eq!(ids, vec![chunks[0].id]);
    }
    #[test]
    fn selftest_zero_tokens_is_a_failure() {
        assert!(require_selftest_tokens(0).is_err());
        assert!(require_selftest_tokens(1).is_ok());
        assert!(require_selftest_tokens(2).is_ok());
    }

    #[test]
    fn selftest_manifest_bundle_entries_and_sha256_helper() {
        let manifest = parse_selftest_manifest(
            r#"{
              "models": [
                {"id":"qwen3.5-0.8b-chat","role":"chat-default","file":"Qwen3.5-0.8B-Q4_K_M.gguf","bundle":true,"size_bytes":3,"sha256":"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
                {"id":"qwen3.5-0.8b-tokenizer","role":"tokenizer","file":"Qwen3.5-0.8B-tokenizer.json","bundle":true},
                {"id":"opt-out","role":"chat-large","file":"big.gguf","bundle":false}
              ],
              "optional": [
                {"id":"extra","role":"embedding","file":"emb.gguf","bundle":true}
              ]
            }"#,
        )
        .unwrap();
        let bundle = selftest_bundle_entries(&manifest);
        assert_eq!(bundle.len(), 3);
        assert_eq!(
            find_selftest_chat_file(&bundle).as_deref(),
            Some("Qwen3.5-0.8B-Q4_K_M.gguf")
        );
        assert_eq!(
            find_selftest_tokenizer_file(&bundle).as_deref(),
            Some("Qwen3.5-0.8B-tokenizer.json")
        );
        assert_eq!(
            sha256_hex_of_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert!(parse_selftest_manifest("{not json").is_err());
    }

    #[test]
    fn selftest_args_validation_and_models_dir_probe() {
        let args = SelftestArgs::parse(&strings(&[])).unwrap();
        assert_eq!(args.max_tokens, 2);
        assert!(!args.skip_generation);
        assert_eq!(args.models_dir, None);
        let args = SelftestArgs::parse(&strings(&[
            "--models-dir",
            "models",
            "--max-tokens",
            "16",
            "--skip-generation",
        ]))
        .unwrap();
        assert_eq!(args.max_tokens, 16);
        assert!(args.skip_generation);
        for bad in ["0", "17", "x"] {
            assert!(
                SelftestArgs::parse(&strings(&["--max-tokens", bad])).is_err(),
                "value {bad}"
            );
        }
        assert!(SelftestArgs::parse(&strings(&["--nope"])).is_err());

        let exe_dir = PathBuf::from("/exe");
        let candidates = selftest_probe_candidates(&exe_dir, Some("/env-models"));
        assert_eq!(candidates[0], PathBuf::from("/env-models"));
        assert_eq!(candidates[1], PathBuf::from("/exe/models"));
        assert_eq!(
            candidates[2],
            PathBuf::from("/exe/../share/inf-pipeline/models")
        );
        assert_eq!(candidates[3], PathBuf::from("/exe/resources/models"));
        assert_eq!(candidates[4], PathBuf::from("models"));
        assert_eq!(candidates[5], PathBuf::from("/exe/../../models"));
        // No candidate with a manifest -> Err listing probed paths.
        let err = pick_selftest_models_dir(&candidates).unwrap_err();
        assert!(err.contains("/env-models"), "{err}");

        // Pick the first candidate that actually contains manifest.json.
        let base = std::env::temp_dir().join(format!("inf-selftest-probe-{}", std::process::id()));
        let dir = base.join("picked");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("manifest.json"), "{}").unwrap();
        let picked = pick_selftest_models_dir(&[base.join("missing"), dir.clone()]).unwrap();
        assert_eq!(picked, dir);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn ranking_limit_for_raises_below_five() {
        assert_eq!(ranking_limit_for(3), 5);
        assert_eq!(ranking_limit_for(5), 5);
        assert_eq!(ranking_limit_for(8), 8);
        assert_eq!(ranking_limit_for(0), 5);
    }

    #[test]
    fn recompute_error_counts_matches_rows() {
        let mut rows = vec![
            qrow(
                "q1",
                EvalKind::Answerable,
                vec![10],
                "answered",
                Some(1.0),
                Some(1.0),
                Some(1.0),
                1,
            ),
            qrow(
                "q2",
                EvalKind::Answerable,
                vec![11],
                "error",
                Some(0.0),
                Some(0.0),
                Some(0.0),
                0,
            ),
            qrow(
                "q3",
                EvalKind::MultiHop,
                vec![20, 21],
                "error",
                Some(0.5),
                Some(0.5),
                Some(0.2),
                0,
            ),
            qrow(
                "q4",
                EvalKind::Unanswerable,
                vec![],
                "abstained",
                None,
                None,
                None,
                0,
            ),
        ];
        rows[1].error = Some("judge generation failed".to_string());
        rows[2].error = Some("generation failed".to_string());
        let mut report = EvalReport {
            version: 1,
            partial: false,
            verdict: "FAIL".to_string(),
            config: EvalConfigReport {
                golden: None,
                corpus: None,
                embedding_model: None,
                tokenizer: None,
                chat_model: None,
                chunker: "max_chars=1400;overlap_chars=180".to_string(),
                instruction: String::new(),
                limit: 8,
                ranking_limit: 8,
                ask_limit: 4,
                min_top_cosine: None,
                rerank_model: None,
                rerank_pool: 30,
                mmr_lambda: 0.7,
                skip_generation: false,
                judge_model: None,
                judge_tokenizer: None,
                max_questions: None,
                questions_total: rows.len(),
                questions_run: rows.len(),
            },
            metrics: compute_metrics(&rows, true),
            questions: rows,
        };
        // Stale aggregates start wrong on purpose.
        report.metrics.errors = 99;
        recompute_error_counts(&mut report);
        assert_eq!(report.metrics.errors, 2);
        let by_kind = |kind: EvalKind| {
            report
                .metrics
                .per_kind
                .iter()
                .find(|k| k.kind == kind)
                .unwrap()
                .errors
        };
        assert_eq!(by_kind(EvalKind::Answerable), 1);
        assert_eq!(by_kind(EvalKind::MultiHop), 1);
        assert_eq!(by_kind(EvalKind::Unanswerable), 0);
    }
}
