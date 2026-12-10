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

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use inf_engine::chat::visible_answer;
use inf_engine::parity::cosine;
use inf_engine::sampling::{sample, Rng, SamplerParams};
use inf_engine::{truncate_embedding, Model, Qwen3Engine, TokenizerAdapter};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("inf: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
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
        Some("run") => cmd_run(&argv[1..]),
        Some("embed") => cmd_embed(&argv[1..]),
        Some("help") | Some("--help") | Some("-h") => {
            usage();
            Ok(())
        }
        Some(other) => Err(format!("unknown command {other:?}; try `inf help`")),
    }
}

fn usage() {
    println!(
        "inf {} — local inference for Qwen3 dense models\n\
         \n\
         USAGE:\n\
         \x20 inf run   --model M --tokenizer T --prompt TEXT [options]\n\
         \x20 inf embed --model M --tokenizer T --text TEXT [options]\n\
         \x20 inf version\n\
         \n\
         run options:\n\
         \x20 --system TEXT        system turn (default: Qwen assistant prompt)\n\
         \x20 --max-tokens N       default 128\n\
         \x20 --temp F             temperature, 0 = greedy (default 0.7)\n\
         \x20 --top-k N            default 20, 0 disables\n\
         \x20 --top-p F            default 0.9, 1.0 disables\n\
         \x20 --min-p F            default 0.0\n\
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
         Output: `inf run` prints the answer; `inf embed` prints a JSON vector, or\n\
         `cosine VALUE<TAB>TEXT` lines when --compare is used. Stats go to stderr.",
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

fn parse_usize(flag: &str, raw: &str) -> Result<usize, String> {
    raw.parse::<usize>()
        .map_err(|e| format!("bad value for {flag}: {raw:?} ({e})"))
}

fn parse_u64(flag: &str, raw: &str) -> Result<u64, String> {
    raw.parse::<u64>()
        .map_err(|e| format!("bad value for {flag}: {raw:?} ({e})"))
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
        let mut max_tokens = 128usize;
        let mut text_out = None;
        let mut backend = "cpu".to_string();
        let mut sampler = SamplerParams::default();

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
        assert_eq!(args.max_tokens, 128);
        assert_eq!(args.sampler.temperature, 0.7);
        assert_eq!(args.sampler.top_k, 20);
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
}
