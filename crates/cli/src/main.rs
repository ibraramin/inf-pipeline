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
use inf_rag::{chunk_doc, hybrid_search, ingest_path, ChunkerConfig, HybridHit, RagStore};

/// CLI failure: a plain message (exit 1) or a usage error (exit 2).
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
        Some("run") => cmd_run(&argv[1..]).map_err(CliError::from),
        Some("embed") => cmd_embed(&argv[1..]).map_err(CliError::from),
        Some("ingest") => cmd_ingest(&argv[1..]),
        Some("search") => cmd_search(&argv[1..]),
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
         \x20 --limit N           max hits (default 8; 0 prints no results)\n\
         \x20 --instruction TEXT  embedding query instruction (default: web-search retrieval)\n\
         \x20 The db must already exist (run `inf ingest` first); `:memory:`\n\
         \x20 is not supported for search.\n\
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
        let result = (|| -> Result<(), String> {
            let doc = ingest_path(path).map_err(|e| format!("error {}: {e}", path.display()))?;
            if store
                .has_document_with_sha256(&doc.source_sha256)
                .map_err(|e| e.to_string())?
            {
                println!("skip (duplicate sha256) {}", path.display());
                return Ok(());
            }
            let chunks = chunk_doc(&doc, &config);
            // Embed ALL chunks before any store write for this file: an
            // embedding failure leaves no partial document behind.
            let mut embeddings = Vec::with_capacity(chunks.len());
            for draft in &chunks {
                let vector = engine
                    .embed_text(&tokenizer, &draft.contextual_text)
                    .map_err(|e| format!("embedding failed: {e}"))?;
                embeddings.push(vector);
            }
            store
                .insert_document_with_embeddings(
                    &doc.title,
                    &path.display().to_string(),
                    doc.format.as_str(),
                    &doc.source_sha256,
                    &chunks,
                    &model_id,
                    &embeddings,
                    &chunker_str,
                )
                .map_err(|e| e.to_string())?;
            println!(
                "ingested {}: {} blocks, {} chunks",
                path.display(),
                doc.blocks.len(),
                chunks.len()
            );
            Ok(())
        })();
        if let Err(message) = result {
            eprintln!("{message}");
            failures += 1;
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
}

impl SearchArgs {
    fn parse(args: &[String]) -> Result<Self, String> {
        let mut embedding_model = None;
        let mut tokenizer = None;
        let mut db = None;
        let mut query = None;
        let mut limit = 8usize;
        let mut instruction = SEARCH_DEFAULT_INSTRUCTION.to_string();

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
                other => return Err(format!("unknown argument {other:?}")),
            }
            i += 1;
        }

        Ok(Self {
            embedding_model: embedding_model.ok_or("--embedding-model is required")?,
            tokenizer: tokenizer.ok_or("--tokenizer is required")?,
            db: db.ok_or("--db is required")?,
            query: query.ok_or("--query is required")?,
            limit,
            instruction,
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
/// omitted when none are present. The snippet is the first 200 characters
/// of `text` with newlines collapsed to spaces.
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
    line.push(' ');
    line.push_str(&snippet);
    line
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
    // Engine/tokenizer construction mirrors cmd_embed exactly.
    let engine = Qwen3Engine::load(&args.embedding_model)
        .map_err(|e| format!("cannot load {}: {e}", args.embedding_model.display()))
        .map_err(CliError::from)?;
    let tokenizer = TokenizerAdapter::from_file(&args.tokenizer)
        .map_err(|e| format!("cannot load {}: {e}", args.tokenizer.display()))
        .map_err(CliError::from)?;

    let query_embedding = engine
        .embed_query(&tokenizer, &args.instruction, &args.query)
        .map_err(|e| format!("embedding failed: {e}"))
        .map_err(CliError::from)?;
    let hits = hybrid_search(
        &store,
        &args.query,
        &query_embedding,
        &model_id,
        50,
        50,
        args.limit,
    )
    .map_err(|e| e.to_string())
    .map_err(CliError::from)?;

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
}
