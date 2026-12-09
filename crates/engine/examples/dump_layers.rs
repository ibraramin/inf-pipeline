//! Dev binary: dump per-layer residual-stream records (INFL v2) for one
//! token position, for CPU-vs-GPU comparison with
//! `scripts/parity/compare_layers.py`.
//!
//! Records are `layer_{index}` (post-FFN residual stream, shape
//! `[n_embd]`), one per layer, for the traced token only. Tokens
//! `0..=token_index` are fed one by one through a session's `decode` (not
//! prefill), giving uniform per-token records on CPU and GPU. The sink is
//! cleared before the traced token so only its records are written.
//!
//! ```text
//! "INFL" u32 version=2 u32 n_records
//! per record: u16 name_len, name, u32 ndim, u32[ndim], u32 n_elems, f32[n_elems]
//! ```

use std::path::Path;
use std::process::ExitCode;
use std::sync::{Arc, Mutex};

use inf_engine::backend::{Backend, WgpuBackend};
use inf_engine::model::Model;
use inf_engine::parity::{write_infl_v2, TraceSink};
use inf_engine::TokenizerAdapter;

const USAGE: &str = "usage: dump_layers --model PATH (--prompt TEXT --tokenizer PATH | --ids-file PATH) --out PATH [--backend cpu|wgpu] [--token-index N]\n\
  --model PATH       GGUF model (required)\n\
  --tokenizer PATH   tokenizer.json (required for --prompt; --prompt is encoded\n\
                     with TokenizerAdapter::encode(text, false), i.e. no added\n\
                     special tokens, matching dump_logits --tokenize)\n\
  --prompt TEXT      raw prompt text (xor --ids-file)\n\
  --ids-file PATH    whitespace-separated u32 token ids (xor --prompt)\n\
  --backend cpu|wgpu backend (default cpu)\n\
  --out PATH         INFL v2 output (required)\n\
  --token-index N    token position to trace (default: last prompt token)";

#[derive(Default)]
struct Args {
    model: Option<String>,
    tokenizer: Option<String>,
    prompt: Option<String>,
    ids_file: Option<String>,
    out: Option<String>,
    backend: String,
    token_index: Option<usize>,
}

fn backend_name(args: &Args) -> &str {
    if args.backend.is_empty() {
        "cpu"
    } else {
        &args.backend
    }
}

fn load_model(args: &Args, path: &str) -> Result<Model, String> {
    if backend_name(args) == "wgpu" {
        let backend =
            Arc::new(WgpuBackend::new().map_err(|e| format!("cannot create wgpu backend: {e}"))?);
        eprintln!("backend: wgpu ({})", backend.info().device_name);
        Model::load_with_backend(path, Some(backend))
    } else {
        Model::load(path)
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("dump_layers: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    let model_path = args.model.as_deref().ok_or("--model is required")?;
    let out = args.out.clone().ok_or("--out is required")?;
    if args.prompt.is_some() && args.ids_file.is_some() {
        return Err("--prompt and --ids-file are mutually exclusive".to_string());
    }
    if args.prompt.is_none() && args.ids_file.is_none() {
        return Err(format!("pass --prompt or --ids-file\n{USAGE}"));
    }

    let ids: Vec<u32> = if let Some(prompt) = &args.prompt {
        let tokenizer_path = args
            .tokenizer
            .as_deref()
            .ok_or("--tokenizer is required with --prompt")?;
        let tokenizer = TokenizerAdapter::from_file(tokenizer_path).map_err(|e| e.to_string())?;
        // Raw prompt, no added special tokens (matches dump_logits tokenize).
        tokenizer.encode(prompt, false).map_err(|e| e.to_string())?
    } else if let Some(path) = &args.ids_file {
        parse_ids_file(path)?
    } else {
        unreachable!("prompt/ids-file presence checked above");
    };
    if ids.is_empty() {
        return Err("empty prompt: no tokens to trace".to_string());
    }
    let token_index = args.token_index.unwrap_or(ids.len() - 1);
    if token_index >= ids.len() {
        return Err(format!(
            "--token-index {token_index} out of range (prompt has {} tokens)",
            ids.len()
        ));
    }

    let mut model = load_model(&args, model_path)?;
    eprintln!(
        "rust: arch {} vocab {} ctx {}",
        model.arch(),
        model.n_vocab(),
        model.context_length()
    );

    let sink: TraceSink = Arc::new(Mutex::new(Vec::new()));
    model.set_layer_trace(Some(sink.clone()));

    {
        // Same session API Model::prefill_all uses (`new_session` on the
        // Model's engine); decode one by one for uniform per-token records.
        let mut session = model.new_session();
        for (index, &token) in ids[..=token_index].iter().enumerate() {
            if index == token_index {
                sink.lock().unwrap_or_else(|e| e.into_inner()).clear();
            }
            session
                .decode(token)
                .map_err(|e| format!("decode token {index} ({token}): {e}"))?;
        }
    }

    let records = sink.lock().unwrap_or_else(|e| e.into_inner());
    let n_records = records.len();
    write_infl_v2(Path::new(&out), &records).map_err(|e| format!("cannot write {out}: {e}"))?;
    drop(records);
    let fallbacks = model.cpu_fallback_count();
    if fallbacks > 0 {
        eprintln!("backend: {fallbacks} CPU fallback matvec(s) (see log above)");
    }
    eprintln!("dump_layers: wrote {n_records} records for token index {token_index} -> {out}");
    Ok(())
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args::default();
    let mut it = std::env::args().skip(1).peekable();
    if it.peek().is_none() {
        return Err(format!("missing required arguments\n{USAGE}"));
    }
    while let Some(flag) = it.next() {
        let value = |name: &str,
                     it: &mut std::iter::Peekable<std::iter::Skip<std::env::Args>>|
         -> Result<String, String> {
            it.next().ok_or_else(|| format!("missing value for {name}"))
        };
        match flag.as_str() {
            "--help" | "-h" => return Err(USAGE.to_string()),
            "--model" => args.model = Some(value("--model", &mut it)?),
            "--tokenizer" => args.tokenizer = Some(value("--tokenizer", &mut it)?),
            "--prompt" => args.prompt = Some(value("--prompt", &mut it)?),
            "--ids-file" => args.ids_file = Some(value("--ids-file", &mut it)?),
            "--out" => args.out = Some(value("--out", &mut it)?),
            "--backend" => {
                let v = value("--backend", &mut it)?;
                match v.as_str() {
                    "cpu" | "wgpu" => args.backend = v,
                    other => {
                        return Err(format!(
                            "bad value for --backend: {other:?} (expected cpu or wgpu)"
                        ))
                    }
                }
            }
            "--token-index" => {
                let v = value("--token-index", &mut it)?;
                args.token_index = Some(
                    v.parse::<usize>()
                        .map_err(|e| format!("bad value for --token-index: {v:?}: {e}"))?,
                );
            }
            other => return Err(format!("unknown argument {other}\n{USAGE}")),
        }
    }
    Ok(args)
}

fn parse_ids_file(path: &str) -> Result<Vec<u32>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    text.split_whitespace()
        .map(|piece| {
            piece
                .parse::<u32>()
                .map_err(|e| format!("bad token id {piece}: {e}"))
        })
        .collect()
}
