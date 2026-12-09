//! Dev binary: dump logits, token ids or a rendered ChatML prompt for the
//! llama.cpp parity gate.
//!
//! Logits mode writes the binary format read by
//! `scripts/parity/compare_logits.py`:
//!
//! ```text
//! "INFL" u32 version=1 u32 n_cases
//! per case: u32 n_pos, u32 n_vocab, f32[n_pos * n_vocab]  (little-endian)
//! ```
//!
//! Tokenize mode writes one line of space-separated ids per input line, using
//! the engine's `tokenizer.json` adapter. Render mode renders the native Qwen3
//! ChatML template, optionally writes the rendered text, and writes the encoded
//! prompt ids (one line) so the oracle can score the identical ids.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::process::ExitCode;

use inf_engine::backend::{Backend, WgpuBackend};
use inf_engine::model::Model;
use inf_engine::parity::argmax;
use inf_engine::TokenizerAdapter;

#[derive(Default)]
struct Args {
    model: Option<String>,
    tokenizer: Option<String>,
    ids: Option<String>,
    ids_file: Option<String>,
    strings_file: Option<String>,
    out: Option<String>,
    tokenize: bool,
    render_chat: bool,
    prompt: Option<String>,
    system: Option<String>,
    thinking: bool,
    backend: String,
    text_out: Option<String>,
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
        let backend = std::sync::Arc::new(
            WgpuBackend::new().map_err(|e| format!("cannot create wgpu backend: {e}"))?,
        );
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
            eprintln!("dump_logits: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    let out = args.out.clone().ok_or("--out is required")?;
    if args.render_chat {
        render_chat(&args, &out)
    } else if args.tokenize {
        tokenize(&args, &out)
    } else {
        dump_logits(&args, &out)
    }
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let value =
            |name: &str, it: &mut std::iter::Skip<std::env::Args>| -> Result<String, String> {
                it.next().ok_or_else(|| format!("missing value for {name}"))
            };
        match flag.as_str() {
            "--model" => args.model = Some(value("--model", &mut it)?),
            "--tokenizer" => args.tokenizer = Some(value("--tokenizer", &mut it)?),
            "--ids" => args.ids = Some(value("--ids", &mut it)?),
            "--ids-file" => args.ids_file = Some(value("--ids-file", &mut it)?),
            "--strings-file" => args.strings_file = Some(value("--strings-file", &mut it)?),
            "--out" => args.out = Some(value("--out", &mut it)?),
            "--prompt" => args.prompt = Some(value("--prompt", &mut it)?),
            "--system" => args.system = Some(value("--system", &mut it)?),
            "--text-out" => args.text_out = Some(value("--text-out", &mut it)?),
            "--tokenize" => args.tokenize = true,
            "--render-chat" => args.render_chat = true,
            "--thinking" => args.thinking = true,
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
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(args)
}

fn read_lines(path: &str) -> Result<Vec<String>, String> {
    let file = File::open(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let mut lines = Vec::new();
    for line in BufReader::new(file).lines() {
        let line = line.map_err(|e| format!("cannot read {path}: {e}"))?;
        let line = line.trim_end_matches('\r');
        if !line.is_empty() {
            lines.push(line.to_string());
        }
    }
    Ok(lines)
}

fn parse_ids(line: &str) -> Result<Vec<u32>, String> {
    line.split(|c: char| c == ',' || c.is_whitespace())
        .filter(|piece| !piece.is_empty())
        .map(|piece| {
            piece
                .parse::<u32>()
                .map_err(|e| format!("bad token id {piece}: {e}"))
        })
        .collect()
}

fn tokenize(args: &Args, out: &str) -> Result<(), String> {
    let tokenizer_path = args
        .tokenizer
        .as_deref()
        .ok_or("--tokenize needs --tokenizer")?;
    let strings_path = args
        .strings_file
        .as_deref()
        .ok_or("--tokenize needs --strings-file")?;
    let tokenizer = TokenizerAdapter::from_file(tokenizer_path).map_err(|e| e.to_string())?;
    let lines = read_lines(strings_path)?;
    let file = File::create(out).map_err(|e| format!("cannot write {out}: {e}"))?;
    let mut writer = BufWriter::new(file);
    for line in &lines {
        let ids = tokenizer.encode(line, false).map_err(|e| e.to_string())?;
        let rendered: Vec<String> = ids.iter().map(u32::to_string).collect();
        writeln!(writer, "{}", rendered.join(" ")).map_err(|e| e.to_string())?;
    }
    writer.flush().map_err(|e| e.to_string())?;
    eprintln!("rust: tokenized {} strings -> {out}", lines.len());
    Ok(())
}

/// Render the native Qwen3 ChatML template and encode it.
///
/// The rendered text is written verbatim (when `--text-out` is set) so the
/// oracle can tokenize exactly the same bytes, and the engine ids are written
/// for the logits comparison.
fn render_chat(args: &Args, out: &str) -> Result<(), String> {
    let tokenizer_path = args
        .tokenizer
        .as_deref()
        .ok_or("--render-chat needs --tokenizer")?;
    let prompt = args
        .prompt
        .as_deref()
        .ok_or("--render-chat needs --prompt")?;
    let tokenizer = TokenizerAdapter::from_file(tokenizer_path).map_err(|e| e.to_string())?;

    // The default system prompt depends on the architecture (Qwen3 injects one,
    // Qwen3.5 does not), so pick the template from the model when one is given.
    let mut template = match args.model.as_deref() {
        Some(path) => load_model(args, path)?.chat_template(),
        None => inf_engine::chat::ChatTemplate::new(),
    }
    .thinking(args.thinking);
    if let Some(system) = &args.system {
        template = template.with_system(Some(system.clone()));
    }
    let rendered = template.render_prompt(prompt);
    if let Some(path) = &args.text_out {
        std::fs::write(path, &rendered).map_err(|e| format!("cannot write {path}: {e}"))?;
    }
    let ids = tokenizer
        .encode_prompt(&rendered)
        .map_err(|e| e.to_string())?;
    let joined: Vec<String> = ids.iter().map(u32::to_string).collect();
    std::fs::write(out, format!("{}\n", joined.join(" ")))
        .map_err(|e| format!("cannot write {out}: {e}"))?;
    eprintln!("rust: rendered chat prompt, {} tokens -> {out}", ids.len());
    Ok(())
}

fn dump_logits(args: &Args, out: &str) -> Result<(), String> {
    let model_path = args.model.as_deref().ok_or("--model is required")?;
    let mut cases: Vec<Vec<u32>> = Vec::new();
    if let Some(raw) = &args.ids {
        cases.push(parse_ids(raw)?);
    }
    if let Some(path) = &args.ids_file {
        for line in read_lines(path)? {
            cases.push(parse_ids(&line)?);
        }
    }
    if cases.is_empty() {
        return Err("no cases: pass --ids or --ids-file".to_string());
    }

    let engine = load_model(args, model_path)?;
    let n_vocab = engine.n_vocab();
    eprintln!(
        "rust: arch {} vocab {n_vocab} ctx {}",
        engine.arch(),
        engine.context_length()
    );

    let file = File::create(out).map_err(|e| format!("cannot write {out}: {e}"))?;
    let mut writer = BufWriter::new(file);
    writer.write_all(b"INFL").map_err(|e| e.to_string())?;
    writer
        .write_all(&1u32.to_le_bytes())
        .map_err(|e| e.to_string())?;
    writer
        .write_all(&(cases.len() as u32).to_le_bytes())
        .map_err(|e| e.to_string())?;

    for (index, ids) in cases.iter().enumerate() {
        let logits = engine.prefill_all(ids).map_err(|e| e.to_string())?;
        let n_pos = logits.len() as u32;
        writer
            .write_all(&n_pos.to_le_bytes())
            .map_err(|e| e.to_string())?;
        writer
            .write_all(&(n_vocab as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        for row in &logits {
            if row.len() != n_vocab {
                return Err(format!(
                    "case {index}: row has {} logits, expected {n_vocab}",
                    row.len()
                ));
            }
            for value in row {
                writer
                    .write_all(&value.to_le_bytes())
                    .map_err(|e| e.to_string())?;
            }
        }
        let last = logits.last().ok_or("empty logits")?;
        eprintln!(
            "rust case {index}: {n_pos} positions, argmax {}",
            argmax(last)
        );
    }
    writer.flush().map_err(|e| e.to_string())?;
    let fallbacks = engine.cpu_fallback_count();
    if fallbacks > 0 {
        eprintln!("backend: {fallbacks} CPU fallback matvec(s) in P4a (see log above)");
    }
    Ok(())
}
