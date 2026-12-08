//! Dev binary: dump logits or token ids for the llama.cpp parity gate.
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
//! the engine's `tokenizer.json` adapter.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::process::ExitCode;

use inf_engine::parity::argmax;
use inf_engine::{Qwen3Engine, TokenizerAdapter};

#[derive(Default)]
struct Args {
    model: Option<String>,
    tokenizer: Option<String>,
    ids: Option<String>,
    ids_file: Option<String>,
    strings_file: Option<String>,
    out: Option<String>,
    tokenize: bool,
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
    if args.tokenize {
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
            "--tokenize" => args.tokenize = true,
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

    let engine = Qwen3Engine::load(model_path).map_err(|e| e.to_string())?;
    let config = engine.config();
    eprintln!(
        "rust: {} layers, {} vocab, head_dim {}",
        config.n_layer, config.n_vocab, config.head_dim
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
            .write_all(&(config.n_vocab as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        for row in &logits {
            if row.len() != config.n_vocab {
                return Err(format!(
                    "case {index}: row has {} logits, expected {}",
                    row.len(),
                    config.n_vocab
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
    Ok(())
}
