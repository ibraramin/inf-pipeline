//! `inf-server` — OpenAI-compatible CPU server over inf-engine.
//!
//! Manual flag parsing in the CLI's style (no clap). CPU only: `Model::load`
//! with its default backend. Per docs/CONFIG.md, a non-loopback bind without
//! an auth token is refused (exit 2).

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use inf_server::engine::RealEngine;
use inf_server::server::{router, AppState};

struct Args {
    model: PathBuf,
    tokenizer: PathBuf,
    host: String,
    port: u16,
    model_id: String,
    auth_token: Option<String>,
}

fn take_value(args: &[String], index: &mut usize, flag: &str) -> Result<String, String> {
    *index += 1;
    args.get(*index)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut model: Option<PathBuf> = None;
    let mut tokenizer: Option<PathBuf> = None;
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8765;
    let mut model_id: Option<String> = None;
    let mut auth_token: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => model = Some(PathBuf::from(take_value(args, &mut i, "--model")?)),
            "--tokenizer" => {
                tokenizer = Some(PathBuf::from(take_value(args, &mut i, "--tokenizer")?))
            }
            "--host" => host = take_value(args, &mut i, "--host")?,
            "--port" => {
                let raw = take_value(args, &mut i, "--port")?;
                port = raw
                    .parse()
                    .map_err(|e| format!("bad value for --port: {raw:?} ({e})"))?;
            }
            "--model-id" => model_id = Some(take_value(args, &mut i, "--model-id")?),
            "--auth-token" => auth_token = Some(take_value(args, &mut i, "--auth-token")?),
            "-h" | "--help" => {
                println!(
                    "inf-server {} — OpenAI-compatible CPU server\n\
                     \nUSAGE: inf-server --model M --tokenizer T [options]\n\
                     \x20 --host HOST       default 127.0.0.1\n\
                     \x20 --port N         default 8765\n\
                     \x20 --model-id ID    default: model file stem\n\
                     \x20 --auth-token T   bearer token (or env INF_SERVER_AUTH_TOKEN)",
                    env!("CARGO_PKG_VERSION")
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
        i += 1;
    }

    let model = model.ok_or("--model is required".to_string())?;
    let tokenizer = tokenizer.ok_or("--tokenizer is required".to_string())?;
    let model_id = model_id.unwrap_or_else(|| {
        model
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "model".to_string())
    });
    if auth_token.is_none() {
        if let Ok(env_token) = std::env::var("INF_SERVER_AUTH_TOKEN") {
            auth_token = Some(env_token);
        }
    }
    // Normalize BEFORE the loopback guard: an empty/whitespace token from
    // either source must behave as "no token" (panel R1 blocker).
    auth_token = normalize_token(auth_token);

    Ok(Args {
        model,
        tokenizer,
        host,
        port,
        model_id,
        auth_token,
    })
}

/// Trim a bearer token; empty/whitespace-only becomes `None` (no auth).
fn normalize_token(token: Option<String>) -> Option<String> {
    token
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
}

fn is_loopback_host(host: &str) -> bool {
    matches!(host, "127.0.0.1" | "::1" | "localhost")
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let args = match parse(&argv) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("inf-server: {e}");
            return ExitCode::FAILURE;
        }
    };

    if !is_loopback_host(&args.host) && args.auth_token.is_none() {
        eprintln!(
            "inf-server: refusing non-loopback bind {} without an auth token \
             (set --auth-token or INF_SERVER_AUTH_TOKEN)",
            args.host
        );
        return ExitCode::from(2);
    }

    let engine = match RealEngine::load(&args.model, &args.tokenizer, args.model_id.clone()) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("inf-server: {e}");
            return ExitCode::FAILURE;
        }
    };
    let state = AppState::new(Arc::new(engine), args.model_id.clone(), args.auth_token);
    let app = router(state);

    let listener = match tokio::net::TcpListener::bind((args.host.as_str(), args.port)).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("inf-server: cannot bind {}:{}: {e}", args.host, args.port);
            return ExitCode::FAILURE;
        }
    };
    println!(
        "inf-server {} listening on http://{}:{} (model {})",
        env!("CARGO_PKG_VERSION"),
        args.host,
        args.port,
        args.model_id
    );
    match axum::serve(listener, app).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("inf-server: serve failed: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_token_trims_and_drops_empty() {
        assert_eq!(normalize_token(None), None);
        assert_eq!(normalize_token(Some(String::new())), None);
        assert_eq!(normalize_token(Some("   ".into())), None);
        assert_eq!(normalize_token(Some("\t\n".into())), None);
        assert_eq!(
            normalize_token(Some("  secret  ".into())),
            Some("secret".to_string())
        );
    }

    #[test]
    fn loopback_hosts_are_recognized() {
        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("::1"));
        assert!(is_loopback_host("localhost"));
        assert!(!is_loopback_host("0.0.0.0"));
        assert!(!is_loopback_host("192.168.1.10"));
        assert!(!is_loopback_host(""));
    }
}
