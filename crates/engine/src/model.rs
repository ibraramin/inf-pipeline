//! Architecture-agnostic model handle.
//!
//! The CLI and the parity dumper need "load this GGUF and run a prompt"
//! without caring which runtime owns it. [`Model`] reads
//! `general.architecture` once and dispatches; everything else (sampling,
//! tokenizer, chat template) stays architecture-neutral upstream.

use std::path::Path;

use crate::arch::qwen3::Qwen3Engine;
use crate::arch::qwen35::Qwen35Engine;
use crate::gguf::Gguf;

/// A loaded model of a supported architecture.
pub enum Model {
    /// Dense Qwen3 (Qwen3-0.6B chat/embedding baseline).
    Qwen3(Box<Qwen3Engine>),
    /// Qwen3.5 hybrid (gated delta net + full attention).
    Qwen35(Box<Qwen35Engine>),
}

/// One conversation on a [`Model`].
pub enum ModelSession<'a> {
    /// Dense Qwen3 session.
    Qwen3(Box<crate::arch::qwen3::Qwen3Session<'a>>),
    /// Qwen3.5 hybrid session.
    Qwen35(Box<crate::arch::qwen35::Qwen35Session<'a>>),
}

impl<'a> ModelSession<'a> {
    /// Feed a prompt and return the final position's logits.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        match self {
            Self::Qwen3(session) => session.prefill(tokens).map_err(|e| e.to_string()),
            Self::Qwen35(session) => session.prefill(tokens).map_err(|e| e.to_string()),
        }
    }

    /// Feed one token at the next position.
    pub fn decode(&mut self, token: u32) -> Result<Vec<f32>, String> {
        match self {
            Self::Qwen3(session) => session.decode(token).map_err(|e| e.to_string()),
            Self::Qwen35(session) => session.decode(token).map_err(|e| e.to_string()),
        }
    }

    /// Next absolute position.
    pub fn pos(&self) -> usize {
        match self {
            Self::Qwen3(session) => session.pos(),
            Self::Qwen35(session) => session.pos(),
        }
    }

    /// Drop the cached state.
    pub fn reset(&mut self) {
        match self {
            Self::Qwen3(session) => session.reset(),
            Self::Qwen35(session) => session.reset(),
        }
    }
}

impl Model {
    /// Memory-map `path` and build the runtime named by `general.architecture`.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        Self::load_with_backend(path, None)
    }

    /// Like [`Self::load`], optionally attaching a compute backend to the
    /// runtime (single-vector matvecs and decode kernels dispatch through it).
    pub fn load_with_backend<P: AsRef<Path>>(
        path: P,
        backend: Option<std::sync::Arc<dyn crate::backend::Backend>>,
    ) -> Result<Self, String> {
        let gguf = Gguf::open(path).map_err(|e| e.to_string())?;
        let arch = gguf
            .meta()
            .metadata_string("general.architecture")
            .unwrap_or("")
            .to_string();
        match arch.as_str() {
            crate::arch::qwen3::ARCHITECTURE => {
                let mut engine = Qwen3Engine::from_gguf(gguf).map_err(|e| e.to_string())?;
                if let Some(backend) = backend {
                    engine = engine.with_backend(backend);
                }
                Ok(Self::Qwen3(Box::new(engine)))
            }
            crate::arch::qwen35::ARCHITECTURE => {
                let mut engine = Qwen35Engine::from_gguf(gguf).map_err(|e| e.to_string())?;
                if let Some(backend) = backend {
                    engine = engine.with_backend(backend);
                }
                Ok(Self::Qwen35(Box::new(engine)))
            }
            other => Err(format!(
                "unsupported architecture {other:?} (supported: {}, {})",
                crate::arch::qwen3::ARCHITECTURE,
                crate::arch::qwen35::ARCHITECTURE
            )),
        }
    }

    /// Install (or clear) the per-layer trace sink on the inner engine.
    ///
    /// Sessions borrow the engine immutably, so set the sink before creating
    /// a session (or before [`Self::prefill_all`], which creates its session
    /// from this same engine instance).
    pub fn set_layer_trace(&mut self, sink: Option<crate::parity::TraceSink>) {
        match self {
            Self::Qwen3(engine) => engine.set_layer_trace(sink),
            Self::Qwen35(engine) => engine.set_layer_trace(sink),
        }
    }

    /// Matvec calls that fell back to CPU while a backend was attached;
    /// also counts qwen3 prefill `matvec_multi` calls.
    pub fn cpu_fallback_count(&self) -> usize {
        match self {
            Self::Qwen3(engine) => engine.cpu_fallback_count(),
            Self::Qwen35(engine) => engine.cpu_fallback_count(),
        }
    }

    /// Architecture name from the GGUF metadata.
    pub fn arch(&self) -> &'static str {
        match self {
            Self::Qwen3(_) => crate::arch::qwen3::ARCHITECTURE,
            Self::Qwen35(_) => crate::arch::qwen35::ARCHITECTURE,
        }
    }

    /// Trained context length.
    pub fn context_length(&self) -> usize {
        match self {
            Self::Qwen3(engine) => engine.config().context_length,
            Self::Qwen35(engine) => engine.config().context_length,
        }
    }

    /// Vocabulary size (embedding rows).
    pub fn n_vocab(&self) -> usize {
        match self {
            Self::Qwen3(engine) => engine.config().n_vocab,
            Self::Qwen35(engine) => engine.config().n_vocab,
        }
    }

    /// Fresh conversation.
    pub fn new_session(&self) -> ModelSession<'_> {
        match self {
            Self::Qwen3(engine) => ModelSession::Qwen3(Box::new(engine.new_session())),
            Self::Qwen35(engine) => ModelSession::Qwen35(Box::new(engine.new_session())),
        }
    }

    /// Run a prompt from position 0 and return the final position's logits.
    pub fn prefill(&self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        self.new_session().prefill(tokens)
    }

    /// Run a prompt and return logits for every position.
    pub fn prefill_all(&self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, String> {
        match self {
            Self::Qwen3(engine) => engine.prefill_all(tokens).map_err(|e| e.to_string()),
            Self::Qwen35(engine) => engine.prefill_all(tokens).map_err(|e| e.to_string()),
        }
    }

    /// Default chat template for this architecture.
    ///
    /// Qwen3.5's template does not inject a default system message, while the
    /// Qwen3 template does; rendering the wrong default changes the prompt.
    pub fn chat_template(&self) -> crate::chat::ChatTemplate {
        match self {
            Self::Qwen3(_) => crate::chat::ChatTemplate::new(),
            Self::Qwen35(_) => crate::chat::ChatTemplate::qwen35(),
        }
    }
}
