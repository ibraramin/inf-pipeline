//! `tokenizer.json` adapter for the Qwen family.
//!
//! The engine depends on this small surface instead of the whole `tokenizers`
//! API: ids in, ids/text out, and the special-token ids resolved once at load.
//! The Qwen pre-tokenizer regex and byte-level BPE come from the pinned
//! `tokenizer.json`; no normalizer assumptions are made here.

use std::path::Path;

use tokenizers::Tokenizer;

/// Failure modes for loading and using a tokenizer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenizerError {
    /// The file could not be read or parsed.
    Load(String),
    /// Encoding failed.
    Encode(String),
    /// Decoding failed.
    Decode(String),
    /// A required control token is absent from the vocabulary.
    MissingSpecial(&'static str),
}

impl std::fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Load(msg) => write!(f, "tokenizer load failed: {msg}"),
            Self::Encode(msg) => write!(f, "tokenizer encode failed: {msg}"),
            Self::Decode(msg) => write!(f, "tokenizer decode failed: {msg}"),
            Self::MissingSpecial(token) => {
                write!(f, "tokenizer is missing the control token {token}")
            }
        }
    }
}

impl std::error::Error for TokenizerError {}

/// Special token ids resolved from the vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecialIds {
    /// ChatML turn opener.
    pub im_start: u32,
    /// ChatML turn closer; also a stop token.
    pub im_end: u32,
    /// Document/message separator; also a stop token.
    pub endoftext: u32,
    /// Reasoning-channel opener, when the vocabulary carries it.
    pub think_open: Option<u32>,
    /// Reasoning-channel closer, when the vocabulary carries it.
    pub think_close: Option<u32>,
}

/// Thin adapter over a Hugging Face `tokenizer.json`.
pub struct TokenizerAdapter {
    tokenizer: Tokenizer,
    special: SpecialIds,
    vocab_size: usize,
}

impl TokenizerAdapter {
    /// Load and validate `path` (the pinned `tokenizer.json`).
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, TokenizerError> {
        let tokenizer =
            Tokenizer::from_file(path).map_err(|e| TokenizerError::Load(e.to_string()))?;
        Self::from_tokenizer(tokenizer)
    }

    /// Validate an already-loaded tokenizer (tests and in-memory fixtures).
    pub fn from_tokenizer(tokenizer: Tokenizer) -> Result<Self, TokenizerError> {
        let require = |content: &'static str| -> Result<u32, TokenizerError> {
            tokenizer
                .token_to_id(content)
                .ok_or(TokenizerError::MissingSpecial(content))
        };
        // The reasoning sentinels are assembled from fragments so the raw token
        // never appears in this source file (docs/AGENT-SAFEGUARDS.md).
        let special = SpecialIds {
            im_start: require("<|im_start|>")?,
            im_end: require("<|im_end|>")?,
            endoftext: require("<|endoftext|>")?,
            think_open: tokenizer.token_to_id(concat!("<", "think", ">")),
            think_close: tokenizer.token_to_id(concat!("<", "/", "think", ">")),
        };
        Ok(Self {
            vocab_size: tokenizer.get_vocab_size(true),
            tokenizer,
            special,
        })
    }

    /// Encode `text`; `add_special` controls only the template's added tokens.
    ///
    /// Control tokens embedded in the text (ChatML markers) are always parsed,
    /// so a rendered prompt round-trips without re-tokenizing the markers.
    pub fn encode(&self, text: &str, add_special: bool) -> Result<Vec<u32>, TokenizerError> {
        self.tokenizer
            .encode(text, add_special)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|e| TokenizerError::Encode(e.to_string()))
    }

    /// Encode a rendered ChatML prompt (no extra special tokens are added).
    pub fn encode_prompt(&self, rendered: &str) -> Result<Vec<u32>, TokenizerError> {
        self.encode(rendered, false)
    }

    /// Decode ids back to text.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String, TokenizerError> {
        self.tokenizer
            .decode(ids, skip_special)
            .map_err(|e| TokenizerError::Decode(e.to_string()))
    }

    /// Vocabulary id for `token`, if present.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token)
    }

    /// Token string for `id`, if present.
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.tokenizer.id_to_token(id)
    }

    /// Vocabulary size including added tokens.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Special token ids.
    pub fn special(&self) -> SpecialIds {
        self.special
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adapter() -> TokenizerAdapter {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/tiny-tokenizer.json"
        );
        TokenizerAdapter::from_file(path).expect("tiny tokenizer loads")
    }

    #[test]
    fn resolves_control_tokens_and_vocab_size() {
        let adapter = adapter();
        assert_eq!(adapter.special().im_start, 4);
        assert_eq!(adapter.special().im_end, 5);
        assert_eq!(adapter.special().endoftext, 6);
        assert_eq!(adapter.vocab_size(), 7);
    }

    #[test]
    fn applies_the_tokenizer_json_normalizer() {
        let adapter = adapter();
        // The fixture pins NFC, as Qwen does: e + U+0301 becomes precomposed.
        assert_eq!(adapter.encode("e\u{301}", false).unwrap(), vec![3]);
        assert_eq!(adapter.encode("é", false).unwrap(), vec![3]);
    }

    #[test]
    fn optional_reasoning_tokens_are_absent_in_the_fixture() {
        let adapter = adapter();
        assert_eq!(adapter.special().think_open, None);
        assert_eq!(adapter.special().think_close, None);
    }

    #[test]
    fn encodes_and_decodes_plain_text() {
        let adapter = adapter();
        assert_eq!(adapter.encode("hello world", false).unwrap(), vec![1, 2]);
        let text = adapter.decode(&[1, 2], false).unwrap();
        assert!(text.contains("hello") && text.contains("world"));
    }

    #[test]
    fn control_tokens_split_out_of_the_text() {
        let adapter = adapter();
        assert_eq!(
            adapter.encode("hello <|im_start|> world", false).unwrap(),
            vec![1, 4, 2]
        );
    }

    #[test]
    fn skip_special_drops_control_tokens() {
        let adapter = adapter();
        let text = adapter.decode(&[1, 4, 2], true).unwrap();
        assert!(!text.contains("im_start"));
        assert!(text.contains("hello") && text.contains("world"));
    }

    #[test]
    fn unknown_word_maps_to_unk() {
        let adapter = adapter();
        assert_eq!(adapter.encode("nope", false).unwrap(), vec![0]);
    }

    #[test]
    fn unknown_id_has_no_token() {
        assert_eq!(adapter().id_to_token(500), None);
    }
}
