//! Structure-aware contextual chunking.
//!
//! Deviation from ADR 0004 point 2 (recorded): ADR 0004 calls for
//! LLM-generated 50–100-token contextual prefixes prepended to each chunk.
//! This increment instead uses a deterministic prefix built from the document
//! title and the block's heading path (`contextual_text`). Per the roadmap P6
//! plan, LLM-generated prefixes are a trigger-gated follow-up — funded only if
//! `recall@5 < 0.85` after tuning chunking/retrieval — so no embedding or LLM
//! calls happen here.

use crate::ingest::IngestedDoc;

/// One chunk draft, ready to be embedded and stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkDraft {
    /// Heading path of the source block this chunk came from.
    pub heading_path: String,
    /// Chunk text (at most `ChunkerConfig::max_chars` characters, counting
    /// any overlap prefix carried over from the previous chunk of the block).
    pub text: String,
    /// `text` with the deterministic contextual prefix prepended:
    /// `"{title} > {heading_path}\n{text}"` with empty parts omitted, and
    /// the title deduplicated when the heading path already starts with it.
    pub contextual_text: String,
}

/// Chunking budgets, in characters.
///
/// These approximate ADR 0004's 256–512 tokens with 10–15% overlap at
/// roughly 4 characters per token for English text. Character budgets are a
/// dependency-free approximation; token-accurate chunking would need the
/// engine tokenizer and is out of scope for this library increment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkerConfig {
    /// Maximum characters per chunk.
    pub max_chars: usize,
    /// Characters of tail overlap carried from the previous chunk.
    pub overlap_chars: usize,
}

impl Default for ChunkerConfig {
    fn default() -> Self {
        Self {
            max_chars: 1400,
            overlap_chars: 180,
        }
    }
}

/// Build the deterministic contextual prefix for a chunk.
///
/// Normally `"{title} > {heading_path}\n{text}"` with empty parts omitted.
/// When the heading path already begins with the title (the common case:
/// the title is the first H1 and heading paths descend from it), the title
/// is not repeated: `"{heading_path}\n{text}"`.
fn contextual_text(title: &str, heading_path: &str, text: &str) -> String {
    let prefix = if heading_path.is_empty() {
        title.to_string()
    } else if title.is_empty()
        || heading_path == title
        || heading_path.starts_with(&format!("{title} > "))
    {
        heading_path.to_string()
    } else {
        format!("{title} > {heading_path}")
    };
    if prefix.is_empty() {
        text.to_string()
    } else {
        format!("{prefix}\n{text}")
    }
}

/// Tail of `prev` to overlap into the next chunk: the last `overlap_chars`
/// characters cut at a word boundary (the partial first word is dropped).
/// Returns an empty string when there is no usable word boundary.
fn overlap_tail(prev: &str, overlap_chars: usize) -> String {
    if overlap_chars == 0 || prev.is_empty() {
        return String::new();
    }
    let chars: Vec<char> = prev.chars().collect();
    let start = chars.len().saturating_sub(overlap_chars);
    let tail = &chars[start..];
    match tail.iter().position(|c| c.is_whitespace()) {
        Some(idx) => tail[idx..]
            .iter()
            .collect::<String>()
            .trim_start()
            .to_string(),
        None => String::new(),
    }
}

/// Split `doc` into chunk drafts, one block at a time.
///
/// Each block is split to at most `max_chars` characters, preferring the
/// last `"\n\n"` boundary, then the last `". "`, then the last `'\n'` or
/// `' '` (whichever occurs later) before the limit; a hard split happens
/// only when no boundary exists. Consecutive
/// chunks from the same block overlap by the word-aligned tail of the
/// previous chunk. Empty blocks/chunks are skipped, so an empty document
/// yields zero chunks.
pub fn chunk_doc(doc: &IngestedDoc, config: &ChunkerConfig) -> Vec<ChunkDraft> {
    let mut chunks = Vec::new();
    if config.max_chars == 0 {
        return chunks;
    }
    for block in &doc.blocks {
        if block.text.trim().is_empty() {
            continue;
        }
        let chars: Vec<char> = block.text.chars().collect();
        let mut pos = 0usize;
        let mut prev_text: Option<String> = None;
        while pos < chars.len() {
            // Skip boundary whitespace left by the previous cut.
            while pos < chars.len() && chars[pos].is_whitespace() {
                pos += 1;
            }
            if pos >= chars.len() {
                break;
            }
            let prefix = prev_text
                .as_deref()
                .map(|prev| overlap_tail(prev, config.overlap_chars))
                .unwrap_or_default();
            // Reserve one character for the separator between prefix and the
            // new segment. If the overlap alone would consume the whole
            // budget, drop it rather than stalling.
            let budget = if prefix.is_empty() {
                config.max_chars
            } else {
                config.max_chars.saturating_sub(prefix.chars().count() + 1)
            };
            let (prefix, budget) = if budget == 0 {
                (String::new(), config.max_chars)
            } else {
                (prefix, budget)
            };
            let remaining = chars.len() - pos;
            let cut = if remaining <= budget {
                chars.len()
            } else {
                choose_cut(&chars, pos, budget)
            };
            let segment: String = chars[pos..cut].iter().collect();
            let text = if prefix.is_empty() {
                segment
            } else {
                format!("{prefix} {segment}")
            };
            if text.trim().is_empty() {
                break;
            }
            let text = text.trim().to_string();
            debug_assert!(text.chars().count() <= config.max_chars);
            let contextual = contextual_text(&doc.title, &block.heading_path, &text);
            chunks.push(ChunkDraft {
                heading_path: block.heading_path.clone(),
                text: text.clone(),
                contextual_text: contextual,
            });
            prev_text = Some(text);
            pos = cut;
        }
    }
    chunks
}

/// Choose the end index (exclusive) of the next segment starting at `pos`,
/// at most `budget` characters long, preferring boundaries in the order
/// `"\n\n"`, `". "`, then the last `'\n'` or `' '` before the limit
/// (whichever occurs later). Falls back to a hard cut at `pos + budget`.
fn choose_cut(chars: &[char], pos: usize, budget: usize) -> usize {
    let limit = pos + budget;
    // Last "\n\n" starting before the limit.
    let mut i = pos;
    let mut last_para: Option<usize> = None;
    while i + 1 < limit && i + 1 < chars.len() {
        if chars[i] == '\n' && chars[i + 1] == '\n' {
            last_para = Some(i);
        }
        i += 1;
    }
    if let Some(idx) = last_para.filter(|&idx| idx > pos) {
        return idx;
    }
    // Last ". " before the limit; the chunk keeps the period.
    let mut last_sentence: Option<usize> = None;
    let mut i = pos;
    while i + 1 < limit && i + 1 < chars.len() {
        if chars[i] == '.' && chars[i + 1] == ' ' {
            last_sentence = Some(i + 1);
        }
        i += 1;
    }
    if let Some(cut) = last_sentence.filter(|&cut| cut > pos) {
        return cut;
    }
    // Last '\n' or ' ' before the limit, whichever occurs later.
    let mut i = limit.min(chars.len());
    while i > pos {
        i -= 1;
        if chars[i] == '\n' || chars[i] == ' ' {
            if i > pos {
                return i;
            }
            break;
        }
    }
    // No usable boundary: hard split.
    limit.min(chars.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::{Block, IngestedDoc, SourceFormat};

    fn doc(title: &str, blocks: Vec<Block>) -> IngestedDoc {
        IngestedDoc {
            title: title.to_string(),
            format: SourceFormat::Text,
            blocks,
            source_sha256: String::new(),
        }
    }

    fn block(path: &str, text: &str) -> Block {
        Block {
            heading_path: path.to_string(),
            text: text.to_string(),
        }
    }

    #[test]
    fn defaults_match_spec() {
        let cfg = ChunkerConfig::default();
        assert_eq!(cfg.max_chars, 1400);
        assert_eq!(cfg.overlap_chars, 180);
    }

    #[test]
    fn empty_doc_yields_zero_chunks() {
        let cfg = ChunkerConfig::default();
        assert!(chunk_doc(&doc("T", vec![]), &cfg).is_empty());
        assert!(chunk_doc(&doc("T", vec![block("", "   \n  ")]), &cfg).is_empty());
    }

    #[test]
    fn max_chars_bound_and_sentence_boundary_preference() {
        // Two sentences; a hard split at 25 chars would land mid-word, the
        // boundary-aware split must end the first chunk at the sentence end.
        let text = "Alpha beta gamma. Delta epsilon zeta eta theta.";
        let cfg = ChunkerConfig {
            max_chars: 25,
            overlap_chars: 0,
        };
        let chunks = chunk_doc(&doc("T", vec![block("", text)]), &cfg);
        assert!(chunks.len() >= 2, "{chunks:?}");
        assert!(
            chunks.iter().all(|c| c.text.chars().count() <= 25),
            "{chunks:?}"
        );
        assert_eq!(chunks[0].text, "Alpha beta gamma.");
    }

    #[test]
    fn overlap_substrings_present_in_next_chunk() {
        let words: Vec<String> = (0..40).map(|i| format!("w{i:02}")).collect();
        let text = words.join(" ");
        let cfg = ChunkerConfig {
            max_chars: 60,
            overlap_chars: 20,
        };
        let chunks = chunk_doc(&doc("", vec![block("H", &text)]), &cfg);
        assert!(chunks.len() >= 2, "{chunks:?}");
        assert!(
            chunks.iter().all(|c| c.text.chars().count() <= 60),
            "{chunks:?}"
        );
        // The second chunk must start with a word-aligned tail of the first.
        let first_words: Vec<&str> = chunks[0].text.split_whitespace().collect();
        let second_words: Vec<&str> = chunks[1].text.split_whitespace().collect();
        assert!(second_words.len() >= 2);
        let shared = second_words[0];
        assert!(
            first_words.contains(&shared),
            "overlap word {shared} not in first chunk {:?}",
            chunks[0].text
        );
        // And it is a tail: the shared word appears in the last few words.
        let tail_start = first_words.len().saturating_sub(6);
        assert!(first_words[tail_start..].contains(&shared));
    }

    #[test]
    fn contextual_text_format_with_empty_parts_omitted() {
        let cfg = ChunkerConfig::default();
        let chunks = chunk_doc(&doc("Guide", vec![block("Install", "Run it.")]), &cfg);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].text, "Run it.");
        assert_eq!(chunks[0].contextual_text, "Guide > Install\nRun it.");

        let chunks = chunk_doc(&doc("", vec![block("Install", "Run it.")]), &cfg);
        assert_eq!(chunks[0].contextual_text, "Install\nRun it.");

        let chunks = chunk_doc(&doc("Guide", vec![block("", "Run it.")]), &cfg);
        assert_eq!(chunks[0].contextual_text, "Guide\nRun it.");

        let chunks = chunk_doc(&doc("", vec![block("", "Run it.")]), &cfg);
        assert_eq!(chunks[0].contextual_text, "Run it.");

        // Title dedupe: heading_path already starts with (or equals) the
        // title, so the title is not repeated.
        let chunks = chunk_doc(&doc("Guide", vec![block("Guide", "Run it.")]), &cfg);
        assert_eq!(chunks[0].contextual_text, "Guide\nRun it.");
        let chunks = chunk_doc(
            &doc("Guide", vec![block("Guide > Install", "Run it.")]),
            &cfg,
        );
        assert_eq!(chunks[0].contextual_text, "Guide > Install\nRun it.");
        // A heading path that merely shares a prefix string (no " > "
        // boundary) is not deduped.
        let chunks = chunk_doc(&doc("Guide", vec![block("Guidelines", "Run it.")]), &cfg);
        assert_eq!(chunks[0].contextual_text, "Guide > Guidelines\nRun it.");
    }

    #[test]
    fn newline_boundary_preferred_over_mid_word_space() {
        // TXT-style block with long lines: within a 25-char window the last
        // boundary is the '\n' at index 21 (' ' at 10 is earlier, the next
        // ' ' is past the limit). The split must land on the newline, not
        // mid-word and not at the earlier space.
        let text = "aaaaaaaaaa bbbbbbbbbb\ncccccccccc dddddddddd eeeeeeeeee";
        let cfg = ChunkerConfig {
            max_chars: 25,
            overlap_chars: 0,
        };
        let chunks = chunk_doc(&doc("", vec![block("", text)]), &cfg);
        assert!(chunks.len() >= 2, "{chunks:?}");
        assert_eq!(chunks[0].text, "aaaaaaaaaa bbbbbbbbbb");
        assert!(
            chunks.iter().all(|c| c.text.chars().count() <= 25),
            "{chunks:?}"
        );
    }

    #[test]
    fn paragraph_boundary_preferred_and_hard_split_fallback() {
        let cfg = ChunkerConfig {
            max_chars: 20,
            overlap_chars: 0,
        };
        let chunks = chunk_doc(
            &doc(
                "",
                vec![block(
                    "",
                    "Short para.\n\nThis is a much longer second paragraph here.",
                )],
            ),
            &cfg,
        );
        assert_eq!(chunks[0].text, "Short para.");

        // No boundaries at all: hard split still makes progress at the limit.
        let long = "x".repeat(55);
        let chunks = chunk_doc(&doc("", vec![block("", &long)]), &cfg);
        assert_eq!(chunks.len(), 3);
        assert!(chunks.iter().all(|c| c.text.chars().count() <= 20));
        assert_eq!(chunks.iter().map(|c| c.text.len()).sum::<usize>(), 55);
    }
}
