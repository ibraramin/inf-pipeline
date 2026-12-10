//! Structure-aware ingestion for Markdown, plain text, and HTML.
//!
//! Parsing produces a flat list of [`Block`]s, each tagged with the heading
//! path in effect where it appears, plus a document title and the SHA-256 of
//! the raw source bytes. PDF and DOCX are deferred (see crate docs).

use std::fmt;
use std::path::Path;

use pulldown_cmark::{Event, HeadingLevel, Parser, Tag, TagEnd};
use sha2::{Digest, Sha256};

/// Source document format, inferred from a file extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceFormat {
    /// Markdown (`.md` / `.markdown`).
    Markdown,
    /// Plain text (`.txt`).
    Text,
    /// HTML (`.html` / `.htm`).
    Html,
}

impl SourceFormat {
    /// Format for a file extension such as `md`, `.markdown`, or `HTML`.
    ///
    /// A leading `.` is optional and matching is case-insensitive. Returns
    /// `None` for unsupported extensions.
    pub fn from_extension(ext: &str) -> Option<Self> {
        match ext
            .trim()
            .trim_start_matches('.')
            .to_ascii_lowercase()
            .as_str()
        {
            "md" | "markdown" => Some(Self::Markdown),
            "txt" => Some(Self::Text),
            "html" | "htm" => Some(Self::Html),
            _ => None,
        }
    }

    /// Short format label stored in the documents table (`md`/`txt`/`html`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Markdown => "md",
            Self::Text => "txt",
            Self::Html => "html",
        }
    }
}

/// One structural block of a document (a paragraph, list item, or code
/// block). Headings are structure only in every format: they set
/// `heading_path`, they are not blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    /// Heading ancestry of this block, joined with `" > "` (empty when the
    /// block precedes any heading, and always empty for plain text).
    pub heading_path: String,
    /// Block text, with per-format whitespace rules verified against the
    /// parsers below: Markdown non-code blocks have whitespace collapsed to
    /// single spaces (soft/hard breaks become spaces) while code blocks
    /// retain their internal line structure; plain-text paragraphs preserve
    /// their internal line breaks (only trimmed at the ends); HTML blocks
    /// have whitespace collapsed to single spaces.
    pub text: String,
}

/// A fully ingested document, ready for chunking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IngestedDoc {
    /// First H1 (Markdown), `<title>` (HTML), falling back to the first
    /// heading; empty when the document has no heading/title.
    pub title: String,
    /// Detected source format.
    pub format: SourceFormat,
    /// Structural blocks in document order.
    pub blocks: Vec<Block>,
    /// Hex-encoded SHA-256 of the raw source bytes.
    pub source_sha256: String,
}

/// Failure modes for ingestion from a path.
#[derive(Debug)]
pub enum IngestError {
    /// The file extension is missing or unsupported.
    UnsupportedExtension(String),
    /// The file could not be read.
    Io(std::io::Error),
    /// The file contents are not valid UTF-8.
    InvalidUtf8(std::string::FromUtf8Error),
}

impl fmt::Display for IngestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedExtension(ext) => {
                write!(f, "unsupported source extension: {ext:?}")
            }
            Self::Io(e) => write!(f, "io: {e}"),
            Self::InvalidUtf8(e) => write!(f, "invalid utf-8 source: {e}"),
        }
    }
}

impl std::error::Error for IngestError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::InvalidUtf8(e) => Some(e),
            Self::UnsupportedExtension(_) => None,
        }
    }
}

impl From<std::io::Error> for IngestError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<std::string::FromUtf8Error> for IngestError {
    fn from(e: std::string::FromUtf8Error) -> Self {
        Self::InvalidUtf8(e)
    }
}

/// SHA-256 of `bytes` as lowercase hex.
fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest.iter() {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// Collapse every run of whitespace to a single space and trim the ends.
fn collapse_ws(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Level-keyed heading stack: `(level, text)` pairs in ascending level
/// order. Keying by level (rather than position) handles skipped levels
/// (`# G` then `### A`) and sibling headings at the same level correctly.
type HeadingStack = Vec<(u8, String)>;

/// Set the heading at `level`: pop every entry at `level` or deeper, then
/// push `text` unless it is empty. An empty heading therefore still pops
/// its level (documented semantics: `# A` followed by `# ` leaves the
/// following paragraph with an empty heading path).
fn set_heading(stack: &mut HeadingStack, level: u8, text: String) {
    while matches!(stack.last(), Some((top, _)) if *top >= level) {
        stack.pop();
    }
    if !text.is_empty() {
        stack.push((level, text));
    }
}

/// Join a heading stack into a `" > "`-separated path.
fn heading_path_of(stack: &HeadingStack) -> String {
    stack
        .iter()
        .map(|(_, text)| text.as_str())
        .collect::<Vec<_>>()
        .join(" > ")
}

/// Ingest a document from an in-memory string.
///
/// The `source_sha256` is computed over the string's raw bytes exactly as
/// given (no normalization), so it matches the hash of the bytes on disk for
/// the same content.
pub fn ingest_str(format: SourceFormat, source: &str) -> IngestedDoc {
    let source_sha256 = sha256_hex(source.as_bytes());
    let (title, blocks) = match format {
        SourceFormat::Markdown => ingest_markdown(source),
        SourceFormat::Text => (String::new(), ingest_text(source)),
        SourceFormat::Html => ingest_html(source),
    };
    IngestedDoc {
        title,
        format,
        blocks,
        source_sha256,
    }
}

/// Ingest a document from `path`, inferring the format from its extension.
pub fn ingest_path(path: &Path) -> Result<IngestedDoc, IngestError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_string();
    let format = SourceFormat::from_extension(&ext)
        .ok_or_else(|| IngestError::UnsupportedExtension(ext.clone()))?;
    let bytes = std::fs::read(path)?;
    let text = String::from_utf8(bytes)?;
    Ok(ingest_str(format, &text))
}

/// Markdown via pulldown-cmark events. Returns `(title, blocks)`.
///
/// Headings maintain a stack that becomes each block's `heading_path`;
/// headings themselves are structure, not blocks. Paragraph, list-item, and
/// code-block text become blocks; soft/hard breaks become spaces.
// The flush macro assigns `block_open = false` at points where the next
// assignment overwrites it before a read; that is intentional state reset.
#[allow(unused_assignments)]
fn ingest_markdown(source: &str) -> (String, Vec<Block>) {
    let mut blocks: Vec<Block> = Vec::new();
    let mut heading_stack: HeadingStack = Vec::new();
    let mut heading_path = String::new();

    let mut first_h1: Option<String> = None;
    let mut first_heading: Option<String> = None;

    // Current heading capture: (level, buffer).
    let mut heading: Option<(u8, String)> = None;
    // Current block capture. Code blocks keep raw text; others collapse.
    let mut buffer = String::new();
    let mut buffer_path = String::new();
    let mut in_code = false;
    let mut block_open = false;

    macro_rules! flush_block {
        () => {
            if block_open {
                let text = if in_code {
                    buffer.trim_end().to_string()
                } else {
                    collapse_ws(&buffer)
                };
                if !text.trim().is_empty() {
                    blocks.push(Block {
                        heading_path: buffer_path.clone(),
                        text,
                    });
                }
                buffer.clear();
                block_open = false;
            }
        };
    }

    for event in Parser::new(source) {
        match event {
            Event::Start(Tag::Heading { level, .. }) => {
                flush_block!();
                heading = Some((heading_level(level), String::new()));
            }
            Event::End(TagEnd::Heading(level)) => {
                if let Some((_, buf)) = heading.take() {
                    let text = collapse_ws(&buf);
                    if !text.is_empty() {
                        if first_heading.is_none() {
                            first_heading = Some(text.clone());
                        }
                        if level == HeadingLevel::H1 && first_h1.is_none() {
                            first_h1 = Some(text.clone());
                        }
                    }
                    // Even an empty heading pops its level (see set_heading).
                    set_heading(&mut heading_stack, heading_level(level), text);
                    heading_path = heading_path_of(&heading_stack);
                }
            }
            Event::Start(
                Tag::Paragraph
                | Tag::Item
                | Tag::BlockQuote(_)
                | Tag::Table(_)
                | Tag::TableHead
                | Tag::TableRow
                | Tag::TableCell,
            ) => {
                flush_block!();
                buffer_path = heading_path.clone();
                block_open = true;
            }
            Event::End(
                TagEnd::Paragraph
                | TagEnd::Item
                | TagEnd::BlockQuote(_)
                | TagEnd::Table
                | TagEnd::TableHead
                | TagEnd::TableRow
                | TagEnd::TableCell,
            ) => {
                flush_block!();
            }
            Event::Start(Tag::CodeBlock(_)) => {
                flush_block!();
                buffer_path = heading_path.clone();
                block_open = true;
                in_code = true;
            }
            Event::End(TagEnd::CodeBlock) => {
                flush_block!();
                in_code = false;
            }
            Event::Text(text) => {
                if let Some((_, buf)) = heading.as_mut() {
                    buf.push_str(&text);
                } else if block_open {
                    buffer.push_str(&text);
                }
            }
            Event::Code(text) => {
                if let Some((_, buf)) = heading.as_mut() {
                    buf.push_str(&text);
                } else if block_open {
                    buffer.push_str(&text);
                }
            }
            Event::SoftBreak | Event::HardBreak => {
                if heading.is_some() {
                    if let Some((_, buf)) = heading.as_mut() {
                        buf.push(' ');
                    }
                } else if block_open && !in_code {
                    buffer.push(' ');
                }
            }
            Event::Rule => {
                flush_block!();
            }
            _ => {}
        }
    }
    flush_block!();

    (first_h1.or(first_heading).unwrap_or_default(), blocks)
}

fn heading_level(level: HeadingLevel) -> u8 {
    match level {
        HeadingLevel::H1 => 1,
        HeadingLevel::H2 => 2,
        HeadingLevel::H3 => 3,
        HeadingLevel::H4 => 4,
        HeadingLevel::H5 => 5,
        HeadingLevel::H6 => 6,
    }
}

/// Plain text: paragraphs split on blank lines, no heading path, no title.
fn ingest_text(source: &str) -> Vec<Block> {
    let mut blocks = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    let flush = |current: &mut Vec<&str>, blocks: &mut Vec<Block>| {
        if !current.is_empty() {
            let text = current.join("\n").trim().to_string();
            if !text.is_empty() {
                blocks.push(Block {
                    heading_path: String::new(),
                    text,
                });
            }
            current.clear();
        }
    };
    for line in source.lines() {
        if line.trim().is_empty() {
            flush(&mut current, &mut blocks);
        } else {
            current.push(line);
        }
    }
    flush(&mut current, &mut blocks);
    blocks
}

/// Hand-rolled HTML extractor. Returns `(title, blocks)`.
///
/// `<script>`/`<style>` contents are raw text and dropped (scanned
/// literally, case-insensitively, for the matching end tag); tags
/// `h1`–`h6` are structure only (like Markdown headings): they set the
/// heading path and emit no block, so a heading-only document yields zero
/// blocks. An unclosed heading/title capture is implicitly closed when a
/// block-boundary tag arrives, and flushed at EOF. `p`/`div`/`li`/`tr`/
/// `br` are block boundaries; entities are decoded and whitespace
/// collapsed. Title comes from `<title>`, else the first `h1`, else the
/// first heading (captured from the heading text seen while setting the
/// heading stack).
// The close macros assign `in_title = false` at points (EOF flush) where
// it is never read afterwards; that reset is intentional.
#[allow(unused_assignments)]
fn ingest_html(source: &str) -> (String, Vec<Block>) {
    let mut blocks: Vec<Block> = Vec::new();
    let mut heading_stack: HeadingStack = Vec::new();
    let mut first_h1: Option<String> = None;
    let mut first_heading: Option<String> = None;
    let mut title_text: Option<String> = None;

    let mut buffer = String::new();
    let mut heading: Option<(u8, String)> = None;
    let mut in_title = false;
    let mut title_buf = String::new();

    // Close a title capture, recording it (first non-empty title wins).
    macro_rules! close_title {
        () => {
            if in_title {
                let text = collapse_ws(&title_buf);
                title_buf.clear();
                in_title = false;
                if title_text.is_none() && !text.is_empty() {
                    title_text = Some(text);
                }
            }
        };
    }

    // Close a heading capture: record first-heading fallbacks and set the
    // heading stack. Uses the level stored at capture start.
    macro_rules! close_heading {
        () => {
            if let Some((level, buf)) = heading.take() {
                let text = collapse_ws(&buf);
                if !text.is_empty() {
                    if first_heading.is_none() {
                        first_heading = Some(text.clone());
                    }
                    if level == 1 && first_h1.is_none() {
                        first_h1 = Some(text.clone());
                    }
                }
                // Structure-only: no heading Block is emitted. An empty
                // heading still pops its level.
                set_heading(&mut heading_stack, level, text);
            }
        };
    }

    macro_rules! flush_block {
        () => {
            let text = collapse_ws(&buffer);
            buffer.clear();
            if !text.is_empty() {
                blocks.push(Block {
                    heading_path: heading_path_of(&heading_stack),
                    text,
                });
            }
        };
    }

    let bytes = source.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        // '<' opens a tag only when followed by an ASCII letter, '/', '!',
        // or '?'; otherwise it is literal text (e.g. "if a < b").
        if bytes[i] == b'<' && is_tag_start(source, i) {
            // Comments: skip to "-->".
            if source[i..].starts_with("<!--") {
                match source[i + 4..].find("-->") {
                    Some(end) => {
                        i += 4 + end + 3;
                        continue;
                    }
                    None => break,
                }
            }
            // Respect single/double quotes: a '>' inside an attribute value
            // (e.g. <a title="x>y">) does not end the tag.
            let Some(gt) = find_tag_end(source, i) else {
                break;
            };
            let raw_tag = &source[i + 1..i + gt];
            let (closing, name) = parse_tag(raw_tag);
            i += gt + 1;

            // Implicitly close an unclosed heading/title capture when a
            // block-boundary tag token arrives, so following body text is
            // not swallowed into the heading/title buffer. (For a closing
            // heading tag this simply closes it here; the arm below then
            // finds nothing left to close.) `br` is excluded: it is valid
            // phrasing content inside headings/titles (handled below).
            let is_block_boundary = matches!(
                name.as_str(),
                "p" | "div"
                    | "li"
                    | "tr"
                    | "ul"
                    | "ol"
                    | "table"
                    | "thead"
                    | "tbody"
                    | "section"
                    | "article"
                    | "header"
                    | "footer"
                    | "blockquote"
                    | "pre"
                    | "td"
                    | "th"
                    | "h1"
                    | "h2"
                    | "h3"
                    | "h4"
                    | "h5"
                    | "h6"
            );
            if is_block_boundary {
                close_title!();
                close_heading!();
            }

            match name.as_str() {
                "script" | "style" => {
                    if !closing {
                        // Raw text: drop everything up to the matching
                        // end tag instead of tag-scanning inside. An
                        // unclosed script/style drops the rest (accepted).
                        i = find_raw_text_end(source, i, &name).unwrap_or(source.len());
                    }
                }
                "title" => {
                    if closing {
                        close_title!();
                    } else {
                        in_title = true;
                    }
                }
                "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                    let level: u8 = name[1..].parse().unwrap_or(1);
                    if closing {
                        close_heading!();
                    } else {
                        flush_block!();
                        heading = Some((level, String::new()));
                    }
                }
                "p" | "div" | "li" | "tr" | "br" | "ul" | "ol" | "table" | "thead" | "tbody"
                | "section" | "article" | "header" | "footer" | "blockquote" | "pre" | "td"
                | "th" => {
                    // Block boundary on both open and close (`br` is void,
                    // so it only ever appears as an open tag). While a
                    // heading/title capture is active, `br` is phrasing
                    // content: absorb it as whitespace in the capture
                    // instead of flushing (paragraph splitting above is
                    // unchanged when not capturing).
                    if name == "br" && in_title {
                        title_buf.push(' ');
                    } else if name == "br" {
                        if let Some((_, buf)) = heading.as_mut() {
                            buf.push(' ');
                        } else {
                            flush_block!();
                        }
                    } else if heading.is_none() {
                        flush_block!();
                    }
                }
                _ => {}
            }
            continue;
        }

        // Text run up to the next tag-starting '<' (a literal '<' that does
        // not start a tag is included in the run).
        let next = find_next_tag_start(source, i);
        let raw_text = &source[i..next];
        i = next;
        let decoded = decode_entities(raw_text);
        if in_title {
            title_buf.push_str(&decoded);
        } else if let Some((_, buf)) = heading.as_mut() {
            buf.push_str(&decoded);
        } else {
            buffer.push_str(&decoded);
        }
    }
    // Flush any capture still open at EOF (unclosed heading/title).
    close_title!();
    close_heading!();
    flush_block!();

    let title = title_text
        .filter(|t| !t.is_empty())
        .or(first_h1)
        .or(first_heading)
        .unwrap_or_default();
    (title, blocks)
}

/// True when the `<` at byte `i` opens a tag: the next character is an
/// ASCII letter, `/`, `!`, or `?`.
fn is_tag_start(source: &str, i: usize) -> bool {
    matches!(
        source[i + 1..].chars().next(),
        Some(c) if c.is_ascii_alphabetic() || c == '/' || c == '!' || c == '?'
    )
}

/// Index of the next tag-starting `<` at or after byte `from`, or
/// `source.len()` when there is none.
fn find_next_tag_start(source: &str, from: usize) -> usize {
    let bytes = source.as_bytes();
    let mut j = from;
    while j < bytes.len() {
        if bytes[j] == b'<' && is_tag_start(source, j) {
            return j;
        }
        j += 1;
    }
    bytes.len()
}

/// Index of the `</name` end tag opening a raw-text element (`script`/
/// `style`), searched case-insensitively from byte `from`. The character
/// after the tag name must be whitespace, `/`, `>`, or EOF (so
/// `</scripture>` does not end a script). `None` when unclosed.
fn find_raw_text_end(source: &str, from: usize, name: &str) -> Option<usize> {
    let needle = format!("</{name}");
    let haystack = source.as_bytes();
    let needle_bytes = needle.as_bytes();
    if from > haystack.len() || needle_bytes.len() > haystack.len() - from {
        return None;
    }
    let mut pos = from;
    while pos + needle_bytes.len() <= haystack.len() {
        let window = &haystack[pos..pos + needle_bytes.len()];
        if window.eq_ignore_ascii_case(needle_bytes) {
            let after = haystack.get(pos + needle_bytes.len());
            let delimited = matches!(
                after,
                None | Some(b'>' | b'/' | b'\t' | b'\n' | b'\x0C' | b'\r' | b' ')
            );
            if delimited {
                return Some(pos);
            }
        }
        pos += 1;
    }
    None
}

/// Relative index of the `>` ending the tag that starts at byte `lt`,
/// skipping `>` inside quoted attribute values.
///
/// Quote mode is entered only when a quote appears as an attribute value
/// start — i.e. after `=` (allowing whitespace) outside any quote. A
/// quote elsewhere (e.g. the apostrophe in `class=don't`, an unquoted
/// value, or after a closing quote) is a literal character.
fn find_tag_end(source: &str, lt: usize) -> Option<usize> {
    let bytes = source.as_bytes();
    let mut quote: Option<u8> = None;
    // After '=' (and only whitespace since), awaiting a value.
    let mut expect_value = false;
    // Consuming an unquoted attribute value.
    let mut in_unquoted = false;
    let mut j = lt + 1;
    while j < bytes.len() {
        let byte = bytes[j];
        match quote {
            Some(q) if byte == q => quote = None,
            Some(_) => {}
            None if byte == b'>' => return Some(j - lt),
            None if expect_value && byte.is_ascii_whitespace() => {}
            None if expect_value && (byte == b'"' || byte == b'\'') => {
                quote = Some(byte);
                expect_value = false;
            }
            None if expect_value => {
                // First character of an unquoted value: literal.
                expect_value = false;
                in_unquoted = true;
            }
            None if in_unquoted && byte.is_ascii_whitespace() => {
                in_unquoted = false;
            }
            None if in_unquoted => {
                // Literal, including quotes and '=' inside the value.
            }
            None if byte == b'=' => expect_value = true,
            None => {}
        }
        j += 1;
    }
    None
}

/// Parse the inside of `<...>` into `(is_closing, lowercase_tag_name)`.
fn parse_tag(raw: &str) -> (bool, String) {
    let raw = raw.trim();
    let (closing, rest) = match raw.strip_prefix('/') {
        Some(r) => (true, r.trim_start()),
        None => (false, raw),
    };
    let name: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric())
        .collect::<String>()
        .to_ascii_lowercase();
    (closing, name)
}

/// Decode HTML entities: the named set `amp lt gt quot apos nbsp` plus
/// numeric decimal (`&#NN;`) and hex (`&#xHH;`) references.
///
/// Rules: a valid reference (terminating `;` within a small bounded window)
/// is decoded. Codepoint 0, surrogates, and values above `0x10FFFF` decode
/// to U+FFFD. An invalid or unknown reference emits `&` literally and
/// scanning continues *after that `&`* (so `"&&amp;"` decodes to `"&&"` and
/// `"&foo;"` stays `"&foo;"`).
fn decode_entities(text: &str) -> String {
    if !text.contains('&') {
        return text.to_string();
    }
    // Longest valid reference is like "&#x10FFFF;" (10 chars); 12 leaves
    // headroom while keeping the search window bounded.
    const MAX_ENTITY_CHARS: usize = 12;
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        // Bound the ';' search to the first MAX_ENTITY_CHARS bytes after
        // '&' (plus the ';' itself): never scan the whole remainder, so a
        // run like "&".repeat(50_000) stays linear instead of quadratic.
        // Searching bytes avoids slicing `after` mid-char at the window
        // edge; ';' is ASCII so a hit is always a char boundary.
        let window = (MAX_ENTITY_CHARS + 1).min(after.len());
        let semi = after.as_bytes()[..window]
            .iter()
            .position(|&b| b == b';')
            .filter(|semi| *semi <= MAX_ENTITY_CHARS);
        let decoded = semi.and_then(|semi| decode_entity(&after[..semi]).map(|ch| (ch, semi)));
        match decoded {
            Some((ch, semi)) => {
                out.push(ch);
                rest = &after[semi + 1..];
            }
            None => {
                // Invalid/unknown/unbounded: emit '&' literally and resume
                // scanning just after it.
                out.push('&');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// Decode one entity body (the text between `&` and `;`). Returns `None`
/// for unknown names and malformed numeric references.
fn decode_entity(entity: &str) -> Option<char> {
    match entity {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        "nbsp" => Some(' '),
        _ => {
            let num = entity.strip_prefix('#')?;
            let (digits, radix) = match num.strip_prefix(['x', 'X']) {
                Some(hex) => (hex, 16),
                None => (num, 10),
            };
            if digits.is_empty()
                || !digits
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() && c.is_digit(radix))
            {
                return None;
            }
            let code = u32::from_str_radix(digits, radix).ok()?;
            // 0, surrogate range, and > 0x10FFFF are not scalar values
            // (char::from_u32 already rejects the latter two); all decode
            // to U+FFFD rather than invalidating the reference.
            if code == 0 || code > 0x10FFFF || (0xD800..=0xDFFF).contains(&code) {
                Some('\u{FFFD}')
            } else {
                char::from_u32(code)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extension_mapping() {
        assert_eq!(
            SourceFormat::from_extension("md"),
            Some(SourceFormat::Markdown)
        );
        assert_eq!(
            SourceFormat::from_extension(".MARKDOWN"),
            Some(SourceFormat::Markdown)
        );
        assert_eq!(
            SourceFormat::from_extension("txt"),
            Some(SourceFormat::Text)
        );
        assert_eq!(
            SourceFormat::from_extension(".Html"),
            Some(SourceFormat::Html)
        );
        assert_eq!(
            SourceFormat::from_extension("htm"),
            Some(SourceFormat::Html)
        );
        assert_eq!(SourceFormat::from_extension("pdf"), None);
        assert_eq!(SourceFormat::from_extension(""), None);
    }

    #[test]
    fn markdown_nested_heading_paths_and_code() {
        let src = "# Guide\nIntro text.\n## Install\nRun this:\n\n```sh\ncargo build\ncargo test\n```\n### Linux\nUse make.\n## Usage\nDo it.\n";
        let doc = ingest_str(SourceFormat::Markdown, src);
        assert_eq!(doc.title, "Guide");
        assert_eq!(doc.format, SourceFormat::Markdown);
        assert_eq!(doc.source_sha256.len(), 64);
        let texts: Vec<&str> = doc.blocks.iter().map(|b| b.text.as_str()).collect();
        assert!(texts.contains(&"Intro text."), "{texts:?}");
        assert!(texts.contains(&"Run this:"), "{texts:?}");
        assert!(texts.contains(&"cargo build\ncargo test"), "{texts:?}");
        assert!(texts.contains(&"Use make."), "{texts:?}");
        let code = doc
            .blocks
            .iter()
            .find(|b| b.text.contains("cargo build"))
            .unwrap();
        assert_eq!(code.heading_path, "Guide > Install");
        let linux = doc.blocks.iter().find(|b| b.text == "Use make.").unwrap();
        assert_eq!(linux.heading_path, "Guide > Install > Linux");
        let usage = doc.blocks.iter().find(|b| b.text == "Do it.").unwrap();
        assert_eq!(usage.heading_path, "Guide > Usage");
    }

    #[test]
    fn markdown_title_falls_back_to_first_heading() {
        let doc = ingest_str(SourceFormat::Markdown, "## Only H2\nBody.\n");
        assert_eq!(doc.title, "Only H2");
        let doc = ingest_str(SourceFormat::Markdown, "No headings.\n");
        assert_eq!(doc.title, "");
    }

    #[test]
    fn text_paragraphs_split_on_blank_lines() {
        let doc = ingest_str(
            SourceFormat::Text,
            "First para.\n\nSecond para\nspans lines.\n\n\nThird.\n",
        );
        assert_eq!(doc.title, "");
        assert_eq!(doc.blocks.len(), 3);
        assert_eq!(doc.blocks[0].text, "First para.");
        assert_eq!(doc.blocks[1].text, "Second para\nspans lines.");
        assert_eq!(doc.blocks[2].text, "Third.");
        assert!(doc.blocks.iter().all(|b| b.heading_path.is_empty()));
    }

    #[test]
    fn html_entities_script_drop_heading_and_title() {
        let src = "<html><head><title>My Page &amp; More</title><script>var x = 'secretterm';</script><style>.a{color:red}</style></head><body><h1>Top</h1><p>Fish &amp; Chips &#8212; tasty &lt;tag&gt;</p><h2>Section &#x41;</h2><p>Hello&nbsp;world &quot;quoted&quot; it&#39;s.</p></body></html>";
        let doc = ingest_str(SourceFormat::Html, src);
        assert_eq!(doc.title, "My Page & More");
        let all: Vec<&str> = doc.blocks.iter().map(|b| b.text.as_str()).collect();
        assert!(!all.iter().any(|t| t.contains("secretterm")), "{all:?}");
        assert!(!all.iter().any(|t| t.contains("color:red")), "{all:?}");
        assert!(
            all.contains(&"Fish & Chips \u{2014} tasty <tag>"),
            "{all:?}"
        );
        // Headings are structure-only (F5): no heading text becomes a block.
        assert!(!all.contains(&"Top"), "{all:?}");
        assert!(!all.contains(&"Section A"), "{all:?}");
        let body = doc
            .blocks
            .iter()
            .find(|b| b.text.contains("Hello world"))
            .unwrap();
        assert_eq!(body.heading_path, "Top > Section A");
        assert!(body.text.contains("\"quoted\""), "{}", body.text);
        assert!(body.text.contains("it's."), "{}", body.text);
        let fish = doc.blocks.iter().find(|b| b.text.contains("Fish")).unwrap();
        assert_eq!(fish.heading_path, "Top");
    }

    #[test]
    fn level_keyed_heading_stack_markdown_siblings_and_skips() {
        // Sibling H2 must replace, not nest under, the previous H2.
        let doc = ingest_str(SourceFormat::Markdown, "## A\nx\n## B\ny\n");
        let y = doc.blocks.iter().find(|b| b.text == "y").unwrap();
        assert_eq!(y.heading_path, "B");
        // Skipped level (H1 -> H3), then a sibling H3: "G > B", not "G > A > B".
        let doc = ingest_str(SourceFormat::Markdown, "# G\n### A\nx\n### B\ny\n");
        let x = doc.blocks.iter().find(|b| b.text == "x").unwrap();
        assert_eq!(x.heading_path, "G > A");
        let y = doc.blocks.iter().find(|b| b.text == "y").unwrap();
        assert_eq!(y.heading_path, "G > B");
    }

    #[test]
    fn level_keyed_heading_stack_html_siblings_and_empty() {
        let doc = ingest_str(SourceFormat::Html, "<h2>A</h2><p>x</p><h2>B</h2><p>y</p>");
        let y = doc.blocks.iter().find(|b| b.text == "y").unwrap();
        assert_eq!(y.heading_path, "B");
    }

    #[test]
    fn empty_heading_pops_its_level() {
        // Documented semantics: an empty heading still pops its level, so
        // the paragraph after "# " has an empty heading path.
        let doc = ingest_str(SourceFormat::Markdown, "# A\nx\n# \ny\n");
        let x = doc.blocks.iter().find(|b| b.text == "x").unwrap();
        assert_eq!(x.heading_path, "A");
        let y = doc.blocks.iter().find(|b| b.text == "y").unwrap();
        assert_eq!(y.heading_path, "");
        assert_eq!(doc.title, "A");
    }

    #[test]
    fn html_heading_only_document_yields_zero_blocks() {
        let doc = ingest_str(SourceFormat::Html, "<h1>Only Heading</h1>");
        assert_eq!(doc.title, "Only Heading");
        assert!(doc.blocks.is_empty());
    }

    #[test]
    fn html_literal_less_than_and_quoted_gt() {
        let doc = ingest_str(SourceFormat::Html, "<p>if a < b then done</p>");
        assert_eq!(doc.blocks.len(), 1);
        assert_eq!(doc.blocks[0].text, "if a < b then done");

        let doc = ingest_str(SourceFormat::Html, "<a title=\"x>y\">Link</a>");
        assert_eq!(doc.blocks.len(), 1, "{:?}", doc.blocks);
        assert_eq!(doc.blocks[0].text, "Link");

        let doc = ingest_str(SourceFormat::Html, "<a title='x>y'>Single</a>");
        assert_eq!(doc.blocks.len(), 1, "{:?}", doc.blocks);
        assert_eq!(doc.blocks[0].text, "Single");
    }

    #[test]
    fn html_title_falls_back_to_first_h1() {
        let doc = ingest_str(SourceFormat::Html, "<h1>Heading One</h1><p>Body.</p>");
        assert_eq!(doc.title, "Heading One");
    }

    #[test]
    fn entity_decoding_edge_cases() {
        // Unknown references: '&' emitted literally, scanning resumes after
        // it, so the rest survives verbatim.
        assert_eq!(decode_entities("a &unknown; b"), "a &unknown; b");
        assert_eq!(decode_entities("&foo;"), "&foo;");
        assert_eq!(decode_entities("a & b"), "a & b");
        // The first '&' is invalid ("&amp" unknown); resuming after it lets
        // the second '&' decode normally.
        assert_eq!(decode_entities("&&amp;"), "&&");
        assert_eq!(decode_entities("&#65;&#x42;"), "AB");
        assert_eq!(decode_entities("&apos;"), "'");
        // Out-of-scalar-range codepoints decode to U+FFFD.
        assert_eq!(decode_entities("&#0;"), "\u{FFFD}");
        assert_eq!(decode_entities("&#x110000;"), "\u{FFFD}");
        assert_eq!(decode_entities("&#xD800;"), "\u{FFFD}");
        assert_eq!(decode_entities("&#65;"), "A");
        assert_eq!(decode_entities("&#x41;"), "A");
    }

    #[test]
    fn entity_decoding_bounded_search_and_no_semicolon() {
        // Bounded ';' search: a huge run of '&' with no ';' decodes to
        // itself (and completes quickly — each '&' scans only the window).
        let input = "&".repeat(50_000);
        assert_eq!(decode_entities(&input), input);
        // No ';' at end or mid-text: stays literal per existing rules.
        assert_eq!(decode_entities("&nbsp"), "&nbsp");
        assert_eq!(decode_entities("a &nbsp b"), "a &nbsp b");
        assert_eq!(decode_entities("&amp"), "&amp");
        // Longest valid references still decode within the window.
        assert_eq!(decode_entities("&#x10FFFF;"), "\u{10FFFF}");
        assert_eq!(decode_entities("&#1114111;"), "\u{10FFFF}");
    }

    #[test]
    fn html_unclosed_heading_and_title_implicit_close() {
        // Unclosed <h1>: <p> implicitly closes it; Body is a block under T.
        let doc = ingest_str(SourceFormat::Html, "<h1>T<p>Body</p>");
        assert_eq!(doc.title, "T");
        let body = doc.blocks.iter().find(|b| b.text == "Body").unwrap();
        assert!(body.heading_path.contains("T"), "{}", body.heading_path);

        // Unclosed <title>: <p> implicitly closes it; Body still a block.
        let doc = ingest_str(SourceFormat::Html, "<title>X<p>Body");
        assert_eq!(doc.title, "X");
        assert!(
            doc.blocks.iter().any(|b| b.text == "Body"),
            "{:?}",
            doc.blocks
        );

        // Unclosed heading at EOF: zero blocks, and the documented title
        // rule (first heading fallback) captures "Head".
        let doc = ingest_str(SourceFormat::Html, "<h2>Head");
        assert!(doc.blocks.is_empty());
        assert_eq!(doc.title, "Head");

        // A new heading tag implicitly closes the previous heading.
        let doc = ingest_str(SourceFormat::Html, "<h1>A<h2>B<p>x</p>");
        assert_eq!(doc.title, "A");
        let x = doc.blocks.iter().find(|b| b.text == "x").unwrap();
        assert_eq!(x.heading_path, "A > B");
    }

    #[test]
    fn html_apostrophe_in_unquoted_attribute_value() {
        // The apostrophe in don't is literal, not a quote opener, so the
        // tag still ends at its '>' and the block survives.
        let doc = ingest_str(SourceFormat::Html, "<p class=don't>x</p>");
        assert_eq!(doc.blocks.len(), 1, "{:?}", doc.blocks);
        assert_eq!(doc.blocks[0].text, "x");

        // Whitespace around '=' still enters quote mode at the value.
        let doc = ingest_str(SourceFormat::Html, "<a title = \"x>y\">Link</a>");
        assert_eq!(doc.blocks.len(), 1, "{:?}", doc.blocks);
        assert_eq!(doc.blocks[0].text, "Link");
    }

    #[test]
    fn html_script_style_raw_text() {
        // '<' inside script content is not tag-scanned.
        let doc = ingest_str(SourceFormat::Html, "<script>if (a<b) {}</script><p>x</p>");
        assert_eq!(doc.blocks.len(), 1, "{:?}", doc.blocks);
        assert_eq!(doc.blocks[0].text, "x");

        let doc = ingest_str(SourceFormat::Html, "<style>a<b{}</style><p>y</p>");
        assert_eq!(doc.blocks.len(), 1, "{:?}", doc.blocks);
        assert_eq!(doc.blocks[0].text, "y");

        // Tag-like text inside script (even </p><p>) is dropped raw.
        let doc = ingest_str(
            SourceFormat::Html,
            "<SCRIPT>var s = \"</p><p>evil\";</SCRIPT><p>z</p>",
        );
        assert_eq!(doc.blocks.len(), 1, "{:?}", doc.blocks);
        assert_eq!(doc.blocks[0].text, "z");

        // Unclosed script drops the rest (accepted behaviour).
        let doc = ingest_str(SourceFormat::Html, "<p>a</p><script>never <p>b</p>");
        assert_eq!(doc.blocks.len(), 1, "{:?}", doc.blocks);
        assert_eq!(doc.blocks[0].text, "a");
    }

    #[test]
    fn markdown_deep_shallow_deep_heading_path() {
        let doc = ingest_str(SourceFormat::Markdown, "### A\nx\n## B\ny\n### C\nz\n");
        let x = doc.blocks.iter().find(|b| b.text == "x").unwrap();
        assert_eq!(x.heading_path, "A");
        let y = doc.blocks.iter().find(|b| b.text == "y").unwrap();
        assert_eq!(y.heading_path, "B");
        let z = doc.blocks.iter().find(|b| b.text == "z").unwrap();
        assert_eq!(z.heading_path, "B > C");
    }

    #[test]
    fn html_br_inside_heading_is_phrasing_content() {
        // <br> inside a heading does not implicitly close it: no spurious
        // "B" block, and the capture joins with a space.
        let doc = ingest_str(SourceFormat::Html, "<h1>A<br>B</h1><p>x</p>");
        assert_eq!(doc.title, "A B");
        assert_eq!(doc.blocks.len(), 1, "{:?}", doc.blocks);
        assert_eq!(doc.blocks[0].text, "x");
        assert_eq!(doc.blocks[0].heading_path, "A B");

        // Paragraph <br> splitting is unchanged when not capturing.
        let doc = ingest_str(SourceFormat::Html, "<p>a<br>b</p>");
        let texts: Vec<&str> = doc.blocks.iter().map(|b| b.text.as_str()).collect();
        assert_eq!(texts, vec!["a", "b"], "{texts:?}");
    }
}
