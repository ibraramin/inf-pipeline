//! Integration coverage: ingestion → chunking → store round-trips,
//! including a file-backed reopen.

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use inf_rag::{
    chunk_doc, ingest_path, ingest_str, ChunkDraft, ChunkerConfig, RagStore, SourceFormat,
};

/// Removes its directory tree on drop, so the file-backed test cleans up
/// even when an assertion fails midway.
struct TempDirGuard {
    path: PathBuf,
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[test]
fn markdown_end_to_end_nested_headings_and_code() {
    let src = "# Guide\nIntro.\n## Install\n```sh\ncargo build\n```\n### Linux\nUse make.\n";
    let doc = ingest_str(SourceFormat::Markdown, src);
    assert_eq!(doc.title, "Guide");
    assert!(doc.blocks.iter().any(|b| b.text.contains("cargo build")));
    let linux = doc.blocks.iter().find(|b| b.text == "Use make.").unwrap();
    assert_eq!(linux.heading_path, "Guide > Install > Linux");

    let chunks = chunk_doc(&doc, &ChunkerConfig::default());
    assert!(chunks.iter().any(|c| c.text.contains("cargo build")));
    assert!(chunks
        .iter()
        .all(|c| c.contextual_text.ends_with(c.text.as_str())));
}

#[test]
fn text_paragraphs_end_to_end() {
    let doc = ingest_str(SourceFormat::Text, "Alpha.\n\nBeta.\n");
    assert_eq!(doc.blocks.len(), 2);
    let chunks = chunk_doc(&doc, &ChunkerConfig::default());
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].contextual_text, "Alpha.");
}

#[test]
fn html_end_to_end_entities_script_title_and_h2() {
    let src = "<title>Doc &amp; Title</title><script>hiddenword</script>\
               <h1>Main</h1><p>Tom &amp; Jerry &#8212; pals.</p>\
               <h2>Sub Section</h2><p>Body text.</p>";
    let doc = ingest_str(SourceFormat::Html, src);
    assert_eq!(doc.title, "Doc & Title");
    assert!(!doc.blocks.iter().any(|b| b.text.contains("hiddenword")));
    let pals = doc.blocks.iter().find(|b| b.text.contains("pals")).unwrap();
    assert_eq!(pals.text, "Tom & Jerry \u{2014} pals.");
    let body = doc.blocks.iter().find(|b| b.text == "Body text.").unwrap();
    assert_eq!(body.heading_path, "Main > Sub Section");
}

#[test]
fn chunker_bounds_overlap_and_contextual_format() {
    let words: Vec<String> = (0..60).map(|i| format!("word{i:02}")).collect();
    let mut src = String::from("# Title\n## Head\n");
    src.push_str(&words.join(" "));
    let doc = ingest_str(SourceFormat::Markdown, &src);
    let cfg = ChunkerConfig {
        max_chars: 80,
        overlap_chars: 25,
    };
    let chunks = chunk_doc(&doc, &cfg);
    assert!(chunks.len() >= 3, "{chunks:?}");
    assert!(chunks.iter().all(|c| c.text.chars().count() <= 80));
    // Overlap: second chunk starts with a tail word of the first chunk.
    let first_tail = chunks[0].text.split_whitespace().last().unwrap();
    assert!(
        chunks[1].text.split_whitespace().next().unwrap() == first_tail
            || chunks[0]
                .text
                .contains(chunks[1].text.split_whitespace().next().unwrap()),
        "expected overlap, first={:?} second={:?}",
        chunks[0].text,
        chunks[1].text
    );
    for chunk in &chunks {
        // Title dedupe (F4): heading_path already starts with the title.
        assert_eq!(
            chunk.contextual_text,
            format!("Title > Head\n{}", chunk.text)
        );
    }

    let empty = ingest_str(SourceFormat::Text, "   \n\n  ");
    assert!(chunk_doc(&empty, &ChunkerConfig::default()).is_empty());
}

#[test]
fn store_roundtrip_fts_vector_and_manifest() {
    let store = RagStore::open_in_memory().unwrap();
    let doc = ingest_str(
        SourceFormat::Markdown,
        "# Guide\nRust is a systems language.\n## Build\nCargo builds projects.\n",
    );
    let chunks = chunk_doc(&doc, &ChunkerConfig::default());
    let doc_id = store
        .insert_document("Guide", "guide.md", "md", &doc.source_sha256, &chunks)
        .unwrap();

    let stored = store.chunks_for_doc(doc_id).unwrap();
    assert_eq!(stored.len(), chunks.len());
    assert_eq!(stored[0].ordinal, 0);
    assert_eq!(stored[1].ordinal, 1);
    assert_eq!(stored[1].heading_path, "Guide > Build");
    let one = store.get_chunk(stored[0].id).unwrap().unwrap();
    assert_eq!(one.text, stored[0].text);
    assert_eq!(one.doc_id, doc_id);

    // FTS via triggers: the matching chunk is the top hit.
    let hits = store.fts_search("Cargo", 5).unwrap();
    assert_eq!(hits[0].0, stored[1].id);
    // F10: after set_embedding's UPDATE (AFTER UPDATE trigger deletes and
    // re-inserts the FTS row), searching the chunk text must still find it.
    store
        .set_embedding(stored[1].id, "embed-v1", &[0.0, 1.0])
        .unwrap();
    let hits = store.fts_search("Cargo", 5).unwrap();
    assert_eq!(hits[0].0, stored[1].id);
    let hits = store.fts_search("systems", 5).unwrap();
    assert_eq!(hits[0].0, stored[0].id);

    // Exact vector search ranking + model filter.
    store
        .set_embedding(stored[0].id, "embed-v1", &[1.0, 0.0])
        .unwrap();
    store
        .set_embedding(stored[1].id, "embed-v1", &[0.0, 1.0])
        .unwrap();
    store
        .set_embedding(stored[1].id, "embed-v2", &[1.0, 0.0])
        .unwrap();
    let hits = store
        .exact_vector_search(&[1.0, 0.0], "embed-v1", 5)
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].0, stored[0].id);
    let hits = store
        .exact_vector_search(&[1.0, 0.0], "embed-v2", 5)
        .unwrap();
    assert_eq!(hits[0].0, stored[1].id);

    // Manifest round-trip.
    store.set_manifest("chunker", "1400/180").unwrap();
    assert_eq!(
        store.get_manifest("chunker").unwrap().as_deref(),
        Some("1400/180")
    );
    assert_eq!(
        store.get_manifest("embedding_model").unwrap().as_deref(),
        Some("embed-v1")
    );
}

#[test]
fn ingest_path_and_file_backed_reopen() {
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("inf-rag-test-{pid}-file-reopen-{nanos}"));
    let _guard = TempDirGuard { path: dir.clone() };
    std::fs::create_dir_all(&dir).unwrap();
    let md_path: PathBuf = dir.join("note.md");
    std::fs::write(&md_path, "# File Doc\nBody from disk.\n").unwrap();

    let doc = ingest_path(&md_path).unwrap();
    assert_eq!(doc.title, "File Doc");
    assert_eq!(doc.format, SourceFormat::Markdown);
    // Hash is over the raw bytes on disk.
    let raw = std::fs::read(&md_path).unwrap();
    let via_str = ingest_str(SourceFormat::Markdown, std::str::from_utf8(&raw).unwrap());
    assert_eq!(doc.source_sha256, via_str.source_sha256);

    let db_path: PathBuf = dir.join("index.sqlite");
    let _ = std::fs::remove_file(&db_path);
    {
        let store = RagStore::open(&db_path).unwrap();
        let chunks = chunk_doc(&doc, &ChunkerConfig::default());
        let doc_id = store
            .insert_document("File Doc", "note.md", "md", &doc.source_sha256, &chunks)
            .unwrap();
        store.set_manifest("test_key", "test_value").unwrap();
        let stored = store.chunks_for_doc(doc_id).unwrap();
        store
            .set_embedding(stored[0].id, "embed-v1", &[0.5, 0.5])
            .unwrap();
    }
    // Reopen: schema is idempotent and data survives.
    {
        let store = RagStore::open(&db_path).unwrap();
        assert_eq!(
            store.get_manifest("test_key").unwrap().as_deref(),
            Some("test_value")
        );
        let hits = store.fts_search("disk", 5).unwrap();
        assert_eq!(hits.len(), 1);
        let hits = store
            .exact_vector_search(&[1.0, 1.0], "embed-v1", 5)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert!((hits[0].1 - 1.0).abs() < 1e-6);
    }

    // Cleanup performed by _guard on drop (covers db_path and md_path).
}

#[test]
fn quote_and_unicode_roundtrip() {
    let store = RagStore::open_in_memory().unwrap();
    let title = "He said \"hello\" — it's 🦀 \"quoted\"";
    let heading_path = "Section \"A\" — it's here 🦀";
    let text = "Body with \"double quotes\", an apostrophe (it's), and an emoji 🦀 plus ünïcödé.";
    let chunks = vec![ChunkDraft {
        heading_path: heading_path.to_string(),
        text: text.to_string(),
        contextual_text: text.to_string(),
    }];
    let doc_id = store
        .insert_document(title, "quo\"te's 🦀.md", "md", "sha-🦀", &chunks)
        .unwrap();
    let stored = store.chunks_for_doc(doc_id).unwrap();
    assert_eq!(stored.len(), 1);
    assert_eq!(stored[0].text, text);
    assert_eq!(stored[0].heading_path, heading_path);
    let one = store.get_chunk(stored[0].id).unwrap().unwrap();
    assert_eq!(one.text, text);
    assert_eq!(one.heading_path, heading_path);
    // FTS over the quoted text still works (terms extracted, quotes dropped).
    let hits = store.fts_search("apostrophe", 5).unwrap();
    assert_eq!(hits[0].0, stored[0].id);
}

#[test]
fn unsupported_extension_is_an_error() {
    let err = ingest_path(std::path::Path::new("notes.pdf")).unwrap_err();
    assert!(err.to_string().contains("pdf"), "{err}");
}
