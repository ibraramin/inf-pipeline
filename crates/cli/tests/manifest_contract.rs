//! Contract tests for the pinned model manifest.
//!
//! Phase 0 has no engine to test yet, but the manifest is already a shipped
//! contract: bundled assets must be pinned to a full SHA-256, every asset must
//! come from the approved host with an Apache-2.0 license, and the parity oracle
//! must be a full commit hash. These tests keep schema drift from landing
//! silently.

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;

fn manifest() -> serde_json::Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("models")
        .join("manifest.json");
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_str(&text).expect("manifest must be valid JSON")
}

#[test]
fn manifest_pins_bundle_assets_and_oracle() {
    let value = manifest();
    assert_eq!(value["schema_version"], 1);

    let oracle = &value["oracle"];
    assert_eq!(oracle["repo"], "ggml-org/llama.cpp");
    let commit = oracle["commit"].as_str().expect("oracle commit");
    assert_eq!(commit.len(), 40, "oracle commit must be a full git hash");
    assert!(
        commit.chars().all(|c| c.is_ascii_hexdigit()),
        "oracle commit must be hex"
    );

    let models = value["models"].as_array().expect("models array");
    assert!(models.len() >= 3, "bundle set must have at least 3 assets");

    let mut bundled = 0;
    for model in models {
        let id = model["id"].as_str().expect("model id");
        let url = model["url"].as_str().expect("model url");
        assert!(url.starts_with("https://huggingface.co/"), "{id}: {url}");
        assert!(model["size_bytes"].as_u64().unwrap_or(0) > 0, "{id}: size");
        assert_eq!(model["license"], "Apache-2.0", "{id}: license");
        if model["bundle"].as_bool().unwrap_or(false) {
            bundled += 1;
            let sha = model["sha256"]
                .as_str()
                .unwrap_or_else(|| panic!("{id}: bundled asset must be pinned"));
            assert_eq!(sha.len(), 64, "{id}: sha256 length");
            assert!(
                sha.chars().all(|c| c.is_ascii_hexdigit()),
                "{id}: sha256 must be hex"
            );
        }
    }
    assert!(
        bundled >= 3,
        "expected >= 3 bundled assets, found {bundled}"
    );
}

#[test]
fn manifest_ids_are_unique_and_unpinned_assets_are_explained() {
    let value = manifest();
    let mut ids = HashSet::new();
    let models = value["models"].as_array().unwrap();
    let optional = value["optional"].as_array().unwrap();
    let pending = value["pending"].as_array().unwrap();

    for model in models.iter().chain(optional.iter()).chain(pending.iter()) {
        let id = model["id"].as_str().expect("model id");
        assert!(ids.insert(id.to_string()), "duplicate asset id: {id}");

        let sha = &model["sha256"];
        if sha.is_null() {
            assert!(
                model.get("note").and_then(|n| n.as_str()).is_some(),
                "{id}: an unpinned asset must document why and when it is pinned"
            );
        } else {
            let sha = sha.as_str().unwrap();
            assert_eq!(sha.len(), 64, "{id}: sha256 length");
            assert!(
                sha.chars().all(|c| c.is_ascii_hexdigit()),
                "{id}: sha256 must be hex"
            );
        }
    }
}
