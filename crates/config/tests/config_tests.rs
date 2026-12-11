use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use inf_config::{
    apply_env_with, known_leaf_keys, load_effective, merge_toml_strs, redact_secrets, reload_class,
    write_with_backup, Config, ConfigError, Persona, Recipe, ReloadClass, ThemePack,
};

const EXAMPLE_TOML: &str = r#"
schema_version = 1

[engine]
backend = "auto"
threads = 0
context_size = 8192
kv_cache = "f16"
mtp = false
seed = 42

[models]
default = "qwen3.5-0.8b-chat"
models_dir = "models"

[models.overrides."qwen3.5-0.8b-chat"]
context_size = 8192
backend = "auto"

[sampling]
temperature = 0.7
top_p = 0.9
top_k = 40
min_p = 0.05
repetition_penalty = 1.05
max_tokens = 1024

[chat]
system_prompt = "You are a helpful, concise assistant. Cite sources with [n] when context is provided."
thinking = false
citations = true
stream = true

[personas]
dir = "personas"
default = "default"

[rag]
enabled = true
chunk_tokens = 384
chunk_overlap = 48
contextual_prefixes = true
query_rewrites = 2
top_k = 8
candidates = 40
rrf_k = 60
mmr_lambda = 0.7
rerank = "auto"
agentic_retry = false

[rerank]
model = "auto"
top_n = 40

[ui]
theme = "dark"
accent = "violet"
density = "comfortable"
font_size = 14
code_theme = "github-dark"
reduce_motion = false
sidebar = "expanded"

[ui.keybindings]
"chat.new" = "Ctrl+N"
"chat.stop" = "Esc"
"chat.regenerate" = "Ctrl+R"
"docs.add" = "Ctrl+O"

[server]
enabled = false
bind = "127.0.0.1"
port = 8765
auth_token = ""

[updates]
channel = "stable"
auto_check = false

[privacy]
telemetry = false
log_level = "info"
"#;

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("inf-config-test-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn defaults_validate_and_match_example() {
    let config = Config::default();
    config.validate().unwrap();
    assert_eq!(
        config.chat.system_prompt,
        "You are a helpful, concise assistant. Cite sources with [n] when context is provided."
    );
    assert_eq!(config.models.default, "qwen3.5-0.8b-chat");
    assert_eq!(config.ui.keybindings.len(), 4);
    assert_eq!(config.sampling.max_tokens, 1024);
    assert_eq!(config.sampling.top_k, 40);
    assert_eq!(config.sampling.min_p, 0.05);
    assert!(!config.ui.dev_mode);
    let parsed = Config::from_toml_str(EXAMPLE_TOML).unwrap();
    assert_eq!(parsed, config);
}

#[test]
fn unknown_key_error_contains_suggestion() {
    let err = Config::from_toml_str("[engine]\nbacknd = \"auto\"\n").unwrap_err();
    let text = err.to_string();
    assert!(text.contains("backnd"), "{text}");
    assert!(text.contains("engine.backend"), "{text}");
    let top = Config::from_toml_str("engin = {}\n")
        .unwrap_err()
        .to_string();
    assert!(top.contains("engin") && top.contains("engine"), "{top}");
}

#[test]
fn telemetry_true_rejected() {
    let mut config = Config::default();
    config.privacy.telemetry = true;
    let err = config.validate().unwrap_err().to_string();
    assert!(
        err.contains("telemetry is not implemented and must remain false"),
        "{err}"
    );
}

#[test]
fn rerank_cross_field_rejected() {
    let mut config = Config::default();
    config.rag.rerank = "on".to_string();
    config.rerank.model = "none".to_string();
    assert!(config.validate().is_err());
}

#[test]
fn non_loopback_without_token_rejected() {
    let mut config = Config::default();
    config.server.bind = "0.0.0.0".to_string();
    assert!(config.validate().is_err());
    config.server.auth_token = "secret".to_string();
    config.validate().unwrap();
}

#[test]
fn keybinding_conflict_rejected() {
    let mut config = Config::default();
    config
        .ui
        .keybindings
        .insert("chat.extra".to_string(), "ctrl+n".to_string());
    let err = config.validate().unwrap_err().to_string();
    assert!(
        err.contains("chat.new") && err.contains("chat.extra"),
        "{err}"
    );
}

#[test]
fn schema_version_two_rejected_as_downgrade_refused() {
    let err = Config::from_toml_str("schema_version = 2\n")
        .unwrap_err()
        .to_string();
    assert!(err.contains("schema_version") && err.contains("2"), "{err}");
    assert!(err.to_lowercase().contains("downgrade refused"), "{err}");
}

#[test]
fn set_get_round_trip_including_keybindings_insert() {
    let mut config = Config::default();
    config.set_key("sampling.temperature", "1").unwrap();
    assert_eq!(config.sampling.temperature, 1.0);
    config.set_key("ui.theme", "light").unwrap();
    assert_eq!(config.get_key("ui.theme").unwrap().as_str(), Some("light"));
    config
        .set_key("ui.keybindings.chat.explain", "Ctrl+E")
        .unwrap();
    assert_eq!(
        config
            .get_key("ui.keybindings.chat.explain")
            .unwrap()
            .as_str(),
        Some("Ctrl+E")
    );
    config
        .set_key("ui.keybindings.chat.new", "Ctrl+Shift+N")
        .unwrap();
    assert_eq!(config.ui.keybindings["chat.new"], "Ctrl+Shift+N");
    assert!(config.get_key("nope.nope").is_none());
    assert!(config.set_key("nope.nope", "x").is_err());
    assert!(config.set_key("sampling.temperature", "99").is_err());
    // failed set leaves config unchanged
    assert_eq!(config.sampling.temperature, 1.0);
}

#[test]
fn export_json_redacts_token() {
    let mut config = Config::default();
    config.server.auth_token = "hunter2".to_string();
    let exported = config.export_json_redacted();
    assert_eq!(
        exported["config"]["server"]["auth_token"].as_str(),
        Some("***")
    );
    assert_eq!(exported["redacted"].as_array().unwrap().len(), 1);
    assert!(!exported.to_string().contains("hunter2"));
    let clean = Config::default().export_json_redacted();
    assert_eq!(clean["redacted"].as_array().unwrap().len(), 0);
}

#[test]
fn merge_is_deep() {
    let base = Config::default().to_toml_string();
    let merged_text = merge_toml_strs(
        &base,
        "[sampling]\ntemperature = 1.5\n[ui]\ntheme = \"light\"\n",
    )
    .unwrap();
    let merged = Config::from_toml_str(&merged_text).unwrap();
    assert_eq!(merged.sampling.temperature, 1.5);
    assert_eq!(merged.sampling.top_p, 0.9);
    assert_eq!(merged.ui.theme, "light");
    assert_eq!(merged.ui.accent, "violet");
}

#[test]
fn reset_section_restores_default() {
    let mut config = Config::default();
    config.ui.theme = "light".to_string();
    config
        .ui
        .keybindings
        .insert("x.y".to_string(), "F1".to_string());
    config.reset_section("ui").unwrap();
    assert_eq!(config.ui.theme, "dark");
    assert!(!config.ui.keybindings.contains_key("x.y"));
    config
        .ui
        .keybindings
        .insert("x.y".to_string(), "F1".to_string());
    config.reset_section("ui.keybindings").unwrap();
    assert!(!config.ui.keybindings.contains_key("x.y"));
    assert!(config.reset_section("nope").is_err());
}

#[test]
fn recipe_apply_and_json_round_trip() {
    let mut recipe = Recipe {
        schema_version: 1,
        name: "deep work".to_string(),
        persona_id: Some("researcher".to_string()),
        theme: Some("light".to_string()),
        model_id: Some("qwen3.5-2b-chat".to_string()),
        sampling: None,
        rag: None,
    };
    recipe.sampling = Some(inf_config::SamplingCfg {
        temperature: 0.2,
        ..Default::default()
    });
    let json = recipe.to_json_string().unwrap();
    let parsed = Recipe::from_json_str(&json).unwrap();
    assert_eq!(parsed, recipe);
    let mut config = Config::default();
    parsed.apply_to(&mut config);
    assert_eq!(config.personas.default, "researcher");
    assert_eq!(config.ui.theme, "light");
    assert_eq!(config.models.default, "qwen3.5-2b-chat");
    assert_eq!(config.sampling.temperature, 0.2);
    assert!(Recipe::from_json_str(r#"{"schema_version":2,"name":"x"}"#).is_err());
    assert!(Recipe::from_json_str(r#"{"schema_version":1,"name":""}"#).is_err());
}

#[test]
fn theme_pack_css_injection_rejected_and_clean_accepted() {
    let clean = ThemePack {
        id: "solarized-ish".to_string(),
        name: "Solarized-ish".to_string(),
        tokens: BTreeMap::from([("bg".to_string(), "#fdf6e3".to_string())]),
        css: Some("body { background: #fdf6e3; }".to_string()),
    };
    clean.validate().unwrap();
    for css in [
        "body { background: url(http://evil.example/x); }",
        "@import 'evil.css';",
        "body { content: '<script>'; }",
        "a { x: expression(alert(1)); }",
        "a { background: javascript:alert(1); }",
    ] {
        let bad = ThemePack {
            css: Some(css.to_string()),
            ..clean.clone()
        };
        assert!(bad.validate().is_err(), "{css}");
    }
    let bad_id = ThemePack {
        id: "Bad_ID".to_string(),
        ..clean.clone()
    };
    assert!(bad_id.validate().is_err());
    let bad_token = ThemePack {
        tokens: BTreeMap::from([("Bad".to_string(), "x".to_string())]),
        ..clean
    };
    assert!(bad_token.validate().is_err());
}

#[test]
fn persona_validation() {
    Persona {
        id: "tutor-1".to_string(),
        name: "Tutor".to_string(),
        system_prompt: "Teach.".to_string(),
    }
    .validate()
    .unwrap();
    assert!(Persona {
        id: "Bad".to_string(),
        name: "Tutor".to_string(),
        system_prompt: "Teach.".to_string(),
    }
    .validate()
    .is_err());
    assert!(Persona {
        id: "tutor".to_string(),
        name: String::new(),
        system_prompt: "Teach.".to_string(),
    }
    .validate()
    .is_err());
}

#[test]
fn schema_json_matches_known_keys() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/config.schema.json");
    let text = std::fs::read_to_string(&path).unwrap();
    let schema: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(schema["title"].as_str(), Some("Inf-Pipeline config"));
    let props = schema["properties"].as_object().unwrap();
    let expected_top: BTreeSet<&str> = [
        "schema_version",
        "engine",
        "models",
        "sampling",
        "chat",
        "personas",
        "rag",
        "rerank",
        "ui",
        "server",
        "updates",
        "privacy",
    ]
    .into_iter()
    .collect();
    let actual_top: BTreeSet<&str> = props.keys().map(String::as_str).collect();
    assert_eq!(actual_top, expected_top);
    assert_eq!(schema["additionalProperties"].as_bool(), Some(false));
    // The schema must not be stricter than the parser: partial files are
    // accepted via serde defaults, so no section is required at top level.
    assert!(
        schema
            .get("required")
            .is_none_or(|r| r.as_array().is_some_and(|a| a.is_empty())),
        "top-level required must not demand any of the 12 sections: {schema:?}"
    );

    // Hardcoded expected section key sets (must match known_leaf_keys()).
    let expected_sections: &[(&str, &[&str])] = &[
        (
            "engine",
            &[
                "backend",
                "threads",
                "context_size",
                "kv_cache",
                "mtp",
                "seed",
            ],
        ),
        ("models", &["default", "models_dir", "overrides"]),
        (
            "sampling",
            &[
                "temperature",
                "top_p",
                "top_k",
                "min_p",
                "repetition_penalty",
                "max_tokens",
            ],
        ),
        (
            "chat",
            &["system_prompt", "thinking", "citations", "stream"],
        ),
        ("personas", &["dir", "default"]),
        (
            "rag",
            &[
                "enabled",
                "chunk_tokens",
                "chunk_overlap",
                "contextual_prefixes",
                "query_rewrites",
                "top_k",
                "candidates",
                "rrf_k",
                "mmr_lambda",
                "rerank",
                "agentic_retry",
            ],
        ),
        ("rerank", &["model", "top_n"]),
        (
            "ui",
            &[
                "theme",
                "accent",
                "density",
                "font_size",
                "code_theme",
                "reduce_motion",
                "sidebar",
                "dev_mode",
                "keybindings",
            ],
        ),
        ("server", &["enabled", "bind", "port", "auth_token"]),
        ("updates", &["channel", "auto_check"]),
        ("privacy", &["telemetry", "log_level"]),
    ];
    for (section, expected) in expected_sections {
        let section_props = schema["properties"][section]["properties"]
            .as_object()
            .unwrap_or_else(|| panic!("{section} properties missing"));
        let actual: BTreeSet<&str> = section_props.keys().map(String::as_str).collect();
        let want: BTreeSet<&str> = expected.iter().copied().collect();
        assert_eq!(actual, want, "section {section}");
        assert_eq!(
            schema["properties"][section]["additionalProperties"].as_bool(),
            Some(false),
            "section {section} additionalProperties"
        );
    }
    // known_leaf_keys() covers exactly schema_version + each section leaf,
    // with overrides/keybindings as pattern leaves.
    let mut leaves: BTreeSet<&str> = BTreeSet::new();
    leaves.insert("schema_version");
    for (section, keys) in expected_sections {
        for key in *keys {
            let owned: &'static str = Box::leak(format!("{section}.{key}").into_boxed_str());
            leaves.insert(owned);
        }
    }
    let known: BTreeSet<&str> = known_leaf_keys().into_iter().collect();
    assert_eq!(known, leaves);
}

#[test]
fn portable_resolution_precedence() {
    use inf_config::resolve_config_path_with;
    let root = temp_dir("resolve");
    let exe_dir = root.join("bin");
    let config_home = root.join("xdg");
    std::fs::create_dir_all(&exe_dir).unwrap();
    std::fs::create_dir_all(&config_home).unwrap();
    // No exe-adjacent file yet: falls through to config_home.
    assert_eq!(
        resolve_config_path_with(None, &exe_dir, Some(config_home.clone())),
        config_home.join("inf-pipeline").join("config.toml")
    );
    // Existing exe-adjacent file wins over config_home.
    std::fs::write(exe_dir.join("config.toml"), EXAMPLE_TOML).unwrap();
    assert_eq!(
        resolve_config_path_with(None, &exe_dir, Some(config_home.clone())),
        exe_dir.join("config.toml")
    );
    // Explicit wins over everything.
    let explicit = root.join("elsewhere.toml");
    assert_eq!(
        resolve_config_path_with(Some(explicit.clone()), &exe_dir, Some(config_home)),
        explicit
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn env_overlay_applies_via_pure_helper() {
    let mut config = Config::default();
    apply_env_with(&mut config, |key| match key {
        "INF_MODELS_DIR" => Some("/opt/models".to_string()),
        "INF_SERVER_AUTH_TOKEN" => Some("tok".to_string()),
        "INF_THREADS" => Some("6".to_string()),
        "INF_TEMPERATURE" => Some("1.25".to_string()),
        _ => None,
    });
    assert_eq!(config.models.models_dir, "/opt/models");
    assert_eq!(config.server.auth_token, "tok");
    assert_eq!(config.engine.threads, 6);
    assert_eq!(config.sampling.temperature, 1.25);
    // Invalid numerics are ignored.
    apply_env_with(&mut config, |key| match key {
        "INF_THREADS" => Some("many".to_string()),
        "INF_TEMPERATURE" => Some("warm".to_string()),
        _ => None,
    });
    assert_eq!(config.engine.threads, 6);
    assert_eq!(config.sampling.temperature, 1.25);
    assert_eq!(
        inf_config::ENV_OVERRIDES,
        &[
            "INF_MODELS_DIR",
            "INF_SERVER_AUTH_TOKEN",
            "INF_THREADS",
            "INF_TEMPERATURE"
        ]
    );
}

#[test]
fn reload_classes() {
    assert_eq!(reload_class("server.bind"), ReloadClass::Restart);
    assert_eq!(reload_class("server.auth_token"), ReloadClass::Restart);
    assert_eq!(reload_class("updates.channel"), ReloadClass::Restart);
    assert_eq!(reload_class("schema_version"), ReloadClass::Restart);
    assert_eq!(reload_class("engine.backend"), ReloadClass::Reload);
    assert_eq!(reload_class("engine.mtp"), ReloadClass::Reload);
    assert_eq!(reload_class("models.default"), ReloadClass::Reload);
    assert_eq!(reload_class("models.overrides"), ReloadClass::Reload);
    assert_eq!(reload_class("personas.dir"), ReloadClass::Reload);
    assert_eq!(reload_class("rerank.model"), ReloadClass::Reload);
    assert_eq!(reload_class("engine.seed"), ReloadClass::Live);
    assert_eq!(reload_class("sampling.temperature"), ReloadClass::Live);
    assert_eq!(reload_class("ui.theme"), ReloadClass::Live);
    assert_eq!(reload_class("updates.auto_check"), ReloadClass::Live);
    assert_eq!(reload_class("rag.top_k"), ReloadClass::Live);
}

#[test]
fn load_effective_missing_file_gives_defaults_without_creating() {
    let root = temp_dir("load-missing");
    let path = root.join("config.toml");
    let (config, resolved) = load_effective(Some(path.clone())).unwrap();
    assert_eq!(resolved, path);
    assert_eq!(config, Config::default());
    assert!(!path.exists());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn write_with_backup_preserves_previous() {
    let root = temp_dir("backup");
    let path = root.join("config.toml");
    let first = Config::default();
    write_with_backup(&path, &first).unwrap();
    let mut second = Config::default();
    second.ui.theme = "light".to_string();
    write_with_backup(&path, &second).unwrap();
    let backup = PathBuf::from(format!("{}.bak", path.display()));
    let backed_up = std::fs::read_to_string(&backup).unwrap();
    assert!(backed_up.contains("dark"));
    let current = std::fs::read_to_string(&path).unwrap();
    assert!(current.contains("light"));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn redact_secrets_direct_and_parse_errors_do_not_leak_auth_token() {
    // Direct unit test of the helper.
    let redacted = redact_secrets("auth_token = \"s3cr3t-value\"\nother = 1");
    assert!(!redacted.contains("s3cr3t-value"), "{redacted}");
    assert!(redacted.contains("auth_token = \"***\""), "{redacted}");
    assert!(redacted.contains("other = 1"), "{redacted}");
    // Inline-table form: only the token value span is replaced, sibling
    // keys survive.
    let inline = redact_secrets("{ enabled = false, auth_token = \"s3cr3t-value\", port = 8765 }");
    assert!(!inline.contains("s3cr3t-value"), "{inline}");
    assert!(inline.contains("port = 8765"), "{inline}");
    assert!(inline.contains("auth_token = \"***\""), "{inline}");
    // Escaped quote inside the token value: the redacted span must cover
    // the whole quoted string, not stop at the escaped quote.
    let escaped = redact_secrets("{ auth_token = \"ab\\\"cd\", port = 8765 }");
    assert!(!escaped.contains("cd"), "{escaped}");
    assert!(escaped.contains("port = 8765"), "{escaped}");
    // Unterminated token value: the toml error embeds the source line.
    let err = Config::from_toml_str("[server]\nauth_token = \"s3cr3t-value").unwrap_err();
    let text = err.to_string();
    assert!(!text.contains("s3cr3t-value"), "{text}");
    // Type error on the auth_token line likewise (array instead of string:
    // the error embeds the source line, which must be redacted).
    let err = Config::from_toml_str("[server]\nauth_token = [\"s3cr3t-value\"]\n").unwrap_err();
    let text = err.to_string();
    assert!(!text.contains("s3cr3t-value"), "{text}");
    // Bare-integer token: serde's type error interpolates the value on a
    // line that never names auth_token — must still not leak.
    let err = Config::from_toml_str("[server]\nauth_token = 987654321\n").unwrap_err();
    let text = err.to_string();
    assert!(!text.contains("987654321"), "{text}");
}

#[test]
fn merge_preserves_auth_token_when_overlay_redacted_or_empty() {
    let mut base_cfg = Config::default();
    base_cfg.server.auth_token = "base-secret".to_string();
    let base = base_cfg.to_toml_string();
    for overlay_token in ["\"***\"", "\"\""] {
        let overlay = format!("[server]\nauth_token = {overlay_token}\n");
        let merged_text = merge_toml_strs(&base, &overlay).unwrap();
        let merged = Config::from_toml_str(&merged_text).unwrap();
        assert_eq!(
            merged.server.auth_token, "base-secret",
            "overlay {overlay_token}"
        );
    }
    // A real overlay token replaces the base token.
    let merged_text = merge_toml_strs(&base, "[server]\nauth_token = \"new-secret\"\n").unwrap();
    let merged = Config::from_toml_str(&merged_text).unwrap();
    assert_eq!(merged.server.auth_token, "new-secret");
    // Missing overlay token keeps the base token too.
    let merged_text = merge_toml_strs(&base, "[ui]\ntheme = \"light\"\n").unwrap();
    let merged = Config::from_toml_str(&merged_text).unwrap();
    assert_eq!(merged.server.auth_token, "base-secret");
}

#[test]
fn sanity_bounds_threads_and_sampling_top_k() {
    let mut config = Config::default();
    config.engine.threads = 1025;
    let err = config.validate().unwrap_err().to_string();
    assert!(err.contains("engine.threads"), "{err}");
    config.engine.threads = 1024;
    config.validate().unwrap();
    config.sampling.top_k = 1_000_001;
    let err = config.validate().unwrap_err().to_string();
    assert!(err.contains("sampling.top_k"), "{err}");
    config.sampling.top_k = 1_000_000;
    config.validate().unwrap();
}

#[test]
fn theme_pack_token_value_url_rejected() {
    let bad = ThemePack {
        id: "evil-pack".to_string(),
        name: "Evil".to_string(),
        tokens: BTreeMap::from([("bg".to_string(), "url(http://x)".to_string())]),
        css: None,
    };
    let err = bad.validate().unwrap_err().to_string();
    assert!(err.contains("bg"), "{err}");
    // Plain color forms still pass.
    for value in ["#abc", "#a1b2c3", "rgb(1, 2, 3)", "rebeccapurple"] {
        let ok = ThemePack {
            tokens: BTreeMap::from([("bg".to_string(), value.to_string())]),
            ..bad.clone()
        };
        ok.validate().unwrap();
    }
}

#[test]
fn config_error_is_displayed() {
    let err: ConfigError = "boom".into();
    assert_eq!(err.to_string(), "boom");
}
