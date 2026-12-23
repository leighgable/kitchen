//! Remembered agent spawns (moved verbatim from `tui/src/app.rs`).

use llung_core::storage::db::Database;

/// How a local agent was spawned, remembered in the account DB
/// (`agent_spawns`) so it can be resumed with the same identity.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default)]
pub struct SpawnSpec {
    /// `/agent spawn` options: backend=, model=, thinking=.
    pub terms: Vec<String>,
    /// Topics it answers on; the first is its home.
    pub topics: Vec<String>,
}

/// The remembered spawn of agent `name`, if any.
pub fn stored_spawn(db: &Database, name: &str) -> Option<SpawnSpec> {
    db.agent_spawn_load_all()
        .ok()?
        .into_iter()
        .find(|(n, _, _)| n == name)
        .and_then(|(_, _, spec)| serde_json::from_str(&spec).ok())
}

/// What `/agent spawn` uses where neither the command nor the agent's
/// last spawn says otherwise.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpawnDefaults {
    pub backend: Option<String>,
    pub model: Option<String>,
    pub thinking: Option<String>,
}

impl SpawnDefaults {
    /// The `agent.defaults.*` settings.
    pub fn from_settings() -> Self {
        use llung_settings::keys;
        Self {
            backend: keys::SPAWN_DEFAULT_BACKEND.text(),
            model: keys::SPAWN_DEFAULT_MODEL.text(),
            thinking: keys::SPAWN_DEFAULT_THINKING.text(),
        }
    }
}

/// The option terms a spawn runs with, given the terms `typed` on the
/// command, the terms the agent was `stored` with at its last spawn
/// (`None` for a name not spawned before), and the `defaults`.
///
/// `backend=` and `thinking=` come from `typed`, else from the last
/// spawn, else — for a name not spawned before — from `defaults`.
/// `model=` likewise; a stored or default model is used only when its
/// own backend is the backend chosen, and the default model also
/// applies when a spawned-before agent moves to the default backend.
/// `wake=` comes from `typed`, else from the last spawn. Any other
/// typed term is passed through.
pub fn merged_spawn_terms(typed: &[String], stored: Option<&[String]>, defaults: &SpawnDefaults) -> Vec<String> {
    use agent_api::config::BackendKind;
    const KEYS: [&str; 4] = ["backend=", "model=", "thinking=", "wake="];
    fn term<'a>(terms: &'a [String], key: &str) -> Option<&'a str> {
        terms.iter().find_map(|t| t.strip_prefix(key))
    }
    // The backend a source's terms mean: unnamed is the built-in one.
    let kind = |name: Option<&str>| name.map_or(Some(BackendKind::default()), BackendKind::parse);
    // What applies where nothing is typed: the last spawn, which says
    // everything about itself, or for a new name the defaults.
    let (base_backend, base_model, base_thinking) = match stored {
        Some(stored) => (term(stored, "backend="), term(stored, "model="), term(stored, "thinking=")),
        None => (defaults.backend.as_deref(), defaults.model.as_deref(), defaults.thinking.as_deref()),
    };

    let backend = term(typed, "backend=").or(base_backend);
    let chosen = kind(backend);
    let on_chosen = |name: Option<&str>| chosen.is_some() && kind(name) == chosen;
    let model = term(typed, "model=")
        .or_else(|| base_model.filter(|_| on_chosen(base_backend)))
        .or_else(|| defaults.model.as_deref().filter(|_| on_chosen(defaults.backend.as_deref())));
    let thinking = term(typed, "thinking=").or(base_thinking);
    let wake = term(typed, "wake=").or_else(|| term(stored.unwrap_or_default(), "wake="));

    let mut terms: Vec<String> = [backend, model, thinking, wake]
        .into_iter()
        .zip(KEYS)
        .filter_map(|(value, key)| value.map(|v| format!("{key}{v}")))
        .collect();
    terms.extend(typed.iter().filter(|t| !KEYS.iter().any(|key| t.starts_with(key))).cloned());
    terms
}

/// The options of one `/agent spawn`, parsed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpawnChoice {
    pub backend_kind: agent_api::config::BackendKind,
    /// `None`: the backend's default model.
    pub model: Option<String>,
    pub thinking: Option<agent_api::config::ThinkingLevel>,
    /// `None`: no `wake=` term.
    pub wake_on_run_end: Option<bool>,
}

impl SpawnChoice {
    /// Parse option terms (`backend=`, `model=`, `thinking=`, `wake=`).
    /// A backend left out is the built-in one. The error is the line to
    /// show for the first term that is not understood.
    pub fn parse(terms: &[String]) -> Result<Self, String> {
        use agent_api::config::{BackendKind, ThinkingLevel};
        let mut choice = Self {
            backend_kind: BackendKind::default(),
            model: None,
            thinking: None,
            wake_on_run_end: None,
        };
        for term in terms.iter().map(String::as_str) {
            if let Some(value) = term.strip_prefix("wake=") {
                choice.wake_on_run_end = Some(
                    llung_settings::parse_flag(value)
                        .ok_or_else(|| format!("Unknown wake value '{value}'. Try: wake=on | wake=off"))?,
                );
            } else if let Some(value) = term.strip_prefix("backend=") {
                choice.backend_kind = BackendKind::parse(value).ok_or_else(|| {
                    format!(
                        "Unknown backend '{value}'. Try: llamacpp, lemonade, ollama, kimi-coding, anthropic, qwen, deepseek, nvidia"
                    )
                })?;
            } else if let Some(value) = term.strip_prefix("model=") {
                choice.model = Some(value.to_string());
            } else if let Some(value) = term.strip_prefix("thinking=") {
                choice.thinking = Some(
                    ThinkingLevel::parse(value)
                        .ok_or_else(|| format!("Unknown thinking level '{value}'. Try: low, medium, high"))?,
                );
            } else {
                return Err(format!("Unknown term '{term}'. {}", crate::commands::SPAWN_USAGE));
            }
        }
        Ok(choice)
    }
}

/// Whether two term lists name the same options, in any order.
pub fn same_terms(a: &[String], b: &[String]) -> bool {
    let sorted = |terms: &[String]| {
        let mut terms = terms.to_vec();
        terms.sort();
        terms
    };
    sorted(a) == sorted(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn terms(list: &[&str]) -> Vec<String> {
        list.iter().map(|t| t.to_string()).collect()
    }

    fn defaults() -> SpawnDefaults {
        SpawnDefaults {
            backend: Some("anthropic".into()),
            model: Some("claude-sonnet-4-5".into()),
            thinking: Some("medium".into()),
        }
    }

    #[test]
    fn a_new_name_takes_the_defaults_under_what_is_typed() {
        assert_eq!(
            merged_spawn_terms(&[], None, &defaults()),
            terms(&["backend=anthropic", "model=claude-sonnet-4-5", "thinking=medium"])
        );
        assert_eq!(
            merged_spawn_terms(&terms(&["thinking=high", "wake=on"]), None, &defaults()),
            terms(&["backend=anthropic", "model=claude-sonnet-4-5", "thinking=high", "wake=on"])
        );
        assert!(merged_spawn_terms(&[], None, &SpawnDefaults::default()).is_empty());
    }

    #[test]
    fn a_name_spawned_before_comes_back_as_last_time() {
        let stored = terms(&["backend=qwen", "model=qwen3-coder-plus", "wake=on"]);
        // Nothing typed: exactly the last spawn; the defaults stay out.
        assert_eq!(merged_spawn_terms(&[], Some(&stored), &defaults()), stored);
        // One term typed: the rest still comes from last time.
        assert_eq!(
            merged_spawn_terms(&terms(&["thinking=high"]), Some(&stored), &defaults()),
            terms(&["backend=qwen", "model=qwen3-coder-plus", "thinking=high", "wake=on"])
        );
        // A last spawn that named no backend ran on the built-in one.
        let local = terms(&["model=my-gguf"]);
        assert_eq!(merged_spawn_terms(&[], Some(&local), &defaults()), local);
        assert!(merged_spawn_terms(&[], Some(&[]), &defaults()).is_empty());
    }

    #[test]
    fn a_model_follows_only_its_own_backend() {
        let stored = terms(&["backend=qwen", "model=qwen3-coder-plus", "thinking=low"]);
        // Moving to the default backend: its default model applies.
        assert_eq!(
            merged_spawn_terms(&terms(&["backend=anthropic"]), Some(&stored), &defaults()),
            terms(&["backend=anthropic", "model=claude-sonnet-4-5", "thinking=low"])
        );
        // Moving elsewhere: no model, so the backend's own.
        assert_eq!(
            merged_spawn_terms(&terms(&["backend=deepseek"]), Some(&stored), &defaults()),
            terms(&["backend=deepseek", "thinking=low"])
        );
        // The same backend typed again keeps the stored model; a typed
        // model is always kept.
        assert_eq!(
            merged_spawn_terms(&terms(&["backend=qwen"]), Some(&stored), &defaults()),
            stored
        );
        assert_eq!(
            merged_spawn_terms(&terms(&["backend=deepseek", "model=deepseek-v4-pro"]), None, &defaults()),
            terms(&["backend=deepseek", "model=deepseek-v4-pro", "thinking=medium"])
        );
        let local = terms(&["model=my-gguf"]);
        assert_eq!(
            merged_spawn_terms(&terms(&["backend=llamacpp"]), Some(&local), &defaults()),
            terms(&["backend=llamacpp", "model=my-gguf"])
        );
    }

    #[test]
    fn unknown_terms_pass_through_for_the_spawn_to_report() {
        let typed = terms(&["backend=nope", "colour=red"]);
        assert_eq!(
            merged_spawn_terms(&typed, Some(&terms(&["model=x"])), &SpawnDefaults::default()),
            terms(&["backend=nope", "colour=red"])
        );
    }

    #[test]
    fn spawn_terms_parse_or_name_the_bad_term() {
        use agent_api::config::{BackendKind, ThinkingLevel};
        assert_eq!(
            SpawnChoice::parse(&terms(&["backend=claude", "model=claude-opus-4-5", "thinking=high", "wake=on"])),
            Ok(SpawnChoice {
                backend_kind: BackendKind::Anthropic,
                model: Some("claude-opus-4-5".into()),
                thinking: Some(ThinkingLevel::High),
                wake_on_run_end: Some(true),
            })
        );
        let bare = SpawnChoice::parse(&[]).unwrap();
        assert_eq!(bare.backend_kind, BackendKind::default());
        assert_eq!((bare.model, bare.thinking, bare.wake_on_run_end), (None, None, None));
        assert!(SpawnChoice::parse(&terms(&["backend=nope"])).unwrap_err().contains("Unknown backend 'nope'"));
        assert!(SpawnChoice::parse(&terms(&["thinking=max"])).unwrap_err().contains("thinking level"));
        assert!(SpawnChoice::parse(&terms(&["wake=maybe"])).unwrap_err().contains("wake"));
        assert!(SpawnChoice::parse(&terms(&["colour=red"])).unwrap_err().contains("Unknown term 'colour=red'"));
    }

    #[test]
    fn term_lists_compare_without_order() {
        assert!(same_terms(&terms(&["backend=qwen", "model=x"]), &terms(&["model=x", "backend=qwen"])));
        assert!(!same_terms(&terms(&["backend=qwen"]), &terms(&["backend=qwen", "model=x"])));
        assert!(same_terms(&[], &[]));
    }
}
