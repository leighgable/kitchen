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
}
