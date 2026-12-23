// crates/agent/src/settings.rs
//
// Machine-local runtime settings: the local model server (base URL,
// model id, tool-call format), the evaluation timeout, the web
// allowlists and the directories interpreters are looked up in.
//
// They are entries of the settings file (`llung_settings`) and resolve
// as every setting does, at every lookup: environment variable, then
// the file, then the caller's default.
//
// Interpreter directories have no environment form. The saved list is
// searched before PATH, for the interpreter names only
// (`sandbox::closure::INTERPRETERS`).

use llung_settings::{keys, Key};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub use agent_api::settings::{Change, InterpreterDir, Origin, Value, View};

use crate::sandbox::closure::INTERPRETERS;

/// The runtime settings as the settings file holds them. Also the
/// shape of a `runtime.json` (see [`adopt_runtime_file`]).
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct Saved {
    #[serde(default)]
    pub model_server_url: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub tool_protocol: Option<String>,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    #[serde(default)]
    pub interpreter_dirs: Vec<PathBuf>,
    #[serde(default)]
    pub fetch_allow: Vec<String>,
    #[serde(default)]
    pub download_allow: Vec<String>,
}

impl Saved {
    /// The values in the `runtime.json` at `path`. A missing file is
    /// the default (nothing saved).
    pub fn load(path: &Path) -> Result<Self, String> {
        match std::fs::read_to_string(path) {
            Ok(text) => serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    }

    /// What the settings file holds now.
    fn current() -> Self {
        Self {
            model_server_url: keys::MODEL_SERVER_URL.saved_text(),
            model: keys::MODEL_SERVER_MODEL.saved_text(),
            tool_protocol: keys::TOOL_PROTOCOL.saved_text(),
            timeout_secs: keys::REPL_TIMEOUT.saved_number(),
            interpreter_dirs: keys::INTERPRETERS
                .saved_list()
                .unwrap_or_default()
                .into_iter()
                .map(PathBuf::from)
                .collect(),
            fetch_allow: keys::FETCH_ALLOW.saved_list().unwrap_or_default(),
            download_allow: keys::DOWNLOAD_ALLOW.saved_list().unwrap_or_default(),
        }
    }

    /// Each value as its settings-file entry; an unset value or an
    /// empty list is `None`.
    fn entries(&self) -> Vec<(&'static Key, Option<serde_json::Value>)> {
        use serde_json::Value as Json;
        let text = |v: &Option<String>| v.clone().map(Json::String);
        let list = |v: &[String]| (!v.is_empty()).then(|| Json::from(v.to_vec()));
        let dirs: Vec<String> = self.interpreter_dirs.iter().map(|d| d.display().to_string()).collect();
        vec![
            (&keys::MODEL_SERVER_URL, text(&self.model_server_url)),
            (&keys::MODEL_SERVER_MODEL, text(&self.model)),
            (&keys::TOOL_PROTOCOL, text(&self.tool_protocol)),
            (&keys::REPL_TIMEOUT, self.timeout_secs.map(Json::from)),
            (&keys::INTERPRETERS, list(&dirs)),
            (&keys::FETCH_ALLOW, list(&self.fetch_allow)),
            (&keys::DOWNLOAD_ALLOW, list(&self.download_allow)),
        ]
    }

    /// The entries of `self` that differ from `before`'s.
    fn changed_since(&self, before: &Self) -> Vec<(&'static str, Option<serde_json::Value>)> {
        self.entries()
            .into_iter()
            .zip(before.entries())
            .filter(|(now, was)| now.1 != was.1)
            .map(|((key, value), _)| (key.name, value))
            .collect()
    }

    /// Validate `change` and apply it. Relative interpreter paths
    /// resolve against `base`. Returns one line describing what changed
    /// (`None` when the value was already that) and any warnings.
    fn apply(&mut self, change: Change, base: &Path) -> Result<(Option<String>, Vec<String>), String> {
        let mut warnings = Vec::new();
        let before = self.clone();
        let line = match change {
            Change::ServerUrl(None) => {
                self.model_server_url = None;
                "model server: saved URL removed".to_string()
            }
            Change::ServerUrl(Some(raw)) => {
                let url = normalize_url(&raw)?;
                if !url.ends_with("/v1") {
                    warnings.push(format!(
                        "{url} does not end in /v1 — requests go to {url}/models and \
                         {url}/chat/completions"
                    ));
                }
                self.model_server_url = Some(url.clone());
                format!("model server: {url}")
            }
            Change::Model(None) => {
                self.model = None;
                "model: saved id removed".to_string()
            }
            Change::Model(Some(raw)) => {
                let id = raw.trim().to_string();
                if id.is_empty() {
                    return Err("a model id is required".into());
                }
                self.model = Some(id.clone());
                format!("model: {id}")
            }
            Change::ToolProtocol(None) => {
                self.tool_protocol = None;
                "tool protocol: saved value removed".to_string()
            }
            Change::ToolProtocol(Some(raw)) => {
                let name = raw.trim().to_ascii_lowercase();
                if crate::tools::ToolProtocol::parse(&name).is_none() {
                    return Err(format!("unknown tool protocol '{name}' — line | xml | hermes"));
                }
                self.tool_protocol = Some(name.clone());
                format!("tool protocol: {name}")
            }
            Change::Timeout(None) => {
                self.timeout_secs = None;
                "evaluation timeout: saved value removed".to_string()
            }
            Change::Timeout(Some(secs)) => {
                if secs == 0 || secs > 7 * 24 * 3600 {
                    return Err("timeout must be between 1 second and 7 days".into());
                }
                self.timeout_secs = Some(secs);
                format!("evaluation timeout: {}", fmt_duration(secs))
            }
            Change::AddInterpreter(raw) => {
                let dir = interpreter_dir(&raw, base)?;
                if !self.interpreter_dirs.contains(&dir) {
                    self.interpreter_dirs.push(dir.clone());
                }
                format!("interpreter directory added: {}", dir.display())
            }
            Change::RemoveInterpreter(raw) => {
                let wanted = absolutize(&raw, base);
                // The spellings `AddInterpreter` accepts: the directory,
                // a venv root, an interpreter binary.
                let mut candidates = vec![wanted.clone(), wanted.join("bin")];
                let names_binary = wanted
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| INTERPRETERS.contains(&n));
                if let Some(parent) = wanted.parent().filter(|_| names_binary) {
                    candidates.push(parent.to_path_buf());
                }
                let found = self.interpreter_dirs.iter().position(|saved| {
                    candidates
                        .iter()
                        .any(|c| c == saved || c.canonicalize().is_ok_and(|c| &c == saved))
                });
                let Some(index) = found else {
                    return Err(format!("{} is not a saved interpreter directory", wanted.display()));
                };
                let dir = self.interpreter_dirs.remove(index);
                format!("interpreter directory removed: {}", dir.display())
            }
            Change::FetchAllow(list) => {
                self.fetch_allow = list.clone();
                if list.is_empty() {
                    "fetch allowlist: cleared".to_string()
                } else {
                    format!("fetch allowlist: {}", list.join(","))
                }
            }
            Change::DownloadAllow(list) => {
                self.download_allow = list.clone();
                if list.is_empty() {
                    "download allowlist: cleared".to_string()
                } else {
                    format!("download allowlist: {}", list.join(","))
                }
            }
        };
        Ok(((*self != before).then_some(line), warnings))
    }
}

/// `3700` -> "1h 1m"; `90` -> "1m 30s"; `45` -> "45s".
fn fmt_duration(secs: u64) -> String {
    let (h, m, s) = (secs / 3600, (secs % 3600) / 60, secs % 60);
    match (h, m, s) {
        (0, 0, _) => format!("{s}s"),
        (0, _, 0) => format!("{m}m"),
        (0, _, _) => format!("{m}m {s}s"),
        (_, _, 0) => format!("{h}h {m}m"),
        _ => format!("{h}h {m}m {s}s"),
    }
}

/// Trimmed, without a trailing `/`. Refuses anything but http(s) with a
/// host.
fn normalize_url(raw: &str) -> Result<String, String> {
    let url = raw.trim().trim_end_matches('/');
    let rest = url.strip_prefix("http://").or_else(|| url.strip_prefix("https://"));
    match rest {
        Some(rest) if !rest.is_empty() && !rest.starts_with('/') => Ok(url.to_string()),
        _ => Err(format!("'{}' is not an http:// or https:// URL", raw.trim())),
    }
}

/// `~`-expanded and absolute (relative to `base`).
fn absolutize(raw: &str, base: &Path) -> PathBuf {
    let p = PathBuf::from(shellexpand::tilde(raw.trim()).as_ref());
    if p.is_absolute() { p } else { base.join(p) }
}

/// Split comma-separated hosts, trim, lowercase, strip leading dot.
fn parse_allow(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(|h| h.trim().trim_start_matches('.').to_ascii_lowercase())
        .filter(|h| !h.is_empty())
        .collect()
}

fn holds_interpreter(dir: &Path) -> bool {
    INTERPRETERS.iter().any(|name| dir.join(name).is_file())
}

/// The canonical directory holding the interpreters `raw` names: `raw`
/// itself, its `bin` subdirectory (a venv root), or its parent (an
/// interpreter binary). Refuses a path that holds no interpreter.
fn interpreter_dir(raw: &str, base: &Path) -> Result<PathBuf, String> {
    if raw.trim().is_empty() {
        return Err("a venv, a bin directory or an interpreter is required".into());
    }
    let path = absolutize(raw, base);
    let dir = if path.is_file() {
        path.parent().map(Path::to_path_buf).unwrap_or_default()
    } else if holds_interpreter(&path.join("bin")) {
        path.join("bin")
    } else {
        path.clone()
    };
    if !dir.is_dir() {
        return Err(format!("{} does not exist", path.display()));
    }
    if !holds_interpreter(&dir) {
        return Err(format!(
            "no interpreter ({}) in {}",
            INTERPRETERS.join(", "),
            dir.display()
        ));
    }
    dir.canonicalize().map_err(|e| format!("{}: {e}", dir.display()))
}

/// Base URL of the local model server, when the environment or the
/// settings file name one.
pub fn model_server_url() -> Option<String> {
    keys::MODEL_SERVER_URL.text()
}

/// Model id for the local model server, when the environment or the
/// settings file name one.
pub fn model() -> Option<String> {
    keys::MODEL_SERVER_MODEL.text()
}

/// Tool-call format name, when the environment or the settings file
/// name one.
pub fn tool_protocol() -> Option<String> {
    keys::TOOL_PROTOCOL.text()
}

/// Operator cap on one repl / gpu:torch / cad evaluation, in seconds.
/// Read at EVERY evaluation (no restart needed); `None` = the
/// interpreter's built-in cap (120 s repl, 900 s gpu:torch, 600 s cad).
pub fn timeout_secs() -> Option<u64> {
    keys::REPL_TIMEOUT.number().filter(|s| *s > 0)
}

/// Fetch allowlist (hosts suffix-matched; `*` = any public host).
pub fn fetch_allow() -> Vec<String> {
    parse_allow(&keys::FETCH_ALLOW.list().unwrap_or_default().join(","))
}

/// Download allowlist (hosts suffix-matched; `*` = any public host).
pub fn download_allow() -> Vec<String> {
    parse_allow(&keys::DOWNLOAD_ALLOW.list().unwrap_or_default().join(","))
}

/// Saved directories searched for interpreters before PATH.
pub fn interpreter_dirs() -> Vec<PathBuf> {
    Saved::current().interpreter_dirs
}

/// The settings as they resolve now.
pub fn view() -> View {
    let value = |key: &Key, fallback: &str| {
        let fallback = fallback.to_string();
        match key.resolved() {
            Some((v, llung_settings::Source::Env(var))) => {
                Value { value: Some(v), origin: Origin::Env(var.into()), fallback }
            }
            Some((v, llung_settings::Source::File)) => Value { value: Some(v), origin: Origin::Saved, fallback },
            None => Value { value: None, origin: Origin::Default, fallback },
        }
    };
    View {
        server_url: value(&keys::MODEL_SERVER_URL, &crate::interface::llama_base_url_from(None)),
        model: value(&keys::MODEL_SERVER_MODEL, "the first model the server lists"),
        tool_protocol: value(&keys::TOOL_PROTOCOL, "from the model's chat template"),
        timeout: value(&keys::REPL_TIMEOUT, "per interpreter: 120s repl · 900s gpu:torch · 600s cad"),
        fetch_allow: value(&keys::FETCH_ALLOW, "any public host"),
        download_allow: value(&keys::DOWNLOAD_ALLOW, "any public host"),
        interpreter_dirs: interpreter_dirs()
            .iter()
            .map(|dir| InterpreterDir { path: dir.display().to_string(), missing: !dir.is_dir() })
            .collect(),
        load_error: llung_settings::load_error(),
    }
}

fn describe_value(label: &str, value: &Value) -> String {
    match (&value.value, &value.origin) {
        (Some(v), Origin::Env(var)) => format!("{label}{v}  (env {var})"),
        (Some(v), _) => format!("{label}{v}  (saved)"),
        (None, _) => format!("{label}{}  (default)", value.fallback),
    }
}

/// One line per setting with its value and source, then a warning line
/// when the settings file could not be read.
pub fn describe() -> Vec<String> {
    let view = view();
    let mut lines = vec![
        describe_value("model server   ", &view.server_url),
        describe_value("model          ", &view.model),
        describe_value("tool protocol  ", &view.tool_protocol),
        describe_value("eval timeout   ", &view.timeout),
        describe_value("fetch allow    ", &view.fetch_allow),
        describe_value("download allow ", &view.download_allow),
    ];
    if view.interpreter_dirs.is_empty() {
        lines.push("interpreters   found on PATH  (default)".into());
    }
    for dir in &view.interpreter_dirs {
        let missing = if dir.missing { "  ✗ missing" } else { "" };
        lines.push(format!("interpreters   {}  (saved){missing}", dir.path));
    }
    if let Some(err) = &view.load_error {
        lines.push(format!("⚠ could not read the saved settings: {err}"));
    }
    lines
}

/// What a change did.
pub struct Report {
    /// One line per value that changed; empty when nothing did.
    pub changes: Vec<String>,
    pub warnings: Vec<String>,
}

/// Apply an operator change and save it. Model-server values reach
/// agents spawned afterwards; interpreter directories reach interpreter
/// sessions started afterwards.
pub fn change(change: Change) -> Result<Report, String> {
    let shadow = match &change {
        Change::ServerUrl(Some(_)) => keys::MODEL_SERVER_URL.env,
        Change::Model(Some(_)) => keys::MODEL_SERVER_MODEL.env,
        Change::ToolProtocol(Some(_)) => keys::TOOL_PROTOCOL.env,
        Change::Timeout(Some(_)) => keys::REPL_TIMEOUT.env,
        Change::FetchAllow(list) if !list.is_empty() => keys::FETCH_ALLOW.env,
        Change::DownloadAllow(list) if !list.is_empty() => keys::DOWNLOAD_ALLOW.env,
        _ => None,
    };
    let base = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/"));
    // One change at a time: read the file's values, apply, write back.
    static CHANGING: Mutex<()> = Mutex::new(());
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    let before = Saved::current();
    let mut saved = before.clone();
    let (line, mut warnings) = saved.apply(change, &base)?;
    let set_in_env = |var: &&str| std::env::var(var).is_ok_and(|v| !v.trim().is_empty());
    if let Some(var) = shadow.filter(set_in_env) {
        warnings.push(format!("{var} is set in the environment and wins over the saved value"));
    }
    if line.is_some() {
        llung_settings::set_all(saved.changed_since(&before)).map_err(|e| format!("not saved: {e}"))?;
    }
    Ok(Report { changes: line.into_iter().collect(), warnings })
}

/// Move the values of the `runtime.json` beside the settings file into
/// the settings file, for the entries the settings file does not hold,
/// then rename it to `runtime.json.migrated`. Returns one line saying
/// what happened; `None` when there is no such file to move.
pub fn adopt_runtime_file() -> Option<String> {
    let old = llung_settings::file()?.with_file_name("runtime.json");
    if !old.is_file() {
        return None;
    }
    let moved = (|| {
        let legacy = Saved::load(&old)?;
        let held = Saved::current().entries();
        let adopt: Vec<_> = legacy
            .entries()
            .into_iter()
            .zip(held)
            .filter(|(from_old, held)| from_old.1.is_some() && held.1.is_none())
            .map(|((key, value), _)| (key.name, value))
            .collect();
        let count = adopt.len();
        llung_settings::set_all(adopt)?;
        let kept = old.with_extension("json.migrated");
        std::fs::rename(&old, &kept).map_err(|e| format!("{}: {e}", old.display()))?;
        Ok::<_, String>(format!(
            "moved {count} runtime setting(s) from {} into settings.json (old file kept as {})",
            old.display(),
            kept.display()
        ))
    })();
    Some(moved.unwrap_or_else(|e| format!("⚠ runtime.json not moved into settings.json: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir()
            .join(format!("llung-settings-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.canonicalize().unwrap()
    }

    fn venv(root: &Path) -> PathBuf {
        let bin = root.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::write(bin.join("python3"), "").unwrap();
        bin
    }

    #[test]
    fn urls_are_normalized_and_non_http_is_refused() {
        assert_eq!(normalize_url(" http://localhost:1234/v1/ ").unwrap(), "http://localhost:1234/v1");
        assert_eq!(normalize_url("https://host/v1").unwrap(), "https://host/v1");
        assert!(normalize_url("localhost:1234/v1").is_err());
        assert!(normalize_url("http://").is_err());
        assert!(normalize_url("file:///etc/passwd").is_err());
        assert!(normalize_url("").is_err());
    }

    #[test]
    fn server_values_set_reset_and_report_no_change() {
        let base = Path::new("/");
        let mut saved = Saved::default();
        let (line, warnings) =
            saved.apply(Change::ServerUrl(Some("http://localhost:1234/v1/".into())), base).unwrap();
        assert_eq!(line.as_deref(), Some("model server: http://localhost:1234/v1"));
        assert!(warnings.is_empty());
        assert_eq!(saved.model_server_url.as_deref(), Some("http://localhost:1234/v1"));

        let (line, _) =
            saved.apply(Change::ServerUrl(Some("http://localhost:1234/v1".into())), base).unwrap();
        assert_eq!(line, None, "same value is no change");

        let (_, warnings) =
            saved.apply(Change::ServerUrl(Some("http://localhost:11434".into())), base).unwrap();
        assert_eq!(warnings.len(), 1, "a base without /v1 is saved with a warning");

        saved.apply(Change::Model(Some(" qwen/qwen4 ".into())), base).unwrap();
        assert_eq!(saved.model.as_deref(), Some("qwen/qwen4"));
        assert!(saved.apply(Change::Model(Some("  ".into())), base).is_err());

        saved.apply(Change::ToolProtocol(Some("XML".into())), base).unwrap();
        assert_eq!(saved.tool_protocol.as_deref(), Some("xml"));
        assert!(saved.apply(Change::ToolProtocol(Some("yaml".into())), base).is_err());
        assert_eq!(saved.tool_protocol.as_deref(), Some("xml"), "a refused change leaves the value");

        saved.apply(Change::ServerUrl(None), base).unwrap();
        saved.apply(Change::Model(None), base).unwrap();
        saved.apply(Change::ToolProtocol(None), base).unwrap();
        assert_eq!(saved, Saved::default());
    }

    #[test]
    fn an_interpreter_is_accepted_as_venv_bin_dir_or_binary() {
        let root = temp_dir("interp");
        let bin = venv(&root.join("venv"));
        let base = Path::new("/");
        for given in [root.join("venv"), bin.clone(), bin.join("python3")] {
            assert_eq!(interpreter_dir(given.to_str().unwrap(), base).unwrap(), bin);
        }
        assert_eq!(interpreter_dir("venv", &root).unwrap(), bin, "relative to the base");

        let empty = root.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        assert!(interpreter_dir(empty.to_str().unwrap(), base).unwrap_err().contains("no interpreter"));
        assert!(interpreter_dir(root.join("absent").to_str().unwrap(), base)
            .unwrap_err()
            .contains("does not exist"));
        assert!(interpreter_dir(" ", base).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn interpreter_directories_add_once_and_remove_by_any_spelling() {
        let root = temp_dir("list");
        let bin = venv(&root.join("venv"));
        let base = Path::new("/");
        let mut saved = Saved::default();
        let venv_root = root.join("venv").to_str().unwrap().to_string();

        let (line, _) = saved.apply(Change::AddInterpreter(venv_root.clone()), base).unwrap();
        assert!(line.unwrap().ends_with(&bin.display().to_string()));
        let (line, _) = saved.apply(Change::AddInterpreter(bin.to_str().unwrap().into()), base).unwrap();
        assert_eq!(line, None, "the same directory is listed once");
        assert_eq!(saved.interpreter_dirs, vec![bin.clone()]);

        assert!(saved.apply(Change::RemoveInterpreter("/nowhere".into()), base).is_err());
        saved.apply(Change::RemoveInterpreter(venv_root), base).unwrap();
        assert!(saved.interpreter_dirs.is_empty());

        // A directory deleted after it was saved can still be removed.
        saved.interpreter_dirs.push(PathBuf::from("/gone/venv/bin"));
        saved.apply(Change::RemoveInterpreter("/gone/venv".into()), base).unwrap();
        assert!(saved.interpreter_dirs.is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_runtime_file_loads_and_a_missing_one_is_the_default() {
        let root = temp_dir("file");
        let path = root.join("runtime.json");
        assert_eq!(Saved::load(&path).unwrap(), Saved::default());
        std::fs::write(
            &path,
            r#"{"model_server_url": "http://localhost:1234/v1", "timeout_secs": 3600,
                "interpreter_dirs": ["/venv/bin"], "fetch_allow": ["github.com"]}"#,
        )
        .unwrap();
        let saved = Saved::load(&path).unwrap();
        assert_eq!(saved.model_server_url.as_deref(), Some("http://localhost:1234/v1"));
        assert_eq!(saved.timeout_secs, Some(3600));
        assert_eq!(saved.interpreter_dirs, vec![PathBuf::from("/venv/bin")]);
        assert_eq!(saved.fetch_allow, vec!["github.com".to_string()]);

        std::fs::write(&path, "{ not json").unwrap();
        assert!(Saved::load(&path).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn only_changed_values_become_settings_entries() {
        use serde_json::json;
        let before = Saved {
            model_server_url: Some("http://localhost:1234/v1".into()),
            tool_protocol: Some("xml".into()),
            fetch_allow: vec!["github.com".into()],
            ..Saved::default()
        };
        let mut after = before.clone();
        after.tool_protocol = None;
        after.timeout_secs = Some(90);
        after.interpreter_dirs.push(PathBuf::from("/venv/bin"));
        assert_eq!(
            after.changed_since(&before),
            vec![
                ("modelServer.toolProtocol", None),
                ("repl.timeoutSecs", Some(json!(90))),
                ("interpreters", Some(json!(["/venv/bin"]))),
            ]
        );
        assert!(before.changed_since(&before).is_empty());
    }
}
