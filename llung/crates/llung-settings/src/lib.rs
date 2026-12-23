//! The settings file `<config dir>/settings.json`: one JSON object
//! holding the options of every llung crate.
//!
//! A setting resolves, first match wins:
//!
//!   1. its environment variable, when it has one that is set and not
//!      blank
//!   2. its value in the file
//!   3. none: the caller applies its default
//!
//! The file is read only after [`init`]; until then only the
//! environment answers. It is read again when it changes on disk.
//! Entries that are not in [`keys::ALL`] are kept on save.

use serde_json::{Map, Value};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, RwLock, RwLockWriteGuard};
use std::time::{Duration, Instant, SystemTime};

pub mod keys;

/// The llung config directory: `$LLUNG_CONFIG_DIR`, else
/// `$XDG_CONFIG_HOME/llung`, else `~/.config/llung`. `None` when none
/// of the three variables is set.
pub fn config_dir() -> Option<PathBuf> {
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    env("LLUNG_CONFIG_DIR")
        .or_else(|| env("XDG_CONFIG_HOME").map(|c| c.join("llung")))
        .or_else(|| env("HOME").map(|h| h.join(".config").join("llung")))
}

// ----------------------------------------------------------------- store

/// A settings file and its contents. Without a path it holds its
/// entries in memory only.
#[derive(Debug, Default)]
pub struct Store {
    path: Option<PathBuf>,
    data: Map<String, Value>,
    /// Modification time and length of the file as last read.
    stamp: Option<(SystemTime, u64)>,
    load_error: Option<String>,
}

fn stamp(path: &Path) -> Option<(SystemTime, u64)> {
    let meta = std::fs::metadata(path).ok()?;
    Some((meta.modified().ok()?, meta.len()))
}

/// The JSON object in the file at `path`. A missing file is an empty
/// object.
fn read_file(path: &Path) -> Result<Map<String, Value>, String> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Map::new()),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    match serde_json::from_str::<Value>(&text) {
        Ok(Value::Object(map)) => Ok(map),
        Ok(_) => Err(format!("{}: expected a JSON object", path.display())),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// Write `data` to `path` through a temporary file and a rename.
fn write_file(path: &Path, data: &Map<String, Value>) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let mut json = serde_json::to_string_pretty(data).map_err(|e| e.to_string())?;
    json.push('\n');
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, json).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
}

/// The value at dotted `name` in `map`.
fn lookup<'a>(map: &'a Map<String, Value>, name: &str) -> Option<&'a Value> {
    let mut parts = name.split('.');
    let mut value = map.get(parts.next()?)?;
    for part in parts {
        value = value.as_object()?.get(part)?;
    }
    Some(value)
}

/// Put `value` at dotted `name` in `map`, or remove the entry there.
/// Objects on the way are created as needed and removed when left
/// empty.
fn assign(map: &mut Map<String, Value>, name: &str, value: Option<Value>) {
    let Some((head, rest)) = name.split_once('.') else {
        match value {
            Some(value) => map.insert(name.to_string(), value),
            None => map.remove(name),
        };
        return;
    };
    if value.is_none() && !map.get(head).is_some_and(Value::is_object) {
        return;
    }
    let entry = map.entry(head.to_string()).or_insert(Value::Null);
    if !entry.is_object() {
        *entry = Value::Object(Map::new());
    }
    let emptied = entry.as_object_mut().is_some_and(|child| {
        assign(child, rest, value);
        child.is_empty()
    });
    if emptied {
        map.remove(head);
    }
}

impl Store {
    /// The store for the file at `path`, read now. A missing file is
    /// an empty store; a file that cannot be read or is not a JSON
    /// object is an empty store with [`Store::load_error`] set.
    pub fn open(path: &Path) -> Self {
        let mut store = Self { path: Some(path.to_path_buf()), ..Self::default() };
        store.load();
        store
    }

    fn load(&mut self) {
        let Some(path) = &self.path else { return };
        self.stamp = stamp(path);
        match read_file(path) {
            Ok(data) => {
                self.data = data;
                self.load_error = None;
            }
            Err(e) => {
                self.data = Map::new();
                self.load_error = Some(e);
            }
        }
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Why the file could not be read, when it could not.
    pub fn load_error(&self) -> Option<&str> {
        self.load_error.as_deref()
    }

    /// The value at dotted `name` (`modelServer.url`).
    pub fn get(&self, name: &str) -> Option<&Value> {
        lookup(&self.data, name)
    }

    /// Read the file again when its modification time or length differ
    /// from the last read.
    pub fn refresh(&mut self) {
        let changed = self.path.as_deref().is_some_and(|path| stamp(path) != self.stamp);
        if changed {
            self.load();
        }
    }

    /// Apply `edit` to the settings and save them. With a file, `edit`
    /// runs on the file's contents as they are on disk now. Refuses,
    /// changing nothing, when the file exists but cannot be read as a
    /// JSON object.
    pub fn update(&mut self, edit: impl FnOnce(&mut Map<String, Value>)) -> Result<(), String> {
        let Some(path) = self.path.clone() else {
            edit(&mut self.data);
            return Ok(());
        };
        let mut data = read_file(&path).map_err(|e| format!("{e} — fix or remove the file; nothing was saved"))?;
        edit(&mut data);
        write_file(&path, &data)?;
        self.data = data;
        self.stamp = stamp(&path);
        self.load_error = None;
        Ok(())
    }

    /// Save `value` at dotted `name`; `None` removes the entry.
    pub fn set(&mut self, name: &str, value: Option<Value>) -> Result<(), String> {
        self.update(|data| assign(data, name, value))
    }
}

// ---------------------------------------------------------------- global

/// How long a lookup trusts the last check of the file for changes.
const RECHECK: Duration = Duration::from_millis(500);

struct Global {
    store: Store,
    checked: Instant,
}

static GLOBAL: LazyLock<RwLock<Global>> =
    LazyLock::new(|| RwLock::new(Global { store: Store::default(), checked: Instant::now() }));

fn global_mut() -> RwLockWriteGuard<'static, Global> {
    GLOBAL.write().unwrap_or_else(|e| e.into_inner())
}

/// Start reading `settings.json` in [`config_dir`]. Does nothing when a
/// file is already being read, or when there is no config directory.
pub fn init() {
    let mut global = global_mut();
    if global.store.path.is_some() {
        return;
    }
    if let Some(dir) = config_dir() {
        global.store = Store::open(&dir.join("settings.json"));
        global.checked = Instant::now();
    }
}

/// Read the settings file at `path` from now on.
pub fn init_at(path: &Path) {
    let mut global = global_mut();
    global.store = Store::open(path);
    global.checked = Instant::now();
}

/// Run `f` on the process's store, after re-reading a changed file.
fn read<R>(f: impl FnOnce(&Store) -> R) -> R {
    {
        let global = GLOBAL.read().unwrap_or_else(|e| e.into_inner());
        if global.store.path.is_none() || global.checked.elapsed() < RECHECK {
            return f(&global.store);
        }
    }
    let mut global = global_mut();
    global.store.refresh();
    global.checked = Instant::now();
    f(&global.store)
}

/// The settings file being read, if [`init`] found one to read.
pub fn file() -> Option<PathBuf> {
    read(|store| store.path().map(Path::to_path_buf))
}

/// Why the settings file could not be read, when it could not.
pub fn load_error() -> Option<String> {
    read(|store| store.load_error().map(str::to_string))
}

/// The file's value at dotted `name`.
pub fn get(name: &str) -> Option<Value> {
    read(|store| store.get(name).cloned())
}

/// Save `value` at dotted `name`; `None` removes the entry. See
/// [`Store::update`].
pub fn set(name: &str, value: Option<Value>) -> Result<(), String> {
    global_mut().store.set(name, value)
}

/// Save several entries in one write: each `(name, value)` as in
/// [`set`].
pub fn set_all(entries: Vec<(&str, Option<Value>)>) -> Result<(), String> {
    global_mut().store.update(|data| {
        for (name, value) in entries {
            assign(data, name, value);
        }
    })
}

// ------------------------------------------------------------------ keys

/// What a setting holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Text,
    /// A non-negative integer.
    Number,
    /// `true` or `false`.
    Flag,
    /// A list of strings: a JSON array in the file, comma-separated in
    /// the environment.
    List,
}

/// One setting: where it lives in the file and which environment
/// variable overrides it.
#[derive(Debug, PartialEq, Eq)]
pub struct Key {
    /// Dotted path in the file (`modelServer.url`).
    pub name: &'static str,
    pub env: Option<&'static str>,
    pub kind: Kind,
    /// One line: what the setting does and its default.
    pub about: &'static str,
}

/// Where a setting's value comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Env(&'static str),
    File,
}

impl Source {
    pub fn label(&self) -> String {
        match self {
            Source::Env(var) => format!("env {var}"),
            Source::File => "saved".to_string(),
        }
    }
}

fn non_blank(s: &str) -> Option<String> {
    let s = s.trim();
    (!s.is_empty()).then(|| s.to_string())
}

/// `1`, `true`, `on`, `yes` or `0`, `false`, `off`, `no`, in any case.
pub fn parse_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

/// The non-blank, trimmed items of a comma-separated list.
pub fn split_list(raw: &str) -> Vec<String> {
    raw.split(',').filter_map(non_blank).collect()
}

fn text_of(value: &Value) -> Option<String> {
    match value {
        Value::String(s) => non_blank(s),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn number_of(value: &Value) -> Option<u64> {
    match value {
        Value::Number(n) => n.as_u64(),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

fn flag_of(value: &Value) -> Option<bool> {
    match value {
        Value::Bool(b) => Some(*b),
        Value::String(s) => parse_flag(s),
        _ => None,
    }
}

fn list_of(value: &Value) -> Option<Vec<String>> {
    let list: Vec<String> = match value {
        Value::Array(items) => items.iter().filter_map(text_of).collect(),
        Value::String(s) => split_list(s),
        _ => return None,
    };
    (!list.is_empty()).then_some(list)
}

impl Key {
    /// The environment variable's value, when it is set and not blank.
    fn from_env(&self) -> Option<String> {
        std::env::var(self.env?).ok().as_deref().and_then(non_blank)
    }

    /// The file's value, whatever its type.
    pub fn saved(&self) -> Option<Value> {
        get(self.name)
    }

    /// The file's value as text.
    pub fn saved_text(&self) -> Option<String> {
        self.saved().as_ref().and_then(text_of)
    }

    /// The file's value as a number.
    pub fn saved_number(&self) -> Option<u64> {
        self.saved().as_ref().and_then(number_of)
    }

    /// The file's value as a list.
    pub fn saved_list(&self) -> Option<Vec<String>> {
        self.saved().as_ref().and_then(list_of)
    }

    /// The setting as text, from the environment or the file.
    pub fn text(&self) -> Option<String> {
        self.from_env().or_else(|| self.saved_text())
    }

    /// The setting as a number. An environment value that is not a
    /// number is passed over for the file's.
    pub fn number(&self) -> Option<u64> {
        self.from_env().and_then(|v| v.parse().ok()).or_else(|| self.saved_number())
    }

    /// The setting as a flag. An environment value [`parse_flag`] does
    /// not know is passed over for the file's.
    pub fn flag(&self) -> Option<bool> {
        self.from_env()
            .and_then(|v| parse_flag(&v))
            .or_else(|| self.saved().as_ref().and_then(flag_of))
    }

    /// The setting as a list. An environment value without items is
    /// passed over for the file's.
    pub fn list(&self) -> Option<Vec<String>> {
        self.from_env()
            .map(|v| split_list(&v))
            .filter(|l| !l.is_empty())
            .or_else(|| self.saved_list())
    }

    /// The value as it resolves now, as text, and where it comes from.
    /// `None` when neither the environment nor the file gives a value
    /// of this key's [`Kind`].
    pub fn resolved(&self) -> Option<(String, Source)> {
        let shown = |source: Option<Value>| -> Option<String> {
            let value = source?;
            match self.kind {
                Kind::Text => text_of(&value),
                Kind::Number => number_of(&value).map(|n| n.to_string()),
                Kind::Flag => flag_of(&value).map(|b| b.to_string()),
                Kind::List => list_of(&value).map(|l| l.join(", ")),
            }
        };
        if let Some(var) = self.env {
            if let Some(value) = shown(self.from_env().map(Value::String)) {
                return Some((value, Source::Env(var)));
            }
        }
        shown(self.saved()).map(|value| (value, Source::File))
    }

    /// `raw` as a file value of this key's [`Kind`]. List items are
    /// separated by commas or whitespace.
    pub fn parse(&self, raw: &str) -> Result<Value, String> {
        let raw = raw.trim();
        match self.kind {
            Kind::Text => non_blank(raw).map(Value::String).ok_or_else(|| "a value is required".to_string()),
            Kind::Number => raw
                .parse::<u64>()
                .map(Value::from)
                .map_err(|_| format!("'{raw}' is not a non-negative whole number")),
            Kind::Flag => parse_flag(raw).map(Value::Bool).ok_or_else(|| format!("'{raw}' is not on or off")),
            Kind::List => {
                let items: Vec<Value> = raw
                    .split(|c: char| c == ',' || c.is_whitespace())
                    .filter_map(non_blank)
                    .map(Value::String)
                    .collect();
                if items.is_empty() {
                    return Err("at least one item is required".into());
                }
                Ok(Value::Array(items))
            }
        }
    }

    /// Save `value` for this key; `None` removes it from the file.
    pub fn save(&self, value: Option<Value>) -> Result<(), String> {
        set(self.name, value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn temp(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("llung-settings-store-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("settings.json")
    }

    #[test]
    fn a_missing_file_is_empty_and_set_creates_it() {
        let path = temp("missing");
        let mut store = Store::open(&path);
        assert!(store.load_error().is_none());
        assert_eq!(store.get("theme"), None);

        store.set("modelServer.url", Some(json!("http://localhost:1234/v1"))).unwrap();
        store.set("theme", Some(json!("dark"))).unwrap();
        let reopened = Store::open(&path);
        assert_eq!(reopened.get("modelServer.url"), Some(&json!("http://localhost:1234/v1")));
        assert_eq!(reopened.get("theme"), Some(&json!("dark")));
        assert_eq!(reopened.get("modelServer.url.deeper"), None);
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    #[test]
    fn unknown_entries_survive_and_emptied_objects_are_removed() {
        let path = temp("unknown");
        std::fs::write(&path, r#"{"future": {"x": 1}, "web": {"fetchAllow": ["a.org"]}}"#).unwrap();
        let mut store = Store::open(&path);
        store.set("web.downloadAllow", Some(json!(["b.org"]))).unwrap();
        store.set("web.fetchAllow", None).unwrap();
        store.set("web.downloadAllow", None).unwrap();
        // Removing an entry that is not there changes nothing.
        store.set("agent.contextBudget", None).unwrap();

        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), json!({"future": {"x": 1}}));
        assert!(text.ends_with('\n'));
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    #[test]
    fn an_invalid_file_reports_and_is_not_overwritten() {
        let path = temp("invalid");
        std::fs::write(&path, "{ nope").unwrap();
        let mut store = Store::open(&path);
        assert!(store.load_error().is_some());
        assert_eq!(store.get("theme"), None);
        assert!(store.set("theme", Some(json!("dark"))).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{ nope");

        std::fs::write(&path, "[1]").unwrap();
        assert!(Store::open(&path).load_error().unwrap().contains("object"));
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    #[test]
    fn refresh_picks_up_an_edited_file_and_update_keeps_outside_changes() {
        let path = temp("refresh");
        let mut store = Store::open(&path);
        store.set("theme", Some(json!("dark"))).unwrap();

        std::fs::write(&path, r#"{"theme": "light/dark", "graphics": "kitty"}"#).unwrap();
        store.refresh();
        assert_eq!(store.get("theme"), Some(&json!("light/dark")));

        // An edit made on disk after the last read is not lost by a save.
        std::fs::write(&path, r#"{"theme": "light/dark", "graphics": "halfblocks", "x": 1}"#).unwrap();
        store.set("theme", Some(json!("dark"))).unwrap();
        assert_eq!(store.get("graphics"), Some(&json!("halfblocks")));
        assert_eq!(Store::open(&path).get("x"), Some(&json!(1)));
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    #[test]
    fn a_store_without_a_file_keeps_entries_in_memory() {
        let mut store = Store::default();
        store.set("agent.maxToolSteps", Some(json!(12))).unwrap();
        assert_eq!(store.get("agent.maxToolSteps"), Some(&json!(12)));
        assert_eq!(store.path(), None);
    }

    #[test]
    fn values_convert_by_kind() {
        assert_eq!(text_of(&json!("  x ")), Some("x".into()));
        assert_eq!(text_of(&json!(" ")), None);
        assert_eq!(text_of(&json!(4)), Some("4".into()));
        assert_eq!(number_of(&json!(90)), Some(90));
        assert_eq!(number_of(&json!("90")), Some(90));
        assert_eq!(number_of(&json!(-1)), None);
        assert_eq!(flag_of(&json!(true)), Some(true));
        assert_eq!(flag_of(&json!("off")), Some(false));
        assert_eq!(flag_of(&json!("maybe")), None);
        assert_eq!(list_of(&json!(["a", " ", "b"])), Some(vec!["a".into(), "b".into()]));
        assert_eq!(list_of(&json!("a, b,")), Some(vec!["a".into(), "b".into()]));
        assert_eq!(list_of(&json!([])), None);
    }

    #[test]
    fn parse_checks_the_kind() {
        let key = |kind| Key { name: "t", env: None, kind, about: "" };
        assert_eq!(key(Kind::Text).parse(" dark "), Ok(json!("dark")));
        assert!(key(Kind::Text).parse("  ").is_err());
        assert_eq!(key(Kind::Number).parse("3600"), Ok(json!(3600)));
        assert!(key(Kind::Number).parse("1h").is_err());
        assert_eq!(key(Kind::Flag).parse("on"), Ok(json!(true)));
        assert!(key(Kind::Flag).parse("2").is_err());
        assert_eq!(key(Kind::List).parse("a.org, b.org c.org"), Ok(json!(["a.org", "b.org", "c.org"])));
        assert!(key(Kind::List).parse(" , ").is_err());
    }

    /// The one test that touches the process's store and environment.
    #[test]
    fn the_environment_wins_over_the_file_and_blank_counts_as_unset() {
        const TEXT: Key = Key { name: "t.text", env: Some("LLUNG_SETTINGS_TEST_TEXT"), kind: Kind::Text, about: "" };
        const NUMBER: Key =
            Key { name: "t.number", env: Some("LLUNG_SETTINGS_TEST_NUMBER"), kind: Kind::Number, about: "" };
        const LIST: Key = Key { name: "t.list", env: Some("LLUNG_SETTINGS_TEST_LIST"), kind: Kind::List, about: "" };
        const FLAG: Key = Key { name: "t.flag", env: None, kind: Kind::Flag, about: "" };
        let set_env = |key: &Key, value: &str| unsafe { std::env::set_var(key.env.unwrap(), value) };

        // Before `init_at`: no file, the environment alone answers.
        set_env(&TEXT, "early");
        assert_eq!(TEXT.text(), Some("early".into()));
        assert_eq!(NUMBER.number(), None);

        let path = temp("global");
        std::fs::write(&path, r#"{"t": {"text": "saved", "number": 7, "list": ["a"], "flag": true}}"#).unwrap();
        init_at(&path);
        assert_eq!(file(), Some(path.clone()));

        set_env(&TEXT, " env ");
        assert_eq!(TEXT.text(), Some("env".into()));
        assert_eq!(TEXT.resolved(), Some(("env".into(), Source::Env("LLUNG_SETTINGS_TEST_TEXT"))));
        assert_eq!(TEXT.saved_text(), Some("saved".into()));
        set_env(&TEXT, "  ");
        assert_eq!(TEXT.resolved(), Some(("saved".into(), Source::File)));

        // An environment value of the wrong kind falls through.
        set_env(&NUMBER, "many");
        assert_eq!(NUMBER.number(), Some(7));
        assert_eq!(NUMBER.resolved(), Some(("7".into(), Source::File)));
        set_env(&NUMBER, "9");
        assert_eq!(NUMBER.number(), Some(9));

        set_env(&LIST, "x, y");
        assert_eq!(LIST.list(), Some(vec!["x".into(), "y".into()]));
        set_env(&LIST, ",");
        assert_eq!(LIST.list(), Some(vec!["a".into()]));
        assert_eq!(FLAG.flag(), Some(true));

        FLAG.save(None).unwrap();
        assert_eq!(FLAG.flag(), None);
        set_all(vec![("t.text", None), ("t.number", Some(json!(8)))]).unwrap();
        set_env(&NUMBER, "");
        assert_eq!(NUMBER.number(), Some(8));
        assert_eq!(TEXT.resolved(), None);
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }
}
