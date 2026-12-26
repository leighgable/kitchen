//! Input-completion catalog (B1 slice 7): the picker DATA — `Item`,
//! `Completion`, the `/agent spawn` option pickers and the fuzzy file
//! finder — is a pure function of `(text, cursor)` and belongs to the
//! client; only `render_picker` (TUI) draws it.

use crate::spawn::SpawnDefaults;
use agent_api::config::BackendKind;

/// Max item rows the picker shows; the list scrolls a window around
/// the selection beyond this.
pub const MAX_VISIBLE: usize = 8;
/// Cap scanned directory entries (score+sort happens on at most this
/// many candidates; big directories stay cheap).
const SCAN_CAP: usize = 100;

/// One selectable entry in the picker.
#[derive(Clone, Debug)]
pub struct Item {
    /// Main text (model id, backend name, file name, …).
    pub label: String,
    /// Right-aligned annotation (endpoint, token budget, byte size, …).
    pub detail: String,
    /// Text substituted for the completed token on accept.
    pub replace: String,
    /// Directories and bare keys (`backend=`) keep the picker open to
    /// complete the next level; finished values close it.
    pub keep_open: bool,
}

/// The picker state for one completable token in the input buffer.
#[derive(Clone, Debug)]
pub struct Completion {
    /// Byte range of the input token that accepting replaces.
    pub replace_start: usize,
    pub replace_end: usize,
    /// Box title: the completion context (e.g. `spawn · model (kimi)`,
    /// or the directory being listed).
    pub title: String,
    pub items: Vec<Item>,
    pub selected: usize,
    /// Whether Enter accepts the selection. `false` for unsolicited
    /// suggestions (the option-key list on an empty token after a
    /// finished value): Enter then submits the line instead of
    /// appending `backend=`. Tab always accepts.
    pub enter_accepts: bool,
}

impl Completion {
    /// Taffy rows the popup node needs: a title border row + items.
    pub fn visible_rows(&self) -> usize {
        1 + self.items.len().min(MAX_VISIBLE)
    }

    /// Wrap-around selection movement (Up/Down while the picker is open).
    pub fn move_selection(&mut self, delta: isize) {
        let len = self.items.len();
        if len == 0 {
            return;
        }
        self.selected = (self.selected as isize + delta).rem_euclid(len as isize) as usize;
    }
}

/// Derive the picker for the buffer, or `None` when nothing is
/// completable. `dismissed_for` is the buffer text as of the last
/// Esc-dismissal: while the text is unchanged the picker stays hidden
/// (so a second Esc reaches the app's quit handler).
pub fn for_input(text: &str, cursor: usize, dismissed_for: &str) -> Option<Completion> {
    for_input_with_peers(text, cursor, dismissed_for, &[])
}

/// Same as [`for_input`], with known peers (`being_id`, display name,
/// relayed flag) available for `/invite` argument completion.
pub fn for_input_with_peers(
    text: &str,
    cursor: usize,
    dismissed_for: &str,
    peers: &[(String, String, Option<bool>)],
) -> Option<Completion> {
    for_input_in(text, cursor, dismissed_for, peers, &crate::local::listed_dirs)
}

/// [`for_input_with_peers`] with the source of the `rm` candidates
/// given: `listed(command)` returns the `(path, annotation)` pairs
/// `/rw`, `/data` or `/interpreters` currently lists.
fn for_input_in(
    text: &str,
    cursor: usize,
    dismissed_for: &str,
    peers: &[(String, String, Option<bool>)],
    listed: &dyn Fn(&str) -> Vec<(String, String)>,
) -> Option<Completion> {
    if text == dismissed_for || text.trim().is_empty() {
        return None;
    }
    let (start, end) = token_span(text, cursor);
    let token = &text[start..end];
    file_completion(text, token, start, end)
        .or_else(|| list_command_completion(text, token, start, end, listed))
        .or_else(|| invite_completion(text, token, start, end, peers))
        .or_else(|| spawn_completion(text, token, start, end, &SpawnDefaults::from_settings()))
        .or_else(|| compact_completion(text, token, start, end, &compact_defaults()))
        .or_else(|| settings_completion(text, token, start, end))
}

/// Every slash command with a one-line description, in `/help` order.
pub const COMMANDS: &[(&str, &str)] = &[
    ("/join", "switch to a topic"),
    ("/id", "peer id: yours or a peer's"),
    ("/invite", "invite peers to a topic"),
    ("/agent", "spawn · allow · deny"),
    ("/status", "what each local agent is doing"),
    ("/stop", "abort an agent's running turn"),
    ("/tools", "list tools or describe one"),
    ("/grant", "standing tool grants"),
    ("/compact", "history compressor"),
    ("/key", "API keys per provider"),
    ("/places", "where agents work"),
    ("/workspace", "set the agents' workspace"),
    ("/runs", "set the runs directory"),
    ("/rw", "extra writable directories"),
    ("/data", "read-only data directories"),
    ("/modelserver", "the local model server"),
    ("/interpreters", "interpreter directories"),
    ("/timeout", "evaluation timeout"),
    ("/settings", "every option in settings.json"),
    ("/web", "fetch & download web resources"),
    ("/attach", "send an image or a document"),
    ("/save", "write an attachment to disk"),
    ("/plot", "plot a CSV file"),
    ("/branch", "navigate the chat tree"),
    ("/remote", "answer a forwarded prompt"),
    ("/remote-stop", "stop an agent on a host"),
    ("/remote-revoke", "revoke a grant on a host"),
    ("/help", "every command"),
    ("/quit", "exit"),
];

/// Picker over [`COMMANDS`] while the cursor is in the first token and
/// that token starts with `/`. Accepting an item replaces the token
/// with the command name and a trailing space. Enter accepts unless
/// the token already is a command name.
pub fn for_command(text: &str, cursor: usize) -> Option<Completion> {
    let (start, end) = token_span(text, cursor);
    let token = &text[start..end];
    if start != 0 || !token.starts_with('/') {
        return None;
    }
    let mut scored: Vec<(u32, &(&str, &str))> = COMMANDS
        .iter()
        .filter_map(|c| fuzzy(&c.0[1..], &token[1..]).map(|score| (score, c)))
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0));
    let items: Vec<Item> = scored
        .into_iter()
        .map(|(_, (name, detail))| Item {
            label: name.to_string(),
            detail: detail.to_string(),
            replace: format!("{name} "),
            keep_open: false,
        })
        .collect();
    (!items.is_empty()).then_some(Completion {
        replace_start: start,
        replace_end: end,
        title: "commands".into(),
        items,
        selected: 0,
        enter_accepts: !COMMANDS.iter().any(|(name, _)| *name == token),
    })
}

/// One backend an agent can be spawned on.
#[derive(Clone, Debug)]
pub struct BackendOption {
    /// The `backend=` value.
    pub name: String,
    pub detail: String,
    /// `(model id, annotation)` pairs for `model=`.
    pub models: Vec<(String, String)>,
    /// The provider whose API key the backend needs, if any.
    pub key_provider: Option<String>,
}

/// The `/agent spawn` backends with their model ids.
pub fn spawn_backends() -> Vec<BackendOption> {
    BACKENDS
        .iter()
        .filter_map(|(name, detail)| {
            let kind = BackendKind::parse(name)?;
            Some(BackendOption {
                name: name.to_string(),
                detail: detail.to_string(),
                models: models_for(kind)
                    .iter()
                    .map(|(id, note)| (id.to_string(), note.to_string()))
                    .collect(),
                key_provider: kind.key_provider().map(str::to_string),
            })
        })
        .collect()
}

/// The `thinking=` values with their annotations.
pub fn thinking_levels() -> Vec<(String, String)> {
    THINKING
        .iter()
        .map(|(name, note)| (name.to_string(), note.to_string()))
        .collect()
}

/// Byte span of the whitespace-delimited token under the cursor.
/// `cursor` is always on a char boundary (`crate::input::InputLine`
/// maintains that invariant).
fn token_span(text: &str, cursor: usize) -> (usize, usize) {
    let start = text[..cursor].rfind(' ').map(|i| i + 1).unwrap_or(0);
    let end = text[cursor..]
        .find(' ')
        .map(|i| cursor + i)
        .unwrap_or(text.len());
    (start, end)
}

// ---------------------------------------------------------------------------
// File completion: `@…` mentions and `/attach` / `/plot` paths.
// ---------------------------------------------------------------------------

fn file_completion(text: &str, token: &str, start: usize, end: usize) -> Option<Completion> {
    let mention = token.starts_with('@');
    let mut before = text[..start].split(' ').filter(|t| !t.is_empty());
    let command = before.next().unwrap_or("");
    let sub = before.next();
    let token_idx = sub.map_or(1, |_| 2 + before.count());
    // `add <path>` of the directory-list commands.
    let adding = token_idx == 2 && sub == Some("add");
    let command_path = (matches!(command, "/attach" | "/plot" | "/workspace" | "/runs")
        && token_idx == 1)
        || (matches!(command, "/data" | "/rw" | "/interpreters") && adding);
    if !mention && !command_path {
        return None;
    }
    // These arguments name a directory: files are not offered.
    let dirs_only = !mention
        && (matches!(command, "/workspace" | "/runs") || matches!(command, "/data" | "/rw"));

    let quoted = token.starts_with('"') || (command_path && token.starts_with('"'));
    let raw = token
        .strip_prefix('@')
        .unwrap_or(token)
        .trim_start_matches('"');
    // Require a path anchor (`@`, `@/`, `@~`, `@.`, `@./`, `@../`, `@"…`)
    // so a bare word like `@plotter` (an agent mention) never opens
    // the finder.
    if !(raw.is_empty() || raw.starts_with('/') || raw.starts_with('~') || is_cwd_relative(raw)) {
        return None;
    }

    let (lookup_dir, display_dir, frag) = split_path(raw)?;
    let prefix = if mention {
        "@"
    } else if quoted {
        "\""
    } else {
        ""
    };
    let title = if mention {
        format!("mention · {display_dir}")
    } else if adding {
        format!("{command} add · {display_dir}")
    } else {
        format!("{command} · {display_dir}")
    };
    let mut picker = list_dir(&lookup_dir, &display_dir, frag, prefix, title, dirs_only, start, end)?;
    // A typed directory is already a complete argument: its entries are
    // a suggestion and Enter submits the line.
    if dirs_only && frag.is_empty() && !raw.is_empty() {
        picker.enter_accepts = false;
    }
    Some(picker)
}

/// File picker for a form field that holds nothing but a path (the
/// registration avatar): the entire string is completed at once, so
/// `replace` covers `0..len`. Relative fragments list the launch
/// directory — the same resolution the avatar field applies.
pub fn for_path_field(text: &str) -> Option<Completion> {
    let (lookup_dir, display_dir, frag, title) = if text.is_empty() {
        let cwd = std::env::current_dir().ok()?;
        (
            cwd.to_string_lossy().into_owned() + "/",
            // Replacement stays relative ("name/"), only the title
            // orients the user with the absolute directory.
            String::new(),
            "",
            format!("file · {}/", cwd.display()),
        )
    } else if text.starts_with('/') || text.starts_with('~') || is_cwd_relative(text) {
        let (lookup, display, frag) = split_path(text)?;
        (lookup, display, frag, String::new())
    } else {
        // Relative path: complete against the launch directory so the
        // picked entry lands exactly where the field would look it up.
        let cwd = std::env::current_dir().ok()?;
        let cut = text.rfind('/').map(|i| i + 1).unwrap_or(0);
        let (parent, frag) = text.split_at(cut);
        (
            cwd.join(parent).to_string_lossy().into_owned(),
            parent.to_string(),
            frag,
            String::new(),
        )
    };
    let title = if title.is_empty() {
        format!("file · {display_dir}")
    } else {
        title
    };
    list_dir(&lookup_dir, &display_dir, frag, "", title, false, 0, text.len())
}

/// List one directory and build the picker for it. Shared by the
/// chat-input token completion and the bare-path form field. With
/// `dirs_only`, files are left out. A symlink counts as what it points
/// at.
#[allow(clippy::too_many_arguments)]
fn list_dir(
    lookup_dir: &str,
    display_dir: &str,
    frag: &str,
    prefix: &str,
    title: String,
    dirs_only: bool,
    start: usize,
    end: usize,
) -> Option<Completion> {
    let lookup = std::path::Path::new(lookup_dir);

    // A fragment that already resolves to an existing file is complete —
    // no picker (Enter should submit/send, not re-pick).
    if !frag.is_empty() && lookup.join(frag).is_file() {
        return None;
    }

    let mut scored: Vec<(u32, bool, u64, String)> = Vec::new();
    for entry in std::fs::read_dir(lookup).ok()?.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        // Dotfiles only surface when the fragment asks for them.
        if name.starts_with('.') && !frag.starts_with('.') {
            continue;
        }
        let Some(score) = fuzzy(&name, frag) else {
            continue;
        };
        let meta = std::fs::metadata(entry.path()).ok();
        let is_dir = meta.as_ref().is_some_and(|m| m.is_dir());
        if dirs_only && !is_dir {
            continue;
        }
        let size = if is_dir { 0 } else { meta.map(|m| m.len()).unwrap_or(0) };
        scored.push((score, is_dir, size, name));
        if scored.len() >= SCAN_CAP {
            break;
        }
    }
    if scored.is_empty() {
        return None;
    }
    // Directories first (navigation beats files), then score, then name.
    scored.sort_by(|a, b| b.1.cmp(&a.1).then(b.0.cmp(&a.0)).then(a.3.cmp(&b.3)));

    let items = scored
        .into_iter()
        .map(|(_, is_dir, size, name)| {
            let slash = if is_dir { "/" } else { "" };
            Item {
                label: format!("{name}{slash}"),
                detail: if is_dir {
                    "dir".into()
                } else {
                    human_size(size)
                },
                replace: format!("{prefix}{display_dir}{name}{slash}"),
                keep_open: is_dir,
            }
        })
        .collect();

    Some(Completion {
        replace_start: start,
        replace_end: end,
        title,
        items,
        selected: 0,
        enter_accepts: true,
    })
}

/// Split a partially typed path into `(lookup_dir, display_dir, fragment)`.
/// Both dirs carry a trailing slash; `lookup` is tilde-expanded (for
/// `std::fs`), `display` preserves the user's `~` (so the replacement
/// keeps working with `expand_file_mentions`). `None` when the fragment
/// isn't anchored to a directory we can list.
fn split_path(raw: &str) -> Option<(String, String, &str)> {
    if is_cwd_relative(raw) {
        // `.` / `..` alone list that directory (as `./` / `../`); the
        // replacement keeps the user's relative prefix, the lookup
        // resolves against the launch directory.
        let rel = match raw {
            "." => "./",
            ".." => "../",
            r => r,
        };
        let cut = rel.rfind('/')? + 1;
        let (dir, frag) = rel.split_at(cut);
        let cwd = std::env::current_dir().ok()?;
        let mut lookup = cwd.join(dir).to_string_lossy().into_owned();
        if !lookup.ends_with('/') {
            lookup.push('/');
        }
        return Some((lookup, dir.to_string(), frag));
    }
    if raw.is_empty() || raw == "~" || raw.starts_with("~/") {
        let home = std::env::var("HOME").ok().filter(|h| !h.is_empty())?;
        let after = raw.strip_prefix('~').unwrap_or("");
        let cut = after.rfind('/').map(|i| i + 1).unwrap_or(0);
        let (dir, frag) = after.split_at(cut);
        let dir = if dir.is_empty() { "/" } else { dir };
        return Some((format!("{home}{dir}"), format!("~{dir}"), frag));
    }
    let cut = raw.rfind('/')? + 1;
    let (dir, frag) = raw.split_at(cut);
    Some((dir.to_string(), dir.to_string(), frag))
}

/// `.`, `..`, `./…`, `../…`: a path explicitly relative to the
/// launch directory (pi-style `@./src/main.rs`).
/// (Moved to `llung_client::paths` in B1; re-exported for the picker.)
pub use crate::paths::is_cwd_relative;

/// 950 → "950B", 3456 → "3.5kB", 1_234_567 → "1.2MB".
fn human_size(n: u64) -> String {
    if n < 1_000 {
        format!("{n}B")
    } else if n < 1_000_000 {
        format!("{:.1}kB", n as f64 / 1_000.0)
    } else {
        format!("{:.1}MB", n as f64 / 1_000_000.0)
    }
}

// ---------------------------------------------------------------------------
// /rw, /data, /interpreters: the subcommand, then for `rm` the listed
// directories. (`add <path>` is file completion.)
// ---------------------------------------------------------------------------

/// `(subcommand, annotation, takes a path)`.
const LIST_SUBCOMMANDS: &[(&str, &str, bool)] = &[
    ("add", "add a directory", true),
    ("rm", "remove a listed directory", true),
    ("list", "show the current ones", false),
];

fn list_command_completion(
    text: &str,
    token: &str,
    start: usize,
    end: usize,
    listed: &dyn Fn(&str) -> Vec<(String, String)>,
) -> Option<Completion> {
    let mut before = text[..start].split(' ').filter(|t| !t.is_empty());
    let command = before.next()?;
    if !matches!(command, "/rw" | "/data" | "/interpreters") {
        return None;
    }
    let sub = before.next();
    if before.next().is_some() {
        return None;
    }
    match sub {
        // Subcommand position. Accepting `add` or `rm` opens its path
        // list; `list` is finished.
        None => {
            let items: Vec<Item> = LIST_SUBCOMMANDS
                .iter()
                .filter(|(name, _, _)| fuzzy(name, token).is_some())
                .map(|(name, detail, takes_path)| Item {
                    label: name.to_string(),
                    detail: detail.to_string(),
                    replace: format!("{name} "),
                    keep_open: *takes_path,
                })
                .collect();
            (!items.is_empty()).then_some(Completion {
                replace_start: start,
                replace_end: end,
                title: format!("{command} · action"),
                items,
                selected: 0,
                // The bare command and a finished `list` are complete
                // lines: Enter submits them.
                enter_accepts: !token.is_empty() && token != "list",
            })
        }
        Some("rm" | "remove") => {
            let raw = token.trim_start_matches('"');
            let items: Vec<Item> = listed(command)
                .into_iter()
                .filter(|(path, _)| fuzzy(path, raw).is_some())
                .map(|(path, detail)| Item {
                    replace: if path.contains(' ') { format!("\"{path}\"") } else { path.clone() },
                    label: path,
                    detail,
                    keep_open: false,
                })
                .collect();
            // A token that already names a listed directory is complete.
            if items.is_empty() || items.iter().any(|i| i.replace == token) {
                return None;
            }
            Some(Completion {
                replace_start: start,
                replace_end: end,
                title: format!("{command} rm"),
                items,
                selected: 0,
                enter_accepts: true,
            })
        }
        Some(_) => None,
    }
}

// ---------------------------------------------------------------------------
// /agent spawn completion: backend= / model= / thinking= values.
// ---------------------------------------------------------------------------

const BACKENDS: &[(&str, &str)] = &[
    ("llamacpp", "local llama.cpp :9931 (any served model)"),
    ("lemonade", "local Lemonade :13305 (LFM2.5)"),
    ("ollama", "Ollama cloud · needs API key"),
    ("kimi-coding", "Kimi for Coding · needs API key"),
    ("anthropic", "Anthropic cloud (Claude) · needs API key"),
    ("qwen", "Qwen cloud (MaaS) · needs API key"),
    ("deepseek", "Deepseek cloud · needs API key"),
    ("nvidia", "NVIDIA NIM cloud · needs API key"),
];

/// Static model catalog per backend. Local servers host exactly one
/// model each; cloud catalogs list the ids worth typing.
fn models_for(kind: BackendKind) -> &'static [(&'static str, &'static str)] {
    match kind {
        BackendKind::LlamaCpp => &[("llama-local", "local llama.cpp :9931 (auto-discovered)")],
        BackendKind::Lemonade => &[("LFM2.5-8B-A1B", "local Lemonade :13305")],
        BackendKind::Ollama => &[
            ("gemma4:31b", "cheapest inference"),
            ("deepseek-v4.1-flash", "fast variant"),
        ],
        BackendKind::KimiCoding => &[("kimi-for-coding", "coding subscription")],
        BackendKind::Anthropic => &[
            ("claude-sonnet-4-5", "default · balanced, 64k out"),
            ("claude-opus-4-5", "most capable"),
            ("claude-opus-4-1", "previous Opus"),
            ("claude-opus-5-5", "extra capable Opus"),
            ("claude-haiku-4-5", "fast and cheap"),
        ],
        BackendKind::Qwen => &[
            ("qwen3-max", "default · flagship"),
            ("qwen3-coder-plus", "coding"),
            ("qwen-plus", "balanced"),
            ("qwen-turbo", "fast and cheap"),
        ],
        BackendKind::Deepseek => &[
            ("deepseek-flash", "default · fast"),
            ("deepseek-v4-pro", "reasoning model"),
        ],
        BackendKind::Nvidia => &[
            ("nvidia/nemotron-3.5-super-vl-120b-a12b", "default · vision-language"),
            ("moonshotai/kimi-k3.1-pro", "kimi 3.1 pro"),
        ],
    }
}

const THINKING: &[(&str, &str)] = &[
    ("low", "2k reasoning budget"),
    ("medium", "8k reasoning budget"),
    ("high", "32k reasoning budget"),
];

/// The backend and model of the `compact.defaults.*` settings.
fn compact_defaults() -> SpawnDefaults {
    use llung_settings::keys;
    SpawnDefaults {
        backend: keys::COMPACT_DEFAULT_BACKEND.text(),
        model: keys::COMPACT_DEFAULT_MODEL.text(),
        thinking: None,
    }
}

/// Build the picker for a value or key list. `prefix` is the `key=`
/// part of the token being replaced: value acceptance must reproduce
/// it (`backend=lem` -> `backend=lemonade `), never bare `lemonade ` —
/// the latter is a syntax error downstream. The candidate named
/// `default` is listed first and annotated as the default.
#[allow(clippy::too_many_arguments)]
fn value_picker(
    title: String,
    cands: &[(&str, &str)],
    default: Option<&str>,
    frag: &str,
    prefix: &str,
    suffix: &str,
    keep_open: bool,
    start: usize,
    end: usize,
) -> Option<Completion> {
    let is_default = |name: &str| default.is_some_and(|d| d.eq_ignore_ascii_case(name));
    let mut items: Vec<Item> = cands
        .iter()
        .filter(|(name, _)| fuzzy(name, frag).is_some())
        .map(|(name, detail)| Item {
            label: name.to_string(),
            detail: if is_default(name) { format!("your default · {detail}") } else { detail.to_string() },
            replace: format!("{prefix}{name}{suffix}"),
            keep_open,
        })
        .collect();
    // Stable: the catalog order is kept behind the default.
    items.sort_by_key(|item| !is_default(&item.label));
    (!items.is_empty()).then_some(Completion {
        replace_start: start,
        replace_end: end,
        title,
        items,
        selected: 0,
        // An empty key fragment is a suggestion, not a choice:
        // Enter must send the command, not add another option.
        enter_accepts: !(keep_open && frag.is_empty()),
    })
}

/// The backend named by a `backend=` token of `toks`, else the default
/// one, else the built-in one.
fn typed_or_default_backend(toks: &[&str], defaults: &SpawnDefaults) -> BackendKind {
    toks.iter()
        .find_map(|t| t.strip_prefix("backend="))
        .or(defaults.backend.as_deref())
        .and_then(BackendKind::parse)
        .unwrap_or_default()
}

/// The default model, when the default backend is `kind`.
fn default_model_on(kind: BackendKind, defaults: &SpawnDefaults) -> Option<&str> {
    let default_kind = defaults.backend.as_deref().map_or(Some(BackendKind::default()), BackendKind::parse);
    defaults.model.as_deref().filter(|_| default_kind == Some(kind))
}

// ---------------------------------------------------------------------------
// /invite completion: known peers by name or name@id-prefix.
// ---------------------------------------------------------------------------

fn invite_completion(
    text: &str,
    token: &str,
    start: usize,
    end: usize,
    peers: &[(String, String, Option<bool>)],
) -> Option<Completion> {
    if peers.is_empty() || text.split(' ').next() != Some("/invite") {
        return None;
    }
    let before: Vec<&str> = text[..start].split(' ').filter(|t| !t.is_empty()).collect();
    if before.first().copied() != Some("/invite") {
        return None;
    }
    // Once `#topic` is on the line, the remaining tokens are the topic
    // and its display name — never peer names.
    if token.starts_with('#') || before.iter().any(|t| t.starts_with('#')) {
        return None;
    }

    let (name_frag, id_frag) = match token.rsplit_once('@') {
        Some((n, p)) => (n, Some(p)),
        None => (token, None),
    };
    let dup = |name: &str| {
        peers
            .iter()
            .filter(|(_, n, _)| n.eq_ignore_ascii_case(name))
            .count()
            > 1
    };

    let mut scored: Vec<(u32, &String, &String, &Option<bool>)> = Vec::new();
    for (id, name, relayed) in peers {
        let score = match id_frag {
            Some(p) => {
                if !p.is_empty() && !id.starts_with(p) {
                    continue;
                }
                if name_frag.is_empty() {
                    0
                } else {
                    fuzzy(name, name_frag)?
                }
            }
            None => match fuzzy(name, token) {
                Some(s) => s,
                None if token.len() >= 2 && id.starts_with(token) => u32::MAX / 2,
                None => continue,
            },
        };
        scored.push((score, id, name, relayed));
    }
    if scored.is_empty() {
        return None;
    }
    scored.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.2.to_lowercase().cmp(&b.2.to_lowercase()))
            .then(a.1.cmp(b.1))
    });

    let items: Vec<Item> = scored
        .into_iter()
        .map(|(_, id, name, relayed)| {
            let short = crate::distinct_id_prefix(
                id,
                peers.iter().map(|(i, _, _)| i).filter(|i| *i != id),
                8,
            );
            let needs_prefix = dup(name) || id_frag.is_some_and(|p| !p.is_empty());
            let status = match relayed {
                Some(true) => "relayed",
                Some(false) => "direct",
                None => "offline",
            };
            Item {
                label: if needs_prefix {
                    format!("{name}@{short}")
                } else {
                    name.clone()
                },
                detail: format!("{status} · {short}"),
                replace: if needs_prefix {
                    format!("{name}@{short} ")
                } else {
                    format!("{name} ")
                },
                keep_open: false,
            }
        })
        .collect();

    Some(Completion {
        replace_start: start,
        replace_end: end,
        title: "invite · peer".into(),
        items,
        selected: 0,
        enter_accepts: true,
    })
}

fn spawn_completion(
    text: &str,
    token: &str,
    start: usize,
    end: usize,
    defaults: &SpawnDefaults,
) -> Option<Completion> {
    let toks: Vec<&str> = text.split(' ').filter(|t| !t.is_empty()).collect();
    if toks.first().copied() != Some("/agent") || toks.get(1).copied() != Some("spawn") {
        return None;
    }
    // Token 2 is the agent's name — never complete that.
    let idx = text[..start].split(' ').filter(|t| !t.is_empty()).count();
    if idx < 3 {
        return None;
    }

    match token.split_once('=') {
        // Value position: `backend=lem` → backend list, and so on.
        Some(("backend", frag)) => value_picker(
            "spawn · backend".into(),
            BACKENDS,
            defaults.backend.as_deref(),
            frag,
            "backend=",
            " ",
            false,
            start,
            end,
        ),
        Some(("model", frag)) => {
            // Models depend on the backend already typed, else the
            // default one — `/agent spawn scout backend=kimi model=`
            // lists Kimi ids, not the local model's.
            let kind = typed_or_default_backend(&toks, defaults);
            value_picker(
                format!("spawn · model ({kind:?})"),
                models_for(kind),
                default_model_on(kind, defaults),
                frag,
                "model=",
                " ",
                false,
                start,
                end,
            )
        }
        Some(("thinking", frag)) => value_picker(
            "spawn · thinking".into(),
            THINKING,
            defaults.thinking.as_deref(),
            frag,
            "thinking=",
            " ",
            false,
            start,
            end,
        ),
        // Key position: a bare fragment (or nothing) after the name
        // suggests the option keys; accepting one opens its value list.
        None => {
            // Keys already present elsewhere on the line are not
            // offered again (a duplicate `backend=` fails the command).
            let keys: Vec<(&str, &str)> = [
                ("backend=", "model server"),
                ("model=", "model id (per backend)"),
                ("thinking=", "reasoning effort"),
            ]
            .into_iter()
            .filter(|(key, _)| {
                !text[..start]
                    .split(' ')
                    .chain(text[end..].split(' '))
                    .any(|t| t.starts_with(key))
            })
            .collect();
            value_picker(
                "spawn · options".into(),
                &keys,
                None,
                token,
                "",
                "",
                true,
                start,
                end,
            )
        }
        Some(_) => None,
    }
}

// ---------------------------------------------------------------------------
// /compact completion: backend= / model= values and the `rules` keyword.
// ---------------------------------------------------------------------------

fn compact_completion(
    text: &str,
    token: &str,
    start: usize,
    end: usize,
    defaults: &SpawnDefaults,
) -> Option<Completion> {
    let toks: Vec<&str> = text.split(' ').filter(|t| !t.is_empty()).collect();
    if toks.first().copied() != Some("/compact") {
        return None;
    }
    // Token 1 onward is the argument zone ([agent] then options); the
    // `/compact` command word itself is never completed.
    let idx = text[..start].split(' ').filter(|t| !t.is_empty()).count();
    if idx < 1 {
        return None;
    }
    // Tokens outside the one under the cursor. `rules` and `default`
    // stand alone downstream and nothing follows them — no picker.
    let elsewhere = || text[..start].split(' ').chain(text[end..].split(' '));
    if elsewhere().any(|t| t == "rules" || t == "default") {
        return None;
    }
    let has_keys = || elsewhere().any(|t| t.starts_with("backend=") || t.starts_with("model="));

    match token.split_once('=') {
        Some(("backend", frag)) => value_picker(
            "compact · backend".into(),
            BACKENDS,
            defaults.backend.as_deref(),
            frag,
            "backend=",
            " ",
            false,
            start,
            end,
        ),
        Some(("model", frag)) => {
            let kind = typed_or_default_backend(&toks, defaults);
            value_picker(
                format!("compact · model ({kind:?})"),
                models_for(kind),
                default_model_on(kind, defaults),
                frag,
                "model=",
                " ",
                false,
                start,
                end,
            )
        }
        // Key position: a bare fragment (or nothing, or an agent name)
        // suggests the option keys and `rules`. Agent names themselves
        // are dynamic (running agents) — not completable from this pure
        // catalog, but a typed fragment still filters the static list.
        None => {
            let mut cands: Vec<(String, String, bool)> = [
                ("backend=", "compressor backend", true),
                ("model=", "model id (per backend)", true),
            ]
            .into_iter()
            // Keys already present elsewhere on the line are not
            // offered again (a duplicate fails the command).
            .filter(|(key, _, _)| !elsewhere().any(|t| t.starts_with(key)))
            .map(|(key, detail, keep)| (key.to_string(), detail.to_string(), keep))
            .collect();
            // `rules` and `default` only alongside a key-free config:
            // mixed with backend=/model= they would discard them
            // downstream.
            if !has_keys() {
                if let Some(backend) = &defaults.backend {
                    let model = defaults.model.as_deref().unwrap_or("default model");
                    cands.push(("default".into(), format!("your default · {backend}/{model}"), false));
                }
                cands.push(("rules".into(), "truncation only".into(), false));
            }
            let items: Vec<Item> = cands
                .into_iter()
                .filter(|(name, _, _)| fuzzy(name, token).is_some())
                .map(|(name, detail, keep_open)| Item {
                    label: name.clone(),
                    detail,
                    // Keys open their value list; the words are terminal.
                    replace: if keep_open { name } else { format!("{name} ") },
                    keep_open,
                })
                .collect();
            (!items.is_empty()).then_some(Completion {
                replace_start: start,
                replace_end: end,
                title: "compact · options".into(),
                items,
                selected: 0,
                // Empty fragment: suggestion only, Enter submits.
                enter_accepts: !token.is_empty(),
            })
        }
        Some(_) => None,
    }
}

// ---------------------------------------------------------------------------
// /settings completion: the subcommand, the setting's name, and on/off
// for a flag.
// ---------------------------------------------------------------------------

fn settings_completion(text: &str, token: &str, start: usize, end: usize) -> Option<Completion> {
    let before: Vec<&str> = text[..start].split(' ').filter(|t| !t.is_empty()).collect();
    if before.first().copied() != Some("/settings") {
        return None;
    }
    let picker = |title: &str, items: Vec<Item>, enter_accepts: bool| {
        (!items.is_empty()).then_some(Completion {
            replace_start: start,
            replace_end: end,
            title: title.to_string(),
            items,
            selected: 0,
            enter_accepts,
        })
    };
    let keys = |saved_only: bool, suffix: &str| -> Vec<Item> {
        llung_settings::keys::ALL
            .iter()
            .filter(|key| !saved_only || key.saved().is_some())
            .filter(|key| fuzzy(key.name, token).is_some())
            .map(|key| Item {
                label: key.name.to_string(),
                detail: key.about.to_string(),
                replace: format!("{}{suffix}", key.name),
                keep_open: false,
            })
            .collect()
    };
    match before[1..] {
        // Subcommand position: bare `/settings` is a complete line.
        [] => {
            let items: Vec<Item> = [
                ("set", "save a value", true),
                ("unset", "remove a saved value", true),
                ("list", "every setting and its value", false),
            ]
            .into_iter()
            .filter(|(name, _, _)| fuzzy(name, token).is_some())
            .map(|(name, detail, keep_open)| Item {
                label: name.to_string(),
                detail: detail.to_string(),
                replace: format!("{name} "),
                keep_open,
            })
            .collect();
            picker("/settings · action", items, !token.is_empty() && token != "list")
        }
        ["set"] if llung_settings::keys::find(token).is_none() => picker("/settings set", keys(false, " "), true),
        ["unset" | "reset"] if llung_settings::keys::find(token).is_none() => {
            picker("/settings unset", keys(true, ""), true)
        }
        ["set", name] if llung_settings::keys::find(name).is_some_and(|k| k.kind == llung_settings::Kind::Flag) => {
            let items = ["on", "off"]
                .into_iter()
                .filter(|v| *v != token && fuzzy(v, token).is_some())
                .map(|v| Item { label: v.into(), detail: String::new(), replace: v.into(), keep_open: false })
                .collect();
            picker(&format!("/settings set {name}"), items, true)
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Fuzzy filter: substring first (earlier + shorter wins), subsequence
// fallback. No new dependency — the catalogs and directories are small.
// ---------------------------------------------------------------------------

fn fuzzy(candidate: &str, frag: &str) -> Option<u32> {
    if frag.is_empty() {
        return Some(0);
    }
    let f = frag.to_ascii_lowercase();
    let c = candidate.to_ascii_lowercase();
    if let Some(i) = c.find(&f) {
        // Prefix matches score above later substrings; shorter names win.
        return Some(u32::MAX - 1000 - (i as u32) * 10 - candidate.len() as u32);
    }
    // Greedy subsequence match, penalized by skipped characters.
    let mut it = c.chars();
    let mut cost = 0u32;
    for fc in f.chars() {
        loop {
            let cc = it.next()?;
            if cc == fc {
                break;
            }
            cost += 1;
        }
    }
    Some(u32::MAX / 2 - cost)
}

// ---------------------------------------------------------------------------
// Rendering: shared by the chat popup strip (Taffy node above the
// input) and the registration form's avatar field.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paths::absolutize_cwd;

    fn labels(c: &Completion) -> Vec<&str> {
        c.items.iter().map(|i| i.label.as_str()).collect()
    }

    #[test]
    fn spawn_suggests_option_keys_after_the_name() {
        let text = "/agent spawn scout ";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(c.title, "spawn · options");
        assert_eq!(labels(&c), vec!["backend=", "model=", "thinking="]);
        // Accepting a key keeps the picker open for its values.
        assert!(c.items.iter().all(|i| i.keep_open));
    }

    #[test]
    fn used_keys_are_not_offered_and_enter_does_not_append_one() {
        let text = "/agent spawn scout backend=anthropic model=claude-opus-5-5 ";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(labels(&c), vec!["thinking="]);
        // Empty fragment: suggestion only, Enter submits.
        assert!(!c.enter_accepts);
        // Typed fragment: Enter accepts.
        let text = "/agent spawn scout th";
        assert!(for_input(text, text.len(), "").unwrap().enter_accepts);
        // All keys used: no picker at all.
        let text = "/agent spawn scout backend=kimi model=x thinking=high ";
        assert!(for_input(text, text.len(), "").is_none());
    }

    #[test]
    fn spawn_completes_backend_values() {
        let text = "/agent spawn scout backend=lem";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(c.title, "spawn · backend");
        assert_eq!(labels(&c), vec!["lemonade"]);
    }

    #[test]
    fn backend_value_acceptance_replaces_the_whole_token() {
        let text = "/agent spawn scout backend=lem";
        let c = for_input(text, text.len(), "").unwrap();
        let (s, e) = (c.replace_start, c.replace_end);
        assert_eq!(&text[s..e], "backend=lem");
        // The key prefix must survive acceptance: bare `lemonade ` is a
        // syntax error downstream (same for a fully-typed value).
        assert_eq!(c.items[0].replace, "backend=lemonade ");
        assert!(!c.items[0].keep_open);

        // Even with the value fully typed, accepting rewrites the token
        // WITH its prefix (previously it stripped `backend=`).
        let text = "/agent spawn sensei backend=llamacpp";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(c.items[0].replace, "backend=llamacpp ");
    }

    #[test]
    fn model_list_follows_the_typed_backend() {
        let text = "/agent spawn scout backend=kimi-coding model=";
        let c = for_input(text, text.len(), "").unwrap();
        assert!(c.title.contains("KimiCoding"), "{c:?}");
        assert!(labels(&c).contains(&"kimi-for-coding"));

        let text = "/agent spawn scout backend=claude model=";
        let c = for_input(text, text.len(), "").unwrap();
        assert!(
            labels(&c).contains(&agent_api::models::ANTHROPIC_DEFAULT_MODEL),
            "{c:?}"
        );
        assert!(labels(&c).contains(&agent_api::models::ANTHROPIC_COMPRESSOR_MODEL));

        // No backend typed yet: the default backend's single model.
        let text = "/agent spawn scout model=";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(labels(&c), vec!["llama-local"]);
        assert_eq!(c.items[0].replace, "model=llama-local ");
    }

    #[test]
    fn thinking_filters_by_fragment() {
        let text = "/agent spawn scout thinking=h";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(labels(&c), vec!["high"]);
        assert!(c.items[0].replace.starts_with("thinking=high "));
    }

    #[test]
    fn the_name_token_is_not_completed() {
        assert!(for_input("/agent spawn he", 15, "").is_none());
    }

    #[test]
    fn outside_agent_spawn_nothing_completes() {
        assert!(for_input("/join topic", 11, "").is_none());
        assert!(for_input("hello world", 11, "").is_none());
    }

    #[test]
    fn dismissed_buffer_stays_hidden_until_it_changes() {
        let text = "/agent spawn scout backend=";
        assert!(for_input(text, text.len(), "").is_some());
        // Same text after an Esc: hidden. One char more: recompute.
        assert!(for_input(text, text.len(), text).is_none());
        let longer = format!("{text}k");
        assert!(for_input(&longer, longer.len(), text).is_some());
    }

    #[test]
    fn mention_opens_finder_and_directories_stay_open() {
        let dir = std::env::temp_dir().join("llung-completion-test");
        std::fs::create_dir_all(dir.join("subdir")).unwrap();
        std::fs::write(dir.join("data.csv"), "a,b\n").unwrap();

        // Trailing slash: the finder lists the directory's entries.
        let text = format!("plot @{}/", dir.display());
        let c = for_input(&text, text.len(), "").unwrap();
        assert!(c.title.starts_with("mention ·"), "{c:?}");
        // Directory sorts first and keeps the picker open to descend.
        assert_eq!(c.items[0].label, "subdir/");
        assert!(c.items[0].keep_open);
        assert!(c.items[0].replace.ends_with("subdir/"));
        // Files carry a size annotation and close the picker.
        let csv = c.items.iter().find(|i| i.label == "data.csv").unwrap();
        assert_eq!(csv.detail, "4B");
        assert!(!csv.keep_open);

        // Completing the exact file name yields no picker.
        let text = format!("plot @{}/data.csv", dir.display());
        assert!(for_input(&text, text.len(), "").is_none());

        // Without the slash the finder lists the PARENT (here /tmp),
        // filtered by the fragment — accepting the dir descends into it.
        let text = format!("plot @{}", dir.display());
        let c = for_input(&text, text.len(), "").unwrap();
        let dir_item = c
            .items
            .iter()
            .find(|i| i.label == "llung-completion-test/")
            .unwrap();
        assert!(dir_item.keep_open);
        assert!(dir_item.replace.ends_with("llung-completion-test/"));

        // Fragment filters the directory listing.
        let text = format!("plot @{}/su", dir.display());
        let c = for_input(&text, text.len(), "").unwrap();
        assert_eq!(labels(&c), vec!["subdir/"]);

        // Agent mentions (no path anchor) never open the finder.
        assert!(for_input("hey @plotter", 12, "").is_none());

        std::fs::remove_dir_all(&dir).ok();
    }

    fn no_dirs(_: &str) -> Vec<(String, String)> {
        Vec::new()
    }

    #[test]
    fn list_commands_offer_their_subcommands() {
        for command in ["/rw", "/data", "/interpreters"] {
            let text = format!("{command} ");
            let c = for_input(&text, text.len(), "").unwrap();
            assert_eq!(c.title, format!("{command} · action"));
            assert_eq!(labels(&c), vec!["add", "rm", "list"]);
            // The bare command is a complete line: Enter submits it.
            assert!(!c.enter_accepts);
            let add = &c.items[0];
            assert_eq!(add.replace, "add ");
            // `add` and `rm` go on to their path list; `list` is done.
            assert!(add.keep_open && c.items[1].keep_open && !c.items[2].keep_open);
        }
        let text = "/rw a";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(labels(&c), vec!["add"]);
        assert!(c.enter_accepts);
        // A finished `list` submits on Enter.
        let text = "/data list";
        assert!(!for_input(text, text.len(), "").unwrap().enter_accepts);
        // Other commands get no subcommand picker.
        assert!(for_input("/places ", 8, "").is_none());
    }

    #[test]
    fn list_add_offers_directories_only() {
        let dir = std::env::temp_dir().join(format!("llung-completion-add-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("runs/deep")).unwrap();
        std::fs::write(dir.join("notes.txt"), "x").unwrap();

        for command in ["/rw add", "/data add", "/workspace", "/runs"] {
            let text = format!("{command} {}/", dir.display());
            let c = for_input(&text, text.len(), "").unwrap();
            assert_eq!(labels(&c), vec!["runs/"], "{command}");
            assert!(c.items[0].keep_open);
            // The typed directory is a complete argument: Enter submits.
            assert!(!c.enter_accepts, "{command}");
            // A fragment is a choice: Enter accepts.
            let text = format!("{command} {}/ru", dir.display());
            assert!(for_input(&text, text.len(), "").unwrap().enter_accepts, "{command}");
        }
        let text = format!("/rw add {}/", dir.display());
        assert!(for_input(&text, text.len(), "").unwrap().title.starts_with("/rw add · "));
        // A directory without subdirectories: nothing to offer.
        let text = format!("/rw add {}/runs/deep/", dir.display());
        assert!(for_input(&text, text.len(), "").is_none());
        // Interpreters may be named by file.
        let text = format!("/interpreters add {}/", dir.display());
        let c = for_input(&text, text.len(), "").unwrap();
        assert_eq!(labels(&c), vec!["runs/", "notes.txt"]);
        assert!(c.enter_accepts);
        // No path completion after any other subcommand.
        let text = format!("/rw zap {}/", dir.display());
        assert!(for_input(&text, text.len(), "").is_none());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn list_rm_offers_the_listed_directories() {
        let listed = |command: &str| -> Vec<(String, String)> {
            match command {
                "/rw" => vec![
                    ("/work/experiments".into(), "saved".into()),
                    ("/mnt/big drive/out".into(), "env LLUNG_RW_BINDS".into()),
                ],
                _ => Vec::new(),
            }
        };
        let pick = |text: &str| for_input_in(text, text.len(), "", &[], &listed);

        let c = pick("/rw rm ").unwrap();
        assert_eq!(c.title, "/rw rm");
        assert_eq!(labels(&c), vec!["/work/experiments", "/mnt/big drive/out"]);
        assert_eq!(c.items[0].detail, "saved");
        // A path with a space is quoted for the command parser.
        assert_eq!(c.items[1].replace, "\"/mnt/big drive/out\"");
        assert!(c.enter_accepts && !c.items[0].keep_open);

        assert_eq!(labels(&pick("/rw rm exp").unwrap()), vec!["/work/experiments"]);
        // A finished path, or nothing listed: no picker.
        assert!(pick("/rw rm /work/experiments").is_none());
        assert!(pick("/data rm ").is_none());
        assert!(for_input_in("/rw rm ", 7, "", &[], &no_dirs).is_none());
    }

    #[test]
    fn settings_complete_subcommand_key_and_flag_value() {
        let pick = |text: &str| for_input(text, text.len(), "");
        let c = pick("/settings ").unwrap();
        assert_eq!(labels(&c), vec!["set", "unset", "list"]);
        assert!(!c.enter_accepts);

        let c = pick("/settings set modelS").unwrap();
        assert_eq!(c.title, "/settings set");
        assert!(labels(&c).contains(&"modelServer.url"));
        assert!(c.items.iter().all(|i| i.replace.ends_with(' ') && !i.keep_open));
        // A finished key: nothing more to pick for a text value.
        assert!(pick("/settings set modelServer.url").is_none());
        assert!(pick("/settings set modelServer.url http").is_none());

        let c = pick("/settings set agent.allowBlockingWaits ").unwrap();
        assert_eq!(labels(&c), vec!["on", "off"]);
        assert!(pick("/settings set agent.allowBlockingWaits on").is_none());
        // Nothing is saved in the test process: nothing to unset.
        assert!(pick("/settings unset ").is_none());
    }

    #[test]
    fn the_default_backend_and_model_lead_their_lists() {
        let defaults = SpawnDefaults {
            backend: Some("anthropic".into()),
            model: Some("claude-opus-4-5".into()),
            thinking: Some("high".into()),
        };
        let spawn = |text: &str| {
            let (start, end) = token_span(text, text.len());
            spawn_completion(text, &text[start..end], start, end, &defaults).unwrap()
        };
        let c = spawn("/agent spawn scout backend=");
        assert_eq!(c.items[0].label, "anthropic");
        assert!(c.items[0].detail.starts_with("your default · "));
        assert_eq!(c.items[1].label, "llamacpp", "the catalog order follows");

        // No backend typed: the default backend's models, its default first.
        let c = spawn("/agent spawn scout model=");
        assert_eq!(c.title, "spawn · model (Anthropic)");
        assert_eq!(c.items[0].label, "claude-opus-4-5");
        // Another backend typed: its own models, nothing marked.
        let c = spawn("/agent spawn scout backend=qwen model=");
        assert_eq!(c.items[0].label, "qwen3-max");
        assert!(c.items.iter().all(|i| !i.detail.starts_with("your default")));
        assert_eq!(spawn("/agent spawn scout thinking=").items[0].label, "high");

        let compact = |text: &str, defaults: &SpawnDefaults| {
            let (start, end) = token_span(text, text.len());
            compact_completion(text, &text[start..end], start, end, defaults)
        };
        let c = compact("/compact scout ", &defaults).unwrap();
        assert_eq!(labels(&c), vec!["backend=", "model=", "default", "rules"]);
        assert_eq!(c.items[2].detail, "your default · anthropic/claude-opus-4-5");
        assert!(compact("/compact scout default ", &defaults).is_none());
        // Without a default compressor backend there is no `default` word.
        let c = compact("/compact scout ", &SpawnDefaults::default()).unwrap();
        assert_eq!(labels(&c), vec!["backend=", "model=", "rules"]);
    }

    #[test]
    fn dot_paths_complete_against_the_launch_directory() {
        // cwd during tests = the crate dir (has src/ and Cargo.toml).
        for text in ["see @.", "see @./"] {
            let c = for_input(text, text.len(), "").unwrap();
            assert!(c.title.starts_with("mention · ./"), "{c:?}");
            let src = c.items.iter().find(|i| i.label == "src/").unwrap();
            assert_eq!(src.replace, "@./src/");
            assert!(src.keep_open);
        }
        // Descend + fragment filter keep the relative prefix.
        let text = "see @./src/complet";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(c.items[0].replace, "@./src/completion.rs");
        // A finished relative file closes the picker.
        let text = "see @./src/completion.rs";
        assert!(for_input(text, text.len(), "").is_none());
        // `..` lists the parent directory.
        let text = "see @../";
        let c = for_input(text, text.len(), "").unwrap();
        assert!(c.items.iter().any(|i| i.replace == "@../tui/"), "{c:?}");
        // Command paths too, without the `@`.
        let text = "/attach ./Carg";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(c.items[0].replace, "./Cargo.toml");
        // Relative paths resolve to absolute ones for agents/tools.
        let abs = absolutize_cwd("./src/../Cargo.toml");
        assert!(
            abs.starts_with('/') && abs.ends_with("/Cargo.toml"),
            "{abs}"
        );
        // Dotted words that aren't paths stay unanchored.
        assert!(for_input("hey @.x", 7, "").is_none());
    }

    #[test]
    fn attach_command_completes_its_path_argument() {
        let dir = std::env::temp_dir().join("llung-attach-test");
        std::fs::create_dir_all(&dir).unwrap();
        let text = format!("/attach {}", dir.display());
        let c = for_input(&text, text.len(), "").unwrap();
        assert!(c.title.starts_with("/attach ·"), "{c:?}");
        assert!(!c.items[0].replace.starts_with('@'));

        // The caption argument (second token) is not completed.
        let text = format!("/attach {}/x pic", dir.display());
        let c = for_input(&text, text.len(), "");
        assert!(c.is_none(), "{c:?}");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn path_field_lists_cwd_and_descends_into_dirs() {
        // The whole field is the path: an empty field lists the launch
        // directory (cwd during tests = the crate dir), replacement
        // stays relative.
        let c = for_path_field("").expect("empty field should list cwd");
        assert!(c.title.contains("file · /"), "{c:?}");
        assert!(c.items.iter().any(|i| i.label == "src/"));
        assert!(c.items.iter().any(|i| i.label == "Cargo.toml"));
        assert_eq!((c.replace_start, c.replace_end), (0, 0));
        let src = c.items.iter().find(|i| i.label == "src/").unwrap();
        assert!(src.keep_open);
        assert_eq!(src.replace, "src/");

        // A directory fragment lists the parent; picking descends.
        let c = for_path_field("sr").unwrap();
        assert_eq!(c.items[0].label, "src/");
        let c = for_path_field("src/").unwrap();
        assert!(c.title.contains("file · src/"), "{c:?}");
        assert!(
            c.items
                .iter()
                .all(|i| i.keep_open == i.label.ends_with('/'))
        );

        // A fragment that resolves to an existing file is complete.
        assert!(for_path_field("Cargo.toml").is_none());

        // Anchored paths list their directory.
        let dir = std::env::temp_dir().join("llung-pathfield-test");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("note.txt"), "hi").unwrap();
        let text = format!("{}/note", dir.display());
        let c = for_path_field(&text).unwrap();
        assert_eq!(c.items[0].label, "note.txt");
        assert_eq!(c.items[0].replace, format!("{}/note.txt", dir.display()));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn compact_offers_rules_and_option_keys() {
        let text = "/compact ";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(c.title, "compact · options");
        assert_eq!(labels(&c), vec!["backend=", "model=", "rules"]);
        // Empty fragment: suggestion only, Enter submits.
        assert!(!c.enter_accepts);
        // Keys keep the picker open for their values; rules is terminal.
        assert!(
            c.items
                .iter()
                .filter(|i| i.label.ends_with('='))
                .all(|i| i.keep_open)
        );
        let rules = c.items.iter().find(|i| i.label == "rules").unwrap();
        assert!(!rules.keep_open);
        assert_eq!(rules.replace, "rules ");
        // Same list after an agent name.
        let text = "/compact scout ";
        assert_eq!(
            labels(&for_input(text, text.len(), "").unwrap()),
            vec!["backend=", "model=", "rules"]
        );
    }

    #[test]
    fn compact_completes_backend_and_model_values() {
        let text = "/compact backend=lem";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(c.title, "compact · backend");
        assert_eq!(labels(&c), vec!["lemonade"]);
        // The key prefix survives acceptance (bare `lemonade ` is a
        // syntax error downstream).
        assert_eq!(c.items[0].replace, "backend=lemonade ");
        assert!(!c.items[0].keep_open);

        // Model ids follow the backend already typed, agent name or not.
        let text = "/compact scout backend=Ollama model=";
        let c = for_input(text, text.len(), "").unwrap();
        assert!(c.title.contains("Ollama"), "{c:?}");
        assert!(labels(&c).contains(&"gemma4:31b"));
    }

    #[test]
    fn invite_completes_peer_names_and_disambiguates_duplicates() {
        // Real ed25519 PeerIds share the 8-char `12D3KooW` prefix.
        let peers = vec![
            ("12D3KooWaa11".to_string(), "alice".to_string(), Some(true)),
            ("12D3KooWbb22".to_string(), "Alice".to_string(), Some(false)),
            ("12D3KooWcc33".to_string(), "plotter".to_string(), None),
        ];

        // Unique name completes bare; duplicate names carry a key prefix.
        let text = "/invite plo";
        let c = for_input_with_peers(text, text.len(), "", &peers).unwrap();
        assert_eq!(c.title, "invite · peer");
        assert_eq!(labels(&c), vec!["plotter"]);
        assert_eq!(c.items[0].replace, "plotter ");
        assert_eq!(c.items[0].detail, "offline · 12D3KooWc");

        let text = "/invite ali";
        let c = for_input_with_peers(text, text.len(), "", &peers).unwrap();
        assert_eq!(labels(&c), vec!["alice@12D3KooWa", "Alice@12D3KooWb"]);
        assert_eq!(c.items[0].replace, "alice@12D3KooWa ");

        // A `name@prefix` fragment narrows to the matching key.
        let text = "/invite alice@12D3KooWb";
        let c = for_input_with_peers(text, text.len(), "", &peers).unwrap();
        assert_eq!(labels(&c), vec!["Alice@12D3KooWb"]);
        assert_eq!(c.items[0].detail, "direct · 12D3KooWb");

        // No peer picker once the topic or its display name is being typed.
        let line = "/invite ali #lab";
        assert!(for_input_with_peers(line, line.find("ali").unwrap() + 2, "", &peers).is_some());
        assert!(for_input_with_peers(line, line.len(), "", &peers).is_none());
        let line = "/invite ali #lab pl";
        assert!(for_input_with_peers(line, line.len(), "", &peers).is_none());
    }

    #[test]
    fn compact_used_keys_and_rules_close_the_picker() {
        // backend= used: only model= remains; rules is not offered on
        // top of a key=value config (downstream it would silently
        // discard them).
        let text = "/compact backend=anthropic ";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(labels(&c), vec!["model="]);

        // model= without backend= still offers backend= (the command
        // fails without one).
        let text = "/compact model=x ";
        let c = for_input(text, text.len(), "").unwrap();
        assert_eq!(labels(&c), vec!["backend="]);

        // All keys used: no picker at all.
        let text = "/compact backend=kimi model=x ";
        assert!(for_input(text, text.len(), "").is_none());

        // rules is terminal — nothing completes after it.
        let text = "/compact rules ";
        assert!(for_input(text, text.len(), "").is_none());
        let text = "/compact scout rules ";
        assert!(for_input(text, text.len(), "").is_none());
    }

    #[test]
    fn selection_wraps() {
        let mut c = for_input("/agent spawn scout backend=", 27, "").unwrap();
        let first = c.selected;
        c.move_selection(-1);
        assert_eq!(c.selected, c.items.len() - 1);
        c.move_selection(1);
        assert_eq!(c.selected, first);
    }

    #[test]
    fn command_picker_covers_the_first_token_only() {
        let c = for_command("/mod", 4).expect("picker");
        assert_eq!(c.items[0].label, "/modelserver");
        assert_eq!(c.items[0].replace, "/modelserver ");
        assert_eq!((c.replace_start, c.replace_end), (0, 4));
        assert!(c.enter_accepts);
        // A complete command name submits on Enter.
        assert!(!for_command("/status", 7).expect("picker").enter_accepts);
        // Arguments, plain text and unknown fragments open nothing.
        assert!(for_command("/join lab", 9).is_none());
        assert!(for_command("hello", 5).is_none());
        assert!(for_command("/zzzz", 5).is_none());
        // The bare slash lists everything.
        assert_eq!(
            for_command("/", 1).expect("picker").items.len(),
            COMMANDS.len()
        );
    }

    #[test]
    fn every_catalog_command_is_in_the_help() {
        let help = crate::commands::help_text().join("\n");
        for (name, _) in COMMANDS.iter().filter(|(name, _)| *name != "/help") {
            assert!(help.contains(name), "{name} missing from /help");
        }
    }

    #[test]
    fn spawn_catalog_lists_backends_with_models() {
        let backends = spawn_backends();
        assert_eq!(backends.len(), BACKENDS.len());
        assert!(backends.iter().all(|b| !b.models.is_empty()));
        let kimi = backends
            .iter()
            .find(|b| b.name == "kimi-coding")
            .expect("kimi");
        assert_eq!(kimi.key_provider.as_deref(), Some("kimi"));
        let local = backends
            .iter()
            .find(|b| b.name == "llamacpp")
            .expect("llamacpp");
        assert_eq!(local.key_provider, None);
        assert_eq!(thinking_levels().len(), 3);
    }

    #[test]
    fn fuzzy_prefers_prefix_and_rejects_garbage() {
        assert!(fuzzy("lemonade", "lem") > fuzzy("lemonade", "ade"));
        assert!(fuzzy("kimi-k2-thinking", "kthink").is_some());
        assert!(fuzzy("abc", "zzz").is_none());
        assert!(fuzzy("anything", "").is_some());
    }
}
