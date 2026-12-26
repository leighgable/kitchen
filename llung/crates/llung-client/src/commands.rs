//! Slash-command parsing, usage strings and command output text —
//! moved verbatim from `tui/src/app.rs`.

pub const SPAWN_USAGE: &str = "Usage: /agent spawn <name> [backend=llamacpp|lemonade|ollama|kimi-coding|anthropic|qwen|deepseek|nvidia] [model=<id>] [thinking=low|medium|high] [--save] \
     (left out: as the agent's last spawn, or for a new name the agent.defaults.* settings; \
     a running agent moves to the new backend or model in place)";

/// `/grant` subcommands, parsed for `handle_command`.
#[derive(Debug, PartialEq)]
pub enum GrantCommand {
    List,
    Pending,
    Grant { effect: String, agent: Option<String> },
    Revoke { effect: String, agent: Option<String> },
}

pub const GRANT_USAGE: &str = "Usage: /grant list | /grant <effect> perpetual [agent] | /grant revoke <effect> [agent] | /grant pending";

pub const KEY_USAGE: &str = "\
Usage: /key list | /key set <provider> | /key delete <provider>

Providers name a model backend's API key (currently: kimi, anthropic). Keys are
stored in the login keyring (the Keychain on macOS and iOS; the freedesktop
Secret Service — gnome-keyring or KWallet — on Linux), encrypted at rest
and unlocked with your login; `/key set`
reads the key with hidden input, so it never sits in the chat history.
LLUNG_<PROVIDER>_API_KEY overrides for one shell.";

pub const SETTINGS_USAGE: &str = "\
Usage: /settings [list] | /settings <key> | /settings set <key> <value> | /settings unset <key>

Every option lives in one file, settings.json in the config directory
(~/.config/llung, or $XDG_CONFIG_HOME/llung, or $LLUNG_CONFIG_DIR). A
setting's environment variable, when set, wins over the file. Values are
read when they are next used; theme, colorMode, graphics and logFile at
the next launch. Lists take items separated by commas or spaces; flags
take on or off.

Not in the file: places (/places, saved in places.json), API keys (/key,
in the login keyring), and LLUNG_SANDBOX, LLUNG_DATA_DIR and
LLUNG_CONFIG_DIR, which are environment only.";

/// `/settings` subcommands.
#[derive(Debug, PartialEq)]
pub enum SettingsCommand {
    List,
    Show { key: &'static llung_settings::Key },
    Set { key: &'static llung_settings::Key, value: serde_json::Value },
    Unset { key: &'static llung_settings::Key },
}

/// Parse the arguments of `/settings`. A key that is not a setting and
/// a value of the wrong kind are errors that name the problem.
pub fn parse_settings_command(args: &str) -> Result<SettingsCommand, String> {
    let key = |name: &str| {
        llung_settings::keys::find(name)
            .ok_or_else(|| format!("'{name}' is not a setting — /settings lists them"))
    };
    let args = args.trim();
    let (sub, rest) = args.split_once(char::is_whitespace).unwrap_or((args, ""));
    let rest = rest.trim();
    match sub {
        "" | "list" if rest.is_empty() => Ok(SettingsCommand::List),
        "set" => {
            let (name, raw) = rest.split_once(char::is_whitespace).ok_or(SETTINGS_USAGE)?;
            let key = key(name)?;
            let value = key.parse(raw).map_err(|e| format!("{}: {e}", key.name))?;
            Ok(SettingsCommand::Set { key, value })
        }
        "unset" | "reset" if !rest.is_empty() && !rest.contains(char::is_whitespace) => {
            Ok(SettingsCommand::Unset { key: key(rest)? })
        }
        name if rest.is_empty() && !matches!(name, "list" | "unset" | "reset") => {
            Ok(SettingsCommand::Show { key: key(name)? })
        }
        _ => Err(SETTINGS_USAGE.into()),
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum KeyCommand {
    List,
    Set { provider: String },
    Delete { provider: String },
}

/// `/key` subcommands; providers mirror `llung_core::secrets`.
pub fn parse_key_command(args: &str) -> Result<KeyCommand, String> {
    let parts: Vec<&str> = args.split_whitespace().collect();
    match parts.as_slice() {
        [] | ["list"] => Ok(KeyCommand::List),
        ["set", provider] => Ok(KeyCommand::Set {
            provider: provider.to_string(),
        }),
        ["delete", provider] | ["rm", provider] => Ok(KeyCommand::Delete {
            provider: provider.to_string(),
        }),
        _ => Err(KEY_USAGE.into()),
    }
}

pub const PLACES_USAGE: &str = "\
Usage: /places [list] | /workspace [<dir> | reset] | /runs [<dir> | reset]
       | /rw [add <dir> | rm <dir> | list] | /data [add <dir> | rm <dir> | list]

workspace — the code agents read (writes need your approval); default:
            the launch directory
runs      — agents' writable scratch: experiment runs, checkpoints,
            plots; default: the app data dir. Must already exist (an
            unmounted drive is refused, never created)
rw        — extra read/write/exec directories, no approval needed
            (e.g. experiments/ in the workspace); as many as you like
data      — read-only input directories (CSV files, traces)

Changes are saved to ~/.config/llung/places.json. LLUNG_WORKSPACE,
LLUNG_RUNS_DIR override the saved values at launch; LLUNG_RW_BINDS and
LLUNG_RO_BINDS (colon-separated) add to them.";

pub const RUNTIME_USAGE: &str = "\
Usage: /modelserver [url <url> | model <id> | protocol <line|xml|hermes>]   (reset in place of a value removes it)
       /interpreters [add <path> | rm <path>]
       /timeout [<n>s|<n>m|<n>h|<n>d | <secs> | reset]   (bare /timeout shows the runtime settings)

url      — base URL of the local model server for backend=llamacpp,
           including /v1 (LM Studio: http://localhost:1234/v1,
           Ollama: http://localhost:11434/v1); default: llama-server on :9931
model    — the model id to ask that server for; default: the first it lists
protocol — the tool-call format taught to local models; default: read
           from the model's chat template
timeout  — per-evaluation wall-clock cap for repl, gpu:torch and cad
           (one call, not the whole run), raised over the built-in
           120s / 900s / 600s. Read at every evaluation, so running
           sessions pick it up at once; DETACHED trainer runs are not
           bounded by it. The agent's call still passes timeout_secs —
           the cap only raises what that argument may ask for.
<path>   — a Python venv, a bin directory or an interpreter binary;
           interpreters there are used before the ones on PATH

Saved in settings.json (/settings). LLUNG_LLAMA_URL, LLUNG_LLAMA_MODEL,
LLUNG_TOOL_PROTOCOL and LLUNG_MAX_TIMEOUT_SECS, when set, win over the
saved values.";

pub const WEB_USAGE: &str = "Usage: /web fetch <url> [start=<n>] [max_chars=<n>]
       /web download <url> [dest=<path>] [overwrite]
       /web allow [list | add <host> | rm <host> | reset]
       /web download-allow [list | add <host> | rm <host> | reset]

fetch         — GET a public http(s) URL (operator approves each URL;
                github.com routes through the API). Output is paginated.
download      — save ONE http(s) file to <runs>/downloads/<dest> on the
                host (operator approves; hosts limited by download-allow).
allow         — hosts that may be fetched (suffix match; `*` = any public
                host). Replaces the saved list. `reset` clears it.
download-allow — hosts for web_download (default: huggingface.co,github.com).
                Replaces the saved list. `reset` restores default.

Saved in settings.json (/settings). LLUNG_FETCH_ALLOW and
LLUNG_DOWNLOAD_ALLOW, when set, win over the saved values.";

/// `/timeout 5m | 1h | 90 | 2d` -> seconds. Bare numbers are seconds;
/// suffixes combine (`1h30m`). `reset` is handled by the caller.
pub fn parse_duration(raw: &str) -> Option<u64> {
    let mut total = 0u64;
    let mut num = String::new();
    let mut any = false;
    for c in raw.trim().chars() {
        if c.is_ascii_digit() {
            num.push(c);
            continue;
        }
        let unit = match c {
            's' | 'S' => 1,
            'm' | 'M' => 60,
            'h' | 'H' => 3600,
            'd' | 'D' => 86_400,
            _ => return None,
        };
        let n: u64 = num.parse().ok()?;
        total = total.checked_add(n.checked_mul(unit)?)?;
        num.clear();
        any = true;
    }
    if !num.is_empty() {
        // Trailing bare number: seconds.
        total = total.checked_add(num.parse().ok()?)?;
        any = true;
    }
    (any && total > 0).then_some(total)
}

/// `/modelserver`, `/interpreters`. `Ok(None)` = show.
pub fn parse_runtime_command(
    name: &str,
    args: &str,
) -> Result<Option<agent_api::settings::Change>, String> {
    use agent_api::settings::Change;
    let unquote = |s: &str| s.trim().trim_matches('"').trim_matches('\'').to_string();
    let args = args.trim();
    let (sub, rest) = args.split_once(char::is_whitespace).unwrap_or((args, ""));
    let rest = unquote(rest);
    // `reset` in place of a value removes the saved one.
    let value = |rest: String| match rest.as_str() {
        "" => Err(RUNTIME_USAGE.to_string()),
        "reset" => Ok(None),
        _ => Ok(Some(rest)),
    };
    // `/timeout <duration>|reset`: no subcommand, the whole argument
    // IS the value (there is nothing after a subcommand to split off).
    if name == "/timeout" {
        return match args.trim() {
            "" => Ok(None), // bare /timeout shows the runtime settings
            "reset" => Ok(Some(Change::Timeout(None))),
            raw => parse_duration(raw)
                .map(|secs| Some(Change::Timeout(Some(secs))))
                .ok_or_else(|| format!("'{raw}' is not a duration — 5m, 1h, 90, 2d, 1h30m")),
        };
    }
    match (name, sub) {
        (_, "" | "list" | "show") if rest.is_empty() => Ok(None),
        ("/modelserver", "url") => Ok(Some(Change::ServerUrl(value(rest)?))),
        ("/modelserver", "model") => Ok(Some(Change::Model(value(rest)?))),
        ("/modelserver", "protocol") => Ok(Some(Change::ToolProtocol(value(rest)?))),
        ("/interpreters", "add") if !rest.is_empty() => Ok(Some(Change::AddInterpreter(rest))),
        ("/interpreters", "rm" | "remove") if !rest.is_empty() => {
            Ok(Some(Change::RemoveInterpreter(rest)))
        }
        _ => Err(RUNTIME_USAGE.into()),
    }
}

/// `/web fetch|download|allow|download-allow`. `Ok(None)` = show.
pub fn parse_web_command(
    name: &str,
    args: &str,
) -> Result<Option<agent_api::settings::Change>, String> {
    use agent_api::settings::Change;
    let unquote = |s: &str| s.trim().trim_matches('"').trim_matches('\'').to_string();
    let args = args.trim();
    let (sub, rest) = args.split_once(char::is_whitespace).unwrap_or((args, ""));
    let rest = unquote(rest);

    match (sub, rest.as_str()) {
        // /web fetch <url> [start=<n>] [max_chars=<n>]
        ("fetch", url) if !url.is_empty() => {
            let args_json = serde_json::json!({"url": url}).to_string();
            Ok(Some(Change::FetchAllow(vec![args_json])))
        }
        // /web download <url> [dest=<path>] [overwrite]
        ("download", url) if !url.is_empty() => {
            let args_json = serde_json::json!({"url": url}).to_string();
            Ok(Some(Change::DownloadAllow(vec![args_json])))
        }
        // /web allow list|add <host>|rm <host>|reset
        ("allow", "") => Ok(None),
        ("allow", "list") => Ok(None),
        ("allow", "reset") => Ok(Some(Change::FetchAllow(Vec::new()))),
        ("allow", host) => {
            let hosts: Vec<String> = host.split_whitespace()
                .map(|h| h.trim().trim_start_matches('.').to_ascii_lowercase())
                .filter(|h| !h.is_empty())
                .collect();
            if hosts.is_empty() {
                Err("web allow: host required".into())
            } else {
                Ok(Some(Change::FetchAllow(hosts)))
            }
        }
        // /web download-allow list|add <host>|rm <host>|reset
        ("download-allow", "") => Ok(None),
        ("download-allow", "list") => Ok(None),
        ("download-allow", "reset") => Ok(Some(Change::DownloadAllow(Vec::new()))),
        ("download-allow", host) => {
            let hosts: Vec<String> = host.split_whitespace()
                .map(|h| h.trim().trim_start_matches('.').to_ascii_lowercase())
                .filter(|h| !h.is_empty())
                .collect();
            if hosts.is_empty() {
                Err("web download-allow: host required".into())
            } else {
                Ok(Some(Change::DownloadAllow(hosts)))
            }
        }
        _ => Err(WEB_USAGE.into()),
    }
}

/// `/places`, `/workspace`, `/runs`, `/rw`, `/data`. `Ok(None)` = show.
pub fn parse_places_command(
    name: &str,
    args: &str,
) -> Result<Option<agent_api::places::Change>, String> {
    use agent_api::places::Change;
    // Paths may contain spaces: everything after the subcommand is the
    // path; surrounding quotes are dropped.
    let unquote = |s: &str| s.trim().trim_matches('"').trim_matches('\'').to_string();
    let args = args.trim();
    match name {
        "/places" if matches!(args, "" | "list") => Ok(None),
        "/workspace" | "/runs" => {
            let value = match args {
                "" => return Ok(None),
                "reset" => None,
                path => Some(unquote(path)),
            };
            Ok(Some(if name == "/workspace" {
                Change::Workspace(value)
            } else {
                Change::Runs(value)
            }))
        }
        "/data" | "/rw" => {
            let rw = name == "/rw";
            let (sub, rest) = args.split_once(char::is_whitespace).unwrap_or((args, ""));
            match (sub, unquote(rest)) {
                ("" | "list", _) => Ok(None),
                ("add", p) if !p.is_empty() => {
                    Ok(Some(if rw { Change::AddRw(p) } else { Change::AddData(p) }))
                }
                ("rm" | "remove", p) if !p.is_empty() => {
                    Ok(Some(if rw { Change::RemoveRw(p) } else { Change::RemoveData(p) }))
                }
                _ => Err(PLACES_USAGE.into()),
            }
        }
        _ => Err(PLACES_USAGE.into()),
    }
}

/// Effects are keyed by the bare tool name used in manifests
/// (`bash`, `repl`, `gpu:futhark`). `agent` defaults to all local agents.
pub fn parse_grant_command(args: &str) -> Result<GrantCommand, String> {
    let parts: Vec<&str> = args.split_whitespace().collect();
    match parts.as_slice() {
        ["list"] => Ok(GrantCommand::List),
        ["pending"] => Ok(GrantCommand::Pending),
        ["revoke", effect] => Ok(GrantCommand::Revoke {
            effect: effect.to_string(),
            agent: None,
        }),
        ["revoke", effect, agent] => Ok(GrantCommand::Revoke {
            effect: effect.to_string(),
            agent: Some(agent.to_string()),
        }),
        [effect, "perpetual"] => Ok(GrantCommand::Grant {
            effect: effect.to_string(),
            agent: None,
        }),
        [effect, "perpetual", agent] => Ok(GrantCommand::Grant {
            effect: effect.to_string(),
            agent: Some(agent.to_string()),
        }),
        _ => Err(GRANT_USAGE.into()),
    }
}

/// Parse `/invite` arguments into `(peer queries, topic id, display name)`.
/// The first `#`-prefixed token splits peers from the topic; any remaining
/// tokens become the display name (falling back to the topic id).
/// Split `/invite` args into `(peers, topic id, display name)`. The
/// `#<topic>` token is optional: without it the invite targets
/// `default_topic` (the current chat).
pub fn parse_invite_args(
    args: &str,
    default_topic: &str,
) -> std::result::Result<(Vec<String>, String, String), String> {
    let tokens: Vec<&str> = args.split_whitespace().collect();
    let hash_pos = tokens.iter().position(|t| t.starts_with('#'));
    let (peers, topic_id, display_name) = match hash_pos {
        Some(pos) => {
            if pos == 0 {
                return Err("name at least one peer to invite (see /peers)".into());
            }
            let topic_id = tokens[pos].trim_start_matches('#').to_string();
            if topic_id.is_empty() {
                return Err("topic name cannot be empty".into());
            }
            let display_name = if tokens.len() > pos + 1 {
                tokens[pos + 1..].join(" ")
            } else {
                topic_id.clone()
            };
            (
                tokens[..pos].iter().map(|s| s.to_string()).collect(),
                topic_id,
                display_name,
            )
        }
        None => {
            if tokens.is_empty() {
                return Err("usage: /invite <peer> [peer...] [#<topic>] [display name]".into());
            }
            // No #topic: invite to the current chat. (A custom display
            // name requires an explicit topic, since everything here is
            // peer names.)
            let topic_id = default_topic.trim_start_matches('#').to_string();
            if topic_id.is_empty() {
                return Err("no current topic — use /invite <peer> #<topic>".into());
            }
            let display_name = topic_id.clone();
            (
                tokens.iter().map(|s| s.to_string()).collect(),
                topic_id,
                display_name,
            )
        }
    };
    Ok((peers, topic_id, display_name))
}

/// Random 32-byte hex string for `InvitePayload::encryption_key`
/// (reserved for future per-topic encryption).
pub fn random_hex_key() -> String {
    use rand::Rng;
    let mut rng = rand_core::UnwrapErr(rand::rngs::SysRng);
    let mut bytes = [0u8; 32];
    rng.fill_bytes(&mut bytes);
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// `/tools` output: every tool (no arg), or one tool's description,
/// usage, and argument schema (`/tools <name>`).
pub fn format_tool_listing(name: &str) -> Vec<String> {
    crate::local::tool_listing(name)
}

/// Every slash command, one per line, for `/help`.
pub fn help_text() -> Vec<String> {
    vec![
        "Commands:".into(),
        "  /join #<topic> — switch to a topic (and subscribe)".into(),
        "  /id [peer] — your peer id, or the full id of a peer by name, name@key-prefix, or key prefix (for /invite, relay configs and sharing your address)".into(),
        "  /invite <peer> [peer...] [#<topic>] [display name] — invite peers by name, name@key-prefix, or key prefix (default: current chat)".into(),
        "  /agent spawn <name> [backend=llamacpp|lemonade|kimi|kimi-coding|anthropic|qwen] [model=<id>] [thinking=low|medium|high] — spawn a local agent, then invite it like any peer".into(),
        "  /agent spawn … --save — also record the agent in agents.toml so an always-on host (`llung-cli --headless`) restores it".into(),
        "  /key set kimi|anthropic — store a cloud API key in your login keyring from here (hidden input); /key list · /key delete".into(),
        "  /branch — where am I in the chat tree?".into(),
        "  /branch <n> — focus the message n-back; your next message forks the chat there".into(),
        "  /branch up|down — walk to the parent / most recent child message".into(),
        "  /branch next|prev — switch to a sibling branch at the same fork".into(),
        "  /branch tip — return to the newest branch".into(),
        "  /tools [name] — list tools, or show one tool's description and arguments".into(),
        "  /agent spawn <name> again — resume an earlier agent: same identity, topics, watches and unanswered messages; options left out stay as last time".into(),
        "  /agent spawn <running agent> backend=… model=… — move it to another backend or model without a restart (same identity, history, grants; a turn in progress finishes first)".into(),
        "  /settings set agent.defaults.backend <name> (.model, .thinking) — what a new agent name spawns with when the option is left out".into(),
        "  /agent allow <agent> [<being-id>|me] — who may drive an agent (no being: list them); /agent deny <agent> <being-id>|me".into(),
        "  /compact [agent] [backend=… model=… | default | rules] — history compressor (no args lists each agent's choice; default = the compact.defaults.* settings, which new agents start with)".into(),
        "  /remote <request-id> <y|n|always> — answer a permission prompt forwarded from your host (plan C6)".into(),
        "  /remote-stop <host-machine-id> [agent] · /remote-revoke <host-machine-id> <effect> [agent] — signed remote kill switch".into(),
        "  /status — what each local agent is doing (phase, turn time, queue, watches)".into(),
        "  /stop [agent] — abort an agent's running turn (default: all); queued messages and watches stay".into(),
        "  /grant list — standing tool grants per local agent".into(),
        "  /grant <effect> perpetual [agent] — pre-authorize a tool (e.g. bash, repl, gpu:torch); agent defaults to all · or answer Y at a prompt".into(),
        "  /grant revoke <effect> [agent] — remove a standing grant".into(),
        "  /grant pending — show the permission prompt queue".into(),
        "  /key list — API keys per provider · /key set <provider> — store one (hidden input, login keyring) · /key delete <provider>".into(),
        "  /plot <csv-path> [kind=scatter|histogram|cdf] [x=col] [y=col] [z=col] — run plot_device on a file yourself".into(),
        "  /places [list] — where agents work: workspace (code), runs (writable scratch: checkpoints, plots), rw (extra writable), data (read-only), and the file they are saved in".into(),
        "  /workspace <dir>|reset · /runs <dir>|reset · /rw add|rm <dir> · /data add|rm <dir> — change them (saved; agents are told next turn)".into(),
        "  /modelserver [url <url> | model <id> | protocol <name>] — the local model server for backend=llamacpp (saved; used by agents spawned afterwards)".into(),
        "  /timeout [5m | 1h | 90 | reset] — per-evaluation cap for repl/gpu:torch/cad, over the built-in 120s/900s/600s (saved; applies live)".into(),
        "  /web fetch <url> — GET a public http(s) URL (operator approves each URL)".into(),
        "  /web download <url> — save a file to <runs>/downloads/ (hosts limited by download-allow)".into(),
        "  /web allow [list|add <host>|rm <host>|reset] — hosts that may be fetched".into(),
        "  /web download-allow [list|add <host>|rm <host>|reset] — hosts for web_download".into(),
        "  /interpreters [add <path> | rm <path>] — venvs or directories whose interpreters agents use ahead of PATH (saved)".into(),
        "  /settings [<key>] — every option, its value and where it comes from · /settings set <key> <value> · /settings unset <key> (saved in settings.json)".into(),
        "  /attach <path> [caption] — send an image, a PDF or a text file (kept on the relays: images up to 8 MiB, documents up to 32 MiB)".into(),
        "  /save [<file name | id> [directory]] — list the topic's attachments, or write one to disk (default: Downloads)".into(),
        "  /peers · /chats · /media — toggle the sidebars".into(),
        "  /theme <name | light/dark | path.json> · /theme reload — theme picker".into(),
        "  /quit — exit".into(),
        "  Ctrl+L — redraw the screen (if anything scrambled it)".into(),
        "Example — spawn an agent and ask it to plot:".into(),
        "  /agent spawn plotter backend=lemonade".into(),
        "  /invite plotter #introductions".into(),
        "  @plotter plot cos(x)*sin(y)".into(),
        "Example — fork the conversation:".into(),
        "  /branch 3          (next message replies 3 messages back)".into(),
        "  actually, let's talk about Y".into(),
        "  /branch tip        (back to the newest branch)".into(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_command_parsing() {
        assert_eq!(parse_key_command(""), Ok(KeyCommand::List));
        assert_eq!(parse_key_command("list"), Ok(KeyCommand::List));
        assert_eq!(
            parse_key_command("set kimi"),
            Ok(KeyCommand::Set { provider: "kimi".into() })
        );
        assert_eq!(
            parse_key_command("delete kimi"),
            Ok(KeyCommand::Delete { provider: "kimi".into() })
        );
        assert_eq!(
            parse_key_command("rm kimi"),
            Ok(KeyCommand::Delete { provider: "kimi".into() })
        );
        assert!(parse_key_command("set").is_err());
        assert!(parse_key_command("set a b").is_err());
        assert!(parse_key_command("frobnicate kimi").is_err());
    }

    #[test]
    fn settings_command_parsing() {
        use llung_settings::keys;
        use serde_json::json;
        let p = parse_settings_command;
        assert_eq!(p(""), Ok(SettingsCommand::List));
        assert_eq!(p(" list "), Ok(SettingsCommand::List));
        assert_eq!(p("theme"), Ok(SettingsCommand::Show { key: &keys::THEME }));
        assert_eq!(
            p("set modelServer.url http://localhost:1234/v1"),
            Ok(SettingsCommand::Set { key: &keys::MODEL_SERVER_URL, value: json!("http://localhost:1234/v1") })
        );
        assert_eq!(
            p("set web.fetchAllow github.com, arxiv.org"),
            Ok(SettingsCommand::Set { key: &keys::FETCH_ALLOW, value: json!(["github.com", "arxiv.org"]) })
        );
        assert_eq!(
            p("set agent.allowBlockingWaits on"),
            Ok(SettingsCommand::Set { key: &keys::ALLOW_BLOCKING_WAITS, value: json!(true) })
        );
        assert_eq!(p("unset repl.timeoutSecs"), Ok(SettingsCommand::Unset { key: &keys::REPL_TIMEOUT }));
        assert!(p("set agent.maxToolSteps many").unwrap_err().contains("agent.maxToolSteps"));
        assert!(p("set nope 1").unwrap_err().contains("not a setting"));
        assert!(p("nope").unwrap_err().contains("not a setting"));
        for usage in ["set theme", "set", "unset", "unset a b", "list extra"] {
            assert_eq!(p(usage), Err(SETTINGS_USAGE.to_string()), "{usage}");
        }
    }

    #[test]
    fn grant_command_parsing() {
        assert_eq!(parse_grant_command("list"), Ok(GrantCommand::List));
        {
            use agent_api::places::Change;
            let p = |n: &str, a: &str| format!("{:?}", parse_places_command(n, a));
            assert_eq!(p("/places", ""), "Ok(None)");
            assert_eq!(p("/places", "list"), "Ok(None)");
            assert_eq!(p("/rw", "list"), "Ok(None)");
            assert!(p("/places", "x").starts_with("Err"));
            assert_eq!(p("/workspace", ""), "Ok(None)");
            assert_eq!(p("/workspace", "reset"), format!("{:?}", Ok::<_, String>(Some(Change::Workspace(None)))));
            assert_eq!(
                p("/runs", " \"/mnt/big drive/runs\" "),
                format!("{:?}", Ok::<_, String>(Some(Change::Runs(Some("/mnt/big drive/runs".into())))))
            );
            assert_eq!(p("/data", "add ~/Code/data"), format!("{:?}", Ok::<_, String>(Some(Change::AddData("~/Code/data".into())))));
            assert_eq!(p("/data", "rm /x"), format!("{:?}", Ok::<_, String>(Some(Change::RemoveData("/x".into())))));
            assert_eq!(p("/rw", "add experiments"), format!("{:?}", Ok::<_, String>(Some(Change::AddRw("experiments".into())))));
            assert_eq!(p("/rw", "rm /x"), format!("{:?}", Ok::<_, String>(Some(Change::RemoveRw("/x".into())))));
            assert_eq!(p("/data", ""), "Ok(None)");
            assert!(p("/data", "add").starts_with("Err"));
            assert!(p("/data", "zap /x").starts_with("Err"));
        }
        assert_eq!(parse_grant_command("pending"), Ok(GrantCommand::Pending));
        assert_eq!(
            parse_grant_command("bash perpetual"),
            Ok(GrantCommand::Grant { effect: "bash".into(), agent: None })
        );
        assert_eq!(
            parse_grant_command("repl perpetual plotter"),
            Ok(GrantCommand::Grant { effect: "repl".into(), agent: Some("plotter".into()) })
        );
        assert_eq!(
            parse_grant_command("revoke bash"),
            Ok(GrantCommand::Revoke { effect: "bash".into(), agent: None })
        );
        assert_eq!(
            parse_grant_command("revoke gpu:futhark plotter"),
            Ok(GrantCommand::Revoke {
                effect: "gpu:futhark".into(),
                agent: Some("plotter".into())
            })
        );
        assert!(parse_grant_command("").unwrap_err().contains("Usage"));
        assert!(parse_grant_command("bash").unwrap_err().contains("Usage"));
        assert!(parse_grant_command("bash forever").unwrap_err().contains("Usage"));
    }

    #[test]
    fn timeout_command_parsing() {
        use agent_api::settings::Change;
        let p = parse_runtime_command;
        assert_eq!(p("/timeout", ""), Ok(None));
        assert_eq!(p("/timeout", "reset"), Ok(Some(Change::Timeout(None))));
        assert_eq!(p("/timeout", "90"), Ok(Some(Change::Timeout(Some(90)))));
        assert_eq!(p("/timeout", "5m"), Ok(Some(Change::Timeout(Some(300)))));
        assert_eq!(p("/timeout", "1h"), Ok(Some(Change::Timeout(Some(3600)))));
        assert_eq!(p("/timeout", "2d"), Ok(Some(Change::Timeout(Some(172_800)))));
        assert_eq!(p("/timeout", "1h30m"), Ok(Some(Change::Timeout(Some(5400)))));
        assert!(p("/timeout", "soon").unwrap_err().contains("not a duration"));
        assert!(p("/timeout", "0").unwrap_err().contains("not a duration"));
    }

    #[test]
    fn runtime_command_parsing() {
        use agent_api::settings::Change;
        let p = parse_runtime_command;
        assert_eq!(p("/modelserver", ""), Ok(None));
        assert_eq!(p("/interpreters", " list "), Ok(None));
        assert_eq!(
            p("/modelserver", "url http://localhost:1234/v1"),
            Ok(Some(Change::ServerUrl(Some("http://localhost:1234/v1".into()))))
        );
        assert_eq!(p("/modelserver", "url reset"), Ok(Some(Change::ServerUrl(None))));
        assert_eq!(
            p("/modelserver", "model qwen/qwen4-35b-a3b"),
            Ok(Some(Change::Model(Some("qwen/qwen4-35b-a3b".into()))))
        );
        assert_eq!(p("/modelserver", "model reset"), Ok(Some(Change::Model(None))));
        assert_eq!(
            p("/modelserver", "protocol xml"),
            Ok(Some(Change::ToolProtocol(Some("xml".into()))))
        );
        assert_eq!(
            p("/interpreters", "add \"/Users/me/my venvs/tool\""),
            Ok(Some(Change::AddInterpreter("/Users/me/my venvs/tool".into())))
        );
        assert_eq!(
            p("/interpreters", "rm .venv/python-tool"),
            Ok(Some(Change::RemoveInterpreter(".venv/python-tool".into())))
        );
        for (name, args) in [
            ("/modelserver", "url"),
            ("/modelserver", "port 1234"),
            ("/modelserver", "add /x"),
            ("/interpreters", "add"),
            ("/interpreters", "url http://x"),
            ("/interpreters", "list extra"),
        ] {
            assert!(p(name, args).is_err(), "{name} {args}");
        }
    }

    #[test]
    fn parse_invite_basic() {
        let (peers, topic, display) = parse_invite_args("alice bob #book-club", "default").unwrap();
        assert_eq!(peers, vec!["alice", "bob"]);
        assert_eq!(topic, "book-club");
        assert_eq!(display, "book-club");
    }

    #[test]
    fn parse_invite_with_display_name() {
        let (peers, topic, display) =
            parse_invite_args("agent1 #book-club The Book Club", "default").unwrap();
        assert_eq!(peers, vec!["agent1"]);
        assert_eq!(topic, "book-club");
        assert_eq!(display, "The Book Club");
    }

    #[test]
    fn parse_invite_defaults_to_current_topic() {
        let (peers, topic, display) = parse_invite_args("plotter", "introductions").unwrap();
        assert_eq!(peers, vec!["plotter"]);
        assert_eq!(topic, "introductions");
        assert_eq!(display, "introductions");

        // A stray '#' on the default topic must not break anything.
        let (_, topic, _) = parse_invite_args("plotter helper", "#introductions").unwrap();
        assert_eq!(topic, "introductions");
    }

    #[test]
    fn parse_invite_requires_args() {
        assert!(
            parse_invite_args("", "introductions")
                .unwrap_err()
                .contains("usage")
        );
        // No topic given and no current topic to fall back on.
        assert!(
            parse_invite_args("alice", "")
                .unwrap_err()
                .contains("no current topic")
        );
    }

    #[test]
    fn parse_invite_requires_peers_and_topic() {
        assert!(
            parse_invite_args("#topic", "default")
                .unwrap_err()
                .contains("peer")
        );
        assert!(
            parse_invite_args("alice #", "default")
                .unwrap_err()
                .contains("empty")
        );
    }

    #[test]
    fn random_key_is_64_hex_chars() {
        let key = random_hex_key();
        assert_eq!(key.len(), 64);
        assert!(key.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn tools_listing_shows_every_tool_then_details() {
        let lines = format_tool_listing("");
        assert!(lines[0].starts_with("Tools:"));
        for spec in agent::tools::available_tools() {
            assert!(
                lines.iter().any(|l| l.contains(spec.name)),
                "listing must include {}",
                spec.name
            );
        }

        // Detail view: description, usage, and the argument schema.
        let lines = format_tool_listing("artist");
        assert!(lines[0].starts_with("artist — "));
        assert!(lines.iter().any(|l| l.starts_with("usage: ")));
        let schema = lines
            .iter()
            .position(|l| l.starts_with("arguments (JSON schema):"))
            .expect("schema section");
        assert!(lines[schema + 1..].iter().any(|l| l.contains("\"seed\"")));
        assert!(lines[schema + 1..].iter().any(|l| l.contains("\"style\"")));

        assert!(format_tool_listing("nope")[0].contains("Unknown tool"));
    }
}
