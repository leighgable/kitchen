//! Slash-command implementations extracted from `tui::App` (B1
//! slice 5): invite, attach, places, keys, plot, grant-pending.

use crate::commands::parse_invite_args;
use crate::paths::normalize_plot_path;
use crate::spawn::stored_spawn;
use crate::util::tier_label;
use crate::{ClientCore, ClientEvent, ViewDisposition};
use libp2p::{PeerId, gossipsub::IdentTopic};
use llung_core::network::message::{Attachment, ChatMessage, MessageKind};
use llung_core::identity::crypto::encrypt_to_public_key;
use llung_core::network::NetworkCommand;
use llung_core::protocol::invite::InvitePayload;
use llung_core::storage::db::Database;
use llung_core::utils::generate_cid_from_bytes;
use std::error::Error;

impl ClientCore {

    pub async fn handle_invite_command(
        &mut self,
        args: &str,
        db: &Database,
    ) -> std::result::Result<(), String> {
        let (peer_queries, topic_id, display_name) =
            parse_invite_args(args, &self.current_topic)?;

        let mut local_targets: Vec<String> = Vec::new();
        let mut remote_targets: Vec<PeerId> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut errors: Vec<String> = Vec::new();

        for q in &peer_queries {
            // Exact local-agent name first, then case-insensitive; a
            // `name@prefix` or being-id query falls through to resolve_peer.
            let local = self
                .agent_cmd_txs
                .keys()
                .find(|n| n.as_str() == q)
                .or_else(|| self.agent_cmd_txs.keys().find(|n| n.eq_ignore_ascii_case(q)))
                .cloned();
            let id = match local {
                Some(name) => Ok(name),
                None => self.resolve_peer(q).map(|pid| pid.to_base58()),
            };
            let id = match id {
                Ok(id) => id,
                Err(e) => {
                    errors.push(e);
                    continue;
                }
            };
            if !seen.insert(id.clone()) {
                continue;
            }

            // A local agent's being_id may resolve through known_peers too
            // (e.g. `plotter@12D3ab`): find the agent whose name matches
            // the resolved peer record so it joins directly, with no DM.
            let agent_name = if self.agent_cmd_txs.contains_key(&id) {
                Some(id.clone())
            } else {
                let peer_name = self.known_peers.get(&id).map(|p| p.name.as_str());
                peer_name.and_then(|pn| {
                    self.agent_cmd_txs
                        .keys()
                        .find(|n| n.eq_ignore_ascii_case(pn))
                        .cloned()
                })
            };
            if let Some(name) = agent_name {
                if !local_targets.contains(&name) {
                    local_targets.push(name);
                }
            } else {
                match id.parse::<PeerId>() {
                    Ok(pid) => remote_targets.push(pid),
                    Err(e) => errors.push(format!("'{q}' is not a valid peer id: {e}")),
                }
            }
        }

        // ── Local agents: direct join, no encrypted DM ──
        for name in &local_targets {
            // It is a peer like any other — we just also hold its command
            // channel, so tell it to join directly instead of DMing itself.
            if let Some(tx) = self.agent_cmd_txs.get(name) {
                let _ = tx.send(NetworkCommand::SubscribeTopic {
                    topic: IdentTopic::new(&topic_id),
                }).await;
            }
            // The network now delivers the topic; the agent LOOP
            // must also stop filtering it out, or it never answers.
            if let Some(agent_tx) = self.agent_grant_txs.get(name) {
                let _ = agent_tx
                    .send(agent_api::AgentCommand::JoinTopic { topic: topic_id.clone() })
                    .await;
            }
            // Remembered, so a resumed agent answers here too.
            if let Some(mut spec) = stored_spawn(db, name)
                && !spec.topics.contains(&topic_id)
            {
                spec.topics.push(topic_id.clone());
                let being = db
                    .agent_spawn_load_all()
                    .ok()
                    .and_then(|all| all.into_iter().find(|(n, _, _)| n == name))
                    .map(|(_, b, _)| b);
                if let (Some(being), Ok(json)) = (being, serde_json::to_string(&spec)) {
                    let _ = db.agent_spawn_save(name, &being, &json);
                }
            }
        }

        // Plan C3: ONE shared key per topic (reuse the stored one or mint
        // it), so every invitee can read the others. Sealed into the
        // invite DM; the engine seals the topic's gossipsub payloads.
        let mut invited_names: Vec<String> = local_targets.clone();
        if !remote_targets.is_empty() {
            let topic_key_hex = llung_core::network::topic_crypto::TopicKey(
                self.ensure_topic_key(&topic_id),
            )
            .to_hex();

            // ── Remote peers: encrypted DM invite ──
            for target in &remote_targets {
                let id = target.to_base58();
                let short = crate::distinct_id_prefix(
                    &id,
                    self.known_peers.keys().filter(|o| **o != id),
                    8,
                );
                let short = short.as_str();
                let info = self.known_peers.get(&id);
                let label = match info.map(|i| i.name.as_str()).filter(|n| !n.is_empty()) {
                    Some(name) => format!("{name}@{short}"),
                    None => short.to_string(),
                };
                let Some(pk) = info.and_then(|i| i.enc_public_key) else {
                    errors.push(format!("'{label}': no encryption key yet — wait for their presence"));
                    continue;
                };

                let payload = InvitePayload {
                    topic_id: topic_id.clone(),
                    encryption_key: topic_key_hex.clone(),
                    display_name: display_name.clone(),
                    invited_by: self.my_name.clone(),
                    timestamp: chrono::Utc::now().timestamp(),
                };
                let sent = serde_json::to_vec(&payload)
                    .map_err(|e| e.to_string())
                    .and_then(|json| encrypt_to_public_key(&pk, &json).map_err(|e| e.to_string()));
                let encrypted = match sent {
                    Ok(enc) => enc,
                    Err(e) => {
                        errors.push(format!("'{label}': {e}"));
                        continue;
                    }
                };

                let tx = self.cmd_tx.as_ref().ok_or("network not connected")?;
                match tx.send(NetworkCommand::SendDirectMessage {
                    target: *target,
                    payload: encrypted,
                }).await {
                    Ok(()) => invited_names.push(label),
                    Err(e) => errors.push(format!("'{label}': failed to send invite: {e}")),
                }
            }
        }

        if invited_names.is_empty() {
            return Err(errors.join("\n"));
        }

        // Join the topic ourselves; the frontend re-renders the view
        // (TopicJoined) BEFORE the notice, matching the old order.
        self.join_topic(&topic_id);
        self.emit(ClientEvent::TopicJoined { topic: topic_id.clone() });

        let mut msg = format!(
            "Invited {} to '{display_name}' — now in #{topic_id}",
            invited_names.join(", ")
        );
        for e in errors {
            msg.push_str(&format!("\n✗ {e}"));
        }
        self.notice(msg);
        Ok(())
    }

    pub async fn send_attachment(
        &mut self,
        path: &std::path::Path,
        caption: Option<String>,
        db: &Database,
    ) -> Result<(), Box<dyn Error>> {
        let bytes = std::fs::read(path)?;

        let cid = generate_cid_from_bytes(&bytes)?;
        db.save_avatar_cache(&cid, &bytes)?;

        let attachment = Attachment::from_path(path.to_str().unwrap_or("unknown"), cid.clone())?;

        if let Some(tx) = &self.cmd_tx {
            tx.send(NetworkCommand::ProvideMediaCid { cid: cid.clone() })
                .await?;
            // Images and documents the transfer protocol carries also
            // go into the relay caches, so peers behind NATs and your
            // other devices can fetch them later.
            let mime = attachment.mime_type.clone();
            match llung_core::media::image::validate_put(&cid, &mime, &bytes) {
                Ok(()) => {
                    tx.send(NetworkCommand::PublishImage {
                        cid: cid.clone(),
                        mime_type: mime,
                        data: bytes.clone(),
                    })
                    .await?;
                }
                Err(reason) => self.notice(format!(
                    "{} is not kept on the relays ({reason}): only peers connected now can fetch it",
                    attachment.filename
                )),
            }
        }

        let timestamp = chrono::Utc::now().timestamp();
        let msg = ChatMessage {
            id: generate_cid_from_bytes(
                &(self.peer_id.clone() + &cid + &timestamp.to_string()).as_bytes(),
            )
            .unwrap_or_else(|_| uuid::Uuid::new_v4().to_string()),
            topic: self.current_topic.clone(),
            parent_id: None,
            sender_id: self.peer_id.clone(),
            sender_name: self.my_name.clone(),
            content: caption.clone().unwrap_or_default(),
            timestamp: timestamp as u64,
            kind: MessageKind::Media(attachment.clone()),
            attachment: Some(attachment.clone()),
        };

        db.save_message(&msg)?;
        self.dag_insert(&msg);

        if let Some(tx) = &self.cmd_tx {
            tx.send(NetworkCommand::PublishMessage {
                topic: IdentTopic::new(&self.current_topic),
                contents: serde_json::to_vec(&msg)?,
            })
            .await?;
        }

        // Own message on the focused branch: always rendered. The
        // frontend decodes the image thumbnail on the render path
        // (B1-CLIENT-EXTRACTION slice 5).
        self.emit(ClientEvent::MessageStored {
            msg,
            view: ViewDisposition::Render,
        });
        Ok(())
    }

    /// `/key list`: which providers have a stored key (env override not
    /// visible to the keyring — mentioned for completeness).
    /// The attachments of the current topic, newest first.
    fn topic_attachments(&self, db: &Database) -> Vec<Attachment> {
        let mut found: Vec<Attachment> = db
            .load_messages_for_topic(&self.current_topic)
            .unwrap_or_default()
            .into_iter()
            .filter_map(|msg| match msg.kind {
                MessageKind::Media(attachment) => Some(attachment),
                _ => msg.attachment,
            })
            .collect();
        found.reverse();
        found
    }

    /// `/save`: without a name, list the current topic's attachments;
    /// with one, write that attachment to `<directory>` (default: the
    /// downloads directory). The name is a file name or the start of a
    /// content id; the newest match is saved. A file already there is
    /// kept: the copy gets a numbered name. An attachment that is not
    /// on this device yet is requested from the relays instead.
    pub fn save_attachment(&mut self, db: &Database, args: &str) {
        let attachments = self.topic_attachments(db);
        let (name, dir) = split_save_args(args);
        if name.is_empty() {
            if attachments.is_empty() {
                self.notice(format!("no attachments in #{}", self.current_topic));
                return;
            }
            self.notice(format!("Attachments in #{} (newest first):", self.current_topic));
            for a in attachments.iter().take(20) {
                let here = db.get_avatar_cache(&a.cid).ok().flatten().is_some();
                self.notice(format!(
                    "  {} · {} · {}{}",
                    a.filename,
                    human_size(a.size_bytes),
                    &a.cid[..a.cid.len().min(12)],
                    if here { "" } else { " · not fetched yet" }
                ));
            }
            self.notice("  /save <file name | id> [directory] writes one to disk");
            return;
        }
        let wanted = attachments
            .iter()
            .find(|a| a.filename == name || (name.len() >= 6 && a.cid.starts_with(&name)));
        let Some(attachment) = wanted else {
            self.notice(format!("no attachment named '{name}' in #{} — /save lists them", self.current_topic));
            return;
        };
        let Some(bytes) = db.get_avatar_cache(&attachment.cid).ok().flatten() else {
            self.fetch_image_from_relays(&attachment.cid);
            self.notice(format!(
                "{} is not on this device yet — asking the relays; /save it again in a moment",
                attachment.filename
            ));
            return;
        };
        let dir = match dir {
            Some(dir) => std::path::PathBuf::from(shellexpand::tilde(&dir).as_ref()),
            None => dirs::download_dir()
                .or_else(dirs::document_dir)
                .unwrap_or_else(|| llung_core::identity::session::data_dir().join("downloads")),
        };
        match write_unique(&dir, &attachment.filename, &bytes) {
            Ok(path) => self.notice(format!("✓ saved {} ({})", path.display(), human_size(bytes.len() as u64))),
            Err(e) => self.notice(format!("✗ could not save {}: {e}", attachment.filename)),
        }
    }

    /// `/key list`: which providers have a stored key (env override not
    /// visible to the keyring — mentioned for completeness).
    pub async fn key_list_lines(&mut self) -> Vec<String> {
        let mut lines = Vec::new();
        for provider in agent_api::config::BackendKind::KEY_PROVIDERS {
            match llung_core::secrets::has_api_key(provider).await {
                true => lines.push(format!("{provider}: set")),
                false => lines.push(format!(
                    "{provider}: not set — `/key set {provider}` or LLUNG_{}_API_KEY",
                    provider.to_ascii_uppercase()
                )),
            }
        }
        lines
    }

    /// `/places`: where agents work on this machine.
    pub fn places_show(&mut self) -> Vec<String> {
        let mut lines = vec!["Agent places (workspace · runs · rw · data):".to_string()];
        for line in crate::local::places_lines() {
            lines.push(format!("  {line}"));
        }
        lines.push(
            "  change: /workspace <dir>|reset · /runs <dir>|reset · /rw add|rm <dir> · /data add|rm <dir>".to_string(),
        );
        lines
    }

    /// `/workspace`, `/runs`, `/data add|rm`: apply, save, and report.
    /// Local agents adopt the change at their next turn (their prompt
    /// leads with a NOTICE of what changed) and REPL sessions restart
    /// on next use — nothing is published to the network: paths are
    /// machine-local.
    pub fn places_change(&mut self, change: agent_api::places::Change) {
        match crate::local::places_change(change) {
            Err(e) => self.notice(format!("✗ {e}")),
            Ok(report) => {
                if report.changes.is_empty() {
                    self.notice("places unchanged");
                }
                for c in &report.changes {
                    self.notice(format!("✓ {c}"));
                }
                for w in &report.warnings {
                    self.notice(format!("⚠ {w}"));
                }
                if !report.changes.is_empty() {
                    let n = self.agent_grant_txs.len();
                    if n > 0 {
                        self.notice(format!(
                            "{n} local agent(s) will be told at their next turn; their REPL \
                             sessions restart on next use"
                        ));
                    }
                }
            }
        }
    }

    /// `/settings`: list, show, save or remove a setting, reported as
    /// notices.
    pub fn settings_command(&mut self, command: crate::commands::SettingsCommand) {
        use crate::commands::SettingsCommand;
        let shown = |key: &llung_settings::Key| match key.resolved() {
            Some((value, source)) => format!("{value}  ({})", source.label()),
            None => "(default)".to_string(),
        };
        match command {
            SettingsCommand::List => {
                let file = llung_settings::file()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "no settings file: no config directory".into());
                self.notice(format!("Settings ({file}):"));
                for key in llung_settings::keys::ALL {
                    self.notice(format!("  {:<34} {}", key.name, shown(key)));
                }
                if let Some(err) = llung_settings::load_error() {
                    self.notice(format!("⚠ could not read the settings file: {err}"));
                }
                self.notice("  change: /settings set <key> <value> · /settings unset <key> · /settings <key> describes one");
            }
            SettingsCommand::Show { key } => {
                self.notice(format!("{} = {}", key.name, shown(key)));
                self.notice(format!("  {}", key.about));
                if let Some(var) = key.env {
                    self.notice(format!("  environment variable: {var} (wins over the file)"));
                }
            }
            SettingsCommand::Set { key, value } => match key.save(Some(value)) {
                Err(e) => self.notice(format!("✗ {}: {e}", key.name)),
                Ok(()) => {
                    let at = llung_settings::file()
                        .map(|file| format!(" — saved to {}", file.display()))
                        .unwrap_or_default();
                    match key.resolved() {
                        Some((value, llung_settings::Source::Env(var))) => self.notice(format!(
                            "⚠ {}{at}, but {var} is set in the environment and wins: {value}",
                            key.name
                        )),
                        Some((value, _)) => self.notice(format!("✓ {} = {value}{at}", key.name)),
                        None => self.notice(format!("✓ {}{at}", key.name)),
                    }
                }
            },
            SettingsCommand::Unset { key } => match key.save(None) {
                Err(e) => self.notice(format!("✗ {}: {e}", key.name)),
                Ok(()) => self.notice(format!("✓ {} = {}", key.name, shown(key))),
            },
        }
    }

    /// `/modelserver`, `/interpreters`: the runtime settings.
    pub fn runtime_show(&mut self) -> Vec<String> {
        let mut lines = vec!["Runtime (model server · interpreters):".to_string()];
        for line in crate::local::runtime_lines() {
            lines.push(format!("  {line}"));
        }
        lines.push(
            "  change: /modelserver url|model|protocol <value>|reset · /interpreters add|rm <path>"
                .to_string(),
        );
        lines
    }

    /// `/modelserver …`, `/interpreters add|rm`: apply, save, and
    /// report. Nothing is published to the network.
    pub fn runtime_change(&mut self, change: agent_api::settings::Change) {
        use agent_api::settings::Change;
        let scope = match change {
            Change::AddInterpreter(_) | Change::RemoveInterpreter(_) => {
                "interpreter sessions started from now on use it; running sessions keep theirs"
            }
            Change::Timeout(_) => {
                "read at every evaluation, including running sessions' next call"
            }
            _ => "agents spawned from now on use it; running agents keep theirs",
        };
        match crate::local::runtime_change(change) {
            Err(e) => self.notice(format!("✗ {e}")),
            Ok(report) => {
                if report.changes.is_empty() {
                    self.notice("runtime settings unchanged");
                }
                for c in &report.changes {
                    self.notice(format!("✓ {c} — {scope}"));
                }
                for w in &report.warnings {
                    self.notice(format!("⚠ {w}"));
                }
            }
        }
    }

    /// `/grant pending`: the prompt queue, as display lines.
    pub fn grant_pending_lines(&self) -> Vec<String> {
        if let Some(req) = &self.pending_perm {
            vec![format!(
                "pending: {} asks `{}`{} — answer with y/Y/n",
                req.agent_name,
                req.effect,
                tier_label(req.tier)
            )]
        } else if !self.perm_queue.is_empty() {
            vec![format!("{} permission request(s) queued", self.perm_queue.len())]
        } else {
            vec!["no pending permission requests".to_string()]
        }
    }

    /// `/key delete <provider>`: remove a stored key.
    pub async fn delete_key(&mut self, provider: String) {
        match llung_core::secrets::delete_api_key(&provider).await {
            Ok(true) => self.notice(format!("deleted {provider} API key")),
            Ok(false) => self.notice(format!("no stored {provider} key")),
            Err(e) => self.notice(format!("✗ {e}")),
        }
    }

    /// Store the masked-entry buffer (the TUI owns the buffer; the
    /// client owns the keyring side).
    pub async fn store_key(&mut self, provider: String, key: String) {
        if key.is_empty() {
            self.notice(format!("key entry for '{provider}' cancelled (empty)"));
            return;
        }
        match llung_core::secrets::store_api_key(&provider, &key).await {
            Ok(()) => self.notice(format!(
                "🔑 stored {provider} API key in the {store}",
                provider = provider,
                store = llung_core::secrets::STORE_NAME
            )),
            Err(e) => self.notice(format!(
                "✗ storing {provider} key failed: {e}",
                provider = provider
            )),
        }
    }

    /// `/plot <path> [kind=…] [x=col] [y=col] [z=col] [bins=N]` — parse
    /// into plot_device arguments. Ok((call_id, arguments_json)).
    pub fn prepare_plot(&self, args: &str) -> Result<(String, String), String> {
        let mut parts = args.split_whitespace();
        let Some(path) = parts.next() else {
            return Err(
                "Usage: /plot <csv-path> [kind=scatter|histogram|cdf] [x=col] [y=col] [z=col] [bins=N]"
                    .to_string(),
            );
        };
        let mut map = serde_json::json!({
            "path": normalize_plot_path(path),
        });
        for kv in parts {
            let Some((k, v)) = kv.split_once('=') else {
                return Err(format!(
                    "Usage: /plot <csv-path> [kind=…] [x=col] [y=col] [z=col] [bins=N] — '{kv}' is not key=value"
                ));
            };
            map[k] = serde_json::Value::String(v.to_string());
        }
        let arguments = map.to_string();
        let call_id = generate_cid_from_bytes(
            &(self.peer_id.clone() + &arguments).as_bytes(),
        )
        .unwrap_or_else(|_| uuid::Uuid::new_v4().to_string());
        Ok((call_id, arguments))
    }

    /// Run plot_device on prepared arguments.
    pub async fn run_plot(arguments: &str) -> Result<String, String> {
        crate::local::run_tool("plot_device", arguments).await
    }
}

/// `/save` arguments: the attachment's name (quotes dropped) and the
/// directory after it, if any.
fn split_save_args(args: &str) -> (String, Option<String>) {
    let args = args.trim();
    let (name, rest) = match args.strip_prefix('"').and_then(|quoted| quoted.split_once('"')) {
        Some((name, rest)) => (name, rest),
        None => args.split_once(char::is_whitespace).unwrap_or((args, "")),
    };
    let dir = rest.trim().trim_matches('"');
    (name.to_string(), (!dir.is_empty()).then(|| dir.to_string()))
}

/// 950 -> "950 B", 3456 -> "3.4 KiB", 5 MiB -> "5.0 MiB".
fn human_size(bytes: u64) -> String {
    match bytes {
        b if b < 1024 => format!("{b} B"),
        b if b < 1024 * 1024 => format!("{:.1} KiB", b as f64 / 1024.0),
        b => format!("{:.1} MiB", b as f64 / (1024.0 * 1024.0)),
    }
}

/// Write `bytes` into `dir` (created if missing) under the last path
/// component of `filename`, or under `attachment` when that is not a
/// plain file name. A file already there is left alone: ` (1)`, ` (2)`…
/// goes before the extension. Returns the path written.
fn write_unique(dir: &std::path::Path, filename: &str, bytes: &[u8]) -> Result<std::path::PathBuf, String> {
    use std::io::Write;
    // The name comes from the sender: keep the file name only.
    let name = std::path::Path::new(filename)
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty() && *n != "." && *n != "..")
        .unwrap_or("attachment");
    let (stem, ext) = match name.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() => (stem, format!(".{ext}")),
        _ => (name, String::new()),
    };
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for n in 0..1000 {
        let candidate = if n == 0 { name.to_string() } else { format!("{stem} ({n}){ext}") };
        let path = dir.join(candidate);
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(mut file) => {
                file.write_all(bytes).map_err(|e| format!("{}: {e}", path.display()))?;
                return Ok(path);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("{}: {e}", path.display())),
        }
    }
    Err(format!("{} already holds 1000 copies of {name}", dir.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ClientCore, ClientEvent, CoreConfig, PeerRecord};
    use libp2p::identity::Keypair;
    use llung_core::identity::machine::MachineIdentity;

    fn test_core(db_path: &str) -> ClientCore {
        let kp = Keypair::generate_ed25519();
        let machine = MachineIdentity {
            peer_id: kp.public().to_peer_id(),
            keypair: kp,
            device_name: "test".into(),
            being_id: String::new(),
        };
        ClientCore::new(
            CoreConfig {
                db_path: db_path.into(),
                chat_topic: "introductions".into(),
                relays: Vec::new(),
            },
            machine,
        )
    }

    fn temp_db(name: &str) -> (Database, std::path::PathBuf) {
        let path = std::env::temp_dir().join(format!(
            "llung-invite-{name}-{}-{:?}.db",
            std::process::id(),
            std::thread::current().id()
        ));
        let db = Database::open(path.to_str().unwrap()).unwrap();
        (db, path)
    }

    #[tokio::test]
    async fn invite_resolves_names_and_reports_partial_failures() {
        let (db, path) = temp_db("partial");
        let mut core = test_core(path.to_str().unwrap());
        let (tx, mut rx) = tokio::sync::mpsc::channel(16);
        core.cmd_tx = Some(tx);

        let mut mk = |name: &str, enc: bool| {
            let pid = Keypair::generate_ed25519().public().to_peer_id();
            core.known_peers.insert(
                pid.to_base58(),
                PeerRecord {
                    name: name.into(),
                    avatar_cid: None,
                    enc_public_key: enc.then_some([7; 32]),
                    relayed: Some(true),
                },
            );
            pid
        };
        let alice1 = mk("Alice", true);
        let _alice2 = mk("Alice", true);
        let bob = mk("Bob", false);

        // A duplicate name aborts before switching topics, and suggests name@prefix.
        let err = core.handle_invite_command("alice #lab", &db).await.unwrap_err();
        assert!(err.contains("ambiguous"), "{err}");
        assert_eq!(core.current_topic, "introductions");

        // Prefix picks one Alice; Bob (no DM key yet) does not block Alice or the join.
        let id1 = alice1.to_base58();
        let prefix = crate::distinct_id_prefix(
            &id1,
            core.known_peers.keys().filter(|o| **o != id1),
            8,
        );
        let q = format!("alice@{prefix} bob #lab");
        core.handle_invite_command(&q, &db).await.unwrap();
        assert_eq!(core.current_topic, "lab");

        let mut dm_targets = Vec::new();
        while let Ok(cmd) = rx.try_recv() {
            if let NetworkCommand::SendDirectMessage { target, .. } = cmd {
                dm_targets.push(target);
            }
        }
        assert_eq!(dm_targets, vec![alice1]);
        assert!(!dm_targets.contains(&bob));

        let notices: Vec<String> = core
            .take_events()
            .into_iter()
            .filter_map(|ev| match ev {
                ClientEvent::Notice(n) => Some(n),
                _ => None,
            })
            .collect();
        let joined = notices.iter().find(|n| n.contains("Invited")).unwrap();
        assert!(joined.contains(&format!("Alice@{prefix}")), "{joined}");
        assert!(joined.contains("✗ 'Bob@"), "{joined}");

        std::fs::remove_file(&path).ok();
    }

    #[tokio::test]
    async fn invite_local_agent_case_insensitively_or_by_being_prefix() {
        let (db, path) = temp_db("agent");
        let mut core = test_core(path.to_str().unwrap());
        let (net_tx, mut net_rx) = tokio::sync::mpsc::channel(16);
        let (grant_tx, mut grant_rx) = tokio::sync::mpsc::channel(16);
        core.agent_cmd_txs.insert("Plotter".into(), net_tx);
        core.agent_grant_txs.insert("Plotter".into(), grant_tx);
        let being_id = Keypair::generate_ed25519().public().to_peer_id().to_base58();
        core.known_peers.insert(
            being_id.clone(),
            PeerRecord {
                name: "Plotter".into(),
                avatar_cid: None,
                enc_public_key: None,
                relayed: None,
            },
        );

        core.handle_invite_command("plotter #plots", &db).await.unwrap();
        assert!(matches!(
            net_rx.try_recv(),
            Ok(NetworkCommand::SubscribeTopic { .. })
        ));
        assert!(matches!(
            grant_rx.try_recv(),
            Ok(agent_api::AgentCommand::JoinTopic { topic }) if topic == "plots"
        ));

        // `plotter@<prefix>` resolves through known_peers to the same local agent.
        core.handle_invite_command(&format!("plotter@{} #plots2", &being_id[..6]), &db)
            .await
            .unwrap();
        assert!(matches!(
            net_rx.try_recv(),
            Ok(NetworkCommand::SubscribeTopic { .. })
        ));
        assert_eq!(core.current_topic, "plots2");

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn save_arguments_split_into_name_and_directory() {
        assert_eq!(split_save_args(""), (String::new(), None));
        assert_eq!(split_save_args(" paper.pdf "), ("paper.pdf".into(), None));
        assert_eq!(split_save_args("paper.pdf ~/Desktop"), ("paper.pdf".into(), Some("~/Desktop".into())));
        assert_eq!(
            split_save_args("\"my notes.md\" \"/tmp/out dir\""),
            ("my notes.md".into(), Some("/tmp/out dir".into()))
        );
    }

    #[test]
    fn saved_files_never_overwrite_or_leave_the_directory() {
        let dir = std::env::temp_dir().join(format!("llung-save-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let first = write_unique(&dir, "paper.pdf", b"one").unwrap();
        let second = write_unique(&dir, "paper.pdf", b"two").unwrap();
        assert_eq!(first, dir.join("paper.pdf"));
        assert_eq!(second, dir.join("paper (1).pdf"));
        assert_eq!(std::fs::read(&first).unwrap(), b"one");
        // A sender's path stays inside the directory.
        assert_eq!(write_unique(&dir, "../../etc/passwd", b"x").unwrap(), dir.join("passwd"));
        assert_eq!(write_unique(&dir, "..", b"x").unwrap(), dir.join("attachment"));
        assert_eq!(write_unique(&dir, "Makefile", b"x").unwrap(), dir.join("Makefile"));
        assert_eq!(write_unique(&dir, "Makefile", b"x").unwrap(), dir.join("Makefile (1)"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn sizes_read_in_binary_units() {
        assert_eq!(human_size(950), "950 B");
        assert_eq!(human_size(3456), "3.4 KiB");
        assert_eq!(human_size(5 * 1024 * 1024), "5.0 MiB");
    }
}
