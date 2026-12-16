//! `/branch`: navigate and fork the chat tree. The tree is the
//! per-topic subgraph of the message DAG; navigation only moves the
//! current topic's view focus, and the next message sent forks there.
//!
//!   /branch            where am I?
//!   /branch <n>        focus the message n back in the view
//!   /branch up         focus the parent message
//!   /branch down       focus the most recent child
//!   /branch next|prev  switch to a sibling branch at the same fork
//!   /branch tip        release the focus; follow the newest branch

use llung_core::storage::db::Database;

use crate::ClientCore;

/// What a `/branch` command did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BranchOutcome {
    /// Nothing moved; show this line.
    Note(String),
    /// The current topic's focus moved: rebuild the view.
    Moved,
}

const USAGE: &str = "Usage: /branch [n|up|down|next|prev|tip]";

impl ClientCore {
    /// Run `/branch <args>` on the current topic.
    pub fn branch_command(&mut self, args: &str, db: &Database) -> BranchOutcome {
        self.ensure_dag(db);
        let topic = self.current_topic.clone();
        let arg = args.trim();

        enum Action {
            Note(String),
            Tip,
            Move(Option<String>, &'static str),
        }
        let action = {
            let Some(dag) = self.dag.as_ref() else {
                return BranchOutcome::Note("branch: failed to load chat history".into());
            };
            let focus = self
                .branch_cursors
                .get(&topic)
                .cloned()
                .or_else(|| dag.tip_of(&topic));

            match arg {
                "" => match focus {
                    Some(f) => {
                        let n = dag.context_chain(&f).len();
                        let options = dag.branch_options(&f);
                        let sib = if options.len() > 1 {
                            format!(" · {} branches at this fork", options.len())
                        } else {
                            String::new()
                        };
                        let newest = if dag.tip_of(&topic).as_deref() == Some(f.as_str()) {
                            ""
                        } else {
                            " · NOT the newest branch"
                        };
                        let preview: String = dag
                            .nodes
                            .get(&f)
                            .map(|node| {
                                let c: String = node
                                    .message
                                    .content
                                    .chars()
                                    .filter(|c| *c != '\n')
                                    .take(40)
                                    .collect();
                                format!(" — at: \"{c}\"")
                            })
                            .unwrap_or_default();
                        Action::Note(format!(
                            "⎇ {n} message{s} up from the root{sib}{newest}{preview}",
                            s = if n == 1 { "" } else { "s" }
                        ))
                    }
                    None => Action::Note(format!("branch: no history in #{topic}")),
                },
                "tip" => Action::Tip,
                "up" => {
                    let parent = focus
                        .as_ref()
                        .and_then(|f| dag.nodes.get(f))
                        .and_then(|n| n.message.parent_id.clone());
                    Action::Move(parent, "already at the root message")
                }
                "down" => {
                    // The most recent child (timestamp, then hash as the
                    // deterministic tie-break).
                    let child = focus.as_ref().and_then(|f| {
                        dag.nodes.get(f).and_then(|n| {
                            n.children
                                .iter()
                                .filter(|c| dag.nodes[*c].message.topic == topic)
                                .max_by_key(|c| {
                                    (dag.nodes[*c].message.timestamp, dag.nodes[*c].hash, (*c).clone())
                                })
                                .cloned()
                        })
                    });
                    Action::Move(child, "already at the end of this branch")
                }
                "next" | "prev" => match focus {
                    Some(f) => {
                        let options = dag.branch_options(&f);
                        match options.iter().position(|o| o == &f) {
                            Some(idx) => {
                                let target = if arg == "next" {
                                    idx.checked_add(1).filter(|i| *i < options.len())
                                } else {
                                    idx.checked_sub(1)
                                };
                                match target {
                                    Some(i) => Action::Move(Some(options[i].clone()), "unreachable"),
                                    None => Action::Note(format!(
                                        "branch: no {arg} sibling ({} branches at this fork)",
                                        options.len()
                                    )),
                                }
                            }
                            None => Action::Note("branch: focus lost — /branch tip to refollow".into()),
                        }
                    }
                    None => Action::Note("branch: no history in this topic".into()),
                },
                other => match other.parse::<usize>() {
                    Ok(n) => match focus {
                        Some(f) => {
                            // Count back over the view, not the bare
                            // ancestor chain.
                            let view = dag.context_chain(&f);
                            if n >= view.len() {
                                Action::Note(format!(
                                    "branch: only {} message{s} in this view",
                                    view.len(),
                                    s = if view.len() == 1 { "" } else { "s" }
                                ))
                            } else {
                                Action::Move(Some(view[view.len() - 1 - n].id.clone()), "unreachable")
                            }
                        }
                        None => Action::Note("branch: no history in this topic".into()),
                    },
                    Err(_) => Action::Note(USAGE.into()),
                },
            }
        };

        match action {
            Action::Note(text) => BranchOutcome::Note(text),
            Action::Tip => {
                self.clear_branch(&topic);
                BranchOutcome::Moved
            }
            Action::Move(Some(focus), _) => {
                self.focus_branch(&topic, focus);
                BranchOutcome::Moved
            }
            Action::Move(None, err) => BranchOutcome::Note(format!("branch: {err}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use libp2p::identity::Keypair;
    use llung_core::config::CoreConfig;
    use llung_core::identity::machine::MachineIdentity;
    use llung_core::network::message::{ChatMessage, MessageKind};

    fn message(id: &str, parent: Option<&str>, timestamp: u64) -> ChatMessage {
        ChatMessage {
            id: id.into(),
            topic: "t".into(),
            sender_id: "s".into(),
            sender_name: "s".into(),
            parent_id: parent.map(Into::into),
            kind: MessageKind::Human,
            content: format!("text {id}"),
            attachment: None,
            timestamp,
        }
    }

    /// A core on topic `t` holding two separate histories: a1 → a2 and b1.
    fn two_histories(label: &str) -> (ClientCore, Database, std::path::PathBuf) {
        let path = std::env::temp_dir().join(format!("llung-branch-{label}-{}.db", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let path_str = path.to_str().unwrap().to_string();
        let (db, _) = Database::new(&path_str).unwrap();
        for m in [message("a1", None, 1), message("a2", Some("a1"), 2), message("b1", None, 3)] {
            db.save_message(&m).unwrap();
        }
        let kp = Keypair::generate_ed25519();
        let machine = MachineIdentity {
            peer_id: kp.public().to_peer_id(),
            keypair: kp,
            device_name: "test".into(),
            being_id: "me".into(),
        };
        let core = ClientCore::new(
            CoreConfig { db_path: path.clone(), chat_topic: "t".into(), relays: Vec::new() },
            machine,
        );
        (core, db, path)
    }

    fn focus(core: &ClientCore) -> Option<String> {
        core.branch_cursors.get("t").cloned()
    }

    #[test]
    fn moves_up_down_and_between_separate_histories() {
        let (mut core, db, path) = two_histories("moves");
        core.ensure_dag(&db);
        core.focus_branch("t", "a2".into());

        let BranchOutcome::Note(here) = core.branch_command("", &db) else { panic!("a note") };
        assert!(here.starts_with("⎇ 2 messages up from the root"), "{here}");

        assert_eq!(core.branch_command("up", &db), BranchOutcome::Moved);
        assert_eq!(focus(&core).as_deref(), Some("a1"));
        assert_eq!(
            core.branch_command("up", &db),
            BranchOutcome::Note("branch: already at the root message".into())
        );
        assert_eq!(core.branch_command("down", &db), BranchOutcome::Moved);
        assert_eq!(focus(&core).as_deref(), Some("a2"));
        assert_eq!(
            core.branch_command("down", &db),
            BranchOutcome::Note("branch: already at the end of this branch".into())
        );

        // The two roots are the options at the top fork: one of next
        // and prev reaches the other history.
        core.focus_branch("t", "a1".into());
        let BranchOutcome::Note(here) = core.branch_command("", &db) else { panic!("a note") };
        assert!(here.contains("2 branches at this fork"), "{here}");
        if core.branch_command("next", &db) != BranchOutcome::Moved {
            assert_eq!(core.branch_command("prev", &db), BranchOutcome::Moved);
        }
        assert_eq!(focus(&core).as_deref(), Some("b1"));

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn tip_counts_and_usage() {
        let (mut core, db, path) = two_histories("tip");
        core.ensure_dag(&db);
        core.focus_branch("t", "a2".into());

        assert_eq!(core.branch_command("1", &db), BranchOutcome::Moved);
        assert_eq!(focus(&core).as_deref(), Some("a1"));
        core.focus_branch("t", "a2".into());
        assert_eq!(
            core.branch_command("5", &db),
            BranchOutcome::Note("branch: only 2 messages in this view".into())
        );
        assert_eq!(core.branch_command("sideways", &db), BranchOutcome::Note(USAGE.into()));

        assert_eq!(core.branch_command("tip", &db), BranchOutcome::Moved);
        assert_eq!(focus(&core), None, "tip releases the focus");

        std::fs::remove_file(&path).ok();
    }
}
