# Web-Fetch Tool Implementation Plan (Supervised by Aukora Kernel)

## Goal
A Tier::Net host tool `web_fetch` (and companion `web_download`) that the research agent can call to download datasets, GitHub repos, and other web resources. Execution is gated by the Aukora kernel: the operator approves each URL (or grants a standing grant); the manifest is verified, executed on the host with SSRF protections, and the receipt is committed to the agent's history root.

---

## Existing Architecture (Reference)

### Effect Classification (`agent-api/src/effects.rs`)
```rust
const BARE_TIERS: &[(&str, Tier)] = &[
    ("web_fetch",    Tier::Net),
    ("web_download", Tier::Net),
    // ... others
];
```
- `Tier::Net` → `requires_prompt() = true`, `standing_allowed() = true`
- Prefix form: `net:web_fetch` also works

### Execution Pipeline (`agent/src/aukora/security.rs`)
```rust
Tier::Net => {
    let output = match effect.name {
        "web_fetch"    => crate::web::run(&args, places).await?,
        "web_download" => crate::web::download(&args, places).await?,
        _ => return Err(...),
    };
    receipt.output_commitment = compute_sha256_bytes(output.as_bytes());
    state.advance_history_root(&receipt);
    return Ok((receipt, output));
}
```

### Tool Catalog (`agent/src/tools.rs`)
- `WEB_FETCH_TOOL_SCHEMA` — JSON schema taught to the model
- `WEB_DOWNLOAD_TOOL_SCHEMA` — JSON schema taught to the model
- Both are in `tool_catalog()` → available to any agent

### Host Tool Dispatch (`agent/src/tools/host/mod.rs`)
```rust
pub fn dispatch(name, args_json, scope) -> Option<Result<String, String>> {
    match name {
        "glob"  => Some(glob::run_in(args_json, scope)),
        "grep"  => Some(grep::run_in(args_json, scope)),
        "edit"  => Some(edit::run_in(args_json, scope)),
        _ => None,  // falls through to wasm
    }
}
```
Net-tier tools do **not** use this dispatch — they execute via `crate::web::run` directly in `security.rs`.

### Web Implementation (`agent/src/web.rs`)
- `run(args, places)` — `web_fetch` executor
- `download(args, places)` — `web_download` executor
- `Policy` struct: allowlist, private-IP blocking, DNS pinning, GitHub API routing, 20 MiB cap, 12k char default output

---

## What Exists Already (✅ Done)

| Component | Status | File |
|-----------|--------|------|
| Effect classification (`web_fetch`, `web_download` → Tier::Net) | ✅ | `agent-api/src/effects.rs` |
| Kernel gate for Tier::Net | ✅ | `agent/src/aukora/security.rs:83` |
| Tool schemas in catalog | ✅ | `agent/src/tools.rs:294,314` |
| Host executors with SSRF protection, GitHub API, markdown conversion | ✅ | `agent/src/web.rs` |
| Policy via env (`LLUNG_FETCH_ALLOW`, `LLUNG_DOWNLOAD_ALLOW`) | ✅ | `agent/src/web.rs` |
| Grant prompt flow (`Tier::Net.requires_prompt()`) | ✅ | Phase 5 TUI |

---

## What Needs Implementation (📋 Plan)

### 1. Add `/web` Operator Command (CLI parity with `/modelserver`)
**Files:** `llung-client/src/commands.rs`, `llung-client/src/input.rs`, `llung-client/src/commandimpls.rs`, `llung-client/src/completion.rs`

```text
Usage: /web fetch <url> [start=<n>] [max_chars=<n>]
       /web download <url> [dest=<path>] [overwrite]
       /web allow [list|add <host>|rm <host>|reset]
       /web download-allow [list|add <host>|rm <host>|reset]
```
- Parses args → calls existing `crate::web::run` / `crate::web::download`
- `allow` / `download-allow` edit `LLUNG_FETCH_ALLOW` / `LLUNG_DOWNLOAD_ALLOW` at runtime (saved to `~/.config/llung/runtime.json` via new `Change::FetchAllow` / `Change::DownloadAllow` in `agent-api/src/settings.rs`)
- Completion for subcommands

### 2. Persist Allowlist to Runtime Settings
**Files:** `agent-api/src/settings.rs`, `agent/src/settings.rs`, `llung-client/src/local.rs`

Add to `Saved` struct:
```rust
#[serde(default)]
pub fetch_allow: Vec<String>,
#[serde(default)]
pub download_allow: Vec<String>,
```
Add `Change::FetchAllow(Vec<String>)` / `Change::DownloadAllow(Vec<String>)` to `agent-api/src/settings.rs` enum.
Resolver in `agent/src/settings.rs`:
```rust
pub fn fetch_allow() -> Vec<String> {
    env("LLUNG_FETCH_ALLOW").map(parse_allow).unwrap_or_default()
        .into_iter()
        .chain(saved().fetch_allow.clone())
        .collect()
}
```
`/web allow add github.com` persists → survives restart → read by `Policy::from_env()` (which already reads `LLUNG_FETCH_ALLOW`).

### 3. Agent-Side Tool Discovery (already works)
- Agent calls `web_fetch` with `{"url": "..."}` → kernel classifies → prompts operator (if no standing grant) → on approval, `security.rs` calls `crate::web::run` → returns output → receipt committed.

### 4. Optional: `host:web_fetch` Orchestrator Shortcut (Phase 6)
Currently Tier::Net executes in `security.rs` (agent-rt). If a tool needs agent context (media cache, network stack), it would need `Tier::Host` + `commit_host_effect`. Not needed for fetch/download — host HTTP is fine.

---

## Security Model (Already Enforced)

| Layer | Protection |
|-------|------------|
| Aukora Kernel | Manifest hash signed by supervisor; anti-replay via nonces; merkle history root advances on every execution |
| Effect Classification | `net:web_fetch` or bare `web_fetch` → `Tier::Net` → `requires_prompt()=true` |
| Operator Prompt | Full URL shown; "always" = standing grant (stored in kernel, survives restart) |
| Host Executor (`web.rs`) | - http(s) only; max 5 redirects, each hop re-resolved & pinned<br>- Private IP blocking (RFC1918, loopback, link-local, CGNAT, cloud metadata)<br>- DNS resolved once per hop, pinned into client<br>- `LLUNG_FETCH_ALLOW` suffix allowlist (default: any public host)<br>- 20 MiB body cap; 12k char output cap (paging via `start`)<br>- GitHub URLs → API (token from `/key set github`) |
| Confinement | `places` passed to executor — agent can't escape workspace/runs/data |

---

## Test Coverage Targets

| Test | Location |
|------|----------|
| `web_fetch` round-trips through kernel with valid grant | `agent/src/aukora/security.rs` tests |
| Allowlist blocks disallowed host | `web.rs` tests |
| Private IP / metadata endpoint rejected | `web.rs` tests |
| DNS rebinding prevented (pinned per hop) | `web.rs` tests |
| GitHub API routing (repo/blob/tree/issue/pr) | `web.rs` tests |
| Paging (`start` offset) works | `web.rs` tests |
| `/web allow add/rm/list` persists to `runtime.json` | `settings.rs` tests |
| Agent confinement: `web_fetch` on a URL outside allowlist denied even with grant | Integration |

---

## File Touch Summary

| File | Change |
|------|--------|
| `agent-api/src/settings.rs` | Add `fetch_allow`, `download_allow` to `Saved`; add `Change::FetchAllow`, `Change::DownloadAllow` |
| `agent/src/settings.rs` | Persist/load new fields; resolvers `fetch_allow()`, `download_allow()` |
| `llung-client/src/commands.rs` | `/web` usage string; `parse_web_command` |
| `llung-client/src/input.rs` | Dispatch `/web` |
| `llung-client/src/commandimpls.rs` | `web_show`, `web_change` |
| `llung-client/src/completion.rs` | `/web` subcommand completion |
| `agent/src/web.rs` | Minor: read allowlist from `settings::fetch_allow()` instead of env only |
| `agent-api/src/effects.rs` | ✅ Already done (verify `web_fetch`/`web_download` in `BARE_TIERS`) |

---

## Rollout Order

1. **Settings persistence** (agent-api + agent settings) — 30 min
2. **Runtime wire-up** (local.rs resolvers) — 15 min
3. **CLI `/web` command** (commands/input/commandimpls/completion) — 45 min
4. **Executor reads persisted allowlist** (web.rs) — 15 min
5. **Tests** — 30 min
6. **Manual smoke**: `llung-cli key set github` → `/web fetch https://github.com/user/repo` → grant prompt → output in chat

---

## Out of Scope (Future)

- `web_search` tool (Tier::Net, needs a search provider API key)
- `web_upload` (POST multipart — Tier::Net, needs body signing in manifest)
- Browser automation (playwright in gpu:torch sandbox — Tier::Gpu)
- Streaming large downloads with progress (current `web_download` is fire-and-forget)