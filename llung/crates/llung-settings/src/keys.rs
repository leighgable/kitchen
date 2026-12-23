//! Every setting llung reads from `settings.json`.

use crate::{Key, Kind};


pub const THEME: Key = Key {
    name: "theme",
    env: Some("LLUNG_THEME"),
    kind: Kind::Text,
    about: "tui theme: a name, a light/dark pair, or a path to a .json file; default: system",
};

pub const COLOR_MODE: Key = Key {
    name: "colorMode",
    env: Some("LLUNG_COLOR_MODE"),
    kind: Kind::Text,
    about: "tui colors: truecolor | 256; default: detected from the terminal",
};

pub const GRAPHICS: Key = Key {
    name: "graphics",
    env: Some("LLUNG_GRAPHICS"),
    kind: Kind::Text,
    about: "tui images: kitty | halfblocks; default: detected from the terminal",
};

pub const LOG_FILE: Key = Key {
    name: "logFile",
    env: Some("LLUNG_LOG_FILE"),
    kind: Kind::Text,
    about: "tui log file, read at launch; default: the per-user log directory",
};

pub const RELAYS: Key = Key {
    name: "network.relays",
    env: Some("LLUNG_RELAY"),
    kind: Kind::List,
    about: "relay multiaddrs to connect through; default: none",
};

pub const MODEL_SERVER_URL: Key = Key {
    name: "modelServer.url",
    env: Some("LLUNG_LLAMA_URL"),
    kind: Kind::Text,
    about: "base URL of the local model server, including /v1; default: llama-server on :9931",
};

pub const MODEL_SERVER_MODEL: Key = Key {
    name: "modelServer.model",
    env: Some("LLUNG_LLAMA_MODEL"),
    kind: Kind::Text,
    about: "model id to ask the local model server for; default: the first it lists",
};

pub const TOOL_PROTOCOL: Key = Key {
    name: "modelServer.toolProtocol",
    env: Some("LLUNG_TOOL_PROTOCOL"),
    kind: Kind::Text,
    about: "tool-call format taught to local models: line | xml | hermes; default: from the model's chat template",
};

pub const MODEL_IDLE_TIMEOUT: Key = Key {
    name: "modelServer.idleTimeoutSecs",
    env: Some("LLUNG_MODEL_IDLE_TIMEOUT_SECS"),
    kind: Kind::Number,
    about: "longest silence tolerated from any model backend, in seconds; default: 300",
};

pub const SMOLVLM_MODEL: Key = Key {
    name: "backends.smolvlm.model",
    env: Some("LLUNG_SMOLVLM_MODEL"),
    kind: Kind::Text,
    about: "model id of the local history compressor for llamacpp agents",
};

pub const OLLAMA_BASE_URL: Key = Key {
    name: "backends.ollama.baseUrl",
    env: Some("LLUNG_OLLAMA_BASE_URL"),
    kind: Kind::Text,
    about: "Ollama endpoint; default: https://ollama.com/v1",
};

pub const KIMI_CODING_BASE_URL: Key = Key {
    name: "backends.kimi-coding.baseUrl",
    env: Some("LLUNG_KIMI_CODING_BASE_URL"),
    kind: Kind::Text,
    about: "Kimi for Coding endpoint",
};

pub const QWEN_BASE_URL: Key = Key {
    name: "backends.qwen.baseUrl",
    env: Some("LLUNG_QWEN_BASE_URL"),
    kind: Kind::Text,
    about: "Qwen endpoint",
};

pub const QWEN_MODEL: Key = Key {
    name: "backends.qwen.model",
    env: Some("LLUNG_QWEN_MODEL"),
    kind: Kind::Text,
    about: "Qwen model id when a spawn names none; default: qwen3-max",
};

pub const DEEPSEEK_BASE_URL: Key = Key {
    name: "backends.deepseek.baseUrl",
    env: Some("LLUNG_DEEPSEEK_BASE_URL"),
    kind: Kind::Text,
    about: "Deepseek endpoint",
};

pub const DEEPSEEK_MODEL: Key = Key {
    name: "backends.deepseek.model",
    env: Some("LLUNG_DEEPSEEK_MODEL"),
    kind: Kind::Text,
    about: "Deepseek model id when a spawn names none; default: deepseek-chat",
};

pub const NVIDIA_BASE_URL: Key = Key {
    name: "backends.nvidia.baseUrl",
    env: Some("LLUNG_NVIDIA_BASE_URL"),
    kind: Kind::Text,
    about: "NVIDIA NIM endpoint",
};

pub const NVIDIA_MODEL: Key = Key {
    name: "backends.nvidia.model",
    env: Some("LLUNG_NVIDIA_MODEL"),
    kind: Kind::Text,
    about: "NVIDIA NIM model id when a spawn names none",
};

pub const ANTHROPIC_BASE_URL: Key = Key {
    name: "backends.anthropic.baseUrl",
    env: Some("LLUNG_ANTHROPIC_BASE_URL"),
    kind: Kind::Text,
    about: "Anthropic endpoint, e.g. a proxy; default: the Anthropic API",
};

pub const ANTHROPIC_MAX_TOKENS: Key = Key {
    name: "backends.anthropic.maxTokens",
    env: Some("LLUNG_ANTHROPIC_MAX_TOKENS"),
    kind: Kind::Number,
    about: "output token limit per Anthropic reply",
};

pub const ANTHROPIC_COMPRESSOR_MODEL: Key = Key {
    name: "backends.anthropic.compressorModel",
    env: Some("LLUNG_ANTHROPIC_COMPRESSOR_MODEL"),
    kind: Kind::Text,
    about: "Claude model that compresses history for Anthropic agents",
};

pub const CONTEXT_BUDGET: Key = Key {
    name: "agent.contextBudget",
    env: Some("LLUNG_CONTEXT_BUDGET"),
    kind: Kind::Number,
    about: "bytes of history an agent reads per turn; default: per backend",
};

pub const MAX_TOOL_STEPS: Key = Key {
    name: "agent.maxToolSteps",
    env: Some("LLUNG_MAX_TOOL_STEPS"),
    kind: Kind::Number,
    about: "tool calls an agent may make per turn; default: per backend",
};

pub const TURN_TIMEOUT: Key = Key {
    name: "agent.turnTimeoutSecs",
    env: Some("LLUNG_TURN_TIMEOUT_SECS"),
    kind: Kind::Number,
    about: "longest one agent turn may run, in seconds; default: 7200",
};

pub const PERMISSION_TIMEOUT: Key = Key {
    name: "agent.permissionTimeoutSecs",
    env: Some("LLUNG_PERMISSION_TIMEOUT_SECS"),
    kind: Kind::Number,
    about: "how long a permission prompt waits for an answer, in seconds; default: 900",
};

pub const ALLOW_BLOCKING_WAITS: Key = Key {
    name: "agent.allowBlockingWaits",
    env: Some("LLUNG_ALLOW_BLOCKING_WAITS"),
    kind: Kind::Flag,
    about: "on lets tool calls sleep or poll instead of using watch; default: off",
};

pub const SPAWN_DEFAULT_BACKEND: Key = Key {
    name: "agent.defaults.backend",
    env: None,
    kind: Kind::Text,
    about: "backend of /agent spawn for a name not spawned before; default: llamacpp",
};

pub const SPAWN_DEFAULT_MODEL: Key = Key {
    name: "agent.defaults.model",
    env: None,
    kind: Kind::Text,
    about: "model id of /agent spawn on the default backend; default: the backend's own",
};

pub const SPAWN_DEFAULT_THINKING: Key = Key {
    name: "agent.defaults.thinking",
    env: None,
    kind: Kind::Text,
    about: "thinking level of /agent spawn: low | medium | high; default: the backend's own",
};

pub const COMPACT_DEFAULT_BACKEND: Key = Key {
    name: "compact.defaults.backend",
    env: None,
    kind: Kind::Text,
    about: "history compressor backend for new agents and /compact default; default: rules (truncation)",
};

pub const COMPACT_DEFAULT_MODEL: Key = Key {
    name: "compact.defaults.model",
    env: None,
    kind: Kind::Text,
    about: "history compressor model id on the default backend; default: the backend's own",
};

pub const COMPACT_MODE: Key = Key {
    name: "compact.mode",
    env: Some("LLUNG_COMPRESSOR"),
    kind: Kind::Text,
    about: "rules forces truncation-only history compression for every agent; default: each agent's /compact choice",
};

pub const COMPACT_JOBS: Key = Key {
    name: "compact.jobs",
    env: Some("LLUNG_COMPRESSOR_JOBS"),
    kind: Kind::Number,
    about: "summarizer requests in flight at once; default: 4",
};

pub const REPL_TIMEOUT: Key = Key {
    name: "repl.timeoutSecs",
    env: Some("LLUNG_MAX_TIMEOUT_SECS"),
    kind: Kind::Number,
    about: "cap on one repl, gpu:torch or cad evaluation, in seconds (/timeout); default: per interpreter",
};

pub const REPL_IDLE_TTL: Key = Key {
    name: "repl.idleTtlSecs",
    env: Some("LLUNG_REPL_IDLE_TTL_SECS"),
    kind: Kind::Number,
    about: "seconds an idle interpreter session is kept; 0 keeps it forever; default: 21600",
};

pub const INTERPRETERS: Key = Key {
    name: "interpreters",
    env: None,
    kind: Kind::List,
    about: "directories searched for interpreters before PATH (/interpreters)",
};

pub const FETCH_ALLOW: Key = Key {
    name: "web.fetchAllow",
    env: Some("LLUNG_FETCH_ALLOW"),
    kind: Kind::List,
    about: "hosts agents may fetch from, suffix-matched; * is any public host (/web allow)",
};

pub const DOWNLOAD_ALLOW: Key = Key {
    name: "web.downloadAllow",
    env: Some("LLUNG_DOWNLOAD_ALLOW"),
    kind: Kind::List,
    about: "hosts agents may download from, suffix-matched; * is any public host (/web download-allow)",
};

pub const TOOLS_DIR: Key = Key {
    name: "tools.dir",
    env: Some("LLUNG_TOOLS_DIR"),
    kind: Kind::Text,
    about: "directory of the agents' wasm tools; default: next to the executable",
};

pub const PDF_BIN: Key = Key {
    name: "tools.pdfBin",
    env: Some("LLUNG_PDF_BIN"),
    kind: Kind::Text,
    about: "the llung-pdf helper binary; default: llung-pdf on PATH",
};


/// Every key, in the order `/settings` lists them.
pub const ALL: &[&Key] = &[
    &THEME,
    &COLOR_MODE,
    &GRAPHICS,
    &LOG_FILE,
    &RELAYS,
    &MODEL_SERVER_URL,
    &MODEL_SERVER_MODEL,
    &TOOL_PROTOCOL,
    &MODEL_IDLE_TIMEOUT,
    &SMOLVLM_MODEL,
    &OLLAMA_BASE_URL,
    &KIMI_CODING_BASE_URL,
    &QWEN_BASE_URL,
    &QWEN_MODEL,
    &DEEPSEEK_BASE_URL,
    &DEEPSEEK_MODEL,
    &NVIDIA_BASE_URL,
    &NVIDIA_MODEL,
    &ANTHROPIC_BASE_URL,
    &ANTHROPIC_MAX_TOKENS,
    &ANTHROPIC_COMPRESSOR_MODEL,
    &CONTEXT_BUDGET,
    &MAX_TOOL_STEPS,
    &TURN_TIMEOUT,
    &PERMISSION_TIMEOUT,
    &ALLOW_BLOCKING_WAITS,
    &SPAWN_DEFAULT_BACKEND,
    &SPAWN_DEFAULT_MODEL,
    &SPAWN_DEFAULT_THINKING,
    &COMPACT_MODE,
    &COMPACT_JOBS,
    &COMPACT_DEFAULT_BACKEND,
    &COMPACT_DEFAULT_MODEL,
    &REPL_TIMEOUT,
    &REPL_IDLE_TTL,
    &INTERPRETERS,
    &FETCH_ALLOW,
    &DOWNLOAD_ALLOW,
    &TOOLS_DIR,
    &PDF_BIN,
];

/// The key with dotted `name`.
pub fn find(name: &str) -> Option<&'static Key> {
    ALL.iter().copied().find(|key| key.name == name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_variables_are_unique_and_findable() {
        for (i, key) in ALL.iter().enumerate() {
            assert_eq!(find(key.name), Some(*key));
            assert!(!key.about.is_empty(), "{}", key.name);
            for other in &ALL[i + 1..] {
                assert_ne!(key.name, other.name);
                assert!(key.env.is_none() || key.env != other.env, "{:?}", key.env);
                // No key may sit inside another key's value.
                assert!(!other.name.starts_with(&format!("{}.", key.name)), "{}", other.name);
                assert!(!key.name.starts_with(&format!("{}.", other.name)), "{}", key.name);
            }
        }
        assert_eq!(find("nope"), None);
    }
}
