//! Model ids and budgets an agent uses when its spawn line names none.

/// Model id when a spawn line names none.
pub const ANTHROPIC_DEFAULT_MODEL: &str = "claude-sonnet-4-5";

/// History compression for Anthropic agents: the small, cheap model
/// (the agent's own model would bill Sonnet/Opus rates for summaries).
/// The `backends.anthropic.compressorModel` setting overrides it.
pub const ANTHROPIC_COMPRESSOR_MODEL: &str = "claude-haiku-4-5";
/// Display fallback for the local llama-server's model id. llama-server
/// identifies models by their full GGUF path, so this friendly name is
/// only used until `discover_model()` (or a failed spawn's `probe()`
/// warning) replaces it with the live id. The `modelServer.model`
/// setting overrides it.
pub const LLAMA_FALLBACK_MODEL: &str = "llama-local";
/// Qwen model id when neither a spawn line nor the
/// `backends.qwen.model` setting names one.
pub const QWEN_DEFAULT_MODEL: &str = "qwen3-max";
/// The Qwen model id for a spawn line that names none.
pub fn qwen_default_model() -> String {
    llung_settings::keys::QWEN_MODEL.text().unwrap_or_else(|| QWEN_DEFAULT_MODEL.into())
}
/// Deepseek model id when neither a spawn line nor the
/// `backends.deepseek.model` setting (e.g. `deepseek-reasoner`) names
/// one.
pub const DEEPSEEK_DEFAULT_MODEL: &str = "deepseek-chat";
/// The Deepseek model id for a spawn line that names none.
pub fn deepseek_default_model() -> String {
    llung_settings::keys::DEEPSEEK_MODEL.text().unwrap_or_else(|| DEEPSEEK_DEFAULT_MODEL.into())
}
/// NVIDIA NIM model id when neither a spawn line nor the
/// `backends.nvidia.model` setting names one.
pub const NVIDIA_DEFAULT_MODEL: &str = "nvidia/nemotron-3.5-super-vl-120b-a12b";
/// The NVIDIA NIM model id for a spawn line that names none.
pub fn nvidia_default_model() -> String {
    llung_settings::keys::NVIDIA_MODEL.text().unwrap_or_else(|| NVIDIA_DEFAULT_MODEL.into())
}
/// Default ceiling (BYTES) for the history view fed to the agent's
/// model (OptChat VIEW).
pub const DEFAULT_CONTEXT_BUDGET: usize = 32_000;