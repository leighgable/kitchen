//! The tui's theme entry in the settings file (`llung_settings`).

use llung_settings::keys;
use std::path::PathBuf;

/// The theme selection saved in the settings file: a name, a
/// `light/dark` pair, or a path to a `.json` file.
pub fn saved_theme() -> Option<String> {
    keys::THEME.saved_text()
}

/// Save `theme` as the theme selection.
pub fn save_theme(theme: &str) -> Result<(), String> {
    keys::THEME.save(Some(theme.into()))
}

/// The settings file, when there is one.
pub fn file() -> Option<PathBuf> {
    llung_settings::file()
}
