#### A wishlist of upgrades for Llung

1. **Unify completion behaviour:** In ./llung/crates/llung-client/src/completion.rs the completions for slash commands like `/compact` of `/agent spawn <agent-name> backend=<backend> ...` are defined. The behaviour for adding read + write permissions is slightly different than for all the other commands. If you could unify the `/rw add` completion behaviour in-line with all the other slash commands, that'd be great.

2. **List places:** Add a `/places list` that lists out all the read only, read + write, and workspace directories or files currently added to the system in ~/.config/llung/places.json and wherever that would be stored on a Mac for the Mac code.

3. **Actually use the config file:** There are `LLUNG_<config options>` scattered throughout the codebase, especially in ./llung/crates/llung-client ./llung/crates/agent ./llung/crates/agent-api etc. I would like to unify them under the existing ~/.config/llung/settings.json file to have them all in one place as a source of truth. And of course in Mac for the tui, in whatever folder is used for user settings.
  3b. **Default settings:** Once you have settings.json as a central source of truth, it would be nice to use it for default settings, especially for "/agent spawn" and "/compact" just to make spinning up a experiment session faster and easier. If the agent name is the same, just load the models that were used most recently.
  3c. **Hot swapping:** as it is now, if I want to change a model in mid-stream with the same name, I need to shut down llung and reload the app. It would be nice to just "/agent spawn" with the same name but a different backend and or model.
  3d. **Add relay server:** Add an entry for the relay server, but it can be a list of multiple relay servers. 

4. **Relay server upgrade:** The little relay server only stores images for now, but I would like to add support for other attachements starting with text documents and pdfs. We actually have something like 16GB of free storage, and everything is stored only ephemerally.
5. **TUI system messages:** Don't preface all system messages with "system". Instead, pick a slightly muted gray color for system messages. They will be easier to read and we will recognize they are system messages by their color.

6. **Command buffer:** Currently the up arrow scrolls up in the TUI chat while two finger touch pad does the same. It would be nice to have a small (10?) command buffer that you could up arrow to re-enter the same command. I often mess up while directing the agent, and being able to resubmit without re-typing everything would be a time-saver. 

7. **Relay slash command:** We should be able to add/remove relay server ip4 and ip6 addresses to the settings.json via a slash command.:
