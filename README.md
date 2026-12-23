#### Llung (working title may change)

A p2p chat app / agent harness using distributed hash tables, kademlia, and gossipsub protocols to connect peers without a server. Agents can participate in the group chats, have access to WASM sandboxes to code their own tools, which the human chat participants can also use, of course. This is inspired by pi coder (the chats are stored as trees and will be able to branch) and the deepseek agent harness architecture.

### Settings

Every option lives in one file, `~/.config/llung/settings.json`
(`$XDG_CONFIG_HOME/llung` or `$LLUNG_CONFIG_DIR` when set; the same path
on macOS, and inside the app container on iOS). In the chat:

    /settings                              # every setting, its value and where it comes from
    /settings modelServer.url              # what one setting does, and its environment variable
    /settings set agent.maxToolSteps 12    # save a value
    /settings unset agent.maxToolSteps     # back to the default

The file can also be edited by hand; it is read again when it changes.
A setting's environment variable (`LLUNG_…`, shown by `/settings <key>`)
wins over the file, which keeps dev shells and Nix wrappers working.
Values are read when they are next used; `theme`, `colorMode`, `graphics`
and `logFile` at the next launch.

Spawn defaults live there too, which makes a new experiment session one
short command:

    /settings set agent.defaults.backend anthropic
    /settings set agent.defaults.model claude-opus-4-5
    /settings set compact.defaults.backend llamacpp
    /agent spawn scout           # new name: the defaults above
    /agent spawn scout           # later: as scout's last spawn
    /agent spawn scout thinking=high   # one option changed, the rest as last time
    /compact scout default       # the compact.defaults.* compressor

A running agent changes model without a restart: spawn its name again
with what should change.

    /agent spawn scout model=claude-sonnet-4-5    # same backend, other model
    /agent spawn scout backend=qwen               # other backend, its default model

The agent keeps its identity, history, grants, watches and queued
messages; a turn in progress finishes on the old model first (`/stop
scout` ends it now). The next launch resumes it on the new one.

An option left out of `/agent spawn` comes from that agent's last spawn,
or for a name not spawned before from `agent.defaults.*`. A new agent's
history compressor starts as `compact.defaults.*`. The pickers list your
default backend and model first.

Not in the file: agent places (`/places`, saved in `places.json` beside
it), API keys (`/key`, in the login keyring), and `LLUNG_SANDBOX`,
`LLUNG_DATA_DIR` and `LLUNG_CONFIG_DIR`, which stay environment only. The
relay server is a separate program configured by its own `LLUNG_RELAY_*`
environment.

### Attachments

`/attach <path> [caption]` sends an image, a PDF or a text file (source
code, Markdown, JSON, CSV… — anything that is UTF-8 text). Images up to
8 MiB and documents up to 32 MiB are also put on the relays, so peers
behind NAT and your other devices can fetch them later; the relays keep
them for 30 days. Anything else is offered to connected peers only.

    /save                       # the topic's attachments, newest first
    /save paper.pdf             # write one to Downloads
    /save paper.pdf ~/Desktop   # …or to a directory of your choice

An existing file is never overwritten: the copy gets a numbered name.

### Local model backend

On linux, in the TUI you can invite agents into a chat with `/agent spawn <nickname> backend=<backend> thinking=<thinking-effort>` and then configure a secondary history compressor agent with `/compact <agent-nickname> backend=<compressor-agent-backend>`. Right now there are backends for anthropic, kimi-coding, qwen, llamacpp, lemonade, and ollama API. I would like to unify the model loading with the Mac app eventually.  

Any OpenAI-compatible local server works in place of llama-server: set
`LLUNG_LLAMA_URL` to its base URL including `/v1` (LM Studio:
`http://localhost:1234/v1`, Ollama: `http://localhost:11434/v1`). When
the server lists several models, `LLUNG_LLAMA_MODEL=<id>` picks one;
servers without llama-server's `/props` get the compact `TOOL` line
format unless `LLUNG_TOOL_PROTOCOL` says otherwise.

The same three values can be saved instead of exported, which is what
an app launched without a shell needs: `/modelserver url <url>`,
`/modelserver model <id>`, `/modelserver protocol <line|xml|hermes>`
(`reset` in place of a value removes it). `/interpreters add <path>`
saves a Python venv (or any directory holding an interpreter) whose
interpreters agents use ahead of the ones on `PATH`. Both are stored in
`settings.json` (`modelServer.*`, `interpreters`); the environment
variables win over the saved values.

The server runs in llama-server router mode: next to the agent's model
it can serve SmolVLM (`smolvlm` preset, fetched from HF on first start),
which compresses agent history into a 32k-byte view. Override with
`LLUNG_SMOLVLM_HF` / `LLUNG_SMOLVLM_GGUF` (server) and
`LLUNG_SMOLVLM_MODEL` (model id the agent requests).

### Installing

The flake's default package is the app (`llung`, the tui wrapped with a
pinned sandbox toolchain: bash, coreutils, bubblewrap, the repl
interpreters):

    nix run github:<you>/llung          # or: nix run .  from a checkout
    # as a flake input, e.g. in a NixOS/home-manager config:
    environment.systemPackages = [ inputs.llung.packages.${system}.default ];

Launch it from the directory your agents should work in (that becomes
their workspace). Logs go to `~/.local/state/llung/llung.log`
(`~/Library/Logs/llung/` on macOS; `LLUNG_LOG_FILE` overrides). The ROCm
torch research interpreter is devShell-only. The python research env is
`packages.python-env`.

### The macOS app

`Llung.app` is a SwiftUI front end on the same Rust core, and opens the
same account as the tui. Build it on a Mac with Xcode and rustup:

    ./scripts/build-macos-app.sh        # → dist/Llung.app
    open dist/Llung.app

The model server, interpreters, agent places, API keys and relays are
under Settings (⌘,). Run the app or the tui, not both at once: they
share one account database.

### The iPhone and iPad app

`apple/LlungApp/LlungApp.xcodeproj` builds the same views for iOS and
iPadOS (build `scripts/build-xcframework.sh` first). Agents run on a
desktop peer; the phone chats, and approves prompts forwarded from a host
this account owns. Away from the local network it needs a relay: add one
under Settings.

### Agent places: workspace, runs, data

Agents work with three kinds of directory, each with its own rules:

| place | what | agent access | default |
|---|---|---|---|
| **workspace** | the code agents read and edit | read; sandbox writes need your approval | the launch directory |
| **runs** | scratch: experiment runs, checkpoints, plots | read + write, no prompt (`$LLUNG_RUNS_DIR` in sandboxes) | `~/.local/share/llung/runs` (`~/Library/Application Support/llung/runs` on macOS) |
| **data** | input directories (CSV files, traces) | read-only | none |

Change them from the tui; changes are saved per machine in
`~/.config/llung/places.json` and apply immediately:

    /places list                 # show them all, where each came from, and the file
    /workspace ~/Code/project    # or: /workspace reset (back to the launch dir)
    /runs /mnt/scratch/runs      # must already exist; /runs reset
    /rw add experiments          # extra writable directory; /rw rm experiments
    /data add ~/Code/data        # /data rm ~/Code/data

`/rw`, `/data` and `/interpreters` complete like the other commands: the
picker offers `add`, `rm` and `list`, then directories for `add` and the
listed entries for `rm`.

Local agents are told what changed at their next turn (the prompt leads
with a notice), and their REPL sessions restart on next use so the
mounts match. Nothing about places is sent over the network.

A chosen runs directory that doesn't exist is refused, never created: an
unmounted drive's mount point would otherwise quietly fill the system
disk with checkpoints. (The default location is created on demand.)

For dev shells and Nix wrappers, `LLUNG_WORKSPACE`, `LLUNG_RUNS_DIR` and
`LLUNG_RO_BINDS` (colon-separated) override the saved values at launch.
GUI builds (macOS, iOS) don't see a shell environment, so nothing
depends on them.

Every tool honours the same places: the bash and repl sandboxes mount
exactly these; glob/grep are confined to them; `edit` writes only to the
workspace and runs; `plot_device` and `show_image` refuse paths outside
them (your own `/plot` is unrestricted). Every turn's prompt tells the
agent its places, so it doesn't guess paths.

Tool calls: each agent's prompt teaches the tool-call format its model
was trained on, read from the model's chat template (llama-server
`/props`): Qwen-family XML (`<tool_call><function=…>`), Hermes JSON,
Deepseek DSML, or else a compact `TOOL {...}` line (cloud models).
`LLUNG_TOOL_PROTOCOL=line|xml|hermes|dsml` overrides. All formats are
parsed regardless. A reply that looks like a tool call but doesn't parse is
fed back with the exact format, never published: published markup
becomes history the model imitates.

To debug a turn, rebuild the exact prompt an agent saw and replay it
against the live model:

    cargo run -p agent --example replay_turn -- <topic> "<trigger text>" --send 4

Other knobs: `LLUNG_TOOLS_DIR` overrides where the wasm tools are found
(default: next to the executable, else the source tree, so launch from
anywhere); `LLUNG_MODEL_IDLE_TIMEOUT_SECS` (default 300) is how long a
model backend may stay silent before a turn fails. Long generations that
keep streaming are never cut off.

### ML research harness

`experiments/` holds the agent-driven, architecture-agnostic trainer:
a typer CLI (`core/cli.py`: new / check / launch / status / ls / stop)
over one engine (`core/train.py`, modes pretrain/distill/ga/rl) into
which you plug any `nn.Module` by naming its factory in the run config.
The observability contract is `metrics.csv` + DONE/FAILED sentinels
(`core/monitor.py`), and `show_image` publishes matplotlib plots from
the torch REPL as chat attachments. Runs go to the runs directory
(above), not the repo. The agent is only told about the trainer when
its workspace contains `experiments/core/cli.py`. See
`experiments/README.md` and `RESEARCH-HARNESS-PLAN.md`.

License: MIT 
