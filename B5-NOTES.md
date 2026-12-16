# B5 notes — the iPhone and iPad app

Implements `APPLE-PLATFORMS-PLAN.md` §B5 on Xcode 27.2. Builds on B4
(`B4-NOTES.md`): the same `LlungUI` views, in an Xcode app target.

## Build and run

Open `apple/LlungApp/LlungApp.xcodeproj`, pick an iPhone or iPad simulator
(iOS 17 or later) and run. From a terminal:

    xcodebuild build -project apple/LlungApp/LlungApp.xcodeproj -scheme LlungApp \
      -destination 'platform=iOS Simulator,name=iPhone 17'

Build `apple/LlungKit/LlungKitFFI.xcframework` first
(`scripts/build-xcframework.sh`, all three slices).

## The project

- `project.xcproj` is Xcode 27's text project format. The local package
  `../Llung` is a `packages` entry; the target links its `LlungUI` product
  through `package-product-members`. The target builds every file in the
  `LlungApp` folder.
- Platforms: iOS and iPadOS, deployment target 17.0. macOS is not a platform
  of this target: the Mac app (`scripts/build-macos-app.sh`) runs without the
  App Sandbox, which agents need for `sandbox-exec`.
- `LlungApp/LlungMobileApp.swift` is the app entry. The account lives in the
  app's container (`Application Support/llung/node.db`).
- Info.plist (generated): display name, local-network usage text.

## What is iOS-specific

- **No local agents.** The Rust core has no agent crate on iOS; spawning
  answers "agents run on a desktop peer". Agent, model server, interpreter,
  places and API key screens are hidden. Permission prompts forwarded from a
  desktop host this account owns (plan C6) show the same sheet as on the Mac.
- **Lifecycle.** Coming back from the background calls `reconnect`: the
  network engine dials the relays that are not connected, retries dropped
  peers without waiting for their backoff and syncs history again with every
  connected peer. Merged messages reload the chat.
- **Relays.** Settings (gear button) lists relay addresses; Reconnect
  restarts the client with the new list. Away from the local network a phone
  reaches peers only through a relay.
- **Navigation.** On iPhone the chat opens first; the back button shows
  topics and peers, and Settings sits on both screens. On iPad the sidebar
  and chat sit side by side, with Settings in the sidebar.
- **Photos.** Attaching an image or choosing an avatar offers the photo
  library or Files. Photos are saved as JPEG, at most 2048 pixels on the
  longer side: the core cannot decode HEIC.
- **Forms.** Registration is a grouped form on iOS and a column form on
  macOS.

## Shared changes made for this

- `NetworkCommand::Reconnect` in `llung-core`, `ClientCore::reconnect`,
  `Client::reconnect` in the bridge.
- `/branch` moved from the tui into `llung-client/src/branch.rs`
  (`ClientCore::branch_command`); the bridge runs it and emits `ViewMoved`.
  The apps show "New message on another branch" with a Show Newest button.
- `AppModel.start(_:relays:)` takes the account location (`desktop`,
  `appContainer`, or a database path) and `restart(relays:)` reopens it.
- A second live client in one process still logs a warning; a client
  created after the previous one stopped does not.

## Verified

- The app builds for the iOS simulator and runs on an iPhone 17 simulator
  (iOS 26.3) and an iPad Pro 11-inch (M5) simulator: registration screen,
  chat with history, input bar, status row, sidebar on iPad. Checked from
  `xcrun simctl io … screenshot`.
- A loopback relay (`target/release/relay`) and a `llung-cli` peer on the
  Mac chatted with the app through the relay: live messages with markdown.
  The app was sent to the background (another app opened), the peer sent a
  message, and after the app came back the message was there.
- On a physical iPhone, through a live relay server: the app found the
  peer and sent messages (run by hand).
- `swift test` in `apple/Llung`: 45 pass, 6 opt-in tests skip. Includes the
  restart on the real core and the branch hint.
- `cargo test --workspace`: 642 pass, 3 ignored. Includes `/branch` in
  `llung-client` and the reconnect backoff reset in `llung-core`.

## Not verified

- Peers on the local network from a device: without Apple's multicast
  entitlement mDNS does not work there; the relay path is what a phone uses.
- Taps and typing in the simulator: screens past registration were reached by
  seeding the app's container with an account made by `llung-cli`.
- Peers on the local network by mDNS from this session: macOS refused the
  multicast packets of processes started here ("No route to host"), so peers
  were connected through the relay.

## Observed

- A peer that speaks before it has synced history with the phone starts its
  own thread in the topic (a second root). The phone then shows "New message
  on another branch", and after a reload the view follows one of the two
  threads. In the relay run the desk and the phone exchanged messages over
  the relay's gossip, but history sync runs only over a direct or relayed
  connection between the two peers, which was not up when the desk first
  spoke. Same behaviour in the tui; plan C4/C8 territory.

## Not done

- Push notifications while suspended (plan C9).
- An app icon.
