import LlungKit
import SwiftUI
import UniformTypeIdentifiers
#if os(iOS)
import PhotosUI
#endif

/// First launch: the account's display name and optional picture.
struct RegistrationView: View {
    @Environment(AppModel.self) private var model
    @State private var name = ""
    @State private var avatarPath: String?
    @State private var choosingAvatar = false
    #if os(iOS)
    @State private var choosingPhoto = false
    @State private var photo: PhotosPickerItem?
    #endif
    @State private var working = false
    @State private var failure: String?

    private var trimmedName: String { name.trimmingCharacters(in: .whitespaces) }

    var body: some View {
        layout
            .fileImporter(isPresented: $choosingAvatar, allowedContentTypes: [.image]) { result in
                if case let .success(url) = result {
                    avatarPath = pickedPath(url)
                }
            }
            #if os(iOS)
            .photosPicker(isPresented: $choosingPhoto, selection: $photo, matching: .images)
            .onChange(of: photo) {
                guard let item = photo else { return }
                photo = nil
                Task {
                    if let path = await savePickedPhoto(item) {
                        avatarPath = path
                    } else {
                        failure = "The photo could not be loaded."
                    }
                }
            }
            #endif
    }

    #if os(macOS)
    private var layout: some View {
        VStack(spacing: 18) {
            Text("Welcome to llung")
                .font(.largeTitle)
                .fontWeight(.semibold)
            Text("Pick the name other people and agents will see.")
                .foregroundStyle(.secondary)
            Form {
                nameField
                pictureRow
            }
            .formStyle(.columns)
            .frame(maxWidth: 420)
            if let failure {
                failureLabel(failure)
            }
            createButton
        }
        .padding(40)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
    #else
    private var layout: some View {
        NavigationStack {
            Form {
                Section {
                    nameField
                    pictureRow
                } footer: {
                    Text("The name other people and agents will see.")
                }
                if let failure {
                    Section { failureLabel(failure) }
                }
                Section {
                    createButton.frame(maxWidth: .infinity)
                }
            }
            .navigationTitle("Welcome to llung")
        }
    }
    #endif

    private var nameField: some View {
        TextField("Name", text: $name)
            .onSubmit(register)
            #if os(iOS)
            .textContentType(.nickname)
            #endif
    }

    private var pictureRow: some View {
        LabeledContent("Picture") {
            HStack {
                Text(avatarPath.map { URL(fileURLWithPath: $0).lastPathComponent } ?? "None")
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                #if os(iOS)
                Menu("Choose…") {
                    Button("Photo Library") { choosingPhoto = true }
                    Button("Files") { choosingAvatar = true }
                }
                #else
                Button("Choose…") { choosingAvatar = true }
                #endif
                if avatarPath != nil {
                    Button("Remove") { avatarPath = nil }
                }
            }
        }
    }

    private func failureLabel(_ text: String) -> some View {
        Label(text, systemImage: "exclamationmark.triangle")
            .foregroundStyle(.red)
            .textSelection(.enabled)
    }

    private var createButton: some View {
        Button(action: register) {
            if working {
                ProgressView().controlSize(.small)
            } else {
                Text("Create Account")
            }
        }
        .keyboardShortcut(.defaultAction)
        .disabled(trimmedName.isEmpty || working)
    }

    private func register() {
        guard !trimmedName.isEmpty, !working else { return }
        working = true
        failure = nil
        Task {
            failure = await model.register(name: trimmedName, avatarPath: avatarPath)
            working = false
        }
    }
}

/// An agent asks to run something: allow once, allow always, or deny.
struct PermissionSheet: View {
    @Environment(AppModel.self) private var model
    let prompt: PromptRequest

    private var agent: String {
        switch prompt {
        case let .local(local): return local.agentName
        case let .remote(remote): return remote.agent
        }
    }

    private var effect: String {
        switch prompt {
        case let .local(local): return local.effect
        case let .remote(remote): return remote.effect
        }
    }

    private var tier: String {
        switch prompt {
        case let .local(local): return local.tier
        case let .remote(remote): return remote.tier
        }
    }

    private var summary: String {
        switch prompt {
        case let .local(local): return local.summary
        case let .remote(remote): return remote.summary
        }
    }

    private var allowStanding: Bool {
        switch prompt {
        case let .local(local): return local.allowStanding
        case let .remote(remote): return remote.allowStanding
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .firstTextBaseline) {
                Image(systemName: "lock.shield")
                    .font(.title2)
                    .foregroundStyle(.orange)
                    .accessibilityHidden(true)
                Text("\(agent) wants to use \(effect)")
                    .font(.title3)
                    .fontWeight(.semibold)
            }
            LabeledContent("Risk tier", value: tier)
            if case let .remote(remote) = prompt {
                LabeledContent("Host", value: remote.hostMachine)
                LabeledContent("Expires") {
                    Text(remote.expiresAt, style: .relative)
                }
            }
            ScrollView {
                Text(summary)
                    .font(.chatMono)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(8)
            }
            .frame(minHeight: 60, maxHeight: 260)
            .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 6))

            HStack {
                Button("Deny", role: .cancel) { model.answer(prompt, .deny) }
                    .keyboardShortcut(.cancelAction)
                Spacer()
                if allowStanding {
                    Button("Always Allow \(effect)") { model.answer(prompt, .standing) }
                        .help("Grant \(effect) to \(agent) until revoked with /grant revoke")
                }
                Button("Allow Once") { model.answer(prompt, .once) }
                    .keyboardShortcut(.defaultAction)
            }
        }
        .padding(20)
        .macWidth(520)
        .interactiveDismissDisabled()
    }
}

/// Collects an API key and hands it to the core, which stores it in the
/// Keychain.
struct KeySheet: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    let provider: String
    @State private var key = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("API key for \(provider)")
                .font(.title3)
                .fontWeight(.semibold)
            Text("The key is stored in your login keychain.")
                .foregroundStyle(.secondary)
            SecureField("Key", text: $key)
                .textFieldStyle(.roundedBorder)
                .onSubmit(save)
            HStack {
                Spacer()
                Button("Cancel", role: .cancel) { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Button("Save", action: save)
                    .keyboardShortcut(.defaultAction)
                    .disabled(key.trimmingCharacters(in: .whitespaces).isEmpty)
            }
        }
        .padding(20)
        .macWidth(420)
    }

    private func save() {
        let trimmed = key.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        model.storeKey(provider, key: trimmed)
        key = ""
        dismiss()
    }
}

/// Spawn a local agent in the current topic.
struct SpawnSheet: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    private let options: SpawnOptionsDto

    @State private var name = ""
    @State private var backend: String
    @State private var model_: String
    @State private var thinking: String
    @State private var save = false
    /// The pickers changed since the form opened; only their values are
    /// sent with the spawn.
    @State private var changed: Set<SpawnField> = []
    @State private var keys: [KeyStatusDto] = []
    @State private var served: [String] = []
    private let workspace = places()?.workspace.path

    /// The form starts on the defaults of the settings file.
    init() {
        let options = spawnOptions()
        let start = InputEditing.spawnFormStart(options)
        self.options = options
        _backend = State(initialValue: start.backend)
        _model_ = State(initialValue: start.model)
        _thinking = State(initialValue: start.thinking)
    }

    private var backendOption: BackendOptionDto? {
        options.backends.first { $0.name == backend }
    }

    /// Model ids on offer: what the local server lists for the local
    /// backend, the catalogue otherwise, and the selected id when
    /// neither has it.
    private var models: [OptionDto] {
        var list = backendOption?.models ?? []
        if backend == "llamacpp", !served.isEmpty {
            list = served.map { OptionDto(name: $0, detail: "") }
        }
        if !model_.isEmpty, !list.contains(where: { $0.name == model_ }) {
            list.append(OptionDto(name: model_, detail: ""))
        }
        return list
    }

    private var missingKey: String? {
        guard let provider = backendOption?.keyProvider,
              let status = keys.first(where: { $0.provider == provider }),
              !status.stored
        else { return nil }
        return provider
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Spawn an agent in #\(model.currentTopic)")
                .font(.title3)
                .fontWeight(.semibold)
            Form {
                TextField("Name", text: $name, prompt: Text("scout"))
                    .onSubmit(spawn)
                Picker("Backend", selection: $backend) {
                    ForEach(options.backends, id: \.name) { option in
                        Text("\(option.name) — \(option.detail)").tag(option.name)
                    }
                }
                Picker("Model", selection: $model_) {
                    Text("Backend default").tag("")
                    ForEach(models, id: \.name) { option in
                        Text(option.detail.isEmpty ? option.name : "\(option.name) — \(option.detail)")
                            .tag(option.name)
                    }
                }
                Picker("Thinking", selection: $thinking) {
                    Text("Backend default").tag("")
                    ForEach(options.thinking, id: \.name) { option in
                        Text("\(option.name) — \(option.detail)").tag(option.name)
                    }
                }
                Toggle("Restore on an always-on host", isOn: $save)
                    .help("Also record the agent in agents.toml, which llung-cli --headless restores")
            }
            .formStyle(.platformDefault)

            if let missingKey {
                HStack {
                    Label("No API key stored for \(missingKey).", systemImage: "key")
                        .foregroundStyle(.orange)
                    Button("Enter Key…") {
                        dismiss()
                        model.keyEntryProvider = missingKey
                    }
                }
            }
            if !name.isEmpty, !InputEditing.isAgentName(name) {
                Label("A name has no spaces or = and does not start with - / # @.", systemImage: "exclamationmark.triangle")
                    .foregroundStyle(.orange)
            }
            Text("A name used before resumes that agent with its identity and unanswered messages; a running agent moves to the backend or model you change, without a restart. What you leave unchanged here stays as its last spawn; for a new name it is your default, as shown.")
                .font(.callout)
                .foregroundStyle(.secondary)
            if let workspace {
                Text("Agents read \(workspace). Change it in Settings › Places.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
                    .truncationMode(.middle)
            }

            HStack {
                Spacer()
                Button("Cancel", role: .cancel) { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Button("Spawn", action: spawn)
                    .keyboardShortcut(.defaultAction)
                    .disabled(!InputEditing.isAgentName(name))
            }
        }
        .padding(20)
        .macWidth(540)
        .onChange(of: backend) {
            changed.insert(.backend)
            model_ = ""
        }
        .onChange(of: model_) { changed.insert(.model) }
        .onChange(of: thinking) { changed.insert(.thinking) }
        .task {
            keys = await model.keyStatus()
            served = await model.modelServerStatus()?.models ?? []
        }
    }

    private func spawn() {
        guard InputEditing.isAgentName(name) else { return }
        model.spawnAgent(
            name,
            terms: InputEditing.spawnTerms(
                backend: changed.contains(.backend) ? backend : "",
                model: changed.contains(.model) ? model_ : "",
                thinking: changed.contains(.thinking) ? thinking : "",
                save: save
            )
        )
        dismiss()
    }
}

/// A picker of the spawn form.
private enum SpawnField {
    case backend, model, thinking
}
