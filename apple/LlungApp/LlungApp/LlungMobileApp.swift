import LlungUI
import SwiftUI

/// The iPhone and iPad app: the shared views on an account inside the
/// app's container. Agents run on a desktop peer.
@main
struct LlungMobileApp: App {
    @State private var model = AppModel()
    @State private var wasInBackground = false
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            RootView()
                .environment(model)
                .task { model.start(.appContainer, relays: RelayPreference.load()) }
        }
        .onChange(of: scenePhase) { _, phase in
            switch phase {
            case .background:
                wasInBackground = true
            case .active where wasInBackground:
                wasInBackground = false
                model.resume()
            default:
                break
            }
        }
    }
}
