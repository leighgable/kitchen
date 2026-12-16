import LlungKit
import XCTest
@testable import LlungUI

/// The app model on the real core, with a fresh account in a temporary
/// directory.
@MainActor
final class LiveCoreTests: XCTestCase {
    private var directory: URL!
    private var model: AppModel!

    override func setUp() async throws {
        directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("llung-app-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let client = try LlungClient(config: ClientConfig(
            dbPath: directory.appendingPathComponent("node.db").path,
            topic: "app-tests",
            relays: [],
            restoreAgents: false
        ))
        model = AppModel()
        model.attach(client, events: client.events)
    }

    override func tearDown() async throws {
        model.shutdown()
        model = nil
        try? FileManager.default.removeItem(at: directory)
    }

    /// Wait up to ten seconds for `condition`.
    private func wait(for what: String, _ condition: () -> Bool) async throws {
        for _ in 0..<500 {
            if condition() { return }
            try await Task.sleep(for: .milliseconds(20))
        }
        XCTFail("timed out waiting for \(what); rows: \(model.timeline.rows.map(\.content))")
        throw CancellationError()
    }

    private func notices() -> [String] {
        model.timeline.rows.compactMap {
            if case let .notice(text) = $0.content { return text }
            return nil
        }
    }

    func testRegisterChatSwitchTopicsAndReload() async throws {
        try await wait(for: "the registration request") { model.phase == .needsRegistration }
        let failure = await model.register(name: "tester", avatarPath: nil)
        XCTAssertNil(failure)
        try await wait(for: "ready") { model.phase == .ready }
        XCTAssertEqual(model.currentTopic, "app-tests")
        try await wait(for: "a snapshot") { model.snapshot?.myName == "tester" }

        // A sent message comes back as a row with the sender's name.
        model.draft = "hello **there**"
        model.send()
        try await wait(for: "the sent message") {
            model.timeline.rows.contains { $0.content == .text("hello **there**") }
        }
        let sent = try XCTUnwrap(model.timeline.rows.first { $0.content == .text("hello **there**") })
        XCTAssertEqual(sent.senderName, "tester")
        XCTAssertEqual(sent.senderId, model.snapshot?.peerId)
        XCTAssertNotNil(sent.date)

        // Command output arrives as notices.
        model.submit("/help")
        try await wait(for: "the help text") { notices().contains("Commands:") }

        // Switching topics empties the panel, confirms, and lists both.
        model.join("second")
        try await wait(for: "the topic switch") { model.currentTopic == "second" }
        try await wait(for: "the confirmation") { notices().contains("Switched to #second") }
        XCTAssertFalse(model.timeline.rows.contains { $0.id == sent.id })
        try await wait(for: "both topics in the snapshot") {
            model.snapshot?.topics == ["app-tests", "second"] && model.snapshot?.currentTopic == "second"
        }
        model.draft = "in the second topic"
        model.send()
        try await wait(for: "the second message") {
            model.timeline.rows.contains { $0.content == .text("in the second topic") }
        }

        // Going back reloads the first topic's history from the core.
        model.join("app-tests")
        try await wait(for: "the first topic's history") {
            model.currentTopic == "app-tests" && model.timeline.rows.contains { $0.id == sent.id }
        }
        XCTAssertFalse(model.timeline.rows.contains { $0.content == .text("in the second topic") })
        XCTAssertEqual(model.timeline.earlier, 0)

        // The status row names the topic once the core has computed it.
        try await wait(for: "the status row") { model.snapshot?.statusLine.hasPrefix("#app-tests") == true }

        // Returning from the background reconnects without a notice.
        let before = notices()
        model.resume()
        try await Task.sleep(for: .milliseconds(200))
        XCTAssertEqual(notices(), before)
    }

    func testRestartReopensTheSameAccount() async throws {
        // A second model on its own database: the one from setUp stays
        // unregistered and untouched.
        let path = directory.appendingPathComponent("restart.db").path
        let other = AppModel()
        other.start(.file(path: path, topic: "restart-tests"))
        defer { other.shutdown() }
        func wait(_ what: String, _ condition: () -> Bool) async throws {
            for _ in 0..<500 {
                if condition() { return }
                try await Task.sleep(for: .milliseconds(20))
            }
            XCTFail("timed out waiting for \(what)")
            throw CancellationError()
        }
        try await wait("the registration request") { other.phase == .needsRegistration }
        let failure = await other.register(name: "restarter", avatarPath: nil)
        XCTAssertNil(failure)
        try await wait("ready") { other.phase == .ready }
        other.draft = "before the restart"
        other.send()
        try await wait("the message") { other.timeline.rows.contains { $0.content == .text("before the restart") } }

        await other.restart(relays: [])
        XCTAssertNotEqual(other.phase, .ready, "the restart starts over")
        try await wait("ready again") { other.phase == .ready }
        try await wait("the history of the same account") {
            other.timeline.rows.contains { $0.content == .text("before the restart") }
        }
        try await wait("the snapshot") { other.snapshot?.myName == "restarter" }
    }

    func testAgentCommandsAnswerOnThisPlatform() async throws {
        try await wait(for: "the registration request") { model.phase == .needsRegistration }
        _ = await model.register(name: "tester", avatarPath: nil)
        try await wait(for: "ready") { model.phase == .ready }

        model.submit("/tools")
        try await wait(for: "the tool list") { notices().contains { $0.hasPrefix("Tools:") } }
        model.submit("/status")
        try await wait(for: "the status answer") { notices().count >= 2 }
        XCTAssertTrue(model.snapshot?.agents.isEmpty ?? true)
    }
}
