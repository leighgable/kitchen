import LlungKit
import XCTest
@testable import LlungUI

final class InputEditingTests: XCTestCase {
    func testReplacingUsesUTF8Offsets() {
        XCTAssertEqual(InputEditing.replacing("/mod", start: 0, end: 4, with: "/modelserver "), "/modelserver ")
        // "é" is two bytes: the token after it starts at byte 4.
        XCTAssertEqual(InputEditing.replacing("é @x", start: 3, end: 5, with: "@file"), "é @file")
        XCTAssertEqual(InputEditing.replacing("abc", start: 3, end: 3, with: "d"), "abcd")
    }

    func testReplacingRefusesBadRanges() {
        XCTAssertEqual(InputEditing.replacing("é", start: 1, end: 2, with: "x"), "é")
        XCTAssertEqual(InputEditing.replacing("abc", start: 2, end: 9, with: "x"), "abc")
        XCTAssertEqual(InputEditing.replacing("abc", start: 2, end: 1, with: "x"), "abc")
        XCTAssertEqual(InputEditing.replacing("abc", start: -1, end: 1, with: "x"), "abc")
    }

    func testAcceptingACoreCompletion() throws {
        let line = "/agent spawn scout backend=lem"
        let picker = try XCTUnwrap(completions(text: line, cursor: UInt32(line.utf8.count)))
        let item = try XCTUnwrap(picker.items.first { $0.label == "lemonade" })
        XCTAssertEqual(
            InputEditing.accepting(item, of: picker, in: line),
            "/agent spawn scout backend=lemonade "
        )
    }

    func testListCommandsOfferTheirSubcommands() throws {
        for command in ["/rw", "/data", "/interpreters"] {
            let line = "\(command) "
            let picker = try XCTUnwrap(completions(text: line, cursor: UInt32(line.utf8.count)))
            XCTAssertEqual(picker.items.map(\.label), ["add", "rm", "list"], command)
            XCTAssertFalse(picker.enterAccepts, "Return sends the bare command")
            let add = try XCTUnwrap(picker.items.first)
            XCTAssertTrue(add.keepOpen)
            XCTAssertEqual(InputEditing.accepting(add, of: picker, in: line), "\(command) add ")
        }
    }

    func testSaveLineNamesTheAttachmentByItsId() {
        XCTAssertEqual(
            InputEditing.saveLine(cid: "0123456789abcdef0123456789abcdef"),
            "/save 0123456789abcdef"
        )
        XCTAssertEqual(InputEditing.saveLine(cid: "abc"), "/save abc")
    }

    func testAttachLineQuotesPathsWithSpaces() {
        XCTAssertEqual(InputEditing.attachLine(path: "/tmp/a.png"), "/attach /tmp/a.png")
        XCTAssertEqual(InputEditing.attachLine(path: "/tmp/my pic.png"), "/attach \"/tmp/my pic.png\"")
    }

    func testSpawnTermsLeaveOutDefaults() {
        XCTAssertEqual(InputEditing.spawnTerms(backend: "llamacpp", model: "", thinking: "", save: false), ["backend=llamacpp"])
        XCTAssertEqual(
            InputEditing.spawnTerms(backend: "kimi", model: " kimi-k2-thinking ", thinking: "high", save: true),
            ["backend=kimi", "model=kimi-k2-thinking", "thinking=high", "--save"]
        )
    }

    func testSpawnFormStartsOnTheDefaults() {
        func options(backend: String?, model: String?, thinking: String?) -> SpawnOptionsDto {
            var options = spawnOptions()
            options.defaultBackend = backend
            options.defaultModel = model
            options.defaultThinking = thinking
            return options
        }
        var start = InputEditing.spawnFormStart(options(backend: nil, model: nil, thinking: nil))
        XCTAssertEqual(start.backend, "llamacpp")
        XCTAssertEqual(start.model, "")
        XCTAssertEqual(start.thinking, "")

        start = InputEditing.spawnFormStart(options(backend: "Anthropic", model: "claude-opus-4-5", thinking: "high"))
        XCTAssertEqual(start.backend, "anthropic")
        XCTAssertEqual(start.model, "claude-opus-4-5")
        XCTAssertEqual(start.thinking, "high")

        // A default model without a default backend belongs to the built-in one.
        start = InputEditing.spawnFormStart(options(backend: nil, model: "my-gguf", thinking: "extreme"))
        XCTAssertEqual(start.backend, "llamacpp")
        XCTAssertEqual(start.model, "my-gguf")
        XCTAssertEqual(start.thinking, "", "a level the catalogue lacks is left to the backend")

        // A backend the catalogue lacks: the built-in one, without the model.
        start = InputEditing.spawnFormStart(options(backend: "nope", model: "x", thinking: nil))
        XCTAssertEqual(start.backend, "llamacpp")
        XCTAssertEqual(start.model, "")
    }

    func testAgentNames() {
        XCTAssertTrue(InputEditing.isAgentName("scout"))
        XCTAssertTrue(InputEditing.isAgentName("scout-2"))
        for bad in ["", "two words", "a=b", "-x", "/x", "#x", "@x"] {
            XCTAssertFalse(InputEditing.isAgentName(bad), bad)
        }
    }

    func testInputHistoryDedupesBoundsAndRestoresTheDraft() {
        var history = InputHistory()
        XCTAssertNil(history.older(from: ""))
        history.record(" same ")
        history.record("same")
        history.record("   ")
        XCTAssertEqual(history.count, 1)

        history.record("next")
        XCTAssertEqual(history.older(from: "draft"), "next")
        XCTAssertTrue(history.isShowing("next"))
        XCTAssertEqual(history.older(from: "next"), "same")
        XCTAssertNil(history.older(from: "same"))
        XCTAssertEqual(history.newer(), "next")
        XCTAssertEqual(history.newer(), "draft")
        XCTAssertNil(history.newer())

        for n in 0..<(InputHistory.capacity + 20) {
            history.record("line \(n)")
        }
        XCTAssertEqual(history.count, InputHistory.capacity)
    }

    func testRelayPreferenceParsing() {
        XCTAssertEqual(RelayPreference.parse(" /ip4/1.2.3.4/tcp/4001 \n\n/dns4/r.example/tcp/443\n"), [
            "/ip4/1.2.3.4/tcp/4001",
            "/dns4/r.example/tcp/443",
        ])
        XCTAssertEqual(RelayPreference.parse(""), [])
    }
}
