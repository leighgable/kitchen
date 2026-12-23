import Foundation

/// The lines sent from the message input, oldest first, with a recall
/// position for stepping through them.
public struct InputHistory {
    /// The most lines kept; the oldest is dropped past this.
    public static let capacity = 100

    private var entries: [String] = []
    private var position: Int?
    /// The draft that was in the input when recall started.
    private var stash = ""

    public init() {}

    public var count: Int { entries.count }

    /// Add a sent line and end any recall. Blank lines and a repeat of
    /// the newest line are not added.
    public mutating func record(_ line: String) {
        position = nil
        stash = ""
        let line = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !line.isEmpty, entries.last != line else { return }
        entries.append(line)
        if entries.count > Self.capacity {
            entries.removeFirst()
        }
    }

    /// Whether `draft` is the line recall currently shows.
    public func isShowing(_ draft: String) -> Bool {
        guard let position else { return false }
        return entries[position] == draft
    }

    /// The line before the one shown, or the newest when `draft` is not
    /// a recalled line; `draft` is then kept for `newer()`. `nil` at the
    /// oldest line or with no lines.
    public mutating func older(from draft: String) -> String? {
        guard !entries.isEmpty else { return nil }
        guard let current = position, isShowing(draft) else {
            stash = draft
            position = entries.count - 1
            return entries[entries.count - 1]
        }
        guard current > 0 else { return nil }
        position = current - 1
        return entries[current - 1]
    }

    /// The line after the one shown; past the newest, the draft recall
    /// started from. `nil` when no recall is in progress.
    public mutating func newer() -> String? {
        guard let current = position else { return nil }
        guard current + 1 < entries.count else {
            position = nil
            let draft = stash
            stash = ""
            return draft
        }
        position = current + 1
        return entries[current + 1]
    }
}
