import AppKit
import XCTest
@testable import Speechless

final class PracticeCorpusTests: XCTestCase {
    func testPromptsHaveUniqueKeysAndFitTheReadingArea() {
        let all = PracticeCorpus.all
        XCTAssertEqual(all.count, 66)
        XCTAssertEqual(Set(all.map(\.id)).count, all.count)
        XCTAssertEqual(Set(all.map(\.text)).count, all.count)
        let font = NSFont.systemFont(ofSize: 30, weight: .semibold)
        for phrase in all {
            XCTAssertTrue((3...10).contains(phrase.text.split(separator: " ").count), phrase.id)
            XCTAssertFalse(phrase.text.contains(where: \.isNumber), phrase.id)
            let size = (phrase.text as NSString).boundingRect(
                with: NSSize(width: 480, height: CGFloat.greatestFiniteMagnitude),
                options: [.usesLineFragmentOrigin, .usesFontLeading],
                attributes: [.font: font]
            )
            XCTAssertLessThanOrEqual(size.height, 3 * (font.ascender - font.descender + font.leading), phrase.id)
        }
    }

    func testStableV1LabelsWithoutFixedAnchorsOrSlots() {
        XCTAssertEqual(PracticeCorpus.version, "pl-PL-v1")
        let labels = PracticeCorpus.all.map(\.id)
        XCTAssertEqual(labels, ["a01","a02"] + ["p","v","n","c"].flatMap { prefix in
            (1...16).map { prefix + String(format: "%02d", $0) }
        })
        let first = PracticeCorpus.session(excluding: ["a01","a02"])
        XCTAssertEqual(first.count, 6)
        XCTAssertFalse(first.contains { $0.focus == "anchor" })
        let second = PracticeCorpus.session(excluding: Set(first.map(\.id)))
        XCTAssertTrue(Set(first.map(\.id)).isDisjoint(with: second.map(\.id)))
    }

    func testEverySetCoversEveryPoolAndSkipsBothRecentSets() {
        var recent = [String]()
        for _ in 0..<128 {
            let prompts = PracticeCorpus.session(excluding: Set(recent))
            XCTAssertEqual(prompts.count, 6)
            XCTAssertTrue(prompts.allSatisfy { PracticeCorpus.all.contains($0) })
            let ids = prompts.map(\.id)
            XCTAssertEqual(Set(ids).count, 6)
            XCTAssertTrue(Set(ids).isDisjoint(with: recent))
            XCTAssertTrue(Set(prompts.map(\.focus)).isSuperset(of: ["closures", "transitions", "numbers", "contrast"]))
            recent = Array(recent.suffix(6)) + ids
        }
    }
}
