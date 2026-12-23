import XCTest
@testable import Speechless

final class PracticeMatchTests: XCTestCase {
    private func matches(_ transcript: String, _ id: String) -> Bool {
        PracticeMatch.matches(transcript, phrase: PracticeCorpus.all.first { $0.id == id }!)
    }

    func testEveryPromptMatchesOnlyItselfAcrossTheCorpus() {
        for phrase in PracticeCorpus.all {
            let heard = "  „" + phrase.text.uppercased().replacingOccurrences(of: " ", with: "\n  ") + "” "
            let hits = PracticeCorpus.all.filter { PracticeMatch.matches(heard, phrase: $0) }
            XCTAssertEqual(hits, [phrase], phrase.id)
        }
    }

    func testWrittenNumbersKeepTheirMeaning() {
        XCTAssertTrue(matches("Potrzebuję 2 bilety na ten spektakl.", "n02"))
        XCTAssertTrue(matches("To kosztuje 20 zł miesięcznie.", "n07"))
        XCTAssertTrue(matches("Ostateczny wynik to 2-0.", "n13"))
        XCTAssertTrue(matches("Ustaw minutnik na 15 minut", "n15"))
        XCTAssertFalse(matches("Ustaw minutnik na 50 minut", "n15"))
        XCTAssertFalse(matches("Ustaw minutnik na -15 minut", "n15"))
        XCTAssertFalse(matches("Łącznie wyszło 30 zł.", "n09"))
    }

    func testSilenceNegationDirectionAndOrderAreNeverInferred() {
        for (id, text) in [
            ("a01", ""), ("a01", "…  !"), ("a01", "Dzień dobry"),
            ("a01", "Dzień dobry jeszcze raz wszystkim"),
            ("a01", "Dzień dzień dobry wszystkim"),
            ("c01", "Nie mogę przyjść w poniedziałek"),
            ("c02", "Mogę przyjść w poniedziałek"),
            ("c09", "To nie jest plik, którego szukałem."),
            ("c14", "Zostaw na razie włączone światło.")
        ] {
            XCTAssertFalse(matches(text, id), text)
        }
    }
}
