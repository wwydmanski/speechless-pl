import Foundation

/// Compare the reader's own transcript with the displayed Polish words. Both sides
/// get the same small set of spelling rules. Order and repetitions matter.
enum PracticeMatch {
    static func matches(_ transcript: String, phrase: PracticePhrase) -> Bool {
        let heard = words(transcript)
        return !heard.isEmpty && heard == words(phrase.text)
    }

    // Numbers occurring in the Polish practice script. Keep negation intact and
    // distinguish cardinal numbers from ordinals.
    private static let forms: [String: [String]] = [
        "0": ["zero"],
        "2": ["dwa"],
        "3": ["trzy"],
        "10": ["dziesięć"],
        "12": ["dwanaście"],
        "13": ["trzynaście"],
        "15": ["piętnaście"],
        "20": ["dwadzieścia"],
        "30": ["trzydzieści"],
        "50": ["pięćdziesiąt"],
        "zł": ["złotych"]
    ]

    private static func words(_ input: String) -> [String] {
        // Do not silently strip a numeric sign or percentage. A score such
        // as 2-0 still has two spoken tokens.
        guard input.range(of: #"(?<!\d)[+−-]\s*\d|\d\s*%"#, options: .regularExpression) == nil else { return [] }
        let text = input.lowercased()
            .replacingOccurrences(of: #"(\d+)\s*zł\b"#, with: "$1 złotych", options: .regularExpression)
        return text.split { $0.isWhitespace || $0.isPunctuation }.flatMap { token -> [String] in
            let word = String(token)
            return forms[word] ?? [word]
        }
    }
}
