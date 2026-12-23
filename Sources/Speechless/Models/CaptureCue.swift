import SwiftUI

/// The camera light alone is not evidence that a mouth crop can be decoded.
enum CaptureCue: Equatable {
    case warming, starting, finding, position, recording
    var ready: Bool { self == .recording }
    var title: String {
        switch self {
        case .warming: return "Chwileczkę · Ładowanie modelu"
        case .starting: return "Chwileczkę · Uruchamianie kamery"
        case .finding: return "Chwileczkę · Szukam twarzy"
        case .position: return "Spójrz w kamerę"
        case .recording: return "Mów teraz"
        }
    }
    var color: Color {
        Color(white:ready ? 1 : 0.82)
    }
}
