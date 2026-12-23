struct PracticePhrase: Codable, Identifiable, Equatable {
    let id: String
    let text: String
    let focus: String
}

/// Preserve IDs and wording once recordings exist. A new script gets a new version.
enum PracticeCorpus {
    static let version = "pl-PL-v1"

    private static let anchors: [PracticePhrase] = [
        .init(id: "a01", text: "Dzień dobry wszystkim.", focus: "anchor"),
        .init(id: "a02", text: "Czy możemy przełożyć spotkanie na piątek?", focus: "anchor")
    ]

    private static let closures: [PracticePhrase] = [
        .init(id: "p01", text: "Proszę połóż mapę na biurku.", focus: "closures"),
        .init(id: "p02", text: "Może zarezerwujemy większą salę.", focus: "closures"),
        .init(id: "p03", text: "Brakuje przycisku na samym dole.", focus: "closures"),
        .init(id: "p04", text: "Zapisz przypomnienie w moim kalendarzu.", focus: "closures"),
        .init(id: "p05", text: "Zrób kopię zapasową zanim zaczniesz.", focus: "closures"),
        .init(id: "p06", text: "Oba zdjęcia wyszły trochę rozmazane.", focus: "closures"),
        .init(id: "p07", text: "Budżet wygląda teraz znacznie lepiej.", focus: "closures"),
        .init(id: "p08", text: "Skopiuj wiadomość na pustą stronę.", focus: "closures"),
        .init(id: "p09", text: "Możemy spóźnić się kilka minut.", focus: "closures"),
        .init(id: "p10", text: "Daj mi znać, gdy przyjdzie paczka.", focus: "closures"),
        .init(id: "p11", text: "Kupię po drodze trochę mleka.", focus: "closures"),
        .init(id: "p12", text: "W drukarce skończył się papier.", focus: "closures"),
        .init(id: "p13", text: "Czy możemy zamienić górny i dolny wiersz?", focus: "closures"),
        .init(id: "p14", text: "Zapisz mnie na poranną zmianę.", focus: "closures"),
        .init(id: "p15", text: "Wrócę dosłownie za chwilę.", focus: "closures"),
        .init(id: "p16", text: "Wyślij mi kopię ostatecznego planu.", focus: "closures")
    ]

    private static let transitions: [PracticePhrase] = [
        .init(id: "v01", text: "Czy widziałeś już nowe biuro?", focus: "transitions"),
        .init(id: "v02", text: "Zapisz pierwszy szkic w tym folderze.", focus: "transitions"),
        .init(id: "v03", text: "Pogoda nad morzem była cudowna.", focus: "transitions"),
        .init(id: "v04", text: "Przejrzyjmy te liczby przy obiedzie.", focus: "transitions"),
        .init(id: "v05", text: "Który widok wolisz bardziej?", focus: "transitions"),
        .init(id: "v06", text: "Mamy dość jedzenia na cały weekend.", focus: "transitions"),
        .init(id: "v07", text: "Nagranie zacina się w połowie.", focus: "transitions"),
        .init(id: "v08", text: "Ścisz trochę dźwięk w głośnikach.", focus: "transitions"),
        .init(id: "v09", text: "Znalazłem kilka rzeczy do poprawy.", focus: "transitions"),
        .init(id: "v10", text: "Kto opiekuje się naszymi gośćmi?", focus: "transitions"),
        .init(id: "v11", text: "Zostaw kopertę przy drzwiach wejściowych.", focus: "transitions"),
        .init(id: "v12", text: "Kawiarnia jest tuż po drugiej stronie ulicy.", focus: "transitions"),
        .init(id: "v13", text: "Pełną listę znajdziesz poniżej.", focus: "transitions"),
        .init(id: "v14", text: "Gotuj zupę jeszcze kilka minut.", focus: "transitions"),
        .init(id: "v15", text: "Dzięki za zorganizowanie całej podróży.", focus: "transitions"),
        .init(id: "v16", text: "Lot był spokojniejszy, niż się spodziewałem.", focus: "transitions")
    ]

    private static let numbers: [PracticePhrase] = [
        .init(id: "n01", text: "Czy możemy zacząć o wpół do dziewiątej?", focus: "numbers"),
        .init(id: "n02", text: "Potrzebuję dwa bilety na ten spektakl.", focus: "numbers"),
        .init(id: "n03", text: "Pierwszy pociąg odjeżdża o szóstej piętnaście.", focus: "numbers"),
        .init(id: "n04", text: "Spotkajmy się za kwadrans ósma.", focus: "numbers"),
        .init(id: "n05", text: "Zmień datę na trzeciego maja.", focus: "numbers"),
        .init(id: "n06", text: "Na spotkaniu jest dwanaście osób.", focus: "numbers"),
        .init(id: "n07", text: "To kosztuje dwadzieścia złotych miesięcznie.", focus: "numbers"),
        .init(id: "n08", text: "Zostały nam jeszcze trzy tygodnie.", focus: "numbers"),
        .init(id: "n09", text: "Łącznie wyszło trzynaście złotych.", focus: "numbers"),
        .init(id: "n10", text: "Łącznie wyszło trzydzieści złotych.", focus: "numbers"),
        .init(id: "n11", text: "Spotkajmy się na peronie czwartym.", focus: "numbers"),
        .init(id: "n12", text: "Pokój siódmy znajduje się na parterze.", focus: "numbers"),
        .init(id: "n13", text: "Ostateczny wynik to dwa zero.", focus: "numbers"),
        .init(id: "n14", text: "Zostaw przerwę na dziesięć minut.", focus: "numbers"),
        .init(id: "n15", text: "Ustaw minutnik na piętnaście minut.", focus: "numbers"),
        .init(id: "n16", text: "Ustaw minutnik na pięćdziesiąt minut.", focus: "numbers")
    ]

    private static let contrasts: [PracticePhrase] = [
        .init(id: "c01", text: "Mogę przyjść w poniedziałek.", focus: "contrast"),
        .init(id: "c02", text: "Nie mogę przyjść w poniedziałek.", focus: "contrast"),
        .init(id: "c03", text: "Proszę dodaj ostatni akapit.", focus: "contrast"),
        .init(id: "c04", text: "Proszę usuń ostatni akapit.", focus: "contrast"),
        .init(id: "c05", text: "Powinniśmy wysłać aktualizację dzisiaj.", focus: "contrast"),
        .init(id: "c06", text: "Nie powinniśmy wysyłać aktualizacji dzisiaj.", focus: "contrast"),
        .init(id: "c07", text: "Pokaż mi notatki z zeszłego tygodnia.", focus: "contrast"),
        .init(id: "c08", text: "Pokaż mi wyniki z zeszłego tygodnia.", focus: "contrast"),
        .init(id: "c09", text: "To jest plik, którego szukałem.", focus: "contrast"),
        .init(id: "c10", text: "To nie jest plik, którego szukałem.", focus: "contrast"),
        .init(id: "c11", text: "Czy drzwi wejściowe są zamknięte?", focus: "contrast"),
        .init(id: "c12", text: "Czy drzwi wejściowe są otwarte?", focus: "contrast"),
        .init(id: "c13", text: "Zostaw na razie włączone światło.", focus: "contrast"),
        .init(id: "c14", text: "Zostaw na razie wyłączone światło.", focus: "contrast"),
        .init(id: "c15", text: "Sprawdzę rozkład jazdy pociągów.", focus: "contrast"),
        .init(id: "c16", text: "Sprawdzę rozkład lotów na jutro.", focus: "contrast")
    ]

    static let all = anchors + closures + transitions + numbers + contrasts

    /// Cover all four speaking skills in every set. The two former anchors
    /// can still appear as extra prompts, but no sentence or slot is fixed.
    static func session(excluding previous: Set<String> = []) -> [PracticePhrase] {
        let pools = [closures, transitions, numbers, contrasts]
        var choices = pools.compactMap { pool in
            pool.filter { !previous.contains($0.id) }.randomElement()
        }
        let used = previous.union(choices.map(\.id))
        let extras = all.filter { !used.contains($0.id) }.shuffled()
        choices.append(contentsOf: extras.prefix(6 - choices.count))
        return choices.shuffled()
    }
}
