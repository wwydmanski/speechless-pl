import SwiftUI

struct PracticeView: View {
    @ObservedObject var session: PracticeSession
    @Environment(\.accessibilityReduceMotion) private var reduce
    private let secondary = Color(white: 0.73)
    private let muted = Color(white: 0.62)
    private var guided: Bool { session.page == .prompt }
    private var ready: Bool { session.cue == .recording }
    private var starting: Bool { session.active && !ready }
    private var needsRetry: Bool {
        !session.message.isEmpty && !session.needsPermission && !session.active && !session.processing
    }
    private var animation: Animation? { reduce ? nil : .easeOut(duration: 0.19) }

    var body: some View {
        Group {
            switch session.page {
            case .playground, .prompt: exercise
            case .complete, .finished: completion
            case .transfer: transfer
            }
        }
        .font(.system(size: 14))
        .foregroundStyle(.white)
        .multilineTextAlignment(.center)
        .frame(width: 660, height: 570)
        .background { SetupBackdrop() }
        .animation(animation, value: session.page)
        .preferredColorScheme(.dark)
        .tint(.white)
    }

    private var exercise: some View {
        VStack(spacing: 0) {
            ZStack {
                Text(guided ? "Ćwiczenie" : "Piaskownica").font(.system(size: 15, weight: .semibold))
                HStack {
                    Spacer()
                    if guided {
                        Button("Pomiń", action: session.skip)
                            .buttonStyle(.plain).foregroundStyle(secondary)
                            .accessibilityHint("Odrzuć ten zestaw ćwiczeń i zamknij okno.")
                    } else {
                        Button("Gotowe") { session.onClose?() }
                            .buttonStyle(.plain).foregroundStyle(secondary).disabled(session.busy)
                    }
                }.padding(.trailing, 25)
            }
            .frame(height: 40)
            .padding(.top, 30)

            ZStack {
                if guided { progress }
            }.frame(height: 61)
            PracticeLips(pose: session.pose, active: ready, warming: starting || !session.readerReady)
                .frame(width: 328, height: 130)

            VStack(spacing: 0) {
                Text(headline)
                    .font(.system(size: headline.count <= 21 ? 42 : 33, weight: .semibold))
                    .tracking(headline.count <= 21 ? -1.5 : -0.98)
                    .lineLimit(guided ? 2 : 3)
                    .truncationMode(.head)
                    .minimumScaleFactor(0.68)
                    .frame(width: 548, height: 96)
                    .id(guided ? session.index : -1)
                    .transition(.opacity)
                    .animation(animation, value: session.index)
                Text(detail)
                    .font(.system(size: 15))
                    .foregroundStyle(needsRetry ? .white : secondary)
                    .lineSpacing(3).lineLimit(2).minimumScaleFactor(0.87)
                    .frame(width: 530, height: 48, alignment: .top)
                status.frame(height: 56).padding(.top, 6)
            }
            Spacer()
            VStack(spacing: 10) {
                if !guided {
                    Button {
                        session.start()
                    } label: {
                        HStack(spacing: 7) {
                            Text("Poćwicz sześć zdań")
                            Image(systemName: "arrow.right").font(.system(size: 11, weight: .semibold))
                        }.font(.system(size: 14, weight: .medium))
                    }.buttonStyle(.plain).disabled(session.busy)
                }
                Text(session.practiceNotice)
                    .foregroundStyle(secondary)
                    .font(.system(size: 12)).lineSpacing(3).frame(width: 560)
            }.padding(.bottom, 24)
        }
    }

    private var progress: some View {
        HStack(spacing: 11) {
            HStack(spacing: 4) {
                ForEach(session.phrases.indices, id: \.self) { i in
                    Capsule().fill(.white.opacity(i < session.index ? 0.93 : i == session.index ? 0.52 : 0.15))
                        .frame(width: 20, height: 3)
                }
            }
            Text("\(session.index + 1) z \(session.phrases.count)")
                .font(.system(size: 12, weight: .medium)).monospacedDigit().foregroundStyle(secondary)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Zdanie \(session.index + 1) z \(session.phrases.count)")
        .animation(animation, value: session.index)
    }

    private var headline: String {
        if guided { return session.phrase.text }
        if session.transcript.isEmpty { return "Powiedz cokolwiek." }
        let text = session.transcript
        if text.count <= 108 { return text }
        return "…" + text.suffix(106)
    }

    private var detail: String {
        if session.readerFailed { return "Lokalny czytnik zatrzymał się." }
        if !session.message.isEmpty && !session.processing { return session.message }
        if session.processing { return guided ? "Sprawdzanie zdania…" : "Kończenie transkrypcji…" }
        if starting { return "Poczekaj na czerwony błysk." }
        if ready { return guided ? "Powiedz zdanie i zrób pauzę." : "Puść Prawy Option, gdy skończysz." }
        if session.matched { return "Zgadza się! Oto kolejne zdanie." }
        if guided { return "Poczekaj na czerwony błysk, a następnie powiedz to zdanie bardzo cicho." }
        if !session.transcript.isEmpty { return "Spróbuj kolejnego zdania lub poćwicz z podpowiedzią." }
        return "Poczekaj na czerwony błysk, a następnie mów cicho i naturalnie."
    }

    @ViewBuilder private var status: some View {
        if session.needsPermission {
            Button("Włącz dostęp") { session.onPermissions?() }.buttonStyle(PracticeButton())
        } else if session.readerFailed {
            Button("Uruchom ponownie") { session.onRestart?() }.buttonStyle(PracticeButton())
        } else if session.processing || !session.readerReady || starting {
            HStack(spacing: 10) {
                ProgressView().controlSize(.small)
                Text(session.processing ? (session.needsRelease ? "Puść Prawy Option" : "Czytanie…")
                     : session.cue?.title ?? "Przygotowywanie…")
            }.fontWeight(.medium)
        } else if ready {
            HStack(spacing: 9) {
                Circle().fill(Color(red: 1, green: 0.26, blue: 0.24)).frame(width: 8, height: 8)
                Text("Mów teraz").font(.system(size: 16, weight: .semibold))
            }
        } else if session.needsRelease {
            Text("Puść Prawy Option").fontWeight(.medium)
        } else {
            HStack(spacing: 8) {
                Text("Przytrzymaj")
                Text("Prawy Option ⌥")
                    .font(.system(size: 15, weight: .semibold))
                    .padding(.horizontal, 11).padding(.vertical, 6)
                    .background(.white.opacity(0.09), in: RoundedRectangle(cornerRadius: 7))
                    .overlay(RoundedRectangle(cornerRadius: 7).strokeBorder(.white.opacity(0.24)))
                    .shadow(color: .black.opacity(0.28), radius: 2, y: 2)
                if session.recordsClip { Text("aby nagrać i wysłać") }
                else if needsRetry { Text("aby spróbować ponownie") }
            }.font(.system(size: 16, weight: .medium))
                .accessibilityElement(children: .ignore)
                .accessibilityLabel(session.recordsClip ? "Przytrzymaj Prawy Option, aby nagrać i wysłać" :
                                    needsRetry ? "Przytrzymaj Prawy Option, aby spróbować ponownie" : "Przytrzymaj Prawy Option")
        }
    }

    private var transfer: some View {
        VStack(spacing: 18) {
            PracticeLips(pose: .rest, active: false, warming: session.sending)
                .frame(width: 272, height: 108)
            if session.sending {
                HStack(spacing: 10) {
                    ProgressView().controlSize(.small)
                    Text("Wysyłanie sześciu klipów…").fontWeight(.medium)
                }
            } else {
                Text("Wysyłanie nie powiodło się.").font(.system(size: 28, weight: .semibold))
                Text(session.message).foregroundStyle(secondary).lineSpacing(3).frame(width: 450)
                Button("Ponów", action: session.retryUpload).buttonStyle(PracticeButton())
                Button("Pomiń", action: session.skip).buttonStyle(.plain).foregroundStyle(secondary)
            }
        }
    }

    private var completion: some View {
        VStack(spacing: 0) {
            Spacer()
            PracticeLips(pose: .rest, active: false, warming: false).frame(width: 272, height: 108)
            Text("Wszystko gotowe.")
                .font(.system(size: 37, weight: .semibold)).tracking(-1.2).padding(.top, 18)
            Text(session.page == .finished ? "Speechless otrzymał wszystkie sześć klipów. Dziękujemy za pomoc w treningu." : "Sześć zdań rozpoznano poprawnie na tym Macu. Nie wysłano żadnych klipów.")
                .font(.system(size: 16)).foregroundStyle(secondary).padding(.top, 10)
            Button(session.needsRelease ? "Puść Prawy Option" : "Gotowe") { session.onClose?() }
                .buttonStyle(PracticeButton()).keyboardShortcut(.defaultAction)
                .padding(.top, 32).disabled(session.needsRelease)
            Spacer()
            Text("Przytrzymaj Prawy Option, aby dyktować. Kliknij dwukrotnie dla trybu bez użycia rąk. Esc anuluje.")
                .font(.system(size: 12)).foregroundStyle(muted).padding(.bottom, 24)
        }
    }
}

private struct PracticeButton: ButtonStyle {
    @Environment(\.isEnabled) private var enabled
    func makeBody(configuration: Configuration) -> some View {
        configuration.label.font(.system(size: 14, weight: .semibold))
            .padding(.horizontal, 18).frame(minWidth: 176, minHeight: 42)
            .foregroundStyle(.black)
            .background(Color.white, in: Capsule())
            .opacity(enabled ? (configuration.isPressed ? 0.7 : 1) : 0.35)
            .contentShape(Capsule())
    }
}
