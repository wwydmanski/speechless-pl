import AppKit
import AVFoundation
import SwiftUI

/// Permissions and Playground share the window while the local reader warms up.
struct Onboarding: View {
    @ObservedObject var session: PracticeSession
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        ZStack {
            SetupBackdrop()
            if session.needsPermission {
                SetupAccessView(access: session.setupAccess, showRecovery: session.showAccessRecovery,
                                recheck: { session.refreshAccess(recheck: true) },
                                enable: { session.onPermissions?() })
                if !session.readerReady && !session.readerFailed {
                    HStack(spacing: 7) {
                        ProgressView().controlSize(.small)
                        Text("Przygotowywanie…").font(.system(size: 12))
                    }
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topTrailing)
                    .padding(.top, 35).padding(.trailing, 25)
                }
            } else {
                PracticeView(session: session)
            }
        }
        .frame(width: 660, height: 570)
        .foregroundStyle(.white)
        .preferredColorScheme(.dark)
        .tint(.white)
        .animation(reduceMotion ? nil : .easeOut(duration: 0.20), value: session.needsPermission)
    }
}

struct SetupBackdrop: View {
    var body: some View {
        RadialGradient(colors: [Color(white: 0.153), Color(white: 0.090), Color(white: 0.052)],
                       center: UnitPoint(x: 0.5, y: 0.34), startRadius: 0, endRadius: 408)
    }
}

struct SetupAction: ButtonStyle {
    @Environment(\.isEnabled) private var enabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label.font(.system(size: 14, weight: .semibold))
            .padding(.horizontal, 22).frame(minWidth: 170, minHeight: 42)
            .foregroundStyle(.black)
            .background(.white, in: Capsule())
            .contentShape(Capsule())
            .opacity(enabled ? (configuration.isPressed ? 0.75 : 1) : 0.40)
    }
}

private struct Wordmark: View {
    var body: some View {
        HStack(spacing: 7) {
            Image(nsImage: SpeechlessMark.image(active: false)).accessibilityHidden(true)
            Text("Speechless").font(.system(size: 16, weight: .semibold)).tracking(-0.3)
        }
        .frame(height: 26).padding(.top, 30)
    }
}

struct SetupAccess: Equatable {
    enum Step { case accessibility, inputMonitoring, reconnect, camera, ready }

    let needsAccessibility: Bool
    let camera: AVAuthorizationStatus
    var needsInputMonitoring = false
    var needsShortcutRetry = false

    var step: Step {
        if needsAccessibility { return .accessibility }
        if needsInputMonitoring { return .inputMonitoring }
        if needsShortcutRetry { return .reconnect }
        return camera == .authorized ? .ready : .camera
    }

    var pane: String? {
        switch step {
        case .accessibility: return "Dostępność"
        case .inputMonitoring: return "Monitorowanie wprowadzania"
        default: return nil
        }
    }

    var opensSettings: Bool {
        pane != nil || (step == .camera && camera == .denied)
    }

    var action: String {
        if let pane { return "Otwórz ustawienia: \(pane)" }
        if step == .reconnect { return "Sprawdź Prawy Option" }
        if step == .ready { return "Kontynuuj" }
        return camera == .notDetermined ? "Zezwól na dostęp do kamery" : "Otwórz ustawienia kamery"
    }

    var instruction: String {
        switch step {
        case .accessibility: return "Speechless potrzebuje tego dostępu, aby wykrywać Prawy Option i wklejać tekst."
        case .inputMonitoring: return "Pozwala wykrywać Prawy Option podczas pracy w innych aplikacjach."
        case .reconnect: return "Dostępność jest włączona. Sprawdź skrót, aby kontynuować."
        case .ready: return "Wszystkie uprawnienia są włączone."
        case .camera:
            switch camera {
            case .notDetermined: return "Kliknij Zezwól, gdy macOS poprosi o dostęp do kamery."
            case .restricted: return "Dostęp do kamery jest ograniczony na tym Macu. Skontaktuj się z administratorem."
            default: return "W Prywatność i ochrona → Aparat włącz aplikację Speechless."
            }
        }
    }
}

extension SetupAccess.Step {
    var settingsURL: URL? {
        let pane: String
        switch self {
        case .accessibility: pane = "Privacy_Accessibility"
        case .inputMonitoring: pane = "Privacy_ListenEvent"
        case .camera: pane = "Privacy_Camera"
        case .reconnect, .ready: return nil
        }
        return URL(string: "x-apple.systempreferences:com.apple.preference.security?" + pane)
    }
}

struct SetupAccessView: View {
    let access: SetupAccess
    let showRecovery: Bool
    let recheck: () -> Void
    let enable: () -> Void
    private let app = Bundle.main.bundleURL
    private var name: String { app.pathExtension == "app" ? app.lastPathComponent : "Speechless.app" }

    var body: some View {
        VStack(spacing: 0) {
            Wordmark()
            Spacer()
            if let pane = access.pane {
                guidance(for: pane)
            } else {
                remainingAccess
            }
        }
    }

    private func guidance(for pane: String) -> some View {
        Group {
            Text("Zezwól na: \(pane).")
                .font(.system(size: 36, weight: .semibold)).tracking(-1)
                .accessibilityAddTraits(.isHeader)
            Text(access.instruction)
                .font(.system(size: 15)).foregroundStyle(Color(white: 0.76))
                .multilineTextAlignment(.center).frame(width: 535).padding(.top, 10)
            // This is an illustration of the next action in System Settings.
            // Clicking anywhere on it opens the same pane as the primary button.
            Button(action: enable) {
                VStack(alignment: .leading, spacing: 0) {
                    HStack(spacing: 9) {
                        Image(systemName: "gearshape.fill").font(.system(size: 15))
                        if #available(macOS 27.0, *), access.step == .accessibility {
                            Text(pane)
                            Image(systemName: "chevron.right").font(.system(size: 10, weight: .semibold))
                            Text("Device Control and Data Access").foregroundStyle(.white)
                        } else {
                            Text("Privacy & Security")
                            Image(systemName: "chevron.right").font(.system(size: 10, weight: .semibold))
                            Text(pane).foregroundStyle(.white)
                        }
                    }
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(Color(white: 0.75)).frame(height: 46)
                    Divider()
                    HStack(spacing: 11) {
                        Image(nsImage: NSApp.applicationIconImage)
                            .resizable().scaledToFit().frame(width: 35, height: 35)
                        Text(name).lineLimit(1).truncationMode(.middle)
                            .font(.system(size: 15, weight: .medium))
                        Spacer()
                        Text("Turn on").font(.system(size: 13, weight: .medium))
                        Image(systemName: "arrow.right").font(.system(size: 13, weight: .semibold))
                        Capsule().fill(.white)
                            .frame(width: 38, height: 22)
                            .overlay(alignment: .trailing) {
                                Circle().fill(Color(white: 0.15)).frame(width: 18, height: 18)
                                    .padding(.trailing, 2)
                            }
                    }.frame(height: 68)
                }
                .padding(.horizontal, 20).frame(width: 445)
                .background(.white.opacity(0.055), in: RoundedRectangle(cornerRadius: 16))
                .overlay(RoundedRectangle(cornerRadius: 16).strokeBorder(.white.opacity(0.11)))
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Open \(pane) Settings. Turn on the switch next to \(name).")
            .padding(.top, 24)
            settingsActions.padding(.top, 26)
            Spacer()
            Group {
                if showRecovery {
                    Text("Access is still off. If the switch is already on, remove Speechless with **−**, then add this copy with **+** and turn it on.")
                } else {
                    Text("If Speechless isn’t listed, click **+** in Settings to add it.")
                }
            }
            .multilineTextAlignment(.center).frame(width: 520)
            .font(.system(size: 13)).foregroundStyle(Color(white: 0.76))
            Button {
                NSWorkspace.shared.activateFileViewerSelecting([app])
            } label: {
                HStack(spacing: 5) {
                    Text("Show \(name) in Finder").lineLimit(1).truncationMode(.middle)
                    Image(systemName: "arrow.up.right").font(.system(size: 10, weight: .semibold))
                }.font(.system(size: 13, weight: .medium))
            }
            .buttonStyle(.plain).help(app.path)
            .padding(.top, 8).padding(.bottom, 35)
        }
    }

    private var settingsActions: some View {
        HStack(spacing: 20) {
            Button(access.action, action: enable)
                .buttonStyle(.plain).font(.system(size: 14, weight: .medium))
                .padding(.horizontal, 8)
            Button("Dalej", action: recheck)
                .buttonStyle(SetupAction()).keyboardShortcut(.defaultAction)
        }
    }

    private var remainingAccess: some View {
        Group {
            Text(access.step == .camera ? "Dostęp do kamery." : "Prawy Option.")
                .font(.system(size: 36, weight: .semibold)).tracking(-1)
                .accessibilityAddTraits(.isHeader)
            Text("Twój Mac czyta z ruchu warg lokalnie. Mikrofon pozostaje wyłączony.")
                .font(.system(size: 15)).foregroundStyle(Color(white: 0.76))
                .padding(.top, 9).padding(.bottom, 31)
            VStack(spacing: 0) {
                Divider()
                accessRow("Accessibility", symbol: "option", granted: !access.needsAccessibility,
                          detail: "Detects Right Option and pastes into your active text field.")
                Divider()
                accessRow("Camera", symbol: "camera", granted: access.camera == .authorized,
                          detail: "Starts when you press Right Option to dictate.")
                Divider()
            }.frame(width: 530)
            Spacer()
            Text(showRecovery && access.opensSettings
                 ? "Camera access is still off. Turn on Speechless in Camera settings, then click Next."
                 : access.instruction).font(.system(size: 14))
                .foregroundStyle(Color(white: 0.79)).multilineTextAlignment(.center)
                .lineSpacing(2).frame(width: 450, height: 44)
            Group {
                if access.opensSettings {
                    settingsActions
                } else {
                    Button(access.action, action: enable)
                        .buttonStyle(SetupAction()).keyboardShortcut(.defaultAction)
                }
            }.padding(.top, 15).padding(.bottom, 42)
        }
    }

    private func accessRow(_ name: String, symbol: String, granted: Bool, detail: String) -> some View {
        HStack(spacing: 17) {
            Image(systemName: symbol)
                .font(.system(size: 19, weight: .medium))
                .frame(width: 40, height: 38)
                .background(.white.opacity(0.08), in: RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(.white.opacity(0.13)))
            VStack(alignment: .leading, spacing: 4) {
                Text(name).font(.system(size: 16, weight: .medium))
                Text(detail).font(.system(size: 14)).foregroundStyle(Color(white: 0.72))
            }
            Spacer()
            Image(systemName: granted ? "checkmark.circle.fill" : "circle")
                .font(.system(size: 19)).foregroundStyle(.white.opacity(granted ? 0.95 : 0.34))
        }
        .frame(height: 84)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(name), \(granted ? "allowed" : "not enabled"). \(detail)")
    }
}
