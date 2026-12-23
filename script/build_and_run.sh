#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
name=Speechless
bundle="$PWD/dist/$name.app"
mode="${1:-run}"
exe=SpeechlessHUD
flare_assets="${SPEECHLESS_FLARE_DIR:-$PWD/.build/flare-large-pl}"
if [[ ! -f "$flare_assets/manifest.json" ]]; then
  echo "Prepare FLARE first. See the developer build instructions in README.md." >&2
  exit 1
fi
python3 -B script/convert_flare.py --verify --out "$flare_assets"
if [[ "$mode" == --package || "$mode" == --release-layout ]]; then
  bundle="${2:?Provide a staging directory}/$name.app"
  [[ ! -e "$bundle" ]] || { echo "Staging bundle already exists" >&2; exit 1; }
else
  # Stop only an earlier build launched from this checkout.
  while read -r pid; do
    [[ -z "$pid" ]] || kill "$pid" 2>/dev/null || true
  done < <(ps -axo pid=,comm= | awk -v app="$bundle/Contents/MacOS/$exe" 'index($0, app) && substr($0, index($0,app)) == app {print $1}')
fi
swift build -c release -Xswiftc -file-prefix-map -Xswiftc "$PWD=." -Xswiftc -debug-prefix-map -Xswiftc "$PWD=."
binary="$(swift build -c release --show-bin-path)/$name"
mkdir -p "$bundle/Contents/MacOS" "$bundle/Contents/Resources/Engine" .build/Speechless.iconset
cp "$binary" "$bundle/Contents/MacOS/$exe"
if [[ "$mode" == --release-layout ]]; then
  /usr/bin/strip -S "$bundle/Contents/MacOS/$exe"
fi
cp -R Engine/. "$bundle/Contents/Resources/Engine/"
mkdir -p "$bundle/Contents/Resources/FLARE"
for asset in LICENSE manifest.json decoder.safetensors encoder.safetensors landmarks.task; do
  cp "$flare_assets/$asset" "$bundle/Contents/Resources/FLARE/$asset"
done
for opt in dict.wrd.txt polish.model polish.onnx english.model english.onnx flare.sha256; do
  if [[ -f "$flare_assets/$opt" ]]; then
    cp "$flare_assets/$opt" "$bundle/Contents/Resources/FLARE/$opt"
  fi
done
python3 -B script/convert_flare.py --verify --out "$bundle/Contents/Resources/FLARE"
find "$bundle/Contents/Resources/Engine" -type f \( -name '*.pyc' -o -name .DS_Store \) -delete
if [[ ! -f .build/Speechless.icns || script/Icon.swift -nt .build/Speechless.icns ]]; then
  swift script/Icon.swift .build/Speechless.iconset
  iconutil -c icns .build/Speechless.iconset -o .build/Speechless.icns
fi
cp .build/Speechless.icns "$bundle/Contents/Resources/"
cp Resources/Practice.plist "$bundle/Contents/Resources/"
cat > "$bundle/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>SpeechlessHUD</string>
<key>LSUIElement</key><true/>
<key>CFBundleName</key><string>Speechless</string>
<key>CFBundleDisplayName</key><string>Speechless</string>
<key>CFBundleIdentifier</key><string>dev.ajt.speechless.overlay</string>
<key>CFBundleIconFile</key><string>Speechless</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>0.13.2</string>
<key>SpeechlessDisplayVersion</key><string>0.13.2-research-preview</string>
<key>CFBundleVersion</key><string>24</string>
<key>CFBundleDevelopmentRegion</key><string>pl</string>
<key>LSApplicationCategoryType</key><string>public.app-category.productivity</string>
<key>LSMultipleInstancesProhibited</key><true/>
<key>LSMinimumSystemVersion</key><string>14.0</string>
<key>NSPrincipalClass</key><string>NSApplication</string>
<key>NSHighResolutionCapable</key><true/>
<key>NSCameraUseContinuityCameraDeviceType</key><true/>
<key>NSCameraUsageDescription</key><string>Speechless reads your lips on this Mac. Playground and dictation aren’t saved. Completing Practice sends six silent mouth clips to help train Speechless.</string>
</dict></plist>
PLIST
if [[ "$mode" == --release-layout ]]; then
  plutil -insert SpeechlessEmbeddedRuntime -bool true "$bundle/Contents/Info.plist"
  exit 0
fi
xattr -cr "$bundle"
codesign --force --timestamp=none --entitlements Resources/Speechless.entitlements --sign "${SPEECHLESS_SIGN_IDENTITY:-Apple Development}" "$bundle"
python3 -B script/verify_camera.py "$bundle"
case "$mode" in
  --package) codesign --verify --strict "$bundle" ;;
  run) /usr/bin/open -n "$bundle" ;;
  --debug) lldb -- "$bundle/Contents/MacOS/$exe" ;;
  --logs) /usr/bin/open -n "$bundle"; /usr/bin/log stream --info --predicate 'process == "SpeechlessHUD"' ;;
  --telemetry) /usr/bin/open -n "$bundle"; /usr/bin/log stream --info --predicate 'subsystem == "dev.ajt.speechless.overlay"' ;;
  --verify) /usr/bin/open -n "$bundle"; sleep 2; pgrep -x "$exe" ;;
  --replay) /usr/bin/open -n "$bundle" --args --replay "$2" --check "$3" ;;
  *) exit 2 ;;
esac
