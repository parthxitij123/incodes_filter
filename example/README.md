# tingle_live_filter example

Shows how to use `tingle_live_filter`. Plain Flutter (`setState`), no state-management package.

## Run it

```bash
cd example
flutter pub get
cd ios && pod install && cd ..   # iOS only, on a Mac
flutter run                      # on a real phone: the camera does not work on emulators
```

Android needs minSdk 24 and iOS needs 16.0. Both are already set up here.

## What's inside

| File | What it shows |
|---|---|
| `lib/main.dart` | Home screen with the demo list; `TingleLiveFilter.setLogger` |
| `lib/screens/camera_filter_screen.dart` | **Camera filter demo.** Opens the camera with flutter_webrtc and attaches the filter (`setProvider` + `onSyncTrack`); switch camera, reset, face-tracking hint. Needs no RTC SDK and no keys.  The Effects button opens `LiveFilterBottomSheet.show(...)` from the package (presets, filters, retouch, skin tone, makeup, accessories, effects). The Translate button passes a custom `LiveFilterTheme` and Spanish `LiveFilterStrings`, to show how to match your app. |
| `lib/screens/perf_overlay.dart` | FPS, processing time, device tier and degrade level from `LiveFilterService.instance.processor` |
| `lib/integrations/livekit_integration.dart` | LiveKit: publish a camera track → `setProvider(liveKit, trackGetter)` → `onSyncTrack` (and again after a camera switch) |
| `lib/integrations/zego_integration.dart` | ZEGO: `enableCustomVideoCapture` → `LiveFilterCameraBridge.start(target: 'zego')` → preview / publish |
| `lib/integrations/agora_integration.dart` | Agora: `setExternalVideoSource` → `bridge.start(target: 'agora')` → `frames` → `pushVideoFrame` → `onFrameConsumed` |

The integration files compile, but they need your own credentials (search for `<YOUR_`). They are reference code to copy, not screens in this app.

## Permissions already set up

- Android `AndroidManifest.xml`: `CAMERA`, `RECORD_AUDIO`, `INTERNET`, `ACCESS_NETWORK_STATE`, `MODIFY_AUDIO_SETTINGS`, `BLUETOOTH_CONNECT`, plus `pickFirsts libc++_shared.so` in `app/build.gradle.kts`
- iOS `Info.plist`: `NSCameraUsageDescription`, `NSMicrophoneUsageDescription`; `Podfile`: iOS 16.0, `use_modular_headers!`
