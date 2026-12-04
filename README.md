# incodes_filter

Real-time camera filter engine for live streaming with **Agora**, **ZEGO** and **LiveKit** on **Android** and **iOS**.

The filter edits camera frames **in place, before the encoder**. Whatever your RTC SDK publishes is already filtered, so viewers see the effects without doing anything on their side.

**Features**
- **LUT color filters:** 58 bundled looks (Fresh, Cinema, Teal & Orange, Noir B&W, ...) with intensity
- **One-tap looks (12 presets):** filter + skin + retouch + makeup in one push
- **Beauty / skin:** smoothing, whitening, clarity, teeth whitening, eye and under-eye brightening, skin-tone presets
- **Makeup:** lipstick, eyeshadow, blush, eyeliner, brows, contour, highlight, eye color, and 6 ready-made looks
- **Accessories:** glasses, sunglasses, crown, cat ears, bunny ears, flower crown, party hat, mustache, halo (some drawn as 3D models)
- **Background:** blur and dim, plus a glow / grain / vignette finish
- **Pose tracking:** 33 body landmarks (optional)
- **Ready-made bottom sheet:** a themable, localizable filter picker (`LiveFilterBottomSheet`) with live sliders, so you do not have to build the UI

<!-- Screenshot / GIF: add example/screenshots/demo.gif here -->

---

## 1. Platform and SDK support

|  | Agora | ZEGO | LiveKit |
|---|---|---|---|
| **Android** | ✅ | ✅ | ✅ |
| **iOS** | ✅ | ✅ | ✅ |

| Requirement | Version |
|---|---|
| Flutter | 3.47+ (Dart 3.12+) |
| Android | minSdk 24, compileSdk 36 |
| iOS | 16.0 |
| flutter_webrtc | **1.6.0** (pinned) |
| WebRTC-SDK (iOS) / io.github.webrtc-sdk:android | **144.7559.09** |
| zego_express_engine | **3.24.1** (pinned) |
| Tested with | agora_rtc_engine 6.5.3, livekit_client 2.11.0 |

The package itself depends only on flutter_webrtc and zego_express_engine. It does **not** depend on agora_rtc_engine or livekit_client; your app adds the SDK it uses.

> **Keep WebRTC versions together.** flutter_webrtc, livekit_client and WebRTC-SDK must match. Bump them together, never one alone.

## 2. How it works

```
                 ┌──────────────────────────────────────────────┐
 camera ──────▶  │ flutter_webrtc camera track                  │
                 │   └─ native effects processor (in place)     │  ◀── LiveFilterService (Dart):
                 │        LUT · beauty · makeup · 3D · blur     │      config, presets, attach/detach
                 └──────────────┬───────────────────────────────┘
                                │ filtered frames
          ┌─────────────────────┼──────────────────────────┐
          ▼                     ▼                          ▼
   LiveKit publishes      ZEGO: native sink →        Agora: frames to Dart →
   this same track        custom video capture       pushVideoFrame (external source)
          │                     │                          │
          └──────────▶  viewers receive the filtered stream  ◀──────────┘
```

- **LiveKit** publishes a flutter_webrtc track itself. The app tells the service which track that is.
- **ZEGO / Agora** capture the camera inside their own engine, where the filter can't reach it. So `LiveFilterCameraBridge` opens the camera with flutter_webrtc and forwards the filtered frames: straight to ZEGO custom capture (native), or to Dart for Agora `pushVideoFrame`.

## 3. Installation

Git dependency (recommended):

```yaml
dependencies:
  incodes_filter:
    git:
      url: <your-git-url>/incodes_filter.git
      ref: v1.0.0
```

Local path (while developing the package next to your app):

```yaml
dependencies:
  incodes_filter:
    path: ../incodes_filter
```

The plugin registers itself on Android and iOS. **Don't** add any code to `MainActivity` or `AppDelegate`.

## 4. Android setup

`android/app/build.gradle`:

```groovy
android {
    defaultConfig {
        minSdk = 24
    }
    packaging {
        jniLibs {
            // MediaPipe (this package) and WebRTC (flutter_webrtc) both bundle libc++_shared.so
            pickFirsts += ['**/libc++_shared.so']
        }
    }
}
```

`android/app/src/main/AndroidManifest.xml`:

```xml
<uses-permission android:name="android.permission.CAMERA" />
<uses-permission android:name="android.permission.RECORD_AUDIO" />
<uses-permission android:name="android.permission.INTERNET" />
```

- **Proguard / R8:** no keep rules are needed while `minifyEnabled` is false. If you turn minify on, keep `com.incodes.tingle_live_filter.**`, `com.google.mediapipe.**` and `org.tensorflow.lite.**`.
- **Model files:** `.tflite` models must stay uncompressed in the APK. Android's build tools never compress `.tflite`, so there is nothing to do.

## 5. iOS setup

`ios/Podfile`:

```ruby
platform :ios, '16.0'

target 'Runner' do
  use_frameworks!
  use_modular_headers!
  flutter_install_all_ios_pods File.dirname(File.realpath(__FILE__))
end

post_install do |installer|
  installer.pods_project.targets.each do |target|
    flutter_additional_ios_build_settings(target)
    target.build_configurations.each do |config|
      config.build_settings['IPHONEOS_DEPLOYMENT_TARGET'] = '16.0'
    end
  end
end
```

`ios/Runner/Info.plist`:

```xml
<key>NSCameraUsageDescription</key>
<string>The camera is used for live video.</string>
<key>NSMicrophoneUsageDescription</key>
<string>The microphone is used for live audio.</string>
```

Then run `cd ios && pod install`.

## 6. Quick start

```dart
import 'package:incodes_filter/incodes_filter.dart';

// Once, at startup: route the package's logs to your logger (optional).
TingleLiveFilter.setLogger((message) => debugPrint(message));

final filter = LiveFilterService.instance;

// Which SDK publishes the camera (LiveKit shown; see the guides below for ZEGO / Agora).
filter.setProvider(LiveFilterProvider.liveKit, trackGetter: () => cameraTrack?.mediaStreamTrack);
await filter.onSyncTrack();                       // attach to the published track

await filter.setFilter('fresh', intensity: 0.8);  // a LUT filter
await filter.update((s) => s.copyWith(smoothing: 0.6, backgroundBlur: 0.5));
await filter.applyPreset(VideoEffectsPresets.byKey('fresh'));

await filter.onDispose();                         // live ended: release + reset
```

## 7. Integration guides

Full, compiling versions of these snippets are in [`example/lib/integrations/`](example/lib/integrations/).

### LiveKit: [`livekit_integration.dart`](example/lib/integrations/livekit_integration.dart)

```dart
filter.setProvider(LiveFilterProvider.liveKit, trackGetter: () => cameraTrack?.mediaStreamTrack);

cameraTrack = await LocalVideoTrack.createCameraTrack();
await room.localParticipant?.publishVideoTrack(cameraTrack!);
await filter.onSyncTrack();

// Switching camera restarts the track (a new MediaStreamTrack): sync again.
await cameraTrack!.setCameraPosition(CameraPosition.back);
await filter.onSyncTrack();

// Track unpublished / co-host left: filter.onDetach().  Live ended: filter.onDispose().
```

### ZEGO: [`zego_integration.dart`](example/lib/integrations/zego_integration.dart)

```dart
await ZegoExpressEngine.instance.enableCustomVideoCapture(true,
    config: ZegoCustomVideoCaptureConfig(Platform.isIOS ? ZegoVideoBufferType.CVPixelBuffer : ZegoVideoBufferType.RawData));

filter.setProvider(LiveFilterProvider.zego);
final ok = await LiveFilterCameraBridge.instance.start(target: 'zego');
if (!ok) await ZegoExpressEngine.instance.enableCustomVideoCapture(false); // fall back to ZEGO's camera

await ZegoExpressEngine.instance.startPreview(canvas: ZegoCanvas.view(viewId));
await ZegoExpressEngine.instance.startPublishingStream(streamId);

// Camera off:  LiveFilterCameraBridge.instance.setPaused(true)
// Switch:      LiveFilterCameraBridge.instance.switchCamera()
// End:         bridge.stop(); filter.onDispose(); enableCustomVideoCapture(false)
```

With custom capture, ZEGO doesn't mirror the preview by itself. Set `setVideoMirrorMode(OnlyPreviewMirror)` for the front camera.

### Agora: [`agora_integration.dart`](example/lib/integrations/agora_integration.dart)

```dart
await engine.getMediaEngine().setExternalVideoSource(
    enabled: true, useTexture: false, sourceType: ExternalVideoSourceType.videoFrame);

filter.setProvider(LiveFilterProvider.agora);
final bridge = LiveFilterCameraBridge.instance;
await bridge.start(target: 'agora', maxWidth: 960, maxFps: 30);

bridge.frames.listen((event) async {
  try {
    await engine.getMediaEngine().pushVideoFrame(frame: ExternalVideoFrame(
      type: VideoBufferType.videoBufferRawData, format: VideoPixelFormat.videoPixelI420,
      buffer: event['data'], stride: event['width'], height: event['height'],
      rotation: event['rotation'], timestamp: event['timestamp']));
  } finally {
    bridge.onFrameConsumed(); // ALWAYS: native sends the next frame only after this
  }
});

await engine.joinChannel(token: token, channelId: channel, uid: uid,
    options: const ChannelMediaOptions(publishCameraTrack: false, publishCustomVideoTrack: true));
await engine.startPreview(sourceType: VideoSourceType.videoSourceCustom);
```

## 8. API reference

Everything is exported from `package:incodes_filter/incodes_filter.dart`.

### `TingleLiveFilter`
| Member | Description |
|---|---|
| `setLogger(LiveFilterLogCallback?)` | Send log lines to your logger. Default: `debugPrint` in debug builds, silent in release. |

### `LiveFilterService.instance`
| Member | Description |
|---|---|
| `setProvider(provider, {trackGetter})` | Select the RTC SDK. `trackGetter` is required for LiveKit. |
| `onSyncTrack()` | Attach to the currently published track. Call after every publish / camera restart. |
| `onDetach()` | The track is going away. Effects are kept and re-applied on the next sync. |
| `onDispose()` | Live ended: release the native session and reset the effects. |
| `config` | The current `EffectsState`. Survives camera restarts. |
| `update((s) => s.copyWith(...))` | Change any effect. Rapid calls are coalesced. |
| `setFilter(key, {intensity})` / `setIntensity(v)` | LUT filter shortcuts. |
| `applyPreset(FilterPreset?)` | One-tap full look (null clears it). Sets `selectedPresetKey`. |
| `applyMakeupLook(MakeupLook?)` | Makeup look (null clears all makeup). |
| `reset()` | Remove every effect. |
| `hasEffects` / `isAvailable` / `isReady` | Any effect on? / provider supported? / native pipeline running? |
| `processor` | The attached `VideoEffectsProcessor` (read-only use: stats, face tracking). |
| `adapter` / `provider` | The active provider, its name and its unsupported reason. |

### `LiveFilterCameraBridge.instance` (ZEGO / Agora)
| Member | Description |
|---|---|
| `start({target, maxWidth = 960, maxFps = 30})` | Open the camera, attach the filter, forward frames to `'zego'` or `'agora'`. Returns false on failure. |
| `frames` | Agora only: `{data: Uint8List (I420), width, height, rotation, timestamp}` per frame. |
| `onFrameConsumed()` | Agora only: call after each pushed (or dropped) frame. |
| `setPaused(bool)` | Camera off / on without closing it. |
| `switchCamera()` / `isFrontCamera` | Switch front / back. |
| `stop()` / `isActive` / `track` | Close the camera and the sink. |

### `LiveFilterProvider`
`agora`, `zego`, `liveKit`.

### `EffectsState`
Immutable effect configuration; change it with `copyWith`. Intensities are `0..1` (`clarity` and `skinToneShift` are `-1..1`). A non-null color hex (for example `lipstick: '#B11226'`) turns that makeup on. Main groups:
- **Color:** `filterKey`, `filterIntensity`, `glow`, `grain`, `vignette`
- **Skin:** `smoothing`, `textureDetail`, `whitening`, `clarity`, `skinColor`, `skinColorIntensity`, `skinToneShift`
- **Retouch:** `teethWhitening`, `eyeBrightening`, `underEyeBrightening`
- **Makeup:** `lipstick`, `eyeshadow`, `blush`, `eyeliner`, `brows`, `eyeColor` (each with an `*Opacity`), `lipFinish`, `lipStyle`, `eyelinerStyle`, `contour`, `highlight`
- **Accessories:** `glasses`, `crown`, `catEars`, `sunglasses`, `flowerCrown`, `partyHat`, `bunnyEars`, `mustache`, `halo`
- **Background:** `backgroundBlur`, `backgroundDim`, `backgroundImagePath`, `noPersonPolicy`
- **Other:** `poseTracking`, `segmentationSkin`

### Catalogs
| Class | Contents |
|---|---|
| `VideoEffectsFilters` | `all` (LUT filters), `previewFor(key)`, `skinPreviewFor(key)`, `assetFor(key)` |
| `VideoEffectsPresets` | `all` (full looks), `byKey`, `previewAsset(key)`, `applyTo(state, preset)` |
| `VideoEffectsSkinTones` | `all`, `byKey` |
| `VideoEffectsMakeup` | `lipstick`, `eyeshadow`, `blush`, `eyeColor` shades, `looks`, `applyLook(state, look)` |
| `VideoEffectsAccessories` | `all`, `isEnabled(state, key)`, `setEnabled(state, key, on)` |
| `LiveFilterAssets` | `root`, `path(relative)` |

### Filter sheet (see section 9)
| Class | Description |
|---|---|
| `LiveFilterBottomSheet` | `show(context, {theme, strings, showAccessories})`, `isOpen` |
| `LiveFilterTheme` | Colors, radius and fonts of the sheet |
| `LiveFilterStrings` | Every text of the sheet (English defaults) |
| `LiveFilterSheetController` | `ChangeNotifier` behind the sheet: `config`, `onChange…` actions, `onReset()`, `listenable(id)` |
| `LiveFilterModel` | One LUT filter item: `key`, `label`, `preview`, `all` |

### `VideoEffectsProcessor` (advanced)
`LiveFilterService` creates and owns one per attached track. Read it from `LiveFilterService.instance.processor`:
`isSupported`, `faceTracked`, `landmarkAgeMs`, `degradeLevel`, `budgetExceeded`, `deviceTier`, `perfStats({reset})`, `poseLandmarks()`.

## 9. Filter bottom sheet (ready-made UI)

You can build your own UI with the API above, or open the ready-made sheet. It has the tabs **Presets, Filters, Retouch, Skin tone, Makeup and Effects** (and **Accessories**, which is hidden by default), sliders that follow your finger, and a **Reset** button. The barrier is transparent, so the host keeps seeing the live preview while choosing. Every change goes straight to `LiveFilterService`.

```dart
await LiveFilterBottomSheet.show(context);   // Tingle look, English
```

Match it to your app with a theme and your own (localized) texts:

```dart
await LiveFilterBottomSheet.show(
  context,
  theme: const LiveFilterTheme(
    sheetColor: Color(0xFF000000),
    accentColor: Color(0xFF9848FF),
    accentGradient: LinearGradient(colors: [Color(0xFF9E53FF), Color(0xFF6A3CCF)]),
    fontFamilyMedium: 'MyFont-Medium',
  ),
  strings: LiveFilterStrings(
    presets: 'Presets'.tr,      // any localization system
    filters: 'Filters'.tr,
    reset: 'Reset'.tr,
    // ... every field has an English default
  ),
  showAccessories: false,        // default; true adds the Accessories tab
);
```

| Item | Description |
|---|---|
| `LiveFilterBottomSheet.show(context, {theme, strings, showAccessories})` | Opens the sheet and completes when it closes. Does nothing if it is already open, or if the current SDK cannot use the filter (`LiveFilterService.instance.isAvailable` is false). |
| `LiveFilterBottomSheet.isOpen` | True while the sheet is on screen. |
| `LiveFilterTheme` | `sheetColor`, `onSheetColor` (text, icons and the faint chips; lighter shades are made from it), `accentColor`, `accentGradient`, `sheetRadius`, and one font family per weight: `fontFamilyRegular` / `Medium` / `SemiBold` / `Bold`. All optional. |
| `LiveFilterStrings` | 30 `String` fields (tab titles, slider names, `reset`, `none`, `starting`, `needFace` ...), each with an English default. |
| `showAccessories` | **false by default.** Set true to add the Accessories tab. |

Notes:
- The sheet reads the theme and strings **when it opens**. Pass the current language each time you call `show`.
- Names that come from the package catalog (filter, preset, makeup look and skin tone names) are English and are not part of `LiveFilterStrings`.
- The sheet is plain Flutter (no GetX, no other state package). Its state class, `LiveFilterSheetController` (a `ChangeNotifier`), and `LiveFilterModel` are exported too, if you want to build a tab of your own.
- Presets and the selected preset survive closing and reopening the sheet (they live in `LiveFilterService`).

## 10. Using the bundled assets in your UI

All asset getters return **full asset keys** (`packages/incodes_filter/assets/filter_engine/...`), so you can use them directly:

```dart
Image.asset(VideoEffectsFilters.previewFor('fresh'));       // filter thumbnail
Image.asset(VideoEffectsPresets.previewAsset('fresh'));     // look thumbnail
Image.asset(VideoEffectsMakeup.looks.first.preview);        // makeup look
Image.asset(VideoEffectsAccessories.all.first.asset);       // accessory PNG
Image.asset(LiveFilterAssets.path('previews/none.jpg'));    // any bundled file
```

If you build a path yourself, relative to the package, use `AssetImage('assets/filter_engine/...', package: 'incodes_filter')`.

## 11. Performance tips

- **Prewarm is automatic.** About 2 s after attach, the service loads the face model and makeup shaders while nothing is selected. If you can, don't open the effects UI in the first seconds of a live.
- **Capture size.** For Agora, frames are downscaled to `maxWidth` (default 960) before they reach Dart, and the camera is captured at that size too. Use a lower value (e.g. 720) on weak devices.
- **Agora frame rate.** `maxFps` (default 30) caps the frames sent to Dart. Native sends one frame at a time, so a slow isolate drops frames instead of building a queue.
- **Watch the budget.** `processor.degradeLevel` (0..4) rises when the device can't keep up, and the pipeline sheds the most expensive effects first. `processor.deviceTier` tells you the device class.
- **Only active effects cost time.** With no effects on, the native pipeline is bypassed.

## 12. Troubleshooting / FAQ

| Problem | Check |
|---|---|
| **Black preview** (ZEGO / Agora) | Did `LiveFilterCameraBridge.start` return false? Fall back to the SDK camera as the guides do. Is the camera permission granted? |
| **Viewers don't see the filter** | LiveKit: `onSyncTrack()` after every publish and camera switch. ZEGO: enable custom capture *before* `start`. Agora: publish with `publishCustomVideoTrack: true` and call `onFrameConsumed()`. |
| **Face effects do nothing** | `processor.faceTracked` is false: no face in the frame, or it is too dark. |
| **Duplicate class / version conflict** | flutter_webrtc must resolve to 1.6.0 and WebRTC-SDK to 144.7559.09. Check `pubspec.lock` / `Podfile.lock`. |
| **Filter works only sometimes (Android)** | Don't also register an old copy of the engine in `MainActivity`. This plugin registers itself and finds flutter_webrtc in its own engine. |
| **`2 files found with path lib/.../libc++_shared.so`** | Add the `pickFirsts` rule from Android setup. |
| **iOS pod errors** | Check `platform :ios, '16.0'`, `use_frameworks!` and `use_modular_headers!`, then run `pod repo update && pod install`. |
| **Asset not found** | Use the keys from the catalogs; they already include `packages/incodes_filter/`. |
| **Accessories tab is missing from the sheet** | It is hidden by default. Pass `showAccessories: true` to `LiveFilterBottomSheet.show`. |
| **Sheet texts are in English** | Pass your own `LiveFilterStrings` to `show`. Catalog names (filters, presets, looks) stay English. |

## 13. Versioning and updating

Releases are git tags (`v1.0.0`, `v1.1.0`, `v1.1.1`, ...). To update, change `ref:` in your pubspec and run `flutter pub get` (and `pod install` on iOS). See [CHANGELOG.md](CHANGELOG.md).

## 14. Example app

[`example/`](example/) has a camera filter demo that runs with no RTC keys (its Effects button opens `LiveFilterBottomSheet`; the Translate button shows a custom theme and Spanish texts), plus the three integration files. See [example/README.md](example/README.md).

## 15. License

Proprietary, see [LICENSE](LICENSE).

The filter engine contains code adapted from **utd_video_effects_kit**, under the MIT license. See [LICENSE_utd_video_effects_kit_MIT.txt](LICENSE_utd_video_effects_kit_MIT.txt).

## 16. Offline license (watermark)

Without a valid license for the running app the filters still work, but every processed frame (preview and published stream) shows a scrolling amber news-style banner at 20% of the height ("Your Live Filter License Is Not Activated – Contact +91 9909515320 to Get Started!", right to left, endless) and INCODESBEAUTY scrolling left to right at 65%. It is drawn into the frame itself, so the viewers of the stream see it. It disappears as soon as a valid license is loaded, and comes back if the license expires during the live. The check is offline and runs in native code (`LicenseVerifier.kt`, `LicenseVerifier.swift`); Dart only passes the text and shows the answer.

```dart
final status = await IncodesBeauty.init(licenseKey: '<license string>'); // once, at startup
// valid | invalid | mismatch (other app) | expired | missing
```

Without `licenseKey` the native side looks for the app asset `assets/incodes_license.lic` (declare it in the app's `flutter: assets:`).

Format: `incodesbeauty.<base64url payload>.<base64url signature>`. The payload holds `issuer`, `appId` (Android package name or iOS bundle id), `issuedAt` an optional `expiry` (valid through that day, UTC) and an optional `expiresAt` (exact expiry, epoch seconds; the earlier of the two wins). The signature is ECDSA P-256 / SHA-256; only the public key is inside the package.

Issuing licenses (developer machine only):

```
dart run tool/license_tool.dart keygen --out <folder outside any repo>      # once
dart run tool/license_tool.dart sign --key <private key> --app-id com.client.app [--expiry 2027-12-31] [--expires-in 3m]
dart run tool/license_tool.dart verify --public-key <base64> --license <text or file> --app-id com.client.app
```

- Keep the private key out of git and back it up. Losing it means a new key pair, a new public key in both verifiers and new licenses for every client. Anyone who has it can issue licenses.
- Android and iOS have different app ids if the bundle id differs from the package name: issue one license per id (`init` takes the one for the current platform).
- An app with no effect switched on shows the untouched camera, without watermark.
- Tests: `flutter test` (signing and Dart bridge) and `cd example/android && ./gradlew :incodes_filter:testDebugUnitTest` (native verifier).
- Limit: this stops casual reuse. Someone who patches the compiled app or rebuilds the package from source can remove any offline check.
