# Changelog

## 1.0.0 (unreleased)

First version, moved out of the tingle_main app (task T-002).

- Live filter engine for Android and iOS: LUT filters, one-tap looks, beauty / skin, makeup, 3D and PNG accessories, background blur / dim, pose tracking.
- Works with Agora, ZEGO and LiveKit: `LiveFilterService.setProvider(...)` + `LiveFilterCameraBridge` for SDKs that capture the camera themselves.
- `TingleLiveFilterPlugin` registers itself on both platforms (no `MainActivity` / `AppDelegate` code). On Android it finds flutter_webrtc in its own engine, so plugin order does not matter.
- `TingleLiveFilter.setLogger(...)` for the package's log lines.
- All assets (43 MB) bundled; keys through `kFilterAssetRoot` / `LiveFilterAssets`.
- New helpers: `LiveFilterService.applyPreset`, `applyMakeupLook`, `processor`; `VideoEffectsPresets.applyTo`, `VideoEffectsMakeup.applyLook`, `VideoEffectsAccessories.isEnabled` / `setEnabled`, `VideoEffectsPresets.previewAsset`.
- Pinned: flutter_webrtc 1.6.0, zego_express_engine 3.24.1, WebRTC-SDK 144.7559.09.
- Example app (camera filter demo + Agora / ZEGO / LiveKit integration code) and README.
