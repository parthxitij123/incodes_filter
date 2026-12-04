# Changelog

## Unreleased

- Change: the unlicensed watermark is now (1) an amber news-style banner at 20% of the height whose warning icon + message scroll right to left, and (2) INCODESBEAUTY (white, no background, the old size) at 65% scrolling left to right, instead of the tiled text. Same rules as before: only frames with an effect on, never warm-up frames, per-frame license check (so mid-live expiry shows it), front-camera mirror respected. Layers are built once per frame size, only an offset moves per frame; Android GL + CPU paths and iOS. No API change.

- New: optional `expiresAt` (exact expiry, epoch seconds, UTC) in the license payload, for short test licenses. `license_tool.dart sign --expires-in 3m` (s, m, h, d). Existing licenses and the public key are unchanged; with both `expiry` and `expiresAt` the earlier wins.

- Fix: without a license the watermark flashed for a few seconds right after the camera started, with no effect selected. That was the pre-warm run: its frames are now processed but not sent (`EffectsState.warmup`), so they show neither the warm-up effects nor a watermark.
- Fix: the watermark read backwards on screen with the front camera. Apps show that camera mirrored (host preview and viewers), so the text is now written flipped into front-camera frames, and normally into back-camera frames. New `LiveFilterService.setFrontCamera` for apps that call `Helper.switchCamera` on the same track themselves.

## 1.1.0

Ready-made filter bottom sheet, moved out of the tingle_main app (task T-003). Nothing from 1.0.0 changed.

- New `LiveFilterBottomSheet.show(context, {theme, strings, showAccessories})`: tabs Presets, Filters, Retouch, Skin tone, Makeup, Effects (and Accessories, **hidden by default**), live sliders and Reset. Transparent barrier, so the preview stays visible.
- New `LiveFilterTheme` (colors, radius, one font family per weight) and `LiveFilterStrings` (30 texts with English defaults) to match your app and localize it.
- New `LiveFilterSheetController` (a `ChangeNotifier`, no GetX) and `LiveFilterModel`, exported for custom UIs. Each part of the sheet rebuilds on its own, so dragging a slider does not rebuild the whole sheet.
- `LiveFilterBottomSheet.isOpen` is true only while the sheet is mounted, so a sheet removed with its navigator cannot block the next open.
- 4 makeup icons added to the bundled assets (`assets/filter_engine/icons/`).
- Fix: switching from a short tab (Retouch) to a tall one (Filters, Skin tone) no longer shows "BOTTOM OVERFLOWED" in debug builds: every tab is laid out at its own full height and only clipped while the sheet animates. Thumbnail labels also ignore the system font scale.
- Fix: the "Filter is starting, please wait..." hint disappears as soon as the pipeline is ready (it used to be read once when the sheet opened and could stay forever). New `LiveFilterService.readyListenable`; `isReady` now reads it.
- Example app: the Effects button uses the new sheet; a Translate button shows a custom theme and Spanish texts. The example's own picker was removed.
- Tests: controller (9) and sheet (5) tests; asset-key test covers the new icons.

## 1.0.0

First version, moved out of the tingle_main app (task T-002).

- Live filter engine for Android and iOS: LUT filters, one-tap looks, beauty / skin, makeup, 3D and PNG accessories, background blur / dim, pose tracking.
- Works with Agora, ZEGO and LiveKit: `LiveFilterService.setProvider(...)` + `LiveFilterCameraBridge` for SDKs that capture the camera themselves.
- `TingleLiveFilterPlugin` registers itself on both platforms (no `MainActivity` / `AppDelegate` code). On Android it finds flutter_webrtc in its own engine, so plugin order does not matter.
- `TingleLiveFilter.setLogger(...)` for the package's log lines.
- All assets (43 MB) bundled; keys through `kFilterAssetRoot` / `LiveFilterAssets`.
- New helpers: `LiveFilterService.applyPreset`, `applyMakeupLook`, `processor`; `VideoEffectsPresets.applyTo`, `VideoEffectsMakeup.applyLook`, `VideoEffectsAccessories.isEnabled` / `setEnabled`, `VideoEffectsPresets.previewAsset`.
- Pinned: flutter_webrtc 1.6.0, zego_express_engine 3.24.1, WebRTC-SDK 144.7559.09.
- Example app (camera filter demo + Agora / ZEGO / LiveKit integration code) and README.
