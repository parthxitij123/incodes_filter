import Flutter
import UIKit
import WebRTC
import flutter_webrtc

/// Native entry point for the video-effects pipeline (iOS).
///
/// Implements the in-place frame seam: we look up the flutter_webrtc
/// `LocalVideoTrack` by id (the same id the media engine's TrackProcessor.init gives us)
/// via `FlutterWebRTCPlugin.sharedSingleton().localTracks`, and register an
/// `ExternalVideoProcessingDelegate` that color-grades each frame with a
/// 512×512 square LUT via CoreImage (`CIColorCubeWithColorSpace`). The processor
/// runs at the shared `RTCVideoSource`, so the effect shows in BOTH the local
/// preview and the encoded/published stream.
///
/// Channel contract (see VideoEffectsPlatform on the Dart side):
///  - isSupported -> Bool
///  - attach {trackId, state} -> {supported, sessionId}
///  - detach {sessionId}
///  - setEffects {sessionId, state}   (state.filterAsset = LUT asset key, or null)
public class UtdVideoEffectsPlugin: NSObject, FlutterPlugin, FlutterStreamHandler {
  private static let channelName = "tingle_filter_engine/control"
  private static let statusChannelName = "tingle_filter_engine/status"

  private let registrar: FlutterPluginRegistrar
  private var sessions: [Int: Session] = [:]
  private var nextSessionId = 1
  // Native→Dart status push (3.1): the frame-budget degrade level. The sink is
  // touched only on the main thread (set in onListen, invoked via DispatchQueue.main).
  private var statusSink: FlutterEventSink?

  private struct Session {
    let trackId: String
    let processor: LutVideoProcessor
  }

  init(registrar: FlutterPluginRegistrar) {
    self.registrar = registrar
    super.init()
  }

  public static func register(with registrar: FlutterPluginRegistrar) {
    let channel = FlutterMethodChannel(name: channelName, binaryMessenger: registrar.messenger())
    let instance = UtdVideoEffectsPlugin(registrar: registrar)
    registrar.addMethodCallDelegate(instance, channel: channel)
    let statusChannel = FlutterEventChannel(name: statusChannelName, binaryMessenger: registrar.messenger())
    statusChannel.setStreamHandler(instance)
  }

  // MARK: - FlutterStreamHandler (native→Dart budget status)

  public func onListen(withArguments arguments: Any?, eventSink events: @escaping FlutterEventSink) -> FlutterError? {
    statusSink = events
    return nil
  }

  public func onCancel(withArguments arguments: Any?) -> FlutterError? {
    statusSink = nil
    return nil
  }

  public func handle(_ call: FlutterMethodCall, result: @escaping FlutterResult) {
    let args = call.arguments as? [String: Any]
    switch call.method {
    case "isSupported":
      result(true)

    case "attach":
      // (§58) Hot restart re-runs the isolate WITHOUT detaching plugins
      // (detachFromEngine only fires on real engine teardown), so sessions from
      // the previous run may still be attached and grading frames. Sweep any
      // whose track no longer resolves — MIRROR the Android attach-time sweep.
      for (staleId, stale) in sessions where localVideoTrack(stale.trackId) == nil {
        sessions.removeValue(forKey: staleId)
        detachSession(stale)
      }
      guard let trackId = args?["trackId"] as? String, !trackId.isEmpty,
            let track = localVideoTrack(trackId) else {
        result(["supported": false]); return
      }
      let state = args?["state"] as? [String: Any] ?? [:]
      let processor = LutVideoProcessor()
      applyState(processor, state)
      let id = nextSessionId; nextSessionId += 1
      sessions[id] = Session(trackId: trackId, processor: processor)
      // Push budget-degrade changes to Dart (capture thread → main thread).
      // Assigned BEFORE addProcessing: frame delivery starts the moment the
      // processor is registered (the first frame compiles the CIKL kernels and
      // can blow the budget), and the capture thread reads this closure var
      // unsynchronized — it must be fully published before frames can arrive.
      processor.onBudgetChange = { [weak self] exceeded, level in
        DispatchQueue.main.async {
          self?.statusSink?(["sessionId": id, "exceeded": exceeded, "level": level])
        }
      }
      track.addProcessing(processor)
      result(["supported": true, "sessionId": id, "tier": processor.deviceTier])

    case "detach":
      if let id = args?["sessionId"] as? Int, let session = sessions.removeValue(forKey: id) {
        detachSession(session)
      }
      result(nil)

    case "setEffects":
      if let id = args?["sessionId"] as? Int, let session = sessions[id] {
        applyState(session.processor, args?["state"] as? [String: Any] ?? [:])
      }
      result(nil)

    case "getPerfStats":
      // Phase 5.1: pull native frame-budget telemetry to gate the 5.2 decision.
      if let id = args?["sessionId"] as? Int, let session = sessions[id] {
        let reset = args?["reset"] as? Bool ?? false
        result(session.processor.perfSnapshot(reset: reset))
      } else {
        result(nil)
      }

    case "setDebugFlags":
      // (WS5) Diagnostics-screen switchboard for the runtime-settable tracking/
      // pipeline toggles. Only keys present in `flags` are touched; a preferGpu
      // flip also schedules a landmarker rebuild so the delegate change lands.
      let flags = args?["flags"] as? [String: Any] ?? [:]
      if let v = flags["preferGpu"] as? Bool, v != FaceLandmarks.preferGpu {
        FaceLandmarks.preferGpu = v
        if let id = args?["sessionId"] as? Int, let session = sessions[id] {
          session.processor.faceLandmarks.requestRebuild()
        }
      }
      if let v = flags["debugLatency"] as? Bool { FaceLandmarks.debugLatency = v }
      // A.1/A.2/A.3 (makeup rework): sync-tracking switchboard. syncFace is an int
      // (0=auto, 1=force sync, 2=force async); the mode converges on the next detect
      // via maybeRebuildLocked. CFBoolean guard as for headWidthK below.
      if let v = flags["syncFace"] as? NSNumber, CFGetTypeID(v) != CFBooleanGetTypeID() {
        FaceLandmarks.syncMode = min(2, max(0, v.intValue))
      }
      if let v = flags["oneEuroNorm"] as? Bool { FaceLandmarks.oneEuroNorm = v }
      if let v = flags["maskEma"] as? Bool { FaceEffects.maskEMA = v }
      // B.3: debug-grid shape check; loads mesh_data.bin + debug_grid.png on
      // first flip-on (keys stashed by the last setEffects push).
      if let v = flags["makeupDebugGrid"] as? Bool {
        FaceEffects.makeupDebugGrid = v
        if v, let id = args?["sessionId"] as? Int, let session = sessions[id] {
          ensureMakeupMesh(session.processor)
        }
      }
      // D: mesh-makeup master kill-switch (R2). Textures for the active
      // features load on the next setEffects push after flip-on.
      if let v = flags["meshMakeup"] as? Bool { FaceEffects.meshMakeup = v }
      if let v = flags["debugPose"] as? Bool { FaceLandmarks.debugPose = v }
      if let v = flags["autoSignLock"] as? Bool { FaceLandmarks.autoSignLock = v }
      if let v = flags["geoRoll"] as? Bool { FaceLandmarks.geoRollEnabled = v }
      if let v = flags["coastGlide"] as? Bool { FaceLandmarks.coastGlide = v }
      if let v = flags["sizeScaledCutoff"] as? Bool { FaceLandmarks.sizeScaledCutoff = v }
      if let v = flags["segRotate"] as? Bool { SelfieSegmenter.segRotate = v }
      if let v = flags["maskEmaSeg"] as? Bool { SelfieSegmenter.maskEmaSeg = v }
      // Live head-accessory scale (2026-07-05): dial the head-width fudge on device
      // from the diagnostics screen instead of rebuild-per-guess. MIRROR Android.
      // CFBoolean guard: a Dart bool arrives as an NSNumber too — without it a stray
      // {'headWidthK': true} would silently set the scale to 1.0. Clamp to sanity.
      if let v = flags["headWidthK"] as? NSNumber, CFGetTypeID(v) != CFBooleanGetTypeID() {
        FaceEffects.headWidthK = min(3.0, max(0.5, CGFloat(truncating: v)))
      }
      if let v = flags["bilateralSmooth"] as? Bool { LutVideoProcessor.useBilateralSmooth = v }
      if let v = flags["bilateralClarity"] as? Bool { LutVideoProcessor.useBilateralClarity = v }
      if let v = flags["resampleColorDiag"] as? Bool, v,
         let id = args?["sessionId"] as? Int, let session = sessions[id] {
        session.processor.resampleColorDiag()
      }
      result(nil)

    case "getDebugInfo":
      // (WS5) Face-tracking diagnostics readout + the iOS colour-diag centre pixel.
      if let id = args?["sessionId"] as? Int, let session = sessions[id] {
        var info = session.processor.faceLandmarks.debugInfo()
        info["centreRgba"] = session.processor.centreRgba()
        info["bilateralSmooth"] = LutVideoProcessor.useBilateralSmooth
        result(info)
      } else {
        result(nil)
      }

    case "getSegMask":
      // (WS5) Latest soft person mask for the visualizer.
      if let id = args?["sessionId"] as? Int, let session = sessions[id],
         let (bytes, w, h, rot) = session.processor.segmenter.maskBytes() {
        result([
          "person": FlutterStandardTypedData(bytes: bytes),
          "width": w,
          "height": h,
          "rotation": rot,
        ])
      } else {
        result(nil)
      }

    case "getPoseLandmarks":
      // (WS3.2) Latest predicted body pose for the Dart-side skeleton overlay, or nil
      // when pose tracking is off / no body detected. Pull-based; xy/vis cross the
      // channel as double arrays.
      if let id = args?["sessionId"] as? Int, let session = sessions[id],
         let snap = session.processor.poseLandmarks.predicted(
           nowMs: Int(DispatchTime.now().uptimeNanoseconds / 1_000_000)) {
        result([
          "xy": snap.xy.map { Double($0) },
          "vis": snap.vis.map { Double($0) },
          "count": snap.count,
          "tsMs": snap.detectTsMs,
          "confidence": Double(snap.confidence),
          "rotation": snap.rotationDegrees,
        ])
      } else {
        result(nil)
      }

    case "renderTestFrame":
      // 4.2: run an RGBA8888 test frame through the real color grade for CPU-vs-GPU
      // pixel-parity measurement. Returns {rgba, width, height} or nil.
      // (4.2 face path) optional `faceLandmarks` (Float64List, normalized x,y interleaved,
      // 2·478) → the processor draws the real mesh makeup with a synthetic frame-exact
      // snapshot between grade and post.
      if let id = args?["sessionId"] as? Int, let session = sessions[id],
         let data = args?["rgba"] as? FlutterStandardTypedData,
         let w = args?["width"] as? Int, let h = args?["height"] as? Int {
        var faceXy: [Float]?
        if let lm = args?["faceLandmarks"] as? FlutterStandardTypedData {
          let doubles = lm.data.withUnsafeBytes { Array($0.bindMemory(to: Float64.self)) }
          if doubles.count >= 2 * 478 { faceXy = doubles.map { Float($0) } }
        }
        if let out = session.processor.renderTestFrame(data.data, width: w, height: h,
                                                       faceXy: faceXy) {
          result(["rgba": FlutterStandardTypedData(bytes: out), "width": w, "height": h])
        } else {
          result(nil)
        }
      } else {
        result(nil)
      }

    default:
      result(FlutterMethodNotImplemented)
    }
  }

  /// Tears one session down in the only safe order: removeProcessing FIRST (it
  /// takes the same os_unfair_lock flutter_webrtc delivers frames under, so once
  /// it returns no frame is mid-onFrame), THEN release the onBudgetChange closure
  /// the capture thread reads unsynchronized, then close the MediaPipe handles.
  /// Nil-ing the closure before quiescing raced a final in-flight frame's
  /// load/retain against the platform thread's release (potential over-release).
  private func detachSession(_ session: Session) {
    // (§58) Disable first, under the config lock: when the track no longer
    // resolves (the media engine stopped it before detach; the hot-restart sweep above)
    // removeProcessing is unreachable, and the disable is the only quiesce —
    // onFrame degrades to a passthrough from here on. MIRROR Android's
    // disable-first detach.
    session.processor.withConfigLock { session.processor.enabled = false }
    localVideoTrack(session.trackId)?.removeProcessing(session.processor)
    session.processor.onBudgetChange = nil
    session.processor.close()
  }

  /// Engine teardown / hot restart: Dart never gets to call `detach`, but the
  /// flutter_webrtc singleton (and its tracks' processor lists) outlives the
  /// engine — without this, every live processor keeps grading frames forever
  /// with MediaPipe handles never closed, and the next attach after a hot
  /// restart stacks a second processor on the same track.
  public func detachFromEngine(for registrar: FlutterPluginRegistrar) {
    for (_, session) in sessions {
      detachSession(session)
    }
    sessions.removeAll()
    statusSink = nil
  }

  private func localVideoTrack(_ trackId: String) -> LocalVideoTrack? {
    return FlutterWebRTCPlugin.sharedSingleton()?.localTracks?[trackId] as? LocalVideoTrack
  }

  /// Pushes Dart `EffectsState` into the native processor (loads assets once per change).
  private func applyState(_ processor: LutVideoProcessor, _ state: [String: Any]) {
    // 3.2 face-skin region gate (default off): selects the multiclass seg model below.
    let segSkin = state["segmentationSkin"] as? Bool ?? false
    // Scalar params are snapshotted by onFrame under the processor's config lock —
    // write them under the SAME lock so the pair is formally synchronized (a
    // reader-side-only lock is decorative; Android marks every mirror @Volatile).
    // Cheap stores only; asset decode / file I/O stays outside the lock.
    processor.withConfigLock {
      processor.enabled = state["enabled"] as? Bool ?? false
      processor.warmupOnly = state["warmup"] as? Bool ?? false
      processor.smoothing = Float(state["smoothing"] as? Double ?? 0)
      processor.whitening = Float(state["whitening"] as? Double ?? 0)
      processor.skinToneShift = Float(state["skinToneShift"] as? Double ?? 0) // 3.3 signed -1..1
      processor.filterIntensity = Float(state["filterIntensity"] as? Double ?? 1)
      // Batch E: the tint-grader closure captures fi — rebuild whenever fi changes
      // (setLut below rebuilds it on cube changes; same lock discipline, MIRROR
      // Android's live cpu::gradeTint reads of the @Volatile lut/filterIntensity).
      processor.refreshTintGraderLocked()
      // Color-post tail (the "TikTok look"): soft glow, film grain, vignette.
      processor.glow = Float(state["glow"] as? Double ?? 0)
      processor.grain = Float(state["grain"] as? Double ?? 0)
      processor.vignette = Float(state["vignette"] as? Double ?? 0)
      // Skin retouch: frequency-separation texture detail + signed clarity.
      processor.textureDetail = Float(state["textureDetail"] as? Double ?? 0.5)
      processor.clarity = Float(state["clarity"] as? Double ?? 0)
      // Skin-tone dual-LUT amount (0.4) — the LUT cubes themselves load below.
      processor.skinAmount = Float(state["skinAmount"] as? Double ?? 0)
      // Background blur (MediaPipe selfie segmentation).
      processor.backgroundBlur = Float(state["backgroundBlur"] as? Double ?? 0)
      // (F.5) No-person policy: anything but "sharp" fails CLOSED (blurAll).
      processor.noPersonBlurAll = (state["noPersonPolicy"] as? String ?? "blurAll") != "sharp"
      // (F.6) Background dim rides the same composite (works blur-less too).
      processor.backgroundDim = Float(state["backgroundDim"] as? Double ?? 0)
      processor.segSkin = segSkin
      // (WS3.2) Body pose tracking (optional, default off).
      processor.poseTracking = state["poseTracking"] as? Bool ?? false
    }
    let filterAsset = state["filterAsset"] as? String
    if filterAsset != processor.lutAssetKey {
      processor.lutAssetKey = filterAsset
      processor.setLut(filterAsset != nil ? loadAssetImage(filterAsset!) : nil)
    }
    // Skin-tone dual-LUT (0.4): a skin LUT over skin + a bg LUT elsewhere, gated by
    // the YCbCr skin mask in LutVideoProcessor. The Dart side serializes both 512²
    // square-LUT asset keys + the amount (mirrors the Android plugin; the amount is
    // set in the locked scalar block above). Reload only when the skin LUT key changes.
    let skinAsset = state["skinSkinAsset"] as? String
    let bgAsset = state["skinBgAsset"] as? String
    if skinAsset != processor.skinAssetKey {
      processor.skinAssetKey = skinAsset
      if let s = skinAsset, let b = bgAsset {
        processor.setSkinLut(loadAssetImage(s), bg: loadAssetImage(b))
      } else {
        processor.setSkinLut(nil, bg: nil)
      }
    }

    // (F.7) Virtual background image: decode ONCE per path change (EXIF-baked so
    // the photo is upright in VIEW space), publish under the config lock. Decode
    // failure logs, clears the image AND the dedupe key (review fix: a failed
    // decode must not latch — re-applying the same path retries once the file
    // is readable) → the composite behaves as if no image were set (blur/sharp
    // per the F.5 policy). MIRROR the Android decodeBgImage worker — including
    // running OFF the platform thread (review fix: a 12MP decode + orientation
    // bake inline here was a 50-200ms main-thread stall) and the bounded,
    // always-opaque bake (subsample toward ≤1920px long edge; alpha flattened
    // over BLACK on every path so transparent PNGs render identically on both
    // platforms and never reach the premul-sensitive dim/blend kernels).
    // bgImagePath is now touched from the decode queue too (failure un-latch),
    // so every access rides the config lock.
    let bgImagePath = state["backgroundImagePath"] as? String
    var bgPathChanged = false
    processor.withConfigLock {
      if bgImagePath != processor.bgImagePath {
        processor.bgImagePath = bgImagePath
        bgPathChanged = true
      }
    }
    if bgPathChanged {
      if let p = bgImagePath {
        DispatchQueue.global(qos: .userInitiated).async { [weak processor] in
          guard let processor = processor else { return }
          var cg: CGImage?
          if let ui = UIImage(contentsOfFile: p) {
            // Bounded target size (MIRROR Android BG_IMAGE_MAX_EDGE): the
            // composite samples at ≤frame size, so extra resolution is waste.
            let maxEdge: CGFloat = 1920
            let long = max(ui.size.width, ui.size.height)
            let scale = long > maxEdge ? maxEdge / long : 1
            let target = CGSize(width: max(1, (ui.size.width * scale).rounded()),
                                height: max(1, (ui.size.height * scale).rounded()))
            // ALWAYS bake through an opaque context (black matte): normalizes
            // EXIF orientation, size, AND the transparent-PNG policy in one pass.
            UIGraphicsBeginImageContextWithOptions(target, true, 1)
            UIColor.black.setFill()
            UIRectFill(CGRect(origin: .zero, size: target))
            ui.draw(in: CGRect(origin: .zero, size: target))
            cg = UIGraphicsGetImageFromCurrentImageContext()?.cgImage
            UIGraphicsEndImageContext()
          }
          if cg == nil {
            utdLog("[UtdVideoFx] backgroundImage: decode failed for '\(p)' — no image")
          }
          processor.withConfigLock {
            processor.backgroundImage = cg
            if cg == nil && processor.bgImagePath == p { processor.bgImagePath = nil }
          }
        }
      } else {
        processor.withConfigLock { processor.backgroundImage = nil }
      }
    }

    // --- Face effects + reshape (MediaPipe FaceLandmarker / liquify warp) -
    // M2: applyState runs on the main thread while the capture thread reads this
    // same config in onFrame. Assigning a non-atomic UIColor?/String here mid-read
    // can over-release the prior value → EXC_BAD_ACCESS, so mutate under the
    // processor's config lock (held by onFrame while it copies the config into
    // its capture-thread-private draw twins at frame start).
    let fx = processor.faceEffects
    processor.withConfigLock {
      fx.eyeColor = colorOrNil(state["eyeColor"])
      fx.eyeColorOpacity = CGFloat(state["eyeColorOpacity"] as? Double ?? 0.5)
      fx.lipstick = colorOrNil(state["lipstick"])
      fx.lipstickOpacity = CGFloat(state["lipstickOpacity"] as? Double ?? 0.6)
      fx.lipFinish = state["lipFinish"] as? String ?? "satin"
      fx.lipStyle = state["lipStyle"] as? String ?? "full"
      fx.eyeshadow = colorOrNil(state["eyeshadow"])
      fx.eyeshadowOpacity = CGFloat(state["eyeshadowOpacity"] as? Double ?? 0.45)
      fx.eyeshadowColor2 = colorOrNil(state["eyeshadowColor2"])
      fx.eyeshadowShimmer = CGFloat(state["eyeshadowShimmer"] as? Double ?? 0)
      fx.blush = colorOrNil(state["blush"])
      fx.blushOpacity = CGFloat(state["blushOpacity"] as? Double ?? 0.4)
      fx.brows = colorOrNil(state["brows"])
      fx.browOpacity = CGFloat(state["browOpacity"] as? Double ?? 0.6)
      fx.eyeliner = colorOrNil(state["eyeliner"])
      fx.eyelinerOpacity = CGFloat(state["eyelinerOpacity"] as? Double ?? 0.7)
      fx.eyelinerStyle = state["eyelinerStyle"] as? String ?? "classic"
      fx.contour = CGFloat(state["contour"] as? Double ?? 0)
      fx.highlight = CGFloat(state["highlight"] as? Double ?? 0)
      fx.teethWhitening = CGFloat(state["teethWhitening"] as? Double ?? 0)
      fx.eyeBrightening = CGFloat(state["eyeBrightening"] as? Double ?? 0)
      fx.underEyeBrightening = CGFloat(state["underEyeBrightening"] as? Double ?? 0)


      fx.glasses = state["glasses"] as? Bool ?? false
      fx.crown = state["crown"] as? Bool ?? false
      fx.catEars = state["catEars"] as? Bool ?? false
      fx.sunglasses = state["sunglasses"] as? Bool ?? false
      fx.flowerCrown = state["flowerCrown"] as? Bool ?? false
      fx.partyHat = state["partyHat"] as? Bool ?? false
      fx.bunnyEars = state["bunnyEars"] as? Bool ?? false
      fx.mustache = state["mustache"] as? Bool ?? false
      fx.halo = state["halo"] as? Bool ?? false
    }
    // Lazy-load accessory PNGs the first time each toggle turns on. The PNG decode
    // (file I/O) stays OUTSIDE the lock — it must not stall the capture thread —
    // but the CGImage ref is PUBLISHED under it: the capture thread reads these
    // properties inside its locked config snapshot, and an unsynchronized store
    // (even nil→non-nil) has no happens-before edge guaranteeing the decoded
    // image is fully built before the pointer becomes visible.
    if fx.glasses, fx.glassesImage == nil, let a = state["glassesAsset"] as? String {
      let img = loadAssetImage(a)
      processor.withConfigLock { fx.glassesImage = img }
    }
    if fx.crown, fx.crownImage == nil, let a = state["crownAsset"] as? String {
      let img = loadAssetImage(a)
      processor.withConfigLock { fx.crownImage = img }
    }
    if fx.catEars, fx.catEarsImage == nil, let a = state["catEarsAsset"] as? String {
      let img = loadAssetImage(a)
      processor.withConfigLock { fx.catEarsImage = img }
    }
    if fx.sunglasses, fx.sunglassesImage == nil, let a = state["sunglassesAsset"] as? String {
      let img = loadAssetImage(a)
      processor.withConfigLock { fx.sunglassesImage = img }
    }
    if fx.flowerCrown, fx.flowerCrownImage == nil, let a = state["flowerCrownAsset"] as? String {
      let img = loadAssetImage(a)
      processor.withConfigLock { fx.flowerCrownImage = img }
    }
    if fx.partyHat, fx.partyHatImage == nil, let a = state["partyHatAsset"] as? String {
      let img = loadAssetImage(a)
      processor.withConfigLock { fx.partyHatImage = img }
    }
    if fx.bunnyEars, fx.bunnyEarsImage == nil, let a = state["bunnyEarsAsset"] as? String {
      let img = loadAssetImage(a)
      processor.withConfigLock { fx.bunnyEarsImage = img }
    }
    if fx.mustache, fx.mustacheImage == nil, let a = state["mustacheAsset"] as? String {
      let img = loadAssetImage(a)
      processor.withConfigLock { fx.mustacheImage = img }
    }
    if fx.halo, fx.haloImage == nil, let a = state["haloAsset"] as? String {
      let img = loadAssetImage(a)
      processor.withConfigLock { fx.haloImage = img }
    }

    // --- B.2/D makeup mesh (canonical-UV renderer assets; lazy) -----------
    // Stash the keys every push (they're constant); load mesh + the active
    // features' textures only when a mesh-makeup consumer is on. MIRROR Android.
    processor.makeupMeshAssetKey = state["makeupMeshAsset"] as? String
    processor.makeupDebugGridAssetKey = state["makeupDebugGridAsset"] as? String
    let wantMeshLips = FaceEffects.meshMakeup && state["lipstick"] != nil
    let wantMeshShadow = FaceEffects.meshMakeup && state["eyeshadow"] != nil
    let wantMeshBlush = FaceEffects.meshMakeup && state["blush"] != nil
    let wantMeshBrows = FaceEffects.meshMakeup && state["brows"] != nil
    if FaceEffects.makeupDebugGrid || wantMeshLips || wantMeshShadow || wantMeshBlush || wantMeshBrows {
      ensureMakeupMesh(processor)
    }
    if wantMeshShadow, fx.eyeshadowTex == nil, let k = state["eyeshadowTexAsset"] as? String,
       let img = loadAssetImage(k), let tex = MakeupTexture(cgImage: img) {
      processor.withConfigLock { fx.eyeshadowTex = tex }
    }
    if wantMeshBlush, fx.blushTex == nil, let k = state["blushTexAsset"] as? String,
       let img = loadAssetImage(k), let tex = MakeupTexture(cgImage: img) {
      processor.withConfigLock { fx.blushTex = tex }
    }
    if wantMeshBrows, fx.browTex == nil, let k = state["browTexAsset"] as? String,
       let img = loadAssetImage(k), let tex = MakeupTexture(cgImage: img) {
      processor.withConfigLock { fx.browTex = tex }
    }
    // R2 authored face-sculpt layers.
    let contourAmt = (state["contour"] as? NSNumber)?.floatValue ?? 0
    let highlightAmt = (state["highlight"] as? NSNumber)?.floatValue ?? 0
    if FaceEffects.meshMakeup, contourAmt > 0 || highlightAmt > 0 {
      ensureMakeupMesh(processor)
      if contourAmt > 0, fx.contourTex == nil, let k = state["contourTexAsset"] as? String,
         let img = loadAssetImage(k), let tex = MakeupTexture(cgImage: img) {
        processor.withConfigLock { fx.contourTex = tex }
      }
      if highlightAmt > 0, fx.highlightTex == nil, let k = state["highlightTexAsset"] as? String,
         let img = loadAssetImage(k), let tex = MakeupTexture(cgImage: img) {
        processor.withConfigLock { fx.highlightTex = tex }
      }
    }
    if wantMeshLips {
      // D.1: the active lipStyle's density texture (others stay unloaded).
      // Decode outside the config lock, publish under it (accessory contract).
      let style = state["lipStyle"] as? String ?? "full"
      func loadLipTex(_ key: String?, _ publish: @escaping (MakeupTexture?) -> Void) {
        guard let key, let img = loadAssetImage(key), let tex = MakeupTexture(cgImage: img) else { return }
        processor.withConfigLock { publish(tex) }
      }
      switch style {
      case "ombre":
        if fx.lipTexOmbre == nil { loadLipTex(state["lipTexOmbreAsset"] as? String) { fx.lipTexOmbre = $0 } }
      case "blurred":
        if fx.lipTexBlurred == nil { loadLipTex(state["lipTexBlurredAsset"] as? String) { fx.lipTexBlurred = $0 } }
      default:
        if fx.lipTexFull == nil { loadLipTex(state["lipTexFullAsset"] as? String) { fx.lipTexFull = $0 } }
      }
    }

    // --- MediaPipe model asset paths (providers init lazily on first use) -
    // Set via each provider's locked setter: the capture thread reads the path in
    // ensureLocked() under the provider's lock, and an unlocked String? store from
    // here could tear / over-release mid-read (same class as the fixed M2 race).
    if let key = state["faceLandmarkerAsset"] as? String {
      processor.faceLandmarks.setModelAssetPath(assetFilePath(key))
    }
    if let key = state["poseLandmarkerAsset"] as? String {
      processor.poseLandmarks.setModelAssetPath(assetFilePath(key))
    }
    // Multiclass model when the face-skin gate is on (it also serves bg-blur); else the
    // small binary model. The segmenter caches its model on first use, so toggling
    // segmentationSkin mid-session needs an effect restart to swap. The polarity flag
    // rides with the chosen model — the binary model's raw category mask is inverted
    // (0 = person) and SelfieSegmenter keys its person test on it — and is set
    // ATOMICALLY with the path (one setModel call) so a detect racing this update can
    // never pair one call's path with another's polarity. MIRROR Android.
    let multiKey = segSkin ? state["segmenterMulticlassAsset"] as? String : nil
    if let key = multiKey ?? (state["segmenterAsset"] as? String) {
      processor.segmenter.setModel(assetFilePath(key), multiclass: multiKey != nil)
    }
  }

  /// B.2: one-shot lazy load of the canonical makeup mesh + debug-grid texture.
  /// Decode/parse OUTSIDE the config lock (file I/O must not stall the capture
  /// thread); refs PUBLISHED under it (same contract as the accessory images).
  /// Parse failures fail closed with a log — the legacy renderer keeps running.
  private func ensureMakeupMesh(_ processor: LutVideoProcessor) {
    let fx = processor.faceEffects
    if fx.makeupMesh == nil, let key = processor.makeupMeshAssetKey {
      var mesh: MakeupMesh?
      if let path = assetFilePath(key), let data = FileManager.default.contents(atPath: path) {
        mesh = MakeupMesh.parse(data)
      }
      if mesh == nil {
        utdLog("[UtdVideoFx] MakeupMesh: read/parse failure for '\(key)' — mesh makeup disabled")
      } else {
        processor.withConfigLock { fx.makeupMesh = mesh }
      }
    }
    if fx.makeupDebugTex == nil, FaceEffects.makeupDebugGrid,
       let key = processor.makeupDebugGridAssetKey, let img = loadAssetImage(key) {
      let tex = MakeupTexture(cgImage: img)
      processor.withConfigLock { fx.makeupDebugTex = tex }
    }
  }

  /// Parses a `#RRGGBB` / `#AARRGGBB` hex string to a UIColor, or nil.
  private func colorOrNil(_ v: Any?) -> UIColor? {
    guard let raw = v as? String else { return nil }
    var s = raw.trimmingCharacters(in: .whitespaces).replacingOccurrences(of: "#", with: "")
    if s.count == 6 { s = "FF" + s }
    guard s.count == 8, let val = UInt64(s, radix: 16) else { return nil }
    return UIColor(
      red: CGFloat((val >> 16) & 0xFF) / 255,
      green: CGFloat((val >> 8) & 0xFF) / 255,
      blue: CGFloat(val & 0xFF) / 255,
      alpha: CGFloat((val >> 24) & 0xFF) / 255)
  }

  /// Loads a bundled PNG/LUT (a Flutter asset key) as a CGImage.
  private func loadAssetImage(_ assetKey: String) -> CGImage? {
    // assetKey is e.g. "packages/utd_video_effects_kit/assets/luts/fresh.png".
    guard let path = assetFilePath(assetKey),
          let image = UIImage(contentsOfFile: path)?.cgImage else {
      return nil
    }
    return image
  }

  /// Resolves a Flutter asset key to an on-disk file path inside the app bundle.
  private func assetFilePath(_ assetKey: String) -> String? {
    let key = registrar.lookupKey(forAsset: assetKey)
    return Bundle.main.path(forResource: key, ofType: nil)
  }
}
