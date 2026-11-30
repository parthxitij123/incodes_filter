import Foundation
import CoreVideo
import UIKit
import MediaPipeTasksVision

/// Async MediaPipe selfie segmentation provider for background blur.
///
/// LIVE_STREAM mode, same non-blocking discipline as [FaceLandmarks]. The category
/// mask (person = 1) is converted to a single-channel (`OneComponent8`)
/// `CVPixelBuffer` so it can drive `CIBlendWithMask`.
///
/// (WS3.1) Rotation: with `segRotate` on, sideways frames (rotation 90/270 — the
/// common portrait-phone case) are detected with the frame's real orientation so
/// the model sees an upright person (selfie segmentation degrades on sideways
/// people). `maskRotation()` reports the rotation the latest mask ran with; the
/// consumer detects whether the mask is in upright space (dims swapped vs the
/// frame) and orients it back — robust to either MediaPipe mask-space convention.
/// 0/180 keep the legacy unrotated path. MIRROR of Android SelfieSegmenter.
///
/// (WS3.1) Temporal stability: the person mask is EMA-blended across results
/// (`maskEmaSeg`) into SOFT 0..255 values, so the blur edge doesn't flicker;
/// `CIBlendWithMask` then feathers on the soft value.
///
/// (F.1) Soft-mask SOURCE: the EMA now runs on MediaPipe's **confidence mask**
/// (float 0..1 person probability) instead of the binarized category mask, so
/// hair edges are genuinely soft rather than a feathered hard cut. Polarity is
/// self-checked per result against the category mask (mean confidence over
/// category-person vs category-background pixels) so a model-convention flip
/// can never invert the blur; on any confidence failure the source falls back
/// to the category binarization (exactly the pre-F.1 behavior). The category
/// mask stays the source for `maskHasPerson` + the 3.2 face-skin class gate.
/// MIRROR Android SelfieSegmenter.
public class SelfieSegmenter: NSObject, ImageSegmenterLiveStreamDelegate {

  // Model path + polarity are written ONLY together via setModel (below, one critical
  // section) — applyState (platform thread) writes while the capture thread reads in
  // `ensureLocked()` under `lock`; an unlocked `String?` store can tear / over-release
  // the prior value (same class as the fixed M2 race). MIRROR of Android's
  // SelfieSegmenter.setModel(path, multiclass).
  private var modelAssetPath: String?

  // (WS3.1) Rotation-aware detection + temporal mask EMA. Runtime-settable for the
  // diagnostics debug channel; keep in sync with Android SelfieSegmenter.
  // Backed by a locked accessor (flagsLock) so the platform-thread writes in
  // setDebugFlags are formally synchronized with the capture/callback-thread
  // reads — the Android mirrors are @Volatile. Uncontended; nanoseconds per read.
  private static let flagsLock = NSLock()
  private static var _segRotate = true
  private static var _maskEmaSeg = true
  static var segRotate: Bool {
    get { flagsLock.lock(); defer { flagsLock.unlock() }; return _segRotate }
    set { flagsLock.lock(); defer { flagsLock.unlock() }; _segRotate = newValue }
  }
  static var maskEmaSeg: Bool {
    get { flagsLock.lock(); defer { flagsLock.unlock() }; return _maskEmaSeg }
    set { flagsLock.lock(); defer { flagsLock.unlock() }; _maskEmaSeg = newValue }
  }
  // Asymmetric EMA (device-lag fix, DEVICE-TUNABLE): the old single alpha 0.45 needed
  // ~7 results to converge a fresh person region to solid, so a person entering frame
  // (or a moving edge) stayed part-blurred. Attack 0.7 converges in ~2 results; release
  // 0.35 keeps the background edge as stable as before. MIRROR Android.
  private static let maskEmaAttack: Float = 0.7
  private static let maskEmaRelease: Float = 0.35

  /// True when the loaded model is the MULTICLASS segmenter (argmax classes: 0 =
  /// background, 1..5 = person parts → person = nonzero). False for the default BINARY
  /// selfie model, whose category mask is INVERTED: MediaPipe's
  /// tensors_to_segmentation_calculator emits `confidence > 0.5 ? 0 : 255` for
  /// single-channel models — i.e. **0 = person (foreground), 255 = background**. The
  /// person test below is keyed on this (device-verified 2026-07-05: the `!= 0` test on
  /// the binary mask made blur sharpen the background and blur the person). Set by the
  /// plugin alongside the model path; locked like the other cross-thread fields.
  private var multiclassModel = false

  /// Sets the model path AND its mask polarity in ONE critical section, so a detect
  /// racing a setEffects update can never pair one call's path with another's
  /// polarity (ensureLocked reads both under the same lock). MIRROR Android setModel.
  public func setModel(_ path: String?, multiclass: Bool) {
    lock.lock(); defer { lock.unlock() }
    if modelAssetPath != path { modelAssetPath = path }
    if multiclassModel != multiclass { multiclassModel = multiclass }
  }
  // Polarity LATCHED at segmenter creation (ensureLocked): the segmenter caches its
  // model until restart, so if the setModel polarity flips mid-session (segmentationSkin
  // toggle) the OLD model keeps producing results — reading the live flag in the
  // result delegate would silently re-invert every subsequent mask. All access under
  // `lock` (ensureLocked and the delegate both hold it). MIRROR Android.
  private var activeMulticlass = false

  private let lock = NSLock()
  private var segmenter: ImageSegmenter?
  private var maskBuffer: CVPixelBuffer?
  // Whether the latest mask actually contains a person region. A mask that is empty
  // (person index never matched / segmentation produced nothing) must NOT drive the
  // blur — CIBlendWithMask would then read ~0 everywhere and blur the WHOLE frame.
  private var maskHasPerson = false
  private var inFlight = false
  private var closed = false
  private var failed = false  // permanent init failure → stop retrying every frame
  private var loggedInitError = false
  private var loggedMaskStats = false  // one-time mask-value diagnostic
  // (WS3.1) Rotation the in-flight/latest detection ran with (0/90/270), and the EMA
  // accumulator for the soft person mask (all under `lock`).
  private var lastRotation = 0
  private var maskRotDeg = 0
  private var emaBuf = [Float]()
  private var emaW = 0
  private var emaH = 0
  private var emaRot = 0
  // (F.1) Confidence-polarity latch (under `lock`): carries the last decisive
  // self-check across indeterminate results (nobody in frame). MIRROR Android.
  private var confInverted = false

  /// Latest person mask (OneComponent8, soft 0..255) WITH the rotation it was
  /// detected at — returned atomically under one lock (review fix: reading them in
  /// separate critical sections could pair a new mask with a stale rotation for one
  /// frame on an orientation change). By default nil when the mask has no person
  /// region so the caller skips blur (sharp frame) instead of blurring everything
  /// off an empty mask; with `includeEmpty` (F.5 NoPersonPolicy.blurAll) an empty
  /// mask IS returned — "everything is background" — so the composite blurs the
  /// whole frame with a pop-free EMA'd transition. MIRROR Android's policy gate.
  public func mask(includeEmpty: Bool = false) -> (CVPixelBuffer, Int)? {
    lock.lock(); defer { lock.unlock() }
    guard maskHasPerson || includeEmpty, let buf = maskBuffer else { return nil }
    return (buf, maskRotDeg)
  }

  /// When true (3.2), also build the face-skin (multiclass class 3) mask each result.
  /// Written every frame from the capture thread, read on the MediaPipe callback
  /// thread inside the result handler (which holds `lock`) — so the write goes
  /// through a locked setter too (the lock is uncontended on the hot path).
  private var faceSkinEnabled = false
  public func setFaceSkinEnabled(_ v: Bool) {
    lock.lock(); defer { lock.unlock() }
    if faceSkinEnabled != v { faceSkinEnabled = v }
  }
  private var faceSkinBuffer: CVPixelBuffer?
  private var faceSkinHas = false

  /// Latest face-skin mask (OneComponent8, 255 where category == 3) WITH its detection
  /// rotation (3.2), or nil when the gate is off or no face-skin region was produced.
  public func faceSkinMask() -> (CVPixelBuffer, Int)? {
    lock.lock(); defer { lock.unlock() }
    guard faceSkinHas, let buf = faceSkinBuffer else { return nil }
    return (buf, maskRotDeg)
  }

  /// True while a segmentation is in flight, so the caller can skip dispatching.
  public func isBusy() -> Bool {
    lock.lock(); defer { lock.unlock() }
    return inFlight
  }

  /// (WS3.1) Rotation (0/90/270) the latest published mask was detected with.
  public func maskRotation() -> Int {
    lock.lock(); defer { lock.unlock() }
    return maskRotDeg
  }

  /// (WS5) Latest soft person mask copied out as row-major bytes for the
  /// diagnostics visualizer: (bytes, width, height, rotation), or nil.
  public func maskBytes() -> (Data, Int, Int, Int)? {
    lock.lock(); defer { lock.unlock() }
    guard let buf = maskBuffer else { return nil }
    let w = CVPixelBufferGetWidth(buf)
    let h = CVPixelBufferGetHeight(buf)
    CVPixelBufferLockBaseAddress(buf, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(buf, .readOnly) }
    guard let base = CVPixelBufferGetBaseAddress(buf) else { return nil }
    let rowBytes = CVPixelBufferGetBytesPerRow(buf)
    var out = Data(count: w * h)
    out.withUnsafeMutableBytes { (dst: UnsafeMutableRawBufferPointer) in
      let d = dst.bindMemory(to: UInt8.self).baseAddress!
      let s = base.assumingMemoryBound(to: UInt8.self)
      for y in 0..<h {
        memcpy(d + y * w, s + y * rowBytes, w)
      }
    }
    return (out, w, h, maskRotDeg)
  }

  public func detect(_ pixelBuffer: CVPixelBuffer, timestampMs: Int,
                     orientation: UIImage.Orientation = .up, rotationDegrees: Int = 0) {
    lock.lock()
    if closed || inFlight { lock.unlock(); return }
    guard let seg = ensureLocked() else { lock.unlock(); return }
    inFlight = true
    // (WS3.1) Only sideways frames get the rotation hint — see the class doc.
    let rotate = Self.segRotate && (rotationDegrees == 90 || rotationDegrees == 270)
    lastRotation = rotate ? rotationDegrees : 0
    lock.unlock()
    do {
      let image = try MPImage(pixelBuffer: pixelBuffer, orientation: rotate ? orientation : .up)
      try seg.segmentAsync(image: image, timestampInMilliseconds: timestampMs)
    } catch {
      lock.lock(); inFlight = false; lock.unlock()
      utdLog("[UtdVideoFx] SelfieSegmenter.detect failed: \(error)")
    }
  }

  private func ensureLocked() -> ImageSegmenter? {
    if let s = segmenter { return s }
    if closed || failed { return nil }
    guard let path = modelAssetPath else { return nil }
    do {
      let options = ImageSegmenterOptions()
      options.baseOptions.modelAssetPath = path
      options.baseOptions.delegate = .CPU
      options.runningMode = .liveStream
      options.shouldOutputCategoryMask = true
      // (F.1) Confidence masks feed the soft person mask (category stays on for
      // maskHasPerson + the 3.2 face-skin class gate). MIRROR Android.
      options.shouldOutputConfidenceMasks = true
      options.imageSegmenterLiveStreamDelegate = self
      let s = try ImageSegmenter(options: options)
      segmenter = s
      activeMulticlass = multiclassModel // latch polarity to the model just loaded
      utdLog("[UtdVideoFx] ImageSegmenter created (CPU, liveStream) model=\(path)")
      return s
    } catch {
      failed = true
      if !loggedInitError {
        loggedInitError = true
        utdLog("[UtdVideoFx] ImageSegmenter init failed → background blur disabled: \(error)")
      }
      return nil
    }
  }

  // MARK: - ImageSegmenterLiveStreamDelegate

  public func imageSegmenter(_ imageSegmenter: ImageSegmenter,
                            didFinishSegmentation result: ImageSegmenterResult?,
                            timestampInMilliseconds: Int,
                            error: Error?) {
    lock.lock(); defer { lock.unlock() }
    inFlight = false
    if closed { return }
    guard let mask = result?.categoryMask else { return }
    let w = mask.width
    let h = mask.height
    let src = mask.uint8Data
    var pb: CVPixelBuffer?
    let attrs: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [:]]
    guard CVPixelBufferCreate(kCFAllocatorDefault, w, h,
                              kCVPixelFormatType_OneComponent8,
                              attrs as CFDictionary, &pb) == kCVReturnSuccess,
          let buffer = pb else { return }
    var personCount = 0
    var maxVal: UInt8 = 0
    // (WS3.1) Soft person mask: EMA the binary person coverage across results so the
    // blur edge is temporally stable, writing 0..255 into the OneComponent8 buffer
    // (CIBlendWithMask feathers on the soft value). Accumulator resets on a dims/
    // rotation change (orientation flip) — stale-space history must not bleed across.
    let n = w * h
    // Person polarity is MODEL-KEYED (see [multiclassModel]): the binary model's raw
    // category mask is inverted (0 = person, 255 = background); the multiclass mask is
    // 0 = background with nonzero person-part classes. Device-verified 2026-07-05.
    // Keyed on the CREATION-time latch, not the live flag (see [activeMulticlass]).
    let multi = activeMulticlass
    @inline(__always) func person(_ v: UInt8) -> Bool { multi ? v != 0 : v == 0 }
    // (F.1) Person-probability source for the soft mask: the confidence mask when
    // it extracts cleanly (channel 0 = person prob on the BINARY model, background
    // prob on MULTICLASS — inverted here), with a per-result polarity SELF-CHECK
    // against the category mask (mean confidence over category-person vs category-
    // background pixels, both ≥1% coverage to be decisive; the binary model's
    // category output is already inverted on device, so the confidence convention
    // is not trusted blindly). Any mismatch/failure falls back to the category
    // binarization — exactly the pre-F.1 behavior. MIRROR Android
    // extractPersonConfidence.
    var probs: [Float]
    if let conf = result?.confidenceMasks?.first, conf.width == w, conf.height == h {
      var p = [Float](repeating: 0, count: n)
      let cd = conf.float32Data
      if multi {
        for i in 0..<n { p[i] = 1 - cd[i] }
      } else {
        for i in 0..<n { p[i] = cd[i] }
      }
      var sumP = 0.0; var cntP = 0
      var sumB = 0.0; var cntB = 0
      for i in 0..<n {
        if person(src[i]) { sumP += Double(p[i]); cntP += 1 } else { sumB += Double(p[i]); cntB += 1 }
      }
      if cntP * 100 > n && cntB * 100 > n {
        confInverted = sumP / Double(cntP) < sumB / Double(cntB)
      }
      if confInverted { for i in 0..<n { p[i] = 1 - p[i] } }
      for i in 0..<n { p[i] = min(1, max(0, p[i])) }
      probs = p
    } else {
      probs = [Float](repeating: 0, count: n)
      for i in 0..<n { probs[i] = person(src[i]) ? 1 : 0 }
    }
    if emaW != w || emaH != h || emaRot != lastRotation {
      emaBuf = probs
      emaW = w; emaH = h; emaRot = lastRotation
    } else if Self.maskEmaSeg {
      // Asymmetric EMA: fast attack toward person, slower release toward background
      // (see maskEmaAttack/maskEmaRelease). MIRROR Android.
      for i in 0..<n {
        let p = probs[i]
        let a = p > emaBuf[i] ? Self.maskEmaAttack : Self.maskEmaRelease
        emaBuf[i] = emaBuf[i] * (1 - a) + p * a
      }
    } else {
      emaBuf = probs
    }
    CVPixelBufferLockBaseAddress(buffer, [])
    if let base = CVPixelBufferGetBaseAddress(buffer) {
      let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
      let dst = base.assumingMemoryBound(to: UInt8.self)
      for y in 0..<h {
        let sRow = y * w
        let dRow = y * rowBytes
        for x in 0..<w {
          let v = src[sRow + x]
          if v > maxVal { maxVal = v }
          if person(v) { personCount += 1 }
          dst[dRow + x] = UInt8(min(255, max(0, Int(emaBuf[sRow + x] * 255 + 0.5))))
        }
      }
    }
    CVPixelBufferUnlockBaseAddress(buffer, [])
    maskBuffer = buffer
    maskRotDeg = lastRotation
    // Only treat the mask as usable if a meaningful person region is present (>1% of
    // pixels). An all-zero / negligible mask must not drive the blend (would blur the
    // whole frame).
    maskHasPerson = personCount * 100 > w * h
    // One-time DIAGNOSTIC: the distinct max value + person coverage tells us the real
    // person-index convention on this device (binary model: maxVal=255 with person% ≈
    // the PERSON fraction now that polarity is model-keyed).
    if !loggedMaskStats {
      loggedMaskStats = true
      utdLog("[UtdVideoFx] DIAG mask \(w)x\(h) maxVal=\(maxVal) personPx=\(personCount) " +
             "(\(personCount * 100 / max(1, w * h))%) hasPerson=\(maskHasPerson)")
    }
    // 3.2 face-skin mask (multiclass category 3): a second OneComponent8 buffer, built only
    // when the region gate is enabled. Same downscaled resolution as the person mask.
    if faceSkinEnabled {
      var fpb: CVPixelBuffer?
      var faceCount = 0
      if CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_OneComponent8,
                             attrs as CFDictionary, &fpb) == kCVReturnSuccess, let fbuf = fpb {
        CVPixelBufferLockBaseAddress(fbuf, [])
        if let base = CVPixelBufferGetBaseAddress(fbuf) {
          let rowBytes = CVPixelBufferGetBytesPerRow(fbuf)
          let dst = base.assumingMemoryBound(to: UInt8.self)
          for y in 0..<h {
            let sRow = y * w
            let dRow = y * rowBytes
            for x in 0..<w {
              if src[sRow + x] == Self.faceSkinClass { dst[dRow + x] = 255; faceCount += 1 }
              else { dst[dRow + x] = 0 }
            }
          }
        }
        CVPixelBufferUnlockBaseAddress(fbuf, [])
        faceSkinBuffer = fbuf
        faceSkinHas = faceCount * 200 > w * h // >0.5% face-skin present
      }
    } else {
      faceSkinHas = false
    }
  }

  public func close() {
    lock.lock()
    closed = true
    maskBuffer = nil
    maskHasPerson = false
    faceSkinBuffer = nil
    faceSkinHas = false
    emaBuf = []
    emaW = 0; emaH = 0; emaRot = 0
    maskRotDeg = 0
    segmenter = nil
    lock.unlock()
  }

  // Multiclass selfie category for face-skin (0 bg,1 hair,2 body-skin,3 face-skin,4 clothes,
  // 5 others). MIRROR Android FACE_SKIN_CLASS.
  private static let faceSkinClass: UInt8 = 3
}
