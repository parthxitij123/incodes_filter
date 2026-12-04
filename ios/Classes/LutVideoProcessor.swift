import CoreImage
import QuartzCore
import WebRTC
import flutter_webrtc

/// Writes a line to stderr so it appears in the `flutter run` console on a
/// physical device. NSLog routes to os_log/Console.app and is frequently
/// invisible in the Flutter terminal, whereas stderr (used by MediaPipe) shows.
func utdLog(_ s: String) { fputs(s + "\n", stderr) }

/// Applies a 512×512 square LUT to each frame via CoreImage `CIColorCubeWithColorSpace`.
///
/// `onFrame` runs on the WebRTC capture thread (under the VideoProcessingAdapter
/// lock) for every frame. It must return an `RTCVideoFrame` preserving rotation +
/// timestamp. When disabled or no LUT is set it returns the input unchanged.
///
/// All heavy state (CIContext, the cube CIFilter, the output buffer pool) is built
/// once and reused. The LUT-PNG → cube conversion follows CIColorCube ordering
/// (R fastest, then G, then B), with the 512×512 PNG laid out as 8×8 tiles of
/// 64×64 (blue = tile index).
public class LutVideoProcessor: NSObject, ExternalVideoProcessingDelegate {
  private let watermark = IncodesWatermark()

  /// Master switch. When false, frames pass through untouched.
  @objc public var enabled: Bool = false

  /// Pre-warm run: frames are processed but the original frame is handed on (see onFrame).
  @objc public var warmupOnly: Bool = false

  /// Asset key of the currently-loaded LUT (so the plugin can skip reloads).
  @objc public var lutAssetKey: String?

  /// Skin-smoothing strength, 0..1 (Gaussian blur blended over the original).
  @objc public var smoothing: Float = 0

  /// Whitening / brightness lift, 0..1.
  @objc public var whitening: Float = 0

  /// Skin-tone (dual-LUT) strength, 0..1 (0 = off). Applies a skin LUT over skin
  /// regions and a background LUT elsewhere, feathered by the YCbCr skin mask
  /// (0.4 — parity with Android's dual-LUT skinColor). Needs both LUTs loaded.
  @objc public var skinAmount: Float = 0

  /// Skin-tone shift, signed -1..1 (3.3): warm(+)/cool(-) the skin via a hue rotation gated
  /// by the adaptive YCbCr skin mask (luminance-preserving). 0 = off.
  @objc public var skinToneShift: Float = 0

  /// 3.2 face-skin region gate (default off): restrict skin effects to the multiclass face-skin
  /// region, floored by the face box. Loads the larger multiclass model; needs device IoU validation.
  @objc public var segSkin: Bool = false

  /// Asset key of the currently-loaded skin-tone "skin" LUT (so the plugin can skip
  /// reloads); nil = no skin tone. Mirrors [lutAssetKey].
  @objc public var skinAssetKey: String?

  /// Pore texture retained by the edge-preserving skin smoothing, 0..1
  /// (0 = plastic, 1 = full texture). Only matters when [smoothing] > 0.
  @objc public var textureDetail: Float = 0.5

  /// Signed local-contrast clarity, -1..1 (+ punchy, − soft/dreamy). 0 = off.
  @objc public var clarity: Float = 0

  /// LUT blend strength, 0..1 (`1` = full grade). CIColorCube has no built-in
  /// opacity, so this is applied by dissolving the cubed image over the original.
  @objc public var filterIntensity: Float = 1

  /// Background-blur strength, 0..1 (0 = off). Uses the selfie-segmentation mask.
  @objc public var backgroundBlur: Float = 0

  /// (F.5) No-person policy: true = Dart NoPersonPolicy.blurAll (an empty or
  /// unavailable mask means "everything is background" — the whole frame is
  /// blurred/dimmed/replaced; privacy fails CLOSED), false = legacy sharp skip.
  /// MIRROR Android BackgroundBlur.noPersonBlurAll.
  @objc public var noPersonBlurAll: Bool = true

  /// (F.6) Background dim strength, 0..1 (0 = off): desaturate toward luma then
  /// darken — rides the same mask composite, with or without blur/image, and
  /// applies ON TOP of the composited background sample.
  @objc public var backgroundDim: Float = 0

  /// (F.7) Decoded virtual background image (nil = none / decode failed → the
  /// composite behaves as if no image were set). Written by the plugin under the
  /// config lock; snapshotted per frame like the other scalars.
  public var backgroundImage: CGImage?

  /// (F.7) Path of the currently-decoded background image (plugin dedupe key,
  /// platform thread only — mirrors [lutAssetKey]'s reload-skip pattern).
  public var bgImagePath: String?

  /// Soft glow / bloom (Orton) strength, 0..1 (0 = off).
  @objc public var glow: Float = 0

  /// Film-grain amount, 0..1 (0 = off). Animated via [frameCounter].
  @objc public var grain: Float = 0

  /// Vignette strength, 0..1 (0 = off).
  @objc public var vignette: Float = 0

  /// Monotonic frame counter so the grain pattern shifts each frame.
  private var frameCounter = 0

  // Adaptive frame-budget degradation (3.1). Capture-thread only. `degradeLevel`
  // gates THIS frame; it's recomputed from the PREVIOUS frame's onFrame duration.
  private var degradeLevel = 0
  private var overStreak = 0
  private var underStreak = 0
  private var lastEmittedLevel = 0
  /// Fired on the capture thread when `degradeLevel` changes — wired by the plugin
  /// to push (budgetExceeded, level) to Dart (the plugin hops to the main thread).
  public var onBudgetChange: ((Bool, Int) -> Void)?
  // Static device-tier floor (3.3): classified once at init from RAM / cores. Floors the
  // dynamic degrade level (max) + the detection stride (3.2) so genuinely weak devices
  // start already shedding the least-important work instead of dropping frames. Mid /
  // Flagship => floor 0, stride 1 (== prior behavior). Surfaced via the attach result.
  let deviceTier: Int
  private let tierFloorLevel: Int
  private let tierStride: Int
  // Tunables (MIRROR Android EffectsVideoProcessor): ~22ms target at 30fps, recover
  // well under it (dead-band avoids flap). Tune on device.
  // (2026-07-05 device-lag fix) raiseOverFrames 1 → 3: a single GC hiccup or camera-
  // start spike escalated the ladder instantly, and with a 30-frame recovery it latched
  // high — stripping shimmer/smoothing and throttling detection on devices that could
  // sustain the full pipeline. Require a genuine streak before degrading.
  // (H.b) These are the 30fps RATIO ANCHORS now: the live thresholds are
  // dynFrameMs·(budgetMs/frameMs) etc., scaled by the measured capture cadence.
  private static let budgetMs = 22.0
  private static let recoverMs = 16.0
  private static let maxLevel = 4
  private static let raiseOverFrames = 3
  private static let lowerUnderFrames = 12

  // Phase 5.1 perf telemetry (MIRROR of Android EffectsVideoProcessor). Lets the app pull
  // the real over-budget rate + frame-time distribution on a device so the Phase 5.2
  // decision is measurement-gated. Counters are written on the capture thread (recordFrame,
  // once per frame from updateDegrade) and read on the platform thread (perfSnapshot via the
  // channel), both under [statsLock] — uncontended on the hot path. iOS already runs the
  // grade on the GPU (CoreImage), so these numbers are the GPU BASELINE the Android CPU path
  // is measured against (the cross-platform comparison the 5.2 decision actually needs).
  private let statsLock = NSLock()
  private var perfFrames: Int64 = 0
  private var perfOverBudget: Int64 = 0   // frames slower than budgetMs (the degrade trigger)
  private var perfOverFrame: Int64 = 0    // frames slower than frameMs (dropped a 30fps frame)
  private var perfRaiseEvents: Int64 = 0  // times the degrade level was raised (trigger fired)
  private var perfLowerEvents: Int64 = 0  // times it eased a level back (recovered)
  private var perfSumMs = 0.0
  private var perfMaxMs = 0.0
  private var perfLevelFrames = [Int64](repeating: 0, count: LutVideoProcessor.maxLevel + 1) // per EFFECTIVE level
  private var perfBins = [Int64](repeating: 0, count: LutVideoProcessor.perfBinCount)         // 1ms histogram + overflow
  // (H.a) render/sync split: the composed wall time above is sync-inference-contaminated
  // in sync mode (A.1), so the §9 5.2 go/no-go must ALSO see the sheddable render-only
  // distribution (renderMs = elapsed − sync) + the sync mean. Existing keys keep their
  // exact composed-wall meaning. MIRROR Android.
  private var perfRenderSumMs = 0.0
  private var perfRenderMaxMs = 0.0
  private var perfSyncSumMs = 0.0
  private var perfRenderBins = [Int64](repeating: 0, count: LutVideoProcessor.perfBinCount)
  // (H.c) per-stage EMA (alpha 0.1) — cheap CACurrentMediaTime brackets, no gating.
  // Scratch is capture-thread only (zeroed per frame; skipped stages fold 0, so idle
  // stages decay honestly); the EMA array is folded + read under [statsLock]. The
  // stage set is the CI twin of Android's: CI builds the filter graph LAZILY, so
  // graphBuild is cheap and `render` (the ciContext.render calls, both passes)
  // carries the real GPU wait.
  private var stageScratchMs = [Double](repeating: 0, count: LutVideoProcessor.stageCount)
  private var stageEmaMs = [Double](repeating: 0, count: LutVideoProcessor.stageCount)
  // Diagnostic sub-stage EMAs inside detectFill: [0]=BGRA buffer, [1]=face, [2]=seg, [3]=pose. Under statsLock.
  private var dbgEmaMs = [Double](repeating: 0, count: 4)
  private func dbgFold(_ i: Int, _ ms: Double) { statsLock.lock(); dbgEmaMs[i] += (ms - dbgEmaMs[i]) * 0.1; statsLock.unlock() }
  private static let stageEmaAlpha = 0.1
  private static let stageDetectFill = 0
  private static let stageGraphBuild = 1
  private static let stageRender = 2
  private static let stageOverlay = 3
  private static let stageEncode = 4
  static let stageCount = 5
  // (H.b) fps-relative frame budgets: frameMs/budgetMs/recoverMs assume 30fps, so the
  // ladder over-degraded at 15-20fps low-light and under-protected at 60fps. EMA the
  // real capture interval (per-delta clamp 10..100ms, alpha 0.1) → dynFrameMs =
  // clamp(ema, 16.6, 50.0), budget/recover scaled by the 30fps const ratios. EMA state
  // is capture-thread only; the dyn* values are published under [statsLock]
  // (perfSnapshot reports them as budgetMs/frameMs). Seeded at the 30fps anchors.
  // MIRROR Android.
  private var captureEmaMs = LutVideoProcessor.frameMs
  private var lastCaptureTsMs: Int64 = 0
  private var dynFrameMs = LutVideoProcessor.frameMs
  private var dynBudgetMs = LutVideoProcessor.budgetMs
  private var dynRecoverMs = LutVideoProcessor.recoverMs
  private static let captureEmaAlpha = 0.1
  private static let captureDeltaMinMs = 10.0
  private static let captureDeltaMaxMs = 100.0
  private static let dynFrameMinMs = 16.6
  private static let dynFrameMaxMs = 50.0
  // Histogram layout + the 30fps deadline (MIRROR Android + parity_perf_stats.dart).
  static let perfBinMs = 1.0
  static let perfBinCount = 65
  static let frameMs = 1000.0 / 30.0
  // Detection-input downscale (1.7): target ~384px long side (mirrors Android) but
  // never resample the short side below ~256px. Integer scale factor.
  private static let detectTarget = 384
  private static let detectMinShort = 256

  /// FaceLandmarker-driven overlay pass (eye color / makeup / accessories).
  public let faceEffects = FaceEffects()
  // B.2 makeup-mesh asset keys (stashed by every applyState push; the plugin
  // lazy-loads mesh/textures from them when a consumer turns on). MIRROR Android.
  var makeupMeshAssetKey: String?
  var makeupDebugGridAssetKey: String?
  /// FaceLandmarker-driven reshape (liquify) pass.
  // Capture-thread-private draw twins: onFrame copies the plugin-written
  // faceEffects config into these under the config lock at frame start
  // (syncDrawConfigLocked), then runs the multi-ms per-pixel draw/warp from the
  // twins with NO lock held. Keeps the M2 over-release guarantee (the UIColor/
  // CGImage refs are retained under the lock) while shrinking the critical
  // section from milliseconds to microseconds — applyState (platform thread) no
  // longer blocks behind a full makeup draw, and the capture thread no longer
  // blocks behind a slider-drag setEffects storm. All FaceEffects
  // INTERNAL state (mask EMA slots, warp slider EMAs, scratch buffers) lives in
  // the twins, which only the capture thread touches; the public instances above
  // are pure config carriers for applyState.
  private let drawFx = FaceEffects()
  /// GPU lipstick stage (replaces the old per-pixel CPU lip painter).
  private let lipstickGpu = LipstickGpu()
  private let makeupGpu = MakeupGpu()   // eyeshadow / liner / brows / blush / sculpt / iris / teeth / sclera / under-eye
  // (G.b) Facial-feature smoothing-exclusion scratch (capture thread only): a reused
  // quarter-res byte mask + projected mesh coords, rasterized per frame while smoothing
  // is active and the makeup mesh is loaded. MIRROR Android EffectsVideoProcessor.
  private var exclMaskBytes = [UInt8]()
  private var exclXy = [Float](repeating: 0, count: 2 * MakeupMesh.landmarks)
  /// Async landmark + segmentation providers (configured by the plugin).
  public let faceLandmarks = FaceLandmarks()
  public let segmenter = SelfieSegmenter()
  // (WS3.2) Optional body-pose provider — dispatched only when `poseTracking` is on.
  public let poseLandmarks = PoseLandmarks()
  /// (WS3.2) Body-pose tracking gate (EffectsState.poseTracking, default off).
  public var poseTracking = false

  private var lastDetectTs = 0
  private var loggedSrcInfo = false  // one-time source-buffer colour diagnostic
  // (WS5) Last decoded centre-pixel RGBA from the colour diagnostic (sRGB), surfaced
  // via getDebugInfo so the diagnostics screen can verify the red/blue channel order
  // without reading logs. Refreshed by resampleColorDiag().
  private var lastCentreRgba: [Int] = []

  /// (WS5) Re-arm the one-time colour diagnostic so the next frame re-samples the
  /// centre pixel (point the camera at a strongly RED object first).
  @objc public func resampleColorDiag() { loggedSrcInfo = false }

  /// (WS5) The last sampled centre-pixel RGBA (sRGB), empty until a frame ran.
  /// Read under `lock` (written on the capture thread, read from the channel).
  public func centreRgba() -> [Int] {
    lock.lock(); defer { lock.unlock() }
    return lastCentreRgba
  }
  private var loggedOutInfo = false  // one-time output-buffer colour diagnostic (0.1)

  private let ciContext: CIContext
  // Dedicated CIContext for the per-detect-frame YUV→BGRA downscale (detectionBuffer). The
  // detection-input render and the color-grade render share the GPU, but pinning them to the
  // SAME ciContext serialized them on one command queue on the capture thread every detection
  // frame (the grade waited behind the detect submit). A separate low-priority context lets the
  // driver overlap/deprioritize the detect render so it stops stalling the grade — iOS detection
  // is CPU-heavy already, so this is pure latency the prediction shouldn't also have to hide.
  // No working-color-space override needed: detectionBuffer renders with an explicit sRGB space.
  private let detectCtx: CIContext
  private let lock = NSLock()
  private var colorCube: CIFilter? // nil => passthrough

  // Custom skin-mask CIColorKernels (0.2 skin-gated smoothing / 0.4 dual-LUT skin
  // tone). The FIRST custom kernels in the iOS target — CIKL strings compiled once
  // at runtime (CIColorKernel(source:) is deprecated since iOS 12 but still works
  // everywhere and needs no .ci.metal build setup). Touched only on the capture
  // thread (built lazily in onFrame via ensureKernels). On a compile failure the
  // kernels stay nil and the pipeline falls back to the legacy whole-frame path —
  // a kernel bug can never break video. NOTE: a kernel's __sample values arrive in
  // the LINEAR working space (extendedLinearSRGB), so each kernel encodes to sRGB
  // before the YCbCr skin math + blend (matching Android's sRGB-space CpuEffects)
  // and decodes back to linear on output.
  // A general CIKernel, not a CIColorKernel: the structure gate below reads the low-pass
  // at four NEIGHBOURING points, and a colour kernel only ever sees the pixel it writes.
  private var skinSmoothKernel: CIKernel?
  private var skinToneKernel: CIColorKernel?
  private var skinShiftKernel: CIColorKernel? // 3.3 hue-rotate skin tone
  private var whitenKernel: CIColorKernel? // 4.1 additive-toward-white in sRGB (== Android)
  private var lutBlendKernel: CIColorKernel? // filterIntensity sRGB lerp (== Android)
  private var grainKernel: CIKernel?         // additive monochrome grain in sRGB (== Android)
  private var bloomBrightKernel: CIColorKernel? // (#27/R2) bloom bright-pass knee on sRGB luma (== Android)
  private var bloomScreenKernel: CIColorKernel? // (#27) LINEAR screen-composite, bloom×amount (== Android)
  private var vignetteKernel: CIColorKernel?    // (#28) sRGB smoothstep radial vignette (== Android)
  private var skinLowpassKernel: CIKernel?   // bilateral freq-sep low-pass (== Android lowpass)
  private var claritySignedKernel: CIColorKernel? // (WS4.1) signed freq-sep clarity (== Android)
  private var bgPremulKernel: CIColorKernel?    // (F.3) premul by (1−mask), inverse mask in alpha
  private var bgNormalizeKernel: CIColorKernel? // (F.3) divide blurred premul by blurred inverse
  private var bgDimKernel: CIColorKernel?       // (F.6) background dim/desat (== Android dimBg)
  private var jointUpsampleKernel: CIKernel?    // (F.2) edge-aware mask upsample (== Android)
  private var kernelsBuilt = false

  // (F.2/F.3/F.4/F.6) Background-composite constants — MIRROR Android
  // BackgroundBlur companion (JOINT_UPSAMPLE_LUMA_K / NORM_BLUR_INV_MIN /
  // FEATHER_BASE_PX+SPAN+MAX / DIM_DESAT+DIM_DARKEN). Keep the pairs in sync.
  static let jointUpsampleLumaK: Float = 6.0
  static let normBlurInvMin: Float = 1.0 / 255.0
  static let featherBasePx: Float = 1.5
  static let featherSpanPx: Float = 2.5
  static let featherMaxPx: Float = 4.0
  static let bgDimDesat: Float = 0.5
  static let bgDimDarken: Float = 0.6
  // (G.a) Face-box inflation for the smoothing-only bilateral crop — MIRROR Android
  // CpuEffects.FACE_CROP_MARGIN. Keep the pair in sync.
  static let faceCropMargin: CGFloat = 1.4

  // Dual-LUT skin-tone cube filters (0.4): a skin LUT applied over skin regions and
  // a bg LUT elsewhere, both CIColorCubeWithColorSpace(inputColorSpace: sRGB) — same
  // 512² square-LUT format as the main filter. Built once in setSkinLut under `lock`
  // (touched from the platform thread), read on the capture thread. nil => no tone.
  private var skinCubeFilter: CIFilter?
  private var bgCubeFilter: CIFilter?
  // Raw 64³ cube payloads cached alongside the filters (under `lock`) so
  // renderTestFrame can build PRIVATE CIFilter instances for the test render:
  // CIFilter setValue/outputImage is not thread-safe, and the enabled==false
  // guard alone left a one-frame TOCTOU window where a capture-thread frame
  // still in flight shares colorCube/skinCubeFilter/bgCubeFilter with the
  // platform thread. Data is immutable here, so handing the ref out is safe.
  private var colorCubeData: Data?
  private var skinCubeData: Data?
  private var bgCubeData: Data?
  // Batch E (tint grader): the active cube pre-copied ONCE per setLut to a [Float]
  // (RGBA float32, index ((b·64+g)·64+r)·4, values 0..1 — the makeCubeData layout) so
  // the per-tint CPU trilinear sample is allocation-free. Written under `lock` with
  // the filter; only ever captured IMMUTABLY by the tintGrader closure.
  private var colorCubeFloats: [Float]?

  private var pixelBufferPool: CVPixelBufferPool?
  private var poolW = 0
  private var poolH = 0
  // Output format (colour fix): the overlay pass needs a BGRA working buffer (CoreGraphics
  // can't draw into YUV), but handing a 32BGRA frame back through flutter_webrtc produced the
  // "red/reversed" effect-on cast while passthrough (the camera's own biplanar-YUV) stayed
  // correct. The old fix re-encoded BGRA→NV12 with CoreImage, but that relied on
  // CVBufferPropagateAttachments carrying the camera's YCbCr matrix/range onto the new buffer
  // — camera buffers commonly tag those ShouldNotPropagate, so CoreImage guessed a matrix the
  // downstream decode disagreed with (a swap/cast). We now MIRROR ANDROID: convert the finished
  // BGRA to a real I420 buffer via WebRTC's own `toI420()` (libyuv ARGBToI420 — the unit-tested,
  // non-swapping path), so encode and decode share fixed BT.601 coefficients WebRTC owns
  // end-to-end and the colour can't mismatch. See `wrapForOutput`.
  // BGRA scratch pool for MediaPipe detection input. MPImage(pixelBuffer:) only
  // accepts kCVPixelFormatType_32BGRA, but camera frames arrive as biplanar YUV.
  private var detectPool: CVPixelBufferPool?
  private var detectW = 0
  private var detectH = 0
  private let sRGB = CGColorSpace(name: CGColorSpace.sRGB)!

  public override init() {
    // Blend-space decision (0.3 / 2.4): pin the working space to extended-linear sRGB
    // (CoreImage's documented default) so it's DELIBERATE, not reliant on an
    // undocumented default. Bloom/blur/screen (applyBloom) intentionally run in LINEAR
    // light here (matching the Android linear-bloom fix); the LUT/grade are pinned to
    // sRGB independently via CIColorCubeWithColorSpace(inputColorSpace: sRGB), and the
    // final render stays sRGB (see `render(... colorSpace: sRGB)`). Leave workingFormat
    // at the default float — forcing 8-bit here would band the linear intermediates.
    let ciOpts: [CIContextOption: Any] = [
      .cacheIntermediates: false,
      .workingColorSpace: CGColorSpace(name: CGColorSpace.extendedLinearSRGB)!,
    ]
    // Share the Metal queue with LipMaskMetal so its mask pass is ordered before this context's renders
    // (same queue = in-order execution, no CPU wait).
    if let q = LipMaskMetal.shared?.queue {
      self.ciContext = CIContext(mtlCommandQueue: q, options: ciOpts)
    } else {
      self.ciContext = CIContext(options: ciOpts)
    }
    // Detection-input context on its own queue (see the property doc): low priority so it
    // can't stall the grade render, no intermediate caching (each detect frame is one-shot).
    self.detectCtx = CIContext(options: [
      .cacheIntermediates: false,
      .priorityRequestLow: true,
    ])
    let ramMb = Int(ProcessInfo.processInfo.physicalMemory / (1024 * 1024))
    let cores = ProcessInfo.processInfo.processorCount
    let t = LutVideoProcessor.tierFor(ramMb: ramMb, cores: cores)
    self.deviceTier = t
    self.tierFloorLevel = LutVideoProcessor.floorForTier(t)
    self.tierStride = LutVideoProcessor.strideForTier(t)
    super.init()
    // A.1 sync-policy tier input: Budget tier (0) defaults to async+prediction;
    // everyone else runs the frame-exact sync landmarker (the in-provider budget
    // guard still auto-falls-back if this device can't sustain it). MIRROR Android.
    faceLandmarks.syncAllowed = t >= 1
    // Compile the CoreImage kernels off the camera thread right away. Building them lazily on the first
    // filtered frame froze the live video for ~3s (15 kernel compiles inside one frame).
    DispatchQueue.global(qos: .userInitiated).async { [weak self] in
      self?.ensureKernels()
      self?.lipstickGpu.warm()
      self?.makeupGpu.warm()
    }
  }

  // Device tiers (3.3): 0 Budget, 1 Low, 2 Mid, 3 Flagship. Pure mappings (offline-
  // testable; identical in MEANING to Android EffectsVideoProcessor). All modern iOS is
  // 64-bit, so classify by physicalMemory (+ cores). Tune thresholds on device.
  static func tierFor(ramMb: Int, cores: Int) -> Int {
    if ramMb < 2500 || cores <= 2 { return 0 } // Budget (<=2GB / old A-series)
    if ramMb < 3500 { return 1 } // Low (3GB)
    if ramMb < 5500 { return 2 } // Mid (4GB)
    return 3 // Flagship (6GB+)
  }

  /// Degrade-level floor per tier (Mid/Flagship = 0 => no forced degradation).
  static func floorForTier(_ tier: Int) -> Int { tier == 0 ? 2 : (tier == 1 ? 1 : 0) }
  /// Detection-stride floor per tier (Mid/Flagship = 1 => every frame, as before).
  static func strideForTier(_ tier: Int) -> Int { tier == 0 ? 3 : (tier == 1 ? 2 : 1) }
  /// Dynamic detection stride for an effective degrade level (1/1/2/3/3).
  static func strideForLevel(_ level: Int) -> Int { level >= 3 ? 3 : (level == 2 ? 2 : 1) }

  /// Histogram bin index for a frame time (ms); the last bin is the overflow
  /// (>= (perfBinCount-1)*perfBinMs). PURE — MIRROR Android perfBinIndex + Dart parity.
  static func perfBinIndex(_ ms: Double) -> Int {
    if ms <= 0.0 { return 0 }
    let i = Int(ms / perfBinMs)
    return i >= perfBinCount ? perfBinCount - 1 : i
  }

  /// Percentile (q in 0..1) in ms from a 1ms histogram: the midpoint of the bin holding the
  /// ceil(q*total)-th sample (1-indexed). Saturates at the overflow-bin midpoint; 0 when
  /// empty. PURE — MIRROR Android perfPercentileMs + Dart parity.
  static func perfPercentileMs(_ bins: [Int64], _ q: Double) -> Double {
    var total: Int64 = 0
    for b in bins { total += b }
    if total == 0 { return 0.0 }
    let rank = max(Int64(1), Int64((q * Double(total)).rounded(.up)))
    var cum: Int64 = 0
    for i in 0..<bins.count {
      cum += bins[i]
      if cum >= rank { return (Double(i) + 0.5) * perfBinMs }
    }
    return (Double(perfBinCount) - 0.5) * perfBinMs
  }

  /// Builds (or clears) the cube filter from a 512×512 square-LUT image. The raw
  /// cube Data is cached alongside so renderTestFrame can build private filters.
  public func setLut(_ cgImage: CGImage?) {
    let data: Data? = cgImage.map { Self.makeCubeData(from: $0, dimension: 64) }
    let filter = data.flatMap { Self.cubeFilter($0) }
    // Batch E: pre-copy the cube to [Float] OUTSIDE the lock (one ~4MB copy per LUT
    // change) so the tint grader samples it allocation-free per call.
    let floats: [Float]? = data.map { d in d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) } }
    lock.lock()
    colorCube = filter; colorCubeData = data; colorCubeFloats = floats
    refreshTintGraderLocked() // Batch E: cube changed → rebuild the closure
    lock.unlock()
  }

  /// Batch E: (re)build `faceEffects.tintGrader` — grade ONE product tint through the
  /// active LUT: CPU trilinear sample of the 64³ cube, lerped toward the sample by
  /// filterIntensity. MIRROR Android `CpuEffects.gradeTint` (input c in 0..1 maps to
  /// c·63 with clamp — the CIColorCube / Android `sampleCube` i·63/255 grid convention).
  /// The closure captures IMMUTABLE snapshots (cube array + fi), so the capture thread
  /// runs it lock-free off the drawFx twin (syncDrawConfigLocked copies it like every
  /// other config ref). nil cube or fi <= 0 → nil (tints pass through ungraded, ==
  /// Android's early-outs). MUST be called with `lock` held (config-twin discipline).
  func refreshTintGraderLocked() {
    let fi = min(max(filterIntensity, 0), 1)
    // Size guard: a failed cube decode (makeCubeData → empty Data) must degrade to
    // ungraded tints, never index out of bounds.
    guard let cube = colorCubeFloats, cube.count >= 64 * 64 * 64 * 4, fi > 0 else {
      faceEffects.tintGrader = nil
      return
    }
    faceEffects.tintGrader = { r, g, b in
      let s = LutVideoProcessor.sampleCubeTrilinear(cube, r, g, b)
      return (r + (s.0 - r) * fi, g + (s.1 - g) * fi, b + (s.2 - b) * fi)
    }
  }

  /// Trilinear 64³ float-cube sample (channels 0..1) — MIRROR Android
  /// `CpuEffects.sampleCube` (same c·63 grid + corner lerp; Android's TETRA_LUT
  /// alternative stays OFF there, so trilinear is the parity operator). PURE + static
  /// (offline-testable); allocation-free.
  static func sampleCubeTrilinear(_ cube: [Float], _ r: Float, _ g: Float, _ b: Float)
    -> (Float, Float, Float) {
    let fr = min(max(r, 0), 1) * 63
    let fg = min(max(g, 0), 1) * 63
    let fb = min(max(b, 0), 1) * 63
    let r0 = Int(fr), g0 = Int(fg), b0 = Int(fb)
    let dr = fr - Float(r0), dg = fg - Float(g0), db = fb - Float(b0)
    let r1 = r0 < 63 ? r0 + 1 : 63
    let g1 = g0 < 63 ? g0 + 1 : 63
    let b1 = b0 < 63 ? b0 + 1 : 63
    func tri(_ c: Int) -> Float {
      func at(_ ri: Int, _ gi: Int, _ bi: Int) -> Float {
        cube[((bi * 64 + gi) * 64 + ri) * 4 + c]
      }
      let c00 = at(r0, g0, b0) + (at(r1, g0, b0) - at(r0, g0, b0)) * dr
      let c10 = at(r0, g1, b0) + (at(r1, g1, b0) - at(r0, g1, b0)) * dr
      let c01 = at(r0, g0, b1) + (at(r1, g0, b1) - at(r0, g0, b1)) * dr
      let c11 = at(r0, g1, b1) + (at(r1, g1, b1) - at(r0, g1, b1)) * dr
      let c0 = c00 + (c10 - c00) * dg
      let c1 = c01 + (c11 - c01) * dg
      return c0 + (c1 - c0) * db
    }
    return (tri(0), tri(1), tri(2))
  }

  /// Builds (or clears) the dual-LUT skin-tone cube filters from two 512² square-LUT
  /// images (skin LUT + background LUT). Pass nil for either to clear the tone.
  /// Mirrors [setLut]; reuses the same cube machinery + sRGB input color space.
  public func setSkinLut(_ skin: CGImage?, bg: CGImage?) {
    let skinD: Data?
    let bgD: Data?
    if let s = skin, let b = bg {
      skinD = Self.makeCubeData(from: s, dimension: 64)
      bgD = Self.makeCubeData(from: b, dimension: 64)
    } else {
      skinD = nil; bgD = nil
    }
    let skinF = skinD.flatMap { Self.cubeFilter($0) }
    let bgF = bgD.flatMap { Self.cubeFilter($0) }
    lock.lock()
    skinCubeFilter = skinF; bgCubeFilter = bgF
    skinCubeData = skinD; bgCubeData = bgD
    lock.unlock()
  }

  /// 64³ cube Data → a CIColorCubeWithColorSpace filter (sRGB input). Shared by
  /// the main LUT, the dual-LUT skin/bg cubes, and renderTestFrame's private
  /// test-render instances.
  private static func cubeFilter(_ cube: Data) -> CIFilter? {
    let f = CIFilter(name: "CIColorCubeWithColorSpace")
    f?.setValue(64, forKey: "inputCubeDimension")
    f?.setValue(cube, forKey: "inputCubeData")
    f?.setValue(CGColorSpace(name: CGColorSpace.sRGB)!, forKey: "inputColorSpace")
    return f
  }

  // MARK: - Skin-mask kernels (0.2 / 0.4)

  // Fixed feathered YCbCr skin-mask window. Center = Android's legacy box midpoint,
  // tolerances = its half-widths, so the feather covers a comparable region. The
  // adaptive (per-face) center (2.1a) is now LIVE on iOS (see skinCbAdaptive /
  // updateSkinChroma below); this fixed window is the face-loss fallback. Tunable on device.
  private static let skinCb: Float = 0.425
  private static let skinCr: Float = 0.415
  private static let skinTolCb: Float = 0.095
  private static let skinTolCr: Float = 0.085

  // Adaptive per-face skin-chroma center (2.1a). When a face is tracked and the skin
  // mask is consumed, the center is sampled per-frame from mid-face skin
  // (updateSkinChroma) and the tolerances tighten to Android's adaptive feather; on
  // face loss it reverts to the fixed window above. Mirrors Android
  // CpuEffects.updateSkinChroma. Capture-thread only.
  private static let skinTolCbAdaptive: Float = 0.085 // == Android SKIN_TOL_CB
  private static let skinTolCrAdaptive: Float = 0.075 // == Android SKIN_TOL_CR
  // Reliable mid-face skin landmarks (cheeks/nose/forehead), mirrored from Android.
  private static let skinSample: [Int] = [50, 280, 101, 330, 205, 425, 36, 266, 4, 195, 5, 1, 197, 151, 9, 8]
  private var skinCbAdaptive: Float = LutVideoProcessor.skinCb
  private var skinCrAdaptive: Float = LutVideoProcessor.skinCr
  private var skinChromaAdaptive = false
  // Per-face luma band (3.1): 20th/80th-pct luminance of the sampled skin landmarks, EMA'd.
  // Feeds the luma-gated floor in the CIKL skinWeight so dark skin in low light isn't
  // under-covered. MIRROR Android skinYLo/skinYHi. 0 disables (lumaGateFloor static).
  private var skinYLoAdaptive: Float = 0
  private var skinYHiAdaptive: Float = 0
  private static let lumaGateFloor: Float = 0.6 // == Android LUMA_GATE_FLOOR (0 disables)

  /**
   * Structure-gate tap distance, in pixels.
   *
   * A fraction of the FACE, so "a large gradient" means the same thing whether the
   * subject is leaning into the camera or sitting back. The 1.5 floor matters: at this
   * fraction a 385 px face wants about 3 px, so a floor of 4 would pin every realistic
   * face to exactly 4 and the face-scaling would never take effect at all — the mistake
   * Android made first. MIRROR GlGrade's uEdgeStep (EDGE_STEP_FACE_FRAC + clamp).
   */
  /**
   * Face width, smoothed and coasted — what the structure gate measures against.
   *
   * The gate is a sharp function of its tap distance, so feeding it the raw per-frame
   * width makes it flicker: a single frame with no snapshot reports 0, the distance snaps
   * from (say) 8 px to the 3 px no-face default, and what counts as "structure" changes
   * under the subject's beard for that frame. The EMA keeps the kernel size from tracking
   * landmark jitter, and the coast rides out a brief loss of tracking instead of
   * collapsing on it. MIRROR Android GlGrade (FACE_W_EMA 0.10 + COAST_FRAMES 30).
   */
  private func smoothedFaceWidth(_ raw: CGFloat) -> CGFloat {
    if raw > 1 {
      fwCoast = 0
      fwSmoothed = fwSmoothed <= 1 ? raw : fwSmoothed + (raw - fwSmoothed) * 0.10
      return fwSmoothed
    }
    if fwSmoothed > 1, fwCoast < 30 {
      fwCoast += 1
      return fwSmoothed
    }
    fwSmoothed = 0
    return 0
  }

  private var fwSmoothed: CGFloat = 0
  private var fwCoast = 0

  static func edgeStepPx(faceWidthPx: CGFloat) -> Float {
    let raw = faceWidthPx > 1 ? Float(faceWidthPx) * 0.008 : 3.0
    return min(max(raw, 1.5), 24.0)
  }
  private static let skinShiftDeg: Float = 12    // 3.3 max hue rotation (deg) at |shift|=1; == Android SKIN_SHIFT_DEG
  // 3.4 smoothing-slider → CINoiseReduction calibration (inputNoiseLevel = base + amount*span,
  // inputSharpness = base + textureDetail*span). Tune on device to match Android's freq-sep.
  private static let nrNoiseBase: Float = 0.02
  private static let nrNoiseSpan: Float = 0.10
  private static let nrSharpBase: Float = 0.4
  private static let nrSharpSpan: Float = 1.6
  // §4.3 / §10: use the bilateral freq-sep low-pass kernel (operator-match with Android) instead
  // of CINoiseReduction. (#29) DEFAULT ON: Android's 24-tap luminance-weighted bilateral is the
  // shipping smoothing operator on both platforms now — CINoiseReduction was the largest
  // per-pixel parity gap in the retouch family (the documented "plastic" tell). Setting this
  // false reverts to the legacy CINoiseReduction path (byte-for-byte the prior behavior).
  // The on-device renderTestFrame A/B is still PENDING; until it lands, the perf degrade
  // ladder is the safety net (bilateral rings capped to 2 at L2 / 1 at L3+ — the operator
  // itself never swaps under load, MIRROR Android smoothingRingCap), and the flag stays
  // runtime-settable via the diagnostics debug channel — the kernel is always compiled
  // once in ensureKernels so a live flip works either way.
  // Both toggles are backed by locked accessors (flagsLock) so the platform-thread
  // writes in setDebugFlags are formally synchronized with the capture-thread
  // reads — the Android mirrors are @Volatile. Uncontended; nanoseconds per read.
  private static let flagsLock = NSLock()
  private static var _useBilateralSmooth = true
  static var useBilateralSmooth: Bool {
    get { flagsLock.lock(); defer { flagsLock.unlock() }; return _useBilateralSmooth }
    set { flagsLock.lock(); defer { flagsLock.unlock() }; _useBilateralSmooth = newValue }
  }
  // (WS4.1) When the bilateral family is on, also run SIGNED clarity off the ONE
  // shared bilateral low-pass of the pre-smooth original (out = base + (orig − lp)·cl
  // in sRGB — Android CpuEffects.gradeRgb's exact operator + dataflow, #18) instead
  // of CIUnsharpMask. Independent A/B toggle for the diagnostics screen; inert while
  // useBilateralSmooth is false.
  private static var _useBilateralClarity = true
  static var useBilateralClarity: Bool {
    get { flagsLock.lock(); defer { flagsLock.unlock() }; return _useBilateralClarity }
    set { flagsLock.lock(); defer { flagsLock.unlock() }; _useBilateralClarity = newValue }
  }

  // Shared CIKL helpers: sRGB transfer (the kernels run in the LINEAR working space,
  // so they decode/encode to do the skin detection + blend in sRGB like Android) and
  // the soft YCbCr skin weight (1 at the sampled tone, feathered to 0 — mirrors
  // CpuEffects.skinWeight). `clamp` before every `pow` guards extended-range inputs.
  static let ciklHelpers = """
  vec3 lin2srgb(vec3 c){ c = clamp(c, 0.0, 1.0);
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0/2.4)) - 0.055, step(vec3(0.0031308), c)); }
  vec3 srgb2lin(vec3 c){ c = clamp(c, 0.0, 1.0);
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c)); }
  float skinWeight(vec3 s, float cb0, float cr0, float tolCb, float tolCr,
                   float yLo, float yHi, float floorW){
    float yl = dot(s, vec3(0.299, 0.587, 0.114));
    float cb = (s.b - yl) * 0.564 + 0.5;
    float cr = (s.r - yl) * 0.713 + 0.5;
    float dcb = (cb - cb0) / tolCb;
    float dcr = (cr - cr0) / tolCr;
    float d = sqrt(dcb * dcb + dcr * dcr);
    float wChroma = 1.0 - smoothstep(0.72, 1.0, d);
    // 3.1 per-face luma gate: floor coverage for in-luma-band, loosely-chroma-plausible
    // pixels so dark skin isn't under-covered. max() → only adds. MIRROR Android (keep the
    // 0.12 band margin + 1.2/1.9 loose distances in sync with CpuEffects constants).
    if (floorW <= 0.0 || yHi <= yLo) return wChroma;
    float lumaBand = smoothstep(yLo - 0.12, yLo, yl) * (1.0 - smoothstep(yHi, yHi + 0.12, yl));
    float wLoose = 1.0 - smoothstep(1.2, 1.9, d);
    // Darkness guard: beard/brow/lash/nostril pixels are near-neutral in chroma and so sit
    // inside the sampled skin window — only their darkness separates them from skin. As
    // FRACTIONS of the face's own p20 luma (0.55/0.85) so the guard scales with the
    // lighting. Applied to the final weight. MIRROR Android CpuEffects/GlGrade SKIN_DARK_*.
    float skin = max(wChroma, floorW * lumaBand * wLoose);
    return skin * smoothstep(0.55 * yLo, 0.85 * yLo, yl);
  }

  """

  // Skin-gated smoothing (0.2): blend the smoothed value over `orig` only on skin, by
  // weight*amount. On the (#29 default-ON) bilateral path `lowp` is the PURE low-pass and
  // this kernel owns the freq-sep recombine (`ss = lp + (os-lp)·td`, == Android
  // `lp + (orig-lp)*td` in gradeRgb) so the blemish mask can measure high-freq against the
  // pure low-pass — Android's basis (#30; measuring vs the recombined value scaled the
  // signal by (1-td), halving it at the default td=0.5). The legacy CINoiseReduction path
  // passes its finished smoothed image as `lowp` with td=0, which reduces to the prior
  // |orig-smoothed| behavior byte-for-byte. Every sample is working-LINEAR → encode to
  // sRGB, blend in sRGB (matches Android), decode back to linear; alpha passed through.
  //
  // A general CIKernel rather than a CIColorKernel, because the structure gate reads the
  // low-pass at four neighbouring points. The cost is that Core Image can no longer
  // concatenate this stage with the colour kernels around it, so the chain keeps one more
  // intermediate buffer. That is the price of not smoothing a beard away, and it is the
  // right way round: the blur was already the expensive part.
  private static let skinSmoothSource = ciklHelpers + """
  kernel vec4 skinSmoothBlend(sampler orig, sampler lowp, float td,
                              float cb0, float cr0, float tolCb, float tolCr, float amount,
                              float yLo, float yHi, float floorW, float edgeStep){
    vec4 origPx = sample(orig, samplerCoord(orig));
    vec3 os = lin2srgb(origPx.rgb);
    vec2 lpc = samplerCoord(lowp);
    vec3 lp = lin2srgb(sample(lowp, lpc).rgb);
    // Freq-sep recombine (== Android). `td` is a silent INVERSE GAIN on the slider: the
    // recombine puts the high-frequency band back on top of the smoothed base, so at the
    // shipped default td=0.5 a slider at 100 delivered only ~68% of a full blend and iOS
    // could never reach the strength the reference filters do. Android fixed this by
    // fading the retained detail to zero as the slider reaches the top; without the same
    // line here, an iPhone at smoothing=100 is visibly weaker than an Android at 100 on
    // the identical preset. td=0 (the legacy CINoiseReduction path, where `lowp` is
    // already the finished image) still reduces to ss = lowp as-is. MIRROR Android GlGrade
    // `detailKeep` / CpuEffects.
    float detailKeep = td * (1.0 - amount);
    vec3 ss = lp + (os - lp) * detailKeep;
    float w = skinWeight(os, cb0, cr0, tolCb, tolCr, yLo, yHi, floorW);
    // Blemish-strength mask (3.5): bias smoothing toward blotchy areas (local high-freq vs
    // the PURE low-pass — #30, == Android's |orig - lp| basis) and spare flat/clear skin +
    // fine pores. Constants MIRROR Android BLEMISH_FLOOR/LO/HI (0.90 / 0.02 / 0.12); set
    // floor 1.0 to disable.
    float hf = dot(abs(os - lp), vec3(1.0 / 3.0));
    float blem = 0.9 + 0.1 * smoothstep(0.02, 0.12, hf);

    // STRUCTURE GATE. The reference beauty filters run a SEPARATE edge detector and
    // simply skip smoothing where it fires; that is what lets them blur hard without
    // destroying a beard. One luminance threshold inside the bilateral cannot do both
    // jobs — tight enough to save the beard is tight enough to save every freckle.
    //
    // The edge is measured on the LOW-PASS, not the original, and that is the whole
    // trick: the blur has already removed pore- and spot-scale detail, so whatever still
    // has a gradient there is structural (beard line, brow, lip, nostril) and a blemish
    // is not. The tap distance is a fraction of the FACE, so a small mark's two taps
    // land outside it and read the same skin, while a beard line separates two genuinely
    // different regions at any distance. Size, not contrast.
    //
    // MIRROR Android GlGrade (EDGE_GATE_LO/HI, uEdgeStep). Ported 2026-09-12: Android
    // had it and iOS did not, so the same slider ate a beard on one platform and spared
    // it on the other.
    // The taps are CLAMPED to the low-pass extent. Outside it Core Image returns
    // transparent black, so an unclamped tap within edgeStep of a frame edge reads luma 0
    // against real skin — the gate then sees a huge gradient and switches smoothing OFF in
    // a band along the border, exactly where a close-up cheek or chin sits. Android does
    // not have the problem because its low-pass texture is GL_CLAMP_TO_EDGE; this is the
    // same clamp `tap()` above already applies, and for the same reason.
    vec2 lpOrg = samplerOrigin(lowp);
    vec2 lpLo = lpOrg + 0.5;
    vec2 lpHi = lpOrg + samplerSize(lowp) - 0.5;
    vec2 e = vec2(edgeStep, edgeStep);
    vec3 kLum = vec3(0.299, 0.587, 0.114);
    float l0 = dot(lin2srgb(sample(lowp, clamp(lpc + vec2( e.x, 0.0), lpLo, lpHi)).rgb), kLum);
    float l1 = dot(lin2srgb(sample(lowp, clamp(lpc + vec2(-e.x, 0.0), lpLo, lpHi)).rgb), kLum);
    float l2 = dot(lin2srgb(sample(lowp, clamp(lpc + vec2(0.0,  e.y), lpLo, lpHi)).rgb), kLum);
    float l3 = dot(lin2srgb(sample(lowp, clamp(lpc + vec2(0.0, -e.y), lpLo, lpHi)).rgb), kLum);
    float structure = 1.0 - smoothstep(0.030, 0.110, abs(l0 - l1) + abs(l2 - l3));

    return vec4(srgb2lin(mix(os, ss, w * amount * blem * structure)), origPx.a);
  }
  """

  // Dual-LUT skin tone (0.4): per pixel pick the skin LUT over skin and the bg LUT
  // elsewhere (feathered by the skin weight), then dial the whole grade over the
  // original by skinAmount. All three __samples are working-LINEAR → encode to sRGB,
  // mix in sRGB (matches Android's CpuEffects dual-LUT byte math), decode to linear.
  private static let skinToneSource = ciklHelpers + """
  kernel vec4 skinToneBlend(__sample orig, __sample skinG, __sample bgG,
                            float cb0, float cr0, float tolCb, float tolCr, float skinAmount,
                            float yLo, float yHi, float floorW){
    vec3 os = lin2srgb(orig.rgb);
    vec3 sg = lin2srgb(skinG.rgb);
    vec3 bg = lin2srgb(bgG.rgb);
    float w = skinWeight(os, cb0, cr0, tolCb, tolCr, yLo, yHi, floorW);
    vec3 graded = mix(bg, sg, w);
    return vec4(srgb2lin(mix(os, graded, skinAmount)), orig.a);
  }
  """

  // Skin-tone shift (3.3): warm/cool the skin via a hue rotation (HSV, value+sat preserved),
  // gated by the YCbCr skin weight. `dh` is the hue delta in turns (fraction of the wheel).
  // sRGB-space like the other kernels. MIRROR of Android CpuEffects.hueShift.
  private static let skinShiftSource = ciklHelpers + """
  vec3 rgb2hsv(vec3 c){
    vec4 K = vec4(0.0, -1.0/3.0, 2.0/3.0, -1.0);
    vec4 p = mix(vec4(c.bg, K.wz), vec4(c.gb, K.xy), step(c.b, c.g));
    vec4 q = mix(vec4(p.xyw, c.r), vec4(c.r, p.yzx), step(p.x, c.r));
    float d = q.x - min(q.w, q.y);
    float e = 1.0e-10;
    return vec3(abs(q.z + (q.w - q.y) / (6.0 * d + e)), d / (q.x + e), q.x);
  }
  vec3 hsv2rgb(vec3 c){
    vec4 K = vec4(1.0, 2.0/3.0, 1.0/3.0, 3.0);
    vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
    return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
  }
  kernel vec4 skinShiftBlend(__sample orig, float cb0, float cr0, float tolCb, float tolCr,
                             float yLo, float yHi, float floorW, float dh){
    vec3 os = lin2srgb(orig.rgb);
    float w = skinWeight(os, cb0, cr0, tolCb, tolCr, yLo, yHi, floorW);
    vec3 hsv = rgb2hsv(os);
    hsv.x = fract(hsv.x + dh);
    vec3 shifted = hsv2rgb(hsv);
    return vec4(srgb2lin(mix(os, shifted, w)), orig.a);
  }
  """

  // 4.1 whitening: a LUMINANCE lift in sRGB space — ONE value added to all three
  // channels, so every channel difference survives and the skin keeps its colour, with
  // QUADRATIC headroom falloff so highlights are protected. Byte-equivalent to Android
  // CpuEffects. Replaced the per-channel `c + (1-c)*k` on 2026-09-06: that shrank the
  // channel differences and cut a lit skin tone's chroma by ~60% at full strength, which
  // is what the "washed out / dated" report was. `k` is `0.6*amount`; the luma weights
  // are the exact rationals of Android's integer `(77r+150g+29b) >> 8`.
  //
  // Like every other grade kernel it encodes the working-LINEAR sample to sRGB, does the
  // math in sRGB and decodes back, so it matches Android. (A plain CIColorMatrix would
  // apply the transfer in LINEAR light — diverging from Android by up to ~70/255 in
  // shadows — which is why this is a kernel, not a matrix.)
  private static let whitenSource = ciklHelpers + """
  kernel vec4 whiten(__sample s, float k){
    vec3 c = lin2srgb(s.rgb);
    float lum = dot(c, vec3(0.30078125, 0.5859375, 0.11328125));
    float head = clamp(1.0 - lum, 0.0, 1.0);
    float add = k * head * head;
    return vec4(srgb2lin(clamp(c + add, 0.0, 1.0)), s.a);
  }
  """

  // filterIntensity LUT blend (parity): lerp the graded image over the original in sRGB,
  // `out = orig + (graded-orig)*fi`, byte-equivalent to Android CpuEffects (`r + (pr-r)*fi`).
  // Replaces CIDissolveTransition, which interpolated in the LINEAR working space (a different
  // mid-tone at partial intensity than Android's sRGB-byte lerp). Both __samples are working-
  // LINEAR → encode to sRGB, lerp in sRGB, decode. On compile failure the caller falls back to
  // the dissolve so partial-intensity grades still work.
  private static let lutBlendSource = ciklHelpers + """
  kernel vec4 lutBlend(__sample orig, __sample graded, float fi){
    vec3 o = lin2srgb(orig.rgb);
    vec3 g = lin2srgb(graded.rgb);
    return vec4(srgb2lin(mix(o, g, fi)), orig.a);
  }
  """

  // Additive monochrome film grain (parity): same delta added to all three channels in sRGB,
  // amplitude ≈ ±26/255 at amount=1 — the character of Android's `r/g/b + hash*amount*26`
  // (CpuEffects.applyGrainVignette). The per-pixel+frame hash is a float sin-hash (CIKL can't
  // do Android's exact integer hash), so the *texture* matches, not the bit pattern — the
  // grain RNG asymmetry is a documented known divergence. Tonal, not chroma. (R6) The delta is
  // scaled by the midtone luma response `resp = 0.25 + 0.75*(1 - |2*y01 - 1|)` (peaks at mid
  // gray, floors at ×0.25 in deep shadows/highlights — film grain, not sensor noise) and the
  // hash coordinate is quantized to `cell`px grain cells (2px when min(w,h) >= 540, else 1px)
  // — MIRROR Android applyGrainVignette + grainResponse/grainCellShift in
  // test/parity/parity_color_math.dart. Replaces the CIOverlayBlendMode path (Overlay is
  // contrast-dependent — it darkened shadows / lightened highlights unevenly and did nothing
  // at mid-gray). Falls back to the CIRandomGenerator overlay if the kernel didn't compile.
  private static let grainSource = ciklHelpers + """
  kernel vec4 grain(sampler src, float amount, float frame, float cell){
    vec2 gc = floor(destCoord() / cell);
    float n = fract(sin(dot(vec3(gc.x, gc.y, frame), vec3(12.9898, 78.233, 37.719))) * 43758.5453);
    vec4 s = sample(src, samplerCoord(src));
    vec3 c0 = lin2srgb(s.rgb);
    float y01 = dot(c0, vec3(0.299, 0.587, 0.114));
    float resp = 0.25 + 0.75 * (1.0 - abs(2.0 * y01 - 1.0));
    float d = (n * 2.0 - 1.0) * amount * (26.0 / 255.0) * resp;
    vec3 c = clamp(c0 + d, 0.0, 1.0);
    return vec4(srgb2lin(c), s.a);
  }
  """

  // (#27/R2) Bloom bright-pass: highlight selection weight `hw` on sRGB luma with the shared
  // amount-adaptive knee (`thresh = 0.72 - 0.30*amount` computed by the caller — MIRROR
  // Android CpuEffects.bloom + bloomKnee/bloomHighlightWeight in
  // test/parity/parity_color_math.dart). Output is the LINEAR color scaled by hw: Android
  // stores `s2l[byte] * hw`, and __samples already arrive working-LINEAR here, so only the
  // luma read encodes to sRGB. Runs on the 1/4-res downsample (see applyBloom).
  private static let bloomBrightSource = ciklHelpers + """
  kernel vec4 bloomBright(__sample s, float thresh){
    float lum = dot(lin2srgb(s.rgb), vec3(0.299, 0.587, 0.114));
    float hw = max((lum - thresh) / (1.0 - thresh), 0.0);
    return vec4(clamp(s.rgb, 0.0, 1.0) * hw, s.a);
  }
  """

  // (#27) Bloom screen-composite in LINEAR light with the bloom term pre-multiplied by
  // amount — `out = 1 - (1-base)*(1-bloom*amount)`, so amount scales only the ADDED light and
  // no-bloom pixels stay untouched (== Android CpuEffects.bloom tail; no trailing dissolve).
  // Android screens s2l[] values in linear too, so this is the one grade kernel with NO sRGB
  // round-trip: both __samples stay in the working-LINEAR space, matching Android exactly.
  private static let bloomScreenSource = """
  kernel vec4 bloomScreen(__sample base, __sample bloomL, float amount){
    vec3 b = clamp(base.rgb, 0.0, 1.0);
    vec3 g = clamp(bloomL.rgb, 0.0, 1.0) * amount;
    return vec4(1.0 - (1.0 - b) * (1.0 - g), base.a);
  }
  """

  // (#28) Vignette — Android CpuEffects.applyGrainVignette port: normalized-radius smoothstep
  // falloff MULTIPLIED in sRGB. `nd = dist/halfDiagonal` (corner = 1.0), `out = c_srgb *
  // (1 - amount * smoothstep(0.55, 1.0, nd))` — at amount=1 corners go fully black, exactly
  // like Android. Replaces CIVignetteEffect, whose radius 0.72*max(w,h) exceeded the corner
  // distance at 16:9 (corners never reached full falloff) and whose intensity curve runs in
  // Apple's linear working space, not Android's sRGB multiply. Encode/decode like `whiten`.
  private static let vignetteSource = ciklHelpers + """
  kernel vec4 vignette(__sample s, vec2 center, float invHalfDiag, float amount){
    float nd = distance(destCoord(), center) * invHalfDiag;
    float v = 1.0 - amount * smoothstep(0.55, 1.0, nd);
    return vec4(srgb2lin(lin2srgb(s.rgb) * v), s.a);
  }
  """

  // Bilateral frequency-separation skin low-pass (§4.3 / §10) — a general CIKernel PORT of
  // Android's `CpuEffects.lowpass`: 3 rings × 8 directions, radii scaled by faceWidthPx
  // (×{0.012,0.028,0.050}, clamped), luma weight exp(-|Δlum|·8) and ring weights {1,0.6,0.35},
  // all in sRGB to match Android's byte math. Returns the PURE low-pass (#30) — exactly like
  // Android's `lowpass` writes a pure average — so ONE pass can feed both the skinSmoothBlend
  // kernel (which owns the td recombine + amount·skinWeight·blemish blend) and claritySigned
  // (#18), mirroring Android's shared-lp dataflow in gradeRgb. Makes the iOS smoothing
  // OPERATOR match Android (CINoiseReduction is the documented "plastic" tell), not just the
  // slider value. `useBilateralSmooth` now defaults ON (#29); the known residual vs Android
  // is its expW table's integer |Δlum| quantization (≤1/255 step) vs this continuous exp.
  private static let skinLowpassSource = ciklHelpers + """
  vec4 tap(sampler src, vec2 p, float lum0, float ringW){
    // Clamp the tap to the source extent (pixel centers): outside taps read
    // transparent black and would drag the low-pass toward black within an
    // outer-ring radius (up to 40px) of every frame edge. == Android lowpass's
    // neighbor-coordinate clamp (CpuEffects.kt).
    vec2 org = samplerOrigin(src);
    p = clamp(p, org + 0.5, org + samplerSize(src) - 0.5);
    vec3 s = lin2srgb(sample(src, samplerTransform(src, p)).rgb);
    float sl = dot(s, vec3(0.299, 0.587, 0.114));
    float wgt = exp(-abs(sl - lum0) * 8.0) * ringW;
    return vec4(s * wgt, wgt);
  }
  kernel vec4 skinLowpass(sampler src, float fwpx, float sm, float fullRings, float ringCap){
    vec2 dc = destCoord();
    vec3 c0 = lin2srgb(sample(src, samplerCoord(src)).rgb);
    float lum0 = dot(c0, vec3(0.299, 0.587, 0.114));
    // Integer (floored) radii == Android `(fwpx*k).toInt().coerceIn(...)` so the tap grid aligns.
    float r1 = (fwpx > 1.0) ? clamp(floor(fwpx * 0.012), 1.0, 24.0) : 2.0;
    float r2 = (fwpx > 1.0) ? clamp(floor(fwpx * 0.028), 2.0, 32.0) : 5.0;
    float r3 = (fwpx > 1.0) ? clamp(floor(fwpx * 0.050), 3.0, 40.0) : 9.0;
    // Adaptive ring count == Android RING_DROP3_BELOW(0.25)/RING_DROP2_BELOW(0.55): drop the
    // lightly-weighted outer rings at low smoothing so the operator matches Android tap-for-tap.
    // (#12/#18) fullRings (clarity consumes this low-pass) forces all 3 rings == Android's
    // fullRings guard: clarity's local-contrast band is independent of the smoothing slider.
    // ringCap == Android smoothingRingCap: the degrade ladder COARSENS the bilateral
    // (2 rings at L2, 1 at L3+) instead of swapping the operator — applied after the
    // fullRings force, exactly like Android's `min(smRings, smoothingRingCap)`.
    float rings = (fullRings > 0.5) ? 3.0 : ((sm < 0.25) ? 1.0 : ((sm < 0.55) ? 2.0 : 3.0));
    rings = min(rings, clamp(ringCap, 1.0, 3.0));
    vec4 acc = vec4(c0, 1.0); // center weight 1 (== Android sumR=cr, wsum=1)
    // 8 directions: axis + diagonal, mirroring Android DIRX/DIRY.
    for (int ring = 0; ring < 3; ring++) {
      float rad = (ring == 0) ? r1 : (ring == 1) ? r2 : r3;
      // ring weight, zeroed when this ring is dropped (rw=0 ⇒ taps add 0 to num+den).
      float rw  = ((ring == 0) ? 1.0 : (ring == 1) ? 0.6 : 0.35) * step(float(ring) + 0.5, rings);
      acc += tap(src, dc + vec2( rad, 0.0), lum0, rw);
      acc += tap(src, dc + vec2(-rad, 0.0), lum0, rw);
      acc += tap(src, dc + vec2(0.0,  rad), lum0, rw);
      acc += tap(src, dc + vec2(0.0, -rad), lum0, rw);
      acc += tap(src, dc + vec2( rad,  rad), lum0, rw);
      acc += tap(src, dc + vec2(-rad,  rad), lum0, rw);
      acc += tap(src, dc + vec2( rad, -rad), lum0, rw);
      acc += tap(src, dc + vec2(-rad, -rad), lum0, rw);
    }
    vec3 lp = acc.rgb / acc.a;
    // PURE low-pass out (== Android's `lowpass` dst) — the td freq-sep recombine now lives
    // in skinSmoothBlend so the blemish mask sees the pure-lp high-freq basis (#30).
    return vec4(srgb2lin(lp), 1.0);
  }
  """

  // (WS4.1/#18) Signed freq-sep clarity recombine — Android CpuEffects.gradeRgb's
  // `rf += (orig − lp)·cl` in sRGB, applied to the RUNNING value: `base` is the
  // post-smoothing-blend image, `o` the PRE-smooth original and `l` the ONE shared
  // PURE bilateral low-pass of that original (Android computes a single `lowpass`
  // that feeds both smoothing and clarity — the high-freq band comes from the
  // ORIGINAL pixels, so positive cl restores real pore detail even at high
  // smoothing instead of re-sharpening the smoothed image). base == o when
  // smoothing is off, which reduces to `out = orig + (orig − lp)·cl` (the
  // claritySigned01 parity contract). Clamped like Android's final byte clamp.
  private static let claritySignedSource = ciklHelpers + """
  kernel vec4 claritySigned(__sample base, __sample o, __sample l, float cl){
    vec3 bs = lin2srgb(base.rgb);
    vec3 os = lin2srgb(o.rgb);
    vec3 ls = lin2srgb(l.rgb);
    vec3 c = clamp(bs + (os - ls) * cl, 0.0, 1.0);
    return vec4(srgb2lin(c), base.a);
  }
  """

  // (F.3) Mask-normalized background blur, step 1: premultiply the frame by the
  // inverse person mask and carry (1 − mask) in ALPHA — ONE CIGaussianBlur then
  // blurs premul rgb + inverse mask together (CoreImage blurs premultiplied
  // components linearly), and bgNormalize divides them back out. The blur runs in
  // LINEAR light like the existing whole-frame path (Android blurs sRGB bytes —
  // the same pre-existing blur-space divergence as the plain blur).
  private static let bgPremulSource = """
  kernel vec4 bgPremul(__sample s, __sample m){
    float inv = 1.0 - m.r;
    return vec4(s.rgb * inv, inv);
  }
  """

  // (F.3) step 2: out = blurred_premul / blurred_inverse — background-only blur,
  // so person colors never bleed into the ring. Below invMin (normBlurInvMin ==
  // Android NORM_BLUR_INV_MIN) the quotient is meaningless (~all-person region):
  // output the SHARP original — the blend mask is ~person there so the background
  // sample is invisible (Android falls back to its plain blurred sample instead;
  // documented asymmetry, hidden by the blend).
  private static let bgNormalizeSource = """
  kernel vec4 bgNormalize(__sample b, __sample orig, float invMin){
    float use = step(invMin, b.a);
    vec3 c = clamp(b.rgb / max(b.a, invMin), 0.0, 1.0); // max(): no 0-div NaN to leak through mix
    return vec4(mix(orig.rgb, c, use), 1.0);
  }
  """

  // (F.6) Background dim (portrait-relight-lite) in sRGB (== Android byte math):
  // out = mix(c, luma601, desat·amount) · (1 − darken·amount). Runs only on the
  // blend's BACKGROUND input — the person side is untouched. MIRROR Android
  // BackgroundBlur.dimBg (+ DIM_DESAT/DIM_DARKEN passed as the named args).
  private static let bgDimSource = ciklHelpers + """
  kernel vec4 bgDim(__sample s, float amount, float desat, float darken){
    vec3 c = lin2srgb(s.rgb);
    float yl = dot(c, vec3(0.299, 0.587, 0.114));
    vec3 d = mix(c, vec3(yl), desat * amount) * (1.0 - darken * amount);
    return vec4(srgb2lin(d), s.a);
  }
  """

  // (F.2) Joint-bilateral 4-tap mask upsample — replaces the plain affine scale of
  // the low-res mask to frame size: the 4 bilinear taps are reweighted by
  // exp(-|Δluma|·k) against the FRAME's sRGB luma (k == Android
  // JOINT_UPSAMPLE_LUMA_K, on 0..1 luma), so hair edges snap to the real image
  // edge instead of blooming across it. Android weights against the same frame
  // luma point-sampled at each mask texel's frame center; here the tap's frame
  // position is sampled directly (tap / (sx,sy)). sx/sy = mask px per frame px.
  // Weight collapse → plain bilinear; kernel-compile failure → affine scale.
  private static let jointUpsampleSource = ciklHelpers + """
  float frameLuma(sampler img, vec2 p){
    vec2 org = samplerOrigin(img);
    p = clamp(p, org + 0.5, org + samplerSize(img) - 0.5);
    return dot(lin2srgb(sample(img, samplerTransform(img, p)).rgb), vec3(0.299, 0.587, 0.114));
  }
  float maskTap(sampler mask, vec2 p){
    vec2 org = samplerOrigin(mask);
    p = clamp(p, org + 0.5, org + samplerSize(mask) - 0.5);
    return sample(mask, samplerTransform(mask, p)).r;
  }
  kernel vec4 jointUpsample(sampler mask, sampler img, float sx, float sy, float k){
    vec2 dc = destCoord();
    vec2 s = vec2(sx, sy);
    vec2 f = dc * s - 0.5;
    vec2 b = floor(f);
    vec2 a = f - b;
    vec2 t00 = b + 0.5;
    vec2 t10 = t00 + vec2(1.0, 0.0);
    vec2 t01 = t00 + vec2(0.0, 1.0);
    vec2 t11 = t00 + vec2(1.0, 1.0);
    float m00 = maskTap(mask, t00);
    float m10 = maskTap(mask, t10);
    float m01 = maskTap(mask, t01);
    float m11 = maskTap(mask, t11);
    float lp = frameLuma(img, dc);
    float w00 = (1.0 - a.x) * (1.0 - a.y) * exp(-abs(frameLuma(img, t00 / s) - lp) * k);
    float w10 = a.x * (1.0 - a.y) * exp(-abs(frameLuma(img, t10 / s) - lp) * k);
    float w01 = (1.0 - a.x) * a.y * exp(-abs(frameLuma(img, t01 / s) - lp) * k);
    float w11 = a.x * a.y * exp(-abs(frameLuma(img, t11 / s) - lp) * k);
    float ws = w00 + w10 + w01 + w11;
    float v;
    if (ws > 1e-4) {
      v = (m00 * w00 + m10 * w10 + m01 * w01 + m11 * w11) / ws;
    } else {
      float top = m00 + (m10 - m00) * a.x;
      float bot = m01 + (m11 - m01) * a.x;
      v = top + (bot - top) * a.y;
    }
    return vec4(v, v, v, 1.0);
  }
  """

  /// Compiles the custom skin-mask CIColorKernels once (capture thread). On a CIKL
  /// compile failure the kernels stay nil and callers fall back to the legacy
  /// whole-frame behavior (and skin-tone is skipped), so a kernel bug can never
  /// break video.
  private let kernelLock = NSLock()
  private func ensureKernels() {
    if kernelsBuilt { return }
    kernelLock.lock(); defer { kernelLock.unlock() } // serialises the background pre-warm with the capture thread
    if kernelsBuilt { return }
    skinSmoothKernel = CIKernel(source: Self.skinSmoothSource)
    skinToneKernel = CIColorKernel(source: Self.skinToneSource)
    skinShiftKernel = CIColorKernel(source: Self.skinShiftSource)
    whitenKernel = CIColorKernel(source: Self.whitenSource)
    lutBlendKernel = CIColorKernel(source: Self.lutBlendSource)
    grainKernel = CIKernel(source: Self.grainSource)
    bloomBrightKernel = CIColorKernel(source: Self.bloomBrightSource) // (#27/R2)
    bloomScreenKernel = CIColorKernel(source: Self.bloomScreenSource) // (#27)
    vignetteKernel = CIColorKernel(source: Self.vignetteSource) // (#28)
    // (WS5) Always compile the bilateral low-pass so useBilateralSmooth can be flipped
    // live from the diagnostics screen (one-time cost at first effect use).
    skinLowpassKernel = CIKernel(source: Self.skinLowpassSource)
    claritySignedKernel = CIColorKernel(source: Self.claritySignedSource) // (WS4.1)
    bgPremulKernel = CIColorKernel(source: Self.bgPremulSource)       // (F.3)
    bgNormalizeKernel = CIColorKernel(source: Self.bgNormalizeSource) // (F.3)
    bgDimKernel = CIColorKernel(source: Self.bgDimSource)             // (F.6)
    jointUpsampleKernel = CIKernel(source: Self.jointUpsampleSource)  // (F.2)
    // Set AFTER all kernel stores (review fix): a second thread that sees
    // kernelsBuilt==true must also see every kernel reference it implies.
    kernelsBuilt = true
    if skinSmoothKernel == nil || skinToneKernel == nil || skinShiftKernel == nil || whitenKernel == nil {
      utdLog("[UtdVideoFx] skin blend kernel compile failed → whole-frame fallback")
    }
    if lutBlendKernel == nil { utdLog("[UtdVideoFx] lutBlend kernel compile failed → dissolve fallback") }
    if grainKernel == nil { utdLog("[UtdVideoFx] grain kernel compile failed → CIRandomGenerator fallback") }
    if bloomBrightKernel == nil || bloomScreenKernel == nil {
      utdLog("[UtdVideoFx] bloom kernels compile failed → contrast-crush/dissolve fallback")
    }
    if vignetteKernel == nil { utdLog("[UtdVideoFx] vignette kernel compile failed → CIVignetteEffect fallback") }
    if Self.useBilateralSmooth && skinLowpassKernel == nil {
      utdLog("[UtdVideoFx] skinLowpass kernel compile failed → CINoiseReduction fallback")
    }
    if bgPremulKernel == nil || bgNormalizeKernel == nil {
      utdLog("[UtdVideoFx] bg normalize kernels compile failed → plain whole-frame blur fallback")
    }
    if bgDimKernel == nil { utdLog("[UtdVideoFx] bgDim kernel compile failed → dim disabled") }
    if jointUpsampleKernel == nil {
      utdLog("[UtdVideoFx] jointUpsample kernel compile failed → affine mask scale fallback")
    }
  }

  /// Sample skin chroma from reliable mid-face landmarks in the PRE-grade [buffer]
  /// (BGRA, sRGB) and EMA it into the adaptive skin-mask center (2.1a). Implausible
  /// samples (deep shadow / blown highlight) are dropped; needs >=3 valid points to
  /// update. Mirrors Android CpuEffects.updateSkinChroma. Capture thread only.
  private func updateSkinChroma(from buffer: CVPixelBuffer, snapshot snap: FaceLandmarks.Snapshot) {
    CVPixelBufferLockBaseAddress(buffer, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
    guard let base = CVPixelBufferGetBaseAddress(buffer) else { return }
    let w = CVPixelBufferGetWidth(buffer)
    let h = CVPixelBufferGetHeight(buffer)
    let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
    let px = base.assumingMemoryBound(to: UInt8.self)
    var sumCb: Float = 0, sumCr: Float = 0, cnt = 0
    var lumas = [Float](); lumas.reserveCapacity(Self.skinSample.count)
    for idx in Self.skinSample {
      let li = 2 * idx
      if li + 1 >= snap.xy.count { continue }
      let sx = Int(snap.xy[li] * Float(w))
      let sy = Int(snap.xy[li + 1] * Float(h))
      if sx < 0 || sx >= w || sy < 0 || sy >= h { continue }
      let p = sy * rowBytes + sx * 4
      let b = Float(px[p + 0]) / 255.0 // 32BGRA: B,G,R,A in memory order
      let g = Float(px[p + 1]) / 255.0
      let r = Float(px[p + 2]) / 255.0
      let yl = 0.299 * r + 0.587 * g + 0.114 * b
      // Luma band (3.1): include darker pixels than the chroma gate accepts.
      if yl > 0.03 && yl < 0.995 { lumas.append(yl) }
      if yl < 0.10 || yl > 0.97 { continue } // chroma: skip deep shadow / blown highlight
      sumCb += (b - yl) * 0.564 + 0.5
      sumCr += (r - yl) * 0.713 + 0.5
      cnt += 1
    }
    // Per-face luma percentiles → EMA band (3.1). Tied to skinChromaAdaptive's init/EMA cadence.
    if lumas.count >= 3 {
      lumas.sort()
      let lo = lumas[Int(0.2 * Float(lumas.count - 1))]
      let hi = lumas[Int(0.8 * Float(lumas.count - 1))]
      if !skinChromaAdaptive { skinYLoAdaptive = lo; skinYHiAdaptive = hi }
      else { skinYLoAdaptive += (lo - skinYLoAdaptive) * 0.1; skinYHiAdaptive += (hi - skinYHiAdaptive) * 0.1 }
    }
    if cnt < 3 { return }
    let mcb = sumCb / Float(cnt), mcr = sumCr / Float(cnt)
    if !skinChromaAdaptive {
      skinCbAdaptive = mcb; skinCrAdaptive = mcr; skinChromaAdaptive = true
    } else {
      skinCbAdaptive += (mcb - skinCbAdaptive) * 0.1
      skinCrAdaptive += (mcr - skinCrAdaptive) * 0.1
    }
  }

  /// Drop the adaptive sample (face loss) → next frame uses the fixed window. */
  private func clearSkinChroma() { skinChromaAdaptive = false }

  // MARK: - ExternalVideoProcessingDelegate

  /// Runs `body` under the lock that guards onFrame's reads of the
  /// faceEffects overlay config (hasActiveEffect + draw). The plugin's
  /// applyState (main thread) uses this so reassigning a non-atomic UIColor?/
  /// String can't race the capture thread mid-read and over-release it
  /// (EXC_BAD_ACCESS). Keep asset decode (file I/O) OUTSIDE this closure — it must
  /// not stall the capture thread.
  func withConfigLock(_ body: () -> Void) {
    lock.lock(); defer { lock.unlock() }
    body()
  }

  /// Copies every plugin-written FaceEffects config field into the draw
  /// twins. MUST be called with `lock` held — it pairs with applyState's
  /// withConfigLock writes, and the ARC retain of each UIColor/CGImage happening
  /// under the lock is exactly what removes the M2 over-release hazard while the
  /// per-pixel work runs unlocked. Cheap: ~45 scalar stores + a dozen refcounts.
  /// suppressShimmer is NOT copied — it's capture-thread degrade state set fresh
  /// each frame on the twin. KEEP IN SYNC with UtdVideoEffectsPlugin.applyState.
  private func syncDrawConfigLocked() {
    let fx = faceEffects, d = drawFx
    d.eyeColor = fx.eyeColor
    d.eyeColorOpacity = fx.eyeColorOpacity
    d.lipstick = fx.lipstick
    d.lipstickOpacity = fx.lipstickOpacity
    d.lipFinish = fx.lipFinish
    d.lipStyle = fx.lipStyle
    d.eyeshadow = fx.eyeshadow
    d.eyeshadowOpacity = fx.eyeshadowOpacity
    d.eyeshadowColor2 = fx.eyeshadowColor2
    d.eyeshadowShimmer = fx.eyeshadowShimmer
    d.blush = fx.blush
    d.blushOpacity = fx.blushOpacity
    d.brows = fx.brows
    d.browOpacity = fx.browOpacity
    d.eyeliner = fx.eyeliner
    d.eyelinerOpacity = fx.eyelinerOpacity
    d.eyelinerStyle = fx.eyelinerStyle
    d.contour = fx.contour
    d.highlight = fx.highlight
    d.teethWhitening = fx.teethWhitening
    d.eyeBrightening = fx.eyeBrightening
    d.underEyeBrightening = fx.underEyeBrightening
    d.glasses = fx.glasses
    d.crown = fx.crown
    d.catEars = fx.catEars
    d.sunglasses = fx.sunglasses
    d.flowerCrown = fx.flowerCrown
    d.partyHat = fx.partyHat
    d.bunnyEars = fx.bunnyEars
    d.mustache = fx.mustache
    d.halo = fx.halo
    d.glassesImage = fx.glassesImage
    d.crownImage = fx.crownImage
    d.catEarsImage = fx.catEarsImage
    d.sunglassesImage = fx.sunglassesImage
    d.flowerCrownImage = fx.flowerCrownImage
    d.partyHatImage = fx.partyHatImage
    d.bunnyEarsImage = fx.bunnyEarsImage
    d.mustacheImage = fx.mustacheImage
    d.haloImage = fx.haloImage
    // Batch E: the tint-grader closure (captures immutable cube+fi snapshots) rides
    // the twin copy like every other config ref — the draw pass calls it lock-free.
    d.tintGrader = fx.tintGrader
    // B.2/D mesh-renderer refs (R9): immutable-once-loaded, but the reassignment
    // itself must happen under the lock like every other ref above.
    d.makeupMesh = fx.makeupMesh
    d.makeupDebugTex = fx.makeupDebugTex
    d.lipTexFull = fx.lipTexFull
    d.lipTexOmbre = fx.lipTexOmbre
    d.lipTexBlurred = fx.lipTexBlurred
    d.eyeshadowTex = fx.eyeshadowTex
    d.blushTex = fx.blushTex
    d.browTex = fx.browTex
    d.contourTex = fx.contourTex
    d.highlightTex = fx.highlightTex
  }

  public func onFrame(_ frame: RTCVideoFrame) -> RTCVideoFrame {
    lock.lock()
    let cube = colorCube
    let on = enabled
    let warming = warmupOnly
    var sm = smoothing   // var: adaptive degradation may zero these locals (3.1)
    let wh = whitening
    let bg = backgroundBlur
    // (F.5/F.6/F.7) Background-composite config, snapshotted under the same lock.
    let bgDim = backgroundDim
    let bgAll = noPersonBlurAll
    let bgImg = backgroundImage
    let fi = filterIntensity
    var gl = glow
    var gr = grain
    let vg = vignette
    let td = textureDetail
    let cl = clarity
    let sk = skinAmount
    // skinToneShift/segSkin/poseTracking are written by applyState under this same
    // lock — snapshot them here too (they were read unlocked, and skinToneShift a
    // second time mid-chain, so one setEffects could be observed half-applied
    // within a single frame).
    let shift = skinToneShift
    let segSkinOn = segSkin
    let poseActive = poseTracking
    let skinC = skinCubeFilter
    let bgC = bgCubeFilter
    // M2: copy the overlay config into the capture-thread-private draw twins under
    // the same lock applyState writes it under, so a concurrent setEffects can't
    // over-release a UIColor?/String mid-read — the multi-ms per-pixel draw below
    // then runs from the twins with NO lock held.
    syncDrawConfigLocked()
    lock.unlock()
    let skinActive = sk > 0 && skinC != nil && bgC != nil // dual-LUT skin tone (0.4)
    let shiftActive = shift != 0 // 3.3 skin-tone hue shift
    // Evaluated on the twins (capture-thread-private, just synced) so the draw
    // uses exactly the config it was gated on;
    // slider-EMA residuals (a just-released slider keeps the warp running until
    // its EMA decays to exactly 0 — 4.3).
    let makeupActive = drawFx.hasCpuEffect() // CPU-painted effects only (accessories / fallbacks); lipstick + makeup are GPU
    let lipstickActive = drawFx.lipstick != nil
    let gpuMakeupActive = drawFx.hasGpuMakeup() && makeupGpu.isReady
    let faceActive = makeupActive || lipstickActive || gpuMakeupActive // any of them needs landmark inference
    // (WS3.2) Pose tracking has no pixel effect of its own but needs the detection
    // buffer built each cycle, so it keeps the pipeline active on its own.
    // (F.6/F.7) dim / a background image keep the pipeline active blur-less too.
    let bgFxActive = bg > 0 || bgDim > 0 || bgImg != nil
    guard on, cube != nil || sm > 0 || wh > 0 || bgFxActive || gl > 0 || gr > 0 || vg > 0 || cl != 0 || skinActive || shiftActive || faceActive || poseActive
    else { return frame }
    frameCounter &+= 1

    // Decay the warp slider EMAs once per frame regardless of face/degrade state, so a
    // released slider always reaches 0 and stops the warp + detection (4.3 hardening).

    // Adaptive frame-budget degradation (3.1): shed the least-important work the
    // PREVIOUS frame flagged as over-budget. On iOS, zeroing the LOCAL gl/gr
    // before the graph is built omits those CI nodes entirely (the user's @objc
    // properties are untouched). Skip order: 2 shimmer+bloom/grain + bilateral
    // ring-cap 2, 3 ring-cap 1 (smoothing COARSENS, never deletes — the degrade
    // ladder must never delete the look), 4 +warp (L1 sheds nothing since the
    // 2026-07-05 shimmer move). Level 0 = full quality (no regression).
    let frameStart = CACurrentMediaTime()
    // (H.b) fps-relative budgets: EMA the real capture cadence from successive frame
    // timestamps (delta clamped 10..100ms so a camera stall/gap can't fling the EMA),
    // then derive this frame's dynamic budget/recover from the 30fps const ratios.
    let capTsMs = Int64(frame.timeStampNs / 1_000_000)
    if lastCaptureTsMs != 0 {
      let d = min(max(Double(capTsMs - lastCaptureTsMs), Self.captureDeltaMinMs),
                  Self.captureDeltaMaxMs)
      captureEmaMs += (d - captureEmaMs) * Self.captureEmaAlpha
    }
    lastCaptureTsMs = capTsMs
    statsLock.lock() // published: perfSnapshot reads dyn* on the platform thread
    dynFrameMs = min(max(captureEmaMs, Self.dynFrameMinMs), Self.dynFrameMaxMs)
    dynBudgetMs = dynFrameMs * (Self.budgetMs / Self.frameMs)
    dynRecoverMs = dynFrameMs * (Self.recoverMs / Self.frameMs)
    statsLock.unlock()
    // (H.c) per-stage timing scratch: zeroed so stages skipped this frame fold 0.
    for i in 0..<Self.stageCount { stageScratchMs[i] = 0 }
    let lvl = max(degradeLevel, tierFloorLevel) // dynamic level floored by the device tier (3.3)
    if lvl >= 2 { gl = 0; gr = 0 }
    // (2026-07-05) Shimmer shed moved L1 → L2 (MIRROR Android): L1 fired on the mildest
    // pressure and every mid device lost eyeshadow sparkle permanently (makeup read flat).
    drawFx.suppressShimmer = lvl >= 2
    // A.3: frame-exact landmarks make the mask-stability EMA pure harm — gate it.
    // Capture-thread state like suppressShimmer (not part of the config twin copy).
    drawFx.trackingSync = faceLandmarks.syncActive()
    // R2/E mesh-makeup degrade levers (MIRROR Android EffectsVideoProcessor):
    // soft layers get COARSER under load, never disappear.
    drawFx.softStep = lvl >= 4 ? 3 : (lvl >= 1 || deviceTier <= 1 ? 2 : 1)
    drawFx.meshLowFx = lvl >= 3
    // Detection cadence (3.2): throttle MediaPipe dispatch under pressure (the tier stride
    // floors it). predicted() hides the staleness; stride 1 at level 0 == before.
    let detectStride = max(tierStride, Self.strideForLevel(lvl))
    let detectThisFrame = detectStride <= 1 || frameCounter % detectStride == 0

    // Source pixel buffer. Device camera frames are RTCCVPixelBuffer (zero-copy
    // into CIImage). The simulator / software path delivers RTCI420Buffer — we
    // pass those through unmodified (the simulator is not the production path; a
    // YUV→BGRA conversion can be added later if simulator effects are needed).
    guard let cv = frame.buffer as? RTCCVPixelBuffer else { return frame }
    let srcPixelBuffer = cv.pixelBuffer
    let w = CVPixelBufferGetWidth(srcPixelBuffer)
    let h = CVPixelBufferGetHeight(srcPixelBuffer)

    // Dispatch async MediaPipe detection (never blocks this thread). MPImage's
    // CVPixelBuffer path requires 32BGRA, but camera frames are biplanar YUV — so
    // convert the source into a BGRA scratch buffer first. Only do that work when
    // a detector is actually idle (matches the Android `!isBusy()` gate).
    // (#75) The color grade itself consumes face data (faceW-scaled bilateral/clarity
    // radii + adaptive skin chroma), so a color-only session (e.g. smoothing with
    // makeup off) must still dispatch face detection — WITHOUT enabling overlay
    // drawing (makeupActive/false keep gating that). Also keeps the snapshot
    // fresh, so the skin-chroma consumer below can't sample a permanently stale pose
    // after face effects are switched off. MIRROR Android EffectsVideoProcessor's
    // `doColorFace = doColor && (needsSkinMask() || smoothing > 0)` (#33 fix).
    let colorNeedsFace = sm > 0 || skinActive || shiftActive || wh > 0 || cl != 0
    // (2026-07-05 device-lag fix) FACE detection is exempt from the stride throttle:
    // drop-don't-queue (isBusy) already self-paces dispatch at the detector's real
    // latency, while the stride multiplied that latency into visible landmark staleness
    // (makeup detached during head motion). Seg + pose keep the stride: their consumers
    // tolerate staleness far better. At the TOP degrade level (L4, everything else
    // already shed) face rejoins the stride — the ladder's last-resort lever over
    // inference contention. MIRROR Android EffectsVideoProcessor.
    // (Device-report fix) Face detection is stride-exempt at EVERY level now, L4
    // included — the L4 stride manufactured 100ms landmark staleness on exactly
    // the devices that live at L4 (the makeup trail). MIRROR Android.
    let needFace = (faceActive || colorNeedsFace) && !faceLandmarks.isBusy() && faceLandmarks.readyOrWarm()
    // 3.2: the segmenter also runs when the face-skin gate is on AND a skin effect is active.
    let segSkinNeeded = segSkinOn && (sm > 0 || skinActive || shiftActive)
    segmenter.setFaceSkinEnabled(segSkinNeeded)
    let needSeg = (bgFxActive || segSkinNeeded) && !segmenter.isBusy() && detectThisFrame
    // (WS3.2) Pose is the least-critical detector: shed entirely at the top degrade
    // level (it shares the stride throttle with face/seg below that).
    let needPose = poseActive && lvl < 4 && !poseLandmarks.isBusy() && detectThisFrame
    var preGradeBGRA: CVPixelBuffer?
    faceLandmarks.lastSyncMs = 0 // per-frame: set by detectSync when sync ran this frame
    var stageT = CACurrentMediaTime() // (H.c) detectFill: buffer fill + dispatch (incl. sync inference)
    var dbgT = CACurrentMediaTime()
    if needFace || needSeg || needPose, let bgra = detectionBuffer(from: srcPixelBuffer) {
      dbgFold(0, (CACurrentMediaTime() - dbgT) * 1000.0); dbgT = CACurrentMediaTime()
      preGradeBGRA = bgra
      let ts = max(lastDetectTs + 1, Int(frame.timeStampNs / 1_000_000))
      lastDetectTs = ts
      let deg = ((Int(frame.rotation.rawValue) % 360) + 360) % 360
      if needFace {
        // A.1 frame-exact tracking: when the sync policy allows, run the landmarker
        // synchronously (VIDEO mode) right here so THIS frame's draw pass composites
        // with its own landmarks — the structural fix for the makeup trail. The
        // budget guard + auto-fallback latch live inside detectSync; it returns
        // false when the provider is (still) built async — dispatch async as before.
        // (!isBusy in needFace keeps a mode transition off an in-flight async input.)
        let orient = Self.orientation(forDegrees: deg)
        if !faceLandmarks.syncDesired() ||
            !faceLandmarks.detectSync(bgra, timestampMs: ts, orientation: orient, rotationDegrees: deg) {
          faceLandmarks.detect(bgra, timestampMs: ts, orientation: orient, rotationDegrees: deg)
        }
      }
      dbgFold(1, (CACurrentMediaTime() - dbgT) * 1000.0); dbgT = CACurrentMediaTime()
      if needSeg {
        // (WS3.1) Pass the frame orientation so sideways (portrait) frames are
        // segmented upright; the segmenter records the rotation for consumer
        // orient-back mapping.
        segmenter.detect(bgra, timestampMs: ts,
                         orientation: Self.orientation(forDegrees: deg), rotationDegrees: deg)
      }
      dbgFold(2, (CACurrentMediaTime() - dbgT) * 1000.0); dbgT = CACurrentMediaTime()
      if needPose {
        poseLandmarks.detect(bgra, timestampMs: ts,
                             orientation: Self.orientation(forDegrees: deg), rotationDegrees: deg)
      }
    }
    stageScratchMs[Self.stageDetectFill] = (CACurrentMediaTime() - stageT) * 1000.0

    // Adaptive per-face skin-chroma center (2.1a): when the skin mask is consumed and a
    // face is tracked, sample mid-face skin tone from the PRE-grade detection buffer and
    // EMA it into the kernels' (cb0,cr0); revert to the fixed window on face loss. Mirrors
    // Android (sampled pre-grade, NOT the post-grade output). No fresh detect buffer this
    // frame (detector busy) → keep the last EMA.
    if colorNeedsFace { // (#75) same consumers the detect gate above dispatches for
      if let snap = faceLandmarks.snapshot(), snap.count >= 478 {
        if let bgra = preGradeBGRA { updateSkinChroma(from: bgra, snapshot: snap) }
      } else {
        clearSkinChroma()
      }
    }
    let useCb = skinChromaAdaptive ? skinCbAdaptive : Self.skinCb
    let useCr = skinChromaAdaptive ? skinCrAdaptive : Self.skinCr
    let useTolCb = skinChromaAdaptive ? Self.skinTolCbAdaptive : Self.skinTolCb
    let useTolCr = skinChromaAdaptive ? Self.skinTolCrAdaptive : Self.skinTolCr
    // 3.1 per-face luma gate args (inert unless adaptive): floor in-band dark-skin coverage.
    let useYLo = skinChromaAdaptive ? skinYLoAdaptive : 0
    let useYHi = skinChromaAdaptive ? skinYHiAdaptive : 0
    let useFloorW: Float = skinChromaAdaptive ? Self.lumaGateFloor : 0

    // Effect chain — canonical order: grade (smoothing → clarity → skinTone →
    // LUT(×intensity) → whitening) → background blur → [render] → makeup → warp →
    // color-post tail (bloom → grain → vignette) as a SECOND CI pass over the
    // composed buffer (#15/#16/#48 — MIRROR Android EffectsVideoProcessor). The
    // color-post tail is what makes a flat LUT read as a "TikTok" beauty filter.
    let frameRect = CGRect(x: 0, y: 0, width: w, height: h)
    // One-time DIAGNOSTIC (red / "reversed" colour bug). Dumps the source buffer's pixel
    // format + colour attachments AND the DECODED centre-pixel RGB (after CoreImage's
    // YUV→RGB). The cast can't be settled from code alone — point the camera at a strongly
    // RED object, run once, and read the log:
    //   • centre shows high B + low R → channels are SWAPPED (R↔B) on the OUTPUT path, not
    //     a decode issue; a colour-space override won't help (fix the output byte order).
    //   • centre shows plausible RGB but the screen is tinted → it's the YUV decode
    //     (BT.601 vs 709 / video vs full range) or the output colour-space tag.
    //   • attachments all nil → CoreImage GUESSED the matrix; that guess is the suspect.
    // Paste this line back to pin the exact fix.
    if !loggedSrcInfo {
      loggedSrcInfo = true
      let f = CVPixelBufferGetPixelFormatType(srcPixelBuffer)
      let cc = String(bytes: [UInt8((f >> 24) & 0xff), UInt8((f >> 16) & 0xff),
                              UInt8((f >> 8) & 0xff), UInt8(f & 0xff)], encoding: .ascii) ?? "\(f)"
      let mat = CVBufferGetAttachment(srcPixelBuffer, kCVImageBufferYCbCrMatrixKey, nil)?.takeUnretainedValue()
      let prim = CVBufferGetAttachment(srcPixelBuffer, kCVImageBufferColorPrimariesKey, nil)?.takeUnretainedValue()
      let tf = CVBufferGetAttachment(srcPixelBuffer, kCVImageBufferTransferFunctionKey, nil)?.takeUnretainedValue()
      // Sample one decoded pixel from the centre of the frame (RGBA, sRGB) so a channel
      // swap is visible directly in the numbers, not just inferable from the attachments.
      var rgba = [UInt8](repeating: 0, count: 4)
      ciContext.render(CIImage(cvPixelBuffer: srcPixelBuffer), toBitmap: &rgba, rowBytes: 4,
                       bounds: CGRect(x: CGFloat(w / 2), y: CGFloat(h / 2), width: 1, height: 1),
                       format: .RGBA8, colorSpace: sRGB)
      lock.lock() // (WS5) surfaced via getDebugInfo; guarded — Array is refcounted COW
      lastCentreRgba = rgba.map { Int($0) }
      lock.unlock()
      utdLog("[UtdVideoFx] DIAG src fmt=\(cc) ycbcrMatrix=\(String(describing: mat)) " +
             "primaries=\(String(describing: prim)) transfer=\(String(describing: tf)) " +
             "centreDecodedRGBA(sRGB)=\(rgba[0]),\(rgba[1]),\(rgba[2]),\(rgba[3])")
    }
    // Let CoreImage use the buffer's own colour info (default handling). An explicit
    // sRGB override didn't change the cast and would MIS-read a wide-gamut (P3) camera,
    // so we don't override the source until the diagnostic above says what to set.
    stageT = CACurrentMediaTime() // (H.c) graphBuild: CI filter-chain assembly (lazy → cheap)
    var img = CIImage(cvPixelBuffer: srcPixelBuffer)
    // 3.2 face-skin region gate (default off): a mask that's white on the real face-skin region
    // ∪ the face box (box floors the interior so a weak/stale mask never gates a darker face off).
    // Each skin stage below is composited back over its input through this, so skin effects land
    // only on actual skin. nil → no gating (legacy). Needs on-device dark-tone IoU validation.
    let regionGate: CIImage? = segSkinNeeded ? buildRegionGate(extent: frameRect, w: w, h: h) : nil
    // Landmark face-oval mask (always on): every skin / retouch stage below is composited back
    // through it, so they land ONLY on the face — never on the background, hands, neck or clothes.
    // No face in frame → black mask → these stages do nothing.
    let faceOnly: CIImage? = (sm > 0 || cl != 0 || skinActive || shiftActive || wh > 0)
      ? buildFaceOnlyMask(w, h, extent: frameRect) : nil
    // Face-width-scaled radius (2.2): cheek 234↔454 distance from the latest raw
    // snapshot (0 when no face → legacy fixed radius). Matches Android's snapshot()
    // (not predicted()) for the grade-feeding sample. (WS4.1) Hoisted: feeds both
    // the bilateral smoothing radii and the unified clarity low-pass.
    var faceW: CGFloat = 0
    // (G.a) Face-crop rect for the bilateral low-pass — MIRROR Android
    // EffectsVideoProcessor.setFaceBox + CpuEffects FACE_CROP_MARGIN: landmark bbox
    // (min/max over ALL landmarks) at ×1.4, only when ONLY smoothing consumes the
    // low-pass (sm>0 && cl==0 — clarity reads it globally, forcing a full pass).
    // CI extents are bottom-left-origin, so the top-down landmark Y flips (same
    // convention as faceBoxRect). nil / degenerate → whole-frame as today.
    var smoothFaceCrop: CGRect?
    if sm > 0 || cl != 0 {
      if let snap = faceLandmarks.snapshot(), snap.count >= 478 {
        let dx = Double(snap.xy[2 * 454] - snap.xy[2 * 234]) * Double(w)
        let dy = Double(snap.xy[2 * 454 + 1] - snap.xy[2 * 234 + 1]) * Double(h)
        faceW = CGFloat((dx * dx + dy * dy).squareRoot())
        if sm > 0, cl == 0 {
          var minX = Float.greatestFiniteMagnitude, maxX = -Float.greatestFiniteMagnitude
          var minY = Float.greatestFiniteMagnitude, maxY = -Float.greatestFiniteMagnitude
          for i in 0..<snap.count {
            let x = snap.xy[2 * i], y = snap.xy[2 * i + 1]
            if x < minX { minX = x }; if x > maxX { maxX = x }
            if y < minY { minY = y }; if y > maxY { maxY = y }
          }
          if maxX > minX, maxY > minY {
            let cx = CGFloat(minX + maxX) * 0.5 * CGFloat(w)
            let cyTopDown = CGFloat(minY + maxY) * 0.5 * CGFloat(h)
            let mx = CGFloat(maxX - minX) * 0.5 * CGFloat(w) * Self.faceCropMargin
            let my = CGFloat(maxY - minY) * 0.5 * CGFloat(h) * Self.faceCropMargin
            let cy = CGFloat(h) - cyTopDown // flip into CI space
            smoothFaceCrop = CGRect(x: cx - mx, y: cy - my, width: 2 * mx, height: 2 * my)
          }
        }
      }
    }
    // Degrade no longer swaps the smoothing OPERATOR: at L2+ the bilateral keeps
    // running with its outer rings capped (2 rings at L2, 1 ring at L3+) — MIRROR
    // Android's cpu.smoothingRingCap ladder tap-for-tap. The old lvl>=2 swap to
    // CINoiseReduction (tdArg=0, killing the freq-sep texture re-add) was the
    // documented "plastic" tell arriving as a mid-stream operator pop — permanent
    // on the Budget tier, whose floor IS L2. CINoiseReduction is now reserved for
    // useBilateralSmooth=false or kernel-compile failure.
    let smoothRingCap = lvl >= 3 ? 1 : (lvl >= 2 ? 2 : 3)
    // (#18/#29) ONE shared pure bilateral low-pass of the grade input feeds BOTH the
    // smoothing blend and signed clarity — MIRROR Android gradeRgb's single `lowpass`
    // pass (needLowpass = doSmooth || doClarity); previously clarity re-low-passed the
    // already-smoothed image (wrong operand + a 2x 24-tap cost drift). fullRings ==
    // Android's (#12) guard, forced whenever clarity consumes the low-pass so its band
    // never collapses to 1 ring just because the smoothing slider is low/zero.
    let gradeInput = img // pre-smooth original: clarity's high-freq reference (== Android `rgb`)
    var sharedLp: CIImage?
    let clarityConsumesLp = cl != 0 && Self.useBilateralClarity
    if Self.useBilateralSmooth, sm > 0 || clarityConsumesLp {
      sharedLp = bilateralLowpass(img, smoothing: sm, faceWidthPx: faceW,
                                  fullRings: clarityConsumesLp, ringCap: smoothRingCap,
                                  rect: frameRect, faceCrop: smoothFaceCrop)
    }
    if sm > 0 {
      // Skin-gated smoothing (0.2): smooth only skin pixels (background/hair/clothes
      // stay sharp). The kernel folds the YCbCr skin mask into the blend; on kernel
      // failure fall back to the legacy whole-frame dissolve. (#29/#30) On the bilateral
      // path `ref` is the PURE low-pass and tdArg the real textureDetail (the kernel owns
      // the recombine + pure-lp blemish basis); on the legacy CINoiseReduction path `ref`
      // is the finished smoothed image and tdArg 0 (prior behavior byte-for-byte).
      ensureKernels()
      let preSmooth = img // 3.2 region-gate input
      let smooth = applySkinSmooth(img, amount: sm, textureDetail: td,
                                   faceWidthPx: faceW, rect: frameRect,
                                   ringCap: smoothRingCap,
                                   sharedLowpass: sharedLp)
      let edgeStep = Self.edgeStepPx(faceWidthPx: smoothedFaceWidth(faceW))
      let roiPad = CGFloat(edgeStep) + 1
      if let k = skinSmoothKernel,
         // The gate reads the low-pass up to `edgeStep` away, so the region of interest
         // has to grow by that much or Core Image feeds the taps transparent black at
         // the tile edges and paints a grid of unsmoothed seams across the face.
         let masked = k.apply(extent: img.extent,
                              roiCallback: { _, r in r.insetBy(dx: -roiPad, dy: -roiPad) },
                              arguments: [img, smooth.ref, smooth.tdArg,
                                          useCb, useCr,
                                          useTolCb, useTolCr, sm,
                                          useYLo, useYHi, useFloorW, edgeStep])?
                       .cropped(to: frameRect) {
        img = masked
      } else {
        img = blendWhole(img, smooth.ref, amount: sm, rect: frameRect)
      }
      // (G.b) Facial-feature exclusion: composite the PRE-SMOOTH original back over the
      // smoothed result through a quarter-res lips+brows mesh mask, so high smoothing
      // can't soften lip edges / brow hairs (the chroma+luma gates alone don't protect
      // them). Unconditional when mesh+snapshot exist — product on or off, smoothing
      // must not eat facial structure. nil → today's behavior. MIRROR Android
      // CpuEffects.gradeRgb `s *= 1 − excl/255`.
      if let snap = faceLandmarks.snapshot(), snap.count >= 478,
         let excl = buildSmoothExclMask(snap, w, h) {
        img = exclusionBlend(img, original: preSmooth, mask: excl, rect: frameRect)
      }
      if let rg = regionGate { img = regionBlend(img, original: preSmooth, gate: rg, rect: frameRect) }
      if let fo = faceOnly { img = regionBlend(img, original: preSmooth, gate: fo, rect: frameRect) }
    }
    if cl != 0 {
      let preClarity = img
      img = applyClarity(img, amount: cl, faceWidthPx: faceW, smoothing: sm,
                         rect: frameRect, ringCap: smoothRingCap,
                         original: gradeInput, sharedLowpass: sharedLp)
      if let fo = faceOnly { img = regionBlend(img, original: preClarity, gate: fo, rect: frameRect) }
    }
    if skinActive, let skinF = skinC, let bgF = bgC {
      let preTone = img // 3.2 region-gate input
      // Dual-LUT skin tone (0.4): grade with the skin LUT on skin and the bg LUT
      // elsewhere (feathered by the YCbCr skin mask), dialed by skinAmount. Runs
      // before the main LUT (matches Android's smoothing → skinTone → mainLUT order).
      // On kernel failure the stage is skipped (skin tone simply doesn't apply).
      ensureKernels()
      skinF.setValue(img, forKey: kCIInputImageKey)
      bgF.setValue(img, forKey: kCIInputImageKey)
      if let k = skinToneKernel, let skinG = skinF.outputImage, let bgG = bgF.outputImage,
         let toned = k.apply(extent: img.extent,
                            arguments: [img, skinG, bgG,
                                        useCb, useCr,
                                        useTolCb, useTolCr, sk,
                                        useYLo, useYHi, useFloorW])?
                      .cropped(to: frameRect) {
        img = toned
      }
      // Release this frame's CIImage graph from the long-lived filters: outputImage
      // snapshots its parameters, so nil-ing the input afterward is safe and stops
      // the filters pinning the camera CVPixelBuffer past the frame (capture pools
      // are small; holding one hostage after disable delays its return to AVCapture).
      skinF.setValue(nil, forKey: kCIInputImageKey)
      bgF.setValue(nil, forKey: kCIInputImageKey)
      if let rg = regionGate { img = regionBlend(img, original: preTone, gate: rg, rect: frameRect) }
      if let fo = faceOnly { img = regionBlend(img, original: preTone, gate: fo, rect: frameRect) }
    }
    if shiftActive {
      // 3.3 skin-tone shift: warm/cool the skin via a hue rotation gated by the skin mask,
      // right after the dual-LUT skin tone. dh = hue delta in turns at the chosen max degrees.
      ensureKernels()
      let preShift = img // 3.2 region-gate input
      let dh = Self.skinShiftDeg * shift / 360.0 // `shift` from the locked snapshot
      if let k = skinShiftKernel,
         let shifted = k.apply(extent: img.extent,
                               arguments: [img, useCb, useCr, useTolCb, useTolCr,
                                           useYLo, useYHi, useFloorW, dh])?
                        .cropped(to: frameRect) {
        img = shifted
      }
      if let rg = regionGate { img = regionBlend(img, original: preShift, gate: rg, rect: frameRect) }
      if let fo = faceOnly { img = regionBlend(img, original: preShift, gate: fo, rect: frameRect) }
    }
    if let cube = cube {
      let preCube = img
      cube.setValue(img, forKey: kCIInputImageKey)
      if let o = cube.outputImage {
        // CIColorCube has no opacity — honor filterIntensity by lerping the graded image over
        // the original IN sRGB (matches Android's `r + (pr-r)*fi` byte lerp). The old
        // CIDissolveTransition interpolated in the LINEAR working space → a different mid-tone
        // at partial intensity. Falls back to the dissolve if the kernel didn't compile.
        img = blendLut(preCube, graded: o, fi: fi, rect: frameRect)
      }
      // Release this frame's CIImage graph (see the skin-cube clear above).
      cube.setValue(nil, forKey: kCIInputImageKey)
    }
    if wh > 0 {
      let preWhite = img
      img = applyWhitening(img, amount: wh)
      if let fo = faceOnly { img = regionBlend(img, original: preWhite, gate: fo, rect: frameRect) }
    }
    // (#16) Background composite runs POST-grade: blur the graded pixels instead
    // of grading the blurred ones (a LUT is pointwise-nonlinear, LUT(blur(x)) !=
    // blur(LUT(x))), and the skin gates above keep reading sharp chroma near the
    // person silhouette — MIRROR Android's grade → bgBlur order. An empty mask is
    // consumed under NoPersonPolicy.blurAll (F.5 — everything is background); a
    // missing mask falls to the whole-frame fallback under the same policy.
    if bgFxActive {
      let bgDeg = ((Int(frame.rotation.rawValue) % 360) + 360) % 360
      if let (maskBuffer, maskRot) = segmenter.mask(includeEmpty: bgAll) {
        img = applyBackgroundComposite(img, mask: maskBuffer, maskRotation: maskRot,
                                       amount: bg, dim: bgDim, bgImage: bgImg,
                                       frameRotation: bgDeg)
      } else if bgAll {
        img = fullBackgroundFallback(img, amount: bg, dim: bgDim, bgImage: bgImg,
                                     frameRotation: bgDeg)
      }
    }
    // Face landmarks for this frame, extrapolated to its timestamp so the overlays track
    // the live face. Resolved once: the GPU lipstick stage below and the CPU overlay pass
    // after the render both use it.
    var drawSnap: FaceLandmarks.Snapshot?
    if faceActive {
      let nowMs = Int(frame.timeStampNs / 1_000_000)
      if let snap = faceLandmarks.predicted(nowMs: nowMs) {
        // A.4 telemetry: snapshot age at draw (0 in sync mode ⇒ frame-exact).
        faceLandmarks.lastDrawAgeMs = Float(nowMs - snap.detectTsMs)
        drawSnap = snap
      }
    }
    // Lipstick: composited INSIDE the CoreImage graph (GPU), so it costs no readback and
    // no extra render pass. See LipstickGpu.
    if lipstickActive, let snap = drawSnap,
       let req = drawFx.lipstickRequest(snapshot: snap, lowFx: lvl >= 4, ageMs: faceLandmarks.lastDrawAgeMs, aspect: Float(h) / Float(max(w, 1))) {
      img = lipstickGpu.apply(img, req, w: w, h: h, frameRect: frameRect)
    }
    // Every other makeup effect (eyeshadow, liner, brows, blush, sculpt, iris, teeth, sclera, under-eye)
    // also runs here on the GPU — see MakeupGpu. Only the PNG accessories are still painted by the CPU.
    if gpuMakeupActive, let snap = drawSnap,
       let req = drawFx.makeupRequest(snapshot: snap, w: w, h: h, lowFx: lvl >= 3, ageMs: faceLandmarks.lastDrawAgeMs) {
      img = makeupGpu.apply(img, req, w: w, h: h, frameRect: frameRect)
    }
    let outImage = img
    stageScratchMs[Self.stageGraphBuild] = (CACurrentMediaTime() - stageT) * 1000.0

    // Render to a pooled BGRA buffer
    ensurePool(width: w, height: h)
    var dst: CVPixelBuffer?
    guard let pool = pixelBufferPool,
          CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &dst) == kCVReturnSuccess,
          let outBuffer = dst else {
      return frame
    }
    // Tag the BGRA output as sRGB (color fix): we render sRGB bytes into it, so the
    // attachment tells the downstream WebRTC/display path how to interpret them — a
    // pooled buffer carries no colour attachments otherwise, which can colour-cast
    // the published/preview frame (the passthrough path keeps the camera buffer's own
    // attachments, so only the effect-on path needs this).
    CVBufferSetAttachment(outBuffer, kCVImageBufferCGColorSpaceKey, sRGB, .shouldPropagate)
    stageT = CACurrentMediaTime() // (H.c) render: the pass-1 GPU wait lives here
    ciContext.render(outImage, to: outBuffer,
                     bounds: CGRect(x: 0, y: 0, width: w, height: h),
                     colorSpace: sRGB)
    stageScratchMs[Self.stageRender] = (CACurrentMediaTime() - stageT) * 1000.0

    // One-time output diagnostic (0.1). With the camera on a strongly RED object, the
    // centre BGRA bytes should read R(high). If R is high here yet the screen is still red,
    // our bytes are correct and the cast is purely downstream BGRA handling — which the YUV
    // conversion at output fixes. Logged before overlays so it reflects the colour render.
    if !loggedOutInfo {
      loggedOutInfo = true
      CVPixelBufferLockBaseAddress(outBuffer, .readOnly)
      if let base = CVPixelBufferGetBaseAddress(outBuffer) {
        let rb = CVPixelBufferGetBytesPerRow(outBuffer)
        let p = base.assumingMemoryBound(to: UInt8.self) + (h / 2) * rb + (w / 2) * 4
        utdLog("[UtdVideoFx] DIAG out centre BGRA bytes = B\(p[0]),G\(p[1]),R\(p[2]),A\(p[3])")
      }
      CVPixelBufferUnlockBaseAddress(outBuffer, .readOnly)
    }

    // Face overlays: draw with Core Graphics directly into the rendered BGRA
    // buffer using the latest cached landmarks.
    stageT = CACurrentMediaTime() // (H.c) overlay: makeup draw + warp
    if makeupActive {
      if let snap = drawSnap {
        // M2: the draw twins got this frame's config under the lock at frame start
        // (syncDrawConfigLocked), so applyState can't over-release a UIColor?/
        // String mid-read — and the multi-ms per-pixel work here holds NO lock.
        drawFx.draw(into: outBuffer, snapshot: snap)
        // Reshape last so makeup/accessories warp along with the face.
      }
    }
    stageScratchMs[Self.stageOverlay] = (CACurrentMediaTime() - stageT) * 1000.0

    // Pass 2 — color-post tail: canonical order grade → blur → makeup → warp → post
    // (MIRROR Android EffectsVideoProcessor). Bloom/grain/vignette composite OVER the
    // fully-composed frame (#15/#48): overlays now pick up grain/vignette/bloom, the
    // warp no longer drags baked post texture, and the makeup luminance gates above
    // read pre-vignette pixels. The buffer is wrapped only AFTER draw/apply returned
    // (their base-address lock/unlock pairs are fully contained in those calls), and
    // the synchronous in-place render reuses the pass-1 call pattern — no extra pool
    // buffer. Skipped entirely when the tail is off (zero cost).
    if gl > 0 || gr > 0 || vg > 0 {
      var post = CIImage(cvPixelBuffer: outBuffer)
      if gl > 0 { post = applyBloom(post, amount: gl, rect: frameRect) }
      if gr > 0 { post = applyGrain(post, amount: gr, rect: frameRect, frame: frameCounter) }
      if vg > 0 { post = applyVignette(post, amount: vg, rect: frameRect) }
      stageT = CACurrentMediaTime() // (H.c) the pass-2 GPU wait also counts as `render`
      ciContext.render(post, to: outBuffer,
                       bounds: CGRect(x: 0, y: 0, width: w, height: h),
                       colorSpace: sRGB)
      stageScratchMs[Self.stageRender] += (CACurrentMediaTime() - stageT) * 1000.0
    }

    // Offline license (MIRROR Android): without a valid license every processed frame carries the watermark,
    // drawn last, on top of all effects. A frame handed back untouched (no effect on) is not marked.
    if !warming && !IncodesLicenseVerifier.isValid {
      watermark.draw(into: outBuffer, rotation: frame.rotation.rawValue)
    }

    // 4) Convert the finished BGRA frame to a real I420 buffer (colour fix) and wrap back,
    // preserving rotation + timestamp. Handing a 32BGRA frame back coloured-cast the effect
    // ("red/reversed") while the camera's own YUV passthrough stayed correct; returning an
    // I420 buffer (like Android) makes WebRTC own the colour matrix end-to-end. Rotation is
    // still carried on the RTCVideoFrame and applied downstream after toI420.
    stageT = CACurrentMediaTime() // (H.c) encode: libyuv BGRA→I420
    let outVideoBuffer = wrapForOutput(outBuffer)
    stageScratchMs[Self.stageEncode] = (CACurrentMediaTime() - stageT) * 1000.0
    // Measured AFTER wrapForOutput so the frame-budget/5.1 telemetry span covers
    // pass 1 + makeup/warp + the pass-2 post tail + the ~1-3ms libyuv BGRA→I420
    // conversion — Android measures after its I420 encode, and these numbers are
    // the GPU baseline for the 5.2 go/no-go.
    // Format conversion joins sync inference as UNSHEDDABLE: no degrade level removes it
    // or makes it cheaper, so charging it to the ladder pushes a device toward the top
    // level over a cost the ladder can never recover. On Android this was decisive — a
    // CPU I420↔RGB round trip costs ~39 ms of a 33 ms budget there, which pinned the
    // device at the top level and told its owner the phone could not keep up with skin
    // smoothing. Here the Metal-backed CIContext keeps it to the ~1-3 ms libyuv pass, so
    // this subtraction changes almost nothing on iOS — it is here so the two platforms
    // reach the same verdict by the same reasoning, not by accident of pipeline shape.
    // There is no decode stage to subtract: Core Image reads the pixel buffer directly.
    do {
      let totalMs = (CACurrentMediaTime() - frameStart) * 1000.0
      if totalMs > 250 { // diagnostic: which stage ate a multi-hundred-ms frame (cold start / first apply)
        utdLog(String(format: "[UtdVideoFx] SLOW FRAME %.0fms fill=%.0f graph=%.0f render=%.0f overlay=%.0f encode=%.0f",
                      totalMs, stageScratchMs[Self.stageDetectFill], stageScratchMs[Self.stageGraphBuild],
                      stageScratchMs[Self.stageRender], stageScratchMs[Self.stageOverlay], stageScratchMs[Self.stageEncode]))
      }
    }
    updateDegrade(elapsedMs: (CACurrentMediaTime() - frameStart) * 1000.0,
                  unsheddableMs: Double(faceLandmarks.lastSyncMs)
                    + stageScratchMs[Self.stageEncode])
    if warming { return frame } // the whole pipeline ran (warm now), nothing of it goes out
    return RTCVideoFrame(buffer: outVideoBuffer, rotation: frame.rotation, timeStampNs: frame.timeStampNs)
  }

  /// Recompute [degradeLevel] from the just-finished frame's duration. Fast attack,
  /// slow release, dead-band between to avoid flapping. MIRROR of Android. */
  private func updateDegrade(elapsedMs: Double, unsheddableMs: Double = 0) {
    // (R2 device-report fix) The ladder governs SHEDDABLE render work only —
    // sync landmark inference (A.1) runs inside the frame and cannot be shed by
    // levels 1–3; feeding it into the ladder made mid devices climb to L4 and
    // SIT there (blush/eyeshadow shed + strided stale landmarks). perfStats
    // above keeps the honest wall time; SYNC_MAX_MS polices inference.
    // MIRROR Android updateDegrade.
    let renderMs = max(elapsedMs - unsheddableMs, 0)
    // Record the just-finished frame BEFORE mutating the level: it ran at the current
    // effective level (degradeLevel floored by the device tier) (5.1).
    // (H.a) The render/sync split is recorded alongside the composed wall time.
    recordFrame(elapsedMs, renderMs: renderMs, syncMs: unsheddableMs,
                max(degradeLevel, tierFloorLevel))
    // Guard the COMPOSED total too (review finding): render ≤22 + sync ≤14 can
    // still exceed the frame period with neither governor firing — a wall-time
    // overrun raises the ladder regardless of the split. (H.b) All three
    // thresholds are the fps-relative dynamic values now.
    if renderMs > dynBudgetMs || elapsedMs > dynFrameMs {
      overStreak += 1; underStreak = 0
      if overStreak >= Self.raiseOverFrames, degradeLevel < Self.maxLevel {
        degradeLevel += 1; overStreak = 0
        utdLog("[DegradeDbg] RAISE → L\(degradeLevel) renderMs=\(Int(renderMs)) elapsedMs=\(Int(elapsedMs)) budget=\(Int(dynBudgetMs)) thermal=\(ProcessInfo.processInfo.thermalState.rawValue)")
        statsLock.lock(); perfRaiseEvents += 1; statsLock.unlock()
      }
    } else if renderMs < dynRecoverMs {
      underStreak += 1; overStreak = 0
      if underStreak >= Self.lowerUnderFrames, degradeLevel > 0 {
        degradeLevel -= 1; underStreak = 0
        utdLog("[DegradeDbg] LOWER → L\(degradeLevel) thermal=\(ProcessInfo.processInfo.thermalState.rawValue)")
        statsLock.lock(); perfLowerEvents += 1; statsLock.unlock()
      }
    } else {
      overStreak = 0; underStreak = 0
    }
    if degradeLevel != lastEmittedLevel {
      lastEmittedLevel = degradeLevel
      onBudgetChange?(degradeLevel > 0, degradeLevel)
    }
  }

  /// Record one finished frame's wall time + (H.a) its render/sync split + the effective
  /// degrade level it ran at (5.1). O(1), no allocation; [statsLock] is uncontended on
  /// the capture thread.
  private func recordFrame(_ elapsedMs: Double, renderMs: Double, syncMs: Double,
                           _ effectiveLevel: Int) {
    statsLock.lock(); defer { statsLock.unlock() }
    perfFrames += 1
    perfSumMs += elapsedMs
    if elapsedMs > perfMaxMs { perfMaxMs = elapsedMs }
    if elapsedMs > dynBudgetMs { perfOverBudget += 1 } // (H.b) fps-relative thresholds
    if elapsedMs > dynFrameMs { perfOverFrame += 1 }
    perfLevelFrames[min(max(0, effectiveLevel), Self.maxLevel)] += 1
    perfBins[Self.perfBinIndex(elapsedMs)] += 1
    // (H.a) sheddable-render-only distribution + sync mean (5.2 gate decontamination).
    perfRenderSumMs += renderMs
    if renderMs > perfRenderMaxMs { perfRenderMaxMs = renderMs }
    perfSyncSumMs += syncMs
    perfRenderBins[Self.perfBinIndex(renderMs)] += 1
    // (H.c) fold this frame's stage brackets into the EMAs (alpha 0.1).
    for i in 0..<Self.stageCount {
      stageEmaMs[i] += (stageScratchMs[i] - stageEmaMs[i]) * Self.stageEmaAlpha
    }
  }

  /// Atomically snapshot the perf counters as a channel-serializable dict (5.1); when
  /// [reset] is true, also clear them so the next read measures a fresh window. Read on the
  /// platform thread. MIRROR Android perfSnapshot (identical keys + percentile contract).
  func perfSnapshot(reset: Bool) -> [String: Any] {
    statsLock.lock(); defer { statsLock.unlock() }
    let frames = perfFrames
    let map: [String: Any] = [
      "frames": frames,
      "overBudget": perfOverBudget,
      "overFrame": perfOverFrame,
      "raiseEvents": perfRaiseEvents,
      "lowerEvents": perfLowerEvents,
      "levelFrames": perfLevelFrames,
      "meanMs": frames > 0 ? perfSumMs / Double(frames) : 0.0,
      "maxMs": perfMaxMs,
      "p50Ms": Self.perfPercentileMs(perfBins, 0.50),
      "p95Ms": Self.perfPercentileMs(perfBins, 0.95),
      "p99Ms": Self.perfPercentileMs(perfBins, 0.99),
      "binMs": Self.perfBinMs,
      "bins": perfBins,
      "tier": deviceTier,
      // (H.b) the DYNAMIC fps-relative thresholds the window actually ran under.
      "budgetMs": dynBudgetMs,
      "frameMs": dynFrameMs,
      // (H.a) render/sync split — the composed-wall keys above keep their meaning.
      "renderMeanMs": frames > 0 ? perfRenderSumMs / Double(frames) : 0.0,
      "renderMaxMs": perfRenderMaxMs,
      "renderP50Ms": Self.perfPercentileMs(perfRenderBins, 0.50),
      "renderP95Ms": Self.perfPercentileMs(perfRenderBins, 0.95),
      "renderP99Ms": Self.perfPercentileMs(perfRenderBins, 0.99),
      "syncMeanMs": frames > 0 ? perfSyncSumMs / Double(frames) : 0.0,
      // (H.c) per-stage EMA (ms) — a flat sub-map (stage set differs per platform; CI is
      // lazy, so graphBuild is cheap and `render` carries the GPU wait).
      "stageMs": [
        "detectFill": stageEmaMs[Self.stageDetectFill],
        "graphBuild": stageEmaMs[Self.stageGraphBuild],
        "render": stageEmaMs[Self.stageRender],
        "overlay": stageEmaMs[Self.stageOverlay],
        "encode": stageEmaMs[Self.stageEncode],
        "dbgBuf": dbgEmaMs[0], "dbgFace": dbgEmaMs[1], "dbgSeg": dbgEmaMs[2],
      ],
    ]
    if reset {
      perfFrames = 0; perfOverBudget = 0; perfOverFrame = 0
      perfRaiseEvents = 0; perfLowerEvents = 0
      perfSumMs = 0.0; perfMaxMs = 0.0
      perfRenderSumMs = 0.0; perfRenderMaxMs = 0.0; perfSyncSumMs = 0.0
      perfLevelFrames = [Int64](repeating: 0, count: Self.maxLevel + 1)
      perfBins = [Int64](repeating: 0, count: Self.perfBinCount)
      perfRenderBins = [Int64](repeating: 0, count: Self.perfBinCount)
      // stageEmaMs deliberately survives a reset: an EMA is self-windowing, and
      // zeroing it would fabricate a ramp-from-0 artifact in the next window.
    }
    return map
  }

  /// Releases the MediaPipe providers. Call on detach (the media engine detaches +
  /// reattaches on every camera flip — leaking handles here adds up fast).
  @objc public func close() {
    faceLandmarks.close()
    segmenter.close()
    poseLandmarks.close()
  }

  // MARK: - Helpers

  // 3.2 region gate (default off). NOTE: this whole path is UNVALIDATED on device — it only runs
  // when segmentationSkin is enabled (default false), and uses no custom kernels, so it cannot
  // affect the existing skin effects. Dark-tone IoU + the landmark-box Y alignment must be
  // confirmed on a device before shipping it on.

  /// Composite the skin-`effected` image back over its `original` input through the `gate` mask
  /// (white = keep effect, black = original) so a skin stage lands only on the face-skin region.
  private func regionBlend(_ effected: CIImage, original: CIImage, gate: CIImage, rect: CGRect) -> CIImage {
    guard let f = CIFilter(name: "CIBlendWithMask") else { return effected }
    f.setValue(effected, forKey: kCIInputImageKey)
    f.setValue(original, forKey: kCIInputBackgroundImageKey)
    f.setValue(gate, forKey: "inputMaskImage")
    return f.outputImage?.cropped(to: rect) ?? effected
  }

  /// (G.b) Rasterize the LIPS + BROW_L/R mesh subsets into a reused quarter-res byte
  /// mask (255 = exclude from smoothing), wrapped as a colorspace-free L8 CIImage and
  /// scaled to frame size. Landmarks are projected straight to the quarter-res dims,
  /// so the coarse coverage decision + the 4x upscale give a cheap ~2px dilation
  /// margin. Row 0 = image TOP on both the mask and the frame CIImage, so a pure
  /// scale aligns them. nil (no mesh / no subsets) → today's behavior. MIRROR Android
  /// EffectsVideoProcessor.buildSmoothExclMask. Capture thread only.
  private func buildSmoothExclMask(_ snap: FaceLandmarks.Snapshot, _ w: Int, _ h: Int) -> CIImage? {
    guard let mesh = drawFx.makeupMesh else { return nil } // twin: synced at frame start
    let lips = mesh.feature(MakeupMesh.featureLips)
    let browL = mesh.feature(MakeupMesh.featureBrowL)
    let browR = mesh.feature(MakeupMesh.featureBrowR)
    if lips == nil && browL == nil && browR == nil { return nil }
    let qw = (w + 3) / 4
    let qh = (h + 3) / 4
    if exclMaskBytes.count < qw * qh { exclMaskBytes = [UInt8](repeating: 0, count: qw * qh) }
    for i in 0..<(qw * qh) { exclMaskBytes[i] = 0 }
    MeshRaster.project(snap.xy, qw, qh, into: &exclXy)
    for subset in [lips, browL, browR] {
      guard let s = subset else { continue }
      MeshRaster.rasterize(screenXy: exclXy, uv: mesh.uv, tris: mesh.tris, subset: s,
                           w: qw, h: qh) { x, y, _, _ in
        exclMaskBytes[y * qw + x] = 255
      }
    }
    let data = Data(bytes: exclMaskBytes, count: qw * qh)
    let mask = CIImage(bitmapData: data, bytesPerRow: qw,
                       size: CGSize(width: qw, height: qh), format: .L8, colorSpace: nil)
    // qw = ceil(w/4) and scale = w/qw, so the scaled extent is exactly the frame rect.
    return mask.transformed(by: CGAffineTransform(scaleX: CGFloat(w) / CGFloat(qw),
                                                  y: CGFloat(h) / CGFloat(qh)))
  }

  /// (G.b) Composite the pre-smooth `original` back over the `smoothed` result through
  /// `mask` (white = keep ORIGINAL — the inverse polarity of [regionBlend]).
  private func exclusionBlend(_ smoothed: CIImage, original: CIImage, mask: CIImage,
                              rect: CGRect) -> CIImage {
    guard let f = CIFilter(name: "CIBlendWithMask") else { return smoothed }
    f.setValue(original, forKey: kCIInputImageKey)
    f.setValue(smoothed, forKey: kCIInputBackgroundImageKey)
    f.setValue(mask, forKey: "inputMaskImage")
    return f.outputImage?.cropped(to: rect) ?? smoothed
  }

  /// Build the region-gate mask: the multiclass face-skin mask (scaled to frame) ∪ a white face
  /// box (floors the interior so a weak/stale mask never gates a darker face off). nil → no gate.
  private func buildRegionGate(extent: CGRect, w: Int, h: Int) -> CIImage? {
    var gate: CIImage?
    if let (fs, fsRot) = segmenter.faceSkinMask() {
      // (WS3.1) Orient the multiclass mask back into frame space if it was produced
      // in upright (rotated) space — same convention handling as the person mask.
      let m = orientMaskToFrame(CIImage(cvPixelBuffer: fs), rotation: fsRot, frameExtent: extent)
      let me = m.extent
      if me.width > 0, me.height > 0 {
        gate = m.transformed(by: CGAffineTransform(scaleX: extent.width / me.width,
                                                   y: extent.height / me.height)).cropped(to: extent)
      }
    }
    if let box = faceBoxRect(w, h) {
      let boxImg = whiteBox(box.intersection(extent), extent: extent)
      gate = gate?.applyingFilter("CIMaximumCompositing",
                                  parameters: [kCIInputBackgroundImageKey: boxImg]) ?? boxImg
    }
    return gate?.cropped(to: extent)
  }

  private var faceMaskBytes = [UInt8]()
  private static let faceOval = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
                                 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
                                 54, 103, 67, 109]

  private static let nonSkinRings: [[Int]] = [
    [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],          // eye
    [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382],       // eye
    [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185], // lips
    [46, 53, 52, 65, 55, 107, 66, 105, 63, 70],                                              // brow
    [276, 283, 282, 295, 285, 336, 296, 334, 293, 300],                                      // brow
  ]

  /// Soft face-only coverage mask (white = skin) from the landmark face-oval polygon minus eyes / lips / brows, scaled to the
  /// frame. Black everywhere when no face is tracked. Capture thread only.
  private func buildFaceOnlyMask(_ w: Int, _ h: Int, extent: CGRect) -> CIImage {
    let black = CIImage(color: CIColor.black).cropped(to: extent)
    guard let snap = faceLandmarks.snapshot(), snap.count >= 478 else { return black }
    let qw = (w + 3) / 4, qh = (h + 3) / 4
    if faceMaskBytes.count < qw * qh { faceMaskBytes = [UInt8](repeating: 0, count: qw * qh) }
    for i in 0..<(qw * qh) { faceMaskBytes[i] = 0 }
    var drawn = false
    faceMaskBytes.withUnsafeMutableBytes { raw in
      guard let ctx = CGContext(data: raw.baseAddress, width: qw, height: qh, bitsPerComponent: 8,
                                bytesPerRow: qw, space: CGColorSpaceCreateDeviceGray(),
                                bitmapInfo: CGImageAlphaInfo.none.rawValue) else { return }
      ctx.translateBy(x: 0, y: CGFloat(qh)) // memory row 0 = image top, like the landmarks
      ctx.scaleBy(x: 1, y: -1)
      ctx.setFillColor(gray: 1, alpha: 1)
      for (i, id) in Self.faceOval.enumerated() {
        let p = CGPoint(x: CGFloat(snap.xy[2 * id]) * CGFloat(qw), y: CGFloat(snap.xy[2 * id + 1]) * CGFloat(qh))
        if i == 0 { ctx.move(to: p) } else { ctx.addLine(to: p) }
      }
      ctx.closePath()
      ctx.fillPath()
      // Carve out the non-skin features: eyes, lips, brows. Skin filters (tone, smoothing, whitening...)
      // must never touch them. Filled AND stroked so the hole is a little wider than the landmarks.
      ctx.setFillColor(gray: 0, alpha: 1)
      ctx.setStrokeColor(gray: 0, alpha: 1)
      ctx.setLineWidth(1.6) // quarter-res px ≈ 6 px at full res
      ctx.setLineJoin(.round)
      for ring in Self.nonSkinRings {
        for (i, id) in ring.enumerated() {
          let p = CGPoint(x: CGFloat(snap.xy[2 * id]) * CGFloat(qw), y: CGFloat(snap.xy[2 * id + 1]) * CGFloat(qh))
          if i == 0 { ctx.move(to: p) } else { ctx.addLine(to: p) }
        }
        ctx.closePath()
        ctx.drawPath(using: .fillStroke)
      }
      drawn = true
    }
    if !drawn { return black }
    let data = Data(bytes: faceMaskBytes, count: qw * qh)
    let mask = CIImage(bitmapData: data, bytesPerRow: qw, size: CGSize(width: qw, height: qh),
                       format: .L8, colorSpace: nil)
      .transformed(by: CGAffineTransform(scaleX: CGFloat(w) / CGFloat(qw), y: CGFloat(h) / CGFloat(qh)))
    let dx = Double(snap.xy[2 * 454] - snap.xy[2 * 234]) * Double(w)
    let dy = Double(snap.xy[2 * 454 + 1] - snap.xy[2 * 234 + 1]) * Double(h)
    let sigma = max(2.0, (dx * dx + dy * dy).squareRoot() * 0.03) // feather the face edge
    return mask.clampedToExtent().applyingGaussianBlur(sigma: sigma).cropped(to: extent)
  }

  /// White rectangle over a black full-extent background (a coverage mask).
  private func whiteBox(_ box: CGRect, extent: CGRect) -> CIImage {
    let black = CIImage(color: CIColor.black).cropped(to: extent)
    if box.isNull || box.isEmpty { return black }
    return CIImage(color: CIColor.white).cropped(to: box).composited(over: black)
  }

  /// Generous face bounding box (the region-gate floor) from stable oval landmarks, in CIImage
  /// coordinates (origin bottom-left → Y is flipped from the top-down landmark space).
  private func faceBoxRect(_ w: Int, _ h: Int) -> CGRect? {
    guard let snap = faceLandmarks.snapshot(), snap.count >= 478 else { return nil }
    let idx = [234, 454, 10, 152, 1] // cheeks, forehead, chin, nose
    var minX = Float.greatestFiniteMagnitude, maxX = -Float.greatestFiniteMagnitude
    var minY = Float.greatestFiniteMagnitude, maxY = -Float.greatestFiniteMagnitude
    for i in idx {
      let x = snap.xy[2 * i], y = snap.xy[2 * i + 1]
      minX = min(minX, x); maxX = max(maxX, x); minY = min(minY, y); maxY = max(maxY, y)
    }
    let mx = (maxX - minX) * 0.35, my = (maxY - minY) * 0.45 // generous margin → safe floor
    let x0 = CGFloat(max(0, minX - mx)) * CGFloat(w)
    let x1 = CGFloat(min(1, maxX + mx)) * CGFloat(w)
    let yTop = CGFloat(max(0, minY - my)), yBot = CGFloat(min(1, maxY + my))
    let ry0 = CGFloat(h) * (1 - yBot), ry1 = CGFloat(h) * (1 - yTop) // flip Y
    if x1 <= x0 || ry1 <= ry0 { return nil }
    return CGRect(x: x0, y: ry0, width: x1 - x0, height: ry1 - ry0)
  }

  /// (F) Background composite: keep the person (soft mask, 0..255) sharp via
  /// CIBlendWithMask over a background that is mask-normalized-blurred (F.3),
  /// replaced by a virtual image (F.7) and/or dimmed (F.6). Every custom-kernel
  /// stage falls back to the pre-F behavior (plain whole-frame blur / affine mask
  /// scale / no dim) when its kernel didn't compile — a kernel bug can never
  /// break video.
  private func applyBackgroundComposite(_ img: CIImage, mask maskBuffer: CVPixelBuffer,
                                        maskRotation: Int, amount: Float, dim: Float,
                                        bgImage: CGImage?, frameRotation: Int) -> CIImage {
    guard let blendFilter = CIFilter(name: "CIBlendWithMask") else { return img }
    ensureKernels()

    // Tag the OneComponent8 mask as DeviceGray so CoreImage maps the single byte to
    // luminance explicitly (the channel CIBlendWithMask samples) instead of relying on
    // its default interpretation of an untagged single-component buffer.
    var maskImage = CIImage(cvPixelBuffer: maskBuffer,
                            options: [.colorSpace: CGColorSpaceCreateDeviceGray()])
    // (WS3.1) If detection ran rotated (90/270) the mask CONTENT is in upright space —
    // regardless of its dims (MediaPipe returns upright content stretched into the
    // unswapped input dims; see orientMaskToFrame) — so always rotate it back into
    // frame space. Do NOT re-add a dims check here: that heuristic is exactly what
    // silently disabled the rotation and blurred the person on device (2026-07-05).
    maskImage = orientMaskToFrame(maskImage, rotation: maskRotation, frameExtent: img.extent)
    // (WS3.1/F.4) Feather: a small blur at mask resolution softens the sharp/blur
    // boundary (the scale-up then widens it proportionally); the radius now scales
    // with blur strength — featherPx = clamp(featherBasePx + featherSpanPx·amount,
    // base, max), the SAME formula Android realizes as its separable tent (MIRROR
    // BackgroundBlur.featherMask). clampedToExtent avoids dark edges.
    let me0 = maskImage.extent
    if me0.width > 0, me0.height > 0 {
      let featherPx = min(max(Self.featherBasePx + Self.featherSpanPx * amount,
                              Self.featherBasePx), Self.featherMaxPx)
      maskImage = maskImage.clampedToExtent()
        .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: Double(featherPx)])
        .cropped(to: me0)
    }
    // Scale the (possibly smaller) mask to the frame extent — joint-bilaterally
    // against the frame luma when the F.2 kernel compiled, else the legacy affine
    // scale (identical taps, no luma weights).
    let me = maskImage.extent
    if me.width > 0, me.height > 0 {
      let sx = me.width / img.extent.width   // mask px per frame px
      let sy = me.height / img.extent.height
      var joint: CIImage?
      if let k = jointUpsampleKernel, sx > 0, sy > 0 {
        let framePad = CGFloat(max(1.0 / sx, 1.0 / sy)) + 2
        let m = maskImage
        joint = k.apply(
          extent: img.extent,
          roiCallback: { index, r in
            index == 0
              ? CGRect(x: r.origin.x * sx, y: r.origin.y * sy,
                       width: r.width * sx, height: r.height * sy).insetBy(dx: -2, dy: -2)
              : r.insetBy(dx: -framePad, dy: -framePad)
          },
          arguments: [m, img, Float(sx), Float(sy), Self.jointUpsampleLumaK])
      }
      maskImage = joint ?? maskImage.transformed(
        by: CGAffineTransform(scaleX: img.extent.width / me.width,
                              y: img.extent.height / me.height))
    }

    // Background source: image (F.7) > mask-normalized blur (F.3) > plain blur >
    // the sharp frame (dim-only mode). With an image set the blur amount is
    // irrelevant (the image substitutes for the blurred sample).
    var background: CIImage
    if let cg = bgImage,
       let bgi = backgroundImageInFrameSpace(cg, extent: img.extent, frameRotation: frameRotation) {
      background = bgi
    } else if amount > 0 {
      background = normalizedBlur(img, maskFrame: maskImage, amount: amount)
        ?? blurWhole(img, amount: amount)
        ?? img
    } else {
      background = img
    }
    // (F.6) Dim applies ON TOP of the composited background sample.
    if dim > 0 { background = applyBgDim(background, amount: dim) }

    blendFilter.setValue(img, forKey: kCIInputImageKey)          // person stays sharp
    blendFilter.setValue(background, forKey: kCIInputBackgroundImageKey)
    blendFilter.setValue(maskImage, forKey: kCIInputMaskImageKey)
    return blendFilter.outputImage?.cropped(to: img.extent) ?? img
  }

  /// The legacy whole-frame Gaussian at radius amount·14. Blur a CLAMPED image
  /// (edge-extend), then crop back — without it the Gaussian pulls transparent
  /// black in from past the finite extent, darkening the blurred background
  /// within ~14px of every frame edge (a visible soft dark rim after toI420
  /// drops alpha). Android's box blur normalizes by in-bounds taps, so no rim.
  private func blurWhole(_ img: CIImage, amount: Float) -> CIImage? {
    guard let blurFilter = CIFilter(name: "CIGaussianBlur") else { return nil }
    blurFilter.setValue(img.clampedToExtent(), forKey: kCIInputImageKey)
    blurFilter.setValue(Double(amount) * 14.0, forKey: kCIInputRadiusKey)
    return blurFilter.outputImage?.cropped(to: img.extent)
  }

  /// (F.3) Mask-normalized blur: premultiply the frame by (1 − person) carrying
  /// the inverse mask in ALPHA, ONE Gaussian blurs both together, then divide
  /// back out (bgNormalize, guarded by normBlurInvMin). Kills the person-color
  /// halo the whole-frame blur bled into the background ring. nil when either
  /// kernel didn't compile → caller uses the plain blur (pre-F.3 behavior).
  /// `maskFrame` must already be at frame scale (the blend mask).
  private func normalizedBlur(_ img: CIImage, maskFrame: CIImage, amount: Float) -> CIImage? {
    guard let pk = bgPremulKernel, let nk = bgNormalizeKernel,
          let blurFilter = CIFilter(name: "CIGaussianBlur"),
          let premul = pk.apply(extent: img.extent, arguments: [img, maskFrame])
    else { return nil }
    blurFilter.setValue(premul.clampedToExtent(), forKey: kCIInputImageKey)
    blurFilter.setValue(Double(amount) * 14.0, forKey: kCIInputRadiusKey)
    guard let blurred = blurFilter.outputImage?.cropped(to: img.extent) else { return nil }
    return nk.apply(extent: img.extent, arguments: [blurred, img, Self.normBlurInvMin])
  }

  /// (F.6) Background dim (portrait-relight-lite) — formula + constants MIRROR
  /// Android BackgroundBlur.dimBg; the undimmed background comes back if the
  /// kernel didn't compile (dim degrades to a no-op, video never breaks).
  private func applyBgDim(_ img: CIImage, amount: Float) -> CIImage {
    guard let k = bgDimKernel,
          let out = k.apply(extent: img.extent,
                            arguments: [img, amount, Self.bgDimDesat, Self.bgDimDarken])
    else { return img }
    return out
  }

  // (F.7) Frame-space background-image cache (capture thread only): rebuilt when
  // the source / frame dims / rotation change.
  private var bgFrameImage: CIImage?
  private var bgFrameSrc: CGImage?
  private var bgFrameW: CGFloat = 0
  private var bgFrameH: CGFloat = 0
  private var bgFrameRot = -1

  /// (F.7) The background image cover-fit (center-cropped) into VIEW space — the
  /// user-facing orientation, i.e. the frame rotated `frameRotation`° CW — then
  /// oriented back into frame space with the SAME inverse mapping the person mask
  /// uses (see orientMaskToFrame: upright content = frame rotated deg CW, undone
  /// by .left/.right). Cached per (source, dims, rotation); nil on a degenerate
  /// extent (caller then falls back to blur/sharp per policy).
  private func backgroundImageInFrameSpace(_ cg: CGImage, extent: CGRect,
                                           frameRotation: Int) -> CIImage? {
    let rot = ((frameRotation % 360) + 360) % 360
    if let cached = bgFrameImage, bgFrameSrc === cg,
       bgFrameW == extent.width, bgFrameH == extent.height, bgFrameRot == rot {
      return cached
    }
    var img = CIImage(cgImage: cg)
    let ie = img.extent
    guard ie.width > 0, ie.height > 0, extent.width > 0, extent.height > 0 else { return nil }
    let swap = rot == 90 || rot == 270
    let vw = swap ? extent.height : extent.width
    let vh = swap ? extent.width : extent.height
    // Cover-fit: scale to fill the view, center-crop the excess.
    let scale = max(vw / ie.width, vh / ie.height)
    img = img.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
    let cx = img.extent.origin.x + (img.extent.width - vw) * 0.5
    let cy = img.extent.origin.y + (img.extent.height - vh) * 0.5
    img = img.cropped(to: CGRect(x: cx, y: cy, width: vw, height: vh))
    img = img.transformed(by: CGAffineTransform(translationX: -img.extent.origin.x,
                                                y: -img.extent.origin.y))
    // View (upright) content → frame space: same relationship as the mask
    // (content = frame rotated rot° CW), so the same inverse orient applies.
    if rot == 90 || rot == 270 {
      img = img.oriented(rot == 90 ? .left : .right)
    } else if rot == 180 {
      img = img.oriented(.down)
    }
    let oe = img.extent
    if oe.origin.x != 0 || oe.origin.y != 0 {
      img = img.transformed(by: CGAffineTransform(translationX: -oe.origin.x, y: -oe.origin.y))
    }
    img = img.cropped(to: extent)
    bgFrameImage = img
    bgFrameSrc = cg
    bgFrameW = extent.width
    bgFrameH = extent.height
    bgFrameRot = rot
    return img
  }

  /// (F.5) blurAll with NO mask at all (segmenter warming up or its init failed):
  /// the whole frame is background — substitute the image, else blur, and dim on
  /// top. MIRROR Android BackgroundBlur.fullBackground.
  private func fullBackgroundFallback(_ img: CIImage, amount: Float, dim: Float,
                                      bgImage: CGImage?, frameRotation: Int) -> CIImage {
    ensureKernels()
    var out = img
    if let cg = bgImage,
       let bgi = backgroundImageInFrameSpace(cg, extent: img.extent, frameRotation: frameRotation) {
      out = bgi
    } else if amount > 0, let blurred = blurWhole(img, amount: amount) {
      out = blurred
    }
    if dim > 0 { out = applyBgDim(out, amount: dim) }
    return out
  }

  /// (WS3.1) Orient a segmentation mask back into frame space when detection ran
  /// rotated: mask content = frame rotated `deg` CW, so applying the inverse rotation
  /// (90° CCW for 90, 90° CW for 270) re-aligns it. The recorded rotation is
  /// AUTHORITATIVE — MediaPipe's image_segmenter_graph sizes the output from the
  /// PRE-rotation input with no counter-rotation node, so a rotated detection returns
  /// upright content STRETCHED into the unswapped input dims. The old swapped-dims
  /// guard therefore always bailed on non-square frames and the mask was consumed
  /// sideways (on device the person got background-blurred). Since the caller scales
  /// the mask to the frame extent anisotropically afterwards, rotating here is correct
  /// for BOTH conventions (upright-swapped dims or upright-stretched input dims) — any
  /// stretch collapses into that final scale. Origin is re-zeroed after the orient so
  /// the downstream scale maps cleanly onto the frame extent. MIRROR Android.
  private func orientMaskToFrame(_ mask: CIImage, rotation deg: Int, frameExtent: CGRect) -> CIImage {
    guard deg == 90 || deg == 270 else { return mask }
    let me = mask.extent
    guard me.width > 0, me.height > 0 else { return mask }
    var out = mask.oriented(deg == 90 ? .left : .right)
    let oe = out.extent
    if oe.origin.x != 0 || oe.origin.y != 0 {
      out = out.transformed(by: CGAffineTransform(translationX: -oe.origin.x, y: -oe.origin.y))
    }
    return out
  }

  /// (#18/#29) The 24-tap bilateral low-pass kernel invocation shared by smoothing and
  /// clarity — MIRROR Android `CpuEffects.lowpass` (ONE pure low-pass feeds both
  /// consumers). Returns the PURE low-pass (no td recombine — `skinSmoothBlend` owns
  /// that now, so the blemish mask sees Android's |orig − lp| basis, #30), or nil if
  /// the kernel didn't compile. `fullRings` == Android's (#12) guard. The ROI inset
  /// covers the outer-ring reach (r3 ≤ 40px, diagonal taps offset ≤ r3 per axis).
  private func bilateralLowpass(_ img: CIImage, smoothing sm: Float, faceWidthPx: CGFloat,
                                fullRings: Bool, ringCap: Int = 3, rect: CGRect,
                                faceCrop: CGRect? = nil) -> CIImage? {
    ensureKernels()
    guard let k = skinLowpassKernel else { return nil }
    // (G.a) Face-crop — MIRROR Android CpuEffects.lowpass x0/y0/x1/y1 (1d): when ONLY
    // smoothing consumes the low-pass (the caller passes faceCrop then), run the 24-tap
    // kernel over the face box (+1.4 margin) only and composite over the pre-smooth
    // image — outside the box ref==img, so the skinSmoothBlend kernel no-ops there
    // (face-skin output identical; neck/hands stop paying the whole-frame kernel).
    // Degenerate/empty box → whole-frame, as before.
    if let crop = faceCrop {
      let r = crop.intersection(rect).integral
      if !r.isEmpty, r.width > 1, r.height > 1 {
        return k.apply(extent: r, roiCallback: { _, rr in rr.insetBy(dx: -42, dy: -42) },
                       arguments: [img, Float(faceWidthPx), sm, fullRings ? Float(1) : Float(0),
                                   Float(ringCap)])?
                .composited(over: img)
                .cropped(to: rect)
      }
    }
    return k.apply(extent: img.extent, roiCallback: { _, r in r.insetBy(dx: -42, dy: -42) },
                   arguments: [img, Float(faceWidthPx), sm, fullRings ? Float(1) : Float(0),
                               Float(ringCap)])?
            .cropped(to: rect)
  }

  /// Edge-preserving skin smoothing. Returns the reference image the caller feeds the
  /// skin-mask blend kernel plus the `td` argument for it — the kernel owns the
  /// `weight*amount` blend over the original (0.2), so the smoothing only lands on skin.
  /// `amount` here only sets the smoothing *strength* (and drives Android's adaptive
  /// ring drop on the bilateral path).
  ///
  /// With `useBilateralSmooth` on (the default, #29) `ref` is the PURE bilateral low-pass
  /// (`sharedLowpass` when the clarity stage already paid for one this frame — Android's
  /// shared-lp dataflow) and `tdArg` the real textureDetail: `skinSmoothBlend` does the
  /// freq-sep recombine and measures blemish high-freq against the pure low-pass (#30).
  /// The legacy CINoiseReduction path returns its finished smoothed image with tdArg=0
  /// (kernel reduces to the prior |orig−smoothed| behavior byte-for-byte). It is used
  /// only when the flag is off or when either kernel didn't compile (the pure lp is
  /// only consumable by the blend kernel) — the degrade ladder no longer swaps the
  /// operator; it caps the bilateral rings instead (`ringCap`, MIRROR Android).
  ///
  /// `faceWidthPx` (cheek 234↔454 distance in pixels, 0 when no face is tracked) scales the
  /// bilateral ring radii (and the legacy Gaussian ceiling) so close-ups smooth more and far
  /// faces less (2.2 parity with Android's face-width-scaled radius).
  private func applySkinSmooth(_ img: CIImage, amount: Float, textureDetail td: Float,
                               faceWidthPx: CGFloat, rect: CGRect,
                               ringCap: Int = 3,
                               sharedLowpass: CIImage? = nil) -> (ref: CIImage, tdArg: Float) {
    // Bilateral freq-sep port (operator-match with Android) — default ON (#29), nil-safe.
    ensureKernels()
    if Self.useBilateralSmooth, skinSmoothKernel != nil {
      if let lp = sharedLowpass { return (lp, td) }
      if let lp = bilateralLowpass(img, smoothing: amount, faceWidthPx: faceWidthPx,
                                   fullRings: false, ringCap: ringCap, rect: rect) {
        return (lp, td)
      }
    }
    guard let nr = CIFilter(name: "CINoiseReduction") else { return (img, 0) }
    nr.setValue(img, forKey: kCIInputImageKey)
    // 3.4 smoothing-slider → CINoiseReduction calibration knobs (named so the mapping can be
    // tuned ON DEVICE to match Android's freq-sep at the same slider value; behavior here is
    // unchanged from the prior inline 0.02+0.10 / 0.4+1.6). The full guided-filter port that
    // would make the operators identical (not just calibrated) is deferred (needs a device).
    nr.setValue(Double(Self.nrNoiseBase + amount * Self.nrNoiseSpan), forKey: "inputNoiseLevel")
    nr.setValue(Double(Self.nrSharpBase + td * Self.nrSharpSpan), forKey: "inputSharpness")
    var smoothed = nr.outputImage?.cropped(to: rect) ?? img
    if amount > 0.4, let blur = CIFilter(name: "CIGaussianBlur"),
       let diss = CIFilter(name: "CIDissolveTransition") {
      let blurRadius = faceWidthPx > 1
        ? min(max(Double(amount) * Double(faceWidthPx) * 0.012, 1.0), 24.0)
        : Double(amount) * 3.0
      blur.setValue(smoothed, forKey: kCIInputImageKey)
      blur.setValue(blurRadius, forKey: kCIInputRadiusKey)
      if let blurred = blur.outputImage?.cropped(to: rect) {
        diss.setValue(smoothed, forKey: kCIInputImageKey)
        diss.setValue(blurred, forKey: "inputTargetImage")
        diss.setValue(Double((1 - td) * 0.5), forKey: kCIInputTimeKey)
        smoothed = diss.outputImage?.cropped(to: rect) ?? smoothed
      }
    }
    return (smoothed, 0) // tdArg=0: `smoothed` is final; the blend kernel adds no recombine
  }

  /// Legacy whole-frame fallback (pre-0.2): dissolve `smoothed` over `orig` by
  /// `amount`. Used only when the skin-mask kernel failed to compile, so smoothing
  /// still works (just not skin-gated). Video never breaks.
  private func blendWhole(_ orig: CIImage, _ smoothed: CIImage, amount: Float, rect: CGRect) -> CIImage {
    guard let diss = CIFilter(name: "CIDissolveTransition") else { return smoothed }
    diss.setValue(orig, forKey: kCIInputImageKey)
    diss.setValue(smoothed, forKey: "inputTargetImage")
    diss.setValue(Double(min(max(amount, 0), 1)), forKey: kCIInputTimeKey)
    return diss.outputImage?.cropped(to: rect) ?? smoothed
  }

  /// 4.1 whitening — additive TOWARD WHITE, per-channel `out = c + (1-c)*0.6*amount` in sRGB,
  /// byte-equivalent to Android CpuEffects (`r += (255-r)*0.6*wh`). Runs via the `whiten` CIKL
  /// kernel (encode→sRGB→math→decode), exactly like the smoothing/skin/skin-shift kernels and the
  /// sRGB LUT cube, so it does NOT diverge into linear-light math. Replaced the old CIColorControls
  /// brightness offset (a different curve + magnitude — the 4.1 asymmetry). If the kernel failed to
  /// compile, falls back to a CIColorMatrix toward-white (same operator/coefficient but in the
  /// linear working space — only on that rare path), so video never breaks.
  private func applyWhitening(_ img: CIImage, amount: Float) -> CIImage {
    guard amount > 0 else { return img }
    let k = min(max(amount, 0), 1) * 0.6
    ensureKernels()
    if let kern = whitenKernel, let out = kern.apply(extent: img.extent, arguments: [img, k]) {
      return out
    }
    // Fallback only if the kernel failed to compile. A colour matrix cannot express a
    // luma-dependent lift, so this is the OLD per-channel push toward white: brighter,
    // but washed out. Accepted as a last resort over shipping no brightening at all.
    guard let cm = CIFilter(name: "CIColorMatrix") else { return img }
    let kk = CGFloat(k)
    cm.setValue(img, forKey: kCIInputImageKey)
    cm.setValue(CIVector(x: 1 - kk, y: 0, z: 0, w: 0), forKey: "inputRVector")
    cm.setValue(CIVector(x: 0, y: 1 - kk, z: 0, w: 0), forKey: "inputGVector")
    cm.setValue(CIVector(x: 0, y: 0, z: 1 - kk, w: 0), forKey: "inputBVector")
    cm.setValue(CIVector(x: 0, y: 0, z: 0, w: 1), forKey: "inputAVector")
    cm.setValue(CIVector(x: kk, y: kk, z: kk, w: 0), forKey: "inputBiasVector")
    return cm.outputImage ?? img
  }

  /// Blend the graded image over the original by `fi` IN sRGB (== Android `r + (pr-r)*fi`).
  /// Replaces the linear-space CIDissolveTransition; falls back to it if the kernel is nil.
  private func blendLut(_ orig: CIImage, graded: CIImage, fi: Float, rect: CGRect) -> CIImage {
    if fi >= 0.999 { return graded }
    let f = max(0, fi)
    ensureKernels()
    if let k = lutBlendKernel,
       let out = k.apply(extent: orig.extent, arguments: [orig, graded, f])?.cropped(to: rect) {
      return out
    }
    guard let dissolve = CIFilter(name: "CIDissolveTransition") else { return graded }
    dissolve.setValue(orig, forKey: kCIInputImageKey)
    dissolve.setValue(graded, forKey: "inputTargetImage")
    dissolve.setValue(Double(f), forKey: kCIInputTimeKey)
    return dissolve.outputImage?.cropped(to: rect) ?? graded
  }

  /// 4.2 — render one RGBA8888 test frame through the deterministic COLOR grade the live
  /// pipeline runs (smoothing → clarity → dual-LUT skin → skin-shift → LUT×filterIntensity →
  /// whitening → bloom → vignette), MINUS grain (RNG) and the face-overlay/warp/bg-blur stages
  /// (which need landmark/seg inference and can't run on a synthetic frame). With no face the
  /// skin mask uses the fixed YCbCr fallback window, so the result is deterministic and matches
  /// Android `CpuEffects.renderTestFrame`. For OFFLINE CPU-vs-GPU pixel-parity measurement only
  /// — never on the hot path; **UNVALIDATED on device.** Mirrors the onFrame color chain above
  /// (keep the two in sync). Returns RGBA8888 (row-major, no padding), or nil on bad input.
  @objc public func renderTestFrame(_ rgba: Data, width w: Int, height h: Int) -> Data? {
    return renderTestFrame(rgba, width: w, height: h, faceXy: nil)
  }

  /// (4.2 face path) `faceXy` — optional normalized interleaved landmarks (length ≥ 2·478):
  /// builds a synthetic frame-exact `FaceLandmarks.Snapshot` (confidence 1, no pose) and
  /// runs the REAL mesh-makeup draw between grade and post, so the harness can exercise
  /// the makeup path. nil → the color-only render, byte-identical to before (the
  /// CPU-vs-GPU FrameDiff contract). MIRROR Android EffectsVideoProcessor.renderTestFrame.
  public func renderTestFrame(_ rgba: Data, width w: Int, height h: Int,
                              faceXy: [Float]?) -> Data? {
    guard w > 0, h > 0, rgba.count >= w * h * 4 else { return nil }
    lock.lock()
    // (Review fix, mirrors Android WS2.5) ENFORCED: refuse while enabled — this runs
    // on the platform thread while the capture thread owns the live pipeline. The
    // cube CIFilters are additionally rebuilt as PRIVATE instances below, so even
    // the one frame still in flight after setEnabled(false) can't interleave a
    // setValue/outputImage with the test render (the old shared-instance TOCTOU).
    if enabled {
      lock.unlock()
      utdLog("[UtdVideoFx] renderTestFrame refused: session still enabled (call setEnabled(false) first)")
      return nil
    }
    let cubeData = colorCubeData
    let skinData = skinCubeData
    let bgData = bgCubeData
    let sm = smoothing, wh = whitening, fi = filterIntensity
    let gl = glow, vg = vignette, td = textureDetail, cl = clarity, sk = skinAmount
    let shift = skinToneShift
    lock.unlock()
    // Build PRIVATE cube-filter instances from the cached cube Data: the enabled
    // guard above is TOCTOU — onFrame snapshots `enabled` at frame start and can
    // still be mid-render for tens of ms after Dart disables, and CIFilter
    // setValue/outputImage on the shared colorCube/skin cubes is not thread-safe.
    // These instances live only in this call, so nothing is shared.
    let cube = cubeData.flatMap { Self.cubeFilter($0) }
    let skinC = skinData.flatMap { Self.cubeFilter($0) }
    let bgC = bgData.flatMap { Self.cubeFilter($0) }

    let frameRect = CGRect(x: 0, y: 0, width: w, height: h)
    var img = CIImage(bitmapData: rgba, bytesPerRow: w * 4,
                      size: CGSize(width: w, height: h), format: .RGBA8, colorSpace: sRGB)
    // Fixed (no-face) YCbCr skin window — matches onFrame when skinChromaAdaptive is false.
    let useCb = Self.skinCb, useCr = Self.skinCr
    let useTolCb = Self.skinTolCb, useTolCr = Self.skinTolCr
    let useYLo: Float = 0, useYHi: Float = 0, useFloorW: Float = 0

    // (#18/#29) ONE shared pure low-pass + pre-smooth reference — keep in sync with the
    // onFrame chain above (same shared-lp dataflow, no face → faceWidthPx 0).
    let gradeInput = img
    var sharedLp: CIImage?
    let clarityConsumesLp = cl != 0 && Self.useBilateralClarity
    if Self.useBilateralSmooth, sm > 0 || clarityConsumesLp {
      sharedLp = bilateralLowpass(img, smoothing: sm, faceWidthPx: 0,
                                  fullRings: clarityConsumesLp, rect: frameRect)
    }
    if sm > 0 {
      ensureKernels()
      let smooth = applySkinSmooth(img, amount: sm, textureDetail: td, faceWidthPx: 0,
                                   rect: frameRect, sharedLowpass: sharedLp)
      // No face here (renderTestFrame), so the gate falls back to its own neutral step.
      let edgeStep = Self.edgeStepPx(faceWidthPx: 0)
      let roiPad = CGFloat(edgeStep) + 1
      if let k = skinSmoothKernel,
         let masked = k.apply(extent: img.extent,
                              roiCallback: { _, r in r.insetBy(dx: -roiPad, dy: -roiPad) },
                              arguments: [img, smooth.ref, smooth.tdArg,
                                          useCb, useCr, useTolCb, useTolCr, sm,
                                          useYLo, useYHi, useFloorW, edgeStep])?.cropped(to: frameRect) {
        img = masked
      } else {
        img = blendWhole(img, smooth.ref, amount: sm, rect: frameRect)
      }
    }
    if cl != 0 {
      img = applyClarity(img, amount: cl, faceWidthPx: 0, smoothing: sm, rect: frameRect,
                         original: gradeInput, sharedLowpass: sharedLp)
    }
    if sk > 0, let skinF = skinC, let bgF = bgC {
      ensureKernels()
      skinF.setValue(img, forKey: kCIInputImageKey)
      bgF.setValue(img, forKey: kCIInputImageKey)
      if let k = skinToneKernel, let skinG = skinF.outputImage, let bgG = bgF.outputImage,
         let toned = k.apply(extent: img.extent,
                            arguments: [img, skinG, bgG, useCb, useCr, useTolCb, useTolCr, sk,
                                        useYLo, useYHi, useFloorW])?.cropped(to: frameRect) {
        img = toned
      }
    }
    if shift != 0 {
      ensureKernels()
      let dh = Self.skinShiftDeg * shift / 360.0
      if let k = skinShiftKernel,
         let shifted = k.apply(extent: img.extent,
                               arguments: [img, useCb, useCr, useTolCb, useTolCr,
                                           useYLo, useYHi, useFloorW, dh])?.cropped(to: frameRect) {
        img = shifted
      }
    }
    if let cube = cube {
      let preCube = img
      cube.setValue(img, forKey: kCIInputImageKey)
      if let o = cube.outputImage {
        img = blendLut(preCube, graded: o, fi: fi, rect: frameRect)
      }
    }
    if wh > 0 { img = applyWhitening(img, amount: wh) }

    var out = [UInt8](repeating: 0, count: w * h * 4)
    // (4.2 face path) With landmarks: render the graded image into a BGRA scratch buffer,
    // run the REAL mesh-makeup draw over it with a synthetic frame-exact snapshot, then
    // read RGBA back for the post tail — the live canonical order grade → [render] →
    // makeup → post. The enabled==false contract (enforced above) keeps the capture
    // thread out of the draw twins: a frame that entered onFrame BEFORE the disable has
    // long finished by the time Dart's two channel round-trips (setEnabled + this call)
    // land. Without landmarks the direct render below is byte-identical to before.
    var drewFace = false
    if let fx = faceXy, fx.count >= 2 * 478 {
      var scratch: CVPixelBuffer?
      CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA,
                          nil, &scratch)
      if let buf = scratch {
        // Synthetic frame-exact snapshot: confidence 1, no pose/blendshapes — the draw
        // pass runs full-strength with landmark-EAR gating only. MIRROR Android.
        let snap = FaceLandmarks.Snapshot(xy: fx, count: 478, rotationDegrees: 0)
        // Sync the plugin-written config into the draw twin under the config lock
        // (onFrame's discipline), then force deterministic full quality: trackingSync
        // disables the temporal mask EMA (single frame == frame-exact semantics).
        lock.lock(); syncDrawConfigLocked(); lock.unlock()
        // Lipstick is a GPU stage in the CI graph (as in onFrame), so it joins `img`
        // before the scratch render.
        if let req = drawFx.lipstickRequest(snapshot: snap, lowFx: false, aspect: Float(h) / Float(max(w, 1))) {
          img = lipstickGpu.apply(img, req, w: w, h: h, frameRect: frameRect)
        }
        drawFx.suppressShimmer = false
        drawFx.meshLowFx = false
        if drawFx.hasGpuMakeup(), makeupGpu.isReady,
           let req = drawFx.makeupRequest(snapshot: snap, w: w, h: h, lowFx: false) {
          img = makeupGpu.apply(img, req, w: w, h: h, frameRect: frameRect)
        }
        ciContext.render(img, to: buf, bounds: frameRect, colorSpace: sRGB)
        drawFx.suppressShimmer = false
        drawFx.trackingSync = true
        drawFx.softStep = 1
        drawFx.meshLowFx = false
        drawFx.draw(into: buf, snapshot: snap)
        ciContext.render(CIImage(cvPixelBuffer: buf), toBitmap: &out, rowBytes: w * 4,
                         bounds: frameRect, format: .RGBA8, colorSpace: sRGB)
        drewFace = true
      }
    }
    if !drewFace {
      ciContext.render(img, toBitmap: &out, rowBytes: w * 4,
                       bounds: frameRect, format: .RGBA8, colorSpace: sRGB)
    }
    // Pass 2 — canonical color-post tail over the rendered 8-bit frame (bloom →
    // vignette; grain stays excluded — RNG, non-deterministic), mirroring onFrame's
    // grade → [render] → makeup/warp → post split (#15/#48) so the 4.2 harness
    // compares like with like, including the quantization boundary between grade
    // and tail (no blur/overlays in the harness on either platform; Android's
    // renderTestFrame already runs this canonical order).
    if gl > 0 || vg > 0 {
      var post = CIImage(bitmapData: Data(out), bytesPerRow: w * 4,
                         size: CGSize(width: w, height: h), format: .RGBA8, colorSpace: sRGB)
      if gl > 0 { post = applyBloom(post, amount: gl, rect: frameRect) }
      if vg > 0 { post = applyVignette(post, amount: vg, rect: frameRect) }
      ciContext.render(post, toBitmap: &out, rowBytes: w * 4,
                       bounds: frameRect, format: .RGBA8, colorSpace: sRGB)
    }
    return Data(out)
  }

  /// Signed clarity. Positive = local-contrast pop; negative = soft/dreamy.
  ///
  /// (WS4.1/#18) With the bilateral operator family on (`useBilateralSmooth` &&
  /// `useBilateralClarity`, both default ON), this runs Android's EXACT operator:
  /// `out = base + (orig − lp)·cl` in sRGB via the claritySigned kernel, where `orig`
  /// is the PRE-smooth original and `lp` the ONE shared pure bilateral low-pass of it
  /// (fullRings — Android's #12 decoupling: the band never derives from the smoothing
  /// slider). `smoothing` only feeds a self-computed fallback lp when no shared one
  /// exists (flag flipped mid-frame).
  ///
  /// Legacy fallback (flag off / degrade level >= 2 / kernel nil), aligned to Android's
  /// RESPONSE (#18; the old 2.5px·0.8 unsharp and 4px·0.6 dissolve were a different
  /// curve): the band is a Gaussian whose σ matches the RMS tap radius of Android's
  /// 3-ring low-pass (ring weights {1,0.6,0.35} at radii faceW·{0.012,0.028,0.050},
  /// legacy 2/5/9px → σ ≈ 0.019·faceW, 3.4px with no face, clamped like Android's ring
  /// clamps), intensity/mix is the FULL |cl| (Android has no ·0.8/·0.6 halving analog:
  /// positive is +(orig−lp)·cl, negative is exactly mix(orig, lp, |cl|)). Precise
  /// residuals vs Android on this fallback only: an isotropic Gaussian band instead of
  /// the luminance-weighted bilateral (halos across tone edges Android keeps sharp),
  /// CIUnsharpMask/CIDissolveTransition math in CI's linear working space instead of
  /// sRGB bytes, and it sharpens the post-smoothed image, not the original's high-freq.
  private func applyClarity(_ img: CIImage, amount: Float, faceWidthPx: CGFloat = 0,
                            smoothing: Float = 0, rect: CGRect,
                            ringCap: Int = 3,
                            original: CIImage? = nil,
                            sharedLowpass: CIImage? = nil) -> CIImage {
    if Self.useBilateralSmooth && Self.useBilateralClarity {
      ensureKernels()
      // (#18) MIRROR Android gradeRgb: rf += (orig − lp)·cl on the RUNNING (post-
      // smoothing-blend) value — high-freq from the ORIGINAL pixels and the shared
      // low-pass, NOT a second low-pass of the already-smoothed image. Nil operands
      // (e.g. flag flipped mid-frame) self-heal so a live toggle never breaks video.
      let o = original ?? img
      if let ck = claritySignedKernel,
         let lp = sharedLowpass ?? bilateralLowpass(o, smoothing: smoothing,
                                                    faceWidthPx: faceWidthPx,
                                                    fullRings: true, ringCap: ringCap,
                                                    rect: rect),
         let out = ck.apply(extent: img.extent, arguments: [img, o, lp, amount])?
                     .cropped(to: rect) {
        return out
      }
    }
    // Gaussian σ ≈ Android's low-pass band: weighted RMS tap radius of the 3 rings
    // (see doc comment); σ = 0.019·faceW clamped to the σ of Android's clamped rings
    // (1/2/3px → 1.3, 24/32/40px → 20.5), 3.4px when no face is tracked.
    let sigma = faceWidthPx > 1
      ? min(max(Double(faceWidthPx) * 0.019, 1.3), 20.5)
      : 3.4
    if amount > 0 {
      guard let um = CIFilter(name: "CIUnsharpMask") else { return img }
      um.setValue(img, forKey: kCIInputImageKey)
      um.setValue(sigma, forKey: kCIInputRadiusKey)
      // Full cl — Android's +(orig−lp)·cl response (the old ·0.8 halving had no analog).
      um.setValue(Double(min(amount, 1)), forKey: kCIInputIntensityKey)
      return um.outputImage?.cropped(to: rect) ?? img
    }
    guard let blur = CIFilter(name: "CIGaussianBlur"),
          let diss = CIFilter(name: "CIDissolveTransition") else { return img }
    let a = min(-amount, 1)
    blur.setValue(img, forKey: kCIInputImageKey)
    // Band is amount-independent like Android's (only the mix scales with |cl|).
    blur.setValue(sigma, forKey: kCIInputRadiusKey)
    guard let blurred = blur.outputImage?.cropped(to: rect) else { return img }
    diss.setValue(img, forKey: kCIInputImageKey)
    diss.setValue(blurred, forKey: "inputTargetImage")
    // Exactly mix(orig, lp, |cl|) == Android's negative branch (no ·0.6 halving analog).
    diss.setValue(Double(a), forKey: kCIInputTimeKey)
    return diss.outputImage?.cropped(to: rect) ?? img
  }

  /// Soft glow / bloom (Orton) — Android CpuEffects.bloom port (#27/R2). Threshold
  /// bright-pass on sRGB luma with the shared amount-adaptive knee `thresh = 0.72 -
  /// 0.30*amount` at 1/4 res, gaussian blur of the LINEAR bright layer, nearest
  /// upsample, LINEAR screen-composite with the bloom term pre-multiplied by amount —
  /// no trailing dissolve, so amount scales only the added light and no-bloom pixels
  /// stay untouched. MIRROR Android CpuEffects.bloom (same knee/ramp/screen math;
  /// see bloomKnee/bloomHighlightWeight in test/parity/parity_color_math.dart).
  /// Residual divergences vs Android (as close as CI allows): the 1/4 downsample is
  /// CI's bilinear (≈ a centered 2×2 average per 4×4 block, in LINEAR light) vs
  /// Android's origin-anchored 2×2 stride-2 average of sRGB bytes (#65), and the blur
  /// is gaussian σ=2 vs Android's radius-3 separable box (same variance per axis);
  /// clampedToExtent stands in for Android's edge-normalized box counts.
  private func applyBloom(_ img: CIImage, amount: Float, rect: CGRect) -> CIImage {
    ensureKernels()
    let amt = min(max(amount, 0), 1)
    if let brightK = bloomBrightKernel, let screenK = bloomScreenKernel,
       let blur = CIFilter(name: "CIGaussianBlur") {
      // (R2) Amount-adaptive bright-pass knee — MIRROR Android (`thresh = 0.72f - 0.30f * amount`).
      let thresh = 0.72 - 0.30 * amt
      let down = img.transformed(by: CGAffineTransform(scaleX: 0.25, y: 0.25))
      let downRect = down.extent
      if let bright = brightK.apply(extent: downRect, arguments: [down, thresh]) {
        blur.setValue(bright.clampedToExtent(), forKey: kCIInputImageKey)
        // σ=2 in low-res px == the per-axis variance of Android's radius-3 box blur.
        blur.setValue(2.0, forKey: kCIInputRadiusKey)
        if let blurred = blur.outputImage?.cropped(to: downRect) {
          // Nearest upsample == Android's nearest-upsampled screen source.
          let up = blurred.samplingNearest()
            .transformed(by: CGAffineTransform(scaleX: 4, y: 4))
            .cropped(to: rect)
          if let out = screenK.apply(extent: rect, arguments: [img, up, amt])?
                         .cropped(to: rect) {
            return out
          }
        }
      }
      return img
    }
    // Fallback (kernels didn't compile): the legacy contrast-crush + dissolve path
    // (pre-#27 semantics — different selection AND amount curve; kept only so a CIKL
    // compile failure can never break video).
    guard let hi = CIFilter(name: "CIColorControls"),
          let blur = CIFilter(name: "CIGaussianBlur"),
          let screen = CIFilter(name: "CIScreenBlendMode") else { return img }
    // Crush shadows + lift contrast so mostly bright areas survive into the glow.
    hi.setValue(img, forKey: kCIInputImageKey)
    hi.setValue(1.7, forKey: kCIInputContrastKey)
    hi.setValue(-0.35, forKey: kCIInputBrightnessKey)
    guard let bright = hi.outputImage else { return img }
    blur.setValue(bright, forKey: kCIInputImageKey)
    // Scale by the short side so the glow is orientation-stable and roughly
    // matches the Android (1/4-res) bloom spread.
    blur.setValue(Double(min(rect.width, rect.height)) * 0.018, forKey: kCIInputRadiusKey)
    guard let blurred = blur.outputImage?.cropped(to: rect) else { return img }
    screen.setValue(blurred, forKey: kCIInputImageKey)
    screen.setValue(img, forKey: kCIInputBackgroundImageKey)
    guard let screened = screen.outputImage?.cropped(to: rect) else { return img }
    guard let diss = CIFilter(name: "CIDissolveTransition") else { return screened }
    diss.setValue(img, forKey: kCIInputImageKey)
    diss.setValue(screened, forKey: "inputTargetImage")
    diss.setValue(Double(amt) * 0.85, forKey: kCIInputTimeKey)
    return diss.outputImage?.cropped(to: rect) ?? screened
  }

  /// Animated monochrome film grain. The noise field is shifted each [frame] so it
  /// shimmers like real grain instead of fixed sensor dust. (R6) Midtone luma
  /// response + 2px grain cells at 540p+ live in the kernel — MIRROR Android
  /// applyGrainVignette (the RNG itself stays iOS's sin-hash: a documented known
  /// divergence, texture matches but not the bit pattern).
  private func applyGrain(_ img: CIImage, amount: Float, rect: CGRect, frame: Int) -> CIImage {
    // Additive monochrome grain in sRGB (== Android character); per-pixel+frame hash kernel.
    ensureKernels()
    if let k = grainKernel {
      let f = Float(frame % 100000)
      // (R6) 2px grain cells when min(w,h) >= 540, 1px below — MIRROR Android
      // GRAIN_CELL_MIN_DIM / grainCellShift in test/parity/parity_color_math.dart.
      let cell: Float = min(rect.width, rect.height) >= 540 ? 2 : 1
      if let out = k.apply(extent: img.extent, roiCallback: { _, r in r },
                           arguments: [img, min(max(amount, 0), 1), f, cell])?.cropped(to: rect) {
        return out
      }
    }
    // Fallback (kernel didn't compile): the prior CIRandomGenerator overlay path
    // (no R6 response curve — Overlay has no per-pixel luma hook; fallback only).
    guard let noiseGen = CIFilter(name: "CIRandomGenerator")?.outputImage,
          let mono = CIFilter(name: "CIColorMatrix"),
          let overlay = CIFilter(name: "CIOverlayBlendMode") else { return img }
    let dx = CGFloat((frame &* 53) % 1024)
    let dy = CGFloat((frame &* 97) % 1024)
    let noise = noiseGen
      .transformed(by: CGAffineTransform(scaleX: 1.5, y: 1.5))
      .transformed(by: CGAffineTransform(translationX: dx, y: dy))
      .cropped(to: rect)
    // Collapse the colored noise to grayscale (so it's tonal grain, not chroma
    // speckle) and set its alpha to the grain strength for the overlay blend.
    let g: CGFloat = 0.333
    mono.setValue(noise, forKey: kCIInputImageKey)
    mono.setValue(CIVector(x: g, y: g, z: g, w: 0), forKey: "inputRVector")
    mono.setValue(CIVector(x: g, y: g, z: g, w: 0), forKey: "inputGVector")
    mono.setValue(CIVector(x: g, y: g, z: g, w: 0), forKey: "inputBVector")
    mono.setValue(CIVector(x: 0, y: 0, z: 0, w: CGFloat(min(max(amount, 0), 1)) * 0.4),
                  forKey: "inputAVector")
    guard let grain = mono.outputImage?.cropped(to: rect) else { return img }
    overlay.setValue(grain, forKey: kCIInputImageKey)
    overlay.setValue(img, forKey: kCIInputBackgroundImageKey)
    return overlay.outputImage?.cropped(to: rect) ?? img
  }

  /// Gentle corner darkening to pull focus to the face — Android CpuEffects
  /// applyGrainVignette port (#28): sRGB multiply by `1 - amount * smoothstep(0.55,
  /// 1.0, dist/halfDiagonal)` (corner = 1.0 → fully black at amount=1). MIRROR
  /// Android (same constants; Android's per-channel `.toInt()` truncation is the
  /// only residual, sub-LSB). Falls back to CIVignetteEffect if the kernel didn't
  /// compile (Apple's linear-space curve — pre-#28 semantics).
  private func applyVignette(_ img: CIImage, amount: Float, rect: CGRect) -> CIImage {
    ensureKernels()
    let a = min(max(amount, 0), 1)
    if let k = vignetteKernel {
      let cx = Float(rect.midX), cy = Float(rect.midY)
      let invHalfDiag = 1 / max((cx * cx + cy * cy).squareRoot(), 1e-6)
      if let out = k.apply(extent: img.extent,
                           arguments: [img, CIVector(x: rect.midX, y: rect.midY),
                                       invHalfDiag, a])?.cropped(to: rect) {
        return out
      }
    }
    guard let v = CIFilter(name: "CIVignetteEffect") else { return img }
    v.setValue(img, forKey: kCIInputImageKey)
    v.setValue(CIVector(x: rect.midX, y: rect.midY), forKey: kCIInputCenterKey)
    v.setValue(Double(max(rect.width, rect.height)) * 0.72, forKey: kCIInputRadiusKey)
    v.setValue(Double(a) * 1.3, forKey: kCIInputIntensityKey)
    return v.outputImage?.cropped(to: rect) ?? img
  }

  /// MPImage orientation that rotates the buffer upright for detection. The
  /// exact orientation/sign pairing with FaceEffects.map is a device-validation
  /// item (if portrait overlays land rotated, swap .right/.left).
  private static func orientation(forDegrees d: Int) -> UIImage.Orientation {
    switch d {
    case 90: return .right
    case 180: return .down
    case 270: return .left
    default: return .up
    }
  }

  /// Renders the (YUV) source frame into a pooled BGRA buffer that MediaPipe's
  /// `MPImage(pixelBuffer:)` accepts. The same buffer feeds both detectors; each
  /// MPImage retains it until its async detection finishes, so the pool recycles
  /// it safely. Returns nil on allocation failure.
  private func detectionBuffer(from src: CVPixelBuffer) -> CVPixelBuffer? {
    let w = CVPixelBufferGetWidth(src)
    let h = CVPixelBufferGetHeight(src)
    // Downscale the detection input toward ~384px on the long side (1.7 — mirrors
    // Android's fillDetectBitmap target). MediaPipe normalises landmarks and the seg
    // mask is upscaled at consumption, so nothing downstream changes — just less GPU
    // work per frame and a fresher snapshot. At the default rung the integer scale
    // keeps it a clean box resample with the SHORT side clamped at ~256px
    // (detection quality, bit-exact with pre-rescue behavior).
    // Adaptive sync input: the provider steps 384→320→256 (short-side floor
    // 256→224→192 in lockstep) when the sync budget is under pressure — cheaper
    // inference beats surrendering frame-exactness (async is the true last
    // resort). The buffer is shared with seg/pose; the seg mask is upscaled at
    // consumption, so a smaller input stays valid.
    let sync = faceLandmarks.syncDesired()
    let target = sync ? faceLandmarks.syncDetectLong : Self.detectTarget
    let minShort = sync ? faceLandmarks.syncDetectMinShort : Self.detectMinShort
    let dw: Int
    let dh: Int
    let f: CGFloat
    if minShort >= Self.detectMinShort {
      let longScale = max(1, max(w, h) / target)
      let shortCap = max(1, min(w, h) / minShort)
      let scale = max(1, min(longScale, shortCap))
      dw = max(1, w / scale)
      dh = max(1, h / scale)
      f = 1.0 / CGFloat(scale)
    } else {
      // Fractional rescue rungs (MIRROR Android fillDetectBitmap): with integer
      // decimation the 384→320→256 ladder collapsed to the SAME buffer at every
      // common capture size (the rescue was inert) — the deeper rungs lower the
      // short-side floor in lockstep and scale fractionally so each rung actually
      // shrinks the input.
      let scale = max(1.0, min(Double(max(w, h)) / Double(target),
                               Double(min(w, h)) / Double(minShort)))
      dw = max(1, Int(Double(w) / scale))
      dh = max(1, Int(Double(h) / scale))
      f = CGFloat(1.0 / scale)
    }
    ensureDetectPool(width: dw, height: dh)
    guard let pool = detectPool else { return nil }
    var out: CVPixelBuffer?
    guard CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &out) == kCVReturnSuccess,
          let dst = out else { return nil }
    var img = CIImage(cvPixelBuffer: src)
    if f < 1 {
      img = img.transformed(by: CGAffineTransform(scaleX: f, y: f))
    }
    // Render on the dedicated low-priority detect context so this submit doesn't serialize
    // ahead of the grade render on the shared queue (latency fix — see `detectCtx`).
    detectCtx.render(img, to: dst,
                     bounds: CGRect(x: 0, y: 0, width: dw, height: dh), colorSpace: sRGB)
    return dst
  }

  private func ensureDetectPool(width: Int, height: Int) {
    if detectPool != nil && detectW == width && detectH == height { return }
    detectW = width; detectH = height
    let attrs: [String: Any] = [
      kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
      kCVPixelBufferWidthKey as String: width,
      kCVPixelBufferHeightKey as String: height,
      kCVPixelBufferIOSurfacePropertiesKey as String: [:],
      kCVPixelBufferMetalCompatibilityKey as String: true,
    ]
    var pool: CVPixelBufferPool?
    CVPixelBufferPoolCreate(kCFAllocatorDefault, nil, attrs as CFDictionary, &pool)
    detectPool = pool
  }

  private func ensurePool(width: Int, height: Int) {
    if pixelBufferPool != nil && poolW == width && poolH == height { return }
    poolW = width; poolH = height
    let attrs: [String: Any] = [
      kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
      kCVPixelBufferWidthKey as String: width,
      kCVPixelBufferHeightKey as String: height,
      kCVPixelBufferIOSurfacePropertiesKey as String: [:],
      kCVPixelBufferMetalCompatibilityKey as String: true,
    ]
    var pool: CVPixelBufferPool?
    CVPixelBufferPoolCreate(kCFAllocatorDefault, nil, attrs as CFDictionary, &pool)
    pixelBufferPool = pool
  }

  /// Converts the finished BGRA buffer to an I420 frame buffer for output (colour fix).
  ///
  /// We render effects into a `kCVPixelFormatType_32BGRA` buffer (CoreGraphics overlays need
  /// it), but handing that BGRA frame back through flutter_webrtc coloured-cast the effect
  /// ("red/reversed") while the camera's own biplanar-YUV passthrough rendered correctly. The
  /// previous fix re-encoded BGRA→NV12 via CoreImage and leaned on `CVBufferPropagateAttachments`
  /// to carry the source's YCbCr matrix/range — but camera capture buffers commonly tag those
  /// ShouldNotPropagate, so the NV12 buffer got no matrix and CoreImage's guessed encode matrix
  /// disagreed with the downstream decode (the swap/cast). It also silently fell back to raw
  /// BGRA on any pool failure.
  ///
  /// Now we MIRROR ANDROID (which returns a `VideoFrame(I420Buffer, …)` and is colour-correct):
  /// wrap the sRGB-tagged 32BGRA buffer and call WebRTC's own `toI420()`. That runs libyuv
  /// `ARGBToI420` (FOURCC_ARGB == B,G,R,A in memory on little-endian == our 32BGRA — the
  /// unit-tested, non-swapping path) and yields a fixed BT.601 video-range I420. Both the local
  /// preview renderer and the encoder consume I420 natively, so the colour matrix is owned
  /// end-to-end and cannot mismatch. `toI420` is non-optional and does not fail on a valid
  /// 32BGRA buffer, so there is no silent-fallback path left.
  private func wrapForOutput(_ bgra: CVPixelBuffer) -> RTCVideoFrameBuffer {
    return RTCCVPixelBuffer(pixelBuffer: bgra).toI420()
  }

  /// 512×512 square LUT (8×8 tiles of 64×64) → Float32 RGBA premultiplied cube,
  /// ordered with R fastest, then G, then B (what CIColorCube expects).
  private static func makeCubeData(from cg: CGImage, dimension d: Int) -> Data {
    let tilesPerRow = 8
    let tile = d              // 64
    let imgW = tilesPerRow * tile
    let imgH = tilesPerRow * tile
    var src = [UInt8](repeating: 0, count: imgW * imgH * 4)
    let cs = CGColorSpace(name: CGColorSpace.sRGB)!
    guard let ctx = CGContext(data: &src, width: imgW, height: imgH,
                              bitsPerComponent: 8, bytesPerRow: imgW * 4, space: cs,
                              bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else {
      return Data()
    }
    // NO flip here. A CGBitmapContext stores its rows top-first (memory row 0 == the TOP of the drawn
    // image), which is exactly what the cube reader below wants (green 0 / blue-tile-row 0 at buffer
    // row 0, same as the Android GL path). An earlier "fix" flipped the context, which mirrored the LUT
    // vertically (verified: with the flip, memory row 0 is the image's BOTTOM row) and made every LUT
    // filter / preset render in false colours (red faces, green background).
    ctx.draw(cg, in: CGRect(x: 0, y: 0, width: imgW, height: imgH))

    var cube = [Float](repeating: 0, count: d * d * d * 4)
    var o = 0
    for b in 0..<d {
      let baseX = (b % tilesPerRow) * tile
      let baseY = (b / tilesPerRow) * tile
      for g in 0..<d {
        let py = baseY + g
        for r in 0..<d {
          let px = baseX + r
          let p = (py * imgW + px) * 4
          cube[o + 0] = Float(src[p + 0]) / 255.0
          cube[o + 1] = Float(src[p + 1]) / 255.0
          cube[o + 2] = Float(src[p + 2]) / 255.0
          cube[o + 3] = 1.0
          o += 4
        }
      }
    }
    return cube.withUnsafeBufferPointer { Data(buffer: $0) }
  }
}
