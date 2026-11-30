#
# tingle_live_filter: native half of the live filter engine.
# CocoaPods only: MediaPipeTasksVision and WebRTC-SDK have no Swift Package.
#
Pod::Spec.new do |s|
  s.name             = 'tingle_live_filter'
  s.version          = '0.0.1'
  s.summary          = 'Tingle live filter engine (LUT grading, beauty, makeup, accessories, background blur).'
  s.description      = <<-DESC
Registers an in-place frame processor on the flutter_webrtc LocalVideoTrack and renders with
CoreImage + MediaPipe. Feeds Zego custom capture and the Agora external video source.
Contains code vendored from the MIT-licensed utd_video_effects_kit.
                       DESC
  s.homepage         = 'https://example.invalid/tingle_live_filter'
  s.license          = { :file => '../LICENSE' }
  s.author           = { 'Incodes' => 'dev@example.invalid' }
  s.source           = { :path => '.' }
  s.source_files     = 'Classes/**/*'
  s.resource_bundles = { 'tingle_live_filter_privacy' => ['Resources/PrivacyInfo.xcprivacy'] }

  s.dependency 'Flutter'
  # Same pins tingle_main's TingleFilterEngine pod used (docs/plan.md §2). Bump WebRTC versions together only.
  s.dependency 'WebRTC-SDK', '144.7559.09' # exact build flutter_webrtc 1.6.0 / livekit_client 2.11 pin
  s.dependency 'flutter_webrtc'            # LocalVideoTrack + ExternalVideoProcessingDelegate
  s.dependency 'zego_express_engine'       # ZEGO custom video capture (FilterFrameBridge ZegoSink)
  s.dependency 'MediaPipeTasksVision', '1.0.0' # face landmarker / segmenter / pose (version tingle_main resolved)

  s.platform         = :ios, '16.0'
  s.swift_version    = '5.0'
  s.static_framework = true
  s.pod_target_xcconfig = { 'DEFINES_MODULE' => 'YES', 'EXCLUDED_ARCHS[sdk=iphonesimulator*]' => 'i386' }
end
