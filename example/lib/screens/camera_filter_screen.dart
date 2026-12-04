import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_webrtc/flutter_webrtc.dart';
import 'package:incodes_filter/incodes_filter.dart';

import '../sample_licenses.dart';
import 'perf_overlay.dart';

/// Camera preview with the filter applied. No RTC SDK and no keys needed.
///
/// The filter edits frames in place on a flutter_webrtc camera track. Here the demo
/// opens that track itself and hands it to the service through the LiveKit provider
/// (whose only input is "which track to filter"). In a real live, the RTC SDK's
/// published track is used instead: see `lib/integrations/`.
class CameraFilterScreen extends StatefulWidget {
  const CameraFilterScreen({super.key});

  @override
  State<CameraFilterScreen> createState() => _CameraFilterScreenState();
}

class _CameraFilterScreenState extends State<CameraFilterScreen> {
  final LiveFilterService _service = LiveFilterService.instance;
  final RTCVideoRenderer _renderer = RTCVideoRenderer();

  MediaStream? _stream;
  MediaStreamTrack? _track;
  bool _isFrontCamera = true;
  bool _showPerf = false;
  String? _error;

  @override
  void initState() {
    super.initState();
    _start();
  }

  Future<void> _start() async {
    try {
      await _renderer.initialize();

      // flutter_webrtc asks for the camera permission itself.
      final stream = await navigator.mediaDevices.getUserMedia({
        'audio': false,
        'video': {
          'facingMode': 'user',
          'width': {'ideal': 1280},
          'height': {'ideal': 720},
          'frameRate': {'ideal': 30},
        },
      });
      final track = stream.getVideoTracks().firstOrNull;
      if (track == null) throw StateError('No camera track');

      _stream = stream;
      _track = track;
      _renderer.srcObject = stream;

      // 1. Tell the service which track to filter.
      _service.setProvider(
        LiveFilterProvider.liveKit,
        trackGetter: () => _track,
      );
      // 2. Attach the native effects processor to that track.
      await _service.onSyncTrack();

      if (mounted) setState(() {});
    } catch (e) {
      if (mounted) setState(() => _error = '$e');
    }
  }

  Future<void> _switchCamera() async {
    final track = _track;
    if (track == null) return;
    final isFront = await Helper.switchCamera(
      track,
    ); // same track, so the processor stays attached
    await _service.setFrontCamera(isFront); // keeps the watermark readable
    setState(() => _isFrontCamera = !_isFrontCamera);
  }

  Future<void> _reset() async {
    await _service.reset();
    if (mounted) setState(() {});
  }

  /// The sheet comes from the package. The Translate button in the app bar shows how to
  /// pass your own [LiveFilterStrings] (your localization) and [LiveFilterTheme] (your colors).
  Future<void> _openSheet() async {
    await LiveFilterBottomSheet.show(
      context,
      theme: _custom ? _customTheme : const LiveFilterTheme(),
      strings: _custom ? _customStrings : const LiveFilterStrings(),
    );
    if (mounted) setState(() {});
  }

  bool _custom = false;

  static const _customTheme = LiveFilterTheme(
    sheetColor: Color(0xFF101820),
    accentColor: Color(0xFF00C2A8),
    accentGradient: LinearGradient(
      colors: [Color(0xFF00E0C0), Color(0xFF008C7A)],
    ),
    sheetRadius: 12,
  );

  static const _customStrings = LiveFilterStrings(
    presets: "Preajustes",
    filters: "Filtros",
    retouch: "Retoque",
    skinTone: "Tono de piel",
    makeup: "Maquillaje",
    accessories: "Accesorios",
    effects: "Efectos",
    reset: "Restablecer",
    none: "Ninguno",
  );

  @override
  void dispose() {
    unawaited(_stop());
    super.dispose();
  }

  Future<void> _stop() async {
    final track = _track;
    final stream = _stream;
    _track = null;
    _stream = null;
    // Releases the native session and resets the effects for the next session.
    await _service.onDispose();
    await track?.stop();
    await stream?.dispose();
    _renderer.srcObject = null;
    await _renderer.dispose();
  }

  /// Try the offline license check: pick a sample license and watch the INCODESBEAUTY watermark come and go.
  Future<void> _setLicense(String? value) async {
    final key = value == 'corrupted' ? SampleLicenses.corrupted : value;
    final status = await IncodesBeauty.init(licenseKey: key);
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('License status: ${status.name}'), duration: const Duration(seconds: 2)));
  }

  @override
  Widget build(BuildContext context) {
    final processor = _service.processor;

    return Scaffold(
      backgroundColor: Colors.black,
      appBar: AppBar(
        title: const Text('Camera filter'),
        actions: [
          PopupMenuButton<String?>(
            tooltip: 'License',
            icon: const Icon(Icons.verified_user_outlined),
            onSelected: _setLicense,
            itemBuilder: (_) => const [
              PopupMenuItem(value: SampleLicenses.valid, child: Text('Valid license (this app)')),
              PopupMenuItem(value: SampleLicenses.otherApp, child: Text('License for another app')),
              PopupMenuItem(value: 'corrupted', child: Text('Corrupted license')),
              PopupMenuItem(value: '', child: Text('No license')),
            ],
          ),
          IconButton(
            tooltip: "Custom theme and Spanish strings",
            icon: Icon(_custom ? Icons.translate : Icons.translate_outlined),
            onPressed: () => setState(() => _custom = !_custom),
          ),
          IconButton(
            tooltip: 'Switch camera',
            icon: const Icon(Icons.cameraswitch),
            onPressed: _switchCamera,
          ),
          IconButton(
            tooltip: 'Performance',
            icon: Icon(_showPerf ? Icons.speed : Icons.speed_outlined),
            onPressed: () => setState(() => _showPerf = !_showPerf),
          ),
          IconButton(
            tooltip: 'Reset',
            icon: const Icon(Icons.restart_alt),
            onPressed: _reset,
          ),
        ],
      ),
      body: _error != null
          ? Center(
              child: Text(
                'Camera error:\n$_error',
                textAlign: TextAlign.center,
                style: const TextStyle(color: Colors.white),
              ),
            )
          : Stack(
              fit: StackFit.expand,
              children: [
                RTCVideoView(
                  _renderer,
                  mirror: _isFrontCamera,
                  objectFit: RTCVideoViewObjectFit.RTCVideoViewObjectFitCover,
                ),
                if (_showPerf)
                  const Positioned(top: 8, left: 8, child: PerfOverlay()),
                if (processor != null)
                  Positioned(
                    top: 8,
                    right: 8,
                    child: ValueListenableBuilder<bool>(
                      valueListenable: processor.faceTracked,
                      builder: (_, tracked, _) => tracked
                          ? const SizedBox.shrink()
                          : const _Chip(
                              text: 'No face found: face effects paused',
                            ),
                    ),
                  ),
                if (!_service.isReady && _track != null)
                  const Center(
                    child: _Chip(text: 'Starting the filter engine…'),
                  ),
              ],
            ),
      floatingActionButton: FloatingActionButton.extended(
        onPressed: _track == null ? null : _openSheet,
        icon: const Icon(Icons.auto_awesome),
        label: const Text('Effects'),
      ),
      floatingActionButtonLocation: FloatingActionButtonLocation.centerFloat,
    );
  }
}

class _Chip extends StatelessWidget {
  const _Chip({required this.text});

  final String text;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
      decoration: BoxDecoration(
        color: Colors.black54,
        borderRadius: BorderRadius.circular(16),
      ),
      child: Text(
        text,
        style: const TextStyle(color: Colors.white, fontSize: 12),
      ),
    );
  }
}
