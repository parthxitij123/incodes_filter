import 'package:flutter/material.dart';

/// What one integration file shows, for the in-app index.
class IntegrationGuide {
  const IntegrationGuide({required this.title, required this.file, required this.steps});

  final String title;
  final String file;
  final List<String> steps;

  static const List<IntegrationGuide> all = [
    IntegrationGuide(
      title: 'LiveKit',
      file: 'lib/integrations/livekit_integration.dart',
      steps: [
        'Publish a camera LocalVideoTrack.',
        'setProvider(LiveFilterProvider.liveKit, trackGetter: () => track.mediaStreamTrack).',
        'Call onSyncTrack() after every publish / camera restart (switching camera creates a new track).',
        'onDetach() when the track goes away, onDispose() when the live ends.',
      ],
    ),
    IntegrationGuide(
      title: 'ZEGO',
      file: 'lib/integrations/zego_integration.dart',
      steps: [
        'Create the engine, then enableCustomVideoCapture(true) (CVPixelBuffer on iOS, RawData on Android).',
        'setProvider(LiveFilterProvider.zego).',
        'LiveFilterCameraBridge.instance.start(target: "zego"): the native sink feeds ZEGO directly.',
        'startPreview / startPublishingStream as usual.',
        'Camera off: setPaused(true). Stop: bridge.stop(), onDispose(), enableCustomVideoCapture(false).',
      ],
    ),
    IntegrationGuide(
      title: 'Agora',
      file: 'lib/integrations/agora_integration.dart',
      steps: [
        'setExternalVideoSource(enabled: true, sourceType: videoFrame).',
        'setProvider(LiveFilterProvider.agora) and LiveFilterCameraBridge.instance.start(target: "agora").',
        'Listen to bridge.frames, pushVideoFrame each one, then call onFrameConsumed().',
        'Join with publishCustomVideoTrack: true, publishCameraTrack: false.',
        'Stop: cancel the listener, bridge.stop(), onDispose(), setExternalVideoSource(enabled: false).',
      ],
    ),
  ];
}

/// Shows the steps of one integration and where its code is.
class IntegrationInfoScreen extends StatelessWidget {
  const IntegrationInfoScreen({super.key, required this.guide});

  final IntegrationGuide guide;

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: Text('${guide.title} integration')),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          Text('Code: example/${guide.file}', style: Theme.of(context).textTheme.titleSmall),
          const SizedBox(height: 8),
          const Text('This file is reference code. It needs your own SDK credentials (search for <YOUR_), so it is not run from this app.'),
          const SizedBox(height: 16),
          for (final (i, step) in guide.steps.indexed)
            ListTile(leading: CircleAvatar(radius: 12, child: Text('${i + 1}', style: const TextStyle(fontSize: 12))), title: Text(step)),
        ],
      ),
    );
  }
}
