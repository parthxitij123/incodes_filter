import 'dart:async';

import 'package:flutter/material.dart';
import 'package:tingle_live_filter/tingle_live_filter.dart';

/// Small live readout of the native pipeline: frames per second, processing time,
/// device tier and degrade level (read from [LiveFilterService.processor]).
class PerfOverlay extends StatefulWidget {
  const PerfOverlay({super.key});

  @override
  State<PerfOverlay> createState() => _PerfOverlayState();
}

class _PerfOverlayState extends State<PerfOverlay> {
  static const Duration _window = Duration(seconds: 1);
  static const List<String> _tiers = ['Budget', 'Low', 'Mid', 'Flagship'];

  Timer? _timer;
  EffectsPerfStats? _stats;

  @override
  void initState() {
    super.initState();
    _timer = Timer.periodic(_window, (_) => _poll());
  }

  Future<void> _poll() async {
    final processor = LiveFilterService.instance.processor;
    if (processor == null) return;
    try {
      // reset: true = each reading covers only the last window.
      final stats = await processor.perfStats(reset: true);
      if (mounted) setState(() => _stats = stats);
    } catch (_) {
      // Stats are best-effort (null while nothing is attached).
    }
  }

  @override
  void dispose() {
    _timer?.cancel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final processor = LiveFilterService.instance.processor;
    final s = _stats;
    final lines = <String>[
      if (processor == null) 'Filter engine not attached',
      if (s != null) ...[
        'FPS ${(s.frames / _window.inSeconds).toStringAsFixed(0)}',
        'mean ${s.meanMs.toStringAsFixed(1)} ms · p95 ${s.p95Ms.toStringAsFixed(1)} ms',
        'tier ${s.tier >= 0 && s.tier < _tiers.length ? _tiers[s.tier] : s.tier}',
      ],
      if (s == null && processor != null) 'No frames yet (no effect active?)',
    ];

    return Container(
      padding: const EdgeInsets.all(8),
      decoration: BoxDecoration(color: Colors.black54, borderRadius: BorderRadius.circular(8)),
      child: DefaultTextStyle(
        style: const TextStyle(color: Colors.white, fontSize: 11, fontFamily: 'monospace'),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: [
            for (final line in lines) Text(line),
            if (processor != null)
              ValueListenableBuilder<int>(
                valueListenable: processor.degradeLevel,
                builder: (_, level, _) => Text('degrade level $level'),
              ),
          ],
        ),
      ),
    );
  }
}
