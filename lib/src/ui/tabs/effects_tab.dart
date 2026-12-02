part of '../live_filter_bottom_sheet.dart';

// ------------------------------------------------------------------ EFFECTS

class _EffectsTab extends StatelessWidget {
  const _EffectsTab({required this.onReport});

  final _TabReport onReport;

  @override
  Widget build(BuildContext context) {
    final lf = _SheetScope.of(context);
    return ListenableBuilder(
      listenable: lf.controller.listenable(LiveFilterSheetController.effectsId),
      builder: (context, _) {
        final controller = lf.controller;
        _SliderSpec spec(String key, double Function() read, ValueChanged<double> change) =>
            _SliderSpec(key: "effects_$key", listenId: LiveFilterSheetController.effectsId, valueOf: read, onChanged: change);
        final s = controller.config;

        return _ToolPanelTab(
          onReport: onReport,
          tools: [
            _Tool(label: lf.strings.backgroundBlur, icon: Icons.blur_circular_rounded, slider: spec("blur", () => controller.config.backgroundBlur, controller.onChangeBackgroundBlur)),
            _Tool(label: lf.strings.glow, icon: Icons.light_mode_outlined, slider: spec("glow", () => controller.config.glow, controller.onChangeGlow)),
            _Tool(label: lf.strings.filmGrain, icon: Icons.grain_rounded, slider: spec("grain", () => controller.config.grain, controller.onChangeGrain)),
            _Tool(label: lf.strings.vignette, icon: Icons.vignette_rounded, slider: spec("vignette", () => controller.config.vignette, controller.onChangeVignette)),
          ],
          activeValues: [s.backgroundBlur, s.glow, s.grain, s.vignette],
        );
      },
    );
  }
}

