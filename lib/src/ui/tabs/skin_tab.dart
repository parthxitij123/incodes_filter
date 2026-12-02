part of '../live_filter_bottom_sheet.dart';

// ------------------------------------------------------------ SKIN & RETOUCH

class _SkinTab extends StatelessWidget {
  const _SkinTab({required this.onReport});

  final _TabReport onReport;

  @override
  Widget build(BuildContext context) {
    final lf = _SheetScope.of(context);
    return ListenableBuilder(
      listenable: lf.controller.listenable(LiveFilterSheetController.skinId),
      builder: (context, _) {
        final controller = lf.controller;
        _SliderSpec spec(String key, double Function() read, ValueChanged<double> change, {double min = 0}) =>
            _SliderSpec(key: "skin_$key", listenId: LiveFilterSheetController.skinId, valueOf: read, onChanged: change, min: min);
        final s = controller.config;

        return _ToolPanelTab(
          onReport: onReport,
          tools: [
            _Tool(label: lf.strings.smoothing, icon: Icons.blur_on_rounded, slider: spec("smoothing", () => controller.config.smoothing, controller.onChangeSmoothing)),
            _Tool(label: lf.strings.whitening, icon: Icons.brightness_high_rounded, slider: spec("whitening", () => controller.config.whitening, controller.onChangeWhitening)),
            _Tool(label: lf.strings.clarity, icon: Icons.hdr_strong_rounded, slider: spec("clarity", () => controller.config.clarity, controller.onChangeClarity, min: -1)),
            _Tool(
              label: lf.strings.teethWhitening,
              icon: Icons.sentiment_satisfied_alt_rounded,
              slider: spec("teeth", () => controller.config.teethWhitening, controller.onChangeTeethWhitening),
            ),
            _Tool(
              label: lf.strings.eyeBrightening,
              icon: Icons.remove_red_eye_outlined,
              slider: spec("eyes", () => controller.config.eyeBrightening, controller.onChangeEyeBrightening),
            ),
            _Tool(label: lf.strings.underEye, icon: Icons.visibility_outlined, slider: spec("under_eye", () => controller.config.underEyeBrightening, controller.onChangeUnderEye)),
            _Tool(label: lf.strings.contour, icon: Icons.face_retouching_natural_rounded, slider: spec("contour", () => controller.config.contour, controller.onChangeContour)),
            _Tool(label: lf.strings.highlight, icon: Icons.wb_sunny_outlined, slider: spec("highlight", () => controller.config.highlight, controller.onChangeHighlight)),
          ],
          activeValues: [s.smoothing, s.whitening, s.clarity, s.teethWhitening, s.eyeBrightening, s.underEyeBrightening, s.contour, s.highlight],
        );
      },
    );
  }
}

