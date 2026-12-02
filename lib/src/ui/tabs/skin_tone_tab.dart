part of '../live_filter_bottom_sheet.dart';

// ---------------------------------------------------------------- SKIN TONE

/// Pick a skin-tone preset and the sheet slider becomes that tone's strength ("Pink intensity").
/// The separate warm/cool hue shift lives behind its own "Tone shift" chip so the two never get mixed up.
class _SkinToneTab extends StatefulWidget {
  const _SkinToneTab({required this.onReport});

  final _TabReport onReport;

  @override
  State<_SkinToneTab> createState() => _SkinToneTabState();
}

class _SkinToneTabState extends State<_SkinToneTab> {
  late bool shiftMode = _SheetScope.of(context).controller.config.skinToneShift != 0;
  late int seenResetVersion = _SheetScope.of(context).controller.resetVersion;

  _SliderSpec? _specFor(LiveFilterSheetController controller) {
    final lf = _SheetScope.of(context);
    if (shiftMode) {
      return _SliderSpec(
        key: "skin_tone_shift",
        listenId: LiveFilterSheetController.skinId,
        label: lf.strings.toneShift,
        valueOf: () => controller.config.skinToneShift,
        onChanged: controller.onChangeSkinToneShift,
        min: -1,
      );
    }

    final tone = VideoEffectsSkinTones.byKey(controller.config.skinColor);
    if (tone == null) return null;

    return _SliderSpec(
      key: "skin_tone_${tone.key}",
      listenId: LiveFilterSheetController.skinId,
      label: "${tone.label} ${lf.strings.intensity}",
      valueOf: () => controller.config.skinColorIntensity,
      onChanged: controller.onChangeSkinToneIntensity,
    );
  }

  @override
  Widget build(BuildContext context) {
    final lf = _SheetScope.of(context);
    return ListenableBuilder(
      listenable: lf.controller.listenable(LiveFilterSheetController.skinId),
      builder: (context, _) {
        final controller = lf.controller;
        final s = controller.config;

        // Reset puts the tab back to "None", including the tone-shift mode.
        if (seenResetVersion != controller.resetVersion) {
          seenResetVersion = controller.resetVersion;
          shiftMode = false;
        }
        final spec = _specFor(controller);

        // The sheet ignores this unless the slider's key changed, so reporting on every build is cheap.
        WidgetsBinding.instance.addPostFrameCallback((_) {
          if (mounted) widget.onReport(spec, null);
        });

        // Same thumbnail row as the Presets tab: None, one thumbnail per tone, then Tone shift.
        final tones = VideoEffectsSkinTones.all;
        return _HorizontalItems(
          itemCount: tones.length + 2,
          itemBuilder: (context, index) {
            if (index == 0) {
              return _ThumbItem(
                label: lf.strings.none,
                isSelected: s.skinColor == null && !shiftMode,
                onTap: () {
                  setState(() => shiftMode = false);
                  controller.onSelectSkinTone(null);
                },
                child: const _NoneIcon(),
              );
            }

            if (index == tones.length + 1) {
              return _ThumbItem(
                label: lf.strings.toneShift,
                isSelected: shiftMode,
                onTap: () {
                  if (shiftMode) {
                    // Tapping it again turns the shift off (back to None).
                    setState(() => shiftMode = false);
                    controller.onClearToneShift();
                  } else {
                    setState(() => shiftMode = true);
                    controller.onSelectToneShiftMode();
                  }
                },
                child: Image.asset(
                  LiveFilterAssets.path('previews/skin_toneshift.jpg'),
                  fit: BoxFit.cover,
                  cacheWidth: 200,
                  gaplessPlayback: true,
                  errorBuilder: (_, _, _) => Container(
                    color: lf.theme.onSheet(0.12),
                    alignment: Alignment.center,
                    child: Icon(Icons.tune_rounded, size: 26, color: lf.theme.onSheetColor),
                  ),
                ),
              );
            }

            final tone = tones[index - 1];
            return _ThumbItem(
              label: tone.label,
              isSelected: s.skinColor == tone.key && !shiftMode,
              onTap: () {
                setState(() => shiftMode = false);
                controller.onSelectSkinTone(tone.key);
              },
              child: Image.asset(
                VideoEffectsFilters.skinPreviewFor(tone.key),
                fit: BoxFit.cover,
                cacheWidth: 200,
                gaplessPlayback: true,
                errorBuilder: (_, _, _) => Container(color: lf.theme.onSheet(0.1)),
              ),
            );
          },
        );
      },
    );
  }
}

