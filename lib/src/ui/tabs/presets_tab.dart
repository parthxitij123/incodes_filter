part of '../live_filter_bottom_sheet.dart';

// ------------------------------------------------------------------ PRESETS

class _PresetsTab extends StatelessWidget {
  const _PresetsTab();

  @override
  Widget build(BuildContext context) {
    final lf = _SheetScope.of(context);
    final controller = lf.controller;

    return _HorizontalItems(
      itemCount: VideoEffectsPresets.all.length + 1,
      itemBuilder: (context, index) {
        final FilterPreset? preset = index == 0 ? null : VideoEffectsPresets.all[index - 1];

        return ListenableBuilder(
          listenable: controller.listenable(LiveFilterSheetController.presetId(preset?.key)),
          builder: (context, _) => _ThumbItem(
            label: preset == null ? lf.strings.none : preset.label,
            isSelected: controller.selectedPresetKey == preset?.key,
            onTap: () => controller.onSelectPreset(preset),
            child: preset == null
                ? const _NoneIcon()
                : Image.asset(
                    VideoEffectsPresets.previewAsset(preset.key),
                    fit: BoxFit.cover,
                    cacheWidth: 200,
                    gaplessPlayback: true,
                    errorBuilder: (_, _, _) => Container(color: lf.theme.onSheet(0.1)),
                  ),
          ),
        );
      },
    );
  }
}

