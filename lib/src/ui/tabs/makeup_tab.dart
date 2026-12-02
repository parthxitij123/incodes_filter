part of '../live_filter_bottom_sheet.dart';

// ------------------------------------------------------------------- MAKEUP

class _MakeupTab extends StatelessWidget {
  const _MakeupTab({required this.onReport});

  final _TabReport onReport;

  @override
  Widget build(BuildContext context) {
    final lf = _SheetScope.of(context);
    return ListenableBuilder(
      listenable: lf.controller.listenable(LiveFilterSheetController.makeupId),
      builder: (context, _) {
        final controller = lf.controller;
        final s = controller.config;
        final activeLook = controller.activeLookKey;

        return _ToolPanelTab(
          onReport: onReport,
          tools: [
            _Tool(
              label: lf.strings.looks,
              icon: Icons.auto_awesome_rounded,
              isActive: activeLook != null,
              // Thumbnail row (same look as Presets / Skin Tone): None + one portrait per look.
              panelHeight: 84,
              panel: SizedBox(
                height: 84,
                child: ListView.separated(
                  scrollDirection: Axis.horizontal,
                  padding: const EdgeInsets.symmetric(horizontal: 16),
                  itemCount: VideoEffectsMakeup.looks.length + 1,
                  separatorBuilder: (_, _) => const SizedBox(width: 10),
                  itemBuilder: (context, index) {
                    if (index == 0) {
                      return Align(
                        alignment: Alignment.topCenter,
                        child: _ThumbItem(
                          label: lf.strings.none,
                          isSelected: activeLook == null && s.lipstick == null && s.eyeshadow == null && s.blush == null && s.eyeColor == null,
                          onTap: () => controller.onSelectLook(null),
                          child: const _NoneIcon(),
                        ),
                      );
                    }

                    final look = VideoEffectsMakeup.looks[index - 1];
                    return Align(
                      alignment: Alignment.topCenter,
                      child: _ThumbItem(
                        label: look.label,
                        isSelected: activeLook == look.key,
                        onTap: () => controller.onSelectLook(look),
                        child: Image.asset(
                          look.preview,
                          fit: BoxFit.cover,
                          cacheWidth: 200,
                          gaplessPlayback: true,
                          errorBuilder: (_, _, _) => Container(color: lf.theme.onSheet(0.1)),
                        ),
                      ),
                    );
                  },
                ),
              ),
            ),
            _Tool(
              label: lf.strings.lipstick,
              iconAsset: LiveFilterAssets.path("icons/ic_makeup_lipstick.png"),
              isActive: s.lipstick != null,
              panelHeight: 78,
              panel: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  _ShadeRow(shades: VideoEffectsMakeup.lipstick, selectedHex: s.lipstick, onSelect: controller.onSelectLipstick),
                  SizedBox(height: 8),
                  _ChipRow(
                    chips: [
                      for (final finish in const ["matte", "satin"])
                        _ChipData(label: finish[0].toUpperCase() + finish.substring(1), isSelected: s.lipFinish == finish, onTap: () => controller.onSelectLipFinish(finish)),
                    ],
                  ),
                ],
              ),
            ),
            _Tool(
              label: lf.strings.eyeshadow,
              iconAsset: LiveFilterAssets.path("icons/ic_makeup_eyeshadow.png"),
              isActive: s.eyeshadow != null,
              panelHeight: 38,
              panel: _ShadeRow(shades: VideoEffectsMakeup.eyeshadow, selectedHex: s.eyeshadow, onSelect: controller.onSelectEyeshadow),
            ),
            _Tool(
              label: lf.strings.blush,
              iconAsset: LiveFilterAssets.path("icons/ic_makeup_blush.png"),
              isActive: s.blush != null,
              panelHeight: 38,
              panel: _ShadeRow(shades: VideoEffectsMakeup.blush, selectedHex: s.blush, onSelect: controller.onSelectBlush),
            ),
            _Tool(
              label: lf.strings.eyeColor,
              iconAsset: LiveFilterAssets.path("icons/ic_makeup_eye_color.png"),
              isActive: s.eyeColor != null,
              panelHeight: 38,
              panel: _ShadeRow(shades: VideoEffectsMakeup.eyeColor, selectedHex: s.eyeColor, onSelect: controller.onSelectEyeColor),
            ),
          ],
        );
      },
    );
  }
}

class _ShadeRow extends StatelessWidget {
  const _ShadeRow({required this.shades, required this.selectedHex, required this.onSelect});

  final List<MakeupShade> shades;
  final String? selectedHex;
  final void Function(MakeupShade? shade) onSelect;

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      height: 38,
      child: ListView(
        scrollDirection: Axis.horizontal,
        padding: const EdgeInsets.symmetric(horizontal: 16),
        children: [
          _ShadeDot(color: null, isSelected: selectedHex == null, onTap: () => onSelect(null)),
          for (final shade in shades) _ShadeDot(color: _hexToColor(shade.hex), isSelected: selectedHex == shade.hex, onTap: () => onSelect(shade)),
        ],
      ),
    );
  }

  static Color _hexToColor(String hex) => Color(int.parse("FF${hex.replaceAll("#", "")}", radix: 16));
}

class _ShadeDot extends StatelessWidget {
  const _ShadeDot({required this.color, required this.isSelected, required this.onTap});

  final Color? color;
  final bool isSelected;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final lf = _SheetScope.of(context);
    return GestureDetector(
      onTap: onTap,
      child: Container(
        height: 38,
        width: 38,
        margin: const EdgeInsets.only(right: 10),
        padding: const EdgeInsets.all(3),
        decoration: BoxDecoration(
          shape: BoxShape.circle,
          border: Border.all(color: isSelected ? lf.theme.accentColor : Colors.transparent, width: 2),
        ),
        child: Container(
          alignment: Alignment.center,
          decoration: BoxDecoration(shape: BoxShape.circle, color: color ?? lf.theme.onSheet(0.12)),
          child: color == null ? Icon(Icons.block_rounded, size: 16, color: lf.theme.onSheetColor) : null,
        ),
      ),
    );
  }
}

