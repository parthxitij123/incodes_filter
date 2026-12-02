part of '../live_filter_bottom_sheet.dart';

// ------------------------------------------------------------------ SHARED

/// One entry in a tool row. Either a slider tool (the slider floats above the sheet) or a custom in-sheet [panel].
class _Tool {
  const _Tool({required this.label, this.icon, this.iconAsset, this.slider, this.panel, this.panelHeight = 0, bool? isActive}) : assert(icon != null || iconAsset != null), active = isActive;

  final String label;
  final IconData? icon;

  /// White line-art asset; used instead of [icon] when set.
  final String? iconAsset;
  final _SliderSpec? slider;
  final Widget? panel;

  /// Height this tool's in-sheet control needs above the pill row (0 when its slider floats outside).
  final double panelHeight;
  final bool? active;
}

/// Reference layout: the selected tool's control sits above a horizontally scrolling row of pill tabs.
class _ToolPanelTab extends StatefulWidget {
  const _ToolPanelTab({required this.tools, required this.onReport, this.activeValues});

  final List<_Tool> tools;
  final _TabReport onReport;

  /// Current value of each slider tool (same order as [tools]); a non-zero value shows the dot on its pill.
  final List<double>? activeValues;

  /// Pill row height, the gap between an in-sheet panel and the pills, and the bottom gap (same as every other tab).
  static const double pillHeight = 36;
  static const double panelGap = 10;
  static const double bottomGap = 12;

  @override
  State<_ToolPanelTab> createState() => _ToolPanelTabState();
}

class _ToolPanelTabState extends State<_ToolPanelTab> {
  int selected = 0;

  _Tool get tool => widget.tools[selected.clamp(0, widget.tools.length - 1)];

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) => _report());
  }

  void _report() {
    if (!mounted) return;
    final panelArea = tool.panel != null ? tool.panelHeight + _ToolPanelTab.panelGap : 0.0;
    widget.onReport(tool.slider, panelArea + _ToolPanelTab.pillHeight + _ToolPanelTab.bottomGap);
  }

  void _onSelect(int index) {
    setState(() => selected = index);
    _report();
  }

  bool _isActive(int index) {
    final t = widget.tools[index];
    if (t.active != null) return t.active!;
    final values = widget.activeValues;
    return values != null && index < values.length && values[index] != 0;
  }

  @override
  Widget build(BuildContext context) {
    final tools = widget.tools;

    // Not scrollable: only prevents overflow flashes while the sheet animates between heights.
    return SingleChildScrollView(
      physics: const NeverScrollableScrollPhysics(),
      child: Column(
        children: [
          if (tool.panel != null) ...[tool.panel!, SizedBox(height: _ToolPanelTab.panelGap)],
          SizedBox(
            height: _ToolPanelTab.pillHeight,
            child: ListView.separated(
              scrollDirection: Axis.horizontal,
              padding: const EdgeInsets.symmetric(horizontal: 16),
              itemCount: tools.length,
              separatorBuilder: (_, _) => const SizedBox(width: 8),
              itemBuilder: (context, index) => _ToolPill(tool: tools[index], isSelected: index == selected, isActive: _isActive(index), onTap: () => _onSelect(index)),
            ),
          ),
          SizedBox(height: _ToolPanelTab.bottomGap),
        ],
      ),
    );
  }
}

/// Small pill with a tiny icon and label; gradient when selected, with a dot when the tool is changing the picture.
class _ToolPill extends StatelessWidget {
  const _ToolPill({required this.tool, required this.isSelected, required this.isActive, required this.onTap});

  final _Tool tool;
  final bool isSelected;
  final bool isActive;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final lf = _SheetScope.of(context);
    return GestureDetector(
      onTap: onTap,
      behavior: HitTestBehavior.opaque,
      child: AnimatedContainer(
        duration: const Duration(milliseconds: 150),
        padding: const EdgeInsets.symmetric(horizontal: 12),
        alignment: Alignment.center,
        decoration: BoxDecoration(gradient: isSelected ? lf.theme.accentGradient : null, color: isSelected ? null : lf.theme.onSheet(0.12), borderRadius: BorderRadius.circular(20)),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            if (tool.iconAsset != null)
              // The asset is dark line art on white: map luminance to alpha and paint it white, so it reads on the dark pill.
              // ClipRect keeps the filter inside the icon box; the white backing makes any letterboxing transparent too.
              SizedBox(
                height: 24,
                width: 24,
                child: ClipRect(
                  child: ColorFiltered(
                    colorFilter: const ColorFilter.matrix(<double>[0, 0, 0, 0, 255, 0, 0, 0, 0, 255, 0, 0, 0, 0, 255, -0.299, -0.587, -0.114, 0, 255]),
                    child: ColoredBox(
                      color: lf.theme.onSheetColor,
                      child: Image.asset(tool.iconAsset!, cacheWidth: 96, fit: BoxFit.contain, gaplessPlayback: true),
                    ),
                  ),
                ),
              )
            else
              Icon(tool.icon, size: 14, color: lf.theme.onSheetColor),
            SizedBox(width: 5),
            Text(tool.label, style: lf.theme.semiBold(lf.theme.onSheetColor, 12)),
            if (isActive && !isSelected) ...[
              SizedBox(width: 5),
              Container(
                height: 6,
                width: 6,
                decoration: BoxDecoration(shape: BoxShape.circle, color: lf.theme.accentColor),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

class _ChipData {
  const _ChipData({required this.label, required this.isSelected, required this.onTap});

  final String label;
  final bool isSelected;
  final VoidCallback onTap;
}

class _ChipRow extends StatelessWidget {
  const _ChipRow({required this.chips});

  final List<_ChipData> chips;

  @override
  Widget build(BuildContext context) {
    final lf = _SheetScope.of(context);
    return SizedBox(
      height: 32,
      child: ListView(
        scrollDirection: Axis.horizontal,
        padding: const EdgeInsets.symmetric(horizontal: 16),
        children: [
          for (final chip in chips)
            GestureDetector(
              onTap: chip.onTap,
              child: Container(
                margin: const EdgeInsets.only(right: 8),
                padding: const EdgeInsets.symmetric(horizontal: 14),
                alignment: Alignment.center,
                decoration: BoxDecoration(
                  gradient: chip.isSelected ? lf.theme.accentGradient : null,
                  color: chip.isSelected ? null : lf.theme.onSheet(0.12),
                  borderRadius: BorderRadius.circular(20),
                ),
                child: Text(chip.label, style: lf.theme.semiBold(lf.theme.onSheetColor, 12)),
              ),
            ),
        ],
      ),
    );
  }
}

class _NeedFaceHint extends StatelessWidget {
  const _NeedFaceHint();

  @override
  Widget build(BuildContext context) {
    final lf = _SheetScope.of(context);
    return Padding(
      padding: const EdgeInsets.fromLTRB(20, 0, 20, 6),
      child: Text(lf.strings.needFace, style: lf.theme.regular(lf.theme.onSheet(0.6), 11)),
    );
  }
}

/// Horizontally scrolling row of items, pinned to the top of the available space.
class _HorizontalItems extends StatelessWidget {
  const _HorizontalItems({required this.itemCount, required this.itemBuilder});

  final int itemCount;
  final IndexedWidgetBuilder itemBuilder;

  @override
  Widget build(BuildContext context) {
    return ListView.separated(
      scrollDirection: Axis.horizontal,
      padding: const EdgeInsets.fromLTRB(16, 0, 16, 4), // items are top-aligned; the spare room keeps a taller label from overflowing
      itemCount: itemCount,
      separatorBuilder: (_, _) => const SizedBox(width: 10),
      itemBuilder: (context, index) => Align(alignment: Alignment.topCenter, child: itemBuilder(context, index)),
    );
  }
}

/// Rounded thumbnail on a dark tile with a label underneath; primary-colour ring when selected.
class _ThumbItem extends StatelessWidget {
  const _ThumbItem({required this.child, required this.label, required this.isSelected, required this.onTap});

  final Widget child;
  final String label;
  final bool isSelected;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final lf = _SheetScope.of(context);
    return GestureDetector(
      onTap: onTap,
      behavior: HitTestBehavior.opaque,
      child: SizedBox(
        width: 68,
        child: Column(
          children: [
            AnimatedContainer(
              duration: const Duration(milliseconds: 150),
              height: 60,
              width: 60,
              padding: const EdgeInsets.all(2),
              decoration: BoxDecoration(
                borderRadius: BorderRadius.circular(16),
                border: Border.all(color: isSelected ? lf.theme.accentColor : Colors.transparent, width: 2),
              ),
              child: ClipRRect(
                borderRadius: BorderRadius.circular(12),
                child: ColoredBox(
                  color: lf.theme.onSheet(0.08),
                  child: SizedBox.expand(child: child),
                ),
              ),
            ),
            SizedBox(height: 6),
            Text(
              label,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              textAlign: TextAlign.center,
              textScaler: TextScaler.noScaling, // the row has a fixed height: a big system font must not push the label out
              style: lf.theme.medium(isSelected ? lf.theme.onSheetColor : lf.theme.onSheet(0.6), 11),
            ),
          ],
        ),
      ),
    );
  }
}

class _NoneIcon extends StatelessWidget {
  const _NoneIcon();

  @override
  Widget build(BuildContext context) {
    final lf = _SheetScope.of(context);
    return Container(
      color: lf.theme.onSheet(0.12),
      alignment: Alignment.center,
      child: Icon(Icons.block_rounded, size: 26, color: lf.theme.onSheetColor),
    );
  }
}
