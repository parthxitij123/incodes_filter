import 'package:flutter/material.dart';

import '../engine/filter_engine.dart';
import '../live_filter_logger.dart';
import '../live_filter_service.dart';
import 'live_filter_model.dart';
import 'live_filter_sheet_controller.dart';
import 'live_filter_strings.dart';
import 'live_filter_theme.dart';

part 'tabs/presets_tab.dart';
part 'tabs/filters_tab.dart';
part 'tabs/skin_tab.dart';
part 'tabs/skin_tone_tab.dart';
part 'tabs/makeup_tab.dart';
part 'tabs/accessories_tab.dart';
part 'tabs/effects_tab.dart';
part 'tabs/shared_widgets.dart';

/// The filter bottom sheet: presets, LUT filters, retouch, skin tone, makeup,
/// accessories and effects, with live sliders.
///
/// ```dart
/// LiveFilterBottomSheet.show(context, theme: myTheme, strings: myStrings);
/// ```
///
/// The barrier is transparent, so the host keeps seeing the live preview while
/// choosing. Changes are applied to [LiveFilterService] at once.
class LiveFilterBottomSheet {
  LiveFilterBottomSheet._();

  static bool _opening = false;
  static BuildContext? _sheetContext;

  /// True while the sheet is on screen. Self-heals: if the navigator was torn
  /// down with the sheet open, the old sheet no longer counts as open.
  static bool get isOpen => _opening || (_sheetContext?.mounted ?? false);

  /// Opens the sheet. Does nothing if it is already open or if the current
  /// live SDK cannot use the filter ([LiveFilterService.isAvailable]).
  ///
  /// [theme] and [strings] default to the Tingle look in English.
  /// The Accessories tab is hidden by default. Set [showAccessories] to true to show it.
  static Future<void> show(BuildContext context, {LiveFilterTheme theme = const LiveFilterTheme(), LiveFilterStrings strings = const LiveFilterStrings(), bool showAccessories = false}) async {
    if (isOpen) return;

    final service = LiveFilterService.instance;
    if (!service.isAvailable) {
      LiveFilterLogger.log("🟠 LIVE FILTER => ${service.adapter.name} => ${service.adapter.unsupportedReason}");
      return;
    }

    _opening = true;
    final controller = LiveFilterSheetController();

    try {
      await showModalBottomSheet<void>(
        context: context,
        isScrollControlled: true,
        barrierColor: Colors.transparent, // host keeps seeing the live preview while choosing
        backgroundColor: Colors.transparent,
        builder: (sheetContext) {
          _opening = false;
          _sheetContext = sheetContext;
          return _SheetScope(
            controller: controller,
            theme: theme,
            strings: strings,
            child: _LiveFilterSheetView(showAccessories: showAccessories),
          );
        },
      );
    } finally {
      _opening = false;
      _sheetContext = null;
      controller.dispose();
    }
  }
}

/// Gives every widget of the sheet its controller, theme and strings.
/// Values never change while the sheet is open, so lookups do not subscribe.
class _SheetScope extends InheritedWidget {
  const _SheetScope({required this.controller, required this.theme, required this.strings, required super.child});

  final LiveFilterSheetController controller;
  final LiveFilterTheme theme;
  final LiveFilterStrings strings;

  static _SheetScope of(BuildContext context) => context.getInheritedWidgetOfExactType<_SheetScope>()!;

  @override
  bool updateShouldNotify(_SheetScope old) => false;
}

// ------------------------------------------------------------------- SHEET

/// A slider that is drawn inside the sheet, under the tab header. Tabs describe it; the sheet shows the active one.
/// Values are read live from the controller, so the thumb never lags behind the drag.
class _SliderSpec {
  const _SliderSpec({required this.key, required this.listenId, required this.valueOf, required this.onChanged, this.min = 0, this.label, this.enabled});

  /// Identity of the slider (not its closures); the sheet only rebuilds when this changes.
  final String key;
  final String listenId;
  final double Function() valueOf;
  final ValueChanged<double> onChanged;
  final double min;
  final String? label;
  final bool Function()? enabled;
}

typedef _TabReport = void Function(_SliderSpec? slider, double? contentHeight);

class _LiveFilterSheetView extends StatefulWidget {
  const _LiveFilterSheetView({required this.showAccessories});

  /// Accessories tab is only part of the sheet when this is true.
  final bool showAccessories;

  @override
  State<_LiveFilterSheetView> createState() => _LiveFilterSheetViewState();
}

class _LiveFilterSheetViewState extends State<_LiveFilterSheetView> with SingleTickerProviderStateMixin {
  bool get showAccessories => widget.showAccessories;

  /// Default content height of each tab (presets, filters, retouch, skin tone, makeup, [accessories], effects).
  late final List<double> _contentHeights = showAccessories ? const [96, 96, 48, 96, 90, 128, 48] : const [96, 96, 48, 96, 90, 48];

  /// Index of the effects tab (it moves up one when the accessories tab is hidden).
  int get _effectsIndex => showAccessories ? 6 : 5;

  /// Gap between the header divider and the first row of every tab's content.
  static const double _contentTop = 12;

  /// Tabs whose content changes with their sub-tab report their own height.
  final Map<int, double> reportedHeights = {};

  /// Slider each tab wants shown inside the sheet (under the header).
  final Map<int, _SliderSpec?> sliders = {};

  late final TabController tabController = TabController(length: _contentHeights.length, vsync: this)..animation!.addListener(_onTabAnimation);
  int currentIndex = 0;

  void _onTabAnimation() {
    final index = tabController.animation!.value.round();
    if (index != currentIndex) setState(() => currentIndex = index);
  }

  void _report(int index, _SliderSpec? slider, double? height) {
    bool changed = false;

    if (sliders[index]?.key != slider?.key) {
      sliders[index] = slider;
      changed = true;
    }
    if (height != null && reportedHeights[index] != height) {
      reportedHeights[index] = height;
      changed = true;
    }

    if (changed && mounted) setState(() {});
  }

  double _heightFor(int index) => reportedHeights[index] ?? _contentHeights[index];

  /// Lays a tab out at its own full height and only clips it while the sheet is animating to a smaller height.
  /// Without this, going from a short tab (Retouch, 48) to a tall one (Skin tone, 96) squeezed the tab for a few
  /// frames and Flutter printed "BOTTOM OVERFLOWED" in debug builds.
  Widget _page(int index, Widget tab) {
    final height = _heightFor(index);
    return ClipRect(
      child: OverflowBox(alignment: Alignment.topCenter, minHeight: height, maxHeight: height, child: tab),
    );
  }

  @override
  void dispose() {
    tabController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final lf = _SheetScope.of(context);
    final controller = lf.controller;
    final bottomPadding = MediaQuery.of(context).viewPadding.bottom;
    final slider = sliders[currentIndex];

    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Container(
          width: MediaQuery.sizeOf(context).width,
          padding: EdgeInsets.only(bottom: bottomPadding),
          clipBehavior: Clip.antiAlias,
          decoration: BoxDecoration(
            color: lf.theme.sheetColor,
            borderRadius: BorderRadius.only(topLeft: Radius.circular(lf.theme.sheetRadius), topRight: Radius.circular(lf.theme.sheetRadius)),
          ),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              // Header: tabs on the left, Reset pill on the right.
              SizedBox(
                height: 52,
                child: Row(
                  children: [
                    Expanded(
                      child: TabBar(
                        controller: tabController,
                        isScrollable: true,
                        tabAlignment: TabAlignment.start,
                        padding: const EdgeInsets.only(left: 8),
                        dividerColor: Colors.transparent,
                        indicatorColor: lf.theme.onSheetColor,
                        indicatorSize: TabBarIndicatorSize.label,
                        indicatorWeight: 2,
                        labelColor: lf.theme.onSheetColor,
                        unselectedLabelColor: lf.theme.onSheet(0.6),
                        labelPadding: const EdgeInsets.symmetric(horizontal: 9),
                        labelStyle: lf.theme.bold(lf.theme.onSheetColor, 13),
                        unselectedLabelStyle: lf.theme.medium(lf.theme.onSheetColor, 13),
                        overlayColor: WidgetStateProperty.all(Colors.transparent),
                        tabs: [
                          Tab(text: lf.strings.presets),
                          Tab(text: lf.strings.filters),
                          Tab(text: lf.strings.retouch),
                          Tab(text: lf.strings.skinTone),
                          Tab(text: lf.strings.makeup),
                          if (showAccessories) Tab(text: lf.strings.accessories),
                          Tab(text: lf.strings.effects),
                        ],
                      ),
                    ),
                    GestureDetector(
                      onTap: controller.onReset,
                      child: Container(
                        margin: const EdgeInsets.only(left: 6, right: 16),
                        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
                        decoration: BoxDecoration(color: lf.theme.onSheet(0.12), borderRadius: BorderRadius.circular(20)),
                        child: Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Icon(Icons.refresh_rounded, size: 14, color: lf.theme.onSheetColor),
                            SizedBox(width: 4),
                            Text(lf.strings.reset, style: lf.theme.semiBold(lf.theme.onSheetColor, 12)),
                          ],
                        ),
                      ),
                    ),
                  ],
                ),
              ),
              // Divider separating the header tabs from the content below.
              Container(height: 1, color: lf.theme.onSheet(0.1)),
              ListenableBuilder(
                listenable: controller.readyListenable,
                builder: (context, _) => controller.isReady
                    ? const SizedBox.shrink()
                    : Padding(
                        padding: const EdgeInsets.only(bottom: 2),
                        child: Text(lf.strings.starting, textAlign: TextAlign.center, style: lf.theme.medium(lf.theme.onSheet(0.5), 11)),
                      ),
              ),
              // Slider of the active tab, inside the sheet (just under the header). The sheet grows / shrinks
              // smoothly when a tab has (or doesn't have) a slider; tab content heights are unaffected.
              AnimatedSize(
                duration: const Duration(milliseconds: 200),
                curve: Curves.easeOut,
                alignment: Alignment.topCenter,
                child: slider == null
                    ? const SizedBox(width: double.infinity)
                    : Padding(
                        padding: const EdgeInsets.only(top: 6),
                        child: _SheetSlider(key: ValueKey(slider.key), spec: slider),
                      ),
              ),
              AnimatedContainer(
                duration: const Duration(milliseconds: 200),
                curve: Curves.easeOut,
                // Every tab gets the same gap under the header; tab heights below exclude it.
                height: _heightFor(currentIndex) + _contentTop,
                padding: const EdgeInsets.only(top: _contentTop),
                child: TabBarView(
                  controller: tabController,
                  children: [
                    _page(0, const _PresetsTab()),
                    _page(1, _FiltersTab(onReport: (s, h) => _report(1, s, h))),
                    _page(2, _SkinTab(onReport: (s, h) => _report(2, s, h))),
                    _page(3, _SkinToneTab(onReport: (s, h) => _report(3, s, h))),
                    _page(4, _MakeupTab(onReport: (s, h) => _report(4, s, h))),
                    if (showAccessories) _page(5, const _AccessoriesTab()),
                    _page(_effectsIndex, _EffectsTab(onReport: (s, h) => _report(_effectsIndex, s, h))),
                  ],
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }
}

/// Slider row shown inside the sheet, under the tab header, for the active tab.
class _SheetSlider extends StatelessWidget {
  const _SheetSlider({super.key, required this.spec});

  final _SliderSpec spec;

  @override
  Widget build(BuildContext context) {
    final lf = _SheetScope.of(context);
    return ListenableBuilder(
      listenable: lf.controller.listenable(spec.listenId),
      builder: (context, _) {
        final value = spec.valueOf();
        final enabled = spec.enabled?.call() ?? true;

        return Opacity(
          opacity: enabled ? 1 : 0.4,
          child: IgnorePointer(
            ignoring: !enabled,
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 20),
              child: SizedBox(
                height: 36,
                child: Row(
                  children: [
                    if (spec.label != null)
                      SizedBox(
                        width: 90,
                        child: Text(spec.label!, maxLines: 1, overflow: TextOverflow.ellipsis, style: lf.theme.semiBold(lf.theme.onSheetColor, 12)),
                      ),
                    Expanded(
                      child: SliderTheme(
                        data: SliderTheme.of(
                          context,
                        ).copyWith(trackHeight: 3, thumbShape: const RoundSliderThumbShape(enabledThumbRadius: 8, elevation: 2), overlayShape: const RoundSliderOverlayShape(overlayRadius: 16)),
                        child: Slider(
                          value: value.clamp(spec.min, 1.0),
                          min: spec.min,
                          max: 1,
                          activeColor: lf.theme.accentColor,
                          thumbColor: lf.theme.accentColor,
                          inactiveColor: lf.theme.onSheet(0.45),
                          onChanged: spec.onChanged,
                        ),
                      ),
                    ),
                    SizedBox(
                      width: 42,
                      child: Text("${(value * 100).round()}%", textAlign: TextAlign.end, style: lf.theme.semiBold(lf.theme.onSheetColor, 12)),
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
      },
    );
  }
}

/// Registers a tab's slider with the sheet once the tab is built.
class _SliderReporter extends StatefulWidget {
  const _SliderReporter({required this.onReport, required this.slider, required this.child});

  final _TabReport onReport;
  final _SliderSpec slider;
  final Widget child;

  @override
  State<_SliderReporter> createState() => _SliderReporterState();
}

class _SliderReporterState extends State<_SliderReporter> {
  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) widget.onReport(widget.slider, null);
    });
  }

  @override
  Widget build(BuildContext context) => widget.child;
}
