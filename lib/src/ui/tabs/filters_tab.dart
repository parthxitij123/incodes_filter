part of '../live_filter_bottom_sheet.dart';

// ------------------------------------------------------------------ FILTERS

class _FiltersTab extends StatelessWidget {
  const _FiltersTab({required this.onReport});

  final _TabReport onReport;

  @override
  Widget build(BuildContext context) {
    final lf = _SheetScope.of(context);
    final controller = lf.controller;
    final items = [LiveFilterModel.none, ...controller.filters];

    return _SliderReporter(
      onReport: onReport,
      slider: _SliderSpec(
        key: "filter_intensity",
        listenId: LiveFilterSheetController.filterIntensityId,
        valueOf: () => controller.config.filterIntensity,
        onChanged: controller.onChangeIntensity,
        enabled: () => controller.config.filterKey != null,
      ),
      child: _HorizontalItems(
        itemCount: items.length,
        itemBuilder: (context, index) => _FilterItem(filter: items[index]),
      ),
    );
  }
}

class _FilterItem extends StatelessWidget {
  const _FilterItem({required this.filter});

  final LiveFilterModel filter;

  @override
  Widget build(BuildContext context) {
    final lf = _SheetScope.of(context);
    return ListenableBuilder(
      listenable: lf.controller.listenable(LiveFilterSheetController.itemId(filter.key)),
      builder: (context, _) {
        final controller = lf.controller;
        return _ThumbItem(
          label: filter.isNone ? lf.strings.none : filter.label,
          isSelected: controller.config.filterKey == filter.key,
          onTap: () => controller.onSelectFilter(filter),
          child: filter.isNone
              ? const _NoneIcon()
              : Image.asset(
                  filter.preview,
                  fit: BoxFit.cover,
                  cacheWidth: 200,
                  gaplessPlayback: true,
                  errorBuilder: (_, _, _) => Container(color: lf.theme.onSheet(0.1)),
                ),
        );
      },
    );
  }
}

