import '../engine/filter_engine.dart';

/// One selectable item in the filter sheet (built from the package catalog).
class LiveFilterModel {
  /// Creates an item. A `null` [key] means "no filter" (original camera output).
  const LiveFilterModel({required this.key, required this.label, required this.preview});

  /// Catalog key of the LUT filter, or `null` for "none".
  final String? key;

  /// Catalog name (English).
  final String label;

  /// Asset key of the preview thumbnail.
  final String preview;

  /// True for the "no filter" item.
  bool get isNone => key == null;

  /// The "no filter" item. Its label is empty: the sheet shows `LiveFilterStrings.none`.
  static final LiveFilterModel none = LiveFilterModel(key: null, label: '', preview: VideoEffectsFilters.previewFor(null));

  /// Built once; the package catalog is const.
  static final List<LiveFilterModel> all = VideoEffectsFilters.all
      .map((f) => LiveFilterModel(key: f.key, label: f.label, preview: VideoEffectsFilters.previewFor(f.key)))
      .toList(growable: false);
}
