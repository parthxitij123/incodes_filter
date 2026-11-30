import 'package:flutter/material.dart';
import 'package:tingle_live_filter/tingle_live_filter.dart';

/// Effect picker: Looks / Filter / Beauty / Makeup / Accessories / Background.
///
/// Every change goes through [LiveFilterService.update] (or one of its shortcuts).
/// The service coalesces rapid changes, so slider drags never build a backlog.
class FilterSheet extends StatefulWidget {
  const FilterSheet({super.key});

  @override
  State<FilterSheet> createState() => _FilterSheetState();
}

class _FilterSheetState extends State<FilterSheet> {
  final LiveFilterService _service = LiveFilterService.instance;

  EffectsState get _s => _service.config;

  void _update(EffectsState Function(EffectsState s) change) {
    _service.update(change);
    setState(() {});
  }

  Future<void> _run(Future<void> Function() action) async {
    final future = action();
    setState(() {}); // the service updates its config synchronously
    await future;
  }

  @override
  Widget build(BuildContext context) {
    final height = MediaQuery.sizeOf(context).height * 0.45;
    return DefaultTabController(
      length: 6,
      child: SizedBox(
        height: height,
        child: Column(
          children: [
            const TabBar(
              isScrollable: true,
              tabAlignment: TabAlignment.start,
              tabs: [
                Tab(text: 'Looks'),
                Tab(text: 'Filter'),
                Tab(text: 'Beauty'),
                Tab(text: 'Makeup'),
                Tab(text: 'Accessories'),
                Tab(text: 'Background'),
              ],
            ),
            Expanded(
              child: TabBarView(
                children: [
                  _looksTab(),
                  _filterTab(),
                  _beautyTab(),
                  _makeupTab(),
                  _accessoriesTab(),
                  _backgroundTab(),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }

  // ------------------------------------------------------------------- LOOKS

  /// One-tap full looks (filter + skin + retouch + makeup in one push).
  Widget _looksTab() {
    return _ThumbnailRow(
      items: [
        _Thumb(label: 'None', image: VideoEffectsFilters.previewFor(null), selected: _service.selectedPresetKey == null, onTap: () => _run(() => _service.applyPreset(null))),
        for (final p in VideoEffectsPresets.all)
          _Thumb(label: p.label, image: p.previewAsset, selected: _service.selectedPresetKey == p.key, onTap: () => _run(() => _service.applyPreset(p))),
      ],
    );
  }

  // ------------------------------------------------------------------ FILTER

  Widget _filterTab() {
    return Column(
      children: [
        Expanded(
          child: _ThumbnailRow(
            items: [
              _Thumb(label: 'None', image: VideoEffectsFilters.previewFor(null), selected: _s.filterKey == null, onTap: () => _run(() => _service.setFilter(null))),
              for (final f in VideoEffectsFilters.all)
                _Thumb(label: f.label, image: VideoEffectsFilters.previewFor(f.key), selected: _s.filterKey == f.key, onTap: () => _run(() => _service.setFilter(f.key))),
            ],
          ),
        ),
        if (_s.filterKey != null) _LabeledSlider(label: 'Intensity', value: _s.filterIntensity, onChanged: (v) => _run(() => _service.setIntensity(v))),
      ],
    );
  }

  // ------------------------------------------------------------------ BEAUTY

  Widget _beautyTab() {
    return ListView(
      padding: const EdgeInsets.only(bottom: 16),
      children: [
        // Smoothing also sets how much skin texture comes back (same pairing tingle_main uses).
        _LabeledSlider(label: 'Smoothing', value: _s.smoothing, onChanged: (v) => _update((s) => s.copyWith(smoothing: v, textureDetail: 1.0 - v))),
        _LabeledSlider(label: 'Whitening', value: _s.whitening, onChanged: (v) => _update((s) => s.copyWith(whitening: v))),
        _LabeledSlider(label: 'Clarity', value: _s.clarity, min: -1, max: 1, onChanged: (v) => _update((s) => s.copyWith(clarity: v))),
        _LabeledSlider(label: 'Teeth whitening', value: _s.teethWhitening, onChanged: (v) => _update((s) => s.copyWith(teethWhitening: v))),
        _LabeledSlider(label: 'Eye brightening', value: _s.eyeBrightening, onChanged: (v) => _update((s) => s.copyWith(eyeBrightening: v))),
        _LabeledSlider(label: 'Under-eye', value: _s.underEyeBrightening, onChanged: (v) => _update((s) => s.copyWith(underEyeBrightening: v))),
        const _SectionTitle('Skin tone'),
        SizedBox(
          height: 110,
          child: _ThumbnailRow(
            items: [
              _Thumb(label: 'None', image: VideoEffectsFilters.skinPreviewFor(null), selected: _s.skinColor == null, onTap: () => _update((s) => s.copyWith(skinColor: null))),
              for (final t in VideoEffectsSkinTones.all)
                _Thumb(
                  label: t.label,
                  image: VideoEffectsFilters.skinPreviewFor(t.key),
                  selected: _s.skinColor == t.key,
                  onTap: () => _update((s) => s.copyWith(skinColor: t.key, skinToneShift: 0)),
                ),
            ],
          ),
        ),
        if (_s.skinColor != null)
          _LabeledSlider(label: 'Skin tone strength', value: _s.skinColorIntensity, onChanged: (v) => _update((s) => s.copyWith(skinColorIntensity: v))),
      ],
    );
  }

  // ------------------------------------------------------------------ MAKEUP

  Widget _makeupTab() {
    return ListView(
      padding: const EdgeInsets.only(bottom: 16),
      children: [
        const _SectionTitle('Looks'),
        SizedBox(
          height: 110,
          child: _ThumbnailRow(
            items: [
              _Thumb(label: 'None', image: VideoEffectsFilters.previewFor(null), selected: false, onTap: () => _run(() => _service.applyMakeupLook(null))),
              for (final l in VideoEffectsMakeup.looks)
                _Thumb(label: l.label, image: l.preview, selected: false, onTap: () => _run(() => _service.applyMakeupLook(l))),
            ],
          ),
        ),
        const _SectionTitle('Lipstick'),
        _ShadeRow(
          shades: VideoEffectsMakeup.lipstick,
          selectedHex: _s.lipstick,
          onSelect: (shade) => _update((s) => s.copyWith(lipstick: shade?.hex, lipstickOpacity: shade?.opacity ?? s.lipstickOpacity)),
        ),
        const _SectionTitle('Eyeshadow'),
        _ShadeRow(
          shades: VideoEffectsMakeup.eyeshadow,
          selectedHex: _s.eyeshadow,
          onSelect: (shade) => _update((s) => s.copyWith(eyeshadow: shade?.hex, eyeshadowOpacity: shade?.opacity ?? s.eyeshadowOpacity)),
        ),
        const _SectionTitle('Blush'),
        _ShadeRow(
          shades: VideoEffectsMakeup.blush,
          selectedHex: _s.blush,
          onSelect: (shade) => _update((s) => s.copyWith(blush: shade?.hex, blushOpacity: shade?.opacity ?? s.blushOpacity)),
        ),
        const _SectionTitle('Eye color'),
        _ShadeRow(
          shades: VideoEffectsMakeup.eyeColor,
          selectedHex: _s.eyeColor,
          onSelect: (shade) => _update((s) => s.copyWith(eyeColor: shade?.hex, eyeColorOpacity: shade?.opacity ?? s.eyeColorOpacity)),
        ),
      ],
    );
  }

  // ------------------------------------------------------------- ACCESSORIES

  Widget _accessoriesTab() {
    return GridView.count(
      crossAxisCount: 4,
      padding: const EdgeInsets.all(12),
      mainAxisSpacing: 8,
      crossAxisSpacing: 8,
      children: [
        for (final a in VideoEffectsAccessories.all)
          _Thumb(
            label: a.label,
            image: a.asset,
            fit: BoxFit.contain,
            selected: VideoEffectsAccessories.isEnabled(_s, a.key),
            onTap: () => _update((s) => VideoEffectsAccessories.setEnabled(s, a.key, !VideoEffectsAccessories.isEnabled(s, a.key))),
          ),
      ],
    );
  }

  // -------------------------------------------------------------- BACKGROUND

  Widget _backgroundTab() {
    return ListView(
      padding: const EdgeInsets.only(bottom: 16),
      children: [
        _LabeledSlider(label: 'Background blur', value: _s.backgroundBlur, onChanged: (v) => _update((s) => s.copyWith(backgroundBlur: v))),
        _LabeledSlider(label: 'Background dim', value: _s.backgroundDim, onChanged: (v) => _update((s) => s.copyWith(backgroundDim: v))),
        const _SectionTitle('Finish'),
        _LabeledSlider(label: 'Glow', value: _s.glow, onChanged: (v) => _update((s) => s.copyWith(glow: v))),
        _LabeledSlider(label: 'Grain', value: _s.grain, onChanged: (v) => _update((s) => s.copyWith(grain: v))),
        _LabeledSlider(label: 'Vignette', value: _s.vignette, onChanged: (v) => _update((s) => s.copyWith(vignette: v))),
      ],
    );
  }
}

// ----------------------------------------------------------------- WIDGETS

class _SectionTitle extends StatelessWidget {
  const _SectionTitle(this.text);

  final String text;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 12, 16, 4),
      child: Text(text, style: Theme.of(context).textTheme.titleSmall),
    );
  }
}

class _LabeledSlider extends StatelessWidget {
  const _LabeledSlider({required this.label, required this.value, required this.onChanged, this.min = 0, this.max = 1});

  final String label;
  final double value;
  final double min;
  final double max;
  final ValueChanged<double> onChanged;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 16),
      child: Row(
        children: [
          SizedBox(width: 120, child: Text(label)),
          Expanded(child: Slider(value: value.clamp(min, max), min: min, max: max, onChanged: onChanged)),
          SizedBox(width: 36, child: Text(value.toStringAsFixed(2), textAlign: TextAlign.end)),
        ],
      ),
    );
  }
}

/// Horizontal list of preview thumbnails.
class _ThumbnailRow extends StatelessWidget {
  const _ThumbnailRow({required this.items});

  final List<Widget> items;

  @override
  Widget build(BuildContext context) {
    return ListView.separated(
      scrollDirection: Axis.horizontal,
      padding: const EdgeInsets.all(12),
      itemCount: items.length,
      separatorBuilder: (_, _) => const SizedBox(width: 8),
      itemBuilder: (_, i) => SizedBox(width: 72, child: items[i]),
    );
  }
}

/// A bundled preview image with a label. [image] is a full asset key from the
/// package (e.g. `VideoEffectsFilters.previewFor(key)`), so no `package:` argument is needed.
class _Thumb extends StatelessWidget {
  const _Thumb({required this.label, required this.image, required this.selected, required this.onTap, this.fit = BoxFit.cover});

  final String label;
  final String image;
  final bool selected;
  final VoidCallback onTap;
  final BoxFit fit;

  @override
  Widget build(BuildContext context) {
    final color = Theme.of(context).colorScheme.primary;
    return GestureDetector(
      onTap: onTap,
      child: Column(
        children: [
          Expanded(
            child: Container(
              decoration: BoxDecoration(
                borderRadius: BorderRadius.circular(10),
                border: Border.all(color: selected ? color : Colors.transparent, width: 2),
              ),
              clipBehavior: Clip.antiAlias,
              child: Image.asset(image, fit: fit, width: double.infinity, errorBuilder: (_, _, _) => const Icon(Icons.image_not_supported)),
            ),
          ),
          const SizedBox(height: 4),
          Text(label, maxLines: 1, overflow: TextOverflow.ellipsis, style: const TextStyle(fontSize: 11)),
        ],
      ),
    );
  }
}

/// Row of color dots for one makeup region. The first dot clears it.
class _ShadeRow extends StatelessWidget {
  const _ShadeRow({required this.shades, required this.selectedHex, required this.onSelect});

  final List<MakeupShade> shades;
  final String? selectedHex;
  final ValueChanged<MakeupShade?> onSelect;

  static Color _color(String hex) => Color(int.parse(hex.replaceFirst('#', ''), radix: 16) | 0xFF000000);

  @override
  Widget build(BuildContext context) {
    final ring = Theme.of(context).colorScheme.primary;
    Widget dot({required Widget child, required bool selected, required VoidCallback onTap, Color? fill, String? tooltip}) {
      return Tooltip(
        message: tooltip ?? '',
        child: GestureDetector(
          onTap: onTap,
          child: Container(
            width: 36,
            height: 36,
            decoration: BoxDecoration(
              color: fill,
              shape: BoxShape.circle,
              border: Border.all(color: selected ? ring : Colors.grey, width: selected ? 3 : 1),
            ),
            child: child,
          ),
        ),
      );
    }

    return SizedBox(
      height: 48,
      child: ListView(
        scrollDirection: Axis.horizontal,
        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 6),
        children: [
          dot(child: const Icon(Icons.block, size: 18), selected: selectedHex == null, onTap: () => onSelect(null), tooltip: 'None'),
          for (final shade in shades) ...[
            const SizedBox(width: 8),
            dot(child: const SizedBox.shrink(), fill: _color(shade.hex), selected: selectedHex == shade.hex, onTap: () => onSelect(shade), tooltip: shade.label),
          ],
        ],
      ),
    );
  }
}
