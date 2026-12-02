part of '../live_filter_bottom_sheet.dart';

// -------------------------------------------------------------- ACCESSORIES

class _AccessoriesTab extends StatelessWidget {
  const _AccessoriesTab();

  @override
  Widget build(BuildContext context) {
    final lf = _SheetScope.of(context);
    return ListenableBuilder(
      listenable: lf.controller.listenable(LiveFilterSheetController.accessoryId),
      builder: (context, _) {
        final controller = lf.controller;
        return Column(
          children: [
            const _NeedFaceHint(),
            Expanded(
              child: _HorizontalItems(
                itemCount: VideoEffectsAccessories.all.length,
                itemBuilder: (context, index) {
                  final accessory = VideoEffectsAccessories.all[index];

                  return _ThumbItem(
                    label: accessory.label,
                    isSelected: controller.isAccessoryOn(accessory.key),
                    onTap: () => controller.onToggleAccessory(accessory.key),
                    child: Padding(
                      padding: const EdgeInsets.all(6),
                      child: Image.asset(accessory.asset, fit: BoxFit.contain, cacheWidth: 200, gaplessPlayback: true, errorBuilder: (_, _, _) => const SizedBox()),
                    ),
                  );
                },
              ),
            ),
          ],
        );
      },
    );
  }
}

