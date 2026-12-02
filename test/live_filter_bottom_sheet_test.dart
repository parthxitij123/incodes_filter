import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:tingle_live_filter/tingle_live_filter.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  Future<void> openSheet(WidgetTester tester, {LiveFilterStrings strings = const LiveFilterStrings(), bool showAccessories = false}) async {
    // The test font is wide; give the tabs room like a real phone does.
    tester.view.devicePixelRatio = 1;
    tester.view.physicalSize = const Size(1800, 1000);
    addTearDown(tester.view.reset);
    await tester.pumpWidget(
      MaterialApp(
        home: Builder(
          builder: (context) => Scaffold(
            body: TextButton(onPressed: () => LiveFilterBottomSheet.show(context, strings: strings, showAccessories: showAccessories), child: const Text('open')),
          ),
        ),
      ),
    );
    await tester.tap(find.text('open'));
    await tester.pumpAndSettle();
  }

  setUp(() {
    LiveFilterService.instance.setProvider(LiveFilterProvider.liveKit, trackGetter: () => null);
    // Not awaited: the service queue may hold futures from an earlier test's fake-async zone.
    LiveFilterService.instance.reset();
  });

  testWidgets('opens with every tab title and the Reset button (Accessories is hidden by default)', (tester) async {
    await openSheet(tester);
    expect(LiveFilterBottomSheet.isOpen, isTrue);
    for (final t in ['Presets', 'Filters', 'Retouch', 'Skin tone', 'Makeup', 'Effects', 'Reset']) {
      expect(find.text(t), findsOneWidget, reason: t);
    }
    expect(find.text('Accessories'), findsNothing);
  });

  testWidgets('uses the strings given by the app', (tester) async {
    await openSheet(tester, strings: const LiveFilterStrings(presets: 'Preajustes', reset: 'Restablecer'));
    expect(find.text('Preajustes'), findsOneWidget);
    expect(find.text('Restablecer'), findsOneWidget);
    expect(find.text('Presets'), findsNothing);
  });

  testWidgets('showAccessories true shows the Accessories tab', (tester) async {
    await openSheet(tester, showAccessories: true);
    expect(find.text('Accessories'), findsOneWidget);
    expect(find.text('Effects'), findsOneWidget);
  });

  testWidgets('Effects tab: choosing a tool and dragging its slider changes the config', (tester) async {
    await openSheet(tester);
    await tester.ensureVisible(find.text('Effects'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Effects'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Glow'));
    await tester.pumpAndSettle();
    expect(find.byType(Slider), findsOneWidget);
    await tester.drag(find.byType(Slider), const Offset(120, 0));
    await tester.pumpAndSettle();
    expect(LiveFilterService.instance.config.glow, greaterThan(0));
  });

  testWidgets('Reset clears the effects, and closing the sheet frees the guard', (tester) async {
    await openSheet(tester);
    LiveFilterService.instance.update((s) => s.copyWith(glow: 0.5)); // not awaited: config is set at once
    await tester.tap(find.text('Reset'));
    await tester.pumpAndSettle();
    expect(LiveFilterService.instance.config.glow, 0);

    await tester.tapAt(const Offset(10, 10)); // barrier is transparent but still dismisses
    await tester.pumpAndSettle();
    expect(LiveFilterBottomSheet.isOpen, isFalse);
  });

  testWidgets('the "starting" hint goes away as soon as the pipeline is ready', (tester) async {
    await openSheet(tester);
    expect(find.text('Filter is starting, please wait...'), findsOneWidget); // nothing attached in a test, so not ready

    LiveFilterService.instance.readyListenable.value = true; // what the service does once the pipeline runs
    await tester.pump();
    expect(find.text('Filter is starting, please wait...'), findsNothing);

    LiveFilterService.instance.readyListenable.value = false; // released again (camera restart)
    await tester.pump();
    expect(find.text('Filter is starting, please wait...'), findsOneWidget);
  });

  testWidgets('switching tabs (Retouch to Filters, Retouch to Skin tone) never overflows, even with a very large system font', (tester) async {
    tester.view.devicePixelRatio = 1;
    tester.view.physicalSize = const Size(1800, 1000);
    addTearDown(tester.view.reset);
    await tester.pumpWidget(
      MaterialApp(
        builder: (context, child) => MediaQuery(data: MediaQuery.of(context).copyWith(textScaler: const TextScaler.linear(2)), child: child!),
        home: Builder(
          builder: (context) => Scaffold(body: TextButton(onPressed: () => LiveFilterBottomSheet.show(context), child: const Text('open'))),
        ),
      ),
    );
    await tester.tap(find.text('open'));
    await tester.pumpAndSettle();

    for (final tab in ['Skin tone', 'Filters', 'Retouch', 'Filters', 'Retouch', 'Skin tone', 'Presets']) {
      await tester.ensureVisible(find.text(tab));
      await tester.pumpAndSettle();
      await tester.tap(find.text(tab));
      await tester.pumpAndSettle();
    }
    expect(tester.takeException(), isNull); // a RenderFlex overflow would be reported here
  });
}
