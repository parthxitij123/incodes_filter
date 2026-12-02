import 'package:flutter/material.dart';
import 'package:incodes_filter/incodes_filter.dart';

import 'sample_licenses.dart';
import 'screens/camera_filter_screen.dart';
import 'screens/integration_info_screen.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  // Send the package's log lines to the console (use your own logger in an app).
  TingleLiveFilter.setLogger((message) => debugPrint('[incodes_filter] $message'));
  // Offline license: without a valid license for this app the filters draw an INCODESBEAUTY watermark.
  await IncodesBeauty.init(licenseKey: SampleLicenses.valid);
  runApp(const ExampleApp());
}

class ExampleApp extends StatelessWidget {
  const ExampleApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'incodes_filter example',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(colorSchemeSeed: Colors.pink, useMaterial3: true),
      darkTheme: ThemeData(colorSchemeSeed: Colors.pink, brightness: Brightness.dark, useMaterial3: true),
      home: const HomeScreen(),
    );
  }
}

/// List of demos.
class HomeScreen extends StatelessWidget {
  const HomeScreen({super.key});

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('incodes_filter')),
      body: ListView(
        children: [
          ListTile(
            leading: const Icon(Icons.face_retouching_natural),
            title: const Text('Camera filter demo'),
            subtitle: const Text('Camera + every effect. Runs without any RTC SDK or keys.'),
            trailing: const Icon(Icons.chevron_right),
            onTap: () => Navigator.of(context).push(MaterialPageRoute(builder: (_) => const CameraFilterScreen())),
          ),
          const Divider(),
          const Padding(
            padding: EdgeInsets.fromLTRB(16, 8, 16, 4),
            child: Text('Integration code (needs your own SDK keys)'),
          ),
          for (final guide in IntegrationGuide.all)
            ListTile(
              leading: const Icon(Icons.integration_instructions_outlined),
              title: Text(guide.title),
              subtitle: Text(guide.file),
              trailing: const Icon(Icons.chevron_right),
              onTap: () => Navigator.of(context).push(MaterialPageRoute(builder: (_) => IntegrationInfoScreen(guide: guide))),
            ),
        ],
      ),
    );
  }
}
