import 'package:flutter/material.dart';

/// Colors, fonts and shape of the filter bottom sheet.
///
/// The defaults are the look used in the Tingle app (black sheet, purple
/// accent, white text). Pass your own to match your app:
///
/// ```dart
/// LiveFilterTheme(
///   sheetColor: AppColor.black,
///   accentColor: AppColor.primary,
///   accentGradient: AppColor.primaryGradient,
///   fontFamilyMedium: Utils.appFontMedium,
/// )
/// ```
class LiveFilterTheme {
  /// Creates a theme; every field has the Tingle default.
  const LiveFilterTheme({
    this.sheetColor = const Color(0xFF000000),
    this.onSheetColor = const Color(0xFFFFFFFF),
    this.accentColor = const Color(0xFF9848FF),
    this.accentGradient = const LinearGradient(colors: [Color(0xFF9E53FF), Color(0xFF6A3CCF)]),
    this.sheetRadius = 24,
    this.fontFamilyRegular,
    this.fontFamilyMedium,
    this.fontFamilySemiBold,
    this.fontFamilyBold,
  });

  /// Background of the sheet.
  final Color sheetColor;

  /// Text, icons and the faint chips drawn on top of [sheetColor]. Lighter
  /// shades (60%, 45%, 12% ...) are made from this color.
  final Color onSheetColor;

  /// Color of the selected tab indicator, selected borders and slider.
  final Color accentColor;

  /// Fill of a selected chip.
  final Gradient accentGradient;

  /// Radius of the top corners of the sheet.
  final double sheetRadius;

  /// Font family for regular (w400) text. `null` uses the app default font.
  final String? fontFamilyRegular;

  /// Font family for medium (w500) text.
  final String? fontFamilyMedium;

  /// Font family for semi-bold (w600) text.
  final String? fontFamilySemiBold;

  /// Font family for bold (w700) text.
  final String? fontFamilyBold;

  /// [onSheetColor] with the given opacity (0..1).
  Color onSheet(double opacity) => onSheetColor.withValues(alpha: opacity);

  /// Regular (w400) text style.
  TextStyle regular(Color color, double size) => TextStyle(color: color, fontSize: size, fontWeight: FontWeight.w400, fontFamily: fontFamilyRegular);

  /// Medium (w500) text style.
  TextStyle medium(Color color, double size) => TextStyle(color: color, fontSize: size, fontWeight: FontWeight.w500, fontFamily: fontFamilyMedium);

  /// Semi-bold (w600) text style.
  TextStyle semiBold(Color color, double size) => TextStyle(color: color, fontSize: size, fontWeight: FontWeight.w600, fontFamily: fontFamilySemiBold);

  /// Bold (w700) text style.
  TextStyle bold(Color color, double size) => TextStyle(color: color, fontSize: size, fontWeight: FontWeight.w700, fontFamily: fontFamilyBold);
}
