# Offline license check (incodes_filter). Keep the verifier and its channel as they are: the public key constant,
# the status enum and the method-channel names must not be renamed or stripped by an app's R8 / ProGuard run.
-keep class com.incodes.tingle_live_filter.license.** { *; }
-keep class com.incodes.tingle_live_filter.filter.Watermark { *; }
-keep class com.incodes.tingle_live_filter.filter.GlWatermark { *; }
