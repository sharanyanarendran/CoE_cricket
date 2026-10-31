# iOS Native Permissions & Hardware Matrix

## 1. Required `Info.plist` Permission Keys

The following keys are fully configured in `mobile/ios/CricLens/Info.plist`:

```xml
<!-- Camera Permission for 60/120 FPS cricket stroke capture -->
<key>NSCameraUsageDescription</key>
<string>CricLens records your batting stroke at 60/120 FPS to perform biomechanical posture and joint angle analysis. Videos are processed on the server and are not shared.</string>

<!-- Microphone Permission required by iOS AVCaptureSession -->
<key>NSMicrophoneUsageDescription</key>
<string>CricLens requires microphone session permissions as mandated by iOS AVCaptureSession for high-frame-rate video capture.</string>

<!-- Photo Library Access for importing existing batting recordings -->
<key>NSPhotoLibraryUsageDescription</key>
<string>CricLens accesses your photo library to import pre-recorded cricket batting clips for biomechanical analysis.</string>
```

## 2. Hardware Compatibility & Simulator Feature Matrix

| Feature | iOS Simulator | Physical iPhone |
|---|---|---|
| Complete UI & Navigation Flow | ✅ Fully functional | ✅ Fully functional |
| Asynchronous API Polling | ✅ Fully functional | ✅ Fully functional |
| Synthetic Batch / Test Video Ingestion | ✅ Dedicated Simulator Harness | ✅ Supported |
| Posture, Biomechanics & Coach Cards | ✅ Fully functional | ✅ Fully functional |
| Live Camera Viewfinder | ❌ Hardware required | ✅ `react-native-vision-camera` |
| 60 FPS Capture Baseline | ❌ Hardware required | ✅ iPhone 8 & newer |
| 120 FPS High-Speed Capture | ❌ Hardware required | ✅ iPhone 13 Pro & newer (A15 Bionic+) |
| Hardware Video Stabilization | ❌ Hardware required | ✅ Sensor-shift / OIS |

## 3. CocoaPods Installation Steps

When setting up the local macOS machine with Xcode:

```bash
cd mobile/ios
pod install
cd ..
npx react-native run-ios
```

