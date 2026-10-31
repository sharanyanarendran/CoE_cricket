# CricLens Mobile iOS Application (Pair B)

React Native CLI native iOS application for cricket batting video recording and biomechanical technique analysis.

## Architecture & Boundary Principles

1. **Zero Client AI Models**: No heavy ML dependencies (PyTorch, Ultralytics) are bundled in the mobile app. All model inference occurs on the backend.
2. **Zero Client Secrets**: The Google Gemini API key is managed exclusively on the backend server. The mobile app never communicates directly with Gemini.
3. **Typed Contract Enforcement**: All data structures strictly conform to `contracts/*.schema.json`, mapped into TypeScript in `src/types/contracts.ts`.
4. **Frame Rate Negotiation**: Default capture runs at 60 FPS. 120 FPS high-speed capture is selectable as an opt-in toggle on compatible iPhone models (iPhone 13 Pro and newer).

## Prerequisites

- Node.js >= 18
- Xcode 15+ (with iOS 15.0+ SDK)
- CocoaPods (`gem install cocoapods`)
- React Native CLI

## Development Setup

```bash
# 1. Install Node dependencies
cd mobile
npm install

# 2. Install native iOS CocoaPods dependencies
cd ios
pod install
cd ..

# 3. Start Metro bundler
npx react-native start

# 4. In a separate terminal, launch the iOS Simulator build
npx react-native run-ios
```

## Running on iOS Simulator vs. Physical Device

- **iOS Simulator**: The camera viewfinder cannot capture video in the simulator. The app provides a built-in **Simulator Test Harness** on the Record screen that dispatches synthetic video metadata to the backend for end-to-end testing of job polling and analysis dashboards.
- **Physical iPhone**: Connect via USB or Wi-Fi, select your development team in Xcode under `CricLens.xcodeproj`, and run on the physical device to use live 60/120 FPS camera recording.

## Typechecking

```bash
cd mobile
npx tsc --noEmit
```

