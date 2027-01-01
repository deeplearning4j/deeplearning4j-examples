# React Native SDX example moved

The React Native bridge and its on-device conformance example now live in the main deeplearning4j repository:

- `libnd4j/include/dsp/runtime/bindings/typescript/react-native` — canonical TurboModule, Android JNI, and iOS bridge
- `nd4j/sdx-runtime-examples/typescript/react-native` — opt-in `App.tsx` walkthrough

Neither is built by default. Consumers select the matching AAR or XCFramework from `sdx-sdk-manifest.json`; this examples repository no longer vendors the bridge.
