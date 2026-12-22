# Eclipse Deeplearning4J Examples for Android

This project demonstrates using Eclipse Deeplearning4j in an Android Gradle application. The sample app mirrors the [Moon](../dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/feedforward/classification/MoonClassifier.java) and [Saturn](../dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/feedforward/classification/SaturnClassifier.java) classifiers.

The Android app configuration lives in [app/build.gradle](./app/build.gradle).

## Modern `1.0.0-rewrite` Android Artifacts (`org.eclipse.deeplearning4j`)

In `1.0.0-rewrite`, all Maven coordinates use `<groupId>org.eclipse.deeplearning4j</groupId>` and Central Portal snapshots (`https://central.sonatype.com/repository/maven-snapshots/`). For modern on-device SameDiff + DSP / LLM inference on Android ARM64, prefer the published **SDX AARs** and native slices:

- `org.eclipse.deeplearning4j:nd4j-sdx:1.0.0-SNAPSHOT:android-arm64-vulkan@aar` — Cross-vendor Android Vulkan GPU SDX runtime (Adreno, Mali, Xclipse, Tensor; API 24+)
- `org.eclipse.deeplearning4j:nd4j-sdx:1.0.0-SNAPSHOT:android-arm64-tensor-g3@aar` — Google Tensor G3 / NNAPI SDX runtime
- `org.eclipse.deeplearning4j:sdx-aot:1.0.0-SNAPSHOT:android-arm64@zip` — Standalone Android ARM64 AOT LLM SDK (`libsdx_llm.so`)
- `org.eclipse.deeplearning4j:tokenizers-native:1.0.0-SNAPSHOT:android-arm64` — Native HuggingFace / MiniJinja tokenizers
- `org.eclipse.deeplearning4j:nd4j-native:1.0.0-SNAPSHOT:android-arm64` / `android-x86_64` — Standard ND4J Android CPU slices

[Go back](../README.md) to the main repository page to explore other modules in the **Eclipse Deeplearning4J** ecosystem. File an issue [here](https://github.com/eclipse/deeplearning4j/issues) to request new features.
