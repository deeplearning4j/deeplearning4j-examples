# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Release Line: `1.0.0-rewrite-alpha2` (`master` / `1.0.0-rewrite`)

This is a **bridge release** branch. The Maven groupId migration to `org.eclipse.deeplearning4j` is complete, but Java package renamespacing (e.g., `org.deeplearning4j` -> new namespace) has **not** happened yet. That is planned for a future release.

## Repository Structure

This is the **Eclipse Deeplearning4J examples** repository -- a collection of **independent Maven projects** (no shared parent POM at root). Each top-level directory is a self-contained project that must be built from within its own directory.

| Module | Purpose |
|---|---|
| `dl4j-examples/` | High-level DL4J API: feedforward, CNN, RNN, NLP, autoencoders, transfer learning |
| `nd4j-ndarray-examples/` | ND4J NDArray operations (NumPy equivalent for the JVM) |
| `samediff-examples/` | SameDiff auto-differentiation, LLM/VLM/audio pipelines, GGML model loading |
| `tensorflow-keras-import-examples/` | Import TensorFlow .pb and Keras .h5 models |
| `onnx-import-examples/` | ONNX model import via SameDiff, OmniHub pretrained models |
| `python4j-examples/` | Python interop & zero-copy NumPy <-> INDArray bridge via Python4j |
| `graalvm-native-image-example/` | Ahead-of-time GraalVM native-image compilation with ND4J/SameDiff |
| `sdx-runtime-examples/` | Minimal SDX runtime quickstarts & WebAssembly demo (full end-to-end suites live in `deeplearning4j/nd4j/sdx-runtime-examples`) |
| `dl4j-distributed-training-examples/` | Legacy Apache Spark distributed training examples (Spark modules removed in 1.0.0-rewrite) |
| `data-pipeline-examples/` | DataVec ETL pipelines (local execution via `datavec-local`, no Spark required) |
| `android-examples/` | Android application using DL4J (Gradle, not Maven) |
| `mvn-project-template/` | Clean-slate starter template for new DL4J projects |
| `oreilly-book-dl4j-examples/` | Legacy examples (older beta2 version, uses old groupIds -- not updated) |

## Build Commands

There is no root build. Always `cd` into a specific module first.

```bash
# Build a module (e.g., dl4j-examples)
cd dl4j-examples && mvn clean install

# Run tests for a module
cd dl4j-examples && mvn clean test

# Run a specific example class
cd dl4j-examples && mvn exec:java -Dexec.mainClass="org.deeplearning4j.examples.quickstart.modeling.feedforward.classification.IrisClassifier"

# Build with CUDA GPU support (any module)
cd dl4j-examples && mvn clean install -Dnd4j.backend=nd4j-cuda-12.9-platform
```

**Requirements:** Java 11+, Maven >= 3.3.1

## DL4J Version

All modules target DL4J stack version **1.0.0-rewrite-alpha2** (`dl4j-master.version` property in each pom.xml), published to Maven Central.

Maven groupId is the unified **`org.eclipse.deeplearning4j`** for all artifacts. Artifact IDs remain the same (e.g., `nd4j-native`, `deeplearning4j-core`, `datavec-api`).

Java import packages are still the legacy names (`org.deeplearning4j`, `org.nd4j`, `org.datavec`) -- only the Maven groupId has changed so far.

Release dependencies resolve directly from Maven Central; optional snapshot dependencies resolve from `https://central.sonatype.com/repository/maven-snapshots/`.

## Hardware Backend Switching

Every module's `pom.xml` declares `<nd4j.backend>nd4j-native</nd4j.backend>` (CPU). Switch backends in `pom.xml` or via `-Dnd4j.backend=<artifactId>` on the command line:

- `nd4j-native` / `nd4j-native-platform` (CPU — default)
- `nd4j-cuda-12.9-platform` (NVIDIA CUDA GPUs — also `12.6`, `13.1`, including `linux-arm64` on `13.1`)
- `nd4j-vulkan-platform` (Cross-vendor Vulkan GPU meta-backend — NVIDIA, AMD, Intel, Broadcom V3D on Raspberry Pi 4B/5, Adreno/Mali/Tensor, Apple MoltenVK)
- `nd4j-metal` (Apple Silicon Metal GPUs)
- `nd4j-levelzero-platform` (Intel GPUs via oneAPI Level Zero)
- `nd4j-zluda-12.9-platform` (AMD ROCm GPUs via ZLUDA — ROCm `6.2.4`, `7.2.4`, `10.0.0`)
- `nd4j-tpu` (Google TPU / PJRT)
- `nd4j-hexagon` (Qualcomm Hexagon NPU)

## Test Structure

Tests use **JUnit 5** (Jupiter 5.10.2) via `maven-surefire-plugin` with `surefire-junit-platform`. Each module has a single `QuickTest.java` in `src/test/java/` that acts as a sanity check by calling example `main()` methods directly. These are not unit tests in the traditional sense -- they verify that examples run without crashing.

## Code Conventions

- Java 11 source (compiler release=11)
- 4-space indentation, UTF-8, LF line endings (see `.editorconfig`)
- Apache 2.0 license headers on all source files
- Examples are organized under `src/main/java/` by topic (e.g., `quickstart/`, `advanced/`, `recurrent/`, `feedforward/`)
- Most examples are standalone classes with a `public static void main(String[] args)` entry point

## Key Architectural Patterns

- **MultiLayerNetwork**: Sequential stack of layers (most dl4j-examples)
- **ComputationGraph**: DAG-structured networks with multiple inputs/outputs (advanced examples)
- **SameDiff**: Define-then-run computation graphs with automatic differentiation (samediff-examples)
- **SameDiff LLM/VLM/Audio**: New pipeline modules for running large language models, vision-language models, and audio models on the JVM
- **DataVec pipelines**: `RecordReader` / `LocalTransformExecutor` / `AnalyzeLocal` -> `DataSetIterator` pattern for loading and transforming data locally
- **Model import**: TensorFlow/Keras/ONNX/GGUF/SafeTensors/TorchScript models are imported into SameDiff (`TensorflowFrameworkImporter`, `KerasModelImport`, `OnnxFrameworkImporter`, `GGMLModelImport`, `SafeTensorsPipelineLoader`, `TorchScriptModelImport`)
- **OmniHub**: Model hub for downloading and managing pretrained models

## CI

GitHub Actions workflow (`.github/workflows/example-sanity-check.yml`) runs `mvn clean test` in every active Maven module (excluding `mvn-project-template`, `android-examples`, `oreilly-book-dl4j-examples`, `python4j-examples`, and legacy Spark `dl4j-distributed-training-examples`) on a 12-hour cron schedule.
