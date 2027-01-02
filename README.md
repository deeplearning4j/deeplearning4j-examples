# Eclipse Deeplearning4J Examples

## Release: `1.0.0-rewrite-alpha2` (New Default Branch)

> **`master` now hosts the Eclipse Deeplearning4j `1.0.0-rewrite` release line, targeting `1.0.0-rewrite-alpha2` on Maven Central.**
>
> This is the major rewrite of Eclipse Deeplearning4j featuring the unified **`org.eclipse.deeplearning4j`**
> Maven groupId, Java 11+ baseline, SameDiff & Dynamic Shape Plan (DSP) compiled execution, LLM/VLM/Audio/Diffusion
> pipelines, and multi-backend acceleration (CPU, CUDA 12.6/12.9/13.1/13.5, Vulkan, Metal, ZLUDA/ROCm, TPU, Hexagon, SDX).
> Java source packages (`org.deeplearning4j`, `org.nd4j`, `org.datavec`) have **not** been renamespaced yet --
> that is planned for a future release, while new modules (LLM, VLM, audio, OmniHub) use `org.eclipse.deeplearning4j.*`.
>
> **What changed in `1.0.0-rewrite-alpha2` (vs. legacy `1.0.0-M2.1`):**
> - Java 11 minimum (was Java 8)
> - Unified Maven groupId `org.eclipse.deeplearning4j` across all artifacts (replaces `org.deeplearning4j` / `org.nd4j` / `org.datavec`)
> - Release artifacts resolve directly from Maven Central (`1.0.0-rewrite-alpha2`); optional nightly snapshots resolve from `https://central.sonatype.com/repository/maven-snapshots/`
> - CUDA backend updated to `nd4j-cuda-12.9-platform` (also `12.6`, `13.1`, `13.5`; was `nd4j-cuda-10.2-platform`)
> - All active module versions normalized to `1.0.0-rewrite-alpha2`
> - New examples: LLM text generation, VLM document understanding, speech-to-text/TTS, diffusion,
>   GGML/GGUF & SafeTensors import, OmniHub model hub, LoRA/PEFT fine-tuning, knowledge distillation,
>   DSP compiled execution, SDX mobile/WebGPU/WASM runtimes, and more

### Looking for the Old (`1.0.0-M2.1`) Examples?

The pre-rewrite `master` branch (targeting DL4J **`1.0.0-M2.1`**, Java 8, legacy `org.deeplearning4j` / `org.nd4j` / `org.datavec` Maven groupIds, CUDA 10.2, and legacy Apache Spark / RL4J examples) has been preserved on the **[`1.0.0-M2.1`](https://github.com/deeplearning4j/deeplearning4j-examples/tree/1.0.0-M2.1)** branch:

```bash
# Clone the legacy 1.0.0-M2.1 examples directly
git clone -b 1.0.0-M2.1 https://github.com/deeplearning4j/deeplearning4j-examples.git

# Or switch an existing clone to the legacy 1.0.0-M2.1 branch
git fetch origin 1.0.0-M2.1
git checkout 1.0.0-M2.1
```

---

## Introduction

The **Eclipse Deeplearning4J** (DL4J) ecosystem is a set of projects intended to support all the needs of a JVM-based deep learning application. This means starting with the raw data, loading and preprocessing it from wherever and whatever format it is in to building and tuning a wide variety of simple and complex deep learning networks.

The DL4J stack comprises of:
- **SameDiff & DSP (Primary API)**: Automatic differentiation and compiled graph framework (Dynamic Shape Plans) powering custom neural networks, model import (GGUF, SafeTensors, TorchScript, ONNX, TensorFlow), and the LLM, VLM, audio (STT/TTS), and diffusion modules
- **ND4J**: General purpose linear algebra library with over 500 mathematical, linear algebra and deep learning operations. Based on the C++ codebase LibND4J providing CPU (AVX2/512/NEON), CUDA, cross-vendor Vulkan, Metal, ZLUDA/ROCm, TPU, and Hexagon acceleration
- **DL4J (Classic Layer API)**: High-level declarative API (`MultiLayerNetwork` and `ComputationGraph`) with built-in layers and Keras H5 import, with one-line conversion to SameDiff (`toSameDiff()`)
- **DataVec**: Local ETL for machine learning data in a wide variety of formats and files (CSV, Images, Video, Audio, Excel, Arrow, etc.)
- **OmniHub**: Model hub for downloading and managing pretrained models from the DL4J zoo and HuggingFace Hub (GGUF, SafeTensors, TorchScript formats)

## Prerequisites

- **Java 11** or higher (Java 8 is no longer supported as of 1.0.0)
- **Maven** >= 3.3.1

This example repo consists of several separate Maven Java projects, each with their own pom files. There is no shared parent POM at the root -- each top-level directory is a self-contained project that must be built from within its own directory.

Users can also refer to the [simple sample project provided](./mvn-project-template/pom.xml) to get started with a clean project from scratch.

## Maven Coordinates

All DL4J artifacts use the unified groupId:

```xml
<groupId>org.eclipse.deeplearning4j</groupId>
```

Artifact IDs remain the same (e.g., `deeplearning4j-core`, `nd4j-native`, `datavec-api`).

> **Note on Java packages:** The legacy core modules still use `org.deeplearning4j`, `org.nd4j`,
> and `org.datavec` Java packages. New modules (LLM, VLM, audio, OmniHub) use the new
> `org.eclipse.deeplearning4j.*` packages. A complete package renamespacing of all modules is
> planned for a future release.

Release artifacts (`1.0.0-rewrite-alpha2`) resolve directly from **Maven Central**. Optional nightly snapshot dependencies resolve from:
```
https://central.sonatype.com/repository/maven-snapshots/
```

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

## Hardware Backend Switching (CPU, CUDA, Vulkan, Metal, Level Zero, ZLUDA, TPU, Hexagon)

Every module's `pom.xml` declares `<nd4j.backend>nd4j-native</nd4j.backend>` (CPU) by default. To target another hardware accelerator, change `nd4j.backend` in `pom.xml` or pass `-Dnd4j.backend=<artifactId>` on the command line:

| Artifact ID (`-Dnd4j.backend=...`) | Hardware Target | Published OS / Arch Lanes |
|---|---|---|
| `nd4j-native` (default) / `nd4j-native-platform` | CPU (x86_64 / ARM64 — OpenBLAS, oneDNN, ArmCompute, OpenVINO, Triton CPU, Accelerate/MLX) | `linux-x86_64` (+ AlmaLinux 8 `-compat`), `linux-arm64`, `windows-x86_64`, `macos-arm64`, `android-arm64`, `android-x86_64` |
| `nd4j-cuda-12.9-platform` (also `12.6`, `13.1`) | NVIDIA CUDA GPUs (cuBLAS, cuDNN 9.10, CUDA Graphs, Triton/NVRTC/PTX) | `linux-x86_64`, `windows-x86_64` (`12.6`/`12.9`/`13.1`); `linux-arm64` (`13.1` Grace Hopper / Jetson) |
| `nd4j-vulkan-platform` *(meta-backend)* | **Cross-vendor Vulkan GPUs**: NVIDIA (no CUDA toolkit), AMD (RADV/AMDVLK), Intel (ANV), **Broadcom VideoCore V3D 4.2+** (Raspberry Pi 4B/5), Qualcomm Adreno / ARM Mali / Tensor, Apple MoltenVK | `linux-x86_64`, `linux-arm64`, `windows-x86_64`, `android-arm64` (base); `linux-x86_64`, `linux-arm64` (`-mlir-compile`) |
| `nd4j-metal` | Apple Silicon Metal GPUs (Metal ICB + MLX) | `macosx-arm64` |
| `nd4j-levelzero-platform` | Intel Arc / Xe GPUs via oneAPI Level Zero | `linux-x86_64`, `windows-x86_64` |
| `nd4j-zluda-12.9-platform` | AMD ROCm GPUs via ZLUDA (ROCm `6.2.4`, `7.2.4`, `10.0.0`; MIOpen/Triton) | `linux-x86_64`, `windows-x86_64` |
| `nd4j-tpu` | Google Cloud TPU (PJRT / StableHLO) | `linux-x86_64` |
| `nd4j-hexagon` | Qualcomm Hexagon NPU (HVX / QNN) | `linux-x86_64` toolchain / `android-arm64` runtime |

> **Vulkan as a meta-backend:** `nd4j-vulkan-platform` dispatches portable SPIR-V compute shaders through the host Vulkan loader, so a single artifact runs across NVIDIA, AMD, Intel, Broadcom V3D (Raspberry Pi 4B/5), mobile GPUs (Adreno/Mali/Tensor), and MoltenVK without vendor-specific SDKs. Use vendor-native backends (`nd4j-cuda-*`, `nd4j-zluda-12.9-platform`, `nd4j-metal`, `nd4j-levelzero-platform`) when you want peak vendor library integration (cuDNN/MIOpen/Metal ICB).

```bash
# Example: run samediff-examples on Vulkan (AMD/Intel/NVIDIA/Broadcom V3D) or Apple Metal
cd samediff-examples && mvn test -Dnd4j.backend=nd4j-vulkan-platform
cd samediff-examples && mvn test -Dnd4j.backend=nd4j-metal
```

---

## Example Content

Examples are separated into "quickstart" and "advanced" within each project. Below is a complete listing of every example in the repository, organized by module.

---

### [dl4j-examples](dl4j-examples/) -- High-Level DL4J API

#### Quickstart: Feedforward Networks

**Classification:**
- [IrisClassifier](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/feedforward/classification/IrisClassifier.java) -- End-to-end example introducing RecordReaders, MultiLayerConfiguration
- [LinearDataClassifier](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/feedforward/classification/LinearDataClassifier.java) -- Basic classification with plots
- [MNISTDoubleLayer](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/feedforward/classification/MNISTDoubleLayer.java) -- Classify MNIST with multiple layers
- [MoonClassifier](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/feedforward/classification/MoonClassifier.java) -- Model "moon"-shaped data with visualization
- [SaturnClassifier](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/feedforward/classification/SaturnClassifier.java) -- Model "saturn"-shaped data with visualization

**Regression:**
- [CSVDataModel](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/feedforward/regression/CSVDataModel.java) -- Basic regression with plots
- [MathFunctionsModel](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/feedforward/regression/MathFunctionsModel.java) -- Model various mathematical functions
- [SumModel](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/feedforward/regression/SumModel.java) -- Model addition on noisy synthetic data
- [ImageDrawer](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/feedforward/regression/ImageDrawer.java) -- Train a model to draw an image

**Unsupervised:**
- [MNISTAutoencoder](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/feedforward/unsupervised/MNISTAutoencoder.java) -- Basic autoencoder introduction

#### Quickstart: Convolutional Neural Networks

- [LeNetMNIST](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/convolution/LeNetMNIST.java) -- Classic LeNet for MNIST digit classification
- [LeNetMNISTReLu](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/convolution/LeNetMNISTReLu.java) -- LeNet variant with ReLU
- [CIFARClassifier](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/convolution/CIFARClassifier.java) -- Classify the CIFAR dataset
- [CenterLossLeNetMNIST](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/convolution/CenterLossLeNetMNIST.java) -- Train an embedding using center loss
- [Conv1DUCISequenceClassification](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/convolution/Conv1DUCISequenceClassification.java) -- 1D convolution for sequence classification
- [DeconvolutionUpsamplingExample](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/convolution/DeconvolutionUpsamplingExample.java) -- **NEW** Deconvolution and upsampling layers for autoencoders/GANs
- [DepthwiseSeparableConvMNIST](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/convolution/DepthwiseSeparableConvMNIST.java) -- **NEW** MobileNet-style depthwise separable convolutions
- [LocallyConnectedPReLUExample](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/convolution/LocallyConnectedPReLUExample.java) -- **NEW** LocallyConnected2D and PReLU layers

#### Quickstart: Recurrent Neural Networks

- [UCISequenceClassification](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/recurrent/UCISequenceClassification.java) -- Time series classification
- [MemorizeSequence](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/recurrent/MemorizeSequence.java) -- Train an RNN to memorize a character sequence
- [RNNEmbedding](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/recurrent/RNNEmbedding.java) -- EmbeddingLayer as first layer in an RNN
- [VideoFrameClassifier](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/recurrent/VideoFrameClassifier.java) -- Classify shapes in video frames (RNN + CNN + Dense)

#### Quickstart: Variational Auto Encoder

- [VaeMNISTAnomaly](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/variationalautoencoder/VaeMNISTAnomaly.java) -- Unsupervised anomaly detection on MNIST
- [VaeMNIST2dPlots](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/modeling/variationalautoencoder/VaeMNIST2dPlots.java) -- VAE latent space visualization

#### Quickstart: New Features (1.0.0)

- [EvaluationMetricsExample](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/features/evaluation/EvaluationMetricsExample.java) -- **NEW** Complete evaluation API reference (accuracy, F1, ROC, regression metrics)
- [WeightInitExample](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/features/initialization/WeightInitExample.java) -- **NEW** Weight initialization strategies (Xavier, He, Lecun, etc.)
- [TrainingListenersExample](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/features/listeners/TrainingListenersExample.java) -- **NEW** Training listeners and checkpointing
- [LayerNormExample](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/features/normalization/LayerNormExample.java) -- **NEW** Layer normalization on MNIST
- [GroupNormExample](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/features/normalization/GroupNormExample.java) -- **NEW** Group normalization on MNIST
- [NewOptimizersExample](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/features/optimization/NewOptimizersExample.java) -- **NEW** AdaBelief and Adam8bit optimizers
- [ModelSerializationExample](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/features/serialization/ModelSerializationExample.java) -- **NEW** Complete model save/load API reference
- [DataPipelineExample](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/datapipeline/DataPipelineExample.java) -- **NEW** DataVec ETL pipeline API reference

#### Quickstart: Features

- [SaveLoadMultiLayerNetwork](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/features/modelsavingloading/SaveLoadMultiLayerNetwork.java) -- Save and load a multilayer network
- [SaveLoadComputationGraph](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/features/modelsavingloading/SaveLoadComputationGraph.java) -- Save and load a computation graph
- [EarlyStoppingMNIST](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/features/earlystopping/EarlyStoppingMNIST.java) -- Early stopping on MNIST
- [PreSaveFirst](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/features/presavingdatasets/PreSaveFirst.java) & [LoadPreSavedLenetMnistExample](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/features/presavingdatasets/LoadPreSavedLenetMnistExample.java) -- Presaving datasets for faster training
- [WeightedLossFunctionExample](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/features/classimbalance/WeightedLossFunctionExample.java) -- Weighted loss for imbalanced classes
- [BasicUIExample](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/features/userinterface/BasicUIExample.java) -- DL4J training UI
- [UIStorageExample](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/features/userinterface/UIStorageExample.java) -- Save/reload training data for UI
- [RemoteUIExample](dl4j-examples/src/main/java/org/deeplearning4j/examples/quickstart/features/userinterface/RemoteUIExample.java) -- Remote UI in a separate JVM

#### Advanced: Computer Vision

- [TinyYoloHouseNumberDetection](dl4j-examples/src/main/java/org/deeplearning4j/examples/advanced/modeling/objectdetection/TinyYoloHouseNumberDetection.java) -- Object detection with bounding boxes via transfer learning
- [NeuralStyleTransfer](dl4j-examples/src/main/java/org/deeplearning4j/examples/advanced/modeling/styletransfer/NeuralStyleTransfer.java) -- Neural style transfer
- [MultiDigitNumberRecognition](dl4j-examples/src/main/java/org/deeplearning4j/examples/advanced/modeling/captcharecognition/MultiDigitNumberRecognition.java) -- Captcha recognition
- [DenseNetMain](dl4j-examples/src/main/java/org/deeplearning4j/examples/advanced/modeling/densenet/DenseNetMain.java) -- DenseNet for animal image classification
- [SelfAttentionMNIST](dl4j-examples/src/main/java/org/deeplearning4j/examples/advanced/modeling/attention/SelfAttentionMNIST.java) -- **NEW** Self-attention mechanism for MNIST
- [CapsNetMNIST](dl4j-examples/src/main/java/org/deeplearning4j/examples/advanced/modeling/capsulenet/CapsNetMNIST.java) -- **NEW** Capsule network for MNIST

#### Advanced: Natural Language Processing

- [ImdbReviewClassificationRNN](dl4j-examples/src/main/java/org/deeplearning4j/examples/advanced/modeling/textclassification/pretrainedword2vec/ImdbReviewClassificationRNN.java) -- Sentiment classification with RNN
- [ImdbReviewClassificationCNN](dl4j-examples/src/main/java/org/deeplearning4j/examples/advanced/modeling/textclassification/pretrainedword2vec/ImdbReviewClassificationCNN.java) -- Sentiment classification with CNN
- [Paragraph Vectors](dl4j-examples/src/main/java/org/deeplearning4j/examples/advanced/modeling/embeddingsfromcorpus/paragraphvectors/) -- Paragraph vector embedding examples
- [Sequence Vectors](dl4j-examples/src/main/java/org/deeplearning4j/examples/advanced/modeling/embeddingsfromcorpus/sequencevectors/) -- Sequence vector examples
- [Word2Vec](dl4j-examples/src/main/java/org/deeplearning4j/examples/advanced/modeling/embeddingsfromcorpus/word2vec/) -- Word2Vec training and uptraining
- [GenerateTxtModel](dl4j-examples/src/main/java/org/deeplearning4j/examples/advanced/modeling/charmodeling/generatetext/GenerateTxtModel.java) -- Character-level text generation ("write Shakespeare")
- [EmbeddingLayerExample](dl4j-examples/src/main/java/org/deeplearning4j/examples/advanced/modeling/embeddingnet/EmbeddingLayerExample.java) -- **NEW** EmbeddingLayer and EmbeddingSequenceLayer

#### Advanced: Sequence Models & Special Architectures

- [SequenceAnomalyDetection](dl4j-examples/src/main/java/org/deeplearning4j/examples/advanced/modeling/sequenceanomalydetection/SequenceAnomalyDetection.java) -- Anomaly detection on sensor data
- [TrainLotteryModelSeqPrediction](dl4j-examples/src/main/java/org/deeplearning4j/examples/advanced/modeling/sequenceprediction/TrainLotteryModelSeqPrediction.java) -- Sequence prediction on synthetic data
- [AlphaGoZeroTrainer](dl4j-examples/src/main/java/org/deeplearning4j/examples/advanced/modeling/alphagozero/AlphaGoZeroTrainer.java) -- AlphaGo Zero model training
- [AdditionModelWithSeq2Seq](dl4j-examples/src/main/java/org/deeplearning4j/examples/advanced/modeling/seq2seq/AdditionModelWithSeq2Seq.java) -- Seq2seq model that learns addition

#### Advanced: Features

- [CustomActivationUsageEx](dl4j-examples/src/main/java/org/deeplearning4j/examples/advanced/features/customizingdl4j/activationfunctions/CustomActivationUsageEx.java) -- Custom activation functions
- [CustomLayerUsageEx](dl4j-examples/src/main/java/org/deeplearning4j/examples/advanced/features/customizingdl4j/layers/CustomLayerUsageEx.java) -- Custom layers
- [CustomLossUsageEx](dl4j-examples/src/main/java/org/deeplearning4j/examples/advanced/features/customizingdl4j/lossfunctions/CustomLossUsageEx.java) -- Custom loss functions
- [ParallelInferenceExample](dl4j-examples/src/main/java/org/deeplearning4j/examples/advanced/features/inference/ParallelInferenceExample.java) -- Parallel inference
- [CSVExampleEvaluationMetaData](dl4j-examples/src/main/java/org/deeplearning4j/examples/advanced/features/metadata/CSVExampleEvaluationMetaData.java) -- Trace data provenance and prediction errors
- [Transfer Learning](dl4j-examples/src/main/java/org/deeplearning4j/examples/advanced/features/transferlearning/) -- Edit, freeze, and fine-tune pretrained models (VGG16)

---

### [samediff-examples](samediff-examples/) -- SameDiff, LLM, VLM & Audio

#### Quickstart: Basics

- [Ex1_SameDiff_Basics](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/basics/Ex1_SameDiff_Basics.java) -- SameDiff class, variables, functions, forward pass
- [Ex2_LinearRegression](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/basics/Ex2_LinearRegression.java) -- Placeholders, forward pass, gradient calculations
- [Ex3_Variables](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/basics/Ex3_Variables.java) -- Alternate ways to create variables

#### Quickstart: Modeling

- [MNISTFeedforward](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/modeling/MNISTFeedforward.java) -- Create, train, evaluate, save and load a feedforward network
- [MNISTCNN](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/modeling/MNISTCNN.java) -- CNN network with SameDiff
- [CustomListenerExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/modeling/CustomListenerExample.java) -- Custom training listener
- [GraphOptimizerExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/modeling/GraphOptimizerExample.java) -- **NEW** SameDiff graph optimization passes

#### Quickstart: Graph Neural Networks & Graph Analytics (NEW)

- [Ex1_GcnNodeClassification](samediff-examples/src/main/java/org/nd4j/examples/samediff/gnn/Ex1_GcnNodeClassification.java) -- **NEW** GCN node classification with `sd.gnn().gcnConv`
- [Ex2_GraphClassification](samediff-examples/src/main/java/org/nd4j/examples/samediff/gnn/Ex2_GraphClassification.java) -- **NEW** Graph-level classification with GIN + global pooling
- [Ex3_LinkPrediction](samediff-examples/src/main/java/org/nd4j/examples/samediff/gnn/Ex3_LinkPrediction.java) -- **NEW** VGAE link prediction (GCN encoder + inner-product decoder)
- [Ex4_NeighborSampling](samediff-examples/src/main/java/org/nd4j/examples/samediff/gnn/Ex4_NeighborSampling.java) -- **NEW** Mini-batch GraphSAGE with multi-hop neighbour sampling
- [Ex5_GnnLayerGallery](samediff-examples/src/main/java/org/nd4j/examples/samediff/gnn/Ex5_GnnLayerGallery.java) -- **NEW** Gallery of `sd.gnn()` conv layers (GCN, GATv2, SAGE, GIN, Cheb, PNA, GCNII)
- [Ex6_KnowledgeGraphCompletion](samediff-examples/src/main/java/org/nd4j/examples/samediff/gnn/Ex6_KnowledgeGraphCompletion.java) -- **NEW** KG completion with DistMult + negative sampling + MRR/Hits@K
- [Ex7_GraphAnalytics](samediff-examples/src/main/java/org/nd4j/examples/samediff/gnn/Ex7_GraphAnalytics.java) -- **NEW** Personalized PageRank, label propagation, Correct & Smooth, six link-prediction heuristics
- [Ex8_GraphConstruction](samediff-examples/src/main/java/org/nd4j/examples/samediff/gnn/Ex8_GraphConstruction.java) -- **NEW** kNN graph construction from tabular features, then GCN vs a no-graph baseline
- [Ex9_SelfSupervisedGnn](samediff-examples/src/main/java/org/nd4j/examples/samediff/gnn/Ex9_SelfSupervisedGnn.java) -- **NEW** GRACE self-supervised pretraining + frozen-encoder linear probe
- [Ex10_KgeScorerComparison](samediff-examples/src/main/java/org/nd4j/examples/samediff/gnn/Ex10_KgeScorerComparison.java) -- **NEW** TransE vs RotatE vs ComplEx vs TuckER, ranked with MRR/Hits@K

#### Quickstart: LLM / Text Generation (NEW)

- [QwenTextGenerationExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/modeling/llm/QwenTextGenerationExample.java) -- **NEW** Full Qwen LLM pipeline: download GGUF, import to SameDiff, tokenize, generate text with sampling strategies and chat templates
- [GGMLImportExportExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/modeling/llm/GGMLImportExportExample.java) -- **NEW** GGML/GGUF format detection, import, export, quantization/dequantization
- [StructuredExtractionExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/modeling/llm/StructuredExtractionExample.java) -- **NEW** Entity/attribute JSON extraction from free text with the specialized LFM2-350M-Extract model

#### Quickstart: Pipeline (NEW)

- [AutoModelExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/pipeline/AutoModelExample.java) -- **NEW** AutoModel.fromPretrained() for GGUF/SafeTensors/ONNX/SDZ model loading, LoadConfig, OmniHub integration
- [TokenizerExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/pipeline/TokenizerExample.java) -- **NEW** HuggingFaceTokenizer: encode/decode, batch encoding, vocab operations, chat template formatting
- [SentenceEmbeddingsExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/pipeline/SentenceEmbeddingsExample.java) -- **NEW** Text embeddings + semantic search with BGE-small (ONNX import, CLS pooling, cosine top-k) — the retrieval half of RAG
- [MultiModelPipelineExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/pipeline/MultiModelPipelineExample.java) -- **NEW** Multi-stage LLM pipeline orchestration (`ModelType`, `PipelineStage`, `MultiModelPipelineConfig`) and cross-document `EntityStore` resolution (person, organization, location strategies)
- [DiffusionGenerationExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/pipeline/DiffusionGenerationExample.java) -- **NEW** Diffusion & flow-matching media generation: `NoiseSchedulerFactory` (DDIM, EulerDiscrete, FlowMatchEuler), `SameDiffImageGenerator` (PNG), and `SameDiffVideoGenerator` (MJPEG `.avi`)

#### Quickstart: Vision-Language Models (NEW)

- [SmolDoclingVLMExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/modeling/vlm/SmolDoclingVLMExample.java) -- **NEW** SmolDocling 256M VLM for document understanding (OCR, table extraction, markdown conversion)
- [VideoVLMExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/modeling/vlm/VideoVLMExample.java) -- **NEW** Video VLM preprocessing pipeline (frame extraction, temporal sampling)
- [VlmTrainingAndEvalExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/modeling/vlm/VlmTrainingAndEvalExample.java) -- **NEW** VLM fine-tuning (`ImageTiler`, `VlmFineTuneConfig`, `VlmTrainingPipeline` encoder freeze + LoRA + merge) and benchmarks (DocVQA/ANLS, ChartQA/RelaxedAccuracy, TextVQA, POPE)

#### Quickstart: Audio (NEW)

- [WhisperSpeechToTextExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/modeling/audio/WhisperSpeechToTextExample.java) -- **NEW** OpenAI Whisper speech-to-text: model download, transcription, mel spectrogram, audio preprocessing
- [TtsSpeechSynthesisExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/modeling/audio/TtsSpeechSynthesisExample.java) -- **NEW** Kokoro & Piper TTS inference: streaming audio chunks, WAV export, voice style blending, `PronunciationReplacer`, and `AudioResampler`
- [TtsTrainingPipelineExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/modeling/audio/TtsTrainingPipelineExample.java) -- **NEW** Text-to-speech training pipeline

#### Quickstart: SameDiff Operations (NEW)

- [SameDiffOpsExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/operations/SameDiffOpsExample.java) -- **NEW** SameDiff operations namespace overview
- [CNNOpsExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/operations/CNNOpsExample.java) -- **NEW** sd.cnn() -- conv2d, pooling, batch norm, etc.
- [RNNOpsExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/operations/RNNOpsExample.java) -- **NEW** sd.rnn() -- LSTM, GRU, SRU cells
- [TransformerOpsExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/operations/TransformerOpsExample.java) -- **NEW** sd.nn() -- Multi-head attention, RoPE, RMS norm, KV cache
- [LossOpsExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/operations/LossOpsExample.java) -- **NEW** sd.loss() -- Cross-entropy, MSE, hinge, Huber, etc.
- [LinalgOpsExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/operations/LinalgOpsExample.java) -- **NEW** sd.linalg() -- SVD, Cholesky, QR, eigenvalues
- [ImageOpsExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/operations/ImageOpsExample.java) -- **NEW** sd.image() -- Resize, crop, pad, color space conversion
- [AudioOpsExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/operations/AudioOpsExample.java) -- **NEW** sd.audio() -- STFT, mel spectrogram, MFCC
- [SignalMathBitwiseOpsExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/operations/SignalMathBitwiseOpsExample.java) -- **NEW** Signal processing, math, bitwise, and random operations
- [TransformerOpsAdvancedExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/operations/TransformerOpsAdvancedExample.java) -- **NEW** FlashAttention, GQA, RoPE, Fused RoPE, LLaMA-style transformer block
- [MoEAndSSMOpsExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/operations/MoEAndSSMOpsExample.java) -- **NEW** Mixture of Experts and Mamba-2 SSM ops
- [SparseOpsExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/operations/SparseOpsExample.java) -- **NEW** sd.sparse() -- CSR/COO/CSC/BSR, SpMV/SpMM/SpGEMM, sparse attention (SDDMM + row softmax), Laplacians, differentiable end-to-end

#### Quickstart: Training & Fine-Tuning (NEW)

- [HuggingFaceGgufFullFineTuneExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/training/HuggingFaceGgufFullFineTuneExample.java) -- **NEW** HuggingFace download -> GGUF import -> SameDiff output read, then a compact full fine-tune probe with before/after loss and probability output
- [HuggingFaceGgufLoRAFineTuneExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/training/HuggingFaceGgufLoRAFineTuneExample.java) -- **NEW** LoRA PEFT on the HF GGUF ingestion path, with adapter training, decoded generated text, and merged-output verification
- [HuggingFaceGgufQLoRAFineTuneExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/training/HuggingFaceGgufQLoRAFineTuneExample.java) -- **NEW** QLoRA PEFT with 4-bit NF4/double-quant configuration, before/after output reads, decoded generated text, and merged-adapter verification
- [HuggingFaceGgufDistillationExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/training/HuggingFaceGgufDistillationExample.java) -- **NEW** Teacher-to-student knowledge distillation on the HF GGUF ingestion path with cached teacher logits and `DistillationKLLoss`
- See also [POST_TRAINING.md](samediff-examples/POST_TRAINING.md) for a guide to choosing between SFT, DPO, ORPO, SimPO, KTO, PPO, and GRPO.
- [SFTLoRATrainingConfigExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/training/SFTLoRATrainingConfigExample.java) -- **NEW** SFT, LoRA, GRPO, DPO, and mixed precision training configs
- [AdvancedPEFTConfigExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/training/AdvancedPEFTConfigExample.java) -- **NEW** Advanced PEFT (Parameter-Efficient Fine-Tuning) configurations
- [SpecializedPEFTConfigExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/training/SpecializedPEFTConfigExample.java) -- **NEW** Specialized PEFT methods
- [MixedPrecisionTrainingExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/training/MixedPrecisionTrainingExample.java) -- **NEW** FP16/BF16 mixed precision training
- [FP8TrainingExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/training/FP8TrainingExample.java) -- **NEW** FP8 (E4M3/E5M2) mixed precision training with per-tensor scaling
- [Adam8bitGradientAccumulationExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/training/Adam8bitGradientAccumulationExample.java) -- **NEW** 8-bit Adam optimizer and gradient accumulation
- [KnowledgeDistillationExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/training/KnowledgeDistillationExample.java) -- **NEW** Knowledge distillation (teacher-student)
- [KnowledgeDistillationConfigExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/training/KnowledgeDistillationConfigExample.java) -- **NEW** Distillation configuration options
- [TransferLearningAndFreezingExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/training/TransferLearningAndFreezingExample.java) -- **NEW** Transfer learning, variable freezing, PeftModel
- [TransferLearningConfigExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/training/TransferLearningConfigExample.java) -- **NEW** Transfer learning configuration
- [LRScheduleConfigExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/training/LRScheduleConfigExample.java) -- **NEW** Learning rate schedule configurations
- [RLAlignmentConfigExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/training/RLAlignmentConfigExample.java) -- **NEW** RL alignment (RLHF/GRPO/DPO) configurations
- [DataCurationPipelineExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/training/DataCurationPipelineExample.java) -- **NEW** Data curation pipeline for LLM training

#### Advanced: Dynamic Shape Plan (DSP) Execution (NEW)

- [DSPExecutionExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/execution/DSPExecutionExample.java) -- **NEW** Dynamic Shape Plan execution
- [DSPAdvancedExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/execution/DSPAdvancedExample.java) -- **NEW** Advanced DSP API
- [DSPBackendsAndKernelSelectionExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/execution/DSPBackendsAndKernelSelectionExample.java) -- **NEW** DSP backends, kernel selection, graph execution modes
- [DSPDiskCacheAndTritonExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/execution/DSPDiskCacheAndTritonExample.java) -- **NEW** Disk cache and Triton compilation cache
- [DSPModesAndCachingExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/execution/DSPModesAndCachingExample.java) -- **NEW** Side-by-side live DSP mode benchmark/accuracy matrix (`GraphExecutionMode`, `DspCompilationMode`) and end-to-end DSP caching (`DspPlanDiskCache` cold→warm→invalidate, shape-keyed plan cache, replay cache telemetry, unified `DiskCaches` report/purge)
- [DSPDiagnosticsAndDebuggingExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/execution/DSPDiagnosticsAndDebuggingExample.java) -- **NEW** Diagnostics, debugging, plan introspection
- [KernelSpecSideLoaderExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/execution/KernelSpecSideLoaderExample.java) -- **NEW** Runtime JSON v2 custom kernel side-loading, transactional verification (`KernelSpecTester`), SameDiff DSP execution, and SHA-256 integrity pinning
- [KernelSpecTuningAndAutoTunerExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/execution/KernelSpecTuningAndAutoTunerExample.java) -- **NEW** Per-backend hardware tuning packs, `KernelSpecAutoTuner` starter-pack export and verify-first sweep, and `benchmarkAndVerify`
- [KernelSpecRewritesAndPoliciesExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/execution/KernelSpecRewritesAndPoliciesExample.java) -- **NEW** Declarative SameDiff subgraph rewrite/fusion rules (`rewrites[]`), external fan-out/protected-output safety, and runtime policy overrides (`policies[]`)

#### Advanced: LLM Generation Pipeline (NEW)

- [LLMGenerationPipelineExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/generation/LLMGenerationPipelineExample.java) -- **NEW** Complete API reference for GenerationPipeline, SamplingConfig, KV cache, streaming generation
- [GenerationSessionContinuationExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/generation/GenerationSessionContinuationExample.java) -- **NEW** Resumable multi-turn / chunked decoding via `GenerationSession` with retained KV cache
- [DraftModelSpeculativeDecodingExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/generation/DraftModelSpeculativeDecodingExample.java) -- **NEW** End-to-end draft-model speculative decoding (SmolLM2-135M draft + SmolLM2-1.7B target) with acceptance metrics and lossless verification
- [MtpSpeculativeDecodingExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/generation/MtpSpeculativeDecodingExample.java) -- **NEW** Multi-Token Prediction (MTP) speculative decoding using a model's bundled predictor head
- [SpeculativeDecodingExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/generation/SpeculativeDecodingExample.java) -- **NEW** Speculative decoding: NgramSpeculator, DraftModelSpeculator, acceptance rate tuning
- [ContinuousBatchingExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/generation/ContinuousBatchingExample.java) -- **NEW** Continuous batching: ContinuousBatchScheduler, ChunkedPrefillEngine, slot management
- [ConstrainedJsonAndToolCallingExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/generation/ConstrainedJsonAndToolCallingExample.java) -- **NEW** Structured output & tool calling: `JsonSchemaConstraint`, `ConstraintMasker`, `ToolCallConstraint`, `ToolCallParser`, `ToolSchemaValidator`, and `FamilyChatTemplates`
- [KVCacheManagementExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/generation/KVCacheManagementExample.java) -- **NEW** Advanced KV cache subsystems: `PagedKVCache` (prefix sharing, rollback, INT8 active quantization), `RadixPrefixCache`, `TurboQuantCodebook`, StreamingLLM/H2O eviction policies, `KVCacheCheckpointManager`, and `MLAKVCache`
- [MultiLoraServingExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/generation/MultiLoraServingExample.java) -- **NEW** Multi-tenant LoRA serving: mixed-rank `MultiLoraAdapterRegistry`, zero-pad segmented `MultiLoraSgmv`, and `ContinuousBatchConfig` / `ContinuousBatchScheduler`
- [SamplingStrategiesExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/generation/SamplingStrategiesExample.java) -- **NEW** All sampling knobs on one loaded model: greedy, temperature/top-k/top-p, min-p, typical-p, XTC, penalty families, llama.cpp defaults

#### Advanced: LLM Evaluation (NEW)

- [LLMEvalBenchmarkExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/evaluation/LLMEvalBenchmarkExample.java) -- **NEW** LLM evaluation harness: MMLU, ARC, GSM8K, HellaSwag, TruthfulQA, Winogrande benchmarks

#### Custom DL4J Layers with SameDiff

- [Ex1BasicSameDiffLayerExample](samediff-examples/src/main/java/org/nd4j/examples/samediff/customizingdl4j/Ex1BasicSameDiffLayerExample.java) -- Custom DL4J layer using SameDiff
- [Ex2LambdaLayer](samediff-examples/src/main/java/org/nd4j/examples/samediff/customizingdl4j/Ex2LambdaLayer.java) -- Custom lambda layer
- [Ex3LambdaVertex](samediff-examples/src/main/java/org/nd4j/examples/samediff/customizingdl4j/Ex3LambdaVertex.java) -- Custom lambda vertex

---

### [onnx-import-examples](onnx-import-examples/) -- ONNX, OmniHub & Model Import

#### ONNX Import

- [OnnxImportLoad](onnx-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/onnx/OnnxImportLoad.java) -- Import an ONNX model into SameDiff
- [OnnxImportSave](onnx-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/onnx/OnnxImportSave.java) -- Import and save an ONNX model
- [OnnxRuntimeRunnerExample](onnx-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/onnx/OnnxRuntimeRunnerExample.java) -- **NEW** Run an ONNX model natively via `OnnxRuntimeRunner` (`nd4j-onnxruntime`), import into SameDiff, and verify `0.00e+00` numerical parity
- [ImageProcessUtils](onnx-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/onnx/ImageProcessUtils.java) -- Image preprocessing utilities for inference

#### OmniHub & Multi-Format Import (NEW)

- [OmniHubPretrainedModels](onnx-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/omnihub/OmniHubPretrainedModels.java) -- **NEW** Load pretrained models from the DL4J zoo and HuggingFace Hub
- [HuggingFaceGGUFImport](onnx-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/omnihub/HuggingFaceGGUFImport.java) -- **NEW** Download and import GGUF models from HuggingFace
- [GGMLModelImportExample](onnx-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/omnihub/GGMLModelImportExample.java) -- **NEW** Low-level GGUF/GGML import and export API
- [SafeTensorsImportExample](onnx-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/omnihub/SafeTensorsImportExample.java) -- **NEW** SafeTensors format import (HuggingFace standard)
- [TorchScriptImportExample](onnx-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/omnihub/TorchScriptImportExample.java) -- **NEW** TorchScript (.pt) model import

---

### [sdx-runtime-examples](sdx-runtime-examples/) -- SDX Self-Contained Runtime (NEW)

Deploy compiled SameDiff models (`.sdz`) with the standalone SDX runtime -- no JVM required at inference time (ADR 0073/0074). Full conformance/end-to-end suites (Java, Python, Rust, Kotlin, Swift, C#, Node.js, React Native, REST/gRPC serving) moved into the main `deeplearning4j` repository under `nd4j/sdx-runtime-examples` (opt-in profile `-Psdx`). This repository retains minimal quickstarts and the browser WebAssembly demo:

- [java](sdx-runtime-examples/java/BasicUsage.java), [python](sdx-runtime-examples/python/basic_usage.py), [rust](sdx-runtime-examples/rust/basic_usage.rs), [kotlin](sdx-runtime-examples/kotlin/BasicUsage.kt), [swift](sdx-runtime-examples/swift/BasicUsage.swift), [csharp](sdx-runtime-examples/csharp/BasicUsage.cs) -- **NEW** Minimal `BasicUsage` quickstarts for six languages
- [typescript/wasm](sdx-runtime-examples/typescript/wasm/) -- **NEW** Browser WebAssembly wrapper and end-to-end demo

---

### [nd4j-ndarray-examples](nd4j-ndarray-examples/) -- ND4J NDArray Operations

#### Quickstart

- [Nd4jEx0-10](nd4j-ndarray-examples/src/main/java/org/nd4j/examples/quickstart/) -- NDArray basics: creation, indexing, slicing, operations, accumulations, boolean indexing, matrix multiplication, reshaping, transformations, element-wise operations

#### Advanced

- [GpuDeviceFailoverExample](nd4j-ndarray-examples/src/main/java/org/nd4j/examples/advanced/devicemanagement/GpuDeviceFailoverExample.java) -- **NEW** Multi-device memory management, routing policies, and OOM failover via `DeviceMemoryManager`
- [MultiClassLogitExample](nd4j-ndarray-examples/src/main/java/org/nd4j/examples/advanced/lowlevelmodeling/MultiClassLogitExample.java) -- Multiclass logistic regression from scratch
- [WorkspacesExample](nd4j-ndarray-examples/src/main/java/org/nd4j/examples/advanced/memoryoptimization/WorkspacesExample.java) -- Memory management with workspaces
- [Nd4jEx11-14](nd4j-ndarray-examples/src/main/java/org/nd4j/examples/advanced/operations/) -- BLAS AXPY, large matrices, serialization, normalizers
- [CustomOpsExamples](nd4j-ndarray-examples/src/main/java/org/nd4j/examples/advanced/operations/CustomOpsExamples.java) -- DynamicCustomOp usage

---

### [tensorflow-keras-import-examples](tensorflow-keras-import-examples/) -- TensorFlow & Keras Import

#### Keras

- [SimpleSequentialMlpImport](tensorflow-keras-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/keras/quickstart/SimpleSequentialMlpImport.java) -- Import Keras Sequential model
- [SimpleFunctionalMlpImport](tensorflow-keras-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/keras/quickstart/SimpleFunctionalMlpImport.java) -- Import Keras Functional model
- [ImportDeepMoji](tensorflow-keras-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/keras/advanced/deepmoji/ImportDeepMoji.java) -- DeepMoji import with custom layer
- [KerasAdvancedLayerImportExample](tensorflow-keras-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/keras/advanced/layertypes/KerasAdvancedLayerImportExample.java) -- **NEW** Comprehensive Keras layer type support reference

#### TensorFlow

- [MNISTMLP](tensorflow-keras-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/tf/quickstart/MNISTMLP.java) -- Import a frozen TF model
- [BostonHousingPricesModel](tensorflow-keras-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/tf/quickstart/BostonHousingPricesModel.java) -- Basic TF import
- [ModifyMNISTMLP](tensorflow-keras-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/tf/quickstart/ModifyMNISTMLP.java) -- Import, modify graph, execute dynamically
- [TensorFlowLiteRunnerExample](tensorflow-keras-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/tf/quickstart/TensorFlowLiteRunnerExample.java) -- **NEW** Run a `.tflite` FlatBuffer model natively via `TensorFlowLiteRunner` (`nd4j-tensorflow-lite`)
- [TFGraphRunnerExample](tensorflow-keras-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/tf/advanced/tfgraphrunnerinjava/TFGraphRunnerExample.java) -- Run a TensorFlow graph from Java

---

### [dl4j-distributed-training-examples](dl4j-distributed-training-examples/) -- Distributed Training on Spark (Legacy)

> **Note:** Apache Spark modules (`dl4j-spark`, `dl4j-spark-parameterserver`) were removed in DL4J `1.0.0-rewrite`. These examples are retained for historical reference only and are excluded from CI.

- [Tiny ImageNet](dl4j-distributed-training-examples/src/main/java/org/deeplearning4j/distributedtrainingexamples/tinyimagenet/) -- Train a CNN on Tiny ImageNet, local and Spark versions
- [Patent Classification](dl4j-distributed-training-examples/src/main/java/org/deeplearning4j/distributedtrainingexamples/patent/) -- Document classification on ~500GB raw text, demonstrates near-linear scaling

---

### [data-pipeline-examples](data-pipeline-examples/) -- DataVec ETL Pipelines (Local)

#### Loading Data

- [Ex01_FileSplitExample](data-pipeline-examples/src/main/java/org/deeplearning4j/datapipelineexamples/loading/Ex01_FileSplitExample.java) -- FileSplit for loading files
- [Ex02_CollectionSplitExample](data-pipeline-examples/src/main/java/org/deeplearning4j/datapipelineexamples/loading/Ex02_CollectionSplitExample.java) -- Split from a collection of URIs
- [Ex03_NumberedFileInputSplitExample](data-pipeline-examples/src/main/java/org/deeplearning4j/datapipelineexamples/loading/Ex03_NumberedFileInputSplitExample.java) -- Numbered file patterns
- [Ex04_TransformSplitExample](data-pipeline-examples/src/main/java/org/deeplearning4j/datapipelineexamples/loading/Ex04_TransformSplitExample.java) -- Map URIs to new URIs
- [Ex05_SamplingBaseInputSplitExample](data-pipeline-examples/src/main/java/org/deeplearning4j/datapipelineexamples/loading/Ex05_SamplingBaseInputSplitExample.java) -- Train/validation/test splits
- [Ex06_KFoldIteratorFromDataSet](data-pipeline-examples/src/main/java/org/deeplearning4j/datapipelineexamples/loading/Ex06_KFoldIteratorFromDataSet.java) -- K-Fold cross-validation

#### Transforming & Analyzing Data

- [IrisCSVTransform](data-pipeline-examples/src/main/java/org/deeplearning4j/datapipelineexamples/transform/basic/IrisCSVTransform.java) -- Schema and TransformProcess basics (`LocalTransformExecutor`)
- [CSVMixedDataTypesLocal](data-pipeline-examples/src/main/java/org/deeplearning4j/datapipelineexamples/transform/basic/CSVMixedDataTypesLocal.java) -- Column removal, filtering, invalid value replacement, datetime parsing (writes CSV output)
- [CSVMixedDataTypes](data-pipeline-examples/src/main/java/org/deeplearning4j/datapipelineexamples/transform/basic/CSVMixedDataTypes.java) -- Same preprocessing pipeline executed in-memory via `LocalTransformExecutor`
- [PrintSchemasAtEachStep](data-pipeline-examples/src/main/java/org/deeplearning4j/datapipelineexamples/transform/debugging/PrintSchemasAtEachStep.java) -- Debug transform pipelines
- [IrisAnalysis](data-pipeline-examples/src/main/java/org/deeplearning4j/datapipelineexamples/analysis/IrisAnalysis.java) -- Dataset analysis as HTML
- [JoinExample](data-pipeline-examples/src/main/java/org/deeplearning4j/datapipelineexamples/transform/basic/JoinExample.java) -- Dataset joins
- [PivotExample](data-pipeline-examples/src/main/java/org/deeplearning4j/datapipelineexamples/transform/basic/PivotExample.java) -- Record pivoting by key
- [CustomReduceExample](data-pipeline-examples/src/main/java/org/deeplearning4j/datapipelineexamples/transform/custom/CustomReduceExample.java) -- Custom reductions

#### Formats

- [SVMLightExample](data-pipeline-examples/src/main/java/org/deeplearning4j/datapipelineexamples/formats/svmlight/SVMLightExample.java) -- MNIST in SVMLight format
- [ImagePipelineExample](data-pipeline-examples/src/main/java/org/deeplearning4j/datapipelineexamples/formats/image/ImagePipelineExample.java) -- Image pipeline with augmentation transforms

---

### [python4j-examples](python4j-examples/) -- Python4j: Java-Python Interop (NEW)

- [Python4jBasicsExample](python4j-examples/src/main/java/org/eclipse/deeplearning4j/examples/python4j/Python4jBasicsExample.java) -- **NEW** Execute Python from Java: PythonExecutioner, PythonGIL, typed variables (INT/FLOAT/STR/LIST/DICT), PythonObject API
- [NumpyBridgeExample](python4j-examples/src/main/java/org/eclipse/deeplearning4j/examples/python4j/NumpyBridgeExample.java) -- **NEW** Zero-copy INDArray to NumPy bridge: pass tensors between Java and Python without copies

---

### [mvn-project-template](mvn-project-template/) -- Starter Template

- [SameDiffQuickstart](mvn-project-template/src/main/java/org/deeplearning4j/examples/sample/SameDiffQuickstart.java) -- **Primary starter:** minimal SameDiff + DSP MLP training & inference template (`nd4j-api` + pluggable backend)
- [LeNetMNIST](mvn-project-template/src/main/java/org/deeplearning4j/examples/sample/LeNetMNIST.java) -- Classic `MultiLayerNetwork` LeNet example

---

### [graalvm-native-image-example](graalvm-native-image-example/) -- GraalVM Native Image (NEW)

Compile an ND4J/SameDiff inference app to a single native binary with GraalVM `native-image` (ADR 0099). The `native` Maven profile wires up the framework's bundled `META-INF/native-image` metadata (run-time class initialization, JNI resource config); `build-native.sh` checks prerequisites. Runs on the stock JVM too.

- [NativeImageInferenceExample](graalvm-native-image-example/src/main/java/org/nd4j/examples/graalvm/NativeImageInferenceExample.java) -- **NEW** Eager ops + a SameDiff MLP forward pass: the workload compiled into the binary

---

### [android-examples](android-examples/) -- Android

Android application using DL4J. Uses Gradle (not Maven). See [README](android-examples/README.md).

---

### [oreilly-book-dl4j-examples](oreilly-book-dl4j-examples/) -- Legacy (beta2)

Legacy examples from the O'Reilly book. Uses older `1.0.0-beta2` version with **old Maven groupIds** (`org.deeplearning4j`, `org.nd4j`, `org.datavec`). Not updated for the 1.0.0 release. Kept for historical reference.

---

## Feedback & Contributions

While these examples don't cover all the features available in DL4J the intent is to cover functionality required for most users -- beginners and advanced. File an issue [here](https://github.com/eclipse/deeplearning4j-examples/issues) if you have feedback or feature requests that are not covered here.

We welcome contributions from the community. More information can be found [here](CONTRIBUTORS.md).
