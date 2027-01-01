# Sample Template Project (`1.0.0-rewrite`)

Minimal standalone Maven project template for Eclipse Deeplearning4j `1.0.0-rewrite`.

- **Primary API (`SameDiff` + DSP):** See [SameDiffQuickstart.java](src/main/java/org/deeplearning4j/examples/sample/SameDiffQuickstart.java). SameDiff only requires `nd4j-api` plus one hardware backend.
- **Classic DL4J Layer API (`MultiLayerNetwork`):** See [LeNetMNIST.java](src/main/java/org/deeplearning4j/examples/sample/LeNetMNIST.java) (uses `deeplearning4j-core`, which you can remove if you only use SameDiff).

## Build and Run

```bash
# Compile and run the SameDiff starter on CPU (default)
mvn compile exec:java -Dexec.mainClass="org.deeplearning4j.examples.sample.SameDiffQuickstart"

# Run on NVIDIA CUDA or cross-vendor Vulkan GPU
mvn compile exec:java -Dnd4j.backend=nd4j-cuda-12.9-platform -Dexec.mainClass="org.deeplearning4j.examples.sample.SameDiffQuickstart"
mvn compile exec:java -Dnd4j.backend=nd4j-vulkan-platform -Dexec.mainClass="org.deeplearning4j.examples.sample.SameDiffQuickstart"
```

Documentation: [deeplearning4j.konduit.ai](https://deeplearning4j.konduit.ai/)
