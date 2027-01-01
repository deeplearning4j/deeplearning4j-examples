## Eclipse Deeplearning4j: Distributed Training Examples (Legacy Spark Archive)

> **ARCHIVAL — Apache Spark modules were removed in `1.0.0-rewrite`.**
>
> The Spark 2.4 / Hadoop distributed training examples in this directory are retained for historical reference only (`1.0.0-M2.1` and earlier). For multi-GPU training and multi-device inference in `1.0.0-rewrite`:
> - **SameDiff + DSP multi-device / tensor & pipeline parallelism:** See [`../samediff-examples`](../samediff-examples) and the [DSP Framework Overview](https://deeplearning4j.konduit.ai/).
> - **Classic DL4J single-machine multi-GPU training:** Use `ParallelWrapper` in `deeplearning4j-parallel-wrapper`.

This directory originally demonstrated DL4J's legacy Apache Spark + Aeron parameter-averaging / asynchronous SGD training (`tinyimagenet` and `patent` classification).

[Go back](../README.md) to the main repository page to explore active `1.0.0-rewrite` examples. File an issue [here](https://github.com/eclipse/deeplearning4j-examples/issues) to request new features.

* [tinyimagenet](src/main/java/org/deeplearning4j/distributedtrainingexamples/tinyimagenet) — legacy CNN training on Tiny ImageNet (includes a single-machine variant)
* [Patent Classification](src/main/java/org/deeplearning4j/distributedtrainingexamples/patent/README.md) — legacy document classification on raw text (includes a single-machine variant)
