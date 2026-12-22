/*
 * Licensed to the Apache Software Foundation (ASF) under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The ASF licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License.  You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.nd4j.examples.graalvm;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.scalar.RectifiedLinear;
import org.nd4j.linalg.factory.Nd4j;

import java.util.HashMap;
import java.util.Map;

/**
 * GraalVM Native Image + ND4J Example
 *
 * <p>This example demonstrates:
 * <ol>
 *   <li>Eager ND4J tensor operations (relu, softmax, sum, mean, argmax)</li>
 *   <li>A SameDiff 2-layer MLP: input(4) -&gt; dense(8, relu) -&gt; dense(2, softmax)</li>
 * </ol>
 *
 * <p>The example is designed to run both as a standard JVM application and
 * as a GraalVM native-image compiled binary. All operations use fixed seeds
 * and in-memory data — no external downloads or file I/O required.
 *
 * <p>Native image build (requires GraalVM JDK with native-image):
 * <pre>
 *   mvn -nsu -Pnative package
 *   ./target/nd4j-native-inference
 * </pre>
 *
 * <p>JVM run:
 * <pre>
 *   mvn -nsu compile exec:java
 * </pre>
 *
 * <p>Key native-image configuration required for ND4J (from ADR 0099,
 * wired into each module's META-INF/native-image/native-image.properties):
 * <ul>
 *   <li>{@code org.nd4j.linalg.factory.Nd4j} — runtime init (ServiceLoader backend discovery)</li>
 *   <li>{@code org.nd4j.nativeblas.NativeOpsHolder} — runtime init (JNI loading)</li>
 *   <li>{@code org.nd4j.linalg.cpu.nativecpu.bindings.Nd4jCpu} — runtime init (generated JNI)</li>
 *   <li>{@code org.bytedeco.javacpp.Loader} / {@code Pointer} — runtime init (native extraction)</li>
 *   <li>{@code org.nd4j.common.config.ND4JClassLoading} — runtime init (context classloader capture)</li>
 * </ul>
 */
public class NativeImageInferenceExample {

    public static void main(String[] args) {
        System.out.println("=== ND4J GraalVM Native Image Example ===");
        System.out.println();

        // ---------------------------------------------------------------
        // Section 1: Eager ND4J tensor operations
        // ---------------------------------------------------------------
        System.out.println("--- Section 1: Eager ND4J Operations ---");

        // Create a fixed 3x4 array with known values
        INDArray input = Nd4j.create(new float[]{
                1.0f, -2.0f,  3.0f,  0.5f,
               -1.0f,  4.0f,  0.0f, -3.0f,
                2.0f,  0.1f, -0.5f,  1.5f
        }, new int[]{3, 4});
        System.out.println("Input [3x4]:");
        System.out.println(input);

        // ReLU (element-wise max(0, x))
        INDArray relu = Nd4j.getExecutioner().exec(new RectifiedLinear(input.dup()));
        System.out.println("ReLU:");
        System.out.println(relu);

        // Row-wise softmax
        INDArray softmax = Nd4j.nn().softmax(input, 1);
        System.out.println("Softmax (row-wise):");
        System.out.println(softmax);

        // Sum and mean over all elements
        double sum = input.sumNumber().doubleValue();
        double mean = input.meanNumber().doubleValue();
        System.out.printf("Sum of all elements: %.4f%n", sum);
        System.out.printf("Mean of all elements: %.4f%n", mean);

        // Argmax along axis 1 (per row)
        INDArray argmax = Nd4j.argMax(input, 1);
        System.out.println("Argmax per row (axis=1): " + argmax.toIntVector()[0]
                + ", " + argmax.toIntVector()[1]
                + ", " + argmax.toIntVector()[2]);
        System.out.println();

        // ---------------------------------------------------------------
        // Section 2: SameDiff 2-layer MLP
        //   Architecture: input(4) -> matmul+bias -> relu(8) -> matmul+bias -> softmax(2)
        // ---------------------------------------------------------------
        System.out.println("--- Section 2: SameDiff 2-Layer MLP ---");
        System.out.println("Architecture: input(4) -> dense(8, relu) -> dense(2, softmax)");

        Nd4j.getRandom().setSeed(12345L);

        SameDiff sd = SameDiff.create();

        // Layer 1 weights and bias: [4, 8] and [8]
        INDArray w1Data = Nd4j.rand(DataType.FLOAT, 4, 8).muli(0.1);
        INDArray b1Data = Nd4j.zeros(DataType.FLOAT, 8);

        // Layer 2 weights and bias: [8, 2] and [2]
        INDArray w2Data = Nd4j.rand(DataType.FLOAT, 8, 2).muli(0.1);
        INDArray b2Data = Nd4j.zeros(DataType.FLOAT, 2);

        // Define variables
        SDVariable w1 = sd.var("w1", w1Data);
        SDVariable b1 = sd.var("b1", b1Data);
        SDVariable w2 = sd.var("w2", w2Data);
        SDVariable b2 = sd.var("b2", b2Data);

        // Placeholder for input: shape [batchSize, 4]
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1, 4);

        // Forward pass
        // Layer 1: z1 = x * w1 + b1, a1 = relu(z1)
        SDVariable z1 = sd.nn().linear(x, w1, b1);   // [batch, 8]
        SDVariable a1 = sd.nn().relu(z1, 0.0);         // [batch, 8]

        // Layer 2: z2 = a1 * w2 + b2, out = softmax(z2)
        SDVariable z2 = sd.nn().linear(a1, w2, b2);   // [batch, 2]
        SDVariable out = sd.nn().softmax("output", z2, -1);  // [batch, 2]

        // Fixed 3-sample batch input: [3, 4]
        INDArray batchInput = Nd4j.create(new float[]{
                1.0f, 0.5f, -0.3f, 0.8f,
                0.2f, -1.0f, 0.4f, 0.6f,
               -0.5f, 0.9f,  0.1f, -0.7f
        }, new int[]{3, 4});

        // Run inference
        Map<String, INDArray> feedMap = new HashMap<>();
        feedMap.put("x", batchInput);

        Map<String, INDArray> result = sd.output(feedMap, "output");
        INDArray mlpOutput = result.get("output");

        System.out.println("MLP Input [3x4]:");
        System.out.println(batchInput);
        System.out.println("MLP Output (softmax probabilities) [3x2]:");
        System.out.println(mlpOutput);

        // Verify outputs sum to ~1.0 per row (softmax property)
        INDArray rowSums = mlpOutput.sum(1);
        System.out.println("Row sums (should all be ~1.0): " + rowSums);
        System.out.println();

        System.out.println("Example completed successfully.");
    }
}
