/* *****************************************************************************
 *
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

package org.deeplearning4j.modelimportexamples.onnx;

import onnx.Onnx;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.onnxruntime.runner.OnnxRuntimeRunner;
import org.nd4j.samediff.frameworkimport.onnx.importer.OnnxFrameworkImporter;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.Collections;
import java.util.Map;

/**
 * ONNX Runtime Native Execution &amp; SameDiff Parity Verification Example.
 *
 * <p>Demonstrates {@link OnnxRuntimeRunner} (from {@code nd4j-onnxruntime}) executing an ONNX
 * model directly with ND4J {@link INDArray}s, and compares its output bit-for-bit against
 * importing the exact same {@code .onnx} graph into {@link SameDiff} via
 * {@link OnnxFrameworkImporter}.</p>
 *
 * <p>Runs completely self-contained by writing a temporary 2-op ONNX graph
 * ({@code y = Relu(MatMul(x, W) + b)}) in protobuf format, or pass your own model via
 * CLI argument or {@code -Dexample.onnx.path=/path/to/model.onnx}.</p>
 */
public class OnnxRuntimeRunnerExample {
    private static final Logger log = LoggerFactory.getLogger(OnnxRuntimeRunnerExample.class);

    public static void main(String[] args) throws Exception {
        Nd4j.getRandom().setSeed(42);

        String userPath = args.length > 0 ? args[0] : System.getProperty("example.onnx.path");
        if (userPath != null && !userPath.isEmpty()) {
            File onnxFile = new File(userPath);
            log.info("=== Running OnnxRuntimeRunner on user model: {} ===", onnxFile.getAbsolutePath());
            try (OnnxRuntimeRunner runner = OnnxRuntimeRunner.builder()
                    .modelUri(onnxFile.getAbsolutePath())
                    .build()) {
                log.info("  Inputs:  {}", runner.getInputs().size());
                log.info("  Outputs: {}", runner.getOutputs().size());
                for (Onnx.ValueInfoProto in : runner.getInputs()) {
                    log.info("    input '{}'", in.getName());
                }
                for (Onnx.ValueInfoProto out : runner.getOutputs()) {
                    log.info("    output '{}'", out.getName());
                }
            }
            return;
        }

        // Self-contained synthetic ONNX model: y = Relu(MatMul(x, W) + b)
        File onnxFile = Files.createTempFile("dl4j-ort-demo-", ".onnx").toFile();
        onnxFile.deleteOnExit();

        INDArray w = Nd4j.randn(DataType.FLOAT, 4, 3).muli(0.5);
        INDArray b = Nd4j.createFromArray(new float[]{0.1f, -0.2f, 0.3f});
        writeSimpleOnnxMlp(onnxFile, w, b);
        log.info("=== 1. Created synthetic ONNX model ({} bytes): {} ===",
                onnxFile.length(), onnxFile.getAbsolutePath());

        INDArray x = Nd4j.randn(DataType.FLOAT, 2, 4);
        Map<String, INDArray> feed = Collections.singletonMap("x", x);

        // 2. Execute natively via OnnxRuntimeRunner
        log.info("=== 2. Executing via OnnxRuntimeRunner ===");
        INDArray ortOut;
        try (OnnxRuntimeRunner runner = OnnxRuntimeRunner.builder()
                .modelUri(onnxFile.getAbsolutePath())
                .build()) {
            Map<String, INDArray> ortOutputs = runner.exec(feed);
            ortOut = ortOutputs.get("y").dup();
            log.info("  ONNX Runtime output 'y' shape={} dtype={}",
                    Arrays.toString(ortOut.shape()), ortOut.dataType());
        }

        // 3. Import the same ONNX file into SameDiff and verify parity
        log.info("=== 3. Importing into SameDiff & verifying parity ===");
        OnnxFrameworkImporter importer = new OnnxFrameworkImporter();
        SameDiff sd = importer.runImport(onnxFile.getAbsolutePath(), Collections.emptyMap(), true, false);
        INDArray sdOut = sd.outputSingle(feed, "y");

        double maxDiff = Transforms.abs(ortOut.sub(sdOut)).maxNumber().doubleValue();
        log.info("  SameDiff output 'y' shape={} dtype={}",
                Arrays.toString(sdOut.shape()), sdOut.dataType());
        log.info("  Max abs diff (ONNX Runtime vs SameDiff): {}", String.format("%.2e", maxDiff));
        if (maxDiff > 1e-5) {
            throw new IllegalStateException("ONNX Runtime vs SameDiff parity mismatch: " + maxDiff);
        }

        w.close();
        b.close();
        x.close();
        ortOut.close();
        log.info("**************** OnnxRuntimeRunner Example finished ********************");
    }

    private static void writeSimpleOnnxMlp(File outFile, INDArray w, INDArray b) throws IOException {
        Onnx.TensorProto wInit = floatTensorProto("W", w);
        Onnx.TensorProto bInit = floatTensorProto("b", b);

        Onnx.ValueInfoProto xInfo = floatValueInfo("x", 2, 4);
        Onnx.ValueInfoProto yInfo = floatValueInfo("y", 2, 3);

        Onnx.NodeProto matmul = Onnx.NodeProto.newBuilder()
                .setOpType("MatMul")
                .addInput("x")
                .addInput("W")
                .addOutput("mm")
                .setName("matmul_0")
                .build();
        Onnx.NodeProto add = Onnx.NodeProto.newBuilder()
                .setOpType("Add")
                .addInput("mm")
                .addInput("b")
                .addOutput("pre_relu")
                .setName("add_0")
                .build();
        Onnx.NodeProto relu = Onnx.NodeProto.newBuilder()
                .setOpType("Relu")
                .addInput("pre_relu")
                .addOutput("y")
                .setName("relu_0")
                .build();

        Onnx.GraphProto graph = Onnx.GraphProto.newBuilder()
                .setName("dl4j_ort_demo")
                .addInput(xInfo)
                .addOutput(yInfo)
                .addInitializer(wInit)
                .addInitializer(bInit)
                .addNode(matmul)
                .addNode(add)
                .addNode(relu)
                .build();

        Onnx.ModelProto model = Onnx.ModelProto.newBuilder()
                .setIrVersion(7)
                .addOpsetImport(Onnx.OperatorSetIdProto.newBuilder().setDomain("").setVersion(13).build())
                .setGraph(graph)
                .build();

        try (FileOutputStream fos = new FileOutputStream(outFile)) {
            model.writeTo(fos);
        }
    }

    private static Onnx.TensorProto floatTensorProto(String name, INDArray arr) {
        Onnx.TensorProto.Builder tb = Onnx.TensorProto.newBuilder()
                .setName(name)
                .setDataType(Onnx.TensorProto.DataType.FLOAT_VALUE);
        for (long dim : arr.shape()) {
            tb.addDims(dim);
        }
        float[] data = arr.dup('c').data().asFloat();
        for (float v : data) {
            tb.addFloatData(v);
        }
        return tb.build();
    }

    private static Onnx.ValueInfoProto floatValueInfo(String name, long... dims) {
        Onnx.TensorShapeProto.Builder shape = Onnx.TensorShapeProto.newBuilder();
        for (long d : dims) {
            shape.addDim(Onnx.TensorShapeProto.Dimension.newBuilder().setDimValue(d).build());
        }
        return Onnx.ValueInfoProto.newBuilder()
                .setName(name)
                .setType(Onnx.TypeProto.newBuilder()
                        .setTensorType(Onnx.TypeProto.Tensor.newBuilder()
                                .setElemType(Onnx.TensorProto.DataType.FLOAT_VALUE)
                                .setShape(shape.build())
                                .build())
                        .build())
                .build();
    }
}
