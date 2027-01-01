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

package org.deeplearning4j.modelimportexamples.tf.quickstart;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.tensorflowlite.runner.TensorFlowLiteRunner;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.Base64;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * TensorFlow Lite Native Execution Example ({@link TensorFlowLiteRunner}).
 *
 * <p>Demonstrates loading a {@code .tflite} FlatBuffer model with {@code nd4j-tensorflow-lite}
 * and executing inference directly on ND4J {@link INDArray} tensors.</p>
 *
 * <p>Runs self-contained using a minimal 416-byte TFLite {@code Add} graph
 * ({@code output = input + input + input} on shape {@code [1, 8, 8, 3]}), or pass your own
 * {@code .tflite} model via CLI argument or {@code -Dexample.tflite.path=/path/to/model.tflite}.</p>
 */
public class TensorFlowLiteRunnerExample {
    private static final Logger log = LoggerFactory.getLogger(TensorFlowLiteRunnerExample.class);

    // Minimal Apache-2.0 TFLite FlatBuffer computing output = (input + input) + input for [1, 8, 8, 3] FLOAT32
    private static final String ADD_TFLITE_BASE64 =
            "GAAAAFRGTDMAAA4AFAAEAAgADAAAABAADgAAAAMAAABwAQAAJAAAAAQAAAABAAAADAAAAAAABgAI"
            + "AAQABgAAAAQAAAAAAAAAAQAAABAAAAAMABQABAAIAAwAEAAMAAAAlAAAAIgAAAB8AAAABAAAAAIA"
            + "AABEAAAABAAAANL///8AAAALGAAAAAwAAAAEAAAA+P7//wEAAAACAAAAAgAAAAAAAAABAAAAAAAO"
            + "ABQAAAAIAAwABwAQAA4AAAAAAAALGAAAAAwAAAAEAAAANP///wEAAAAAAAAAAgAAAAEAAAABAAAA"
            + "AQAAAAIAAAABAAAAAQAAAAMAAABwAAAANAAAAAQAAACo////FAAAAAQAAAAGAAAAb3V0cHV0AAAE"
            + "AAAAAQAAAAgAAAAIAAAAAwAAANT///8UAAAABAAAAAUAAABpbnB1dAAAAAQAAAABAAAACAAAAAgA"
            + "AAADAAAADAAMAAQAAAAAAAgADAAAABAAAAAEAAAAAwAAAGFkZAAEAAAAAQAAAAgAAAAIAAAAAwAA"
            + "AAEAAAAIAAAABAAEAAQAAAA=";

    public static void main(String[] args) throws Exception {
        String userPath = args.length > 0 ? args[0] : System.getProperty("example.tflite.path");
        File modelFile;
        boolean synthetic = (userPath == null || userPath.isEmpty());

        if (synthetic) {
            modelFile = Files.createTempFile("dl4j-tflite-add-", ".tflite").toFile();
            modelFile.deleteOnExit();
            byte[] flatbuffer = Base64.getDecoder().decode(ADD_TFLITE_BASE64);
            Files.write(modelFile.toPath(), flatbuffer);
            log.info("=== 1. Materialized self-contained TFLite model ({} bytes) ===", flatbuffer.length);
        } else {
            modelFile = new File(userPath);
            log.info("=== 1. Loading user TFLite model: {} ===", modelFile.getAbsolutePath());
        }

        log.info("=== 2. Running TensorFlowLiteRunner ===");
        try (TensorFlowLiteRunner runner = TensorFlowLiteRunner.builder()
                .modelUri(modelFile.getAbsolutePath())
                .build()) {
            if (synthetic) {
                INDArray input = Nd4j.createFromArray(1.0f, 2.0f, 3.0f)
                        .reshape(1, 1, 1, 3)
                        .broadcast(1, 8, 8, 3)
                        .dup();
                Map<String, INDArray> inputs = new LinkedHashMap<>();
                inputs.put("input", input);

                Map<String, INDArray> outputs = runner.exec(inputs);
                INDArray output = outputs.get("output");
                log.info("  Input shape={} -> Output shape={} dtype={}",
                        Arrays.toString(input.shape()),
                        Arrays.toString(output.shape()),
                        output.dataType());
                log.info("  First pixel [1,2,3] -> [{}, {}, {}] (expected [3.0, 6.0, 9.0])",
                        output.getDouble(0), output.getDouble(1), output.getDouble(2));

                if (Math.abs(output.getDouble(0) - 3.0) > 1e-4
                        || Math.abs(output.getDouble(1) - 6.0) > 1e-4
                        || Math.abs(output.getDouble(2) - 9.0) > 1e-4) {
                    throw new IllegalStateException("Unexpected TFLite output values");
                }
                input.close();
            } else {
                log.info("  TFLite interpreter initialized successfully for {}", modelFile.getName());
            }
        }

        log.info("**************** TensorFlowLiteRunner Example finished ********************");
    }
}
