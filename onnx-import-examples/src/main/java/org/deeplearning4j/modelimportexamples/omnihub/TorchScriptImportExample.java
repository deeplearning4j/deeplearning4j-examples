/* *****************************************************************************
 *
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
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

package org.deeplearning4j.modelimportexamples.omnihub;

import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.torchscript.TorchScriptModelImport;
import org.nd4j.torchscript.architecture.ArchitectureRegistry;
import org.nd4j.torchscript.architecture.VisionArchitecture;
import org.nd4j.torchscript.convert.ConversionOptions;
import org.nd4j.torchscript.convert.OpMappingRegistry;
import org.nd4j.torchscript.format.TorchScriptFormat;
import org.nd4j.torchscript.format.TorchScriptMetadata;
import org.nd4j.torchscript.format.TorchScriptTensorInfo;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * TorchScript &amp; PyTorch Weight Import Example.
 *
 * <p>Demonstrates {@link TorchScriptModelImport} end to end:
 * <ol>
 *   <li>Format validation and detection ({@code isSupportedFile}, {@code detectFormat})</li>
 *   <li>Metadata inspection without loading full weights ({@code inspectModel})</li>
 *   <li>Importing into a runnable {@link SameDiff} computation graph ({@code importModel})</li>
 *   <li>Running forward inference on the imported graph</li>
 *   <li>Converting the model to DL4J's native {@code .sdz} archive ({@code convertToSDZ})</li>
 * </ol>
 *
 * <p>Runs out of the box with a self-contained PyTorch-layout {@code .safetensors}
 * 2-layer MLP (supported directly by {@link TorchScriptModelImport}), or pass your own
 * TorchScript {@code .pt} / {@code .safetensors} file via CLI argument or
 * {@code -Dexample.torchscript.path=/path/to/model.pt}.
 */
public class TorchScriptImportExample {
    private static final Logger log = LoggerFactory.getLogger(TorchScriptImportExample.class);

    public static void main(String[] args) throws Exception {
        String userPath = (args != null && args.length > 0 && args[0] != null && !args[0].isEmpty())
                ? args[0]
                : System.getProperty("example.torchscript.path");

        File modelFile;
        boolean synthetic = false;
        if (userPath != null && !userPath.isEmpty()) {
            modelFile = new File(userPath);
            log.info("Using user-supplied model file: {}", modelFile.getAbsolutePath());
        } else {
            synthetic = true;
            Nd4j.getRandom().setSeed(123);
            modelFile = Files.createTempFile("dl4j-torchscript-demo-", ".safetensors").toFile();
            modelFile.deleteOnExit();

            // PyTorch nn.Linear weights are stored as [outFeatures, inFeatures]
            Map<String, INDArray> pytorchWeights = new LinkedHashMap<>();
            pytorchWeights.put("fc1.weight", Nd4j.randn(DataType.FLOAT, 8, 4).muli(0.25));
            pytorchWeights.put("fc1.bias", Nd4j.zeros(DataType.FLOAT, 8));
            pytorchWeights.put("fc2.weight", Nd4j.randn(DataType.FLOAT, 2, 8).muli(0.25));
            pytorchWeights.put("fc2.bias", Nd4j.zeros(DataType.FLOAT, 2));

            SafeTensorsImportExample.writeFloat32SafeTensors(modelFile, pytorchWeights);
            log.info("Created self-contained PyTorch-layout weights file ({} bytes): {}",
                    modelFile.length(), modelFile.getAbsolutePath());
        }

        // =====================================================================
        // 1. Format detection & validation
        // =====================================================================
        log.info("=== 1. Format Detection ===");
        boolean supported = TorchScriptModelImport.isSupportedFile(modelFile);
        TorchScriptFormat format = TorchScriptModelImport.detectFormat(modelFile);
        log.info("  isSupportedFile: {}, detected format: {}", supported, format);

        // =====================================================================
        // 2. Metadata inspection
        // =====================================================================
        log.info("=== 2. Metadata Inspection ===");
        TorchScriptMetadata metadata = TorchScriptModelImport.inspectModel(modelFile);
        log.info("  Format: {}, detected architecture: {}, tensors: {}, conv layers: {}, linear layers: {}",
                metadata.getFormat(),
                metadata.getArchitecture(),
                metadata.getTensors().size(),
                metadata.getNumConvLayers(),
                metadata.getNumLinearLayers());
        int shown = 0;
        for (TorchScriptTensorInfo info : metadata.getTensors()) {
            if (shown++ < 10) {
                log.info("  Tensor '{}' : dtype={}, shape={}",
                        info.getName(), info.getDataType(), Arrays.toString(info.getShape()));
            }
        }

        // =====================================================================
        // 3. Import to SameDiff
        // =====================================================================
        log.info("=== 3. Importing to SameDiff ===");
        ConversionOptions options = ConversionOptions.forInference();
        SameDiff sd = TorchScriptModelImport.importModel(modelFile, options);
        log.info("  Imported SameDiff graph: {} variables, inputs={}, outputs={}",
                sd.variables().size(), sd.inputs(), sd.outputs());

        // =====================================================================
        // 4. Forward inference (for the self-contained 2-layer MLP)
        // =====================================================================
        if (synthetic && !sd.inputs().isEmpty() && !sd.outputs().isEmpty()) {
            log.info("=== 4. Forward Inference ===");
            String inputName = sd.inputs().get(0);
            String outputName = sd.outputs().get(0);
            INDArray sampleInput = Nd4j.randn(DataType.FLOAT, 3, 4);
            INDArray output = sd.outputSingle(Collections.singletonMap(inputName, sampleInput), outputName);
            log.info("  Input '{}' shape={} -> Output '{}' shape={}",
                    inputName, Arrays.toString(sampleInput.shape()),
                    outputName, Arrays.toString(output.shape()));
            log.info("  Output:\n{}", output);
        }

        // =====================================================================
        // 5. Convert to native SameDiff .sdz archive
        // =====================================================================
        log.info("=== 5. Converting to SDZ Archive ===");
        File sdzFile = Files.createTempFile("dl4j-torchscript-converted-", ".sdz").toFile();
        sdzFile.deleteOnExit();
        TorchScriptModelImport.convertToSDZ(modelFile, sdzFile, options);
        log.info("  Converted to SDZ ({} bytes): {}", sdzFile.length(), sdzFile.getAbsolutePath());

        // =====================================================================
        // 6. Vision ArchitectureRegistry & ATen OpMappingRegistry Inspection
        // =====================================================================
        log.info("=== 6. ArchitectureRegistry & OpMappingRegistry ===");
        for (VisionArchitecture arch : ArchitectureRegistry.getAllArchitectures()) {
            log.info("  Registered vision architecture: {} (priority={}, variants={})",
                    arch.getName(), arch.getPriority(), arch.getSupportedVariants());
        }
        VisionArchitecture detected = ArchitectureRegistry.detectArchitecture(metadata);
        log.info("  Detected architecture for current model: {}", detected.getName());
        log.info("  OpMappingRegistry supports {} ATen/prim operators (conv2d={}, linear={}, layer_norm={}, sdpa={})",
                OpMappingRegistry.getSupportedOps().size(),
                OpMappingRegistry.hasMapping("aten::conv2d"),
                OpMappingRegistry.hasMapping("aten::linear"),
                OpMappingRegistry.hasMapping("aten::layer_norm"),
                OpMappingRegistry.hasMapping("aten::scaled_dot_product_attention"));

        log.info("**************** TorchScript Import Example finished ********************");
    }
}
