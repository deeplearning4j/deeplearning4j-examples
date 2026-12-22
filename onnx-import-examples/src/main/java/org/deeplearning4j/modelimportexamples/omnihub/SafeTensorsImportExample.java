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

import org.eclipse.deeplearning4j.pipeline.AutoModel;
import org.eclipse.deeplearning4j.pipeline.ModelManifest;
import org.eclipse.deeplearning4j.safetensors.ModelOptNvfp4Quantizer;
import org.eclipse.deeplearning4j.safetensors.SafeTensorsHeader;
import org.eclipse.deeplearning4j.safetensors.SafeTensorsPipelineLoader;
import org.eclipse.deeplearning4j.safetensors.SafeTensorsReader;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitecture;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitectureRegistry;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * SafeTensors Model Import Example.
 *
 * <p>SafeTensors is HuggingFace's safe, zero-copy tensor serialization format.
 * This example demonstrates the full SafeTensors inspection, reading, and
 * weight-loading workflow out of the box using a self-contained synthetic
 * {@code .safetensors} file, and also supports inspecting/loading a user-supplied
 * {@code .safetensors} file or HuggingFace model directory.
 *
 * <p>Usage:
 * <pre>
 *   # Self-contained demo (writes a temporary .safetensors file, reads it back,
 *   # loads weights into a SameDiff MLP, and runs inference)
 *   mvn exec:java -Dexec.mainClass=org.deeplearning4j.modelimportexamples.omnihub.SafeTensorsImportExample
 *
 *   # Inspect/load an existing .safetensors file or HuggingFace model directory
 *   mvn exec:java -Dexec.mainClass=org.deeplearning4j.modelimportexamples.omnihub.SafeTensorsImportExample \
 *       -Dexec.args="/path/to/model.safetensors-or-hf-dir"
 * </pre>
 */
public class SafeTensorsImportExample {
    private static final Logger log = LoggerFactory.getLogger(SafeTensorsImportExample.class);

    public static void main(String[] args) throws Exception {
        String userPath = (args != null && args.length > 0 && args[0] != null && !args[0].isEmpty())
                ? args[0]
                : System.getProperty("example.safetensors.path");

        if (userPath != null && !userPath.isEmpty()) {
            File target = new File(userPath);
            if (target.isDirectory()) {
                inspectAndLoadDirectory(target);
            } else {
                inspectAndReadFile(target);
            }
            log.info("**************** SafeTensors Import Example finished ********************");
            return;
        }

        // Self-contained end-to-end demo
        Nd4j.getRandom().setSeed(42);
        File tempFile = Files.createTempFile("dl4j-safetensors-demo-", ".safetensors").toFile();
        tempFile.deleteOnExit();

        Map<String, INDArray> originalWeights = new LinkedHashMap<>();
        originalWeights.put("fc1.weight", Nd4j.randn(DataType.FLOAT, 4, 6).muli(0.25));
        originalWeights.put("fc1.bias", Nd4j.linspace(DataType.FLOAT, -0.1, 0.1, 6));
        originalWeights.put("fc2.weight", Nd4j.randn(DataType.FLOAT, 6, 2).muli(0.25));
        originalWeights.put("fc2.bias", Nd4j.create(new float[]{0.05f, -0.05f}));

        writeFloat32SafeTensors(tempFile, originalWeights);
        log.info("Wrote temporary SafeTensors file ({} bytes): {}", tempFile.length(), tempFile.getAbsolutePath());

        // =====================================================================
        // 1. Header-only inspection via SafeTensorsPipelineLoader.inspectFile()
        // =====================================================================
        log.info("=== 1. Header inspection (no tensor data loaded) ===");
        SafeTensorsHeader header = SafeTensorsPipelineLoader.inspectFile(tempFile);
        log.info("  Tensor count: {}, data offset: {} bytes", header.getTensorCount(), header.getDataOffset());
        for (String name : header.getTensorNames()) {
            SafeTensorsHeader.TensorInfo info = header.getTensorInfo(name);
            log.info("  {} : dtype={}, shape={}, bytes={}",
                    name, info.getDtype(), Arrays.toString(info.getShape()), info.getDataLength());
        }

        // =====================================================================
        // 2. Selective tensor reading via SafeTensorsReader
        // =====================================================================
        log.info("=== 2. Selective tensor read via SafeTensorsReader ===");
        try (SafeTensorsReader reader = SafeTensorsReader.open(tempFile)) {
            INDArray fc1Weight = reader.readTensor("fc1.weight");
            double maxErr = Transforms.abs(fc1Weight.sub(originalWeights.get("fc1.weight"))).maxNumber().doubleValue();
            log.info("  Read fc1.weight shape={} dtype={} (max round-trip diff={})",
                    Arrays.toString(fc1Weight.shape()), fc1Weight.dataType(), String.format("%.2e", maxErr));
        }

        // =====================================================================
        // 3. Bulk load via SafeTensorsPipelineLoader.loadWeights() into SameDiff
        // =====================================================================
        log.info("=== 3. Loading SafeTensors weights into a SameDiff graph ===");
        Map<String, INDArray> loadedWeights = SafeTensorsPipelineLoader.loadWeights(tempFile);

        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, -1, 4);
        SDVariable w1 = sd.var("fc1.weight", Nd4j.zeros(DataType.FLOAT, 4, 6));
        SDVariable b1 = sd.var("fc1.bias", Nd4j.zeros(DataType.FLOAT, 6));
        SDVariable w2 = sd.var("fc2.weight", Nd4j.zeros(DataType.FLOAT, 6, 2));
        SDVariable b2 = sd.var("fc2.bias", Nd4j.zeros(DataType.FLOAT, 2));

        SDVariable hidden = sd.nn.relu(sd.nn.linear("fc1", input, w1, b1), 0.0);
        SDVariable logits = sd.nn.linear("fc2", hidden, w2, b2);
        sd.setOutputs(logits.name());

        int assigned = 0;
        for (Map.Entry<String, INDArray> entry : loadedWeights.entrySet()) {
            if (sd.hasVariable(entry.getKey())) {
                sd.getVariable(entry.getKey()).setArray(entry.getValue());
                assigned++;
            }
        }
        log.info("  Assigned {}/{} SafeTensors weights into SameDiff graph", assigned, loadedWeights.size());

        // =====================================================================
        // 4. Forward inference and parity verification
        // =====================================================================
        log.info("=== 4. Forward inference verification ===");
        INDArray sampleInput = Nd4j.randn(DataType.FLOAT, 2, 4);
        INDArray sdOut = sd.outputSingle(Collections.singletonMap("input", sampleInput), logits.name());

        INDArray refHidden = sampleInput.mmul(originalWeights.get("fc1.weight"))
                .addiRowVector(originalWeights.get("fc1.bias"));
        INDArray refRelu = Transforms.relu(refHidden);
        INDArray refOut = refRelu.mmul(originalWeights.get("fc2.weight"))
                .addiRowVector(originalWeights.get("fc2.bias"));

        double diff = Transforms.abs(sdOut.sub(refOut)).maxNumber().doubleValue();
        log.info("  SameDiff output shape: {}, max abs diff vs reference: {}",
                Arrays.toString(sdOut.shape()), String.format("%.2e", diff));
        log.info("  Output values:\n{}", sdOut);

        // =====================================================================
        // 5. SafeTensorsArchitectureRegistry (LLM / VLM Architecture Auto-Detection)
        // =====================================================================
        log.info("=== 5. SafeTensorsArchitectureRegistry ===");
        log.info("  Registered architecture keys ({}): {}",
                SafeTensorsArchitectureRegistry.getRegisteredNames().size(),
                SafeTensorsArchitectureRegistry.getRegisteredNames());

        Map<String, Object> qwen4Config = new LinkedHashMap<>();
        qwen4Config.put("architectures", Collections.singletonList("Qwen4ForCausalLM"));
        qwen4Config.put("model_type", "qwen4");
        SafeTensorsArchitecture detectedQwen4 = SafeTensorsArchitectureRegistry.detect(qwen4Config);

        Map<String, Object> vlmConfig = new LinkedHashMap<>();
        vlmConfig.put("architectures", Collections.singletonList("Idefics3ForConditionalGeneration"));
        vlmConfig.put("model_type", "idefics3");
        SafeTensorsArchitecture detectedVlm = SafeTensorsArchitectureRegistry.detect(vlmConfig);

        log.info("  Auto-detected Qwen4 builder: {}", detectedQwen4 != null ? detectedQwen4.getName() : "none");
        log.info("  Auto-detected SmolVLM2 builder: {}", detectedVlm != null ? detectedVlm.getName() : "none");

        // =====================================================================
        // 6. ModelOpt NVFP4 (W4A16) Weight Quantization
        // =====================================================================
        log.info("=== 6. ModelOptNvfp4Quantizer (W4A16_NVFP4) ===");
        INDArray denseProj = Nd4j.randn(DataType.FLOAT, 32, 64);
        ModelOptNvfp4Quantizer.Quantized nvfp4 = ModelOptNvfp4Quantizer.quantize(denseProj);
        long fp32Bytes = denseProj.length() * 4L;
        long nvfp4Bytes = nvfp4.packed.length() + nvfp4.blockScales.length() + 4L;
        log.info("  Quantized FLOAT {} ({} bytes) -> packed={} ({}), blockScales={} ({}), globalScale={} ({} bytes, {}x smaller)",
                Arrays.toString(denseProj.shape()), fp32Bytes,
                Arrays.toString(nvfp4.packed.shape()), nvfp4.packed.dataType(),
                Arrays.toString(nvfp4.blockScales.shape()), nvfp4.blockScales.dataType(),
                String.format("%.4e", nvfp4.globalScale.getFloat(0)),
                nvfp4Bytes, String.format("%.2f", (double) fp32Bytes / nvfp4Bytes));
        denseProj.close();
        nvfp4.packed.close();
        nvfp4.blockScales.close();
        nvfp4.globalScale.close();

        log.info("**************** SafeTensors Import Example finished ********************");
    }

    private static void inspectAndLoadDirectory(File modelDir) throws IOException {
        log.info("=== Inspecting HuggingFace model directory: {} ===", modelDir.getAbsolutePath());
        ModelManifest manifest = ModelManifest.fromDirectory(modelDir);
        log.info("  Detected format={}, type={}", manifest.getFormat(), manifest.getType());
        SameDiff model = AutoModel.fromPretrained(modelDir);
        log.info("  Loaded SameDiff model with {} variables and outputs {}",
                model.variables().size(), model.outputs());
    }

    private static void inspectAndReadFile(File file) throws IOException {
        log.info("=== Inspecting SafeTensors file: {} ===", file.getAbsolutePath());
        SafeTensorsHeader header = SafeTensorsPipelineLoader.inspectFile(file);
        log.info("  Tensor count: {}, data offset: {} bytes", header.getTensorCount(), header.getDataOffset());
        int shown = 0;
        for (String name : header.getTensorNames()) {
            if (shown++ < 15) {
                SafeTensorsHeader.TensorInfo info = header.getTensorInfo(name);
                log.info("  {} : dtype={}, shape={}", name, info.getDtype(), Arrays.toString(info.getShape()));
            }
        }
        try (SafeTensorsReader reader = SafeTensorsReader.open(file)) {
            String first = header.getTensorNames().iterator().next();
            INDArray tensor = reader.readTensor(first);
            log.info("  Sample read '{}': shape={}, dtype={}", first, Arrays.toString(tensor.shape()), tensor.dataType());
        }
    }

    /**
     * Write a spec-compliant SafeTensors binary containing FLOAT32 tensors:
     * [8-byte little-endian header length][UTF-8 JSON header][contiguous little-endian float32 data].
     */
    static void writeFloat32SafeTensors(File outputFile, Map<String, INDArray> tensors) throws IOException {
        StringBuilder json = new StringBuilder();
        json.append('{');
        long offset = 0;
        boolean first = true;
        for (Map.Entry<String, INDArray> entry : tensors.entrySet()) {
            INDArray arr = entry.getValue().castTo(DataType.FLOAT);
            long byteLen = arr.length() * 4L;
            if (!first) {
                json.append(',');
            }
            first = false;
            json.append('"').append(entry.getKey()).append("\":{")
                    .append("\"dtype\":\"F32\",")
                    .append("\"shape\":").append(Arrays.toString(arr.shape())).append(',')
                    .append("\"data_offsets\":[").append(offset).append(',').append(offset + byteLen).append("]}");
            offset += byteLen;
        }
        json.append('}');

        byte[] headerBytes = json.toString().getBytes(StandardCharsets.UTF_8);
        ByteBuffer lenBuf = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
        lenBuf.putLong(headerBytes.length);

        try (FileOutputStream fos = new FileOutputStream(outputFile)) {
            fos.write(lenBuf.array());
            fos.write(headerBytes);
            for (INDArray arr : tensors.values()) {
                float[] data = arr.castTo(DataType.FLOAT).ravel('c').toFloatVector();
                ByteBuffer dataBuf = ByteBuffer.allocate(data.length * 4).order(ByteOrder.LITTLE_ENDIAN);
                for (float v : data) {
                    dataBuf.putFloat(v);
                }
                fos.write(dataBuf.array());
            }
        }
    }
}
