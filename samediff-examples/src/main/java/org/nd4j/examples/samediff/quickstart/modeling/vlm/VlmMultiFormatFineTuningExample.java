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

package org.nd4j.examples.samediff.quickstart.modeling.vlm;

import org.apache.commons.compress.archivers.tar.TarArchiveEntry;
import org.apache.commons.compress.archivers.tar.TarArchiveOutputStream;
import org.eclipse.deeplearning4j.vlm.training.VlmDatasetLoader;
import org.eclipse.deeplearning4j.vlm.training.VlmTrainingExample;
import org.eclipse.deeplearning4j.vlm.training.VlmTrainingPipeline;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.config.VlmFineTuneConfig;
import org.nd4j.autodiff.samediff.config.VlmTrainingConfig;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.curation.TokenizedTextDataIterator;
import org.nd4j.linalg.dataset.curation.io.ParquetTableReader;
import org.nd4j.linalg.factory.Nd4j;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import javax.imageio.ImageIO;
import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Base64;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Vision-Language Model (Image/Video-to-Text) Multi-Format Dataset Loading &amp; Frozen Vision-Encoder Training.
 *
 * <p>Demonstrates loading standard VLM datasets via {@link VlmDatasetLoader} and training end-to-end
 * with {@link VlmTrainingPipeline}:
 * <ol>
 *   <li><b>LLaVA JSON</b> (multi-turn {@code conversations} with {@code <image>} reference)</li>
 *   <li><b>OpenAI Vision JSONL</b> (inline {@code data:image/png;base64,...} content parts)</li>
 *   <li><b>HuggingFace-style Parquet</b> (embedded binary PNG column)</li>
 *   <li><b>WebDataset {@code .tar}</b> (paired {@code .png} + {@code .txt} samples)</li>
 *   <li><b>Video-QA JSONL</b> (multi-frame {@code frames: [...]} list populated into {@code additionalImages})</li>
 *   <li><b>End-to-end {@link VlmTrainingPipeline#trainFromFile(File, File)}</b> running a frozen
 *       {@code visionEncoder} over raw {@code [1, 3, H, W]} pixel tensors into a trainable projector +
 *       LLM decoder with exact token-level assistant response masking</li>
 * </ol>
 *
 * <p>Run with:
 * <pre>
 *   cd samediff-examples
 *   mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.modeling.vlm.VlmMultiFormatFineTuningExample"
 * </pre>
 */
public class VlmMultiFormatFineTuningExample {

    private static final Logger log = LoggerFactory.getLogger(VlmMultiFormatFineTuningExample.class);

    public static void main(String[] args) throws Exception {
        Path workDir = Files.createTempDirectory("dl4j-vlm-formats-example");
        int imageSize = 16;

        byte[] redPng = createPngBytes(imageSize, imageSize, Color.RED);
        byte[] bluePng = createPngBytes(imageSize, imageSize, Color.BLUE);
        Files.write(workDir.resolve("red.png"), redPng);
        Files.write(workDir.resolve("blue.png"), bluePng);

        // =====================================================================
        // 1. Load 5 standard Image/Video-to-Text dataset formats
        // =====================================================================
        log.info("=== 1. VlmDatasetLoader across LLaVA, OpenAI Vision, Parquet, WebDataset, Video-QA ===");

        // LLaVA JSON (multi-turn)
        File llavaJson = workDir.resolve("llava.json").toFile();
        Files.writeString(llavaJson.toPath(),
                "[{\"image\":\"red.png\",\"conversations\":["
                        + "{\"from\":\"human\",\"value\":\"<image>\\nWhat color is this image?\"},"
                        + "{\"from\":\"gpt\",\"value\":\"It is red.\"}"
                        + "]}]",
                StandardCharsets.UTF_8);
        List<VlmTrainingExample> llava = VlmDatasetLoader.load(llavaJson, workDir.toFile(), null, imageSize);

        // OpenAI Vision JSONL (inline base64 data URI)
        File openaiVision = workDir.resolve("openai_vision.jsonl").toFile();
        String b64Blue = Base64.getEncoder().encodeToString(bluePng);
        Files.writeString(openaiVision.toPath(),
                "{\"messages\":["
                        + "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Describe the color.\"},"
                        + "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64," + b64Blue + "\"}}]},"
                        + "{\"role\":\"assistant\",\"content\":\"A blue square.\"}"
                        + "]}\n",
                StandardCharsets.UTF_8);
        List<VlmTrainingExample> openai = VlmDatasetLoader.load(openaiVision, workDir.toFile(), null, imageSize);

        // Parquet with embedded PNG bytes
        File vlmParquet = workDir.resolve("vlm.parquet").toFile();
        Map<String, Object> pqRow = new LinkedHashMap<>();
        pqRow.put("image", redPng);
        pqRow.put("question", "Primary color?");
        pqRow.put("answer", "Red");
        ParquetTableReader.writeRows(vlmParquet, Arrays.asList("image", "question", "answer"),
                Collections.singletonList(pqRow));
        List<VlmTrainingExample> parquet = VlmDatasetLoader.load(vlmParquet, imageSize);

        // WebDataset .tar
        File vlmTar = workDir.resolve("vlm.tar").toFile();
        try (TarArchiveOutputStream tos = new TarArchiveOutputStream(new FileOutputStream(vlmTar))) {
            addTarEntry(tos, "sample_0001.png", bluePng);
            addTarEntry(tos, "sample_0001.txt", "Blue geometric tile".getBytes(StandardCharsets.UTF_8));
            tos.finish();
        }
        List<VlmTrainingExample> webdataset = VlmDatasetLoader.load(vlmTar, imageSize);

        // Video-QA multi-frame JSONL
        File videoJsonl = workDir.resolve("video_qa.jsonl").toFile();
        Files.writeString(videoJsonl.toPath(),
                "{\"frames\":[\"red.png\",\"blue.png\"],\"question\":\"What transition happened?\",\"answer\":\"Red shifted to blue.\"}\n",
                StandardCharsets.UTF_8);
        List<VlmTrainingExample> video = VlmDatasetLoader.load(videoJsonl, workDir.toFile(), null, imageSize);

        log.info("Loaded VLM formats: LLaVA={} (img={}), OpenAI={} (resp='{}'), Parquet={}, WebDataset={}, Video-QA={} (extraFrames={})",
                llava.size(), Arrays.toString(llava.get(0).getImageFeatures().shape()),
                openai.size(), openai.get(0).getResponse(),
                parquet.size(), webdataset.size(),
                video.size(), video.get(0).getAdditionalImages().size());

        // =====================================================================
        // 2. End-to-End VlmTrainingPipeline with Frozen Vision Encoder + Tokenizer
        // =====================================================================
        log.info("=== 2. VlmTrainingPipeline.trainFromFile(llava.json) with Frozen Vision Encoder ===");

        int vocabSize = 64;
        int hiddenDim = 8;
        int numPatches = 4;

        // Frozen vision encoder: [B, 3, 16, 16] -> [B, 4, 8]
        Nd4j.getRandom().setSeed(77L);
        SameDiff visionEncoder = SameDiff.create();
        SDVariable pixels = visionEncoder.placeHolder("pixel_values", DataType.FLOAT, -1, 3, imageSize, imageSize);
        SDVariable encW = visionEncoder.var("vision_encoder.proj",
                Nd4j.randn(DataType.FLOAT, 3 * imageSize * imageSize, numPatches * hiddenDim).muli(0.02));
        visionEncoder.mmul(pixels.reshape(-1, 3 * imageSize * imageSize), encW)
                .reshape(-1, numPatches, hiddenDim).rename("vision_out");
        INDArray encBefore = encW.getArr().dup();

        // Trainable projector + tiny LLM decoder
        SameDiff decoder = SameDiff.create();
        SDVariable imgFeat = decoder.placeHolder("image_features", DataType.FLOAT, -1, numPatches, hiddenDim);
        SDVariable decIn = decoder.placeHolder("input_ids", DataType.INT64, -1, -1);
        SDVariable decLabels = decoder.placeHolder("labels", DataType.INT64, -1, -1);
        SDVariable decMask = decoder.placeHolder("loss_mask", DataType.FLOAT, -1, -1);

        SDVariable decEmb = decoder.var("embed_tokens", Nd4j.randn(DataType.FLOAT, vocabSize, hiddenDim).muli(0.1));
        SDVariable projW = decoder.var("projector.weight", Nd4j.randn(DataType.FLOAT, hiddenDim, hiddenDim).muli(0.1));
        SDVariable lmW = decoder.var("lm_head.weight", Nd4j.randn(DataType.FLOAT, hiddenDim, vocabSize).muli(0.1));

        SDVariable visPool = decoder.expandDims(decoder.mmul(imgFeat.mean(1), projW), 1);
        SDVariable txtH = decoder.gather(decEmb, decIn, 0).add(visPool);
        SDVariable logits = decoder.mmul("logits", txtH, lmW);
        SDVariable oh = decoder.oneHot(decLabels, vocabSize).castTo(DataType.FLOAT);
        decoder.math.square(logits.sub(oh)).mean(-1).mul(decMask).sum().div(decMask.sum().add(1e-6)).rename("loss");
        INDArray projBefore = projW.getArr().dup();

        VlmTrainingPipeline pipeline = VlmTrainingPipeline.create(
                        visionEncoder,
                        decoder,
                        VlmFineTuneConfig.builder()
                                .freezeVisionEncoder(true)
                                .trainProjector(true)
                                .build(),
                        VlmTrainingConfig.builder()
                                .learningRate(1e-2)
                                .numEpochs(3)
                                .maxSeqLength(64)
                                .gradientAccumulationSteps(1)
                                .imageSize(imageSize)
                                .patchSize(8)
                                .computeDataType(DataType.FLOAT)
                                .build())
                .withTokenizer(byteTokenizer(vocabSize));

        pipeline.trainFromFile(llavaJson, workDir.toFile());

        double encDelta = encW.getArr().sub(encBefore).norm2Number().doubleValue();
        double projDelta = projW.getArr().sub(projBefore).norm2Number().doubleValue();
        log.info("VLM training complete! frozen vision_encoder delta={}, trainable projector delta={}",
                String.format("%.6f", encDelta), String.format("%.6f", projDelta));
    }

    private static byte[] createPngBytes(int width, int height, Color color) throws IOException {
        BufferedImage img = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = img.createGraphics();
        g.setColor(color);
        g.fillRect(0, 0, width, height);
        g.setColor(Color.WHITE);
        g.fillRect(2, 2, width / 2, height / 2);
        g.dispose();
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        ImageIO.write(img, "png", baos);
        return baos.toByteArray();
    }

    private static void addTarEntry(TarArchiveOutputStream tos, String name, byte[] data) throws IOException {
        TarArchiveEntry entry = new TarArchiveEntry(name);
        entry.setSize(data.length);
        tos.putArchiveEntry(entry);
        tos.write(data);
        tos.closeArchiveEntry();
    }

    private static TokenizedTextDataIterator.TokenizerFunction byteTokenizer(int vocabSize) {
        return text -> {
            if (text == null || text.isEmpty()) {
                return new int[0];
            }
            byte[] utf8 = text.getBytes(StandardCharsets.UTF_8);
            int[] ids = new int[utf8.length];
            int mod = Math.max(4, vocabSize - 3);
            for (int i = 0; i < utf8.length; i++) {
                ids[i] = 3 + (Byte.toUnsignedInt(utf8[i]) % mod);
            }
            return ids;
        };
    }
}
