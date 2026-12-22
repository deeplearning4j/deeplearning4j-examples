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

import org.eclipse.deeplearning4j.llm.eval.benchmark.BenchmarkTask;
import org.eclipse.deeplearning4j.vlm.eval.benchmark.ChartQABenchmark;
import org.eclipse.deeplearning4j.vlm.eval.benchmark.DocVQABenchmark;
import org.eclipse.deeplearning4j.vlm.eval.benchmark.PopeBenchmark;
import org.eclipse.deeplearning4j.vlm.eval.benchmark.TextVQABenchmark;
import org.eclipse.deeplearning4j.vlm.eval.metrics.AnlsMetric;
import org.eclipse.deeplearning4j.vlm.eval.metrics.RelaxedAccuracyMetric;
import org.eclipse.deeplearning4j.vlm.eval.metrics.VqaAccuracyMetric;
import org.eclipse.deeplearning4j.vlm.preprocessing.ImageTiler;
import org.eclipse.deeplearning4j.vlm.training.VlmTrainingExample;
import org.eclipse.deeplearning4j.vlm.training.VlmTrainingPipeline;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.config.VlmFineTuneConfig;
import org.nd4j.autodiff.samediff.config.VlmTrainingConfig;
import org.nd4j.autodiff.samediff.peft.PeftModel;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Vision-Language Model (VLM) Fine-Tuning, Image Tiling &amp; Evaluation Benchmarks.
 *
 * <p>Demonstrates DL4J's multimodal VLM training and evaluation APIs out of the box:
 * <ol>
 *   <li>{@link ImageTiler} — high-resolution document/image tiling and pixel attention masks</li>
 *   <li>{@link VlmFineTuneConfig} &amp; {@link VlmTrainingConfig} — LoRA-only, projector-only,
 *       and full fine-tuning presets</li>
 *   <li>{@link VlmTrainingPipeline} — freezing the vision encoder, attaching decoder LoRA
 *       adapters, and merging via {@code mergeAndExport()}</li>
 *   <li>VLM evaluation metrics &amp; benchmarks — {@link AnlsMetric} (DocVQA),
 *       {@link RelaxedAccuracyMetric} (ChartQA), {@link VqaAccuracyMetric} (TextVQA),
 *       and {@link PopeBenchmark}</li>
 * </ol>
 */
public class VlmTrainingAndEvalExample {

    public static void main(String[] args) {
        Nd4j.getRandom().setSeed(42);

        // ============================================================
        // 1. High-Resolution Image Tiling for VLMs
        // ============================================================
        System.out.println("=== 1. ImageTiler (High-Resolution Document Tiling) ===");
        BufferedImage docImage = new BufferedImage(1024, 768, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = docImage.createGraphics();
        g.setColor(Color.WHITE);
        g.fillRect(0, 0, 1024, 768);
        g.setColor(Color.DARK_GRAY);
        g.fillRect(60, 80, 900, 120);
        g.dispose();

        ImageTiler.SplitImageResult tiles = ImageTiler.splitImageForVLM(docImage, 384, 6);
        ImageTiler.ContentRegion firstRegion = tiles.contentRegions.get(0);
        INDArray pixelMask = ImageTiler.createPixelAttentionMask(
                firstRegion.width, firstRegion.height, 384);
        System.out.println("  Input image: 1024x768 -> grid=" + tiles.numRows + "x" + tiles.numCols
                + ", tiles=" + tiles.getTileCount() + ", totalFrames(with global)=" + tiles.getTotalFrames());
        System.out.println("  Pixel attention mask shape: " + Arrays.toString(pixelMask.shape()));

        // ============================================================
        // 2. VLM Training Examples & Configurations
        // ============================================================
        System.out.println("\n=== 2. VlmTrainingExample & Config Presets ===");
        VlmTrainingExample example = VlmTrainingExample.builder()
                .imageFeatures(Nd4j.randn(DataType.FLOAT, 3, 224, 224))
                .systemMessage("You are a document understanding assistant.")
                .prompt("Extract the invoice total from this page.")
                .response("The invoice total is $1,240.00.")
                .build();
        System.out.println("  Example image shape: " + Arrays.toString(example.getImageFeatures().shape()));
        System.out.println("  Prompt:              " + example.getPrompt());
        System.out.println("  Response:            " + example.getResponse());

        VlmFineTuneConfig loraVlmConfig = VlmFineTuneConfig.loraOnly();
        VlmTrainingConfig loraTrainConfig = VlmTrainingConfig.loraTraining();
        loraVlmConfig.validate();
        loraTrainConfig.validate();
        System.out.println("  LoRA VLM config: freezeVisionEncoder=" + loraVlmConfig.isFreezeVisionEncoder()
                + ", trainProjector=" + loraVlmConfig.isTrainProjector()
                + ", lr=" + loraTrainConfig.getLearningRate());

        // ============================================================
        // 3. VlmTrainingPipeline — Vision Freeze + Decoder LoRA + Merge
        // ============================================================
        System.out.println("\n=== 3. VlmTrainingPipeline (Freeze Encoder + LoRA + Merge) ===");
        SameDiff visionEncoder = buildMinimalVisionEncoder();
        SameDiff decoder = buildMinimalDecoder();

        long encoderVarsBefore = countVariablesOfType(visionEncoder, VariableType.VARIABLE);
        VlmTrainingPipeline pipeline = VlmTrainingPipeline.create(
                visionEncoder, decoder, loraVlmConfig, loraTrainConfig);

        long encoderVarsAfter = countVariablesOfType(visionEncoder, VariableType.VARIABLE);
        long encoderConstsAfter = countVariablesOfType(visionEncoder, VariableType.CONSTANT);
        PeftModel peft = pipeline.getPeftModel();

        System.out.println("  Vision encoder variables before freeze: " + encoderVarsBefore
                + " -> after freeze: VARIABLE=" + encoderVarsAfter + ", CONSTANT=" + encoderConstsAfter);
        System.out.println("  Decoder PEFT attached: " + (peft != null)
                + ", trainable=" + peft.getTrainableParameterCount()
                + "/" + peft.getTotalParameterCount()
                + " (" + String.format("%.2f%%", peft.getTrainablePercentage()) + ")");

        SameDiff mergedDecoder = pipeline.mergeAndExport();
        System.out.println("  Merged standalone decoder variables: " + mergedDecoder.variableNames().size());

        // ============================================================
        // 4. VLM Evaluation Metrics & Standard Benchmarks
        // ============================================================
        System.out.println("\n=== 4. VLM Evaluation Benchmarks & Metrics ===");
        List<BenchmarkTask> vlmBenchmarks = Arrays.asList(
                new DocVQABenchmark(),
                new ChartQABenchmark(),
                new TextVQABenchmark(),
                new PopeBenchmark());
        for (BenchmarkTask task : vlmBenchmarks) {
            System.out.println("  Benchmark: " + task.name()
                    + " | primaryMetric=" + task.primaryMetric().name()
                    + " | maxNewTokens=" + task.defaultMaxNewTokens());
        }

        AnlsMetric anls = new AnlsMetric();
        RelaxedAccuracyMetric chartAcc = new RelaxedAccuracyMetric(0.05);
        VqaAccuracyMetric vqaAcc = new VqaAccuracyMetric();

        double anlsExact = anls.score("Invoice #4821", Collections.singletonList("Invoice #4821"));
        double anlsTypo = anls.score("Invoice #4822", Collections.singletonList("Invoice #4821"));
        double chartWithin5Pct = chartAcc.score("42.8", Collections.singletonList("42.0"));
        double chartOutside5Pct = chartAcc.score("50.0", Collections.singletonList("42.0"));
        double vqaScore = vqaAcc.score("golden retriever",
                Arrays.asList("golden retriever", "golden retriever", "golden retriever", "dog"));

        System.out.println("  ANLS (exact):          " + String.format("%.4f", anlsExact));
        System.out.println("  ANLS (1-char typo):    " + String.format("%.4f", anlsTypo));
        System.out.println("  ChartQA (+/-5% tol):   within=" + chartWithin5Pct + ", outside=" + chartOutside5Pct);
        System.out.println("  VQA consensus score:   " + String.format("%.4f", vqaScore));

        System.out.println("\nVLM Training & Evaluation example completed successfully.");
    }

    private static SameDiff buildMinimalVisionEncoder() {
        SameDiff sd = SameDiff.create();
        SDVariable pixels = sd.placeHolder("pixel_values", DataType.FLOAT, -1, 16);
        SDVariable w = sd.var("vision_encoder/patch_proj", Nd4j.randn(DataType.FLOAT, 16, 32).muli(0.05));
        sd.mmul("image_features", pixels, w);
        return sd;
    }

    private static SameDiff buildMinimalDecoder() {
        SameDiff sd = SameDiff.create();
        sd.placeHolder("input_ids", DataType.INT64, -1, -1);
        sd.var("llm/q_proj", Nd4j.randn(DataType.FLOAT, 32, 32).muli(0.05));
        sd.var("llm/v_proj", Nd4j.randn(DataType.FLOAT, 32, 32).muli(0.05));
        sd.var("llm/embed", Nd4j.randn(DataType.FLOAT, 100, 32).muli(0.05));
        return sd;
    }

    private static long countVariablesOfType(SameDiff sd, VariableType type) {
        return sd.variables().stream()
                .filter(v -> v.getVariableType() == type)
                .count();
    }
}
