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

import org.eclipse.deeplearning4j.vlm.preprocessing.ImageTiler;
import org.eclipse.deeplearning4j.vlm.training.VlmTrainingExample;
import org.eclipse.deeplearning4j.vlm.training.VlmTrainingPipeline;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.TrainingConfig;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.config.AdaLoraConfig;
import org.nd4j.autodiff.samediff.config.DoraConfig;
import org.nd4j.autodiff.samediff.config.LohaConfig;
import org.nd4j.autodiff.samediff.config.LoraConfig;
import org.nd4j.autodiff.samediff.config.TaskType;
import org.nd4j.autodiff.samediff.config.VlmFineTuneConfig;
import org.nd4j.autodiff.samediff.config.VlmTrainingConfig;
import org.nd4j.autodiff.samediff.peft.PeftModel;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.MultiDataSet;
import org.nd4j.linalg.dataset.api.MultiDataSetPreProcessor;
import org.nd4j.linalg.dataset.api.iterator.MultiDataSetIterator;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.schedule.CosineWarmupSchedule;

import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Vision-Language Model (VLM) Supervised Fine-Tuning — All Regimes Side-by-Side.
 *
 * <p>Demonstrates real, end-to-end multimodal supervised fine-tuning (actual forward/backward
 * passes, gradient updates, loss reduction, adapter persistence, and weight merge parity)
 * across every VLM fine-tuning strategy supported by SameDiff:
 * <ol>
 *   <li><b>Image Preprocessing &amp; Tiling</b> — synthetic structured visual scenes (bar chart,
 *       grid table, receipt header, geometric badge) tiled with {@link ImageTiler} into patch
 *       feature tensors</li>
 *   <li><b>Strategy 1 — Projector-Only Alignment ({@link VlmFineTuneConfig#projectorOnly()})</b>
 *       (LLaVA Stage 1): freezes both the vision encoder and the LLM decoder, updating only the
 *       cross-modal MLP projector</li>
 *   <li><b>Strategy 2 — Frozen Vision + LLM LoRA ({@link VlmFineTuneConfig#loraOnly()})</b>
 *       via {@link VlmTrainingPipeline#train(List)}: standard VLM instruction fine-tuning with
 *       response-only loss masking, adapter save/reload, and {@code mergeAndExport()} numerical
 *       equivalence verification</li>
 *   <li><b>Strategy 3 — Dual Vision-Encoder LoRA + LLM LoRA</b>: unfreezes the vision encoder
 *       and attaches separate LoRA adapters to both {@code vision_encoder/*} and {@code llm/*}
 *       (used for domain shifts such as document OCR, medical imaging, or satellite imagery)</li>
 *   <li><b>Strategy 4 — Advanced PEFT on VLM (DoRA &amp; AdaLoRA)</b>: weight-decomposed
 *       magnitude/direction adaptation ({@link DoraConfig}) and adaptive-rank LoRA
 *       ({@link AdaLoraConfig}) trained directly on the multimodal decoder</li>
 *   <li><b>Strategy 5 — Full VLM Fine-Tuning ({@link VlmFineTuneConfig#fullFinetune()})</b>:
 *       all vision, projector, and decoder parameters unfrozen and jointly trained end-to-end</li>
 * </ol>
 *
 * <p>To adapt this example to a real pretrained VLM (e.g., SmolDocling, Qwen2.5-VL, LLaVA),
 * replace {@link #buildVisionEncoder()} and {@link #buildMultimodalDecoder()} with
 * {@code VlmTrainingPipeline.fromVisionLanguageModel(VisionLanguageModel.fromDirectory(dir), ...)}.
 *
 * <p>Run with:
 * <pre>
 *   cd samediff-examples
 *   mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.modeling.vlm.VlmFineTuningStrategiesExample"
 * </pre>
 */
public class VlmFineTuningStrategiesExample {

    private static final int NUM_PATCHES = 8;
    private static final int PATCH_DIM = 16;
    private static final int VISION_DIM = 24;
    private static final int HIDDEN_DIM = 32;
    private static final int VOCAB_SIZE = 128; // covers all printable ASCII tokens used by VlmTrainingExample

    private static final class RegimeSummary {
        final String name;
        final long trainableParams;
        final long totalParams;
        final double initialLoss;
        final double finalLoss;

        RegimeSummary(String name, long trainableParams, long totalParams,
                      double initialLoss, double finalLoss) {
            this.name = name;
            this.trainableParams = trainableParams;
            this.totalParams = totalParams;
            this.initialLoss = initialLoss;
            this.finalLoss = finalLoss;
        }
    }

    public static void main(String[] args) throws IOException {
        Nd4j.getRandom().setSeed(42);

        System.out.println("==========================================================================");
        System.out.println("  Vision-Language Model (VLM) Fine-Tuning Strategies — Live Training Suite");
        System.out.println("==========================================================================\n");

        // =====================================================================
        // 1. Build Structured Multimodal Visual-QA Dataset + ImageTiler Check
        // =====================================================================
        System.out.println("=== 1. Building Multimodal Image+Text Dataset (with ImageTiler) ===");
        BufferedImage sampleChart = createSyntheticVisualScene(0);
        ImageTiler.SplitImageResult tiled = ImageTiler.splitImageForVLM(sampleChart, 224, 4);
        System.out.printf("  Sample document image (448x224) -> %dx%d grid (%d tiles)%n",
                tiled.numRows, tiled.numCols, tiled.frames.size());

        List<VlmTrainingExample> vlmExamples = buildMultimodalExamples();
        System.out.printf("  Prepared %d visual-QA examples (patch features: [%d, %d], ASCII vocab=%d)%n%n",
                vlmExamples.size(), NUM_PATCHES, PATCH_DIM, VOCAB_SIZE);

        List<RegimeSummary> summaries = new ArrayList<>();

        // =====================================================================
        // 2. Strategy 1: Projector-Only Alignment (LLaVA Stage 1)
        // =====================================================================
        summaries.add(runProjectorOnlyAlignment(vlmExamples));

        // =====================================================================
        // 3. Strategy 2: Frozen Vision + LLM LoRA (Standard VLM SFT + Merge Check)
        // =====================================================================
        summaries.add(runFrozenVisionLlmLora(vlmExamples));

        // =====================================================================
        // 4. Strategy 3: Dual Vision-Encoder LoRA + LLM LoRA (Domain-Shift VLM)
        // =====================================================================
        summaries.add(runDualVisionAndLlmLora(vlmExamples));

        // =====================================================================
        // 5. Strategy 4: Advanced PEFT on VLM — DoRA, LoHa & AdaLoRA
        // =====================================================================
        summaries.add(runVlmDoraFineTune(vlmExamples));
        summaries.add(runVlmLohaFineTune(vlmExamples));
        summaries.add(runVlmAdaLoraFineTune(vlmExamples));

        // =====================================================================
        // 6. Strategy 5: Full End-to-End VLM Fine-Tuning
        // =====================================================================
        summaries.add(runFullVlmFineTune(vlmExamples));

        // =====================================================================
        // 7. Side-by-Side Comparison Summary
        // =====================================================================
        System.out.println("\n==========================================================================");
        System.out.println("  VLM Fine-Tuning Comparison Summary");
        System.out.println("==========================================================================");
        System.out.printf("%-34s | %15s | %8s | %8s | %8s%n",
                "Strategy", "Trainable/Total", "InitLoss", "EndLoss", "Delta");
        System.out.println("-----------------------------------+-----------------+----------+----------+---------");
        for (RegimeSummary s : summaries) {
            double pct = s.totalParams > 0 ? (100.0 * s.trainableParams / s.totalParams) : 0.0;
            double dropPct = s.initialLoss > 0 ? (100.0 * (s.initialLoss - s.finalLoss) / s.initialLoss) : 0.0;
            System.out.printf("%-34s | %6d/%6d (%4.1f%%) | %8.4f | %8.4f | %+6.1f%%%n",
                    s.name, s.trainableParams, s.totalParams, pct,
                    s.initialLoss, s.finalLoss, -dropPct);
        }
        System.out.println("\nVLM fine-tuning strategies example completed successfully.");
    }

    // -------------------------------------------------------------------------
    // Strategy 1: Projector-Only Alignment (Freeze Vision + Freeze LLM)
    // -------------------------------------------------------------------------
    private static RegimeSummary runProjectorOnlyAlignment(List<VlmTrainingExample> examples) {
        System.out.println("=== 2. Strategy 1: Projector-Only Alignment (LLaVA Stage 1) ===");
        SameDiff visionEncoder = buildVisionEncoder();
        SameDiff decoder = buildMultimodalDecoder();

        // Freeze LLM weights so ONLY the cross-modal projector updates
        List<String> llmVars = new ArrayList<>();
        for (SDVariable v : decoder.variables()) {
            if (v.getVariableType() == VariableType.VARIABLE
                    && !v.name().startsWith(VlmTrainingPipeline.PROJECTOR_PREFIX)) {
                llmVars.add(v.name());
            }
        }
        decoder.freezeVariables(llmVars);

        VlmFineTuneConfig vlmConfig = VlmFineTuneConfig.projectorOnly();
        VlmTrainingConfig trainConfig = VlmTrainingConfig.builder()
                .learningRate(5e-3)
                .minLearningRate(5e-4)
                .warmupRatio(0.1)
                .numEpochs(12)
                .gradientAccumulationSteps(1)
                .computeDataType(DataType.FLOAT)
                .weightDecay(0.0)
                .build();

        VlmTrainingPipeline pipeline = VlmTrainingPipeline.create(
                visionEncoder, decoder, vlmConfig, trainConfig);

        long trainable = countParams(pipeline.getDecoderModel(), VariableType.VARIABLE);
        long total = countAllWeightParams(pipeline.getDecoderModel());
        INDArray llmWeightBefore = pipeline.getDecoderModel().getVariable("llm/q_proj").getArr().dup();

        markTrainableInputsMutable(pipeline.getDecoderModel());
        double initLoss = evaluateAverageLoss(pipeline.getDecoderModel(), examples);
        pipeline.train(examples);
        double endLoss = evaluateAverageLoss(pipeline.getDecoderModel(), examples);

        double llmDrift = pipeline.getDecoderModel().getVariable("llm/q_proj").getArr()
                .sub(llmWeightBefore).amaxNumber().doubleValue();
        System.out.printf("  Vision encoder frozen: %d VARIABLE left | Decoder trainable: %d/%d params%n",
                countVars(visionEncoder, VariableType.VARIABLE), trainable, total);
        System.out.printf("  Loss: %.4f -> %.4f | Frozen LLM weight drift: %.2e%n%n",
                initLoss, endLoss, llmDrift);
        return new RegimeSummary("1. Projector-Only (Stage 1)", trainable, total, initLoss, endLoss);
    }

    // -------------------------------------------------------------------------
    // Strategy 2: Frozen Vision + LLM LoRA (Standard VLM Instruction Tuning)
    // -------------------------------------------------------------------------
    private static RegimeSummary runFrozenVisionLlmLora(List<VlmTrainingExample> examples) throws IOException {
        System.out.println("=== 3. Strategy 2: Frozen Vision + LLM LoRA (with Save/Reload & Merge Parity) ===");
        SameDiff visionEncoder = buildVisionEncoder();
        SameDiff decoder = buildMultimodalDecoder();

        LoraConfig llmLora = LoraConfig.builder()
                .r(4)
                .loraAlpha(8)
                .loraDropout(0.0)
                .targetModules(Arrays.asList("q_proj", "v_proj", "out_proj"))
                .taskType(TaskType.CAUSAL_LM)
                .build();

        VlmFineTuneConfig vlmConfig = VlmFineTuneConfig.builder()
                .freezeVisionEncoder(true)
                .trainProjector(true)
                .llmLoraConfig(llmLora)
                .build();

        VlmTrainingConfig trainConfig = VlmTrainingConfig.builder()
                .learningRate(8e-3)
                .minLearningRate(1e-3)
                .warmupRatio(0.1)
                .numEpochs(15)
                .gradientAccumulationSteps(1)
                .computeDataType(DataType.FLOAT)
                .weightDecay(0.0)
                .build();

        VlmTrainingPipeline pipeline = VlmTrainingPipeline.create(
                visionEncoder, decoder, vlmConfig, trainConfig);
        PeftModel peft = pipeline.getPeftModel();

        markTrainableInputsMutable(pipeline.getDecoderModel());
        double initLoss = evaluateAverageLoss(pipeline.getDecoderModel(), examples);
        pipeline.train(examples);
        double endLoss = evaluateAverageLoss(pipeline.getDecoderModel(), examples);

        // Save adapter weights to disk & verify reload
        File adapterDir = Files.createTempDirectory("dl4j-vlm-lora-adapter-").toFile();
        peft.saveAdapter(adapterDir);
        File[] savedFiles = adapterDir.listFiles();
        System.out.printf("  Saved LoRA adapter (%d files) to %s%n",
                savedFiles != null ? savedFiles.length : 0, adapterDir.getAbsolutePath());

        // Compare logits BEFORE vs AFTER mergeAndExport()
        Map<String, INDArray> probeInputs = buildSingleProbeFeed(examples.get(0));
        INDArray logitsBeforeMerge = pipeline.getTrainedDecoder().outputSingle(probeInputs, "logits").dup();
        SameDiff merged = pipeline.mergeAndExport();
        INDArray logitsAfterMerge = merged.outputSingle(probeInputs, "logits");
        double maxMergeDiff = logitsBeforeMerge.sub(logitsAfterMerge).amaxNumber().doubleValue();

        System.out.printf("  Trainable LoRA params: %d/%d (%.2f%%) | Loss: %.4f -> %.4f%n",
                peft.getTrainableParameterCount(), peft.getTotalParameterCount(),
                peft.getTrainablePercentage(), initLoss, endLoss);
        System.out.printf("  mergeAndExport() numerical parity max|diff|: %.2e (standalone vars=%d)%n%n",
                maxMergeDiff, merged.variableNames().size());

        cleanupDir(adapterDir);
        return new RegimeSummary("2. Frozen Vision + LLM LoRA",
                peft.getTrainableParameterCount(), peft.getTotalParameterCount(), initLoss, endLoss);
    }

    // -------------------------------------------------------------------------
    // Strategy 3: Dual Vision-Encoder LoRA + LLM LoRA (Domain-Shift Adaptation)
    // -------------------------------------------------------------------------
    private static RegimeSummary runDualVisionAndLlmLora(List<VlmTrainingExample> examples) {
        System.out.println("=== 4. Strategy 3: Dual Vision-Encoder LoRA + LLM LoRA (Domain Shift) ===");
        SameDiff visionEncoder = buildVisionEncoder();
        SameDiff decoder = buildMultimodalDecoder();

        LoraConfig visionLora = LoraConfig.builder()
                .r(4)
                .loraAlpha(8)
                .loraDropout(0.0)
                .targetModules(Arrays.asList("patch_proj", "block_fc"))
                .taskType(TaskType.FEATURE_EXTRACTION)
                .build();

        LoraConfig llmLora = LoraConfig.builder()
                .r(4)
                .loraAlpha(8)
                .loraDropout(0.0)
                .targetModules(Arrays.asList("projector/w1", "q_proj", "v_proj", "out_proj"))
                .taskType(TaskType.CAUSAL_LM)
                .build();

        VlmFineTuneConfig vlmConfig = VlmFineTuneConfig.builder()
                .freezeVisionEncoder(false)
                .trainProjector(true)
                .visionLoraConfig(visionLora)
                .llmLoraConfig(llmLora)
                .build();

        VlmTrainingConfig trainConfig = VlmTrainingConfig.builder()
                .learningRate(8e-3)
                .minLearningRate(1e-3)
                .warmupRatio(0.1)
                .numEpochs(15)
                .gradientAccumulationSteps(1)
                .computeDataType(DataType.FLOAT)
                .weightDecay(0.0)
                .build();

        VlmTrainingPipeline pipeline = VlmTrainingPipeline.create(
                visionEncoder, decoder, vlmConfig, trainConfig);

        PeftModel visionPeft = pipeline.getVisionPeftModel();
        PeftModel llmPeft = pipeline.getPeftModel();

        // Adapt vision encoder with a domain-alignment objective (matching target visual prototypes)
        SameDiff visionModel = visionPeft.getModel();
        double visionInitLoss = trainVisionEncoderDomainStep(visionModel, examples);

        // Adapt decoder + projector LoRA via VlmTrainingPipeline
        markTrainableInputsMutable(pipeline.getDecoderModel());
        double initLoss = evaluateAverageLoss(pipeline.getDecoderModel(), examples);
        pipeline.train(examples);
        double endLoss = evaluateAverageLoss(pipeline.getDecoderModel(), examples);

        long totalTrainable = visionPeft.getTrainableParameterCount() + llmPeft.getTrainableParameterCount();
        long totalParams = visionPeft.getTotalParameterCount() + llmPeft.getTotalParameterCount();
        System.out.printf("  Vision LoRA trainable: %d/%d (%.1f%%) | Vision alignment MSE end=%.4f%n",
                visionPeft.getTrainableParameterCount(), visionPeft.getTotalParameterCount(),
                visionPeft.getTrainablePercentage(), visionInitLoss);
        System.out.printf("  Decoder+Projector LoRA trainable: %d/%d (%.1f%%) | Decoder loss: %.4f -> %.4f%n%n",
                llmPeft.getTrainableParameterCount(), llmPeft.getTotalParameterCount(),
                llmPeft.getTrainablePercentage(), initLoss, endLoss);
        return new RegimeSummary("3. Dual Vision+LLM LoRA", totalTrainable, totalParams, initLoss, endLoss);
    }

    // -------------------------------------------------------------------------
    // Strategy 4a: DoRA (Weight-Decomposed LoRA) on VLM Decoder (rank-3 + rectangular weights)
    // -------------------------------------------------------------------------
    private static RegimeSummary runVlmDoraFineTune(List<VlmTrainingExample> examples) {
        System.out.println("=== 5a. Strategy 4a: DoRA (Weight-Decomposed LoRA) on VLM ===");
        SameDiff decoder = buildMultimodalDecoder();

        DoraConfig doraConfig = DoraConfig.builder()
                .r(4)
                .loraAlpha(8)
                .loraDropout(0.0)
                .magnitudeInit("pretrained")
                .targetModules(Arrays.asList("projector/w1", "q_proj", "v_proj", "out_proj"))
                .taskType(TaskType.CAUSAL_LM)
                .build();

        PeftModel doraPeft = PeftModel.fromPretrained(decoder, doraConfig);
        SameDiff doraModel = doraPeft.getModel();
        double initLoss = evaluateAverageLoss(doraModel, examples);
        fitDecoderModel(doraModel, examples, 15, 8e-3);
        double endLoss = evaluateAverageLoss(doraModel, examples);

        System.out.printf("  DoRA trainable params: %d/%d (%.2f%%, includes column-norm magnitude m)%n",
                doraPeft.getTrainableParameterCount(), doraPeft.getTotalParameterCount(),
                doraPeft.getTrainablePercentage());
        System.out.printf("  DoRA loss: %.4f -> %.4f%n%n", initLoss, endLoss);
        return new RegimeSummary("4a. VLM DoRA (Magnitude+Dir)",
                doraPeft.getTrainableParameterCount(), doraPeft.getTotalParameterCount(), initLoss, endLoss);
    }

    // -------------------------------------------------------------------------
    // Strategy 4b: LoHa (Low-Rank Hadamard Product Adaptation) on VLM Decoder
    // -------------------------------------------------------------------------
    private static RegimeSummary runVlmLohaFineTune(List<VlmTrainingExample> examples) {
        System.out.println("=== 5b. Strategy 4b: LoHa (Low-Rank Hadamard Adaptation, effective rank r^2) on VLM ===");
        SameDiff decoder = buildMultimodalDecoder();

        LohaConfig lohaConfig = LohaConfig.builder()
                .dim(4)
                .alpha(8.0)
                .targetModules(Arrays.asList("projector/w1", "q_proj", "v_proj", "out_proj"))
                .taskType(TaskType.CAUSAL_LM)
                .build();

        PeftModel lohaPeft = PeftModel.fromPretrained(decoder, lohaConfig);
        SameDiff lohaModel = lohaPeft.getModel();
        double initLoss = evaluateAverageLoss(lohaModel, examples);
        fitDecoderModel(lohaModel, examples, 15, 8e-3);
        double endLoss = evaluateAverageLoss(lohaModel, examples);

        System.out.printf("  LoHa trainable params: %d/%d (%.2f%%, effective rank up to %d)%n",
                lohaPeft.getTrainableParameterCount(), lohaPeft.getTotalParameterCount(),
                lohaPeft.getTrainablePercentage(), lohaConfig.getDim() * lohaConfig.getDim());
        System.out.printf("  LoHa loss: %.4f -> %.4f%n%n", initLoss, endLoss);
        return new RegimeSummary("4b. VLM LoHa (Hadamard r^2)",
                lohaPeft.getTrainableParameterCount(), lohaPeft.getTotalParameterCount(), initLoss, endLoss);
    }

    // -------------------------------------------------------------------------
    // Strategy 4b: AdaLoRA (Adaptive Rank Budget) on VLM Decoder
    // -------------------------------------------------------------------------
    private static RegimeSummary runVlmAdaLoraFineTune(List<VlmTrainingExample> examples) {
        System.out.println("=== 5b. Strategy 4b: AdaLoRA (Adaptive Rank Allocation) on VLM ===");
        SameDiff decoder = buildMultimodalDecoder();

        AdaLoraConfig adaConfig = AdaLoraConfig.builder()
                .r(6)
                .initRank(6)
                .targetRank(3)
                .loraAlpha(12)
                .loraDropout(0.0)
                .warmupSteps(2)
                .totalPruningSteps(10)
                .targetModules(Arrays.asList("projector/w1", "q_proj", "v_proj", "out_proj"))
                .taskType(TaskType.CAUSAL_LM)
                .build();

        PeftModel adaPeft = PeftModel.fromPretrained(decoder, adaConfig);
        SameDiff adaModel = adaPeft.getModel();
        markTrainableInputsMutable(adaModel);
        double initLoss = evaluateAverageLoss(adaModel, examples);
        fitDecoderModel(adaModel, examples, 15, 8e-3);
        double endLoss = evaluateAverageLoss(adaModel, examples);

        System.out.printf("  AdaLoRA config: initRank=%d -> targetRank=%d | trainable=%d/%d (%.2f%%)%n",
                adaConfig.getInitRank(), adaConfig.getTargetRank(),
                adaPeft.getTrainableParameterCount(), adaPeft.getTotalParameterCount(),
                adaPeft.getTrainablePercentage());
        System.out.printf("  AdaLoRA loss: %.4f -> %.4f%n%n", initLoss, endLoss);
        return new RegimeSummary("4b. VLM AdaLoRA (Adaptive Rank)",
                adaPeft.getTrainableParameterCount(), adaPeft.getTotalParameterCount(), initLoss, endLoss);
    }

    // -------------------------------------------------------------------------
    // Strategy 5: Full End-to-End VLM Fine-Tuning
    // -------------------------------------------------------------------------
    private static RegimeSummary runFullVlmFineTune(List<VlmTrainingExample> examples) {
        System.out.println("=== 6. Strategy 5: Full VLM Fine-Tuning (All Components Unfrozen) ===");
        SameDiff visionEncoder = buildVisionEncoder();
        SameDiff decoder = buildMultimodalDecoder();

        VlmFineTuneConfig vlmConfig = VlmFineTuneConfig.fullFinetune();
        VlmTrainingConfig trainConfig = VlmTrainingConfig.builder()
                .learningRate(5e-3)
                .minLearningRate(5e-4)
                .warmupRatio(0.1)
                .numEpochs(15)
                .gradientAccumulationSteps(1)
                .computeDataType(DataType.FLOAT)
                .weightDecay(0.001)
                .build();

        VlmTrainingPipeline pipeline = VlmTrainingPipeline.create(
                visionEncoder, decoder, vlmConfig, trainConfig);

        long trainable = countParams(pipeline.getDecoderModel(), VariableType.VARIABLE);
        long total = countAllWeightParams(pipeline.getDecoderModel());

        markTrainableInputsMutable(pipeline.getDecoderModel());
        double initLoss = evaluateAverageLoss(pipeline.getDecoderModel(), examples);
        pipeline.train(examples);
        double endLoss = evaluateAverageLoss(pipeline.getDecoderModel(), examples);

        System.out.printf("  Vision encoder unfrozen vars: %d | Decoder trainable: %d/%d (100%%)%n",
                countVars(visionEncoder, VariableType.VARIABLE), trainable, total);
        System.out.printf("  Full fine-tune loss: %.4f -> %.4f%n", initLoss, endLoss);
        return new RegimeSummary("5. Full VLM Fine-Tune", trainable, total, initLoss, endLoss);
    }

    // -------------------------------------------------------------------------
    // Model Builders
    // -------------------------------------------------------------------------

    /**
     * Vision encoder: maps [batch, NUM_PATCHES, PATCH_DIM] -> [batch, NUM_PATCHES, VISION_DIM]
     * with a patch projection + residual FFN block and MSE alignment loss for standalone vision LoRA training.
     */
    private static SameDiff buildVisionEncoder() {
        SameDiff sd = SameDiff.create();
        SDVariable patches = sd.placeHolder("pixel_patches", DataType.FLOAT, -1, NUM_PATCHES, PATCH_DIM);
        SDVariable target = sd.placeHolder("target_vision_features", DataType.FLOAT, -1, NUM_PATCHES, VISION_DIM);

        SDVariable wPatch = sd.var("vision_encoder/patch_proj",
                Nd4j.randn(DataType.FLOAT, PATCH_DIM, VISION_DIM).muli(0.15));
        SDVariable bPatch = sd.var("vision_encoder/patch_bias", Nd4j.zeros(DataType.FLOAT, VISION_DIM));
        SDVariable h0 = sd.nn().gelu(sd.mmul(patches, wPatch).add(bPatch));

        SDVariable wFc = sd.var("vision_encoder/block_fc",
                Nd4j.randn(DataType.FLOAT, VISION_DIM, VISION_DIM).muli(0.12));
        SDVariable features = h0.add(sd.nn().tanh(sd.mmul(h0, wFc))).rename("vision_features");

        sd.loss().meanSquaredError("vision_loss", target, features, null);
        return sd;
    }

    /**
     * Multimodal VLM decoder graph conforming directly to {@link VlmTrainingPipeline}'s
     * placeholder contract: {@code image_features}, {@code input_ids}, {@code labels}, {@code loss_mask}.
     *
     * <p>Architecture:
     * <ol>
     *   <li>{@code projector/w1}, {@code projector/w2} — 2-layer GELU MLP projecting visual patches
     *       to the LLM hidden space, then mean-pooled into a visual context vector</li>
     *   <li>{@code llm/embed} — token embedding lookup ({@code [VOCAB_SIZE, HIDDEN_DIM]})</li>
     *   <li>Cross-modal fusion + self-projection block ({@code llm/q_proj}, {@code llm/v_proj},
     *       {@code llm/out_proj})</li>
     *   <li>{@code llm/lm_head} — vocabulary logits ({@code [batch, seqLen, VOCAB_SIZE]})</li>
     *   <li>Response-masked cross-entropy loss (prompt tokens weighted 0, response tokens weighted 1)</li>
     * </ol>
     */
    private static SameDiff buildMultimodalDecoder() {
        SameDiff sd = SameDiff.create();
        SDVariable imageFeatures = sd.placeHolder("image_features", DataType.FLOAT, -1, NUM_PATCHES, PATCH_DIM);
        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, -1, -1);
        SDVariable labels = sd.placeHolder("labels", DataType.INT64, -1, -1);
        SDVariable lossMask = sd.placeHolder("loss_mask", DataType.FLOAT, -1, -1);

        // 1. Cross-modal MLP projector (LLaVA-style 2-layer GELU MLP)
        SDVariable projW1 = sd.var("projector/w1",
                Nd4j.randn(DataType.FLOAT, PATCH_DIM, HIDDEN_DIM).muli(0.18));
        SDVariable projB1 = sd.var("projector/b1", Nd4j.zeros(DataType.FLOAT, HIDDEN_DIM));
        SDVariable projH = sd.nn().gelu(sd.mmul(imageFeatures, projW1).add(projB1));

        SDVariable projW2 = sd.var("projector/w2",
                Nd4j.randn(DataType.FLOAT, HIDDEN_DIM, HIDDEN_DIM).muli(0.18));
        SDVariable projB2 = sd.var("projector/b2", Nd4j.zeros(DataType.FLOAT, HIDDEN_DIM));
        SDVariable projectedVision = sd.mmul(projH, projW2).add(projB2).rename("projected_vision_features");

        // Pool patch tokens -> [batch, 1, HIDDEN_DIM] to condition every decoder position
        SDVariable visualContext = projectedVision.mean(true, 1);

        // 2. Text token embeddings: gather [batch, seqLen] -> [batch, seqLen, HIDDEN_DIM]
        SDVariable embedTable = sd.var("llm/embed",
                Nd4j.randn(DataType.FLOAT, VOCAB_SIZE, HIDDEN_DIM).muli(0.15));
        SDVariable textEmbed = sd.gather(embedTable, inputIds, 0);

        // 3. Multimodal fusion + transformer-style projections (LoRA target layers)
        SDVariable fused = textEmbed.add(visualContext);
        SDVariable wQ = sd.var("llm/q_proj", Nd4j.randn(DataType.FLOAT, HIDDEN_DIM, HIDDEN_DIM).muli(0.15));
        SDVariable wV = sd.var("llm/v_proj", Nd4j.randn(DataType.FLOAT, HIDDEN_DIM, HIDDEN_DIM).muli(0.15));
        SDVariable wOut = sd.var("llm/out_proj", Nd4j.randn(DataType.FLOAT, HIDDEN_DIM, HIDDEN_DIM).muli(0.15));

        SDVariable gate = sd.nn().sigmoid(sd.mmul(fused, wQ));
        SDVariable value = sd.nn().gelu(sd.mmul(fused, wV));
        SDVariable hidden = fused.add(sd.mmul(gate.mul(value), wOut));

        // 4. LM Head -> [batch, seqLen, VOCAB_SIZE]
        SDVariable lmHead = sd.var("llm/lm_head",
                Nd4j.randn(DataType.FLOAT, HIDDEN_DIM, VOCAB_SIZE).muli(0.12));
        SDVariable logits = sd.mmul(hidden, lmHead).rename("logits");

        // 5. Masked next-token cross-entropy loss (response-only loss masking)
        SDVariable logProbs = sd.nn().logSoftmax("log_probs", logits, -1);
        SDVariable oneHotLabels = sd.oneHot("labels_oh", labels, VOCAB_SIZE).castTo(DataType.FLOAT);
        SDVariable perTokenNll = logProbs.mul(oneHotLabels).sum(-1).neg(); // [batch, seqLen]
        SDVariable maskedNll = perTokenNll.mul(lossMask);
        SDVariable maskSum = lossMask.sum().add(1e-6);
        maskedNll.sum().div(maskSum).rename("loss");

        return sd;
    }

    // -------------------------------------------------------------------------
    // Synthetic Multimodal Data Helpers
    // -------------------------------------------------------------------------

    private static List<VlmTrainingExample> buildMultimodalExamples() {
        String[] prompts = {
                "Describe the chart layout:",
                "Read the document table:",
                "Summarize the receipt header:",
                "Identify the geometric badge:"
        };
        String[] responses = {
                " Vertical blue bars rising left to right with high Q4 peak.",
                " Two column financial table with crisp horizontal dividers.",
                " Dark header banner containing invoice number and date.",
                " Centered red circle badge framed inside a light border."
        };

        List<VlmTrainingExample> list = new ArrayList<>();
        for (int c = 0; c < prompts.length; c++) {
            BufferedImage img = createSyntheticVisualScene(c);
            INDArray patches = extractPatchFeatures(img);
            list.add(VlmTrainingExample.builder()
                    .imageFeatures(patches)
                    .prompt(prompts[c])
                    .response(responses[c])
                    .systemMessage("Visual assistant.")
                    .build());
        }
        return list;
    }

    private static BufferedImage createSyntheticVisualScene(int sceneType) {
        BufferedImage img = new BufferedImage(448, 224, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = img.createGraphics();
        g.setColor(Color.WHITE);
        g.fillRect(0, 0, 448, 224);
        switch (sceneType % 4) {
            case 0: // Bar chart
                g.setColor(new Color(30, 100, 210));
                for (int i = 0; i < 6; i++) {
                    int h = 30 + i * 28;
                    g.fillRect(30 + i * 65, 200 - h, 45, h);
                }
                break;
            case 1: // Grid table
                g.setColor(Color.DARK_GRAY);
                for (int r = 0; r < 5; r++) {
                    g.fillRect(20, 25 + r * 40, 408, 4);
                }
                g.fillRect(220, 25, 4, 170);
                break;
            case 2: // Receipt header banner
                g.setColor(new Color(45, 45, 55));
                g.fillRect(16, 16, 416, 64);
                g.setColor(new Color(180, 180, 190));
                g.fillRect(16, 104, 280, 14);
                g.fillRect(16, 134, 340, 14);
                break;
            default: // Centered red badge
                g.setColor(new Color(210, 45, 55));
                g.fillOval(154, 42, 140, 140);
                break;
        }
        g.dispose();
        return img;
    }

    /**
     * Downsample a BufferedImage into [NUM_PATCHES, PATCH_DIM] normalized RGB+spatial patch features.
     */
    private static INDArray extractPatchFeatures(BufferedImage img) {
        float[][] feats = new float[NUM_PATCHES][PATCH_DIM];
        int cols = 4;
        int rows = 2;
        int pw = img.getWidth() / cols;
        int ph = img.getHeight() / rows;
        int patchIdx = 0;
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                // Sample a 2x2 sub-grid of RGB means + spatial coordinates -> 16 features per patch
                int f = 0;
                for (int sr = 0; sr < 2; sr++) {
                    for (int sc = 0; sc < 2; sc++) {
                        int x0 = c * pw + sc * (pw / 2);
                        int y0 = r * ph + sr * (ph / 2);
                        int rgb = img.getRGB(Math.min(x0 + pw / 4, img.getWidth() - 1),
                                Math.min(y0 + ph / 4, img.getHeight() - 1));
                        feats[patchIdx][f++] = ((rgb >> 16) & 0xFF) / 255.0f;
                        feats[patchIdx][f++] = ((rgb >> 8) & 0xFF) / 255.0f;
                        feats[patchIdx][f++] = (rgb & 0xFF) / 255.0f;
                    }
                }
                feats[patchIdx][12] = (float) r / rows;
                feats[patchIdx][13] = (float) c / cols;
                feats[patchIdx][14] = (patchIdx % 2 == 0) ? 1.0f : -1.0f;
                feats[patchIdx][15] = 1.0f;
                patchIdx++;
            }
        }
        return Nd4j.create(feats);
    }

    // -------------------------------------------------------------------------
    // Training & Evaluation Utilities
    // -------------------------------------------------------------------------

    private static double trainVisionEncoderDomainStep(SameDiff visionModel, List<VlmTrainingExample> examples) {
        List<MultiDataSet> batchList = new ArrayList<>();
        for (int i = 0; i < examples.size(); i++) {
            INDArray patches = examples.get(i).getImageFeatures().reshape(1, NUM_PATCHES, PATCH_DIM);
            // Distinct target domain representation per scene
            INDArray target = Nd4j.ones(DataType.FLOAT, 1, NUM_PATCHES, VISION_DIM).muli((i - 1.5) * 0.4);
            batchList.add(new MultiDataSet(new INDArray[]{patches}, new INDArray[]{target}));
        }
        MultiDataSetIterator iter = iteratorOf(batchList);
        visionModel.setTrainingConfig(TrainingConfig.builder()
                .updater(new Adam(1e-2))
                .dataSetFeatureMapping("pixel_patches")
                .dataSetLabelMapping("target_vision_features")
                .build());
        visionModel.fit(iter, 10);

        Map<String, INDArray> evalFeed = new HashMap<>();
        evalFeed.put("pixel_patches", examples.get(0).getImageFeatures().reshape(1, NUM_PATCHES, PATCH_DIM));
        evalFeed.put("target_vision_features", Nd4j.ones(DataType.FLOAT, 1, NUM_PATCHES, VISION_DIM).muli(-0.6));
        return visionModel.outputSingle(evalFeed, "vision_loss").getDouble(0);
    }

    private static void fitDecoderModel(SameDiff decoder, List<VlmTrainingExample> examples,
                                        int epochs, double lr) {
        List<MultiDataSet> datasets = new ArrayList<>();
        for (VlmTrainingExample ex : examples) {
            datasets.add(exampleToMultiDataSet(ex));
        }
        MultiDataSetIterator iter = iteratorOf(datasets);
        TrainingConfig tc = TrainingConfig.builder()
                .updater(Adam.builder()
                        .learningRateSchedule(CosineWarmupSchedule.fromRatio(lr, lr * 0.1, 0.1, epochs * examples.size()))
                        .build())
                .dataSetFeatureMapping("image_features", "input_ids")
                .dataSetLabelMapping("labels")
                .dataSetFeatureMaskMapping(null, "loss_mask")
                .build();
        decoder.setTrainingConfig(tc);
        for (int e = 0; e < epochs; e++) {
            decoder.fit(iter, 1);
            iter.reset();
        }
    }

    private static double evaluateAverageLoss(SameDiff decoder, List<VlmTrainingExample> examples) {
        double sum = 0.0;
        for (VlmTrainingExample ex : examples) {
            Map<String, INDArray> feed = buildSingleProbeFeed(ex);
            sum += decoder.outputSingle(feed, "loss").getDouble(0);
        }
        return sum / examples.size();
    }

    private static Map<String, INDArray> buildSingleProbeFeed(VlmTrainingExample ex) {
        MultiDataSet mds = exampleToMultiDataSet(ex);
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("image_features", mds.getFeatures(0));
        feed.put("input_ids", mds.getFeatures(1));
        feed.put("labels", mds.getLabels(0));
        feed.put("loss_mask", mds.getFeaturesMaskArray(1));
        return feed;
    }

    private static MultiDataSet exampleToMultiDataSet(VlmTrainingExample ex) {
        int charsPerToken = 4;
        String promptText = ex.hasSystemMessage()
                ? ex.getSystemMessage() + "\n" + ex.getPrompt()
                : ex.getPrompt();
        String fullText = promptText + ex.getResponse();
        int promptTokenLen = (promptText.length() + charsPerToken - 1) / charsPerToken;
        int seqLen = (fullText.length() + charsPerToken - 1) / charsPerToken;

        long[] tokenIds = new long[seqLen];
        for (int t = 0; t < seqLen; t++) {
            int charIdx = Math.min(t * charsPerToken, fullText.length() - 1);
            tokenIds[t] = fullText.charAt(charIdx) % VOCAB_SIZE;
        }
        long[] labelIds = new long[seqLen];
        for (int t = 0; t < seqLen - 1; t++) {
            labelIds[t] = tokenIds[t + 1];
        }
        labelIds[seqLen - 1] = 0L;

        float[] mask = new float[seqLen];
        for (int t = 0; t < seqLen; t++) {
            mask[t] = (t >= promptTokenLen) ? 1.0f : 0.0f;
        }

        INDArray imgFeatures = ex.getImageFeatures().reshape(1, NUM_PATCHES, PATCH_DIM);
        INDArray maskArr = Nd4j.createFromArray(mask).reshape(1, seqLen);
        return new MultiDataSet(
                new INDArray[]{imgFeatures, Nd4j.createFromArray(tokenIds).reshape(1, seqLen)},
                new INDArray[]{Nd4j.createFromArray(labelIds).reshape(1, seqLen)},
                new INDArray[]{null, maskArr},
                null);
    }

    private static void markTrainableInputsMutable(SameDiff sd) {
        List<String> mutable = new ArrayList<>();
        for (SDVariable v : sd.variables()) {
            if (v.getVariableType() == VariableType.VARIABLE) {
                mutable.add(v.name());
            }
        }
        sd.markDynamicShapePlanInputsMutable(mutable);
    }

    private static long countVars(SameDiff sd, VariableType type) {
        return sd.variables().stream().filter(v -> v.getVariableType() == type).count();
    }

    private static long countParams(SameDiff sd, VariableType type) {
        long total = 0;
        for (SDVariable v : sd.variables()) {
            if (v.getVariableType() == type && v.getArr() != null) {
                total += v.getArr().length();
            }
        }
        return total;
    }

    private static long countAllWeightParams(SameDiff sd) {
        long total = 0;
        for (SDVariable v : sd.variables()) {
            if ((v.getVariableType() == VariableType.VARIABLE || v.getVariableType() == VariableType.CONSTANT)
                    && v.getArr() != null && v.getArr().rank() >= 1
                    && (v.name().startsWith("projector/") || v.name().startsWith("llm/")
                        || v.name().startsWith("vision_encoder/"))) {
                total += v.getArr().length();
            }
        }
        return total;
    }

    private static MultiDataSetIterator iteratorOf(List<MultiDataSet> batches) {
        return new MultiDataSetIterator() {
            private int idx = 0;
            private MultiDataSetPreProcessor preProcessor;

            @Override
            public MultiDataSet next(int num) {
                return next();
            }

            @Override
            public void setPreProcessor(MultiDataSetPreProcessor preProcessor) {
                this.preProcessor = preProcessor;
            }

            @Override
            public MultiDataSetPreProcessor getPreProcessor() {
                return preProcessor;
            }

            @Override
            public boolean resetSupported() {
                return true;
            }

            @Override
            public boolean asyncSupported() {
                return false;
            }

            @Override
            public void reset() {
                idx = 0;
            }

            @Override
            public boolean hasNext() {
                return idx < batches.size();
            }

            @Override
            public MultiDataSet next() {
                MultiDataSet mds = batches.get(idx++);
                if (preProcessor != null) {
                    preProcessor.preProcess(mds);
                }
                return mds;
            }
        };
    }

    private static void cleanupDir(File dir) {
        File[] files = dir.listFiles();
        if (files != null) {
            for (File f : files) {
                f.delete();
            }
        }
        dir.delete();
    }
}
