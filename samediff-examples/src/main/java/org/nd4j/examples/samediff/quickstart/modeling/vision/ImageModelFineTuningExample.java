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

package org.nd4j.examples.samediff.quickstart.modeling.vision;

import org.eclipse.deeplearning4j.pipeline.diffusion.FlowMatchEulerScheduler;
import org.nd4j.autodiff.samediff.DistillationTrainer;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.TrainingConfig;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.config.AdaLoraConfig;
import org.nd4j.autodiff.samediff.config.DistillationConfig;
import org.nd4j.autodiff.samediff.config.DoraConfig;
import org.nd4j.autodiff.samediff.config.IA3Config;
import org.nd4j.autodiff.samediff.config.LohaConfig;
import org.nd4j.autodiff.samediff.config.LokrConfig;
import org.nd4j.autodiff.samediff.config.LoraConfig;
import org.nd4j.autodiff.samediff.config.PeftConfig;
import org.nd4j.autodiff.samediff.config.TaskType;
import org.nd4j.autodiff.samediff.peft.PeftModel;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.MultiDataSet;
import org.nd4j.linalg.dataset.adapter.SingletonMultiDataSetIterator;
import org.nd4j.linalg.dataset.api.MultiDataSetPreProcessor;
import org.nd4j.linalg.dataset.api.iterator.MultiDataSetIterator;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.schedule.CosineWarmupSchedule;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Image &amp; Vision Model Fine-Tuning — Classification Backbones + Diffusion / Flow-Matching
 * Concept Adaptation (Linear Probe, LoRA, DoRA, IA³, LoHa, LoKr, Full Fine-Tune &amp; Distillation).
 *
 * <p>Covers both discriminative vision models and generative image diffusion models:
 *
 * <h3>Part A — Patch-Vision Backbone Fine-Tuning (4-Class Visual Pattern Recognition)</h3>
 * <ol>
 *   <li><b>Linear Probing</b> — freeze the entire vision encoder backbone ({@code freezeVariables}),
 *       train only the classification head</li>
 *   <li><b>Vision LoRA</b> ({@link LoraConfig}) — low-rank adaptation of attention &amp; FFN layers
 *       plus {@code mergeAndUnload()} parity check</li>
 *   <li><b>Vision DoRA</b> ({@link DoraConfig}) — weight-decomposed magnitude+direction adaptation</li>
 *   <li><b>Vision IA³</b> ({@link IA3Config}) — ultra-compact learned activation scaling vectors</li>
 *   <li><b>Full End-to-End Fine-Tuning</b> — all backbone + head layers trained with cosine warmup</li>
 *   <li><b>Vision Distillation</b> ({@link DistillationTrainer}) — large teacher ViT distilled into
 *       a tiny mobile vision student</li>
 * </ol>
 *
 * <h3>Part B — Image Diffusion / Flow-Matching Fine-Tuning (DreamBooth / Style Adaptation)</h3>
 * <p>Fine-tunes a conditional latent denoiser on a target visual concept using rectified
 * flow-matching velocity loss {@code MSE(v_pred, noise - x_0)} and compares the three standard
 * LyCORIS / DreamBooth adapter families:
 * <ul>
 *   <li><b>DreamBooth LoRA</b> ({@link LoraConfig}) + merged multi-step sampling via
 *       {@link FlowMatchEulerScheduler}</li>
 *   <li><b>LoHa</b> ({@link LohaConfig} — Low-Rank Hadamard Product, effective rank up to {@code r²})</li>
 *   <li><b>LoKr</b> ({@link LokrConfig} — Low-Rank Kronecker Product, ultra-small style checkpoints)</li>
 * </ul>
 *
 * <p>Run with:
 * <pre>
 *   cd samediff-examples
 *   mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.modeling.vision.ImageModelFineTuningExample"
 * </pre>
 */
public class ImageModelFineTuningExample {

    private static final int NUM_PATCHES = 16;   // 4x4 grid of visual patches
    private static final int PATCH_DIM = 12;     // 2x2 RGB patch flattened
    private static final int HIDDEN_DIM = 32;
    private static final int NUM_CLASSES = 4;    // 0: horiz stripes, 1: vert stripes, 2: checker, 3: center blob

    private static final int LATENT_DIM = 32;
    private static final int COND_DIM = 16;

    public static void main(String[] args) {
        Nd4j.getRandom().setSeed(42);

        System.out.println("==========================================================================");
        System.out.println("  Image & Vision Model Fine-Tuning: Classifiers + Diffusion Flow-Matching");
        System.out.println("==========================================================================\n");

        runVisionClassifierFineTuningComparison();
        runDiffusionFlowMatchingFineTuningComparison();

        System.out.println("Image & vision model fine-tuning example completed successfully.");
    }

    // =========================================================================
    // PART A: Vision Classifier Fine-Tuning Regimes
    // =========================================================================
    private static void runVisionClassifierFineTuningComparison() {
        System.out.println("=== PART A: Patch-Vision Classifier Fine-Tuning (4 Visual Pattern Classes) ===");

        INDArray trainImages = buildSyntheticPatternDataset(32);
        INDArray trainLabels = buildSyntheticPatternLabels(32);
        INDArray valImages = buildSyntheticPatternDataset(16);
        INDArray valLabels = buildSyntheticPatternLabels(16);

        System.out.printf("  Dataset: train=%s, val=%s (4 structured visual pattern classes)%n%n",
                Arrays.toString(trainImages.shape()), Arrays.toString(valImages.shape()));

        // 1. Linear Probing (freeze backbone, train head only)
        SameDiff linearProbe = buildVisionClassifier("probe");
        List<String> backboneVars = new ArrayList<>();
        for (SDVariable v : linearProbe.variables()) {
            if (v.getVariableType() == VariableType.VARIABLE && v.name().startsWith("vision_backbone/")) {
                backboneVars.add(v.name());
            }
        }
        linearProbe.freezeVariables(backboneVars);
        double probeInit = evalClassifierLoss(linearProbe, valImages, valLabels);
        fitVisionClassifier(linearProbe, trainImages, trainLabels, 25, 1.5e-2);
        double probeEnd = evalClassifierLoss(linearProbe, valImages, valLabels);
        double probeAcc = evalClassifierAccuracy(linearProbe, valImages, valLabels);
        System.out.printf("  [1. Linear Probe]  trainable=%4d/%4d | valLoss %.4f -> %.4f | valAcc=%.1f%%%n",
                countTrainableParams(linearProbe), countAllWeightParams(linearProbe),
                probeInit, probeEnd, probeAcc * 100.0);

        // 2. Vision LoRA + mergeAndUnload() parity check
        LoraConfig visionLora = LoraConfig.builder()
                .r(4)
                .loraAlpha(8)
                .loraDropout(0.0)
                .targetModules(Arrays.asList("patch_embed", "attn_q", "attn_v", "ffn_up", "cls_head"))
                .taskType(TaskType.FEATURE_EXTRACTION)
                .build();
        PeftModel loraPeft = runPeftVisionClassifier("2. Vision LoRA ", visionLora,
                trainImages, trainLabels, valImages, valLabels);
        INDArray preMerge = loraPeft.getModel().outputSingle(
                Collections.singletonMap("image_patches", valImages), "logits").dup();
        SameDiff mergedVision = loraPeft.mergeAndUnload();
        INDArray postMerge = mergedVision.outputSingle(
                Collections.singletonMap("image_patches", valImages), "logits");
        System.out.printf("     -> Vision LoRA mergeAndUnload() max|diff|=%.2e%n",
                preMerge.sub(postMerge).amaxNumber().doubleValue());

        // 3. Vision DoRA (Weight-Decomposed Magnitude + Direction across rank-3 & rectangular weights)
        DoraConfig visionDora = DoraConfig.builder()
                .r(4)
                .loraAlpha(8)
                .loraDropout(0.0)
                .magnitudeInit("pretrained")
                .targetModules(Arrays.asList("patch_embed", "attn_q", "attn_v", "ffn_up", "cls_head"))
                .taskType(TaskType.FEATURE_EXTRACTION)
                .build();
        runPeftVisionClassifier("3. Vision DoRA ", visionDora,
                trainImages, trainLabels, valImages, valLabels);

        // 4a. Vision IA³ (Learned Activation Scaling — minimal trainable parameters)
        IA3Config visionIa3 = IA3Config.builder()
                .targetModules(Arrays.asList("attn_v", "ffn_up", "cls_head"))
                .feedforwardModules(Collections.singletonList("ffn_up"))
                .initToOne(true)
                .taskType(TaskType.FEATURE_EXTRACTION)
                .build();
        runPeftVisionClassifier("4a. Vision IA3 ", visionIa3,
                trainImages, trainLabels, valImages, valLabels);

        // 4b. Vision AdaLoRA (Adaptive SVD Rank Budget Allocation)
        AdaLoraConfig visionAdaLora = AdaLoraConfig.builder()
                .r(6)
                .initRank(6)
                .targetRank(3)
                .loraAlpha(12)
                .loraDropout(0.0)
                .warmupSteps(2)
                .totalPruningSteps(20)
                .targetModules(Arrays.asList("patch_embed", "attn_q", "attn_v", "ffn_up", "cls_head"))
                .taskType(TaskType.FEATURE_EXTRACTION)
                .build();
        runPeftVisionClassifier("4b. Vision AdaLoRA", visionAdaLora,
                trainImages, trainLabels, valImages, valLabels);

        // 5. Full Vision Backbone Fine-Tuning (also serves as Teacher for step 6!)
        SameDiff fullTeacher = buildVisionClassifier("full");
        double fullInit = evalClassifierLoss(fullTeacher, valImages, valLabels);
        fitVisionClassifier(fullTeacher, trainImages, trainLabels, 30, 1e-2);
        double fullEnd = evalClassifierLoss(fullTeacher, valImages, valLabels);
        double fullAcc = evalClassifierAccuracy(fullTeacher, valImages, valLabels);
        System.out.printf("  [5. Full FT    ]  trainable=%4d/%4d | valLoss %.4f -> %.4f | valAcc=%.1f%%%n",
                countTrainableParams(fullTeacher), countAllWeightParams(fullTeacher),
                fullInit, fullEnd, fullAcc * 100.0);

        // 6. Knowledge Distillation: Trained Teacher -> Tiny Mobile Vision Student
        SameDiff tinyStudent = buildTinyVisionStudent();
        markTrainableInputsMutable(tinyStudent);
        double studentAccBefore = evalClassifierAccuracy(tinyStudent, valImages, valLabels);
        DistillationConfig kdConfig = DistillationConfig.logitKD("s_logits", "logits", 3.0, 0.7);
        DistillationTrainer kdTrainer = new DistillationTrainer(tinyStudent, fullTeacher, kdConfig);
        double kdFirst = kdTrainer.trainStep(Collections.singletonMap("image_patches", valImages));

        INDArray teacherSoftLogits = fullTeacher.outputSingle(
                Collections.singletonMap("image_patches", trainImages), "logits").dup();
        MultiDataSetIterator kdIter = new SingletonMultiDataSetIterator(
                new MultiDataSet(new INDArray[]{trainImages}, new INDArray[]{teacherSoftLogits, trainLabels}));
        tinyStudent.setTrainingConfig(TrainingConfig.builder()
                .updater(new Adam(1.5e-2))
                .dataSetFeatureMapping("image_patches")
                .dataSetLabelMapping("teacher_logits_target", "labels")
                .build());
        for (int epoch = 1; epoch <= 35; epoch++) {
            tinyStudent.fit(kdIter, 1);
            kdIter.reset();
        }
        double kdLast = kdTrainer.trainStep(Collections.singletonMap("image_patches", valImages));
        double studentAccAfter = evalClassifierAccuracy(tinyStudent, valImages, valLabels);
        System.out.printf("  [6. Vision KD  ]  student=%4d vs teacher=%4d (%.2fx smaller) | KD loss %.4f -> %.4f | valAcc %.1f%% -> %.1f%%%n%n",
                countTrainableParams(tinyStudent), countTrainableParams(fullTeacher),
                (double) countTrainableParams(fullTeacher) / countTrainableParams(tinyStudent),
                kdFirst, kdLast, studentAccBefore * 100.0, studentAccAfter * 100.0);
    }

    private static PeftModel runPeftVisionClassifier(String label, PeftConfig config,
                                                     INDArray trainImages, INDArray trainLabels,
                                                     INDArray valImages, INDArray valLabels) {
        SameDiff base = buildVisionClassifier("peft");
        PeftModel peft = PeftModel.fromPretrained(base, config);
        SameDiff adapted = peft.getModel();
        markTrainableInputsMutable(adapted);

        double initLoss = evalClassifierLoss(adapted, valImages, valLabels);
        fitVisionClassifier(adapted, trainImages, trainLabels, 25, 1.5e-2);
        double endLoss = evalClassifierLoss(adapted, valImages, valLabels);
        double acc = evalClassifierAccuracy(adapted, valImages, valLabels);

        System.out.printf("  [%s]  trainable=%4d/%4d (%4.1f%%) | valLoss %.4f -> %.4f | valAcc=%.1f%%%n",
                label, peft.getTrainableParameterCount(), peft.getTotalParameterCount(),
                peft.getTrainablePercentage(), initLoss, endLoss, acc * 100.0);
        return peft;
    }

    // =========================================================================
    // PART B: Image Diffusion / Flow-Matching Fine-Tuning (LoRA, LoHa, LoKr)
    // =========================================================================
    private static void runDiffusionFlowMatchingFineTuningComparison() {
        System.out.println("=== PART B: Image Diffusion / Flow-Matching Fine-Tuning (LoRA vs. LoHa vs. LoKr) ===");

        // Target concept latents (representing a specific visual style/subject for DreamBooth adaptation)
        int batch = 32;
        INDArray targetConceptLatent = buildConceptLatentPrototype(batch);
        INDArray textCond = Nd4j.ones(DataType.FLOAT, batch, COND_DIM).muli(0.5);

        // Build rectified-flow training batches spanning the full sigma schedule [0.125 .. 1.0]:
        //   x_t = (1 - t) * x_0 + t * noise, target velocity v* = noise - x_0
        List<MultiDataSet> flowBatches = new ArrayList<>();
        float[] timesteps = {0.125f, 0.25f, 0.375f, 0.50f, 0.625f, 0.75f, 0.875f, 1.0f};
        for (float t : timesteps) {
            INDArray noise = Nd4j.randn(DataType.FLOAT, batch, LATENT_DIM);
            INDArray xt = targetConceptLatent.mul(1.0f - t).add(noise.mul(t));
            INDArray tVec = Nd4j.valueArrayOf(new long[]{batch, 1}, t, DataType.FLOAT);
            INDArray targetVelocity = noise.sub(targetConceptLatent);
            flowBatches.add(new MultiDataSet(
                    new INDArray[]{xt, textCond, tVec},
                    new INDArray[]{targetVelocity}));
        }

        // 1. DreamBooth LoRA on conditional denoiser
        LoraConfig diffLora = LoraConfig.builder()
                .r(4)
                .loraAlpha(8)
                .loraDropout(0.0)
                .targetModules(Arrays.asList("cross_attn_q", "cross_attn_v", "dit_ffn_1", "dit_ffn_2"))
                .taskType(TaskType.FEATURE_EXTRACTION)
                .build();
        PeftModel loraDiff = runDiffusionAdapterFineTune("DreamBooth LoRA", diffLora, flowBatches, 8e-3);

        // 2. LyCORIS LoHa (Hadamard Product Adaptation — effective rank r^2)
        LohaConfig diffLoha = LohaConfig.builder()
                .dim(4)
                .alpha(8.0)
                .targetModules(Arrays.asList("cross_attn_q", "cross_attn_v", "dit_ffn_1", "dit_ffn_2"))
                .taskType(TaskType.FEATURE_EXTRACTION)
                .build();
        runDiffusionAdapterFineTune("LyCORIS LoHa   ", diffLoha, flowBatches, 8e-3);

        // 3. LyCORIS LoKr (Kronecker Product Adaptation — compact style adapter)
        LokrConfig diffLokr = LokrConfig.builder()
                .dim(4)
                .factor(4)
                .alpha(1.0)
                .targetModules(Arrays.asList("cross_attn_q", "cross_attn_v", "dit_ffn_1", "dit_ffn_2"))
                .taskType(TaskType.FEATURE_EXTRACTION)
                .build();
        runDiffusionAdapterFineTune("LyCORIS LoKr   ", diffLokr, flowBatches, 3e-3);

        // Merge DreamBooth LoRA and run multi-step FlowMatchEulerScheduler denoising inference!
        SameDiff mergedDenoiser = loraDiff.mergeAndUnload();
        FlowMatchEulerScheduler scheduler = new FlowMatchEulerScheduler(null, 1.0);
        int numSteps = 8;
        float[] sigmas = scheduler.setTimesteps(numSteps);

        INDArray sample = Nd4j.randn(DataType.FLOAT, 1, LATENT_DIM);
        INDArray singleCond = Nd4j.ones(DataType.FLOAT, 1, COND_DIM).muli(0.5);
        INDArray prototype = buildConceptLatentPrototype(1);
        double distStart = sample.sub(prototype).norm2Number().doubleValue();

        for (int s = 0; s < numSteps; s++) {
            float tNorm = sigmas[s] / 1000.0f;
            Map<String, INDArray> feed = new HashMap<>();
            feed.put("noisy_latent", sample);
            feed.put("text_cond", singleCond);
            feed.put("timestep", Nd4j.valueArrayOf(new long[]{1, 1}, tNorm, DataType.FLOAT));
            INDArray vPred = mergedDenoiser.outputSingle(feed, "velocity_pred");
            sample = scheduler.step(vPred, s, sample);
        }
        double distEnd = sample.sub(prototype).norm2Number().doubleValue();
        System.out.printf("  Merged DreamBooth-LoRA 8-step FlowMatch sampling: L2 distance to concept %.4f -> %.4f%n%n",
                distStart, distEnd);
    }

    private static PeftModel runDiffusionAdapterFineTune(String label, PeftConfig config,
                                                         List<MultiDataSet> flowBatches, double lr) {
        SameDiff baseDenoiser = buildFlowMatchingDenoiser();
        PeftModel peft = PeftModel.fromPretrained(baseDenoiser, config);
        SameDiff model = peft.getModel();

        double initLoss = evalFlowLoss(model, flowBatches);
        MultiDataSetIterator iter = iteratorOf(flowBatches);
        model.setTrainingConfig(TrainingConfig.builder()
                .updater(new Adam(lr))
                .dataSetFeatureMapping("noisy_latent", "text_cond", "timestep")
                .dataSetLabelMapping("target_velocity")
                .build());
        for (int epoch = 0; epoch < 25; epoch++) {
            model.fit(iter, 1);
            iter.reset();
        }
        double endLoss = evalFlowLoss(model, flowBatches);

        System.out.printf("  [%s] trainable=%4d/%4d (%4.1f%%) | Flow-Matching velocity MSE %.4f -> %.4f%n",
                label, peft.getTrainableParameterCount(), peft.getTotalParameterCount(),
                peft.getTrainablePercentage(), initLoss, endLoss);
        return peft;
    }

    // -------------------------------------------------------------------------
    // Vision & Diffusion Model Builders
    // -------------------------------------------------------------------------

    private static SameDiff buildVisionClassifier(String tag) {
        SameDiff sd = SameDiff.create();
        SDVariable patches = sd.placeHolder("image_patches", DataType.FLOAT, -1, NUM_PATCHES, PATCH_DIM);
        SDVariable labels = sd.placeHolder("labels", DataType.FLOAT, -1, NUM_CLASSES);

        SDVariable wEmbed = sd.var("vision_backbone/patch_embed",
                Nd4j.randn(DataType.FLOAT, PATCH_DIM, HIDDEN_DIM).muli(0.18));
        SDVariable bEmbed = sd.var("vision_backbone/patch_bias", Nd4j.zeros(DataType.FLOAT, HIDDEN_DIM));
        SDVariable h = sd.nn().gelu(sd.mmul(patches, wEmbed).add(bEmbed));

        // Transformer-style gated projection + FFN over visual patches
        SDVariable wQ = sd.var("vision_backbone/attn_q",
                Nd4j.randn(DataType.FLOAT, HIDDEN_DIM, HIDDEN_DIM).muli(0.15));
        SDVariable wV = sd.var("vision_backbone/attn_v",
                Nd4j.randn(DataType.FLOAT, HIDDEN_DIM, HIDDEN_DIM).muli(0.15));
        SDVariable attnOut = h.add(sd.nn().sigmoid(sd.mmul(h, wQ)).mul(sd.mmul(h, wV)));

        SDVariable wFfn = sd.var("vision_backbone/ffn_up",
                Nd4j.randn(DataType.FLOAT, HIDDEN_DIM, HIDDEN_DIM).muli(0.15));
        SDVariable pooled = sd.nn().gelu(sd.mmul(attnOut, wFfn)).mean(false, 1); // [batch, HIDDEN_DIM]

        // Rank-2 pooled representation projection (ideal target for DoRA magnitude+direction)
        SDVariable wPoolProj = sd.var("vision_backbone/pooled_proj",
                Nd4j.randn(DataType.FLOAT, HIDDEN_DIM, HIDDEN_DIM).muli(0.15));
        SDVariable pooledFeat = pooled.add(sd.nn().gelu(sd.mmul(pooled, wPoolProj)));

        // Classification head
        SDVariable wHead = sd.var("head/cls_head",
                Nd4j.randn(DataType.FLOAT, HIDDEN_DIM, NUM_CLASSES).muli(0.18));
        SDVariable bHead = sd.var("head/cls_bias", Nd4j.zeros(DataType.FLOAT, NUM_CLASSES));
        SDVariable logits = sd.mmul(pooledFeat, wHead).add(bHead).rename("logits");

        sd.nn().softmax("probs", logits);
        sd.loss().softmaxCrossEntropy("loss", labels, logits, null);
        return sd;
    }

    private static SameDiff buildTinyVisionStudent() {
        SameDiff sd = SameDiff.create();
        SDVariable patches = sd.placeHolder("image_patches", DataType.FLOAT, -1, NUM_PATCHES, PATCH_DIM);
        SDVariable teacherLogits = sd.placeHolder("teacher_logits_target", DataType.FLOAT, -1, NUM_CLASSES);
        SDVariable labels = sd.placeHolder("labels", DataType.FLOAT, -1, NUM_CLASSES);

        SDVariable pooledRaw = patches.mean(false, 1); // [batch, PATCH_DIM]
        SDVariable w1 = sd.var("student/w1", Nd4j.randn(DataType.FLOAT, PATCH_DIM, 16).muli(0.2));
        SDVariable b1 = sd.var("student/b1", Nd4j.zeros(DataType.FLOAT, 16));
        SDVariable h = sd.nn().gelu(sd.mmul(pooledRaw, w1).add(b1));
        SDVariable w2 = sd.var("student/w2", Nd4j.randn(DataType.FLOAT, 16, NUM_CLASSES).muli(0.2));
        SDVariable sLogits = sd.mmul(h, w2).rename("s_logits");

        // Combined soft logit-matching + hard cross-entropy distillation loss
        SDVariable softLoss = sd.loss().meanSquaredError("kd_soft_loss", teacherLogits, sLogits, null);
        SDVariable hardLoss = sd.loss().softmaxCrossEntropy("kd_hard_loss", labels, sLogits, null);
        softLoss.mul(0.7).add(hardLoss.mul(0.3)).rename("kd_loss").markAsLoss();
        return sd;
    }

    private static SameDiff buildFlowMatchingDenoiser() {
        SameDiff sd = SameDiff.create();
        SDVariable noisyLatent = sd.placeHolder("noisy_latent", DataType.FLOAT, -1, LATENT_DIM);
        SDVariable textCond = sd.placeHolder("text_cond", DataType.FLOAT, -1, COND_DIM);
        SDVariable timestep = sd.placeHolder("timestep", DataType.FLOAT, -1, 1);
        SDVariable targetVelocity = sd.placeHolder("target_velocity", DataType.FLOAT, -1, LATENT_DIM);

        // Time + text conditioning projection into latent width
        SDVariable wTime = sd.var("cond/time_proj", Nd4j.randn(DataType.FLOAT, 1, LATENT_DIM).muli(0.2));
        SDVariable wCond = sd.var("cond/text_proj", Nd4j.randn(DataType.FLOAT, COND_DIM, LATENT_DIM).muli(0.2));
        SDVariable condEmbed = sd.mmul(timestep, wTime).add(sd.mmul(textCond, wCond));

        // DiT/UNet-style cross-conditioned residual block (LoRA / LoHa / LoKr targets)
        SDVariable x = noisyLatent.add(condEmbed);
        SDVariable wQ = sd.var("denoiser/cross_attn_q",
                Nd4j.randn(DataType.FLOAT, LATENT_DIM, LATENT_DIM).muli(0.15));
        SDVariable wV = sd.var("denoiser/cross_attn_v",
                Nd4j.randn(DataType.FLOAT, LATENT_DIM, LATENT_DIM).muli(0.15));
        SDVariable h1 = x.add(sd.nn().sigmoid(sd.mmul(x, wQ)).mul(sd.mmul(x, wV)));

        SDVariable wFfn1 = sd.var("denoiser/dit_ffn_1",
                Nd4j.randn(DataType.FLOAT, LATENT_DIM, LATENT_DIM).muli(0.15));
        SDVariable wFfn2 = sd.var("denoiser/dit_ffn_2",
                Nd4j.randn(DataType.FLOAT, LATENT_DIM, LATENT_DIM).muli(0.15));
        SDVariable vPred = sd.mmul(sd.nn().gelu(sd.mmul(h1, wFfn1)), wFfn2).rename("velocity_pred");

        sd.loss().meanSquaredError("flow_loss", targetVelocity, vPred, null);
        return sd;
    }

    // -------------------------------------------------------------------------
    // Synthetic Data & Eval Helpers
    // -------------------------------------------------------------------------

    private static INDArray buildSyntheticPatternDataset(int numSamples) {
        INDArray data = Nd4j.zeros(DataType.FLOAT, numSamples, NUM_PATCHES, PATCH_DIM);
        for (int s = 0; s < numSamples; s++) {
            int cls = s % NUM_CLASSES;
            for (int r = 0; r < 4; r++) {
                for (int c = 0; c < 4; c++) {
                    int p = r * 4 + c;
                    float intensity;
                    if (cls == 0) {
                        intensity = (r % 2 == 0) ? 1.0f : -0.8f;          // Horizontal stripes
                    } else if (cls == 1) {
                        intensity = (c % 2 == 0) ? 1.0f : -0.8f;          // Vertical stripes
                    } else if (cls == 2) {
                        intensity = ((r + c) % 2 == 0) ? 1.0f : -0.8f;    // Checkerboard
                    } else {
                        intensity = (r >= 1 && r <= 2 && c >= 1 && c <= 2) ? 1.2f : -0.4f; // Center blob
                    }
                    for (int d = 0; d < PATCH_DIM; d++) {
                        // Modulate RGB channels slightly per class for realistic color+spatial structure
                        float chWeight = (d % 3 == cls % 3) ? 1.1f : 0.6f;
                        data.putScalar(new int[]{s, p, d}, intensity * chWeight);
                    }
                }
            }
        }
        return data.addi(Nd4j.randn(DataType.FLOAT, numSamples, NUM_PATCHES, PATCH_DIM).muli(0.15));
    }

    private static INDArray buildSyntheticPatternLabels(int numSamples) {
        INDArray labels = Nd4j.zeros(DataType.FLOAT, numSamples, NUM_CLASSES);
        for (int s = 0; s < numSamples; s++) {
            labels.putScalar(new int[]{s, s % NUM_CLASSES}, 1.0f);
        }
        return labels;
    }

    private static INDArray buildConceptLatentPrototype(int batch) {
        INDArray proto = Nd4j.zeros(DataType.FLOAT, batch, LATENT_DIM);
        for (int b = 0; b < batch; b++) {
            for (int d = 0; d < LATENT_DIM; d++) {
                proto.putScalar(new int[]{b, d}, (float) Math.sin((d + 1) * 0.45) * 1.2f);
            }
        }
        return proto;
    }

    private static void fitVisionClassifier(SameDiff sd, INDArray x, INDArray y, int epochs, double lr) {
        MultiDataSetIterator iter = new SingletonMultiDataSetIterator(
                new MultiDataSet(new INDArray[]{x}, new INDArray[]{y}));
        sd.setTrainingConfig(TrainingConfig.builder()
                .updater(Adam.builder()
                        .learningRateSchedule(CosineWarmupSchedule.fromRatio(lr, lr * 0.1, 0.1, epochs))
                        .build())
                .dataSetFeatureMapping("image_patches")
                .dataSetLabelMapping("labels")
                .build());
        for (int e = 0; e < epochs; e++) {
            sd.fit(iter, 1);
            iter.reset();
        }
    }

    private static double evalClassifierLoss(SameDiff sd, INDArray x, INDArray y) {
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("image_patches", x);
        feed.put("labels", y);
        return sd.outputSingle(feed, "loss").getDouble(0);
    }

    private static double evalClassifierAccuracy(SameDiff sd, INDArray x, INDArray y) {
        String logitName = sd.hasVariable("logits") ? "logits" : "s_logits";
        INDArray logits = sd.outputSingle(Collections.singletonMap("image_patches", x), logitName);
        INDArray preds = logits.argMax(1);
        INDArray truth = y.argMax(1);
        int correct = 0;
        for (int i = 0; i < x.size(0); i++) {
            if (preds.getLong(i) == truth.getLong(i)) {
                correct++;
            }
        }
        return (double) correct / x.size(0);
    }

    private static double evalFlowLoss(SameDiff sd, List<MultiDataSet> batches) {
        double sum = 0.0;
        for (MultiDataSet b : batches) {
            Map<String, INDArray> feed = new HashMap<>();
            feed.put("noisy_latent", b.getFeatures(0));
            feed.put("text_cond", b.getFeatures(1));
            feed.put("timestep", b.getFeatures(2));
            feed.put("target_velocity", b.getLabels(0));
            sum += sd.outputSingle(feed, "flow_loss").getDouble(0);
        }
        return sum / batches.size();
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

    private static void markTrainableInputsMutable(SameDiff sd) {
        List<String> mutable = new ArrayList<>();
        for (SDVariable v : sd.variables()) {
            if (v.getVariableType() == VariableType.VARIABLE) {
                mutable.add(v.name());
            }
        }
        sd.markDynamicShapePlanInputsMutable(mutable);
    }

    private static long countTrainableParams(SameDiff sd) {
        long total = 0;
        for (SDVariable v : sd.variables()) {
            if (v.getVariableType() == VariableType.VARIABLE && v.getArr() != null) {
                total += v.getArr().length();
            }
        }
        return total;
    }

    private static long countAllWeightParams(SameDiff sd) {
        long total = 0;
        for (SDVariable v : sd.variables()) {
            if ((v.getVariableType() == VariableType.VARIABLE || v.getVariableType() == VariableType.CONSTANT)
                    && v.getArr() != null
                    && (v.name().startsWith("vision_backbone/") || v.name().startsWith("head/"))) {
                total += v.getArr().length();
            }
        }
        return total;
    }
}
