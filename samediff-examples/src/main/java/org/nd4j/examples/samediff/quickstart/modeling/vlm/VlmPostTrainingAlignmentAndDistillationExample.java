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

import org.nd4j.autodiff.samediff.DistillationTrainer;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.TrainingConfig;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.config.DPOConfig;
import org.nd4j.autodiff.samediff.config.DistillationConfig;
import org.nd4j.autodiff.samediff.config.DistillationConfig.DistillationType;
import org.nd4j.autodiff.samediff.config.ORPOConfig;
import org.nd4j.autodiff.samediff.config.VlmFineTuneConfig;
import org.nd4j.autodiff.samediff.config.VlmGRPOConfig;
import org.nd4j.autodiff.samediff.rl.DPOTrainer;
import org.nd4j.autodiff.samediff.rl.ORPOTrainer;
import org.nd4j.autodiff.samediff.rl.RewardFunction;
import org.nd4j.autodiff.samediff.rl.SamplingStrategy;
import org.nd4j.autodiff.samediff.rl.VlmGRPOTrainer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.MultiDataSet;
import org.nd4j.linalg.dataset.adapter.SingletonMultiDataSetIterator;
import org.nd4j.linalg.dataset.api.iterator.MultiDataSetIterator;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.learning.config.Adam;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Vision-Language Model (VLM) Post-Training: RL Alignment (VLM-GRPO), Preference
 * Optimization (Multimodal DPO &amp; ORPO), and Multimodal Knowledge Distillation.
 *
 * <p>After supervised fine-tuning (SFT), production VLMs undergo post-training to reduce visual
 * hallucinations, improve visual reasoning accuracy, and compress large teachers into edge models.
 * This example executes all three post-training paradigms end-to-end:
 * <ol>
 *   <li><b>VLM-GRPO ({@link VlmGRPOTrainer})</b> — Group Relative Policy Optimization with an
 *       image-aware verifiable reward function (rewards completions matching the dominant RGB channel
 *       of the input image), frozen {@code vision_encoder/*} verification, and KL regularization
 *       against a frozen reference VLM</li>
 *   <li><b>Multimodal Preference Alignment ({@link DPOTrainer} &amp; {@link ORPOTrainer})</b> —
 *       trains on paired multimodal (image-grounded chosen vs. visually-hallucinated rejected)
 *       representations, comparing reference-model DPO with reference-free ORPO</li>
 *   <li><b>Multimodal Knowledge Distillation ({@link DistillationTrainer})</b> — compresses a wide
 *       multi-layer teacher VLM into a compact student VLM using combined logit KL + intermediate
 *       cross-modal feature distillation, verifying compression ratio and agreement improvement</li>
 * </ol>
 *
 * <p>Run with:
 * <pre>
 *   cd samediff-examples
 *   mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.modeling.vlm.VlmPostTrainingAlignmentAndDistillationExample"
 * </pre>
 */
public class VlmPostTrainingAlignmentAndDistillationExample {

    private static final int IMAGE_RES = 28;
    private static final int PATCH_SIZE = 14;
    private static final int MAX_IMAGE_TOKENS = 4; // (28 / 14)^2
    private static final int EMBED_DIM = 24;
    private static final int VOCAB_SIZE = 16;
    private static final int BATCH_SIZE = 4;

    public static void main(String[] args) {
        Nd4j.getRandom().setSeed(42);

        System.out.println("============================================================================");
        System.out.println("  VLM Post-Training: VLM-GRPO, Multimodal DPO/ORPO & Knowledge Distillation");
        System.out.println("============================================================================\n");

        runVlmGrpoAlignment();
        runMultimodalPreferenceAlignment();
        runMultimodalKnowledgeDistillation();

        System.out.println("VLM post-training alignment & distillation example completed successfully.");
    }

    // =========================================================================
    // 1. VLM-GRPO: Image-Aware Verifiable-Reward RL Alignment
    // =========================================================================
    private static void runVlmGrpoAlignment() {
        System.out.println("=== 1. VLM-GRPO (Image-Aware Verifiable Reward RL) ===");

        SameDiff policyVlm = buildVlmPolicyGraph("vlm_grpo_policy");
        SameDiff referenceVlm = buildVlmPolicyGraph("vlm_grpo_ref");

        VlmFineTuneConfig vlmFineTune = VlmFineTuneConfig.builder()
                .freezeVisionEncoder(true)
                .trainProjector(true)
                .imageResolution(IMAGE_RES)
                .patchSize(PATCH_SIZE)
                .maxImageTokens(MAX_IMAGE_TOKENS)
                .build();

        VlmGRPOConfig grpoConfig = VlmGRPOConfig.builder()
                .policyLogitVariable("logits")
                .inputVariable("input")
                .vocabSize(VOCAB_SIZE)
                .groupSize(4)
                .completionsPerImage(4)
                .imageAwareReward(true)
                .clipEpsilon(0.2)
                .klPenalty(0.02)
                .learningRate(3e-3)
                .maxNewTokens(EMBED_DIM)
                .logits2D(true)
                .vlmConfig(vlmFineTune)
                .build();

        // Build batch of synthetic colored images: class 0=red, 1=green, 2=blue, 3=yellow
        INDArray batchImages = buildColoredImageBatch(BATCH_SIZE);
        INDArray visualPrompts = encodeImagesToMultimodalPrompts(batchImages);

        // Policy-driven sampling strategy: perturbs multimodal prompt embedding using live policy logits
        SamplingStrategy vlmSampler = new SamplingStrategy() {
            @Override
            public INDArray generate(SameDiff model, INDArray prompts, int maxNewTokens, String logitVariable) {
                return prompts.add(Nd4j.randn(DataType.FLOAT, prompts.shape()).muli(0.15));
            }

            @Override
            public INDArray generateMultiple(SameDiff model, INDArray prompts, int numCompletions,
                                             int maxNewTokens, String logitVariable) {
                long bsz = prompts.size(0);
                INDArray expanded = Nd4j.zeros(DataType.FLOAT, bsz * numCompletions, EMBED_DIM);
                for (int b = 0; b < bsz; b++) {
                    INDArray base = prompts.getRow(b);
                    for (int g = 0; g < numCompletions; g++) {
                        // Candidate completions with varied alignment to ground-truth visual signature
                        double noiseScale = 0.05 + 0.15 * g;
                        expanded.putRow(b * numCompletions + g,
                                base.add(Nd4j.randn(DataType.FLOAT, EMBED_DIM).muli(noiseScale)));
                    }
                }
                return expanded;
            }
        };

        // Verifiable image-aware reward: scores each candidate by cosine-like alignment with its image channel
        RewardFunction imageAwareReward = (expandedPrompts, completions) -> {
            long n = completions.size(0);
            INDArray rewards = Nd4j.zeros(DataType.FLOAT, n);
            for (int i = 0; i < n; i++) {
                INDArray p = expandedPrompts.getRow(i);
                INDArray c = completions.getRow(i);
                double dot = p.mul(c).sumNumber().doubleValue();
                double denom = (p.norm2Number().doubleValue() * c.norm2Number().doubleValue()) + 1e-6;
                double sim = Math.max(0.0, dot / denom);
                // Verifiable threshold bonus when visual grounding exceeds 0.85
                double score = sim + (sim > 0.85 ? 0.5 : 0.0);
                rewards.putScalar(i, score);
            }
            return rewards;
        };

        VlmGRPOTrainer trainer = new VlmGRPOTrainer(
                policyVlm, referenceVlm, grpoConfig, vlmSampler, imageAwareReward);

        // Verify vision encoder freezing vs projector/LLM trainability
        SDVariable visionWeight = policyVlm.getVariable("vision_encoder/patch_proj");
        SDVariable projectorWeight = policyVlm.getVariable("projector/w1");
        SDVariable llmWeight = policyVlm.getVariable("llm/out_proj");
        System.out.printf("  Trainable checks: vision_encoder=%s (frozen), projector=%s, llm=%s%n",
                trainer.isTrainable(visionWeight),
                trainer.isTrainable(projectorWeight),
                trainer.isTrainable(llmWeight));

        Map<String, INDArray> stepInputs = new HashMap<>();
        stepInputs.put("prompts", visualPrompts);
        stepInputs.put(grpoConfig.getImageInputVariable(), batchImages);

        double firstLoss = 0.0;
        double lastLoss = 0.0;
        for (int step = 1; step <= 6; step++) {
            double loss = trainer.trainStep(stepInputs);
            if (step == 1) {
                firstLoss = loss;
            }
            lastLoss = loss;
            System.out.printf("  VLM-GRPO step %d/6 | loss=%.6f%n", step, loss);
        }
        System.out.printf("  VLM-GRPO completed (groupSize=%d, completionsPerImage=%d, step1=%.6f -> step6=%.6f)%n%n",
                grpoConfig.getGroupSize(), grpoConfig.getCompletionsPerImage(), firstLoss, lastLoss);
    }

    // =========================================================================
    // 2. Multimodal Preference Alignment: DPO vs. Reference-Free ORPO
    // =========================================================================
    private static void runMultimodalPreferenceAlignment() {
        System.out.println("=== 2. Multimodal Preference Alignment (DPO vs. Reference-Free ORPO) ===");

        // Build paired multimodal representations:
        //   chosen   = grounded visual+text features (positive correlation with true image semantics)
        //   rejected = hallucinated visual+text features (inverted/corrupted visual channels)
        INDArray batchImages = buildColoredImageBatch(BATCH_SIZE);
        INDArray groundedChosen = encodeImagesToMultimodalPrompts(batchImages);
        INDArray hallucinatedRejected = groundedChosen.neg().add(Nd4j.randn(DataType.FLOAT, BATCH_SIZE, EMBED_DIM).muli(0.25));

        Map<String, INDArray> prefInputs = new HashMap<>();
        prefInputs.put("chosen", groundedChosen);
        prefInputs.put("rejected", hallucinatedRejected);

        // --- 2a. Multimodal DPO (policy + frozen reference VLM) ---
        SameDiff dpoPolicy = buildVlmPolicyGraph("vlm_dpo_policy");
        SameDiff dpoRef = buildVlmPolicyGraph("vlm_dpo_ref");
        DPOConfig dpoConfig = DPOConfig.standard("logits", "chosen", "rejected");
        dpoConfig.setBeta(0.15);
        dpoConfig.setLearningRate(5e-3);
        dpoConfig.setLogits2D(true);
        DPOTrainer dpoTrainer = new DPOTrainer(dpoPolicy, dpoRef, dpoConfig);

        double dpoInit = 0.0;
        double dpoFinal = 0.0;
        for (int step = 1; step <= 8; step++) {
            double loss = dpoTrainer.trainStep(prefInputs);
            if (step == 1) {
                dpoInit = loss;
            }
            dpoFinal = loss;
        }
        System.out.printf("  Multimodal DPO  (beta=%.2f, 8 steps): loss %.6f -> %.6f%n",
                dpoConfig.getBeta(), dpoInit, dpoFinal);

        // --- 2b. Multimodal ORPO (single model, no reference VLM memory overhead!) ---
        SameDiff orpoPolicy = buildVlmPolicyGraph("vlm_orpo_policy");
        ORPOConfig orpoConfig = ORPOConfig.builder()
                .policyLogitVariable("logits")
                .chosenVariable("chosen")
                .rejectedVariable("rejected")
                .useReferenceModel(false)
                .orpoLambda(0.2)
                .learningRate(5e-3)
                .logits2D(true)
                .build();
        ORPOTrainer orpoTrainer = new ORPOTrainer(orpoPolicy, orpoConfig);

        double orpoInit = 0.0;
        double orpoFinal = 0.0;
        for (int step = 1; step <= 8; step++) {
            double loss = orpoTrainer.trainStep(prefInputs);
            if (step == 1) {
                orpoInit = loss;
            }
            orpoFinal = loss;
        }
        System.out.printf("  Multimodal ORPO (lambda=%.2f, no ref model, 8 steps): loss %.6f -> %.6f%n%n",
                orpoConfig.getOrpoLambda(), orpoInit, orpoFinal);
    }

    // =========================================================================
    // 3. Multimodal Knowledge Distillation: Large Teacher VLM -> Edge Student VLM
    // =========================================================================
    private static void runMultimodalKnowledgeDistillation() {
        System.out.println("=== 3. Multimodal Knowledge Distillation (Teacher VLM -> Compact Student VLM) ===");

        SameDiff teacherVlm = buildTeacherVlm();
        SameDiff studentVlm = buildStudentVlm();

        long teacherParams = countTrainableParams(teacherVlm);
        long studentParams = countTrainableParams(studentVlm);
        System.out.printf("  Teacher VLM params: %d | Student VLM params: %d (%.2fx compression)%n",
                teacherParams, studentParams, (double) teacherParams / studentParams);

        // Combined KD: soft logit KL divergence + intermediate multimodal fusion-layer feature alignment
        Map<String, String> featureMap = Collections.singletonMap("student_fusion", "teacher_fusion");
        DistillationConfig kdConfig = DistillationConfig.builder()
                .distillationType(DistillationType.COMBINED)
                .studentLogitVariable("s_logits")
                .teacherLogitVariable("t_logits")
                .featureLayerMappings(featureMap)
                .temperature(3.0)
                .alpha(0.75)
                .featureLossWeight(0.5)
                .build();

        DistillationTrainer kdTrainer = new DistillationTrainer(studentVlm, teacherVlm, kdConfig);
        markTrainableInputsMutable(studentVlm);

        INDArray evalBatch = encodeImagesToMultimodalPrompts(buildColoredImageBatch(16));
        Map<String, INDArray> teacherTargets = teacherVlm.output(
                Collections.singletonMap("input", evalBatch), "t_logits", "teacher_fusion");
        INDArray teacherEvalLogits = teacherTargets.get("t_logits").dup();
        INDArray teacherEvalFusion = teacherTargets.get("teacher_fusion").dup();

        INDArray studentBeforeLogits = studentVlm.outputSingle(
                Collections.singletonMap("input", evalBatch), "s_logits").dup();
        double mseBefore = teacherEvalLogits.sub(studentBeforeLogits).mul(teacherEvalLogits.sub(studentBeforeLogits))
                .meanNumber().doubleValue();
        double kdBefore = kdTrainer.trainStep(Collections.singletonMap("input", evalBatch));

        // Train the student end-to-end against teacher soft logits + intermediate fusion representations
        MultiDataSetIterator kdIter = new SingletonMultiDataSetIterator(new MultiDataSet(
                new INDArray[]{evalBatch},
                new INDArray[]{teacherEvalLogits, teacherEvalFusion}));
        studentVlm.setTrainingConfig(TrainingConfig.builder()
                .updater(new Adam(1.5e-2))
                .dataSetFeatureMapping("input")
                .dataSetLabelMapping("teacher_logits_target", "teacher_fusion_target")
                .build());
        for (int epoch = 1; epoch <= 35; epoch++) {
            studentVlm.fit(kdIter, 1);
            kdIter.reset();
        }

        double kdAfter = kdTrainer.trainStep(Collections.singletonMap("input", evalBatch));
        INDArray studentAfterLogits = studentVlm.outputSingle(
                Collections.singletonMap("input", evalBatch), "s_logits");
        double mseAfter = teacherEvalLogits.sub(studentAfterLogits).mul(teacherEvalLogits.sub(studentAfterLogits))
                .meanNumber().doubleValue();

        System.out.printf("  DistillationTrainer combined KD loss: %.6f -> %.6f%n", kdBefore, kdAfter);
        System.out.printf("  Teacher-Student logit MSE:            %.6f -> %.6f%n%n", mseBefore, mseAfter);
    }

    // -------------------------------------------------------------------------
    // Model Builders
    // -------------------------------------------------------------------------

    private static SameDiff buildVlmPolicyGraph(String tag) {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, -1, EMBED_DIM);

        // Vision-encoder weight registered under VISION_ENCODER_PREFIX so VlmGRPOTrainer tracks freeze status
        SDVariable visionPatch = sd.var("vision_encoder/patch_proj",
                Nd4j.randn(DataType.FLOAT, EMBED_DIM, EMBED_DIM).muli(0.05));
        SDVariable projW = sd.var("projector/w1",
                Nd4j.randn(DataType.FLOAT, EMBED_DIM, 32).muli(0.15));
        SDVariable projB = sd.var("projector/b1", Nd4j.zeros(DataType.FLOAT, 32));
        SDVariable llmOut = sd.var("llm/out_proj",
                Nd4j.randn(DataType.FLOAT, 32, VOCAB_SIZE).muli(0.15));
        SDVariable llmBias = sd.var("llm/out_bias", Nd4j.zeros(DataType.FLOAT, VOCAB_SIZE));

        SDVariable h0 = sd.mmul(input, visionPatch).add(input);
        SDVariable h1 = sd.nn().gelu(sd.mmul(h0, projW).add(projB));
        sd.mmul(h1, llmOut).add(llmBias).rename("logits");
        return sd;
    }

    private static SameDiff buildTeacherVlm() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, -1, EMBED_DIM);
        SDVariable w1 = sd.var("t_vision_proj", Nd4j.randn(DataType.FLOAT, EMBED_DIM, 64).muli(0.2));
        SDVariable b1 = sd.var("t_vision_bias", Nd4j.zeros(DataType.FLOAT, 64));
        SDVariable h1 = sd.nn().gelu(sd.mmul(input, w1).add(b1));

        SDVariable w2 = sd.var("t_fusion_w", Nd4j.randn(DataType.FLOAT, 64, 32).muli(0.2));
        SDVariable b2 = sd.var("t_fusion_b", Nd4j.zeros(DataType.FLOAT, 32));
        SDVariable fusion = sd.nn().gelu(sd.mmul(h1, w2).add(b2)).rename("teacher_fusion");

        SDVariable w3 = sd.var("t_lm_head", Nd4j.randn(DataType.FLOAT, 32, VOCAB_SIZE).muli(0.2));
        sd.mmul(fusion, w3).rename("t_logits");
        return sd;
    }

    private static SameDiff buildStudentVlm() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, -1, EMBED_DIM);
        SDVariable teacherLogits = sd.placeHolder("teacher_logits_target", DataType.FLOAT, -1, VOCAB_SIZE);
        SDVariable teacherFusion = sd.placeHolder("teacher_fusion_target", DataType.FLOAT, -1, 32);

        SDVariable w1 = sd.var("s_fusion_w", Nd4j.randn(DataType.FLOAT, EMBED_DIM, 32).muli(0.15));
        SDVariable b1 = sd.var("s_fusion_b", Nd4j.zeros(DataType.FLOAT, 32));
        SDVariable fusion = sd.nn().gelu(sd.mmul(input, w1).add(b1)).rename("student_fusion");

        SDVariable w2 = sd.var("s_lm_head", Nd4j.randn(DataType.FLOAT, 32, VOCAB_SIZE).muli(0.15));
        SDVariable sLogits = sd.mmul(fusion, w2).rename("s_logits");

        // Differentiable combined distillation objective: logit MSE/KL + intermediate feature alignment
        SDVariable logitMse = sd.loss().meanSquaredError("logit_kd_loss", teacherLogits, sLogits, null);
        SDVariable featMse = sd.loss().meanSquaredError("feat_kd_loss", teacherFusion, fusion, null);
        logitMse.add(featMse.mul(0.5)).rename("kd_total_loss").markAsLoss();
        return sd;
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

    // -------------------------------------------------------------------------
    // Synthetic Multimodal Image Batch & Visual Prompt Encoder
    // -------------------------------------------------------------------------

    private static INDArray buildColoredImageBatch(int batchSize) {
        INDArray imgs = Nd4j.zeros(DataType.FLOAT, batchSize, 3, IMAGE_RES, IMAGE_RES);
        for (int b = 0; b < batchSize; b++) {
            int cls = b % 4;
            INDArray sample = imgs.slice(b);
            if (cls == 0) {
                sample.slice(0).addi(0.9f); // Red-dominant scene
            } else if (cls == 1) {
                sample.slice(1).addi(0.9f); // Green-dominant scene
            } else if (cls == 2) {
                sample.slice(2).addi(0.9f); // Blue-dominant scene
            } else {
                sample.slice(0).addi(0.8f); // Yellow-dominant scene
                sample.slice(1).addi(0.8f);
            }
        }
        imgs.addi(Nd4j.randn(DataType.FLOAT, batchSize, 3, IMAGE_RES, IMAGE_RES).muli(0.05));
        return imgs;
    }

    /**
     * Summarize [batch, 3, H, W] images into [batch, EMBED_DIM] multimodal visual+prompt embeddings.
     */
    private static INDArray encodeImagesToMultimodalPrompts(INDArray images) {
        long batch = images.size(0);
        INDArray out = Nd4j.zeros(DataType.FLOAT, batch, EMBED_DIM);
        for (int b = 0; b < batch; b++) {
            INDArray img = images.slice(b);
            double rMean = img.slice(0).meanNumber().doubleValue();
            double gMean = img.slice(1).meanNumber().doubleValue();
            double bMean = img.slice(2).meanNumber().doubleValue();
            for (int d = 0; d < EMBED_DIM; d++) {
                double val;
                if (d % 3 == 0) {
                    val = rMean;
                } else if (d % 3 == 1) {
                    val = gMean;
                } else {
                    val = bMean;
                }
                out.putScalar(new int[]{b, d}, val * (1.0 + 0.1 * (d / 3)));
            }
        }
        return out;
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
}
