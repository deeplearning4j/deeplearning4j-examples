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

package org.nd4j.examples.samediff.quickstart.modeling.multimodal;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.TrainingConfig;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.config.LoraConfig;
import org.nd4j.autodiff.samediff.config.ORPOConfig;
import org.nd4j.autodiff.samediff.config.TaskType;
import org.nd4j.autodiff.samediff.config.TtsFineTuneConfig;
import org.nd4j.autodiff.samediff.peft.PeftModel;
import org.nd4j.autodiff.samediff.rl.ORPOTrainer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.MultiDataSet;
import org.nd4j.linalg.dataset.adapter.SingletonMultiDataSetIterator;
import org.nd4j.linalg.dataset.api.iterator.MultiDataSetIterator;
import org.nd4j.linalg.dataset.curation.audio.AudioDataProcessor;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.schedule.CosineWarmupSchedule;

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
 * Tri-Modal (Audio + Image + Text) Omni-Model Fine-Tuning — Selective Modality Freezing,
 * Per-Modality LoRA Adapters, Joint Multi-Modal LoRA &amp; Cross-Modal Preference Alignment.
 *
 * <p>Modern omni-modal models (such as Qwen2.5-Omni or Gemini-style architectures) ingest vision
 * patches, audio mel-spectrograms, and text embeddings into a shared cross-modal fusion backbone.
 * Fine-tuning them safely requires controlling which modality towers update. This example builds
 * a unified 3-modality SameDiff graph and runs 4 real fine-tuning workflows end-to-end:
 * <ol>
 *   <li><b>Stage 1 — Cross-Modal Projector Alignment Only</b>: freezes {@code vision_encoder/*},
 *       {@code audio_encoder/*}, and {@code fusion_decoder/*}; trains ONLY {@code vision_projector/*}
 *       and {@code audio_projector/*} to align modalities into the shared fusion space</li>
 *   <li><b>Stage 2 — Audio-Only Targeted LoRA Adaptation</b>: freezes the vision tower and fusion
 *       decoder while attaching LoRA adapters strictly to {@code audio_encoder/*} and
 *       {@code audio_projector/*} — adapting to a new acoustic domain with verified zero drift on
 *       vision weights</li>
 *   <li><b>Stage 3 — Joint Tri-Modal LoRA (Vision + Audio + Fusion)</b>: attaches LoRA across all
 *       three modalities simultaneously, saves the adapter checkpoint via {@link PeftModel#saveAdapter},
 *       reloads it with {@link PeftModel#fromPretrained(SameDiff, File)}, and verifies
 *       {@link PeftModel#mergeAndUnload()} numerical equivalence</li>
 *   <li><b>Stage 4 — Full Tri-Modal Fine-Tuning + Reference-Free ORPO Preference Alignment</b>:
 *       unfreezes every modality tower for full end-to-end training, then aligns fused
 *       audio+image+text preferences with {@link ORPOTrainer} (no separate reference model needed)</li>
 * </ol>
 *
 * <p>Run with:
 * <pre>
 *   cd samediff-examples
 *   mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.modeling.multimodal.OmniMultimodalFineTuningExample"
 * </pre>
 */
public class OmniMultimodalFineTuningExample {

    private static final int NUM_PATCHES = 8;
    private static final int PATCH_DIM = 12;
    private static final int NUM_MELS = 32;
    private static final int SAMPLE_RATE = 16000;
    private static final int AUDIO_SAMPLES = 3200; // 0.20s audio snippet
    private static final int TEXT_DIM = 24;
    private static final int FUSION_DIM = 32;
    private static final int NUM_SCENES = 4;       // 4 joint audio-visual-text event classes

    private static final class TriModalBatch {
        final INDArray visionPatches;  // [N, NUM_PATCHES, PATCH_DIM]
        final INDArray audioMels;      // [N, NUM_MELS, frames]
        final INDArray textEmbeds;     // [N, TEXT_DIM]
        final INDArray labels;         // [N, NUM_SCENES]

        TriModalBatch(INDArray visionPatches, INDArray audioMels, INDArray textEmbeds, INDArray labels) {
            this.visionPatches = visionPatches;
            this.audioMels = audioMels;
            this.textEmbeds = textEmbeds;
            this.labels = labels;
        }
    }

    public static void main(String[] args) throws IOException {
        Nd4j.getRandom().setSeed(42);

        System.out.println("==========================================================================");
        System.out.println("  Omni-Modal (Audio + Image + Text) Fine-Tuning — Live Training Suite");
        System.out.println("==========================================================================\n");

        TtsFineTuneConfig audioCfg = TtsFineTuneConfig.builder()
                .sampleRate(SAMPLE_RATE)
                .numMelBins(NUM_MELS)
                .fftSize(400)
                .winLength(400)
                .hopLength(160)
                .build();
        AudioDataProcessor audioProcessor = new AudioDataProcessor(audioCfg);

        TriModalBatch train = buildTriModalDataset(audioProcessor, 32, 0.12);
        TriModalBatch val = buildTriModalDataset(audioProcessor, 16, 0.15);
        int audioFrames = (int) train.audioMels.size(2);

        System.out.printf("  Tri-modal batch shapes: vision=%s, audio=%s, text=%s, labels=%s%n%n",
                Arrays.toString(train.visionPatches.shape()),
                Arrays.toString(train.audioMels.shape()),
                Arrays.toString(train.textEmbeds.shape()),
                Arrays.toString(train.labels.shape()));

        // Stage 1: Cross-Modal Projector Alignment Only
        runProjectorAlignmentOnly(audioFrames, train, val);

        // Stage 2: Audio-Modality Targeted LoRA Only (Zero Drift on Vision Tower)
        runAudioModalityTargetedLora(audioFrames, train, val);

        // Stage 3: Joint Tri-Modal LoRA + Save/Reload + Merge Parity
        runJointTriModalLoraWithReloadAndMerge(audioFrames, train, val);

        // Stage 4: Full Tri-Modal Fine-Tune + Reference-Free ORPO Preference Alignment
        runFullFineTuneAndOrpoAlignment(audioFrames, train, val);

        System.out.println("Omni-modal (audio + image + text) fine-tuning example completed successfully.");
    }

    // =========================================================================
    // Stage 1: Cross-Modal Projector Alignment Only
    // =========================================================================
    private static void runProjectorAlignmentOnly(int audioFrames, TriModalBatch train, TriModalBatch val) {
        System.out.println("=== 1. Stage 1: Cross-Modal Projector Alignment Only (Vision+Audio+Fusion Frozen) ===");
        SameDiff model = buildOmniModel(audioFrames);

        List<String> toFreeze = new ArrayList<>();
        for (SDVariable v : model.variables()) {
            if (v.getVariableType() == VariableType.VARIABLE
                    && !v.name().startsWith("vision_projector/")
                    && !v.name().startsWith("audio_projector/")) {
                toFreeze.add(v.name());
            }
        }
        model.freezeVariables(toFreeze);

        INDArray visionWBefore = model.getVariable("vision_encoder/patch_w").getArr().dup();
        INDArray audioWBefore = model.getVariable("audio_encoder/mel_w").getArr().dup();

        double initLoss = evalLoss(model, val);
        fitOmni(model, train, 25, 1.5e-2);
        double endLoss = evalLoss(model, val);
        double acc = evalAccuracy(model, val);

        double visionDrift = model.getVariable("vision_encoder/patch_w").getArr()
                .sub(visionWBefore).amaxNumber().doubleValue();
        double audioDrift = model.getVariable("audio_encoder/mel_w").getArr()
                .sub(audioWBefore).amaxNumber().doubleValue();

        System.out.printf("  Trainable=%d/%d (projectors only) | valLoss %.4f -> %.4f | valAcc=%.1f%%%n",
                countTrainableParams(model), countAllWeightParams(model), initLoss, endLoss, acc * 100.0);
        System.out.printf("  Frozen tower drift: vision=%.2e, audio=%.2e%n%n", visionDrift, audioDrift);
    }

    // =========================================================================
    // Stage 2: Audio-Modality Targeted LoRA Only (Preserve Vision & Text)
    // =========================================================================
    private static void runAudioModalityTargetedLora(int audioFrames, TriModalBatch train, TriModalBatch val) {
        System.out.println("=== 2. Stage 2: Audio-Modality Targeted LoRA (Vision & Fusion Frozen) ===");
        SameDiff base = buildOmniModel(audioFrames);

        LoraConfig audioOnlyLora = LoraConfig.builder()
                .r(4)
                .loraAlpha(8)
                .loraDropout(0.0)
                .targetModules(Arrays.asList("audio_encoder/mel_w", "audio_projector/w"))
                .taskType(TaskType.FEATURE_EXTRACTION)
                .build();

        PeftModel peft = PeftModel.fromPretrained(base, audioOnlyLora);
        SameDiff model = peft.getModel();
        markTrainableInputsMutable(model);

        INDArray visionWBefore = model.getVariable("vision_encoder/patch_w").getArr().dup();
        INDArray fusionWBefore = model.getVariable("fusion_decoder/gate_w").getArr().dup();

        double initLoss = evalLoss(model, val);
        fitOmni(model, train, 25, 2e-2);
        double endLoss = evalLoss(model, val);
        double acc = evalAccuracy(model, val);

        double visionDrift = model.getVariable("vision_encoder/patch_w").getArr()
                .sub(visionWBefore).amaxNumber().doubleValue();
        double fusionDrift = model.getVariable("fusion_decoder/gate_w").getArr()
                .sub(fusionWBefore).amaxNumber().doubleValue();

        System.out.printf("  Audio-only LoRA trainable=%d/%d (%.1f%%) | valLoss %.4f -> %.4f | valAcc=%.1f%%%n",
                peft.getTrainableParameterCount(), peft.getTotalParameterCount(),
                peft.getTrainablePercentage(), initLoss, endLoss, acc * 100.0);
        System.out.printf("  Untouched modality drift: vision_encoder=%.2e, fusion_decoder=%.2e%n%n",
                visionDrift, fusionDrift);
    }

    // =========================================================================
    // Stage 3: Joint Tri-Modal LoRA + Save/Reload + Merge Parity
    // =========================================================================
    private static void runJointTriModalLoraWithReloadAndMerge(int audioFrames,
                                                               TriModalBatch train, TriModalBatch val)
            throws IOException {
        System.out.println("=== 3. Stage 3: Joint Tri-Modal LoRA (Vision + Audio + Fusion + Reload/Merge) ===");
        SameDiff base = buildOmniModel(audioFrames);
        SameDiff freshBaseForReload = base.dup();

        LoraConfig triModalLora = LoraConfig.builder()
                .r(4)
                .loraAlpha(8)
                .loraDropout(0.0)
                .targetModules(Arrays.asList(
                        "vision_encoder/patch_w",
                        "audio_encoder/mel_w",
                        "vision_projector/w",
                        "audio_projector/w",
                        "fusion_decoder/gate_w",
                        "fusion_decoder/out_w"))
                .taskType(TaskType.FEATURE_EXTRACTION)
                .build();

        PeftModel peft = PeftModel.fromPretrained(base, triModalLora);
        SameDiff model = peft.getModel();
        markTrainableInputsMutable(model);

        double initLoss = evalLoss(model, val);
        fitOmni(model, train, 25, 1.5e-2);
        double endLoss = evalLoss(model, val);
        double acc = evalAccuracy(model, val);

        // Save adapter -> reload onto a fresh base model -> verify reloaded logits match trained PEFT model
        File adapterDir = Files.createTempDirectory("dl4j-omni-trimodal-lora-").toFile();
        peft.saveAdapter(adapterDir);
        PeftModel reloaded = PeftModel.fromPretrained(freshBaseForReload, adapterDir);

        Map<String, INDArray> valFeed = buildFeed(val, false);
        INDArray trainedLogits = model.outputSingle(valFeed, "logits").dup();
        INDArray reloadedLogits = reloaded.getModel().outputSingle(valFeed, "logits").dup();
        double reloadDiff = trainedLogits.sub(reloadedLogits).amaxNumber().doubleValue();

        // Merge & unload -> verify merged standalone logits match PEFT logits
        SameDiff merged = peft.mergeAndUnload();
        INDArray mergedLogits = merged.outputSingle(valFeed, "logits");
        double mergeDiff = trainedLogits.sub(mergedLogits).amaxNumber().doubleValue();

        System.out.printf("  Joint Tri-Modal LoRA trainable=%d/%d (%.1f%%) | valLoss %.4f -> %.4f | valAcc=%.1f%%%n",
                peft.getTrainableParameterCount(), peft.getTotalParameterCount(),
                peft.getTrainablePercentage(), initLoss, endLoss, acc * 100.0);
        System.out.printf("  Adapter save/reload max|diff|=%.2e | mergeAndUnload() max|diff|=%.2e%n%n",
                reloadDiff, mergeDiff);

        cleanupDir(adapterDir);
    }

    // =========================================================================
    // Stage 4: Full Tri-Modal Fine-Tuning + Reference-Free ORPO Alignment
    // =========================================================================
    private static void runFullFineTuneAndOrpoAlignment(int audioFrames, TriModalBatch train, TriModalBatch val) {
        System.out.println("=== 4. Stage 4: Full Tri-Modal Fine-Tuning + Cross-Modal ORPO Alignment ===");
        SameDiff fullModel = buildOmniModel(audioFrames);
        double initLoss = evalLoss(fullModel, val);
        fitOmni(fullModel, train, 28, 1e-2);
        double endLoss = evalLoss(fullModel, val);
        double acc = evalAccuracy(fullModel, val);

        System.out.printf("  Full tri-modal fine-tune: trainable=%d (100%%) | valLoss %.4f -> %.4f | valAcc=%.1f%%%n",
                countTrainableParams(fullModel), initLoss, endLoss, acc * 100.0);

        // Extract fused audio+image+text representations and run reference-free ORPO preference alignment
        // (chosen = aligned multimodal scene embedding, rejected = mismatched audio/image pair)
        INDArray alignedFused = fullModel.outputSingle(buildFeed(val, false), "fused_repr").dup();
        INDArray mismatchedFused = alignedFused.neg().add(Nd4j.randn(DataType.FLOAT, alignedFused.shape()).muli(0.2));

        SameDiff orpoHead = buildFusedAlignmentHead();
        ORPOConfig orpoConfig = ORPOConfig.builder()
                .policyLogitVariable("logits")
                .chosenVariable("chosen")
                .rejectedVariable("rejected")
                .useReferenceModel(false)
                .orpoLambda(0.15)
                .learningRate(8e-3)
                .logits2D(true)
                .build();

        ORPOTrainer orpoTrainer = new ORPOTrainer(orpoHead, orpoConfig);
        Map<String, INDArray> prefInputs = new HashMap<>();
        prefInputs.put("chosen", alignedFused);
        prefInputs.put("rejected", mismatchedFused);

        double orpoInit = 0.0;
        double orpoEnd = 0.0;
        for (int step = 1; step <= 10; step++) {
            double loss = orpoTrainer.trainStep(prefInputs);
            if (step == 1) {
                orpoInit = loss;
            }
            orpoEnd = loss;
        }
        System.out.printf("  Cross-modal ORPO alignment (10 steps, no ref model): loss %.6f -> %.6f%n%n",
                orpoInit, orpoEnd);
    }

    // -------------------------------------------------------------------------
    // Tri-Modal Model Builders
    // -------------------------------------------------------------------------

    private static SameDiff buildOmniModel(int audioFrames) {
        SameDiff sd = SameDiff.create();
        SDVariable visionPatches = sd.placeHolder("vision_patches", DataType.FLOAT, -1, NUM_PATCHES, PATCH_DIM);
        SDVariable audioMels = sd.placeHolder("audio_mels", DataType.FLOAT, -1, NUM_MELS, audioFrames);
        SDVariable textEmbeds = sd.placeHolder("text_embeds", DataType.FLOAT, -1, TEXT_DIM);
        SDVariable labels = sd.placeHolder("labels", DataType.FLOAT, -1, NUM_SCENES);

        // 1. Vision tower -> vision_projector -> [batch, FUSION_DIM]
        SDVariable wVisEnc = sd.var("vision_encoder/patch_w",
                Nd4j.randn(DataType.FLOAT, PATCH_DIM, FUSION_DIM).muli(0.16));
        SDVariable visPool = sd.nn().gelu(sd.mmul(visionPatches, wVisEnc)).mean(false, 1);
        SDVariable wVisProj = sd.var("vision_projector/w",
                Nd4j.randn(DataType.FLOAT, FUSION_DIM, FUSION_DIM).muli(0.16));
        SDVariable visAligned = sd.nn().gelu(sd.mmul(visPool, wVisProj));

        // 2. Audio tower -> audio_projector -> [batch, FUSION_DIM]
        SDVariable melTimeMajor = sd.permute(audioMels, 0, 2, 1);
        SDVariable wAudEnc = sd.var("audio_encoder/mel_w",
                Nd4j.randn(DataType.FLOAT, NUM_MELS, FUSION_DIM).muli(0.16));
        SDVariable audPool = sd.nn().gelu(sd.mmul(melTimeMajor, wAudEnc)).mean(false, 1);
        SDVariable wAudProj = sd.var("audio_projector/w",
                Nd4j.randn(DataType.FLOAT, FUSION_DIM, FUSION_DIM).muli(0.16));
        SDVariable audAligned = sd.nn().gelu(sd.mmul(audPool, wAudProj));

        // 3. Text tower -> [batch, FUSION_DIM]
        SDVariable wText = sd.var("text_embed/proj_w",
                Nd4j.randn(DataType.FLOAT, TEXT_DIM, FUSION_DIM).muli(0.16));
        SDVariable textAligned = sd.nn().gelu(sd.mmul(textEmbeds, wText));

        // 4. Gated Cross-Modal Fusion Decoder
        SDVariable joint = visAligned.add(audAligned).add(textAligned).rename("fused_repr");
        SDVariable wGate = sd.var("fusion_decoder/gate_w",
                Nd4j.randn(DataType.FLOAT, FUSION_DIM, FUSION_DIM).muli(0.15));
        SDVariable wOut = sd.var("fusion_decoder/out_w",
                Nd4j.randn(DataType.FLOAT, FUSION_DIM, FUSION_DIM).muli(0.15));
        SDVariable fusedHidden = joint.add(sd.nn().sigmoid(sd.mmul(joint, wGate)).mul(sd.mmul(joint, wOut)));

        SDVariable wCls = sd.var("fusion_decoder/cls_head",
                Nd4j.randn(DataType.FLOAT, FUSION_DIM, NUM_SCENES).muli(0.18));
        SDVariable bCls = sd.var("fusion_decoder/cls_bias", Nd4j.zeros(DataType.FLOAT, NUM_SCENES));
        SDVariable logits = sd.mmul(fusedHidden, wCls).add(bCls).rename("logits");

        sd.loss().softmaxCrossEntropy("loss", labels, logits, null);
        return sd;
    }

    private static SameDiff buildFusedAlignmentHead() {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, -1, FUSION_DIM);
        SDVariable w1 = sd.var("orpo/w1", Nd4j.randn(DataType.FLOAT, FUSION_DIM, 24).muli(0.15));
        SDVariable b1 = sd.var("orpo/b1", Nd4j.zeros(DataType.FLOAT, 24));
        SDVariable h = sd.nn().gelu(sd.mmul(input, w1).add(b1));
        SDVariable w2 = sd.var("orpo/w2", Nd4j.randn(DataType.FLOAT, 24, 12).muli(0.15));
        sd.mmul(h, w2).rename("logits");
        return sd;
    }

    // -------------------------------------------------------------------------
    // Synthetic Aligned Tri-Modal Dataset & Utilities
    // -------------------------------------------------------------------------

    private static TriModalBatch buildTriModalDataset(AudioDataProcessor audioProcessor,
                                                      int numSamples, double noiseStd) {
        double[] sceneAudioFreqs = {260.0, 580.0, 1150.0, 2100.0};
        INDArray vision = Nd4j.zeros(DataType.FLOAT, numSamples, NUM_PATCHES, PATCH_DIM);
        INDArray text = Nd4j.zeros(DataType.FLOAT, numSamples, TEXT_DIM);
        INDArray labels = Nd4j.zeros(DataType.FLOAT, numSamples, NUM_SCENES);
        List<INDArray> mels = new ArrayList<>(numSamples);

        for (int s = 0; s < numSamples; s++) {
            int cls = s % NUM_SCENES;
            labels.putScalar(new int[]{s, cls}, 1.0f);

            // 1. Visual signature per scene class
            for (int p = 0; p < NUM_PATCHES; p++) {
                for (int d = 0; d < PATCH_DIM; d++) {
                    float v = (d % NUM_SCENES == cls) ? 1.0f : -0.25f;
                    vision.putScalar(new int[]{s, p, d}, v);
                }
            }

            // 2. Acoustic signature per scene class -> real mel spectrogram
            float[] wave = new float[AUDIO_SAMPLES];
            double freq = sceneAudioFreqs[cls];
            for (int t = 0; t < AUDIO_SAMPLES; t++) {
                double sec = (double) t / SAMPLE_RATE;
                wave[t] = (float) (0.7 * Math.sin(2.0 * Math.PI * freq * sec)
                        + 0.3 * Math.sin(4.0 * Math.PI * freq * sec));
            }
            INDArray mel = audioProcessor.process(Nd4j.createFromArray(wave).reshape(1, AUDIO_SAMPLES)
                    .addi(Nd4j.randn(DataType.FLOAT, 1, AUDIO_SAMPLES).muli(noiseStd * 0.5)));
            if (mel.rank() == 2) {
                mel = mel.reshape(1, mel.size(0), mel.size(1));
            }
            double mean = mel.meanNumber().doubleValue();
            double std = mel.stdNumber().doubleValue() + 1e-5;
            mels.add(mel.sub(mean).divi(std));

            // 3. Text query embedding correlated with scene class
            for (int d = 0; d < TEXT_DIM; d++) {
                text.putScalar(new int[]{s, d}, (d / 6 == cls) ? 0.9f : -0.2f);
            }
        }

        vision.addi(Nd4j.randn(DataType.FLOAT, vision.shape()).muli(noiseStd));
        text.addi(Nd4j.randn(DataType.FLOAT, text.shape()).muli(noiseStd));
        INDArray audioBatch = Nd4j.concat(0, mels.toArray(new INDArray[0]));
        return new TriModalBatch(vision, audioBatch, text, labels);
    }

    private static void fitOmni(SameDiff sd, TriModalBatch batch, int epochs, double lr) {
        MultiDataSetIterator iter = new SingletonMultiDataSetIterator(
                new MultiDataSet(
                        new INDArray[]{batch.visionPatches, batch.audioMels, batch.textEmbeds},
                        new INDArray[]{batch.labels}));
        sd.setTrainingConfig(TrainingConfig.builder()
                .updater(Adam.builder()
                        .learningRateSchedule(CosineWarmupSchedule.fromRatio(lr, lr * 0.1, 0.1, epochs))
                        .build())
                .dataSetFeatureMapping("vision_patches", "audio_mels", "text_embeds")
                .dataSetLabelMapping("labels")
                .build());
        for (int e = 0; e < epochs; e++) {
            sd.fit(iter, 1);
            iter.reset();
        }
    }

    private static Map<String, INDArray> buildFeed(TriModalBatch batch, boolean includeLabels) {
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("vision_patches", batch.visionPatches);
        feed.put("audio_mels", batch.audioMels);
        feed.put("text_embeds", batch.textEmbeds);
        if (includeLabels) {
            feed.put("labels", batch.labels);
        }
        return feed;
    }

    private static double evalLoss(SameDiff sd, TriModalBatch batch) {
        return sd.outputSingle(buildFeed(batch, true), "loss").getDouble(0);
    }

    private static double evalAccuracy(SameDiff sd, TriModalBatch batch) {
        INDArray logits = sd.outputSingle(buildFeed(batch, false), "logits");
        INDArray preds = logits.argMax(1);
        INDArray truth = batch.labels.argMax(1);
        int correct = 0;
        for (int i = 0; i < batch.labels.size(0); i++) {
            if (preds.getLong(i) == truth.getLong(i)) {
                correct++;
            }
        }
        return (double) correct / batch.labels.size(0);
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
                    && (v.name().startsWith("vision_") || v.name().startsWith("audio_")
                        || v.name().startsWith("text_embed/") || v.name().startsWith("fusion_decoder/"))) {
                total += v.getArr().length();
            }
        }
        return total;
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
