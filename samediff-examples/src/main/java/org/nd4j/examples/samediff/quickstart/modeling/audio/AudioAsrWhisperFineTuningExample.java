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

package org.nd4j.examples.samediff.quickstart.modeling.audio;

import org.eclipse.deeplearning4j.audio.whisper.WhisperConfig;
import org.nd4j.autodiff.samediff.DistillationTrainer;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.TrainingConfig;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.config.AdaLoraConfig;
import org.nd4j.autodiff.samediff.config.DistillationConfig;
import org.nd4j.autodiff.samediff.config.DistillationConfig.DistillationType;
import org.nd4j.autodiff.samediff.config.DoraConfig;
import org.nd4j.autodiff.samediff.config.LoraConfig;
import org.nd4j.autodiff.samediff.config.PeftConfig;
import org.nd4j.autodiff.samediff.config.TaskType;
import org.nd4j.autodiff.samediff.config.TtsFineTuneConfig;
import org.nd4j.autodiff.samediff.peft.PeftModel;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.MultiDataSet;
import org.nd4j.linalg.dataset.adapter.SingletonMultiDataSetIterator;
import org.nd4j.linalg.dataset.api.iterator.MultiDataSetIterator;
import org.nd4j.linalg.dataset.curation.audio.AudioDataProcessor;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.schedule.CosineWarmupSchedule;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Automatic Speech Recognition (ASR / Whisper-Style) Audio-to-Text Fine-Tuning —
 * All Adaptation Regimes Side-by-Side.
 *
 * <p>Demonstrates real end-to-end speech-to-text fine-tuning on log-mel spectrograms extracted
 * from synthetic multi-formant speech waveforms via {@link AudioDataProcessor}, augmented with
 * SpecAugment (frequency &amp; time masking):
 * <ol>
 *   <li><b>Audio Feature Pipeline + SpecAugment</b> — converts 16 kHz waveforms into log-mel
 *       spectrograms (aligned with {@link WhisperConfig#tiny()}) and applies SpecAugment frequency
 *       and time masking during training</li>
 *   <li><b>Strategy 1 — Frozen Audio Encoder + Decoder LoRA</b>: domain/vocabulary adaptation that
 *       preserves pretrained acoustic representations while adapting decoder projections, followed
 *       by {@code mergeAndUnload()} parity verification</li>
 *   <li><b>Strategy 2 — Dual Audio-Encoder LoRA + Decoder LoRA</b>: accent, noisy-channel, and
 *       low-resource language adaptation where both acoustic and text layers need adaptation</li>
 *   <li><b>Strategy 3 — Whisper DoRA &amp; IA³</b>: weight-decomposed magnitude+direction adapters
 *       ({@link DoraConfig}) and ultra-compact activation scaling ({@link IA3Config}) for edge ASR</li>
 *   <li><b>Strategy 4 — Full Encoder-Decoder ASR Fine-Tuning</b>: all audio encoder, cross-attention,
 *       and decoder weights unfrozen and trained with {@link CosineWarmupSchedule}</li>
 *   <li><b>Strategy 5 — Whisper Teacher &rarr; Tiny Edge Student Distillation</b>
 *       ({@link DistillationTrainer}): combined logit + acoustic-encoder feature KD compressing a
 *       wider ASR teacher into a real-time edge student</li>
 * </ol>
 *
 * <p>Run with:
 * <pre>
 *   cd samediff-examples
 *   mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.modeling.audio.AudioAsrWhisperFineTuningExample"
 * </pre>
 */
public class AudioAsrWhisperFineTuningExample {

    private static final int SAMPLE_RATE = 16000;
    private static final int CLIP_SAMPLES = 4000;  // 0.25s spoken command window
    private static final int NUM_MELS = 40;
    private static final int HIDDEN_DIM = 32;
    private static final int NUM_COMMANDS = 4;     // 4 spoken command classes ("start", "stop", "next", "back")

    private static final class AsrRunResult {
        final String strategy;
        final long trainable;
        final long total;
        final double initLoss;
        final double endLoss;
        final double valAcc;

        AsrRunResult(String strategy, long trainable, long total,
                     double initLoss, double endLoss, double valAcc) {
            this.strategy = strategy;
            this.trainable = trainable;
            this.total = total;
            this.initLoss = initLoss;
            this.endLoss = endLoss;
            this.valAcc = valAcc;
        }
    }

    public static void main(String[] args) {
        Nd4j.getRandom().setSeed(42);

        System.out.println("==========================================================================");
        System.out.println("  ASR / Whisper-Style Audio-to-Text Fine-Tuning — Live Training Suite");
        System.out.println("==========================================================================\n");

        // Reference Whisper architecture metadata
        WhisperConfig whisperRef = WhisperConfig.tiny();
        System.out.printf("=== 1. Audio Feature Pipeline (ref: Whisper-%s: %d enc/%d dec, %d Hz) ===%n",
                whisperRef.getModelName(), whisperRef.getNumEncoderLayers(),
                whisperRef.getNumDecoderLayers(), whisperRef.getSampleRate());

        TtsFineTuneConfig melConfig = TtsFineTuneConfig.builder()
                .sampleRate(SAMPLE_RATE)
                .numMelBins(NUM_MELS)
                .fftSize(400)
                .winLength(400)
                .hopLength(160)
                .build();
        AudioDataProcessor audioProcessor = new AudioDataProcessor(melConfig);

        // Synthesize multi-formant speech-like clips -> extract mel spectrograms -> [batch, mels, frames]
        INDArray trainMels = buildSpeechMelDataset(audioProcessor, 32, 0.08);
        INDArray trainLabels = buildCommandLabels(32);
        INDArray valMels = buildSpeechMelDataset(audioProcessor, 16, 0.10);
        INDArray valLabels = buildCommandLabels(16);
        INDArray trainMelsAug = applySpecAugment(trainMels, 4, 3);

        int numFrames = (int) trainMels.size(2);
        System.out.printf("  Extracted mel spectrograms: train=%s, val=%s (numFrames=%d)%n",
                Arrays.toString(trainMels.shape()), Arrays.toString(valMels.shape()), numFrames);
        System.out.printf("  Applied SpecAugment (freqMaskWidth=4, timeMaskWidth=3) to training batch%n%n");

        List<AsrRunResult> results = new ArrayList<>();

        // Strategy 1: Frozen Audio Encoder + Decoder LoRA + mergeAndUnload() parity
        results.add(runFrozenEncoderDecoderLora(numFrames, trainMelsAug, trainLabels, valMels, valLabels));

        // Strategy 2: Dual Audio-Encoder LoRA + Decoder LoRA (accent/channel shift)
        results.add(runDualEncoderDecoderLora(numFrames, trainMelsAug, trainLabels, valMels, valLabels));

        // Strategy 3a & 3b: DoRA & IA³ edge ASR adapters (DoRA on rank-2 decoder/cross-attn projections)
        results.add(runAsrPeft("3a. ASR DoRA (Mag+Dir)     ",
                DoraConfig.builder()
                        .r(4)
                        .loraAlpha(8)
                        .loraDropout(0.0)
                        .magnitudeInit("pretrained")
                        .targetModules(Arrays.asList("cross_attn/q_proj",
                                "cross_attn/v_proj", "text_decoder/ffn_1"))
                        .taskType(TaskType.SEQ_2_SEQ_LM)
                        .build(),
                numFrames, trainMelsAug, trainLabels, valMels, valLabels));

        results.add(runAsrPeft("3b. ASR AdaLoRA (Adaptive) ",
                AdaLoraConfig.builder()
                        .r(6)
                        .initRank(6)
                        .targetRank(3)
                        .loraAlpha(12)
                        .loraDropout(0.0)
                        .warmupSteps(2)
                        .totalPruningSteps(20)
                        .targetModules(Arrays.asList("audio_encoder/spec_proj", "cross_attn/q_proj",
                                "cross_attn/v_proj", "text_decoder/ffn_1", "text_decoder/vocab_head"))
                        .taskType(TaskType.SEQ_2_SEQ_LM)
                        .build(),
                numFrames, trainMelsAug, trainLabels, valMels, valLabels));

        // Strategy 4: Full Encoder-Decoder ASR Fine-Tuning (also serves as Teacher for Strategy 5!)
        SameDiff trainedTeacher = buildAsrEncoderDecoder(numFrames);
        double fullInit = evalAsrLoss(trainedTeacher, valMels, valLabels);
        fitAsr(trainedTeacher, trainMelsAug, trainLabels, 30, 1e-2);
        double fullEnd = evalAsrLoss(trainedTeacher, valMels, valLabels);
        double fullAcc = evalAsrAccuracy(trainedTeacher, valMels, valLabels);
        long fullTrainable = countTrainableParams(trainedTeacher);
        System.out.printf("=== 5. Strategy 4: Full ASR Encoder-Decoder Fine-Tuning ===%n");
        System.out.printf("  Trainable=%d/%d (100%%) | valLoss %.4f -> %.4f | valAcc=%.1f%%%n%n",
                fullTrainable, fullTrainable, fullInit, fullEnd, fullAcc * 100.0);
        results.add(new AsrRunResult("4. Full ASR Enc+Dec FT     ",
                fullTrainable, fullTrainable, fullInit, fullEnd, fullAcc));

        // Strategy 5: Whisper Teacher -> Tiny Edge Student Distillation (Combined Logit + Feature KD)
        runAsrDistillation(trainedTeacher, numFrames, trainMels, trainLabels, valMels, valLabels);

        // Summary table
        System.out.println("==========================================================================");
        System.out.println("  ASR Fine-Tuning Comparison Summary");
        System.out.println("==========================================================================");
        System.out.printf("%-28s | %16s | %8s | %8s | %6s%n",
                "Strategy", "Trainable/Total", "InitLoss", "EndLoss", "ValAcc");
        System.out.println("-----------------------------+------------------+----------+----------+-------");
        for (AsrRunResult r : results) {
            double pct = r.total > 0 ? (100.0 * r.trainable / r.total) : 0.0;
            System.out.printf("%-28s | %5d/%5d (%4.1f%%) | %8.4f | %8.4f | %5.1f%%%n",
                    r.strategy, r.trainable, r.total, pct, r.initLoss, r.endLoss, r.valAcc * 100.0);
        }
        System.out.println("\nASR / Whisper-style fine-tuning example completed successfully.");
    }

    // -------------------------------------------------------------------------
    // Strategy Runners
    // -------------------------------------------------------------------------

    private static AsrRunResult runFrozenEncoderDecoderLora(int numFrames,
                                                            INDArray trainMels, INDArray trainLabels,
                                                            INDArray valMels, INDArray valLabels) {
        System.out.println("=== 2. Strategy 1: Frozen Audio Encoder + Decoder LoRA (Domain Adaptation) ===");
        SameDiff base = buildAsrEncoderDecoder(numFrames);

        // Freeze all audio_encoder/* layers first so acoustic features stay untouched
        List<String> encVars = new ArrayList<>();
        for (SDVariable v : base.variables()) {
            if (v.getVariableType() == VariableType.VARIABLE && v.name().startsWith("audio_encoder/")) {
                encVars.add(v.name());
            }
        }
        base.freezeVariables(encVars);

        LoraConfig decLora = LoraConfig.builder()
                .r(4)
                .loraAlpha(8)
                .loraDropout(0.0)
                .targetModules(Arrays.asList("cross_attn/q_proj", "cross_attn/v_proj",
                        "text_decoder/ffn_1", "text_decoder/vocab_head"))
                .taskType(TaskType.SEQ_2_SEQ_LM)
                .build();

        PeftModel peft = PeftModel.fromPretrained(base, decLora);
        SameDiff model = peft.getModel();
        markTrainableInputsMutable(model);

        INDArray encWeightBefore = model.getVariable("audio_encoder/spec_proj").getArr().dup();
        double initLoss = evalAsrLoss(model, valMels, valLabels);
        fitAsr(model, trainMels, trainLabels, 28, 1.5e-2);
        double endLoss = evalAsrLoss(model, valMels, valLabels);
        double valAcc = evalAsrAccuracy(model, valMels, valLabels);
        double encDrift = model.getVariable("audio_encoder/spec_proj").getArr()
                .sub(encWeightBefore).amaxNumber().doubleValue();

        // Verify mergeAndUnload() produces identical ASR logits
        INDArray logitsBefore = model.outputSingle(
                Collections.singletonMap("mel_spectrogram", valMels), "asr_logits").dup();
        SameDiff merged = peft.mergeAndUnload();
        INDArray logitsAfter = merged.outputSingle(
                Collections.singletonMap("mel_spectrogram", valMels), "asr_logits");
        double mergeDiff = logitsBefore.sub(logitsAfter).amaxNumber().doubleValue();

        System.out.printf("  Trainable=%d/%d (%.1f%%) | valLoss %.4f -> %.4f | valAcc=%.1f%%%n",
                peft.getTrainableParameterCount(), peft.getTotalParameterCount(),
                peft.getTrainablePercentage(), initLoss, endLoss, valAcc * 100.0);
        System.out.printf("  Frozen audio_encoder drift=%.2e | mergeAndUnload() max|diff|=%.2e%n%n",
                encDrift, mergeDiff);

        return new AsrRunResult("1. Frozen Enc + Dec LoRA   ",
                peft.getTrainableParameterCount(), peft.getTotalParameterCount(), initLoss, endLoss, valAcc);
    }

    private static AsrRunResult runDualEncoderDecoderLora(int numFrames,
                                                          INDArray trainMels, INDArray trainLabels,
                                                          INDArray valMels, INDArray valLabels) {
        System.out.println("=== 3. Strategy 2: Dual Audio-Encoder LoRA + Decoder LoRA (Accent Adaptation) ===");
        LoraConfig dualLora = LoraConfig.builder()
                .r(4)
                .loraAlpha(8)
                .loraDropout(0.0)
                .targetModules(Arrays.asList("audio_encoder/spec_proj", "audio_encoder/temp_proj",
                        "cross_attn/q_proj", "cross_attn/v_proj",
                        "text_decoder/ffn_1", "text_decoder/vocab_head"))
                .taskType(TaskType.SEQ_2_SEQ_LM)
                .build();
        return runAsrPeft("2. Dual Enc+Dec LoRA       ", dualLora,
                numFrames, trainMels, trainLabels, valMels, valLabels);
    }

    private static AsrRunResult runAsrPeft(String label, PeftConfig config, int numFrames,
                                           INDArray trainMels, INDArray trainLabels,
                                           INDArray valMels, INDArray valLabels) {
        System.out.println("=== Running " + label.trim() + " ===");
        SameDiff base = buildAsrEncoderDecoder(numFrames);
        PeftModel peft = PeftModel.fromPretrained(base, config);
        SameDiff model = peft.getModel();
        markTrainableInputsMutable(model);

        double initLoss = evalAsrLoss(model, valMels, valLabels);
        fitAsr(model, trainMels, trainLabels, 28, 6e-3);
        double endLoss = evalAsrLoss(model, valMels, valLabels);
        double valAcc = evalAsrAccuracy(model, valMels, valLabels);

        System.out.printf("  Trainable=%d/%d (%.1f%%) | valLoss %.4f -> %.4f | valAcc=%.1f%%%n%n",
                peft.getTrainableParameterCount(), peft.getTotalParameterCount(),
                peft.getTrainablePercentage(), initLoss, endLoss, valAcc * 100.0);

        return new AsrRunResult(label,
                peft.getTrainableParameterCount(), peft.getTotalParameterCount(), initLoss, endLoss, valAcc);
    }

    private static void runAsrDistillation(SameDiff teacherAsr, int numFrames,
                                           INDArray trainMels, INDArray trainLabels,
                                           INDArray valMels, INDArray valLabels) {
        System.out.println("=== 6. Strategy 5: Whisper Teacher -> Tiny Edge Student ASR Distillation ===");
        SameDiff studentAsr = buildTinyAsrStudent(numFrames);
        markTrainableInputsMutable(studentAsr);
        long tParams = countTrainableParams(teacherAsr);
        long sParams = countTrainableParams(studentAsr);
        double accBefore = evalAsrAccuracy(studentAsr, valMels, valLabels);

        // Combine soft logit KD + encoder representation alignment (Distil-Whisper style!)
        Map<String, String> featureMap = Collections.singletonMap("student_enc_pool", "encoder_pool");
        DistillationConfig kdConfig = DistillationConfig.builder()
                .distillationType(DistillationType.COMBINED)
                .studentLogitVariable("s_asr_logits")
                .teacherLogitVariable("asr_logits")
                .featureLayerMappings(featureMap)
                .temperature(3.0)
                .alpha(0.75)
                .featureLossWeight(0.4)
                .build();

        DistillationTrainer trainer = new DistillationTrainer(studentAsr, teacherAsr, kdConfig);
        double firstLoss = trainer.trainStep(Collections.singletonMap("mel_spectrogram", valMels));

        Map<String, INDArray> teacherOuts = teacherAsr.output(
                Collections.singletonMap("mel_spectrogram", trainMels), "asr_logits", "encoder_pool");
        MultiDataSetIterator kdIter = new SingletonMultiDataSetIterator(new MultiDataSet(
                new INDArray[]{trainMels},
                new INDArray[]{teacherOuts.get("asr_logits").dup(), teacherOuts.get("encoder_pool").dup(), trainLabels}));
        studentAsr.setTrainingConfig(TrainingConfig.builder()
                .updater(new Adam(1.5e-2))
                .dataSetFeatureMapping("mel_spectrogram")
                .dataSetLabelMapping("teacher_logits_target", "teacher_enc_target", "labels")
                .build());
        for (int epoch = 1; epoch <= 35; epoch++) {
            studentAsr.fit(kdIter, 1);
            kdIter.reset();
        }

        double lastLoss = trainer.trainStep(Collections.singletonMap("mel_spectrogram", valMels));
        double accAfter = evalAsrAccuracy(studentAsr, valMels, valLabels);
        System.out.printf("  Student=%d vs Teacher=%d params (%.2fx compression) | KD loss %.4f -> %.4f | valAcc %.1f%% -> %.1f%%%n%n",
                sParams, tParams, (double) tParams / sParams, firstLoss, lastLoss,
                accBefore * 100.0, accAfter * 100.0);
    }

    // -------------------------------------------------------------------------
    // ASR Model Builders
    // -------------------------------------------------------------------------

    /**
     * Whisper-style ASR Encoder-Decoder:
     * mel_spectrogram [batch, NUM_MELS, frames] -> transpose -> audio_encoder -> cross_attn -> text_decoder -> logits.
     */
    private static SameDiff buildAsrEncoderDecoder(int numFrames) {
        SameDiff sd = SameDiff.create();
        SDVariable mel = sd.placeHolder("mel_spectrogram", DataType.FLOAT, -1, NUM_MELS, numFrames);
        SDVariable labels = sd.placeHolder("labels", DataType.FLOAT, -1, NUM_COMMANDS);

        // Permute [batch, mels, frames] -> [batch, frames, mels]
        SDVariable melTimeMajor = sd.permute(mel, 0, 2, 1);

        // Audio Encoder: spectral projection + temporal mixing
        SDVariable wSpec = sd.var("audio_encoder/spec_proj",
                Nd4j.randn(DataType.FLOAT, NUM_MELS, HIDDEN_DIM).muli(0.15));
        SDVariable bSpec = sd.var("audio_encoder/spec_bias", Nd4j.zeros(DataType.FLOAT, HIDDEN_DIM));
        SDVariable enc0 = sd.nn().gelu(sd.mmul(melTimeMajor, wSpec).add(bSpec));

        SDVariable wTemp = sd.var("audio_encoder/temp_proj",
                Nd4j.randn(DataType.FLOAT, HIDDEN_DIM, HIDDEN_DIM).muli(0.15));
        SDVariable encStates = enc0.add(sd.nn().gelu(sd.mmul(enc0, wTemp)));

        // Temporal mean pooling -> [batch, HIDDEN_DIM]
        SDVariable encoderPool = encStates.mean(false, 1).rename("encoder_pool");

        // Cross-attention gated conditioning + Decoder FFN
        SDVariable wQ = sd.var("cross_attn/q_proj",
                Nd4j.randn(DataType.FLOAT, HIDDEN_DIM, HIDDEN_DIM).muli(0.15));
        SDVariable wV = sd.var("cross_attn/v_proj",
                Nd4j.randn(DataType.FLOAT, HIDDEN_DIM, HIDDEN_DIM).muli(0.15));
        SDVariable decH = encoderPool.add(sd.nn().sigmoid(sd.mmul(encoderPool, wQ)).mul(sd.mmul(encoderPool, wV)));

        SDVariable wFfn = sd.var("text_decoder/ffn_1",
                Nd4j.randn(DataType.FLOAT, HIDDEN_DIM, HIDDEN_DIM).muli(0.15));
        SDVariable decOut = sd.nn().gelu(sd.mmul(decH, wFfn));

        SDVariable wVocab = sd.var("text_decoder/vocab_head",
                Nd4j.randn(DataType.FLOAT, HIDDEN_DIM, NUM_COMMANDS).muli(0.18));
        SDVariable bVocab = sd.var("text_decoder/vocab_bias", Nd4j.zeros(DataType.FLOAT, NUM_COMMANDS));
        SDVariable logits = sd.mmul(decOut, wVocab).add(bVocab).rename("asr_logits");

        sd.loss().softmaxCrossEntropy("loss", labels, logits, null);
        return sd;
    }

    private static SameDiff buildTinyAsrStudent(int numFrames) {
        SameDiff sd = SameDiff.create();
        SDVariable mel = sd.placeHolder("mel_spectrogram", DataType.FLOAT, -1, NUM_MELS, numFrames);
        SDVariable teacherLogits = sd.placeHolder("teacher_logits_target", DataType.FLOAT, -1, NUM_COMMANDS);
        SDVariable teacherEnc = sd.placeHolder("teacher_enc_target", DataType.FLOAT, -1, HIDDEN_DIM);
        SDVariable labels = sd.placeHolder("labels", DataType.FLOAT, -1, NUM_COMMANDS);

        SDVariable melMean = mel.mean(false, 2); // [batch, NUM_MELS]
        SDVariable w1 = sd.var("student_asr/enc_w", Nd4j.randn(DataType.FLOAT, NUM_MELS, HIDDEN_DIM).muli(0.15));
        SDVariable b1 = sd.var("student_asr/enc_b", Nd4j.zeros(DataType.FLOAT, HIDDEN_DIM));
        SDVariable encPool = sd.nn().gelu(sd.mmul(melMean, w1).add(b1)).rename("student_enc_pool");

        SDVariable w2 = sd.var("student_asr/head_w", Nd4j.randn(DataType.FLOAT, HIDDEN_DIM, NUM_COMMANDS).muli(0.18));
        SDVariable sLogits = sd.mmul(encPool, w2).rename("s_asr_logits");

        // Combined Distil-Whisper objective: logit alignment + encoder representation alignment + hard CE
        SDVariable logitMse = sd.loss().meanSquaredError("kd_logit_loss", teacherLogits, sLogits, null);
        SDVariable encMse = sd.loss().meanSquaredError("kd_enc_loss", teacherEnc, encPool, null);
        SDVariable hardCe = sd.loss().softmaxCrossEntropy("kd_ce_loss", labels, sLogits, null);
        logitMse.mul(0.5).add(encMse.mul(0.3)).add(hardCe.mul(0.4)).rename("kd_total_loss").markAsLoss();
        return sd;
    }

    // -------------------------------------------------------------------------
    // Synthetic Multi-Formant Speech & SpecAugment Helpers
    // -------------------------------------------------------------------------

    /**
     * Generate synthetic spoken-command waveforms with distinct formant frequencies &amp; envelopes,
     * and transform each into a normalized mel spectrogram via {@link AudioDataProcessor}.
     */
    private static INDArray buildSpeechMelDataset(AudioDataProcessor processor, int numClips, double noiseStd) {
        // Formant pairs (F1, F2 in Hz) simulating 4 distinct spoken commands
        double[][] formants = {
                {320.0, 950.0},    // Command 0: low-mid vowel ("start")
                {550.0, 1850.0},   // Command 1: mid-high vowel ("stop")
                {850.0, 2900.0},   // Command 2: bright front vowel ("next")
                {1400.0, 4200.0}   // Command 3: high fricative/sibilant ("back")
        };

        List<INDArray> mels = new ArrayList<>(numClips);
        for (int i = 0; i < numClips; i++) {
            int cls = i % NUM_COMMANDS;
            double f1 = formants[cls][0] * (0.95 + 0.1 * ((i / NUM_COMMANDS) % 3) / 2.0);
            double f2 = formants[cls][1] * (0.95 + 0.1 * ((i / NUM_COMMANDS) % 3) / 2.0);

            float[] samples = new float[CLIP_SAMPLES];
            for (int t = 0; t < CLIP_SAMPLES; t++) {
                double sec = (double) t / SAMPLE_RATE;
                // Distinct temporal amplitude envelope per class
                double env = (cls % 2 == 0)
                        ? Math.sin(Math.PI * t / CLIP_SAMPLES)
                        : 0.5 + 0.5 * Math.cos(2.0 * Math.PI * t / CLIP_SAMPLES);
                double sig = 0.6 * Math.sin(2.0 * Math.PI * f1 * sec)
                        + 0.4 * Math.sin(2.0 * Math.PI * f2 * sec);
                samples[t] = (float) (env * sig);
            }
            INDArray wave = Nd4j.createFromArray(samples).reshape(1, CLIP_SAMPLES)
                    .addi(Nd4j.randn(DataType.FLOAT, 1, CLIP_SAMPLES).muli(noiseStd));
            INDArray mel = processor.process(wave);
            if (mel.rank() == 2) {
                mel = mel.reshape(1, mel.size(0), mel.size(1));
            }
            // Per-clip standardization for stable gradient flow
            double mean = mel.meanNumber().doubleValue();
            double std = mel.stdNumber().doubleValue() + 1e-5;
            mels.add(mel.sub(mean).divi(std));
        }
        return Nd4j.concat(0, mels.toArray(new INDArray[0]));
    }

    private static INDArray buildCommandLabels(int numClips) {
        INDArray labels = Nd4j.zeros(DataType.FLOAT, numClips, NUM_COMMANDS);
        for (int i = 0; i < numClips; i++) {
            labels.putScalar(new int[]{i, i % NUM_COMMANDS}, 1.0f);
        }
        return labels;
    }

    /**
     * SpecAugment: masks a random contiguous frequency band and time band in each spectrogram.
     */
    private static INDArray applySpecAugment(INDArray mels, int maxFreqMask, int maxTimeMask) {
        INDArray aug = mels.dup();
        long batch = aug.size(0);
        long melBins = aug.size(1);
        long frames = aug.size(2);
        for (int b = 0; b < batch; b++) {
            int f0 = (int) ((b * 7) % Math.max(1, melBins - maxFreqMask));
            int t0 = (int) ((b * 5) % Math.max(1, frames - maxTimeMask));
            aug.get(NDArrayIndex.point(b),
                    NDArrayIndex.interval(f0, f0 + maxFreqMask),
                    NDArrayIndex.all()).assign(0.0f);
            aug.get(NDArrayIndex.point(b),
                    NDArrayIndex.all(),
                    NDArrayIndex.interval(t0, t0 + maxTimeMask)).assign(0.0f);
        }
        return aug;
    }

    private static void fitAsr(SameDiff sd, INDArray x, INDArray y, int epochs, double lr) {
        MultiDataSetIterator iter = new SingletonMultiDataSetIterator(
                new MultiDataSet(new INDArray[]{x}, new INDArray[]{y}));
        sd.setTrainingConfig(TrainingConfig.builder()
                .updater(Adam.builder()
                        .learningRateSchedule(CosineWarmupSchedule.fromRatio(lr, lr * 0.1, 0.1, epochs))
                        .build())
                .dataSetFeatureMapping("mel_spectrogram")
                .dataSetLabelMapping("labels")
                .build());
        for (int e = 0; e < epochs; e++) {
            sd.fit(iter, 1);
            iter.reset();
        }
    }

    private static double evalAsrLoss(SameDiff sd, INDArray x, INDArray y) {
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("mel_spectrogram", x);
        feed.put("labels", y);
        return sd.outputSingle(feed, "loss").getDouble(0);
    }

    private static double evalAsrAccuracy(SameDiff sd, INDArray x, INDArray y) {
        String logitName = sd.hasVariable("asr_logits") ? "asr_logits" : "s_asr_logits";
        INDArray logits = sd.outputSingle(Collections.singletonMap("mel_spectrogram", x), logitName);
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
}
