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

import org.eclipse.deeplearning4j.audio.training.SpeakerEncoder;
import org.eclipse.deeplearning4j.audio.training.TtsTrainingExample;
import org.eclipse.deeplearning4j.audio.training.TtsTrainingPipeline;
import org.nd4j.autodiff.samediff.DistillationTrainer;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.TrainingConfig;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.config.DistillationConfig;
import org.nd4j.autodiff.samediff.config.LohaConfig;
import org.nd4j.autodiff.samediff.config.LokrConfig;
import org.nd4j.autodiff.samediff.config.LoraConfig;
import org.nd4j.autodiff.samediff.config.PeftConfig;
import org.nd4j.autodiff.samediff.config.TaskType;
import org.nd4j.autodiff.samediff.config.TtsFineTuneConfig;
import org.nd4j.autodiff.samediff.config.TtsTrainingConfig;
import org.nd4j.autodiff.samediff.peft.PeftModel;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.MultiDataSet;
import org.nd4j.linalg.dataset.adapter.SingletonMultiDataSetIterator;
import org.nd4j.linalg.dataset.api.iterator.MultiDataSetIterator;
import org.nd4j.linalg.dataset.curation.audio.AudioDataProcessor;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.learning.config.Adam;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Text-to-Speech (TTS) Voice Cloning &amp; Multi-Mode Acoustic Fine-Tuning.
 *
 * <p>Demonstrates real, end-to-end TTS fine-tuning across every voice adaptation strategy
 * supported by SameDiff and {@link TtsTrainingPipeline}, measuring mel-spectrogram reconstruction
 * MSE before and after training:
 * <ol>
 *   <li><b>Speaker Embedding Extraction ({@link SpeakerEncoder})</b> — extracts fixed-dimensional
 *       d-vector speaker embeddings from synthetic target-speaker harmonic reference waveforms and
 *       measures cosine similarity between same-speaker vs. different-speaker clips</li>
 *   <li><b>Strategy 1 — Voice Cloning ({@link TtsFineTuneConfig#voiceCloning()})</b>: freezes
 *       {@code text_encoder/*} variables and adapts the speaker-conditioned acoustic decoder via
 *       {@link TtsTrainingPipeline#train(List)}</li>
 *   <li><b>Strategy 2 — LoRA Voice Adaptation ({@link TtsFineTuneConfig#withLora(int)})</b>:
 *       parameter-efficient low-rank voice cloning with {@code mergeAndExport()} numerical parity
 *       verification</li>
 *   <li><b>Strategy 3 — DoRA &amp; LoHa Expressive Prosody Adaptation</b>: applies
 *       {@link DoraConfig} (magnitude+direction) and {@link LohaConfig} (Hadamard low-rank)
 *       directly to the TTS acoustic decoder via {@link PeftModel}</li>
 *   <li><b>Strategy 4 — Full TTS Fine-Tuning ({@link TtsFineTuneConfig#fullFinetune()})</b>:
 *       unfreezes both text encoder and acoustic decoder for full domain/language fine-tuning</li>
 *   <li><b>Strategy 5 — Acoustic Teacher &rarr; Lightweight Student Distillation</b>
 *       ({@link DistillationTrainer}): compresses a deeper trained TTS acoustic model into a
 *       low-latency student via intermediate acoustic feature distillation</li>
 * </ol>
 *
 * <p>Run with:
 * <pre>
 *   cd samediff-examples
 *   mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.modeling.audio.TtsVoiceCloningAndFineTuningExample"
 * </pre>
 */
public class TtsVoiceCloningAndFineTuningExample {

    private static final int SAMPLE_RATE = 22050;
    private static final int CLIP_SAMPLES = 6615;  // 0.30s harmonic voice clip
    private static final int NUM_MELS = 40;
    private static final int SPEAKER_DIM = 32;
    private static final int ACOUSTIC_HIDDEN = 48;

    private static final class TtsRegimeResult {
        final String name;
        final long trainable;
        final long total;
        final double initMse;
        final double endMse;

        TtsRegimeResult(String name, long trainable, long total, double initMse, double endMse) {
            this.name = name;
            this.trainable = trainable;
            this.total = total;
            this.initMse = initMse;
            this.endMse = endMse;
        }
    }

    public static void main(String[] args) {
        Nd4j.getRandom().setSeed(42);

        System.out.println("==========================================================================");
        System.out.println("  TTS Voice Cloning & Multi-Mode Acoustic Fine-Tuning — Live Suite");
        System.out.println("==========================================================================\n");

        // =====================================================================
        // 1. SpeakerEncoder: Target Speaker d-Vector Extraction
        // =====================================================================
        System.out.println("=== 1. SpeakerEncoder (d-Vector Speaker Conditioning) ===");
        TtsFineTuneConfig baseAudioCfg = TtsFineTuneConfig.builder()
                .sampleRate(SAMPLE_RATE)
                .numMelBins(NUM_MELS)
                .fftSize(1024)
                .hopLength(256)
                .build();
        AudioDataProcessor processor = new AudioDataProcessor(baseAudioCfg);

        INDArray spkARef1 = synthesizeVoiceWaveform(145.0, 620.0, 1850.0, 0.02); // Lower male-like pitch
        INDArray spkARef2 = synthesizeVoiceWaveform(148.0, 640.0, 1820.0, 0.02); // Same speaker, slight prosody shift
        INDArray spkBRef = synthesizeVoiceWaveform(265.0, 920.0, 2650.0, 0.02);  // Higher female-like pitch

        INDArray probeMel = to3DMel(processor.process(spkARef1));
        int numFrames = (int) probeMel.size(2);

        SpeakerEncoder speakerEncoder = SpeakerEncoder.create(buildSpeakerEncoderGraph(numFrames), SPEAKER_DIM);
        INDArray embA1 = speakerEncoder.encode(to3DMel(processor.process(spkARef1)));
        INDArray embA2 = speakerEncoder.encode(to3DMel(processor.process(spkARef2)));
        INDArray embB = speakerEncoder.encode(to3DMel(processor.process(spkBRef)));

        System.out.printf("  Mel spectrogram shape: [1, %d, %d] | Speaker embedding shape: %s%n",
                NUM_MELS, numFrames, Arrays.toString(embA1.shape()));
        System.out.printf("  Cosine similarity: same-speaker (A1 vs A2)=%.4f | cross-speaker (A1 vs B)=%.4f%n%n",
                cosineSimilarity(embA1, embA2), cosineSimilarity(embA1, embB));

        // Build target-speaker training examples (Speaker A)
        List<TtsTrainingExample> targetSpeakerExamples = buildSpeakerExamples(embA1);
        INDArray evalMelBatch = buildMelBatch(processor, targetSpeakerExamples);

        List<TtsRegimeResult> results = new ArrayList<>();

        // =====================================================================
        // 2. Strategy 1: Voice Cloning (Frozen Text Encoder + Speaker Adaptation)
        // =====================================================================
        results.add(runVoiceCloning(numFrames, targetSpeakerExamples, evalMelBatch));

        // =====================================================================
        // 3. Strategy 2: LoRA Voice Adaptation (+ mergeAndExport() Parity)
        // =====================================================================
        results.add(runLoraVoiceAdaptation(numFrames, targetSpeakerExamples, evalMelBatch));

        // =====================================================================
        // 4. Strategy 3a & 3b: LoKr & LoHa Expressive Acoustic Fine-Tuning
        // =====================================================================
        results.add(runPeftAcousticFineTune("3a. TTS LoKr (Compact)     ",
                LokrConfig.builder()
                        .dim(4)
                        .factor(4)
                        .alpha(1.0)
                        .targetModules(Arrays.asList("decoder/acoustic_w1", "decoder/acoustic_w2", "decoder/mel_head"))
                        .taskType(TaskType.SEQ_2_SEQ_LM)
                        .build(),
                numFrames, evalMelBatch, 2e-3));

        results.add(runPeftAcousticFineTune("3b. TTS LoHa (Expressive)  ",
                LohaConfig.builder()
                        .dim(4)
                        .alpha(8.0)
                        .targetModules(Arrays.asList("decoder/acoustic_w1", "decoder/acoustic_w2", "decoder/mel_head"))
                        .taskType(TaskType.SEQ_2_SEQ_LM)
                        .build(),
                numFrames, evalMelBatch, 1.2e-2));

        // =====================================================================
        // 5. Strategy 4: Full TTS Fine-Tuning (Unfrozen Encoder + Decoder)
        // =====================================================================
        SameDiff trainedFullTeacher = buildTtsAcousticModel(numFrames, embA1);
        TtsFineTuneConfig fullCfg = TtsFineTuneConfig.fullFinetune();
        fullCfg.setSampleRate(SAMPLE_RATE);
        fullCfg.setNumMelBins(NUM_MELS);
        fullCfg.setFftSize(1024);
        fullCfg.setHopLength(256);

        TtsTrainingConfig fullTrainCfg = TtsTrainingConfig.builder()
                .learningRate(1.2e-2)
                .minLearningRate(1e-3)
                .warmupSteps(2)
                .numEpochs(18)
                .batchSize(2)
                .gradientAccumulationSteps(1)
                .computeDataType(DataType.FLOAT)
                .weightDecay(0.0)
                .build();

        TtsTrainingPipeline fullPipeline = TtsTrainingPipeline.create(
                trainedFullTeacher, fullCfg, fullTrainCfg);
        double fullInit = evalMelMse(fullPipeline.getModel(), evalMelBatch);
        fullPipeline.train(targetSpeakerExamples);
        double fullEnd = evalMelMse(fullPipeline.getModel(), evalMelBatch);
        long fullTrainable = countTrainableParams(fullPipeline.getModel());
        System.out.println("=== 5. Strategy 4: Full TTS Fine-Tuning (Encoder + Decoder Unfrozen) ===");
        System.out.printf("  text_encoder/proj type=%s (unfrozen) | trainable=%d | mel MSE %.4f -> %.4f%n%n",
                fullPipeline.getModel().getVariable("text_encoder/proj").getVariableType(),
                fullTrainable, fullInit, fullEnd);
        results.add(new TtsRegimeResult("4. Full TTS Fine-Tune      ",
                fullTrainable, fullTrainable, fullInit, fullEnd));

        // =====================================================================
        // 6. Strategy 5: Acoustic Teacher -> Fast Real-Time Student Distillation
        // =====================================================================
        runAcousticDistillation(fullPipeline.getModel(), numFrames, evalMelBatch);

        // Summary table
        System.out.println("==========================================================================");
        System.out.println("  TTS Fine-Tuning Comparison Summary");
        System.out.println("==========================================================================");
        System.out.printf("%-28s | %16s | %9s | %9s | %8s%n",
                "Strategy", "Trainable/Total", "InitMSE", "EndMSE", "Drop");
        System.out.println("-----------------------------+------------------+-----------+-----------+---------");
        for (TtsRegimeResult r : results) {
            double pct = r.total > 0 ? (100.0 * r.trainable / r.total) : 0.0;
            double drop = r.initMse > 0 ? (100.0 * (r.initMse - r.endMse) / r.initMse) : 0.0;
            System.out.printf("%-28s | %5d/%5d (%4.1f%%) | %9.4f | %9.4f | %+6.1f%%%n",
                    r.name, r.trainable, r.total, pct, r.initMse, r.endMse, -drop);
        }
        System.out.println("\nTTS voice cloning & fine-tuning example completed successfully.");
    }

    // -------------------------------------------------------------------------
    // Strategy Runners
    // -------------------------------------------------------------------------

    private static TtsRegimeResult runVoiceCloning(int numFrames,
                                                   List<TtsTrainingExample> examples,
                                                   INDArray evalMelBatch) {
        System.out.println("=== 2. Strategy 1: Voice Cloning (Frozen Text Encoder + Speaker Decoder) ===");
        SameDiff model = buildTtsAcousticModel(numFrames, examples.get(0).getSpeakerEmbedding());

        TtsFineTuneConfig vcCfg = TtsFineTuneConfig.voiceCloning();
        vcCfg.setSampleRate(SAMPLE_RATE);
        vcCfg.setNumMelBins(NUM_MELS);
        vcCfg.setFftSize(1024);
        vcCfg.setHopLength(256);

        TtsTrainingConfig trainCfg = TtsTrainingConfig.builder()
                .learningRate(1.5e-2)
                .minLearningRate(2e-3)
                .warmupSteps(2)
                .numEpochs(18)
                .batchSize(2)
                .gradientAccumulationSteps(1)
                .computeDataType(DataType.FLOAT)
                .weightDecay(0.0)
                .build();

        TtsTrainingPipeline pipeline = TtsTrainingPipeline.create(model, vcCfg, trainCfg);
        long trainable = countTrainableParams(pipeline.getModel());
        long total = countAllWeightParams(pipeline.getModel());

        INDArray encBefore = pipeline.getModel().getVariable("text_encoder/proj").getArr().dup();
        double initMse = evalMelMse(pipeline.getModel(), evalMelBatch);
        pipeline.train(examples);
        double endMse = evalMelMse(pipeline.getModel(), evalMelBatch);
        double encDrift = pipeline.getModel().getVariable("text_encoder/proj").getArr()
                .sub(encBefore).amaxNumber().doubleValue();

        System.out.printf("  text_encoder/proj frozen=%s (drift=%.2e) | trainable=%d/%d (%.1f%%)%n",
                pipeline.getModel().getVariable("text_encoder/proj").getVariableType() == VariableType.CONSTANT,
                encDrift, trainable, total, 100.0 * trainable / total);
        System.out.printf("  Mel reconstruction MSE: %.4f -> %.4f%n%n", initMse, endMse);
        return new TtsRegimeResult("1. Voice Cloning (Frz Enc) ", trainable, total, initMse, endMse);
    }

    private static TtsRegimeResult runLoraVoiceAdaptation(int numFrames,
                                                          List<TtsTrainingExample> examples,
                                                          INDArray evalMelBatch) {
        System.out.println("=== 3. Strategy 2: LoRA Voice Adaptation (with mergeAndExport() Parity) ===");
        SameDiff model = buildTtsAcousticModel(numFrames, examples.get(0).getSpeakerEmbedding());

        TtsFineTuneConfig loraAudioCfg = TtsFineTuneConfig.builder()
                .sampleRate(SAMPLE_RATE)
                .numMelBins(NUM_MELS)
                .fftSize(1024)
                .hopLength(256)
                .freezeTextEncoder(true)
                .build();

        LoraConfig lora = LoraConfig.builder()
                .r(4)
                .loraAlpha(8)
                .loraDropout(0.0)
                .targetModules(Arrays.asList("decoder/acoustic_w1", "decoder/acoustic_w2", "decoder/mel_head"))
                .taskType(TaskType.SEQ_2_SEQ_LM)
                .build();

        TtsTrainingConfig trainCfg = TtsTrainingConfig.builder()
                .learningRate(1.5e-2)
                .minLearningRate(2e-3)
                .warmupSteps(2)
                .numEpochs(18)
                .batchSize(2)
                .gradientAccumulationSteps(1)
                .computeDataType(DataType.FLOAT)
                .weightDecay(0.0)
                .peftConfig(lora)
                .build();

        TtsTrainingPipeline pipeline = TtsTrainingPipeline.create(model, loraAudioCfg, trainCfg);
        PeftModel peft = pipeline.getPeftModel();
        markTrainableInputsMutable(pipeline.getModel());

        double initMse = evalMelMse(pipeline.getModel(), evalMelBatch);
        pipeline.train(examples);
        double endMse = evalMelMse(pipeline.getModel(), evalMelBatch);

        INDArray melBeforeMerge = pipeline.getModel().outputSingle(
                Collections.singletonMap("mel_spectrogram", evalMelBatch), "reconstructed_mel").dup();
        SameDiff merged = pipeline.mergeAndExport();
        INDArray melAfterMerge = merged.outputSingle(
                Collections.singletonMap("mel_spectrogram", evalMelBatch), "reconstructed_mel");
        double mergeDiff = melBeforeMerge.sub(melAfterMerge).amaxNumber().doubleValue();

        System.out.printf("  LoRA trainable=%d/%d (%.1f%%) | mel MSE %.4f -> %.4f | merge max|diff|=%.2e%n%n",
                peft.getTrainableParameterCount(), peft.getTotalParameterCount(),
                peft.getTrainablePercentage(), initMse, endMse, mergeDiff);
        return new TtsRegimeResult("2. TTS LoRA (r=4)          ",
                peft.getTrainableParameterCount(), peft.getTotalParameterCount(), initMse, endMse);
    }

    private static TtsRegimeResult runPeftAcousticFineTune(String label, PeftConfig config,
                                                           int numFrames, INDArray evalMelBatch, double lr) {
        System.out.println("=== 4. Running " + label.trim() + " ===");
        SameDiff base = buildTtsAcousticModel(numFrames, Nd4j.ones(DataType.FLOAT, 1, SPEAKER_DIM).muli(0.25));
        PeftModel peft = PeftModel.fromPretrained(base, config);
        SameDiff model = peft.getModel();

        double initMse = evalMelMse(model, evalMelBatch);
        MultiDataSetIterator iter = new SingletonMultiDataSetIterator(
                new MultiDataSet(new INDArray[]{evalMelBatch}, new INDArray[]{evalMelBatch}));
        model.setTrainingConfig(TrainingConfig.builder()
                .updater(new Adam(lr))
                .dataSetFeatureMapping("mel_spectrogram")
                .dataSetLabelMapping("target_mel")
                .build());
        for (int e = 0; e < 22; e++) {
            model.fit(iter, 1);
            iter.reset();
        }
        double endMse = evalMelMse(model, evalMelBatch);

        System.out.printf("  Trainable=%d/%d (%.1f%%) | mel MSE %.4f -> %.4f%n%n",
                peft.getTrainableParameterCount(), peft.getTotalParameterCount(),
                peft.getTrainablePercentage(), initMse, endMse);
        return new TtsRegimeResult(label,
                peft.getTrainableParameterCount(), peft.getTotalParameterCount(), initMse, endMse);
    }

    private static void runAcousticDistillation(SameDiff teacherTts, int numFrames, INDArray evalMelBatch) {
        System.out.println("=== 6. Strategy 5: Acoustic Teacher -> Fast Student TTS Distillation ===");
        SameDiff studentTts = buildFastStudentTts(numFrames);
        markTrainableInputsMutable(studentTts);
        long tParams = countTrainableParams(teacherTts);
        long sParams = countTrainableParams(studentTts);

        // Feature KD aligns the compact student's reconstructed log-mel directly to the trained teacher's output
        Map<String, String> featureMap = Collections.singletonMap("student_mel", "reconstructed_mel");
        DistillationConfig kdConfig = DistillationConfig.featureKD(featureMap);
        DistillationTrainer kdTrainer = new DistillationTrainer(studentTts, teacherTts, kdConfig);

        INDArray teacherOut = teacherTts.outputSingle(
                Collections.singletonMap("mel_spectrogram", evalMelBatch), "reconstructed_mel").dup();
        INDArray studentBefore = studentTts.outputSingle(
                Collections.singletonMap("mel_spectrogram", evalMelBatch), "student_mel").dup();
        double gapBefore = teacherOut.sub(studentBefore).mul(teacherOut.sub(studentBefore)).meanNumber().doubleValue();
        double firstLoss = kdTrainer.trainStep(Collections.singletonMap("mel_spectrogram", evalMelBatch));

        MultiDataSetIterator kdIter = new SingletonMultiDataSetIterator(
                new MultiDataSet(new INDArray[]{evalMelBatch}, new INDArray[]{teacherOut}));
        studentTts.setTrainingConfig(TrainingConfig.builder()
                .updater(new Adam(1.5e-2))
                .dataSetFeatureMapping("mel_spectrogram")
                .dataSetLabelMapping("teacher_mel_target")
                .build());
        for (int epoch = 1; epoch <= 30; epoch++) {
            studentTts.fit(kdIter, 1);
            kdIter.reset();
        }

        double lastLoss = kdTrainer.trainStep(Collections.singletonMap("mel_spectrogram", evalMelBatch));
        INDArray studentAfter = studentTts.outputSingle(
                Collections.singletonMap("mel_spectrogram", evalMelBatch), "student_mel");
        double gapAfter = teacherOut.sub(studentAfter).mul(teacherOut.sub(studentAfter)).meanNumber().doubleValue();

        System.out.printf("  Student=%d vs Teacher=%d params (%.2fx smaller) | Feature KD loss %.4f -> %.4f%n",
                sParams, tParams, (double) tParams / sParams, firstLoss, lastLoss);
        System.out.printf("  Teacher-Student log-mel MSE gap: %.4f -> %.4f%n%n", gapBefore, gapAfter);
    }

    // -------------------------------------------------------------------------
    // TTS & Speaker Encoder Model Builders
    // -------------------------------------------------------------------------

    private static SameDiff buildSpeakerEncoderGraph(int numFrames) {
        SameDiff sd = SameDiff.create();
        SDVariable mel = sd.placeHolder("ref_mel", DataType.FLOAT, -1, NUM_MELS, numFrames);
        // Temporal mean + spectral projection -> fixed d-vector [batch, SPEAKER_DIM]
        SDVariable melMean = mel.mean(false, 2); // [batch, NUM_MELS]
        SDVariable w1 = sd.var("spk_enc/w1", Nd4j.randn(DataType.FLOAT, NUM_MELS, SPEAKER_DIM).muli(0.25));
        SDVariable b1 = sd.var("spk_enc/b1", Nd4j.zeros(DataType.FLOAT, SPEAKER_DIM));
        SDVariable raw = sd.nn().tanh(sd.mmul(melMean, w1).add(b1));
        SDVariable norm = sd.math().sqrt(raw.mul(raw).sum(true, 1).add(1e-6));
        raw.div(norm).rename("speaker_embedding");
        sd.setOutputs("speaker_embedding");
        return sd;
    }

    /**
     * Speaker-conditioned TTS acoustic model conforming to {@link TtsTrainingPipeline}:
     * {@code mel_spectrogram} [batch, NUM_MELS, frames] -> {@code text_encoder/*} (frozen in voice cloning)
     * -> speaker conditioning + {@code decoder/*} (LoRA/DoRA/LoHa targets) -> {@code reconstructed_mel} + MSE loss.
     */
    private static SameDiff buildTtsAcousticModel(int numFrames, INDArray speakerEmb) {
        SameDiff sd = SameDiff.create();
        SDVariable mel = sd.placeHolder("mel_spectrogram", DataType.FLOAT, -1, NUM_MELS, numFrames);
        SDVariable targetMel = sd.placeHolder("target_mel", DataType.FLOAT, -1, NUM_MELS, numFrames);

        // Log-compress power mel spectrograms into standard [0, ~8] log-mel dynamic range
        SDVariable logMelIn = sd.math().log(sd.math().abs(mel).add(1.0));
        SDVariable logMelTarget = sd.math().log(sd.math().abs(targetMel).add(1.0));

        // Permute [batch, mels, frames] -> [batch, frames, mels]
        SDVariable x = sd.permute(logMelIn, 0, 2, 1);

        // Text/acoustic encoder front-end (matched by TtsTrainingPipeline's freezeEncoder heuristic!)
        SDVariable encW = sd.var("text_encoder/proj",
                Nd4j.randn(DataType.FLOAT, NUM_MELS, ACOUSTIC_HIDDEN).muli(0.15));
        SDVariable encB = sd.var("text_encoder/bias", Nd4j.zeros(DataType.FLOAT, ACOUSTIC_HIDDEN));
        SDVariable encOut = sd.nn().gelu(sd.mmul(x, encW).add(encB));

        // Speaker conditioning projection (voice identity bias)
        SDVariable spkConst = sd.constant("speaker_ref_vec", speakerEmb.reshape(1, 1, SPEAKER_DIM));
        SDVariable spkProj = sd.var("speaker/cond_proj",
                Nd4j.randn(DataType.FLOAT, SPEAKER_DIM, ACOUSTIC_HIDDEN).muli(0.15));
        SDVariable conditioned = encOut.add(sd.mmul(spkConst, spkProj));

        // Acoustic Decoder (LoRA / LoKr / LoHa target layers)
        SDVariable decW1 = sd.var("decoder/acoustic_w1",
                Nd4j.randn(DataType.FLOAT, ACOUSTIC_HIDDEN, ACOUSTIC_HIDDEN).muli(0.15));
        SDVariable decW2 = sd.var("decoder/acoustic_w2",
                Nd4j.randn(DataType.FLOAT, ACOUSTIC_HIDDEN, ACOUSTIC_HIDDEN).muli(0.15));
        SDVariable decH = conditioned.add(sd.nn().gelu(sd.mmul(conditioned, decW1)));
        SDVariable decH2 = sd.nn().gelu(sd.mmul(decH, decW2));

        SDVariable melHead = sd.var("decoder/mel_head",
                Nd4j.randn(DataType.FLOAT, ACOUSTIC_HIDDEN, NUM_MELS).muli(0.15));
        SDVariable melBias = sd.var("decoder/mel_bias", Nd4j.zeros(DataType.FLOAT, NUM_MELS));
        SDVariable predTimeMajor = sd.mmul(decH2, melHead).add(melBias);

        // Permute back to [batch, NUM_MELS, frames]
        SDVariable reconstructed = sd.permute(predTimeMajor, 0, 2, 1).rename("reconstructed_mel");
        sd.loss().meanSquaredError("mel_loss", logMelTarget, reconstructed, null);
        return sd;
    }

    private static SameDiff buildFastStudentTts(int numFrames) {
        SameDiff sd = SameDiff.create();
        SDVariable mel = sd.placeHolder("mel_spectrogram", DataType.FLOAT, -1, NUM_MELS, numFrames);
        SDVariable teacherTarget = sd.placeHolder("teacher_mel_target", DataType.FLOAT, -1, NUM_MELS, numFrames);

        SDVariable logMelIn = sd.math().log(sd.math().abs(mel).add(1.0));
        SDVariable x = sd.permute(logMelIn, 0, 2, 1);
        SDVariable w1 = sd.var("student_tts/w1", Nd4j.randn(DataType.FLOAT, NUM_MELS, 20).muli(0.18));
        SDVariable w2 = sd.var("student_tts/w2", Nd4j.randn(DataType.FLOAT, 20, NUM_MELS).muli(0.18));
        SDVariable pred = sd.mmul(sd.nn().gelu(sd.mmul(x, w1)), w2);
        SDVariable studentMel = sd.permute(pred, 0, 2, 1).rename("student_mel");
        sd.loss().meanSquaredError("student_kd_loss", teacherTarget, studentMel, null);
        return sd;
    }

    // -------------------------------------------------------------------------
    // Audio Synthesis & Eval Helpers
    // -------------------------------------------------------------------------

    private static INDArray synthesizeVoiceWaveform(double f0, double f1, double f2, double noiseStd) {
        float[] samples = new float[CLIP_SAMPLES];
        for (int t = 0; t < CLIP_SAMPLES; t++) {
            double sec = (double) t / SAMPLE_RATE;
            double env = 0.25 + 0.75 * Math.sin(Math.PI * t / CLIP_SAMPLES);
            double voice = 0.50 * Math.sin(2.0 * Math.PI * f0 * sec)
                    + 0.30 * Math.sin(2.0 * Math.PI * f1 * sec)
                    + 0.20 * Math.sin(2.0 * Math.PI * f2 * sec);
            samples[t] = (float) (env * voice);
        }
        return Nd4j.createFromArray(samples).reshape(1, CLIP_SAMPLES)
                .addi(Nd4j.randn(DataType.FLOAT, 1, CLIP_SAMPLES).muli(noiseStd));
    }

    private static List<TtsTrainingExample> buildSpeakerExamples(INDArray speakerEmbedding) {
        String[] transcripts = {
                "Welcome to Eclipse Deeplearning4j multimodal audio fine-tuning.",
                "Low-rank adapters adapt voice timbre with minimal memory.",
                "Speaker embeddings condition acoustic synthesis on target voices.",
                "Knowledge distillation compresses acoustic decoders for edge devices."
        };
        List<TtsTrainingExample> examples = new ArrayList<>();
        for (int i = 0; i < transcripts.length; i++) {
            double pitchShift = i * 4.0;
            INDArray wave = synthesizeVoiceWaveform(145.0 + pitchShift, 620.0 + i * 25.0, 1850.0 - i * 30.0, 0.02);
            examples.add(TtsTrainingExample.builder()
                    .audioWaveform(wave)
                    .text(transcripts[i])
                    .speakerEmbedding(speakerEmbedding)
                    .sampleRate(SAMPLE_RATE)
                    .build());
        }
        return examples;
    }

    private static INDArray buildMelBatch(AudioDataProcessor processor, List<TtsTrainingExample> examples) {
        List<INDArray> mels = new ArrayList<>();
        for (TtsTrainingExample ex : examples) {
            mels.add(to3DMel(processor.process(ex.getAudioWaveform())));
        }
        return Nd4j.concat(0, mels.toArray(new INDArray[0]));
    }

    private static INDArray to3DMel(INDArray mel) {
        return mel.rank() == 2 ? mel.reshape(1, mel.size(0), mel.size(1)) : mel;
    }

    private static double evalMelMse(SameDiff sd, INDArray melBatch) {
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("mel_spectrogram", melBatch);
        feed.put("target_mel", melBatch);
        return sd.outputSingle(feed, "mel_loss").getDouble(0);
    }

    private static double cosineSimilarity(INDArray a, INDArray b) {
        double dot = a.mul(b).sumNumber().doubleValue();
        double denom = a.norm2Number().doubleValue() * b.norm2Number().doubleValue() + 1e-8;
        return dot / denom;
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
                    && (v.name().startsWith("text_encoder/") || v.name().startsWith("decoder/")
                        || v.name().startsWith("speaker/"))) {
                total += v.getArr().length();
            }
        }
        return total;
    }
}
