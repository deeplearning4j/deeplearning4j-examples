/*
 *
 * This program and the accompanying materials are made available under the
 *  terms of the Apache License, Version 2.0 which is available at
 *  https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for additional
 * information regarding copyright ownership.
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  License for the specific language governing permissions and limitations
 *  under the License.
 *
 *  SPDX-License-Identifier: Apache-2.0
 *
 */

package org.nd4j.examples.samediff.quickstart.modeling.audio;

import org.eclipse.deeplearning4j.audio.training.TtsTrainingPipeline;
import org.eclipse.deeplearning4j.audio.training.TtsTrainingExample;
import org.eclipse.deeplearning4j.audio.feature.AudioFeatureExtractor;
import org.eclipse.deeplearning4j.audio.transform.AudioPreprocessor;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.config.TtsFineTuneConfig;
import org.nd4j.autodiff.samediff.config.TtsTrainingConfig;
import org.nd4j.autodiff.samediff.config.LoraConfig;
import org.nd4j.autodiff.samediff.config.PeftConfig;
import org.nd4j.autodiff.samediff.config.TaskType;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.curation.audio.AudioDataProcessor;
import org.nd4j.linalg.factory.Nd4j;

import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * TTS Training Pipeline — Complete API Reference
 *
 * This example demonstrates the full Text-to-Speech (TTS) fine-tuning pipeline
 * using SameDiff and DL4J's audio processing stack.
 *
 * Sections covered:
 *
 *   1. TtsFineTuneConfig presets — voiceCloning, fullFinetune, withLora
 *   2. Custom TtsFineTuneConfig — builder pattern with all audio parameters
 *   3. TtsTrainingConfig — learning rate, LoRA/PEFT, mixed precision
 *   4. AudioDataProcessor — waveform normalization, mel-spectrogram, truncation
 *   5. TtsTrainingExample — assembling labeled audio examples for training
 *   6. Synthetic SameDiff model — minimal model with 2D weight matrices
 *   7. TtsTrainingPipeline — create, configure, and inspect the pipeline
 *   8. AudioFeatureExtractor — MFCC, mel-spectrogram, log-mel extraction
 *
 * Key classes:
 *   - {@link TtsFineTuneConfig} — Audio pre-processing and encoder freeze settings
 *   - {@link TtsTrainingConfig} — Optimizer, LoRA/PEFT, precision, batch settings
 *   - {@link AudioDataProcessor} — Normalize, mel-spectrogram, truncation utilities
 *   - {@link TtsTrainingExample} — Labeled (waveform, text) pairs for fine-tuning
 *   - {@link TtsTrainingPipeline} — Orchestrates model training end-to-end
 *   - {@link AudioFeatureExtractor} — General-purpose MFCC / mel-spectrogram extraction
 *   - {@link LoraConfig} — Low-Rank Adaptation configuration (extends PeftConfig)
 *   - {@link AudioPreprocessor} — Raw audio transforms (resampling, channel mixing)
 *
 * Important: Calling pipeline.train() requires a real model with proper SameDiff ops.
 * This example demonstrates API setup, configuration, and method signatures only.
 * Calling train() on a synthetic placeholder model will throw an exception at runtime.
 *
 * Run with:
 *   cd samediff-examples
 *   mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.modeling.audio.TtsTrainingPipelineExample"
 */
public class TtsTrainingPipelineExample {

    public static void main(String[] args) throws Exception {

        // ============================================================
        // 1. TTS FINE-TUNE CONFIG PRESETS
        // ============================================================
        System.out.println("=== 1. TtsFineTuneConfig Presets ===");

        // voiceCloning() — Freeze the text encoder, train only speaker embedding.
        // Ideal for cloning a new voice with a small reference audio dataset.
        TtsFineTuneConfig voiceCloningConfig = TtsFineTuneConfig.voiceCloning();
        System.out.println("  voiceCloning():");
        System.out.println("    freezeTextEncoder:      " + voiceCloningConfig.isFreezeTextEncoder());
        System.out.println("    trainSpeakerEmbedding:  " + voiceCloningConfig.isTrainSpeakerEmbedding());

        // fullFinetune() — All parameters trainable, including the text encoder.
        // Suitable for adapting a TTS model to a new language or accent at full capacity.
        TtsFineTuneConfig fullFinetuneConfig = TtsFineTuneConfig.fullFinetune();
        System.out.println("  fullFinetune():");
        System.out.println("    freezeTextEncoder:      " + fullFinetuneConfig.isFreezeTextEncoder());

        // withLora(rank) — Freeze the text encoder, attach LoRA adapters to the decoder.
        // Efficient fine-tuning: only rank-16 low-rank matrices are trained.
        TtsFineTuneConfig loraConfig16 = TtsFineTuneConfig.withLora(16);
        System.out.println("  withLora(16):");
        System.out.println("    freezeTextEncoder:      " + loraConfig16.isFreezeTextEncoder());
        System.out.println("    decoderLoraConfig set:  " + (loraConfig16.getDecoderLoraConfig() != null));

        // Print shared audio processing fields (same across all presets)
        System.out.println("  Shared audio parameters (defaults):");
        System.out.println("    sampleRate:    " + voiceCloningConfig.getSampleRate() + " Hz");
        System.out.println("    numMelBins:    " + voiceCloningConfig.getNumMelBins());
        System.out.println("    fftSize:       " + voiceCloningConfig.getFftSize());
        System.out.println("    hopLength:     " + voiceCloningConfig.getHopLength());
        System.out.println("    fMin:          " + voiceCloningConfig.getFMin() + " Hz");
        System.out.println("    fMax:          " + voiceCloningConfig.getFMax() + " Hz");
        System.out.println("    normalization: " + voiceCloningConfig.getNormalization());

        // AudioNormalization enum values
        System.out.println("  AudioNormalization enum values:");
        for (TtsFineTuneConfig.AudioNormalization norm : TtsFineTuneConfig.AudioNormalization.values()) {
            System.out.println("    " + norm);
        }
        // PEAK  — Divide by absolute maximum sample value; scales to [-1, 1]
        // RMS   — Divide by RMS level; preserves perceived loudness relationships
        // NONE  — No normalization applied; waveform passed through as-is

        // ============================================================
        // 2. CUSTOM TTS FINE-TUNE CONFIG
        // ============================================================
        System.out.println("\n=== 2. Custom TtsFineTuneConfig ===");

        // Build a fully customized config for a 22kHz model
        TtsFineTuneConfig ttsConfig = TtsFineTuneConfig.builder()
                .sampleRate(22050)                                    // 22.05 kHz audio
                .numMelBins(80)                                       // mel filterbank bins
                .fftSize(1024)                                        // STFT window size
                .hopLength(256)                                       // STFT hop (frame stride)
                .winLength(1024)                                      // window length (= fftSize)
                .fMin(0.0)                                            // lowest mel frequency (Hz)
                .fMax(8000.0)                                         // highest mel frequency (Hz)
                .logOffset(1e-6)                                      // log(mel + logOffset) for stability
                .freezeTextEncoder(true)                              // keep text encoder frozen
                .trainSpeakerEmbedding(true)                          // train speaker embedding
                .speakerEmbeddingDim(256)                             // speaker embedding dimension
                .maxAudioDuration(30.0)                               // max clip length in seconds
                .normalization(TtsFineTuneConfig.AudioNormalization.RMS)  // RMS normalization
                .build();

        System.out.println("  Custom config built:");
        System.out.println("    sampleRate:            " + ttsConfig.getSampleRate() + " Hz");
        System.out.println("    numMelBins:            " + ttsConfig.getNumMelBins());
        System.out.println("    fftSize:               " + ttsConfig.getFftSize());
        System.out.println("    hopLength:             " + ttsConfig.getHopLength());
        System.out.println("    winLength:             " + ttsConfig.getWinLength());
        System.out.println("    fMin:                  " + ttsConfig.getFMin());
        System.out.println("    fMax:                  " + ttsConfig.getFMax());
        System.out.println("    logOffset:             " + ttsConfig.getLogOffset());
        System.out.println("    freezeTextEncoder:     " + ttsConfig.isFreezeTextEncoder());
        System.out.println("    trainSpeakerEmbedding: " + ttsConfig.isTrainSpeakerEmbedding());
        System.out.println("    speakerEmbeddingDim:   " + ttsConfig.getSpeakerEmbeddingDim());
        System.out.println("    maxAudioDuration:      " + ttsConfig.getMaxAudioDuration() + " sec");
        System.out.println("    normalization:         " + ttsConfig.getNormalization());

        // Validation and derived properties
        ttsConfig.validate();  // throws IllegalStateException if config is inconsistent
        int maxSamples = ttsConfig.getMaxSamples();
        System.out.println("  Derived:");
        System.out.println("    getMaxSamples():           " + maxSamples
                + "  (" + ttsConfig.getMaxAudioDuration() + " sec * " + ttsConfig.getSampleRate() + " Hz)");
        // computeNumFrames: number of mel spectrogram frames for a given waveform length
        int numSamples = ttsConfig.getSampleRate() * 3;  // 3-second clip
        int numFrames = ttsConfig.computeNumFrames(numSamples);
        System.out.println("    computeNumFrames(" + numSamples + "): " + numFrames
                + "  (numSamples / hopLength)");

        // ============================================================
        // 3. TTS TRAINING CONFIG
        // ============================================================
        System.out.println("\n=== 3. TtsTrainingConfig ===");

        // Basic training config without PEFT
        TtsTrainingConfig basicTrainingConfig = TtsTrainingConfig.builder()
                .learningRate(1e-4)                    // peak learning rate
                .minLearningRate(1e-6)                 // cosine schedule minimum
                .warmupSteps(500)                      // linear warmup steps
                .numEpochs(10)                         // training epochs
                .batchSize(8)                          // examples per batch
                .maxAudioLengthSec(30.0)               // maximum audio clip length
                .gradientAccumulationSteps(2)          // accumulate gradients over N steps
                .computeDataType(DataType.BFLOAT16)    // mixed-precision compute type
                .weightDecay(0.01)                     // AdamW weight decay
                .build();

        System.out.println("  Basic training config:");
        System.out.println("    learningRate:               " + basicTrainingConfig.getLearningRate());
        System.out.println("    minLearningRate:            " + basicTrainingConfig.getMinLearningRate());
        System.out.println("    warmupSteps:                " + basicTrainingConfig.getWarmupSteps());
        System.out.println("    numEpochs:                  " + basicTrainingConfig.getNumEpochs());
        System.out.println("    batchSize:                  " + basicTrainingConfig.getBatchSize());
        System.out.println("    maxAudioLengthSec:          " + basicTrainingConfig.getMaxAudioLengthSec());
        System.out.println("    gradientAccumulationSteps:  " + basicTrainingConfig.getGradientAccumulationSteps());
        System.out.println("    computeDataType:            " + basicTrainingConfig.getComputeDataType());
        System.out.println("    weightDecay:                " + basicTrainingConfig.getWeightDecay());
        System.out.println("    peftConfig:                 " + basicTrainingConfig.getPeftConfig());

        // Training config with LoRA via PeftConfig interface.
        // LoraConfig implements PeftConfig, so the field type is PeftConfig.
        // r=16 means the low-rank decomposition rank (smaller = fewer params, less expressivity).
        // loraAlpha controls the scaling factor: effective_lr_scale = loraAlpha / r.
        // loraDropout applies dropout to LoRA activations during training.
        LoraConfig loraAdapterConfig = LoraConfig.builder()
                .r(16)                  // rank of the low-rank matrices
                .loraAlpha(32)          // LoRA scaling factor (alpha/r = 2.0 scaling)
                .loraDropout(0.05)      // dropout applied inside LoRA layers
                .build();

        TtsTrainingConfig loraTrainingConfig = TtsTrainingConfig.builder()
                .learningRate(1e-4)
                .minLearningRate(1e-6)
                .warmupSteps(500)
                .numEpochs(10)
                .batchSize(8)
                .maxAudioLengthSec(30.0)
                .gradientAccumulationSteps(2)
                .computeDataType(DataType.BFLOAT16)
                .weightDecay(0.01)
                .peftConfig(loraAdapterConfig)         // attach LoRA adapter (PeftConfig field)
                .build();

        System.out.println("  Training config with LoRA:");
        PeftConfig peft = loraTrainingConfig.getPeftConfig();
        System.out.println("    peftConfig type:   " + (peft != null ? peft.getClass().getSimpleName() : "null"));
        if (peft instanceof LoraConfig) {
            LoraConfig lc = (LoraConfig) peft;
            System.out.println("    r (rank):          " + lc.getR());
            System.out.println("    loraAlpha:         " + lc.getLoraAlpha());
            System.out.println("    loraDropout:       " + lc.getLoraDropout());
        }

        // ============================================================
        // 4. AUDIO DATA PROCESSOR
        // ============================================================
        System.out.println("\n=== 4. AudioDataProcessor ===");

        // AudioDataProcessor takes a TtsFineTuneConfig and applies all configured
        // audio transforms: normalization, mel-spectrogram computation, truncation.
        AudioDataProcessor processor = new AudioDataProcessor(ttsConfig);

        // Create a synthetic 1-second waveform at 24 kHz (shape [1, 24000])
        // Shape: [batch=1, numSamples=24000] (single channel)
        INDArray waveform1sec = Nd4j.rand(DataType.FLOAT, 1, 24000);
        System.out.println("  Synthetic waveform shape:  " + Arrays.toString(waveform1sec.shape()));

        // normalizeAudio: applies the normalization strategy configured in TtsFineTuneConfig
        INDArray normalized = processor.normalizeAudio(waveform1sec);
        System.out.println("  normalizeAudio() output:   " + Arrays.toString(normalized.shape()));

        // computeMelSpectrogram: STFT -> mel filterbank -> log compression
        // Output shape: [batch, numMelBins, numFrames]
        INDArray melSpec = processor.computeMelSpectrogram(waveform1sec);
        System.out.println("  computeMelSpectrogram():   " + Arrays.toString(melSpec.shape())
                + "  [batch, numMelBins=" + ttsConfig.getNumMelBins() + ", numFrames]");

        // process: convenience method that runs normalizeAudio then computeMelSpectrogram
        INDArray processed = processor.process(waveform1sec);
        System.out.println("  process() output:          " + Arrays.toString(processed.shape()));

        // truncate: clips waveform to config.getMaxSamples() if longer
        // Create a 35-second waveform to demonstrate truncation
        INDArray longWaveform = Nd4j.rand(DataType.FLOAT, 1, 22050 * 35);
        System.out.println("  Long waveform shape:       " + Arrays.toString(longWaveform.shape())
                + "  (35 sec)");
        INDArray truncated = processor.truncate(longWaveform);
        System.out.println("  truncate() output:         " + Arrays.toString(truncated.shape())
                + "  (capped at " + ttsConfig.getMaxSamples() + " samples = "
                + ttsConfig.getMaxAudioDuration() + " sec)");

        // computeNumFrames: same formula as TtsFineTuneConfig.computeNumFrames()
        int processorFrames = processor.computeNumFrames(22050 * 3);  // 3-second clip
        System.out.println("  computeNumFrames(66150):   " + processorFrames);

        // ============================================================
        // 5. TRAINING EXAMPLES
        // ============================================================
        System.out.println("\n=== 5. TtsTrainingExample ===");

        // Build a 22 kHz waveform (shape [1, numSamples])
        INDArray waveform22k = Nd4j.rand(DataType.FLOAT, 1, 22050 * 5);  // 5-second clip

        // Minimal example: waveform and text are @NonNull fields
        TtsTrainingExample basicExample = TtsTrainingExample.builder()
                .audioWaveform(waveform22k)            // @NonNull — raw audio samples
                .text("Hello, this is a test.")        // @NonNull — transcript / conditioning text
                .sampleRate(22050)                     // sample rate of the provided waveform
                .build();

        System.out.println("  Basic TtsTrainingExample:");
        System.out.println("    text:          \"" + basicExample.getText() + "\"");
        System.out.println("    sampleRate:    " + basicExample.getSampleRate());
        System.out.println("    audioWaveform: " + Arrays.toString(basicExample.getAudioWaveform().shape()));
        System.out.println("    speakerEmb:    " + basicExample.getSpeakerEmbedding());

        // Example with an explicit speaker embedding vector.
        // The speaker embedding dimension must match speakerEmbeddingDim in TtsFineTuneConfig.
        INDArray speakerEmb = Nd4j.rand(DataType.FLOAT, 256);  // 256-dim speaker vector
        TtsTrainingExample speakerExample = TtsTrainingExample.builder()
                .audioWaveform(waveform22k)
                .text("Welcome to the text-to-speech demo.")
                .sampleRate(22050)
                .speakerEmbedding(speakerEmb)          // optional — pre-computed speaker vector
                .build();

        System.out.println("  TtsTrainingExample with speaker embedding:");
        System.out.println("    text:          \"" + speakerExample.getText() + "\"");
        System.out.println("    speakerEmb:    " + Arrays.toString(speakerExample.getSpeakerEmbedding().shape()));

        // Collect examples into a list for batch training
        List<TtsTrainingExample> trainingExamples = new ArrayList<>();
        trainingExamples.add(basicExample);
        trainingExamples.add(speakerExample);

        // Additional synthetic examples
        String[] sampleTexts = {
                "The quick brown fox jumps over the lazy dog.",
                "Deep learning enables machines to understand speech.",
                "This model was fine-tuned on custom voice data."
        };
        for (String text : sampleTexts) {
            INDArray audio = Nd4j.rand(DataType.FLOAT, 1, 22050 * 4);  // 4-second clips
            trainingExamples.add(TtsTrainingExample.builder()
                    .audioWaveform(audio)
                    .text(text)
                    .sampleRate(22050)
                    .build());
        }
        System.out.println("  Total training examples prepared: " + trainingExamples.size());

        // ============================================================
        // 6. BUILD RUNNABLE SYNTHETIC TTS MODEL
        // ============================================================
        System.out.println("\n=== 6. Runnable Synthetic SameDiff TTS Model ===");

        // Build a compact encoder-decoder SameDiff model matching TtsTrainingPipeline's
        // input/label contract ("mel_spectrogram" and "target_mel" of shape [1, melBins, frames])
        // with encoder weights ("encoder.*") that voiceCloning freezes and 2-D decoder weights
        // that LoRA targets automatically.
        TtsFineTuneConfig liveTtsConfig = TtsFineTuneConfig.builder()
                .sampleRate(22050)
                .fftSize(512)
                .hopLength(128)
                .winLength(512)
                .numMelBins(40)
                .fMin(0.0)
                .fMax(8000.0)
                .normalization(TtsFineTuneConfig.AudioNormalization.PEAK)
                .freezeTextEncoder(true)
                .build();
        AudioDataProcessor liveProcessor = new AudioDataProcessor(liveTtsConfig);
        INDArray probeMel = liveProcessor.process(Nd4j.randn(DataType.FLOAT, 1, 11025));
        int liveMelBins = (int) (probeMel.rank() == 3 ? probeMel.size(1) : probeMel.size(0));
        int liveFrames = (int) (probeMel.rank() == 3 ? probeMel.size(2) : probeMel.size(1));

        SameDiff fullModel = buildRunnableTtsModel(liveMelBins, liveFrames);
        SameDiff loraModel = buildRunnableTtsModel(liveMelBins, liveFrames);

        System.out.println("  Synthetic model variables (melBins=" + liveMelBins + ", frames=" + liveFrames + "):");
        for (String name : fullModel.variableNames()) {
            INDArray arr = fullModel.getVariable(name).getArr();
            System.out.println("    " + name + "  shape=" + (arr != null ? Arrays.toString(arr.shape()) : "graph-node"));
        }
        System.out.println("  Total variables: " + fullModel.variableNames().size());

        // ============================================================
        // 7. TTS TRAINING PIPELINE — LIVE TRAINING & MERGE
        // ============================================================
        System.out.println("\n=== 7. TtsTrainingPipeline (Live Training & LoRA Merge) ===");

        TtsTrainingConfig liveFullTrainConfig = TtsTrainingConfig.builder()
                .learningRate(1e-3)
                .minLearningRate(1e-4)
                .warmupSteps(1)
                .numEpochs(2)
                .batchSize(1)
                .gradientAccumulationSteps(1)
                .computeDataType(DataType.FLOAT)
                .weightDecay(0.0)
                .build();

        TtsTrainingPipeline pipelineNoPeft = TtsTrainingPipeline.create(
                fullModel, liveTtsConfig, liveFullTrainConfig);

        System.out.println("  Pipeline (no PEFT, frozen encoder):");
        System.out.println("    getModel():          " + (pipelineNoPeft.getModel() != null ? "SameDiff[ok]" : "null"));
        System.out.println("    getPeftModel():      " + pipelineNoPeft.getPeftModel()
                + "  (null — full decoder fine-tune)");
        System.out.println("    encoder.weight type: "
                + pipelineNoPeft.getModel().getVariable("encoder.weight").getVariableType()
                + "  (expected: " + VariableType.CONSTANT + ")");

        // Prepare uniform-length 0.5-second synthetic clips matching liveFrames
        List<TtsTrainingExample> liveExamples = new ArrayList<>();
        for (int i = 0; i < 3; i++) {
            liveExamples.add(TtsTrainingExample.builder()
                    .audioWaveform(Nd4j.randn(DataType.FLOAT, 1, 11025))
                    .text("Synthetic voice training sample " + i)
                    .sampleRate(22050)
                    .build());
        }

        // Pipeline with LoRA adapters on decoder 2-D weights
        LoraConfig liveLora = LoraConfig.builder()
                .r(4)
                .loraAlpha(8)
                .loraDropout(0.0)
                .taskType(TaskType.SEQ_2_SEQ_LM)
                .build();

        TtsTrainingConfig liveLoraTrainConfig = TtsTrainingConfig.builder()
                .learningRate(1e-3)
                .minLearningRate(1e-4)
                .warmupSteps(1)
                .numEpochs(2)
                .batchSize(1)
                .gradientAccumulationSteps(1)
                .computeDataType(DataType.FLOAT)
                .weightDecay(0.0)
                .peftConfig(liveLora)
                .build();

        TtsTrainingPipeline pipelineLora = TtsTrainingPipeline.create(
                loraModel, liveTtsConfig, liveLoraTrainConfig);

        System.out.println("  Pipeline (with LoRA):");
        System.out.println("    getPeftModel():      " + (pipelineLora.getPeftModel() != null
                ? "PeftModel[LoRA-wrapped]" : "null"));
        System.out.println("    trainable params:    " + pipelineLora.getPeftModel().getTrainableParameterCount()
                + " / " + pipelineLora.getPeftModel().getTotalParameterCount());

        System.out.println("  Running pipelineLora.train(liveExamples) for " + liveLoraTrainConfig.getNumEpochs() + " epochs...");
        pipelineLora.train(liveExamples);

        System.out.println("  Merging LoRA adapters via pipelineLora.mergeAndExport()...");
        SameDiff mergedModel = pipelineLora.mergeAndExport();
        INDArray testMel = probeMel.rank() == 2
                ? probeMel.reshape(1, liveMelBins, liveFrames)
                : probeMel;
        INDArray reconstructed = mergedModel.outputSingle(
                Collections.singletonMap("mel_spectrogram", testMel), "reconstructed_mel");
        System.out.println("    Merged model variables:      " + mergedModel.variableNames().size());
        System.out.println("    Reconstructed mel shape:     " + Arrays.toString(reconstructed.shape()));

        // ============================================================
        // 8. AUDIO FEATURE EXTRACTOR
        // ============================================================
        System.out.println("\n=== 8. AudioFeatureExtractor ===");

        // AudioFeatureExtractor provides general-purpose audio feature extraction
        // independent of TtsFineTuneConfig. Useful for downstream tasks like
        // speaker verification, speech classification, or analysis.
        AudioFeatureExtractor featureExtractor = AudioFeatureExtractor.builder()
                .sampleRate(22050)    // input audio sample rate
                .fftSize(2048)        // STFT analysis window size
                .hopLength(512)       // STFT hop size (frame stride)
                .numMelBins(128)      // number of mel filterbank channels
                .numMfcc(13)          // number of MFCC coefficients to extract
                .build();

        System.out.println("  AudioFeatureExtractor config:");
        System.out.println("    sampleRate:  " + featureExtractor.getSampleRate());
        System.out.println("    fftSize:     " + featureExtractor.getFftSize());
        System.out.println("    hopLength:   " + featureExtractor.getHopLength());
        System.out.println("    numMelBins:  " + featureExtractor.getNumMelBins());
        System.out.println("    numMfcc:     " + featureExtractor.getNumMfcc());

        // Create a 1-second test audio clip at 22 kHz
        INDArray testAudio = Nd4j.rand(DataType.FLOAT, 1, 22050);

        // extractMfcc: STFT -> mel filterbank -> log -> DCT -> first numMfcc coefficients
        // Output shape: [batch, numMfcc, numFrames]
        INDArray mfcc = featureExtractor.extractMfcc(testAudio);
        System.out.println("  extractMfcc():            " + Arrays.toString(mfcc.shape())
                + "  [batch, numMfcc=13, numFrames]");

        // extractMelSpectrogram: STFT -> mel filterbank (linear scale)
        // Output shape: [batch, numMelBins, numFrames]
        INDArray melSpectrogram = featureExtractor.extractMelSpectrogram(testAudio);
        System.out.println("  extractMelSpectrogram():  " + Arrays.toString(melSpectrogram.shape())
                + "  [batch, numMelBins=128, numFrames]");

        // extractLogMelSpectrogram: STFT -> mel filterbank -> log(mel + offset)
        // Output shape: [batch, numMelBins, numFrames] — log-compressed for neural nets
        INDArray logMel = featureExtractor.extractLogMelSpectrogram(testAudio);
        System.out.println("  extractLogMelSpectrogram():" + Arrays.toString(logMel.shape())
                + "  [batch, numMelBins=128, numFrames]  (log-compressed)");

        System.out.println("\nTTS Training Pipeline example completed successfully.");
        System.out.println("To use this pipeline with a real TTS model:");
        System.out.println("  1. Import a pre-trained TTS model via GGMLModelImport or KerasModelImport");
        System.out.println("  2. Configure TtsFineTuneConfig matching the model's audio parameters");
        System.out.println("  3. Prepare TtsTrainingExample instances from your voice dataset");
        System.out.println("  4. Call pipeline.train(trainingExamples) or pipeline.train(iterator, steps)");
        System.out.println("  5. Call pipeline.mergeAndExport() to obtain the final merged model");
    }

    /**
     * Build a compact encoder-decoder SameDiff TTS model matching {@link TtsTrainingPipeline}'s
     * mel spectrogram input/label names ({@code mel_spectrogram}, {@code target_mel}) and MSE loss.
     */
    private static SameDiff buildRunnableTtsModel(int melBins, int frames) {
        SameDiff sd = SameDiff.create();
        SDVariable encoderW = sd.var("encoder.weight",
                Nd4j.randn(DataType.FLOAT, melBins, melBins).muli(0.02));
        SDVariable decoderW = sd.var("decoder.weight",
                Nd4j.randn(DataType.FLOAT, melBins, melBins).muli(0.02));

        SDVariable melInput = sd.placeHolder("mel_spectrogram", DataType.FLOAT, 1, melBins, frames);
        SDVariable target = sd.placeHolder("target_mel", DataType.FLOAT, 1, melBins, frames);

        SDVariable flat = melInput.reshape(melBins, frames);
        SDVariable encOut = sd.mmul(encoderW, flat);
        SDVariable decOut = sd.mmul(decoderW, encOut);
        SDVariable recon = decOut.reshape(1, melBins, frames).rename("reconstructed_mel");

        sd.loss.meanSquaredError("loss", target, recon, null);
        return sd;
    }
}
