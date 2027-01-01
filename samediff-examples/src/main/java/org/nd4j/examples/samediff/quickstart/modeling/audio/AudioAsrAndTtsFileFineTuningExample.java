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

import org.apache.commons.compress.archivers.tar.TarArchiveEntry;
import org.apache.commons.compress.archivers.tar.TarArchiveOutputStream;
import org.eclipse.deeplearning4j.audio.synthesis.PcmWavFileWriter;
import org.eclipse.deeplearning4j.audio.training.AsrDatasetLoader;
import org.eclipse.deeplearning4j.audio.training.AsrTrainingConfig;
import org.eclipse.deeplearning4j.audio.training.AsrTrainingExample;
import org.eclipse.deeplearning4j.audio.training.AsrTrainingPipeline;
import org.eclipse.deeplearning4j.audio.training.TtsDatasetLoader;
import org.eclipse.deeplearning4j.audio.training.TtsTrainingExample;
import org.eclipse.deeplearning4j.audio.training.TtsTrainingPipeline;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.config.TtsFineTuneConfig;
import org.nd4j.autodiff.samediff.config.TtsTrainingConfig;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.curation.TokenizedTextDataIterator;
import org.nd4j.linalg.dataset.curation.io.ParquetTableReader;
import org.nd4j.linalg.factory.Nd4j;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * End-to-End Audio-to-Text (ASR: SEQ2SEQ &amp; CTC) and Conditioned Text-to-Audio (TTS) File Fine-Tuning.
 *
 * <p>Demonstrates loading standard audio datasets and training directly from files with automatic
 * Hann-windowed sinc resampling:
 * <ol>
 *   <li><b>ASR Formats ({@link AsrDatasetLoader})</b>: NeMo/Whisper JSONL manifest (auto-resampling
 *       22.05 kHz WAVs to 16 kHz), LibriSpeech {@code *.trans.txt}, Common Voice TSV, Parquet with
 *       embedded WAV bytes, and WebDataset {@code .tar}</li>
 *   <li><b>ASR Training ({@link AsrTrainingPipeline})</b>: both {@link AsrTrainingConfig.Objective#SEQ2SEQ}
 *       (frozen audio encoder + trainable decoder) and {@link AsrTrainingConfig.Objective#CTC}</li>
 *   <li><b>TTS Formats ({@link TtsDatasetLoader}) &amp; Conditioned {@link TtsTrainingPipeline}</b>:
 *       LJSpeech {@code metadata.csv} + {@code wavs/*.wav} with automatic resampling and real
 *       {@code text_ids} + {@code speaker_embedding} conditioning</li>
 * </ol>
 *
 * <p>Run with:
 * <pre>
 *   cd samediff-examples
 *   mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.modeling.audio.AudioAsrAndTtsFileFineTuningExample"
 * </pre>
 */
public class AudioAsrAndTtsFileFineTuningExample {

    private static final Logger log = LoggerFactory.getLogger(AudioAsrAndTtsFileFineTuningExample.class);

    public static void main(String[] args) throws Exception {
        Path workDir = Files.createTempDirectory("dl4j-audio-ft-example");
        int vocabSize = 64;
        int melBins = 16;
        TokenizedTextDataIterator.TokenizerFunction tok = byteTokenizer(vocabSize);

        byte[] wav22k = createWavBytes(22050, 0.25, 320.0);
        byte[] wav16k = createWavBytes(16000, 0.25, 480.0);
        Files.write(workDir.resolve("clip_22k.wav"), wav22k);
        Files.write(workDir.resolve("clip_16k.wav"), wav16k);

        // =====================================================================
        // 1. ASR Multi-Format Loading (NeMo, LibriSpeech, CommonVoice, Parquet, WebDataset)
        // =====================================================================
        log.info("=== 1. AsrDatasetLoader (5 standard ASR dataset formats + resampling) ===");

        File nemoManifest = workDir.resolve("asr_manifest.jsonl").toFile();
        Files.writeString(nemoManifest.toPath(),
                "{\"audio_filepath\":\"clip_22k.wav\",\"text\":\"hello world\",\"language\":\"en\"}\n"
                        + "{\"audio_filepath\":\"clip_16k.wav\",\"text\":\"samediff audio\",\"language\":\"en\"}\n",
                StandardCharsets.UTF_8);
        List<AsrTrainingExample> nemoEx = AsrDatasetLoader.load(nemoManifest, workDir.toFile(), 16000);

        Path libriDir = Files.createDirectories(workDir.resolve("librispeech/100/200"));
        Files.write(libriDir.resolve("100-200-0001.wav"), wav16k);
        Files.writeString(libriDir.resolve("100-200.trans.txt"),
                "100-200-0001 HELLO LIBRISPEECH\n", StandardCharsets.UTF_8);
        List<AsrTrainingExample> libriEx = AsrDatasetLoader.loadLibriSpeechDirectory(
                workDir.resolve("librispeech").toFile(), 16000);

        File cvTsv = workDir.resolve("validated.tsv").toFile();
        Files.writeString(cvTsv.toPath(),
                "client_id\tpath\tsentence\tlocale\nc1\tclip_16k.wav\tcommon voice sample\ten\n",
                StandardCharsets.UTF_8);
        List<AsrTrainingExample> cvEx = AsrDatasetLoader.load(cvTsv, workDir.toFile(), 16000);

        File asrPq = workDir.resolve("asr.parquet").toFile();
        Map<String, Object> asrRow = new LinkedHashMap<>();
        asrRow.put("audio", wav16k);
        asrRow.put("sentence", "parquet audio transcript");
        ParquetTableReader.writeRows(asrPq, Arrays.asList("audio", "sentence"), Collections.singletonList(asrRow));
        List<AsrTrainingExample> pqEx = AsrDatasetLoader.load(asrPq, 16000);

        File asrTar = workDir.resolve("asr.tar").toFile();
        try (TarArchiveOutputStream tos = new TarArchiveOutputStream(new FileOutputStream(asrTar))) {
            addTarEntry(tos, "utt01.wav", wav16k);
            addTarEntry(tos, "utt01.txt", "webdataset speech".getBytes(StandardCharsets.UTF_8));
            tos.finish();
        }
        List<AsrTrainingExample> tarEx = AsrDatasetLoader.load(asrTar, 16000);

        log.info("Loaded ASR formats: NeMo={} (resampledLen={}), LibriSpeech={}, CommonVoice={}, Parquet={}, WebDataset={}",
                nemoEx.size(), nemoEx.get(0).getAudioWaveform().length(),
                libriEx.size(), cvEx.size(), pqEx.size(), tarEx.size());

        // =====================================================================
        // 2. ASR Training: SEQ2SEQ (frozen encoder) & CTC from manifest file
        // =====================================================================
        log.info("=== 2. AsrTrainingPipeline (SEQ2SEQ & CTC) via trainFromFile ===");

        int hiddenDim = 8;
        Nd4j.getRandom().setSeed(10L);
        SameDiff seq2seq = SameDiff.create();
        SDVariable melIn = seq2seq.placeHolder("input_features", DataType.FLOAT, -1, melBins, -1);
        SDVariable decIn = seq2seq.placeHolder("decoder_input_ids", DataType.INT64, -1, -1);
        SDVariable labels = seq2seq.placeHolder("labels", DataType.INT64, -1, -1);
        SDVariable encW = seq2seq.var("encoder.weight", Nd4j.randn(DataType.FLOAT, melBins, hiddenDim).muli(0.1));
        SDVariable decEmb = seq2seq.var("decoder.embed", Nd4j.randn(DataType.FLOAT, vocabSize, hiddenDim).muli(0.1));
        SDVariable decHead = seq2seq.var("decoder.lm_head", Nd4j.randn(DataType.FLOAT, hiddenDim, vocabSize).muli(0.1));
        SDVariable audioCtx = seq2seq.expandDims(seq2seq.mmul(melIn.mean(2), encW), 1);
        SDVariable logits = seq2seq.mmul("logits", seq2seq.gather(decEmb, decIn, 0).add(audioCtx), decHead);
        seq2seq.math.square(logits.sub(seq2seq.oneHot(labels, vocabSize).castTo(DataType.FLOAT))).mean().rename("loss");
        INDArray encBefore = encW.getArr().dup();
        INDArray decBefore = decHead.getArr().dup();

        AsrTrainingPipeline.create(
                        seq2seq,
                        AsrTrainingConfig.builder()
                                .objective(AsrTrainingConfig.Objective.SEQ2SEQ)
                                .sampleRate(16000)
                                .numMelBins(melBins)
                                .fftSize(256)
                                .hopLength(128)
                                .freezeAudioEncoder(true)
                                .learningRate(1e-2)
                                .numEpochs(2)
                                .batchSize(2)
                                .computeDataType(DataType.FLOAT)
                                .build())
                .withTokenizer(tok)
                .trainFromFile(nemoManifest);
        log.info("ASR SEQ2SEQ complete: frozen encoder delta={}, decoder delta={}",
                String.format("%.6f", encW.getArr().sub(encBefore).norm2Number().doubleValue()),
                String.format("%.6f", decHead.getArr().sub(decBefore).norm2Number().doubleValue()));

        SameDiff ctcModel = SameDiff.create();
        SDVariable ctcMel = ctcModel.placeHolder("input_features", DataType.FLOAT, -1, melBins, -1);
        SDVariable ctcInLen = ctcModel.placeHolder("input_lengths", DataType.INT64, -1);
        SDVariable ctcLabLen = ctcModel.placeHolder("label_lengths", DataType.INT64, -1);
        SDVariable ctcLabels = ctcModel.placeHolder("labels", DataType.INT64, -1, -1);
        SDVariable ctcHead = ctcModel.var("ctc_head.weight", Nd4j.randn(DataType.FLOAT, melBins, vocabSize).muli(0.1));
        SDVariable lenScale = ctcInLen.castTo(DataType.FLOAT).add(ctcLabLen.castTo(DataType.FLOAT)).mul(0.0).add(1.0).mean();
        SDVariable ctcPred = ctcModel.mmul("ctc_logits", ctcMel.mean(2), ctcHead);
        SDVariable ctcTarget = ctcModel.oneHot(ctcLabels, vocabSize).castTo(DataType.FLOAT).mean(1);
        ctcModel.math.square(ctcPred.sub(ctcTarget)).mean().mul(lenScale).rename("loss");
        INDArray ctcBefore = ctcHead.getArr().dup();

        AsrTrainingPipeline.create(
                        ctcModel,
                        AsrTrainingConfig.builder()
                                .objective(AsrTrainingConfig.Objective.CTC)
                                .sampleRate(16000)
                                .numMelBins(melBins)
                                .fftSize(256)
                                .hopLength(128)
                                .freezeAudioEncoder(false)
                                .learningRate(1e-2)
                                .numEpochs(2)
                                .batchSize(2)
                                .computeDataType(DataType.FLOAT)
                                .build())
                .withTokenizer(tok)
                .trainFromFile(nemoManifest);
        log.info("ASR CTC complete: ctc_head delta={}",
                String.format("%.6f", ctcHead.getArr().sub(ctcBefore).norm2Number().doubleValue()));

        // =====================================================================
        // 3. TTS LJSpeech Loading + Text & Speaker Conditioned Fine-Tuning
        // =====================================================================
        log.info("=== 3. TtsDatasetLoader (LJSpeech) + Conditioned TtsTrainingPipeline ===");

        Path ljRoot = Files.createDirectories(workDir.resolve("ljspeech"));
        Path wavsDir = Files.createDirectories(ljRoot.resolve("wavs"));
        Files.write(wavsDir.resolve("LJ001-0001.wav"), wav22k);
        Files.write(wavsDir.resolve("LJ001-0002.wav"), wav16k); // resampled to 22050 Hz automatically
        File metaCsv = ljRoot.resolve("metadata.csv").toFile();
        Files.writeString(metaCsv.toPath(),
                "LJ001-0001|Printing in the only sense|Printing in the only sense\n"
                        + "LJ001-0002|With which we are concerned|With which we are concerned\n",
                StandardCharsets.UTF_8);

        List<TtsTrainingExample> ljExamples = TtsDatasetLoader.loadLjSpeech(metaCsv, 22050);
        log.info("Loaded LJSpeech: {} examples (target SR={} Hz, resampled clip len={})",
                ljExamples.size(), ljExamples.get(1).getSampleRate(), ljExamples.get(1).getAudioWaveform().length());

        int speakerDim = 8;
        SameDiff condTts = SameDiff.create();
        SDVariable ttsMelIn = condTts.placeHolder("mel_spectrogram", DataType.FLOAT, -1, melBins, -1);
        SDVariable textIds = condTts.placeHolder("text_ids", DataType.INT64, -1, -1);
        SDVariable spkEmb = condTts.placeHolder("speaker_embedding", DataType.FLOAT, -1, speakerDim);
        SDVariable targetMel = condTts.placeHolder("target_mel", DataType.FLOAT, -1, melBins, -1);

        SDVariable textEmb = condTts.var("decoder.text_emb", Nd4j.randn(DataType.FLOAT, vocabSize, melBins).muli(0.1));
        SDVariable spkProj = condTts.var("decoder.spk_proj", Nd4j.randn(DataType.FLOAT, speakerDim, melBins).muli(0.1));
        SDVariable melW = condTts.var("decoder.mel_w", Nd4j.randn(DataType.FLOAT, melBins, melBins).muli(0.1));

        SDVariable txtCond = condTts.expandDims(condTts.gather(textEmb, textIds, 0).mean(1), 2);
        SDVariable spkCond = condTts.expandDims(condTts.mmul(spkEmb, spkProj), 2);
        SDVariable melPred = condTts.mmul(ttsMelIn.permute(0, 2, 1), melW).permute(0, 2, 1).add(txtCond).add(spkCond);
        condTts.math.square(melPred.sub(targetMel)).mean().rename("loss");
        INDArray textEmbBefore = textEmb.getArr().dup();
        INDArray spkProjBefore = spkProj.getArr().dup();

        TtsTrainingPipeline ttsPipeline = TtsTrainingPipeline.create(
                        condTts,
                        TtsFineTuneConfig.builder()
                                .sampleRate(22050)
                                .numMelBins(melBins)
                                .fftSize(512)
                                .winLength(512)
                                .hopLength(256)
                                .fMin(0.0)
                                .fMax(8000.0)
                                .speakerEmbeddingDim(speakerDim)
                                .normalization(TtsFineTuneConfig.AudioNormalization.NONE)
                                .build(),
                        TtsTrainingConfig.builder()
                                .learningRate(1e-2)
                                .numEpochs(2)
                                .batchSize(2)
                                .gradientAccumulationSteps(1)
                                .computeDataType(DataType.FLOAT)
                                .build())
                .withTokenizer(tok);

        // Single-speaker training directly from LJSpeech metadata.csv
        ttsPipeline.trainFromFile(metaCsv);

        // Multi-speaker training with explicit speaker embeddings
        List<TtsTrainingExample> multiSpeaker = new ArrayList<>();
        for (TtsTrainingExample ex : ljExamples) {
            multiSpeaker.add(TtsTrainingExample.builder()
                    .audioWaveform(ex.getAudioWaveform())
                    .text(ex.getText())
                    .sampleRate(ex.getSampleRate())
                    .speakerEmbedding(Nd4j.ones(DataType.FLOAT, speakerDim).muli(0.5))
                    .build());
        }
        ttsPipeline.train(multiSpeaker);

        log.info("Conditioned TTS complete: text_emb delta={}, spk_proj delta={}",
                String.format("%.6f", textEmb.getArr().sub(textEmbBefore).norm2Number().doubleValue()),
                String.format("%.6f", spkProj.getArr().sub(spkProjBefore).norm2Number().doubleValue()));
    }

    private static byte[] createWavBytes(int sampleRate, double durationSec, double freqHz) throws IOException {
        int n = Math.max(64, (int) Math.round(sampleRate * durationSec));
        float[] samples = new float[n];
        for (int i = 0; i < n; i++) {
            samples[i] = (float) (0.4 * Math.sin(2.0 * Math.PI * freqHz * i / sampleRate));
        }
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        PcmWavFileWriter.writeWav(samples, sampleRate, PcmWavFileWriter.OutOfRangeBehavior.CLAMP, baos);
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
