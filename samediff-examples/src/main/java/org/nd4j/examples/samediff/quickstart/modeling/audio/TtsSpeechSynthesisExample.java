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

import org.eclipse.deeplearning4j.audio.kokoro.KokoroTokenizer;
import org.eclipse.deeplearning4j.audio.kokoro.KokoroTtsModel;
import org.eclipse.deeplearning4j.audio.kokoro.KokoroVoicePack;
import org.eclipse.deeplearning4j.audio.piper.PiperTtsModel;
import org.eclipse.deeplearning4j.audio.piper.PiperVoiceConfig;
import org.eclipse.deeplearning4j.audio.synthesis.AudioChunk;
import org.eclipse.deeplearning4j.audio.synthesis.AudioResampler;
import org.eclipse.deeplearning4j.audio.synthesis.AudioSynthesisRequest;
import org.eclipse.deeplearning4j.audio.synthesis.GeneratedAudioFile;
import org.eclipse.deeplearning4j.audio.synthesis.PcmWavFileWriter;
import org.eclipse.deeplearning4j.audio.synthesis.Phonemizer;
import org.eclipse.deeplearning4j.audio.synthesis.PronunciationReplacer;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;

/**
 * Neural Text-to-Speech (TTS) Inference — Kokoro-82M &amp; Piper VITS.
 *
 * <p>Demonstrates DL4J's end-to-end neural speech synthesis stack:
 * <ol>
 *   <li>{@link PronunciationReplacer} — spoken-form and inline {@code [[IPA]]} pronunciation overrides</li>
 *   <li>{@link KokoroTokenizer} &amp; {@link KokoroVoicePack} — phoneme encoding and voice style blending</li>
 *   <li>{@link KokoroTtsModel} — streaming synthesis ({@code synthesizeStreaming}) and 16-bit PCM WAV export</li>
 *   <li>{@link PiperTtsModel} &amp; {@link PiperVoiceConfig} — Piper VITS inference with length/noise scales</li>
 *   <li>{@link AudioResampler} — Hann-windowed sinc resampling (24 kHz Kokoro -> 16 kHz / 22.05 kHz)</li>
 * </ol>
 *
 * <p>Runs completely out of the box using lightweight synthetic SameDiff waveform graphs.
 * To run with real ONNX/SDZ Kokoro-82M weights instead, pass:
 * <pre>
 *   mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.modeling.audio.TtsSpeechSynthesisExample" \
 *       -Dexample.kokoro.model=/path/to/kokoro-v1.0.onnx \
 *       -Dexample.kokoro.voices=/path/to/voices
 * </pre>
 */
public class TtsSpeechSynthesisExample {

    public static void main(String[] args) throws Exception {
        Nd4j.getRandom().setSeed(42);
        Path outDir = Files.createTempDirectory("dl4j-tts-synth-");
        outDir.toFile().deleteOnExit();

        // ============================================================
        // 1. Pronunciation Replacer (Spoken Form + IPA Overrides)
        // ============================================================
        System.out.println("=== 1. PronunciationReplacer ===");
        Map<String, String> glossary = new LinkedHashMap<>();
        glossary.put("DL4J", "deep learning for java");
        glossary.put("SQL", "sequel");
        glossary.put("Kokoro", "/koʊkəɹoʊ/");
        PronunciationReplacer replacer = PronunciationReplacer.of(glossary);

        String rawText = "DL4J runs Kokoro TTS and SQL pipelines natively on the JVM.";
        String normalizedText = replacer.apply(rawText);
        System.out.println("  Input:      " + rawText);
        System.out.println("  Normalized: " + normalizedText);
        System.out.println("  Has IPA:    " + replacer.containsIpaReplacements());

        // ============================================================
        // 2. Kokoro-82M TTS Synthesis (Streaming + WAV Output)
        // ============================================================
        System.out.println("\n=== 2. KokoroTtsModel (Streaming & WAV Export) ===");
        String kokoroModelPath = System.getProperty("example.kokoro.model");
        String kokoroVoicesPath = System.getProperty("example.kokoro.voices");

        KokoroTtsModel.Builder kokoroBuilder = KokoroTtsModel.builder()
                .pronunciationReplacer(replacer)
                .defaultVoice("af_heart")
                .defaultLanguage("en-us")
                .sampleRateHz(KokoroTtsModel.DEFAULT_SAMPLE_RATE_HZ)
                .outOfRangeBehavior(PcmWavFileWriter.OutOfRangeBehavior.PEAK_NORMALIZE);

        if (kokoroModelPath != null && !kokoroModelPath.isEmpty()
                && kokoroVoicesPath != null && !kokoroVoicesPath.isEmpty()) {
            kokoroBuilder
                    .modelPath(Paths.get(kokoroModelPath))
                    .voicesPath(Paths.get(kokoroVoicesPath));
        } else {
            // Self-contained synthetic SameDiff Kokoro-compatible graph & voice pack
            Map<String, INDArray> voiceTables = new LinkedHashMap<>();
            voiceTables.put("af_heart", Nd4j.randn(DataType.FLOAT, 512, KokoroVoicePack.STYLE_DIM).muli(0.05));
            voiceTables.put("am_adam", Nd4j.randn(DataType.FLOAT, 512, KokoroVoicePack.STYLE_DIM).muli(0.05));
            KokoroVoicePack voicePack = KokoroVoicePack.fromMap(voiceTables);

            // Demonstrate blending two voice style embeddings
            INDArray blended = voicePack.blendStyles("af_heart", "am_adam", 0.35f, 16);
            System.out.println("  Blended voice style (65% af_heart + 35% am_adam): shape="
                    + Arrays.toString(blended.shape()));

            kokoroBuilder
                    .graph(buildSyntheticKokoroGraph(64))
                    .voicePack(voicePack)
                    .tokenizer(KokoroTokenizer.defaultV1())
                    .phonemizer(Phonemizer.withIpaOverrides(Phonemizer.passthrough()))
                    .tokensInputName("input_ids")
                    .styleInputName("style")
                    .speedInputName("speed")
                    .waveformOutputName("waveform");
        }

        try (KokoroTtsModel kokoro = kokoroBuilder.build()) {
            AudioSynthesisRequest req = new AudioSynthesisRequest(
                    UUID.randomUUID(),
                    "Hello from DL4J Kokoro synthesis!",
                    "af_heart",
                    "en-us",
                    Collections.singletonMap("speed", 1.05f));

            // Streaming chunk-by-chunk synthesis
            List<AudioChunk> chunks = new ArrayList<>();
            kokoro.synthesizeStreaming(req, chunks::add);
            int totalStreamedSamples = chunks.stream().mapToInt(AudioChunk::getSampleCount).sum();
            System.out.println("  Streamed " + chunks.size() + " chunk(s), "
                    + totalStreamedSamples + " samples @ " + kokoro.getSampleRateHz() + " Hz");

            // Full WAV file generation
            GeneratedAudioFile kokoroWav = kokoro.generate(req, outDir);
            kokoroWav.getCompletedFile().toFile().deleteOnExit();
            System.out.println("  Wrote Kokoro WAV: " + kokoroWav.getCompletedFile()
                    + " (" + Files.size(kokoroWav.getCompletedFile()) + " bytes)");

            // ============================================================
            // 3. High-Quality Sinc Resampling (24 kHz -> 16 kHz)
            // ============================================================
            System.out.println("\n=== 3. AudioResampler (24 kHz -> 16 kHz) ===");
            if (!chunks.isEmpty()) {
                float[] src24k = chunks.get(0).getSamples();
                float[] dst16k = AudioResampler.resample(src24k, 24_000, 16_000);
                System.out.println("  Resampled " + src24k.length + " samples @ 24 kHz -> "
                        + dst16k.length + " samples @ 16 kHz");
            }
        }

        // ============================================================
        // 4. Piper VITS TTS Synthesis
        // ============================================================
        System.out.println("\n=== 4. PiperTtsModel (VITS Synthesis & WAV Export) ===");
        String piperConfigJson = "{"
                + "\"audio\":{\"sample_rate\":22050,\"quality\":\"medium\"},"
                + "\"espeak\":{\"voice\":\"en-us\"},"
                + "\"inference\":{\"noise_scale\":0.667,\"length_scale\":1.0,\"noise_w\":0.8},"
                + "\"phoneme_type\":\"espeak\","
                + "\"num_speakers\":1,"
                + "\"phoneme_id_map\":{"
                + "\"_\":[0],\"^\":[1],\"$\":[2],\" \":[3],"
                + "\"h\":[4],\"e\":[5],\"l\":[6],\"o\":[7],\"w\":[8],\"r\":[9],\"d\":[10]"
                + "}}";
        PiperVoiceConfig piperConfig = PiperVoiceConfig.fromJsonString(piperConfigJson);

        try (PiperTtsModel piper = PiperTtsModel.builder()
                .graph(buildSyntheticPiperGraph(48))
                .config(piperConfig)
                .phonemizer(Phonemizer.passthrough())
                .inputName("input")
                .inputLengthsName("input_lengths")
                .scalesInputName("scales")
                .outputName("output")
                .outOfRangeBehavior(PcmWavFileWriter.OutOfRangeBehavior.PEAK_NORMALIZE)
                .build()) {

            AudioSynthesisRequest piperReq = new AudioSynthesisRequest(
                    UUID.randomUUID(),
                    "hello world",
                    "",
                    "en-us",
                    Collections.emptyMap());
            GeneratedAudioFile piperWav = piper.generate(piperReq, outDir);
            piperWav.getCompletedFile().toFile().deleteOnExit();
            System.out.println("  Piper sampleRate: " + piper.getSampleRateHz() + " Hz");
            System.out.println("  Wrote Piper WAV:  " + piperWav.getCompletedFile()
                    + " (" + Files.size(piperWav.getCompletedFile()) + " bytes)");
        }

        System.out.println("\nTTS Speech Synthesis example completed successfully.");
    }

    /**
     * Minimal SameDiff graph matching Kokoro-82M's IO contract:
     * {@code input_ids [1, T] (INT64)}, {@code style [1, 256] (FLOAT)}, {@code speed [1] (FLOAT)}
     * -> {@code waveform [T * samplesPerToken] (FLOAT in [-1, 1])}.
     */
    private static SameDiff buildSyntheticKokoroGraph(int samplesPerToken) {
        SameDiff sd = SameDiff.create();
        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, 1, -1);
        SDVariable style = sd.placeHolder("style", DataType.FLOAT, 1, KokoroVoicePack.STYLE_DIM);
        SDVariable speed = sd.placeHolder("speed", DataType.FLOAT, 1);

        SDVariable styleProj = sd.var("style_proj",
                Nd4j.randn(DataType.FLOAT, KokoroVoicePack.STYLE_DIM, samplesPerToken).muli(0.05));
        // Map style [1, 256] -> [1, samplesPerToken], modulate with inputIds & speed, squash via tanh
        SDVariable basis = sd.mmul(style, styleProj);                       // [1, samplesPerToken]
        SDVariable tokenScale = sd.castTo(inputIds, DataType.FLOAT)
                .mul(0.02).add(0.1).reshape(-1, 1);                         // [T, 1]
        SDVariable scaled = tokenScale.mul(basis).div(speed.add(1e-4));     // [T, samplesPerToken]
        SDVariable waveform = sd.nn.tanh("waveform", scaled.reshape(-1));
        sd.setOutputs(waveform.name());
        return sd;
    }

    /**
     * Minimal SameDiff graph matching Piper VITS's IO contract:
     * {@code input [1, T] (INT64)}, {@code input_lengths [1] (INT64)}, {@code scales [3] (FLOAT)}
     * -> {@code output [1, 1, T * samplesPerToken] (FLOAT in [-1, 1])}.
     */
    private static SameDiff buildSyntheticPiperGraph(int samplesPerToken) {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.INT64, 1, -1);
        SDVariable inputLengths = sd.placeHolder("input_lengths", DataType.INT64, 1);
        SDVariable scales = sd.placeHolder("scales", DataType.FLOAT, 3);

        SDVariable vocoderBasis = sd.var("vocoder_basis",
                Nd4j.linspace(DataType.FLOAT, -0.5, 0.5, samplesPerToken).reshape(1, samplesPerToken));
        SDVariable tokenAmp = sd.castTo(input, DataType.FLOAT).mul(0.05).reshape(-1, 1);
        SDVariable lenNorm = sd.castTo(inputLengths, DataType.FLOAT).mul(0.0).add(1.0);
        SDVariable scaleSum = scales.mean().mul(0.5);
        SDVariable wave = sd.nn.tanh("output", tokenAmp.mul(vocoderBasis).mul(scaleSum).mul(lenNorm).reshape(-1));
        sd.setOutputs(wave.name());
        return sd;
    }
}
