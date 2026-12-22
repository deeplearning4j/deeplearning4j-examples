/*
 * ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * See the NOTICE file distributed with this work for additional
 * information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * ******************************************************************************
 */

package org.nd4j.examples.samediff.advanced.generation;

import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader.DownloadResult;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader.LLMModel;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader.QuantType;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipeline;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig;
import org.eclipse.deeplearning4j.llm.generation.GenerationResult;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.tokenizer.HuggingFaceTokenizer;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.GGMLModelImport;
import org.nd4j.ggml.convert.ConversionOptions;

import java.io.File;

/**
 * Sampling Strategies Showcase — advanced generation example.
 *
 * <p>Demonstrates the full breadth of {@link SamplingConfig} knobs available in the
 * DL4J LLM generation pipeline, with particular focus on controls that have no prior
 * example coverage:</p>
 *
 * <ul>
 *   <li><b>minP</b> — min-p adaptive filtering (keeps only tokens above a probability
 *       floor relative to the top token, adapting the effective vocabulary size at every
 *       step).</li>
 *   <li><b>typicalP</b> — locally typical sampling (Meister et al. 2023): retains tokens
 *       whose surprisal |−log p_i − H| is closest to the entropy of the distribution,
 *       producing text that is statistically "typical" rather than just high-probability.</li>
 *   <li><b>XTC</b> (Exclude Top Choices) — masks the model's <em>most</em> confident
 *       predictions with configurable probability {@code xtcProbability}, leaving the
 *       lowest-probability survivor among the high-confidence set to force creative
 *       divergence.</li>
 *   <li><b>frequencyPenalty / presencePenalty</b> — OpenAI-style additive logit
 *       penalties: frequency subtracts {@code count(token) × penalty} and presence
 *       subtracts a flat penalty once per seen token.</li>
 *   <li><b>llamaCppDefaults()</b> — the preset that mirrors llama.cpp's default
 *       sampling stack (temp=0.8, topK=40, topP=0.9, repetitionPenalty=1.1).</li>
 * </ul>
 *
 * <p><b>Runtime config swap (no model reload):</b> {@link GenerationPipeline#setSamplingConfig}
 * mutates the active config at any time, so this example loads the model exactly once and
 * exercises all seven sampling configurations on the same pipeline instance. This is itself
 * a capability worth knowing: swapping configs does NOT re-import the GGUF, re-tokenize,
 * or reset the KV cache between calls — it only changes which sampling kernel runs at each
 * decode step.</p>
 *
 * <p><b>Note on {@link SamplingConfig.DecodeStrategy}:</b> the enum also declares
 * {@code BEAM} and {@code CONTRASTIVE}, which are wired in a later release (ADR 0106
 * multi-position substrate). Do not use them here; they will throw at runtime.</p>
 *
 * <p><b>Model:</b> Qwen 3.5-0.8B Q4_K_M (≈600 MB), cached in
 * {@code ~/.cache/dl4j-llm-models/}. Runs offline once cached.</p>
 *
 * <p><b>Run:</b></p>
 * <pre>
 * cd samediff-examples
 * mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.advanced.generation.SamplingStrategiesExample"
 * </pre>
 *
 * <p>For GPU, add {@code -Dnd4j.backend=nd4j-cuda-12.9-platform}.</p>
 *
 * @see SamplingConfig
 * @see GenerationPipeline#setSamplingConfig(SamplingConfig)
 */
public class SamplingStrategiesExample {

    // A fixed seed applied to every stochastic run so the example is reproducible.
    private static final long SEED = 42L;

    // Very short budget — this example must finish on CPU in reasonable time.
    private static final int MAX_NEW_TOKENS = 24;

    // A story opener whose natural continuation is well-defined, making greedy output
    // a good baseline and deviations from it easy to spot.
    private static final String STORY_PROMPT =
            "The old lighthouse keeper climbed the spiral stairs with a lantern in hand.";

    // A prompt prone to verbatim repetition — used in section 6 to show how
    // frequency/presence penalties (and repetitionPenalty) suppress it.
    private static final String REPETITION_PROMPT =
            "The cat sat on the mat. The cat sat on the mat. The cat";

    public static void main(String[] args) throws Exception {

        // ====================================================================
        // 1. Download / locate Qwen 3.5-0.8B Q4_K_M (cached after first run)
        // ====================================================================
        System.out.println("=== Sampling Strategies Example ===\n");
        System.out.println("[1/3] Resolving model ...");

        DownloadResult download = LLMModelDownloader.download(LLMModel.QWEN35_0_8B, QuantType.Q4_K_M);
        File ggufFile = download.getModelFile();
        System.out.println("      model : " + ggufFile.getName()
                + " (" + (ggufFile.length() / (1024 * 1024)) + " MB)");
        System.out.println("      cached: " + !download.isDownloadedNow());

        // ====================================================================
        // 2. Import GGUF → SameDiff and load tokenizer
        // ====================================================================
        System.out.println("\n[2/3] Importing model ...");
        SameDiff model = GGMLModelImport.importModel(ggufFile, ConversionOptions.forInference());
        System.out.println("      ops: " + model.ops().length
                + "  variables: " + model.variables().size());

        File tokDir = ggufFile.getParentFile();
        Tokenizer tokenizer = HuggingFaceTokenizer.fromDirectory(tokDir);
        System.out.println("      vocab size: " + tokenizer.getVocabSize());

        // ====================================================================
        // 3. Build ONE pipeline — we swap configs with setSamplingConfig()
        // ====================================================================
        System.out.println("\n[3/3] Building pipeline (loaded once, configs swapped at runtime) ...");

        // Start with greedy; subsequent sections call pipeline.setSamplingConfig(...)
        // without reloading the model or resetting the KV cache structure.
        GenerationPipelineConfig pipelineConfig = GenerationPipelineConfig.builder()
                .decoder(model)
                .tokenizer(tokenizer)
                .samplingConfig(SamplingConfig.greedy())
                .maxNewTokens(MAX_NEW_TOKENS)
                .graphOptimizerEnabled(true)
                .build();

        try (GenerationPipeline pipeline = GenerationPipeline.create(pipelineConfig)) {

            // ----------------------------------------------------------------
            // CONFIG 1 — Greedy baseline (deterministic, always top token)
            // ----------------------------------------------------------------
            System.out.println(banner("Config 1: greedy() — deterministic baseline"));
            System.out.println("  Picks the single highest-probability token at every step.");
            System.out.println("  doSample=false, temperature=0. Use when you need reproducible,");
            System.out.println("  factual output and creativity is not a concern.");

            // Pipeline was built with greedy — no swap needed here.
            GenerationResult r1 = pipeline.generate(STORY_PROMPT, MAX_NEW_TOKENS);
            printResult(r1);

            // ----------------------------------------------------------------
            // CONFIG 2 — temperature 0.9 + topK 50 + topP 0.95
            //            (the classic "creative but not chaotic" combo)
            // ----------------------------------------------------------------
            System.out.println(banner("Config 2: temperature(0.9) + topK(50) + topP(0.95)"));
            System.out.println("  Temperature > 1 flattens the distribution; < 1 sharpens it.");
            System.out.println("  topK=50 constrains the candidate set; topP=0.95 further trims");
            System.out.println("  tokens whose cumulative mass falls beyond the 95% nucleus.");
            System.out.println("  Good default for creative writing.");

            pipeline.setSamplingConfig(SamplingConfig.builder()
                    .decodeStrategy(SamplingConfig.DecodeStrategy.SAMPLE)
                    .temperature(0.9)
                    .topK(50)
                    .topP(0.95)
                    .doSample(true)
                    .seed(SEED)
                    .build());
            GenerationResult r2 = pipeline.generate(STORY_PROMPT, MAX_NEW_TOKENS);
            printResult(r2);

            // ----------------------------------------------------------------
            // CONFIG 3 — minP 0.1 with higher temperature
            //            (adaptive floor, no fixed topK/topP ceiling)
            // ----------------------------------------------------------------
            System.out.println(banner("Config 3: minP(0.1) + temperature(1.1) — adaptive filtering"));
            System.out.println("  min-p keeps only tokens whose probability is >= minP × p(top).");
            System.out.println("  When the model is confident the floor rises, eliminating noise;");
            System.out.println("  when the model is uncertain the floor lowers, allowing diversity.");
            System.out.println("  Works well with higher temperature because it self-regulates.");

            pipeline.setSamplingConfig(SamplingConfig.builder()
                    .decodeStrategy(SamplingConfig.DecodeStrategy.SAMPLE)
                    .temperature(1.1)
                    .minP(0.1)
                    .doSample(true)
                    .seed(SEED)
                    .build());
            GenerationResult r3 = pipeline.generate(STORY_PROMPT, MAX_NEW_TOKENS);
            printResult(r3);

            // ----------------------------------------------------------------
            // CONFIG 4 — typicalP 0.9 (locally typical sampling)
            // ----------------------------------------------------------------
            System.out.println(banner("Config 4: typicalP(0.9) — locally typical sampling"));
            System.out.println("  Meister et al. 2023: instead of keeping the *highest*-probability");
            System.out.println("  tokens, keeps those whose surprisal (-log p_i) is closest to the");
            System.out.println("  distribution's entropy H. This selects tokens that are neither");
            System.out.println("  obvious nor surprising — perceptually 'typical' human text.");
            System.out.println("  typicalP=0.9 keeps the smallest set covering 90% of that mass.");

            // typicalP requires the native multi-position substrate; on CPU it falls back
            // to standard top-p gating at the Java level with a compatibility note logged.
            pipeline.setSamplingConfig(SamplingConfig.builder()
                    .decodeStrategy(SamplingConfig.DecodeStrategy.SAMPLE)
                    .temperature(1.0)
                    .typicalP(0.9)
                    .doSample(true)
                    .seed(SEED)
                    .build());
            GenerationResult r4 = pipeline.generate(STORY_PROMPT, MAX_NEW_TOKENS);
            printResult(r4);

            // ----------------------------------------------------------------
            // CONFIG 5 — XTC: Exclude Top Choices (xtcProbability=0.5, threshold=0.1)
            // ----------------------------------------------------------------
            System.out.println(banner("Config 5: XTC — Exclude Top Choices (xtcProbability=0.5, xtcThreshold=0.1)"));
            System.out.println("  XTC is the *opposite* of top-p: it REMOVES the model's most");
            System.out.println("  confident predictions. Any token with softmax prob >= xtcThreshold");
            System.out.println("  (0.1) is eligible for exclusion; among those, all are masked EXCEPT");
            System.out.println("  the lowest-probability survivor, forcing the model off its default");
            System.out.println("  path. xtcProbability=0.5 means XTC is applied only ~50% of steps,");
            System.out.println("  so the text remains coherent while still being surprising.");

            pipeline.setSamplingConfig(SamplingConfig.builder()
                    .decodeStrategy(SamplingConfig.DecodeStrategy.SAMPLE)
                    .temperature(1.0)
                    .xtcProbability(0.5)
                    .xtcThreshold(0.1)
                    .doSample(true)
                    .seed(SEED)
                    .build());
            GenerationResult r5 = pipeline.generate(STORY_PROMPT, MAX_NEW_TOKENS);
            printResult(r5);

            // ----------------------------------------------------------------
            // CONFIG 6 — frequency + presence penalties on a repetitive prompt
            //            (compared against plain repetitionPenalty)
            // ----------------------------------------------------------------
            System.out.println(banner("Config 6: frequencyPenalty(0.6) + presencePenalty(0.4) — repetition control"));
            System.out.println("  frequencyPenalty subtracts count(token) × 0.6 from each seen");
            System.out.println("  token's logit — the more a token has appeared, the harder the");
            System.out.println("  penalty. presencePenalty subtracts a flat 0.4 once for every");
            System.out.println("  token that has appeared at all. Together they complement");
            System.out.println("  repetitionPenalty (a multiplicative scaler) by acting additively.");
            System.out.println("  Prompt: repetition-prone sentence to make the effect visible.");

            pipeline.setSamplingConfig(SamplingConfig.builder()
                    .decodeStrategy(SamplingConfig.DecodeStrategy.SAMPLE)
                    .temperature(0.8)
                    .topP(0.95)
                    .frequencyPenalty(0.6)
                    .presencePenalty(0.4)
                    .doSample(true)
                    .seed(SEED)
                    .build());
            GenerationResult r6freq = pipeline.generate(REPETITION_PROMPT, MAX_NEW_TOKENS);
            System.out.println("  [frequency+presence]");
            printResult(r6freq);

            // Compare: same prompt with classic repetitionPenalty (multiplicative)
            pipeline.setSamplingConfig(SamplingConfig.builder()
                    .decodeStrategy(SamplingConfig.DecodeStrategy.SAMPLE)
                    .temperature(0.8)
                    .topP(0.95)
                    .repetitionPenalty(1.3)
                    .doSample(true)
                    .seed(SEED)
                    .build());
            GenerationResult r6rep = pipeline.generate(REPETITION_PROMPT, MAX_NEW_TOKENS);
            System.out.println("  [repetitionPenalty=1.3 for comparison]");
            printResult(r6rep);

            // ----------------------------------------------------------------
            // CONFIG 7 — llamaCppDefaults() preset
            // ----------------------------------------------------------------
            System.out.println(banner("Config 7: llamaCppDefaults() — llama.cpp compatibility preset"));
            System.out.println("  Mirrors llama.cpp's default stack: temp=0.8, topK=40, topP=0.9,");
            System.out.println("  repetitionPenalty=1.1. Useful when you want output that matches");
            System.out.println("  results from GGUF files run via llama.cpp or similar tools,");
            System.out.println("  or as a well-tested starting point before tuning.");

            pipeline.setSamplingConfig(SamplingConfig.llamaCppDefaults()
                    .toBuilder()
                    .seed(SEED)
                    .build());
            GenerationResult r7 = pipeline.generate(STORY_PROMPT, MAX_NEW_TOKENS);
            printResult(r7);

            // ----------------------------------------------------------------
            // Summary table
            // ----------------------------------------------------------------
            System.out.println(banner("Summary — token counts and throughput"));
            System.out.printf("  %-40s  %5s  %7s%n", "Config", "Tokens", "tok/s");
            System.out.println("  " + "-".repeat(56));
            printSummaryRow("1. greedy()",                         r1);
            printSummaryRow("2. temp(0.9)+topK(50)+topP(0.95)",   r2);
            printSummaryRow("3. minP(0.1)+temp(1.1)",             r3);
            printSummaryRow("4. typicalP(0.9)",                   r4);
            printSummaryRow("5. XTC(prob=0.5, thresh=0.1)",       r5);
            printSummaryRow("6a. freqPen(0.6)+presPen(0.4)",      r6freq);
            printSummaryRow("6b. repetitionPenalty(1.3)",         r6rep);
            printSummaryRow("7. llamaCppDefaults()",               r7);

        } finally {
            tokenizer.close();
        }

        System.out.println("\nSamplingStrategiesExample complete.");
    }

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    /** Print a visible section banner. */
    private static String banner(String title) {
        return "\n=== " + title + " ===";
    }

    /** Print the generated text and key metrics for one result. */
    private static void printResult(GenerationResult r) {
        System.out.println("  output  : \"" + r.getText().trim() + "\"");
        System.out.printf("  metrics : %d tokens, %.1f tok/s, finish=%s%n",
                r.getGeneratedTokenCount(),
                r.getTokensPerSecond(),
                r.getFinishReason());
    }

    /** One-liner for the final summary table. */
    private static void printSummaryRow(String label, GenerationResult r) {
        System.out.printf("  %-40s  %5d  %7.1f%n",
                label, r.getGeneratedTokenCount(), r.getTokensPerSecond());
    }
}
