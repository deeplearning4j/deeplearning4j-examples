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

package org.nd4j.examples.samediff.advanced.generation;

import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipeline;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig;
import org.eclipse.deeplearning4j.llm.generation.GenerationResult;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KvCacheStrategy;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.tokenizer.HuggingFaceTokenizer;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.GGMLModelImport;

import java.io.File;
import java.util.Arrays;

/**
 * Multi-Token Prediction (MTP) Speculative Decoding — end-to-end example.
 *
 * <p>MTP is the third speculative-decoding variant supported by
 * {@link GenerationPipeline}, alongside n-gram drafting
 * ({@code NgramSpeculator}, see {@link SpeculativeDecodingExample}) and
 * draft-model speculation (see {@code DraftModelSpeculativeDecodingExample}).
 * The difference: MTP needs <b>no external draft source at all</b>. Some models
 * (DeepSeek-V3 style, including Qwen3.5) ship with a small built-in
 * "next-next-token" predictor head — a single extra transformer layer trained
 * alongside the trunk. When a GGUF bundles that head, the GGML importer exposes
 * it as an {@code mtp_*} branch of the same SameDiff graph, and the pipeline
 * uses it to draft tokens which the main model then verifies in one widened
 * forward pass.
 *
 * <h3>How the bundled head drafts a token</h3>
 * <pre>
 *   draft = argmax( lm_head( norm( TransformerLayer(
 *               eh_proj( concat( enorm(embed(lastToken)),
 *                                hnorm(trunkHiddenOfLastPosition) ) ) ) ) ) )
 * </pre>
 * The predictor consumes the trunk's hidden state (taken before the final
 * output norm) plus the embedding of the token just emitted, and predicts the
 * token after it — one full position ahead of the main model.
 *
 * <h3>Losslessness</h3>
 * Verification is exact: a draft is accepted only when the target model's own
 * argmax at that position agrees with it. Rejected drafts are replaced by the
 * target's token. The emitted sequence is therefore <b>bit-identical to plain
 * greedy decoding</b> — MTP changes latency, never content. This example
 * proves that at the end by re-running the same prompt greedily on the same
 * pipeline and comparing token ids.
 *
 * <h3>Adaptive chain depth</h3>
 * {@code maxSpeculativeTokens} allows drafting several positions per step by
 * feeding the predictor its own output hidden recursively. Small bundled heads
 * are usually only reliable one position ahead (they were trained on trunk
 * hidden, not their own), so the decode loop measures per-position acceptance
 * at runtime and automatically stops proposing past positions that never get
 * accepted. You will typically see the effective chain depth settle at 1 for
 * Qwen3.5-0.8B — with a measured first-position acceptance around 40%, i.e.
 * roughly 1.4 tokens emitted per verification step.
 *
 * <h3>When to prefer which speculator</h3>
 * <ul>
 *   <li><b>MTP</b> — model bundles a predictor head; zero extra downloads,
 *       drafts adapt to context like a tiny co-trained draft model.</li>
 *   <li><b>Draft model</b> — best acceptance when a compatible small model of
 *       the same family exists; costs a second model in memory.</li>
 *   <li><b>N-gram</b> — no model at all; only wins on repetitive/structured
 *       output.</li>
 * </ul>
 *
 * <p>Run with (CUDA recommended; CPU works but is slow for a 0.8B model):
 * <pre>
 *   cd samediff-examples
 *   mvn exec:java \
 *     -Dexec.mainClass="org.nd4j.examples.samediff.advanced.generation.MtpSpeculativeDecodingExample"
 * </pre>
 * The ~600MB Qwen3.5-0.8B-MTP GGUF and its tokenizer download once into the
 * local model cache on first run.
 */
public class MtpSpeculativeDecodingExample {

    /** Qwen3.5-0.8B with the bundled MTP (nextn) predictor head, Q4_K_M quantized. */
    private static final String MODEL_URL =
            "https://huggingface.co/unsloth/Qwen3.5-0.8B-MTP-GGUF/resolve/main/"
                    + "Qwen3.5-0.8B-Q4_K_M.gguf";
    private static final String MODEL_FILE = "Qwen3.5-0.8B-MTP-Q4_K_M.gguf";

    private static final String TOKENIZER_URL =
            "https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/main/tokenizer.json";
    private static final String TOKENIZER_FILE = "qwen35-0.8B-tokenizer.json";

    private static final String PROMPT =
            "The quick brown fox jumps over the lazy dog. Explain why this sentence is useful.";

    /** Decode length. Longer runs amortize warmup and show the steady-state win. */
    private static final int TOKENS = 120;

    /** Draft positions per verification step (the adaptive cap may lower this at runtime). */
    private static final int SPEC_K = 4;

    public static void main(String[] args) throws Exception {

        System.out.println("=== MTP (Multi-Token Prediction) Speculative Decoding ===");
        System.out.println();

        // ============================================================
        // 1. DOWNLOAD + IMPORT THE MTP-ENABLED GGUF
        // ============================================================
        System.out.println("=== 1. Download and import the MTP-enabled GGUF ===");
        File modelFile = LLMModelDownloader.downloadCustom(MODEL_URL, MODEL_FILE);
        File tokenizerFile = LLMModelDownloader.downloadCustom(TOKENIZER_URL, TOKENIZER_FILE);
        System.out.println("  Model:     " + modelFile.getAbsolutePath());
        System.out.println("  Tokenizer: " + tokenizerFile.getAbsolutePath());

        SameDiff model = GGMLModelImport.importModel(modelFile.getAbsolutePath());
        Tokenizer tokenizer = HuggingFaceTokenizer.fromFile(tokenizerFile.getAbsolutePath());

        // The importer builds the bundled predictor as an mtp_* branch of the
        // same graph. Its presence is what activates MTP drafting in the
        // pipeline — no separate flag or file is needed.
        boolean hasMtpBranch = model.getVariable("mtp_logits") != null
                && model.getVariable("mtp_hidden_states") != null;
        System.out.println("  Bundled MTP branch present: " + hasMtpBranch
                + "  (mtp_logits + mtp_hidden_states)");
        if (!hasMtpBranch) {
            throw new IllegalStateException(
                    "This GGUF did not import a bundled MTP head — speculative decoding "
                            + "would silently fall back. Expected mtp_logits/mtp_hidden_states.");
        }
        System.out.println();

        // ============================================================
        // 2. CONFIGURE THE PIPELINE FOR MTP
        // ============================================================
        System.out.println("=== 2. Configure the pipeline ===");

        // SamplingConfig.speculative() selects the lossless speculative policy.
        // Greedy verification gives the highest acceptance rate and makes the
        // output provably identical to plain greedy decoding.
        SamplingConfig mtpSampling = SamplingConfig.speculative().toBuilder()
                .minNewTokens(TOKENS)
                .build();

        GenerationPipelineConfig config = GenerationPipelineConfig.builder()
                .decoder(model)
                .tokenizer(tokenizer)
                .samplingConfig(mtpSampling)
                .maxNewTokens(TOKENS)
                // Up to SPEC_K drafts per verification step. The decode loop
                // tracks per-position acceptance and stops proposing past
                // positions that never accept (see class javadoc).
                .maxSpeculativeTokens(SPEC_K)
                .maxPrefillLength(64)
                .maxKvCacheLength(Math.max(192, TOKENS + 64))
                .kvCacheStrategy(KvCacheStrategy.STATIC)
                .graphOptimizerEnabled(false)
                .dspEnabled(true)
                .build();

        System.out.println("  maxSpeculativeTokens: " + SPEC_K);
        System.out.println("  maxNewTokens:         " + TOKENS);
        System.out.println("  kvCacheStrategy:      STATIC (in-graph KV, DSP-executed)");
        System.out.println();

        GenerationResult mtpResult;
        GenerationResult greedyResult;

        try (GenerationPipeline pipeline = GenerationPipeline.create(config)) {

            // ============================================================
            // 3. WARMUP — let plans compile/freeze before measuring
            // ============================================================
            System.out.println("=== 3. Warmup (plan compile + freeze; first call is slow) ===");
            GenerationResult warmup = pipeline.generate(PROMPT, TOKENS);
            System.out.printf("  warmup: tokens=%d proposed=%d accepted=%d steps=%d%n",
                    warmup.getTokenIds().length,
                    warmup.getTotalSpeculativeTokens(),
                    warmup.getTotalAcceptedTokens(),
                    warmup.getSpeculativeSteps());
            System.out.println();

            // ============================================================
            // 4. MTP GENERATION — measured
            // ============================================================
            System.out.println("=== 4. MTP speculative generation ===");
            mtpResult = pipeline.generate(PROMPT, TOKENS);

            System.out.println("  Prompt: " + PROMPT);
            System.out.println("  Output: " + mtpResult.getText());
            System.out.println();
            System.out.printf("  tokens generated:     %d%n", mtpResult.getTokenIds().length);
            System.out.printf("  drafts proposed:      %d%n", mtpResult.getTotalSpeculativeTokens());
            System.out.printf("  drafts accepted:      %d%n", mtpResult.getTotalAcceptedTokens());
            System.out.printf("  verification steps:   %d%n", mtpResult.getSpeculativeSteps());
            System.out.printf("  acceptance rate:      %.1f%%%n",
                    100.0 * mtpResult.getAverageAcceptanceRate());
            System.out.printf("  tokens/step:          %.2f  (1.0 = no speculation benefit)%n",
                    mtpResult.getSpeculativeSteps() > 0
                            ? (double) mtpResult.getTokenIds().length
                                    / mtpResult.getSpeculativeSteps()
                            : 1.0);
            System.out.printf("  throughput:           %.1f tok/s (effective %.1f tok/s)%n",
                    mtpResult.getTokensPerSecond(), mtpResult.getEffectiveTokensPerSecond());
            System.out.println();

            // ============================================================
            // 5. GREEDY BASELINE ON THE SAME PIPELINE
            // ============================================================
            System.out.println("=== 5. Greedy baseline (same pipeline, same prompt) ===");
            SamplingConfig greedySampling = SamplingConfig.greedy().toBuilder()
                    .minNewTokens(TOKENS)
                    .build();
            pipeline.setSamplingConfig(greedySampling);
            greedyResult = pipeline.generate(PROMPT, TOKENS);
            System.out.printf("  tokens generated:     %d%n", greedyResult.getTokenIds().length);
            System.out.printf("  throughput:           %.1f tok/s%n",
                    greedyResult.getTokensPerSecond());
            System.out.println();
        }

        // ============================================================
        // 6. LOSSLESSNESS — MTP must be token-identical to greedy
        // ============================================================
        System.out.println("=== 6. Losslessness check ===");
        int[] mtpTokens = mtpResult.getTokenIds();
        int[] greedyTokens = greedyResult.getTokenIds();

        boolean identical = Arrays.equals(mtpTokens, greedyTokens);
        System.out.println("  MTP tokens    == greedy tokens: " + identical);
        System.out.println("  first 16 MTP:    "
                + Arrays.toString(Arrays.copyOf(mtpTokens, Math.min(16, mtpTokens.length))));
        System.out.println("  first 16 greedy: "
                + Arrays.toString(Arrays.copyOf(greedyTokens, Math.min(16, greedyTokens.length))));

        if (!identical) {
            throw new IllegalStateException(
                    "MTP output diverged from greedy — lossless speculative decoding is broken. "
                            + "mtp=" + Arrays.toString(mtpTokens)
                            + " greedy=" + Arrays.toString(greedyTokens));
        }
        if (mtpResult.getTotalSpeculativeTokens() == 0
                || mtpResult.getTotalAcceptedTokens() == 0) {
            throw new IllegalStateException(
                    "MTP never engaged (proposed=" + mtpResult.getTotalSpeculativeTokens()
                            + ", accepted=" + mtpResult.getTotalAcceptedTokens()
                            + ") — the run silently fell back to scalar decoding.");
        }

        System.out.println();
        System.out.println("MtpSpeculativeDecodingExample completed: output token-identical to");
        System.out.println("greedy, with " + mtpResult.getTotalAcceptedTokens()
                + " of " + mtpResult.getTokenIds().length
                + " tokens emitted for free by the bundled predictor head.");
    }
}
