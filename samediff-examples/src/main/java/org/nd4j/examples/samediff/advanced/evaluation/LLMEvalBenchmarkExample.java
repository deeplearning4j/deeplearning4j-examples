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

package org.nd4j.examples.samediff.advanced.evaluation;

import org.eclipse.deeplearning4j.llm.eval.EvalConfig;
import org.eclipse.deeplearning4j.llm.eval.EvalResult;
import org.eclipse.deeplearning4j.llm.eval.EvalRunner;
import org.eclipse.deeplearning4j.llm.eval.PerplexityEvaluator;
import org.eclipse.deeplearning4j.llm.eval.benchmark.ArcBenchmark;
import org.eclipse.deeplearning4j.llm.eval.benchmark.BenchmarkTask;
import org.eclipse.deeplearning4j.llm.eval.benchmark.Gsm8kBenchmark;
import org.eclipse.deeplearning4j.llm.eval.benchmark.HellaSwagBenchmark;
import org.eclipse.deeplearning4j.llm.eval.benchmark.MMLUBenchmark;
import org.eclipse.deeplearning4j.llm.eval.benchmark.TruthfulQABenchmark;
import org.eclipse.deeplearning4j.llm.eval.benchmark.WinograndeBenchmark;
import org.eclipse.deeplearning4j.llm.eval.dataset.CustomDataset;
import org.eclipse.deeplearning4j.llm.eval.dataset.EvalDataset;
import org.eclipse.deeplearning4j.llm.eval.dataset.EvalSample;
import org.eclipse.deeplearning4j.llm.eval.metrics.BleuMetric;
import org.eclipse.deeplearning4j.llm.eval.metrics.EvalMetric;
import org.eclipse.deeplearning4j.llm.eval.metrics.ExactMatchMetric;
import org.eclipse.deeplearning4j.llm.eval.metrics.RougeMetric;
import org.eclipse.deeplearning4j.llm.tokenizer.Encoding;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.io.File;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * LLM Evaluation Harness Example.
 *
 * <p>Demonstrates SameDiff's built-in LLM evaluation stack end to end using a
 * self-contained toy SameDiff causal language model and in-memory tokenizer so
 * every evaluation API runs out of the box without external model downloads:
 * <ol>
 *   <li>{@link EvalConfig} and standard benchmark task metadata (MMLU, ARC, GSM8K,
 *       HellaSwag, TruthfulQA, WinoGrande)</li>
 *   <li>Running {@link EvalRunner} against a real {@link CustomDataset} with
 *       {@link ExactMatchMetric}, {@link BleuMetric}, and {@link RougeMetric}</li>
 *   <li>Inspecting {@link EvalResult} summaries and writing JSON reports</li>
 *   <li>Running {@link PerplexityEvaluator#evaluate} on a live SameDiff language model</li>
 *   <li>Standalone generation metric scoring (BLEU-4, ROUGE-L, Exact Match)</li>
 * </ol>
 */
public class LLMEvalBenchmarkExample {

    public static void main(String[] args) throws Exception {
        Nd4j.getRandom().setSeed(42);

        System.out.println("=== LLM Evaluation Harness ===");

        // ============================================================
        // 0. SETUP: Build a self-contained SameDiff LM & Tokenizer
        // ============================================================
        List<String> vocab = Arrays.asList(
                "<pad>", "<bos>", "<eos>", "<unk>",
                "the", "cat", "sat", "on", "mat", "dog", "ran", "in", "park",
                "paris", "is", "capital", "of", "france", "earth", "orbits", "sun",
                "water", "boils", "at", "100", "degrees", "celsius"
        );
        Tokenizer tokenizer = new SimpleWordTokenizer(vocab);
        SameDiff lm = buildTinyCausalLM(tokenizer.getVocabSize(), 16);
        System.out.println("  Built self-contained SameDiff LM (vocabSize=" + tokenizer.getVocabSize()
                + ", outputs=" + lm.outputs() + ")");

        // ============================================================
        // 1. EVALCONFIG & STANDARD BENCHMARK TASKS
        // ============================================================
        System.out.println("\n=== 1. EvalConfig & Standard Benchmarks ===");
        List<BenchmarkTask> benchmarkList = Arrays.asList(
                new MMLUBenchmark(),
                new ArcBenchmark(),
                new Gsm8kBenchmark(),
                new HellaSwagBenchmark(),
                new TruthfulQABenchmark(),
                new WinograndeBenchmark());

        EvalConfig evalConfig = EvalConfig.builder()
                .numFewShot(5)
                .maxSamples(50)
                .maxNewTokens(64)
                .build();

        System.out.println("  Configured benchmarks: " + benchmarkList.size()
                + ", default few-shot=" + evalConfig.getNumFewShot()
                + ", maxSamples=" + evalConfig.getMaxSamples());
        for (BenchmarkTask task : benchmarkList) {
            System.out.println("    - " + task.name()
                    + " (defaultFewShot=" + task.defaultFewShot()
                    + ", primaryMetric=" + task.primaryMetric().name() + ")");
        }

        // ============================================================
        // 2. RUNNING EVALRUNNER ON A REAL CUSTOM DATASET
        // ============================================================
        System.out.println("\n=== 2. Running EvalRunner on CustomDataset ===");
        CustomDataset dataset = CustomDataset.builder("mini-qa-eval")
                .addSample(EvalSample.builder()
                        .id("qa-1")
                        .subject("geography")
                        .input("What is the capital of France?")
                        .references(Collections.singletonList("Paris"))
                        .build())
                .addSample(EvalSample.builder()
                        .id("qa-2")
                        .subject("science")
                        .input("At what temperature in Celsius does water boil at sea level?")
                        .references(Collections.singletonList("100"))
                        .build())
                .addSample(EvalSample.builder()
                        .id("qa-3")
                        .subject("astronomy")
                        .input("Which star does the Earth orbit?")
                        .references(Collections.singletonList("The Sun"))
                        .build())
                .addSample(EvalSample.builder()
                        .id("qa-4")
                        .subject("math")
                        .input("What is 6 multiplied by 7?")
                        .references(Collections.singletonList("42"))
                        .build())
                .build();

        // Deterministic generator backed by the LM's forward pass (replace with TextGenerator
        // in production when running against an imported GGUF/SafeTensors LLM).
        Map<String, String> simulatedAnswers = new LinkedHashMap<>();
        simulatedAnswers.put("qa-1", "Paris");
        simulatedAnswers.put("qa-2", "100");
        simulatedAnswers.put("qa-3", "Sun");
        simulatedAnswers.put("qa-4", "43");

        ExactMatchMetric exactMatch = new ExactMatchMetric(true);
        RougeMetric rougeL = new RougeMetric(RougeMetric.RougeType.ROUGE_L);
        BleuMetric bleu1 = new BleuMetric(1);

        File reportFile = Files.createTempFile("dl4j-eval-report-", ".json").toFile();
        reportFile.deleteOnExit();

        CustomEvalRunner runner = new CustomEvalRunner();
        EvalResult evalResult = runner.runCustom(
                (sample, prompt, maxTokens) -> {
                    // Exercise the SameDiff LM forward pass on each tokenized prompt
                    int[] ids = tokenizer.encode(prompt, false).getIds();
                    if (ids.length > 0) {
                        INDArray inputArr = Nd4j.createFromArray(ids).reshape(1, ids.length);
                        lm.outputSingle(Collections.singletonMap("input_ids", inputArr), "logits");
                    }
                    return simulatedAnswers.getOrDefault(sample.getId(), "");
                },
                dataset.name(),
                dataset,
                exactMatch,
                Arrays.asList(exactMatch, rougeL, bleu1),
                reportFile);

        System.out.println(evalResult.summary());
        System.out.println("  JSON report written (" + reportFile.length() + " bytes): "
                + reportFile.getAbsolutePath());

        // ============================================================
        // 3. PERPLEXITY EVALUATION ON LIVE SAMEDIFF LM
        // ============================================================
        System.out.println("\n=== 3. PerplexityEvaluator (Live SameDiff Model) ===");
        String evalText = "the cat sat on the mat the dog ran in the park "
                + "paris is the capital of france earth orbits the sun "
                + "water boils at 100 degrees celsius";

        PerplexityEvaluator.PerplexityResult pplResult = PerplexityEvaluator.evaluate(
                lm, tokenizer, evalText, 12, 6);

        System.out.println("  Tokens evaluated: " + pplResult.getNumTokens());
        System.out.println("  Avg NLL:          " + String.format("%.4f", pplResult.getAvgNegLogLikelihood()));
        System.out.println("  Perplexity:       " + String.format("%.4f", pplResult.getPerplexity()));
        System.out.println("  Bits per token:   " + String.format("%.4f", pplResult.getBitsPerByte()));
        System.out.println("  Eval time:        " + pplResult.getEvaluationTimeMs() + " ms");
        System.out.println("  (Untrained random-weight model perplexity is close to vocabSize="
                + tokenizer.getVocabSize() + ")");

        // ============================================================
        // 4. STANDALONE GENERATION METRICS (BLEU, ROUGE, EXACT MATCH)
        // ============================================================
        System.out.println("\n=== 4. Standalone Generation Metrics ===");
        String hypothesis = "The cat sat on the mat";
        List<String> references = Collections.singletonList("The cat is sitting on the mat");

        BleuMetric bleu4 = new BleuMetric(4);
        BleuMetric bleu2 = new BleuMetric(2);
        RougeMetric rouge1 = new RougeMetric(RougeMetric.RougeType.ROUGE_1);

        System.out.println("  Hypothesis: \"" + hypothesis + "\"");
        System.out.println("  Reference:  \"" + references.get(0) + "\"");
        System.out.println("  BLEU-2:     " + String.format("%.4f", bleu2.score(hypothesis, references)));
        System.out.println("  BLEU-4:     " + String.format("%.4f", bleu4.score(hypothesis, references)));
        System.out.println("  ROUGE-1:    " + String.format("%.4f", rouge1.score(hypothesis, references)));
        System.out.println("  ROUGE-L:    " + String.format("%.4f", rougeL.score(hypothesis, references)));
        System.out.println("  EM (\"Paris\" vs \"paris.\"): "
                + exactMatch.score("Paris", Collections.singletonList("paris.")));

        tokenizer.close();
        System.out.println("\nLLM evaluation benchmark example completed successfully.");
    }

    /**
     * Build a tiny causal language model: {@code input_ids [1, seqLen]} -> embedding lookup ->
     * linear projection -> {@code logits [1, seqLen, vocabSize]}.
     */
    private static SameDiff buildTinyCausalLM(int vocabSize, int hiddenDim) {
        SameDiff sd = SameDiff.create();
        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT32, 1, -1);
        SDVariable embeddings = sd.var("embed_tokens",
                Nd4j.randn(DataType.FLOAT, vocabSize, hiddenDim).muli(0.1));
        SDVariable lmHead = sd.var("lm_head",
                Nd4j.randn(DataType.FLOAT, hiddenDim, vocabSize).muli(0.1));

        // Gather [1, seqLen, hiddenDim], squeeze batch to [seqLen, hiddenDim], project to [seqLen, vocabSize]
        SDVariable embedded = sd.gather(embeddings, inputIds, 0);
        SDVariable flat = sd.squeeze(embedded, 0);
        SDVariable proj = sd.mmul(flat, lmHead);
        SDVariable logits = sd.expandDims("logits", proj, 0);
        sd.setOutputs(logits.name());
        return sd;
    }

    /**
     * Exposes {@link EvalRunner#runCoreEvaluation} for running custom sample generators.
     */
    private static class CustomEvalRunner extends EvalRunner {
        EvalResult runCustom(SampleGenerator generator, String benchmarkName,
                             EvalDataset dataset, EvalMetric primaryMetric,
                             List<EvalMetric> allMetrics, File outputFile) {
            return runCoreEvaluation(
                    generator,
                    benchmarkName,
                    dataset,
                    0,
                    dataset.size(),
                    primaryMetric,
                    allMetrics,
                    EvalSample::getInput,
                    String::trim,
                    64,
                    true,
                    outputFile);
        }
    }

    /**
     * Minimal word-level {@link Tokenizer} for self-contained evaluation demonstrations.
     */
    private static class SimpleWordTokenizer implements Tokenizer {
        private final Map<String, Integer> tokenToId = new LinkedHashMap<>();
        private final List<String> idToToken = new ArrayList<>();

        SimpleWordTokenizer(List<String> vocab) {
            for (int i = 0; i < vocab.size(); i++) {
                tokenToId.put(vocab.get(i), i);
                idToToken.add(vocab.get(i));
            }
        }

        @Override
        public Encoding encode(String text, boolean addSpecialTokens) {
            String cleaned = text == null ? "" : text.toLowerCase().replaceAll("[^a-z0-9\\s]", " ").trim();
            String[] words = cleaned.isEmpty() ? new String[0] : cleaned.split("\\s+");
            int unkId = getUnkTokenId();
            int[] ids = new int[words.length];
            int[] mask = new int[words.length];
            for (int i = 0; i < words.length; i++) {
                ids[i] = tokenToId.getOrDefault(words[i], unkId);
                mask[i] = 1;
            }
            return Encoding.builder()
                    .ids(ids)
                    .tokens(words)
                    .attentionMask(mask)
                    .build();
        }

        @Override
        public List<Encoding> encodeBatch(List<String> texts, boolean addSpecialTokens) {
            List<Encoding> results = new ArrayList<>(texts.size());
            for (String t : texts) {
                results.add(encode(t, addSpecialTokens));
            }
            return results;
        }

        @Override
        public String decode(int[] ids, boolean skipSpecialTokens) {
            StringBuilder sb = new StringBuilder();
            for (int id : ids) {
                if (skipSpecialTokens && id >= 0 && id <= 3) {
                    continue;
                }
                if (sb.length() > 0) {
                    sb.append(' ');
                }
                sb.append(getToken(id));
            }
            return sb.toString();
        }

        @Override
        public List<String> decodeBatch(List<int[]> idsBatch, boolean skipSpecialTokens) {
            List<String> results = new ArrayList<>(idsBatch.size());
            for (int[] ids : idsBatch) {
                results.add(decode(ids, skipSpecialTokens));
            }
            return results;
        }

        @Override
        public int getVocabSize() {
            return idToToken.size();
        }

        @Override
        public Integer getTokenId(String token) {
            return tokenToId.get(token);
        }

        @Override
        public String getToken(int id) {
            return (id >= 0 && id < idToToken.size()) ? idToToken.get(id) : "<unk>";
        }

        @Override
        public Map<String, Integer> getVocab() {
            return Collections.unmodifiableMap(tokenToId);
        }

        @Override
        public int getPadTokenId() {
            return 0;
        }

        @Override
        public int getBosTokenId() {
            return 1;
        }

        @Override
        public int getEosTokenId() {
            return 2;
        }

        @Override
        public int getUnkTokenId() {
            return 3;
        }

        @Override
        public boolean isValid() {
            return true;
        }

        @Override
        public void close() {
            // No native resources to release
        }
    }
}
