/*
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for additional
 * information regarding copyright ownership.
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.examples.samediff.quickstart.training;

import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader.DownloadResult;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader.LLMModel;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader.QuantType;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipeline;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipelineConfig;
import org.eclipse.deeplearning4j.llm.generation.GenerationResult;
import org.eclipse.deeplearning4j.llm.generation.sampling.SamplingConfig;
import org.eclipse.deeplearning4j.llm.tokenizer.Encoding;
import org.eclipse.deeplearning4j.llm.tokenizer.HuggingFaceTokenizer;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.TrainingConfig;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.config.LoraConfig;
import org.nd4j.autodiff.samediff.config.QLoraConfig;
import org.nd4j.autodiff.samediff.config.TaskType;
import org.nd4j.autodiff.samediff.peft.PeftModel;
import org.nd4j.ggml.GGMLModelImport;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.format.GGMLMetadata;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.dataset.adapter.SingletonDataSetIterator;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.learning.config.Adam;

import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Pattern;

/** Shared support code for the HuggingFace GGUF fine-tuning examples. */
final class HfGgufFineTuneSupport {
    static final String INPUT_NAME = "input";
    static final String LABEL_NAME = "label";
    static final String LOGITS_NAME = "logits";
    static final String OUTPUT_NAME = "output";
    static final String LOSS_NAME = "loss";

    static final int CONTEXT_TOKENS = 12;
    static final int HIDDEN_DIM = 48;
    static final int OUTPUT_BUCKETS = 64;

    private static final TrainingExample[] TRAINING_EXAMPLES = {
            new TrainingExample("User: what is LoRA? Assistant:", " adapter"),
            new TrainingExample("User: summarize matrix multiplication. Assistant:", " rows"),
            new TrainingExample("User: define gradient descent. Assistant:", " steps"),
            new TrainingExample("User: explain quantization. Assistant:", " bits"),
            new TrainingExample("User: what is SameDiff? Assistant:", " graph"),
            new TrainingExample("User: why cache GGUF files? Assistant:", " downloads")
    };

    private static final String[] BUCKET_TOKEN_TEXT = {
            " adapter", " rows", " steps", " bits", " graph", " downloads", " model", " tensor",
            " token", " cache", " import", " train", " fine", " tune", " output", " logits"
    };

    private HfGgufFineTuneSupport() {
    }

    static Artifacts loadArtifacts(String exampleName) throws Exception {
        System.out.println("=== " + exampleName + ": HuggingFace download -> GGUF inspect ===");
        System.out.println("Cache dir: " + LLMModelDownloader.getCacheDir().getAbsolutePath());

        DownloadResult download = LLMModelDownloader.download(LLMModel.QWEN35_0_8B, QuantType.Q4_K_M);
        File gguf = download.getModelFile();
        System.out.println("GGUF file: " + gguf.getAbsolutePath());
        System.out.println("Downloaded now: " + download.isDownloadedNow());
        System.out.println("File size MB: " + (gguf.length() / (1024 * 1024)));

        GGMLMetadata metadata = GGMLModelImport.inspectModel(gguf);
        System.out.println("Architecture: " + metadata.getArchitecture());
        System.out.println("Layers: " + metadata.getNumLayers()
                + ", hidden: " + metadata.getHiddenSize()
                + ", vocab: " + metadata.getVocabSize());
        System.out.println("Tensor count: " + metadata.getTensors().size()
                + ", parameters: " + metadata.getTotalParameters());

        Tokenizer tokenizer = HuggingFaceTokenizer.fromDirectory(gguf.getParentFile());
        Encoding encoded = tokenizer.encode("SameDiff reads tensors from GGUF.", false);
        System.out.println("Tokenizer vocab: " + tokenizer.getVocabSize());
        System.out.println("Tokenizer round trip: " + tokenizer.decode(encoded.getIds(), true));

        if (flag("example.import.real", true)) {
            importAndReadModelOutput(gguf, tokenizer);
        } else {
            System.out.println("Real GGUF import/output skipped by -Dexample.import.real=false");
        }

        return new Artifacts(gguf, metadata, tokenizer);
    }

    static void importAndReadModelOutput(File gguf, Tokenizer tokenizer) throws Exception {
        System.out.println("\n=== GGML import -> SameDiff -> output read ===");
        SameDiff imported = null;
        GenerationPipeline pipeline = null;
        try {
            long start = System.currentTimeMillis();
            imported = GGMLModelImport.importModel(gguf, ConversionOptions.forInference());
            long importMs = System.currentTimeMillis() - start;
            System.out.println("Imported SameDiff graph in ms: " + importMs);
            System.out.println("Ops: " + imported.ops().length + ", variables: " + imported.variables().size());
            System.out.println("Outputs: " + imported.outputs());
            System.out.println("Adapter target examples: " + discoverTargetModules(imported, 6));

            int genTokens = Integer.getInteger("example.gen.tokens", 4);
            if (genTokens > 0) {
                pipeline = GenerationPipeline.create(GenerationPipelineConfig.builder()
                        .decoder(imported)
                        .tokenizer(tokenizer)
                        .samplingConfig(SamplingConfig.greedy())
                        .maxNewTokens(genTokens)
                        .build());
                GenerationResult result = pipeline.generate("SameDiff can import GGUF models because", genTokens);
                System.out.println("Generated text: " + oneLine(result.getText()));
                System.out.println("Generated tokens: " + result.getGeneratedTokenCount()
                        + ", finish reason: " + result.getFinishReason());
            }
        } finally {
            if (pipeline != null) {
                pipeline.close();
            }
            if (imported != null) {
                imported.close();
            }
        }
    }

    static SameDiff buildProbeModel(long seed) {
        return buildProbeModel(seed, HIDDEN_DIM);
    }

    static SameDiff buildProbeModel(long seed, int hiddenDim) {
        Nd4j.getRandom().setSeed(seed);
        SameDiff sd = SameDiff.create();

        SDVariable input = sd.placeHolder(INPUT_NAME, DataType.FLOAT, -1, CONTEXT_TOKENS);
        SDVariable label = sd.placeHolder(LABEL_NAME, DataType.FLOAT, -1, OUTPUT_BUCKETS);

        SDVariable qWeight = sd.var("model.layers.0.self_attn.q_proj.weight",
                Nd4j.randn(DataType.FLOAT, CONTEXT_TOKENS, hiddenDim).muli(0.05f));
        SDVariable qBias = sd.var("model.layers.0.self_attn.q_proj.bias",
                Nd4j.zeros(DataType.FLOAT, hiddenDim));
        SDVariable vWeight = sd.var("model.layers.0.self_attn.v_proj.weight",
                Nd4j.randn(DataType.FLOAT, hiddenDim, hiddenDim).muli(0.05f));
        SDVariable vBias = sd.var("model.layers.0.self_attn.v_proj.bias",
                Nd4j.zeros(DataType.FLOAT, hiddenDim));
        SDVariable headWeight = sd.var("lm_head.weight",
                Nd4j.randn(DataType.FLOAT, hiddenDim, OUTPUT_BUCKETS).muli(0.05f));
        SDVariable headBias = sd.var("lm_head.bias",
                Nd4j.zeros(DataType.FLOAT, OUTPUT_BUCKETS));

        SDVariable hidden = sd.nn.relu(input.mmul(qWeight).add(qBias), 0);
        hidden = sd.nn.relu(hidden.mmul(vWeight).add(vBias), 0);
        SDVariable logits = hidden.mmul(headWeight).add(headBias).rename(LOGITS_NAME);
        sd.nn.softmax(OUTPUT_NAME, logits, -1);
        sd.setLossVariables(sd.loss.softmaxCrossEntropy(LOSS_NAME, label, logits, null));

        return sd;
    }

    static TrainingBatch makeTrainingBatch(Tokenizer tokenizer) {
        int[] bucketTokenIds = buildBucketTokenIds(tokenizer);
        INDArray features = Nd4j.zeros(DataType.FLOAT, TRAINING_EXAMPLES.length, CONTEXT_TOKENS);
        INDArray labels = Nd4j.zeros(DataType.FLOAT, TRAINING_EXAMPLES.length, OUTPUT_BUCKETS);
        int firstTarget = 0;
        String decodedPrefix = "";

        for (int i = 0; i < TRAINING_EXAMPLES.length; i++) {
            TrainingExample example = TRAINING_EXAMPLES[i];
            Encoding promptEncoding = tokenizer.encode(example.prompt, false);
            int[] promptIds = promptEncoding.getIds();
            putFeatures(features, i, promptIds);

            int targetId = firstTokenId(tokenizer, example.targetText);
            int targetBucket = i;
            bucketTokenIds[targetBucket] = targetId;
            labels.putScalar(new int[]{i, targetBucket}, 1.0f);

            if (i == 0) {
                firstTarget = targetBucket;
                int[] prefix = Arrays.copyOf(promptIds, Math.min(promptIds.length, CONTEXT_TOKENS));
                decodedPrefix = prefix.length == 0 ? "" : tokenizer.decode(prefix, true);
            }
        }

        return new TrainingBatch(new DataSet(features, labels), TRAINING_EXAMPLES[0].prompt,
                TRAINING_EXAMPLES[0].targetText, decodedPrefix, firstTarget, bucketTokenIds);
    }

    static TrainingRun trainFull(SameDiff model, DataSet dataSet, int epochs, double learningRate) {
        model.setTrainingConfig(trainingConfig(learningRate));
        Snapshot before = snapshot(model, dataSet);
        model.fit(new SingletonDataSetIterator(dataSet), epochs);
        Snapshot after = snapshot(model, dataSet);
        return new TrainingRun(before, after);
    }

    static TrainingRun trainPeft(PeftModel model, DataSet dataSet, int epochs, double learningRate) {
        model.setTrainingConfig(trainingConfig(learningRate));
        Snapshot before = snapshot(model, dataSet);
        model.fit(new SingletonDataSetIterator(dataSet), epochs);
        Snapshot after = snapshot(model, dataSet);
        return new TrainingRun(before, after);
    }

    static Snapshot snapshot(SameDiff model, DataSet dataSet) {
        Map<String, INDArray> feed = feed(dataSet);
        Map<String, INDArray> out = model.output(feed, LOSS_NAME, OUTPUT_NAME);
        return snapshot(out);
    }

    static Snapshot snapshot(PeftModel model, DataSet dataSet) {
        Map<String, INDArray> feed = feed(dataSet);
        Map<String, INDArray> out = model.output(feed, LOSS_NAME, OUTPUT_NAME);
        return snapshot(out);
    }

    static GeneratedText generateInitialPeftText(LoraConfig config, Tokenizer tokenizer, int steps) {
        SameDiff base = buildProbeModel(12345L);
        PeftModel peft = null;
        try {
            peft = PeftModel.fromPretrained(base, config);
            return generateText(peft, tokenizer, makeTrainingBatch(tokenizer), steps);
        } finally {
            if (peft != null) {
                peft.getModel().close();
            }
            base.close();
        }
    }

    static GeneratedText generateInitialPeftText(QLoraConfig config, Tokenizer tokenizer, int steps) {
        SameDiff base = buildProbeModel(12345L);
        PeftModel peft = null;
        try {
            peft = PeftModel.fromPretrained(base, config);
            return generateText(peft, tokenizer, makeTrainingBatch(tokenizer), steps);
        } finally {
            if (peft != null) {
                peft.getModel().close();
            }
            base.close();
        }
    }

    static GeneratedText generateText(PeftModel model, Tokenizer tokenizer, TrainingBatch batch, int steps) {
        int[] contextIds = tokenizer.encode(batch.generationPrompt, false).getIds();
        int[] generatedTokenIds = new int[steps];
        int[] generatedBuckets = new int[steps];
        double[] probabilities = new double[steps];
        INDArray originalFirstRow = batch.dataSet.getFeatures().getRow(0).dup();

        try {
            for (int i = 0; i < steps; i++) {
                useGenerationContext(batch, contextIds);
                Map<String, INDArray> out = model.output(feed(batch.dataSet), LOSS_NAME, OUTPUT_NAME);
                INDArray row = out.get(OUTPUT_NAME).getRow(0);
                int bucket = argMax(row);
                int tokenId = batch.bucketTokenIds[bucket];
                generatedBuckets[i] = bucket;
                generatedTokenIds[i] = tokenId;
                probabilities[i] = row.getDouble(bucket);
                contextIds = append(contextIds, tokenId);
            }
        } finally {
            batch.dataSet.getFeatures().getRow(0).assign(originalFirstRow);
        }

        String text = steps == 0 ? "" : tokenizer.decode(generatedTokenIds, true);
        return new GeneratedText(batch.generationPrompt, text, generatedBuckets, generatedTokenIds, probabilities);
    }

    static GeneratedText generateText(SameDiff model, Tokenizer tokenizer, TrainingBatch batch, int steps) {
        int[] contextIds = tokenizer.encode(batch.generationPrompt, false).getIds();
        int[] generatedTokenIds = new int[steps];
        int[] generatedBuckets = new int[steps];
        double[] probabilities = new double[steps];
        INDArray originalFirstRow = batch.dataSet.getFeatures().getRow(0).dup();

        try {
            for (int i = 0; i < steps; i++) {
                useGenerationContext(batch, contextIds);
                Map<String, INDArray> out = model.output(feed(batch.dataSet), LOSS_NAME, OUTPUT_NAME);
                INDArray row = out.get(OUTPUT_NAME).getRow(0);
                int bucket = argMax(row);
                int tokenId = batch.bucketTokenIds[bucket];
                generatedBuckets[i] = bucket;
                generatedTokenIds[i] = tokenId;
                probabilities[i] = row.getDouble(bucket);
                contextIds = append(contextIds, tokenId);
            }
        } finally {
            batch.dataSet.getFeatures().getRow(0).assign(originalFirstRow);
        }

        String text = steps == 0 ? "" : tokenizer.decode(generatedTokenIds, true);
        return new GeneratedText(batch.generationPrompt, text, generatedBuckets, generatedTokenIds, probabilities);
    }

    static void printGeneratedTextRun(String name, GeneratedText before, GeneratedText after) {
        System.out.println("\n=== " + name + " generated text from model output ===");
        System.out.println("Prompt: " + oneLine(before.prompt));
        printGeneratedText("Before", before);
        printGeneratedText("After ", after);
    }

    static void printGeneratedText(String label, GeneratedText generated) {
        System.out.println(label + " text=\"" + oneLine(generated.text) + "\""
                + ", buckets=" + Arrays.toString(generated.buckets)
                + ", tokenIds=" + Arrays.toString(generated.tokenIds)
                + ", probs=" + format(generated.probabilities));
    }

    static LoraConfig loraConfig(int rank) {
        return LoraConfig.builder()
                .r(rank)
                .loraAlpha(rank * 2)
                .loraDropout(0.0)
                .targetModules(peftTargets())
                .taskType(TaskType.CAUSAL_LM)
                .build();
    }

    static QLoraConfig qloraConfig(int rank) {
        return QLoraConfig.builder()
                .r(rank)
                .loraAlpha(rank * 2)
                .loraDropout(0.0)
                .bits(4)
                .quantType("nf4")
                .doubleQuant(true)
                .computeDataType(DataType.FLOAT)
                .loraDataType(DataType.FLOAT)
                .blockSize(64)
                .targetModules(peftTargets())
                .taskType(TaskType.CAUSAL_LM)
                .build();
    }

    static List<String> peftTargets() {
        return Arrays.asList(
                Pattern.quote("model.layers.0.self_attn.q_proj.weight"),
                Pattern.quote("model.layers.0.self_attn.v_proj.weight"),
                Pattern.quote("lm_head.weight"));
    }

    static long countParameters(SameDiff model) {
        long count = 0;
        for (SDVariable variable : model.variables()) {
            if ((variable.getVariableType() == VariableType.VARIABLE
                    || variable.getVariableType() == VariableType.CONSTANT)
                    && variable.getArr() != null) {
                count += variable.getArr().length();
            }
        }
        return count;
    }

    static void printBatch(TrainingBatch batch) {
        System.out.println("\n=== Tokenizer-derived training batch ===");
        System.out.println("Generation prompt: " + batch.generationPrompt);
        System.out.println("Desired first token text: " + batch.firstTargetText);
        System.out.println("Decoded prefix used as features: " + oneLine(batch.decodedPrefix));
        System.out.println("Target bucket for row 0: " + batch.firstTargetBucket);
        System.out.println("Target token ID for row 0: " + batch.bucketTokenIds[batch.firstTargetBucket]);
        System.out.println("Feature shape: " + Arrays.toString(batch.dataSet.getFeatures().shape()));
        System.out.println("Label shape: " + Arrays.toString(batch.dataSet.getLabels().shape()));
    }

    static void printRun(String name, TrainingRun run, int targetBucket) {
        System.out.println("\n=== " + name + " output read ===");
        System.out.println("Target bucket row 0: " + targetBucket);
        printSnapshot("Before", run.before);
        printSnapshot("After ", run.after);
        System.out.println("Loss delta: " + format(run.after.loss - run.before.loss));
    }

    static void printSnapshot(String label, Snapshot snapshot) {
        System.out.println(label + " loss=" + format(snapshot.loss)
                + ", topBucket=" + snapshot.topBucket
                + ", topProb=" + format(snapshot.topProbability)
                + ", first8=" + snapshot.firstProbabilities);
    }

    private static TrainingConfig trainingConfig(double learningRate) {
        return TrainingConfig.builder()
                .updater(new Adam(learningRate))
                .dataSetFeatureMapping(INPUT_NAME)
                .dataSetLabelMapping(LABEL_NAME)
                .build();
    }

    private static int[] buildBucketTokenIds(Tokenizer tokenizer) {
        int[] bucketTokenIds = new int[OUTPUT_BUCKETS];
        for (int i = 0; i < OUTPUT_BUCKETS; i++) {
            bucketTokenIds[i] = firstTokenId(tokenizer, BUCKET_TOKEN_TEXT[i % BUCKET_TOKEN_TEXT.length]);
        }
        return bucketTokenIds;
    }

    private static int firstTokenId(Tokenizer tokenizer, String text) {
        int[] ids = tokenizer.encode(text, false).getIds();
        if (ids.length == 0) {
            int eos = tokenizer.getEosTokenId();
            return eos >= 0 ? eos : 0;
        }
        return ids[0];
    }

    private static void useGenerationContext(TrainingBatch batch, int[] tokenIds) {
        batch.dataSet.getFeatures().getRow(0).assign(featuresFromTokenIds(tokenIds).getRow(0));
    }

    private static INDArray featuresFromTokenIds(int[] tokenIds) {
        INDArray features = Nd4j.zeros(DataType.FLOAT, 1, CONTEXT_TOKENS);
        putFeatures(features, 0, tokenIds);
        return features;
    }

    private static void putFeatures(INDArray features, int row, int[] tokenIds) {
        int start = Math.max(0, tokenIds.length - CONTEXT_TOKENS);
        int copied = tokenIds.length - start;
        int pad = CONTEXT_TOKENS - copied;
        for (int j = 0; j < copied; j++) {
            int id = tokenIds[start + j];
            double scaled = (Math.floorMod(id, 2048) / 1024.0) - 1.0;
            features.putScalar(new int[]{row, pad + j}, scaled);
        }
    }

    private static int[] append(int[] input, int value) {
        int[] out = Arrays.copyOf(input, input.length + 1);
        out[input.length] = value;
        return out;
    }

    private static Map<String, INDArray> feed(DataSet dataSet) {
        Map<String, INDArray> feed = new HashMap<>();
        feed.put(INPUT_NAME, dataSet.getFeatures());
        feed.put(LABEL_NAME, dataSet.getLabels());
        return feed;
    }

    private static Snapshot snapshot(Map<String, INDArray> output) {
        INDArray probabilities = output.get(OUTPUT_NAME).getRow(0);
        int topBucket = argMax(probabilities);
        return new Snapshot(
                output.get(LOSS_NAME).getDouble(0),
                topBucket,
                probabilities.getDouble(topBucket),
                firstValues(probabilities, 8));
    }

    private static int argMax(INDArray row) {
        int best = 0;
        double bestValue = row.getDouble(0);
        for (int i = 1; i < row.length(); i++) {
            double value = row.getDouble(i);
            if (value > bestValue) {
                best = i;
                bestValue = value;
            }
        }
        return best;
    }

    private static String firstValues(INDArray row, int maxColumns) {
        StringBuilder sb = new StringBuilder("[");
        int columns = (int) Math.min(row.length(), maxColumns);
        for (int i = 0; i < columns; i++) {
            if (i > 0) {
                sb.append(", ");
            }
            sb.append(format(row.getDouble(i)));
        }
        sb.append("]");
        return sb.toString();
    }

    private static List<String> discoverTargetModules(SameDiff model, int limit) {
        List<String> targets = new ArrayList<>();
        for (SDVariable variable : model.variables()) {
            if (targets.size() >= limit) {
                break;
            }
            if (variable.getVariableType() != VariableType.VARIABLE || variable.getShape() == null
                    || variable.getShape().length != 2) {
                continue;
            }
            String name = variable.name();
            if (name.contains("q_proj.weight") || name.contains("v_proj.weight")
                    || name.contains("o_proj.weight") || name.contains("lm_head.weight")) {
                targets.add(name + " " + Arrays.toString(variable.getShape()));
            }
        }
        return targets;
    }

    private static boolean flag(String key, boolean defaultValue) {
        String value = System.getProperty(key);
        return value == null ? defaultValue : Boolean.parseBoolean(value);
    }

    private static String format(double value) {
        return String.format("%.6f", value);
    }

    private static String format(double[] values) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < values.length; i++) {
            if (i > 0) {
                sb.append(", ");
            }
            sb.append(format(values[i]));
        }
        sb.append("]");
        return sb.toString();
    }

    private static String oneLine(String text) {
        return text == null ? "" : text.replace('\n', ' ').replace('\r', ' ');
    }

    static final class Artifacts implements AutoCloseable {
        final File ggufFile;
        final GGMLMetadata metadata;
        private final Tokenizer tokenizer;

        Artifacts(File ggufFile, GGMLMetadata metadata, Tokenizer tokenizer) {
            this.ggufFile = ggufFile;
            this.metadata = metadata;
            this.tokenizer = tokenizer;
        }

        Tokenizer tokenizer() {
            return tokenizer;
        }

        @Override
        public void close() throws Exception {
            tokenizer.close();
        }
    }

    private static final class TrainingExample {
        final String prompt;
        final String targetText;

        TrainingExample(String prompt, String targetText) {
            this.prompt = prompt;
            this.targetText = targetText;
        }
    }

    static final class TrainingBatch {
        final DataSet dataSet;
        final String generationPrompt;
        final String firstTargetText;
        final String decodedPrefix;
        final int firstTargetBucket;
        final int[] bucketTokenIds;

        TrainingBatch(DataSet dataSet, String generationPrompt, String firstTargetText,
                      String decodedPrefix, int firstTargetBucket, int[] bucketTokenIds) {
            this.dataSet = dataSet;
            this.generationPrompt = generationPrompt;
            this.firstTargetText = firstTargetText;
            this.decodedPrefix = decodedPrefix;
            this.firstTargetBucket = firstTargetBucket;
            this.bucketTokenIds = bucketTokenIds;
        }
    }

    static final class GeneratedText {
        final String prompt;
        final String text;
        final int[] buckets;
        final int[] tokenIds;
        final double[] probabilities;

        GeneratedText(String prompt, String text, int[] buckets, int[] tokenIds, double[] probabilities) {
            this.prompt = prompt;
            this.text = text;
            this.buckets = buckets;
            this.tokenIds = tokenIds;
            this.probabilities = probabilities;
        }
    }

    static final class TrainingRun {
        final Snapshot before;
        final Snapshot after;

        TrainingRun(Snapshot before, Snapshot after) {
            this.before = before;
            this.after = after;
        }
    }

    static final class Snapshot {
        final double loss;
        final int topBucket;
        final double topProbability;
        final String firstProbabilities;

        Snapshot(double loss, int topBucket, double topProbability, String firstProbabilities) {
            this.loss = loss;
            this.topBucket = topBucket;
            this.topProbability = topProbability;
            this.firstProbabilities = firstProbabilities;
        }
    }
}
