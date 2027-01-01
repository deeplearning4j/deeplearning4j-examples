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

package org.nd4j.examples.samediff.quickstart.training;

import org.apache.commons.compress.archivers.tar.TarArchiveEntry;
import org.apache.commons.compress.archivers.tar.TarArchiveOutputStream;
import org.apache.commons.compress.compressors.gzip.GzipCompressorOutputStream;
import org.eclipse.deeplearning4j.llm.finetune.FineTuneJsonl;
import org.eclipse.deeplearning4j.llm.finetune.GeneratedTrainingExample;
import org.eclipse.deeplearning4j.llm.finetune.ResponseMaskedDatasetBuilder;
import org.eclipse.deeplearning4j.llm.finetune.ResponseMaskedTokens;
import org.eclipse.deeplearning4j.llm.tokenizer.ChatTemplate.Message;
import org.eclipse.deeplearning4j.llm.tokenizer.Encoding;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.config.SFTConfig;
import org.nd4j.autodiff.samediff.training.SFTTrainingPipeline;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.api.MultiDataSet;
import org.nd4j.linalg.dataset.curation.TokenizedTextDataIterator;
import org.nd4j.linalg.dataset.curation.format.ChatTemplate;
import org.nd4j.linalg.dataset.curation.format.ConversationTurn;
import org.nd4j.linalg.dataset.curation.format.InstructionDataFormatter;
import org.nd4j.linalg.dataset.curation.io.FineTuneDataFormat;
import org.nd4j.linalg.dataset.curation.io.FineTuneDatasetLoader;
import org.nd4j.linalg.dataset.curation.io.MemmapTokenDatasetIterator;
import org.nd4j.linalg.dataset.curation.io.ParquetTableReader;
import org.nd4j.linalg.dataset.curation.io.WebDatasetReader;
import org.nd4j.linalg.factory.Nd4j;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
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
 * Unified Fine-Tuning Data Formats, Container Readers, and Token-Accurate SFT Example.
 *
 * <p>Self-contained walkthrough of the zero-external-dependency fine-tuning I/O stack:
 * <ol>
 *   <li><b>Standard text/chat/code formats</b> via {@link FineTuneDatasetLoader}: OpenAI {@code messages}
 *       (with {@code developer}, {@code tool_calls}, {@code tool}, and multimodal image parts),
 *       ShareGPT JSON, Alpaca JSONL, Fill-in-the-Middle (FIM), and CSV/TSV</li>
 *   <li><b>Columnar &amp; archive containers</b>: pure-Java {@link ParquetTableReader} (v1/v2 write + read),
 *       {@link WebDatasetReader} ({@code .tar.gz} grouped samples), and {@link MemmapTokenDatasetIterator}
 *       ({@code UINT16}/{@code INT32}/{@code INT64} causal-LM pretraining shards with {@code loss_mask})</li>
 *   <li><b>Chat templates &amp; exact token-level response masking</b>: {@link ChatTemplate#GEMMA},
 *       {@link ChatTemplate#MISTRAL} (with {@code [TOOL_RESULTS]}), {@link ChatTemplate#QWEN},
 *       {@link TokenizedTextDataIterator#forSFT} (standard and packed), and {@link FineTuneJsonl}
 *       bridging directly into {@link ResponseMaskedDatasetBuilder}</li>
 *   <li><b>End-to-end SFT</b>: {@link SFTTrainingPipeline#trainFromFile(File)} with a real tokenizer
 *       driving weight updates on a tiny SameDiff causal-LM graph</li>
 * </ol>
 *
 * <p>Run with:
 * <pre>
 *   cd samediff-examples
 *   mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.training.FineTuneDataFormatsAndSftExample"
 * </pre>
 */
public class FineTuneDataFormatsAndSftExample {

    private static final Logger log = LoggerFactory.getLogger(FineTuneDataFormatsAndSftExample.class);

    public static void main(String[] args) throws Exception {
        Path workDir = Files.createTempDirectory("dl4j-ft-formats-example");
        log.info("Working directory: {}", workDir);

        // =====================================================================
        // 1. Auto-detecting FineTuneDatasetLoader across standard formats
        // =====================================================================
        log.info("=== 1. Standard SFT Formats (OpenAI messages, ShareGPT, Alpaca, FIM, CSV) ===");

        File openaiFile = workDir.resolve("openai_tools.jsonl").toFile();
        Files.writeString(openaiFile.toPath(),
                "{\"messages\":["
                        + "{\"role\":\"developer\",\"content\":\"Be concise.\"},"
                        + "{\"role\":\"user\",\"content\":\"What is the weather in Tokyo?\"},"
                        + "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"call_1\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Tokyo\\\"}\"}}]},"
                        + "{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":\"22C, sunny\"},"
                        + "{\"role\":\"assistant\",\"content\":\"It is 22C and sunny in Tokyo.\"}"
                        + "]}\n",
                StandardCharsets.UTF_8);

        File sharegptFile = workDir.resolve("sharegpt.json").toFile();
        Files.writeString(sharegptFile.toPath(),
                "[{\"conversations\":[{\"from\":\"human\",\"value\":\"Explain LoRA in one line.\"},"
                        + "{\"from\":\"gpt\",\"value\":\"LoRA adapts frozen weights via trainable low-rank matrices.\"}]}]",
                StandardCharsets.UTF_8);

        File alpacaFile = workDir.resolve("alpaca.jsonl").toFile();
        Files.writeString(alpacaFile.toPath(),
                "{\"instruction\":\"Translate to French\",\"input\":\"Good morning\",\"output\":\"Bonjour\"}\n"
                        + "{\"instruction\":\"Summarize\",\"input\":\"SameDiff compiles graphs for CPU, CUDA, and Vulkan.\",\"output\":\"SameDiff runs compiled graphs cross-platform.\"}\n",
                StandardCharsets.UTF_8);

        File fimFile = workDir.resolve("fim.jsonl").toFile();
        Files.writeString(fimFile.toPath(),
                "{\"prefix\":\"int add(int a, int b) { \",\"suffix\":\" }\",\"middle\":\"return a + b;\"}\n",
                StandardCharsets.UTF_8);

        File csvFile = workDir.resolve("qa.csv").toFile();
        Files.writeString(csvFile.toPath(),
                "prompt,response\n\"Capital of Japan?\",\"Tokyo\"\n",
                StandardCharsets.UTF_8);

        List<List<ConversationTurn>> openaiConvs = FineTuneDatasetLoader.loadConversations(openaiFile);
        List<List<ConversationTurn>> sharegptConvs = FineTuneDatasetLoader.loadConversations(sharegptFile);
        List<List<ConversationTurn>> alpacaConvs = FineTuneDatasetLoader.loadConversations(alpacaFile);
        List<List<ConversationTurn>> fimConvs = FineTuneDatasetLoader.loadConversations(fimFile);
        List<List<ConversationTurn>> csvConvs = FineTuneDatasetLoader.loadConversations(csvFile);

        log.info("Loaded conversations: OpenAI={} ({} turns, toolCallId={}), ShareGPT={}, Alpaca={}, FIM={}, CSV={}",
                openaiConvs.size(), openaiConvs.get(0).size(), openaiConvs.get(0).get(3).getToolCallId(),
                sharegptConvs.size(), alpacaConvs.size(), fimConvs.size(), csvConvs.size());

        // =====================================================================
        // 2. Pure-Java Parquet, WebDataset (.tar.gz), and Memmap Token Shards
        // =====================================================================
        log.info("=== 2. Containers: ParquetTableReader, WebDatasetReader, MemmapTokenDatasetIterator ===");

        // Parquet write + auto-detected conversation load
        File parquetFile = workDir.resolve("sft.parquet").toFile();
        Map<String, Object> row0 = new LinkedHashMap<>();
        row0.put("instruction", "Name a compiled graph engine in Java.");
        row0.put("output", "Eclipse Deeplearning4j SameDiff.");
        row0.put("score", 0.99);
        ParquetTableReader.writeRows(parquetFile, Arrays.asList("instruction", "output", "score"),
                Collections.singletonList(row0));
        List<List<ConversationTurn>> parquetConvs = FineTuneDatasetLoader.loadConversations(parquetFile);
        log.info("Parquet round-trip: {} conversation(s), assistant='{}'",
                parquetConvs.size(), parquetConvs.get(0).get(1).getContent());

        // WebDataset (.tar.gz) grouped sample reader
        File wdsFile = workDir.resolve("corpus.tar.gz").toFile();
        Map<String, byte[]> tarEntries = new LinkedHashMap<>();
        tarEntries.put("0001.txt", "Sample caption one".getBytes(StandardCharsets.UTF_8));
        tarEntries.put("0001.json", "{\"source\":\"demo\"}".getBytes(StandardCharsets.UTF_8));
        writeTarGz(wdsFile, tarEntries);
        List<WebDatasetReader.WebDatasetSample> wdsSamples = WebDatasetReader.read(wdsFile);
        log.info("WebDataset .tar.gz: {} grouped sample(s), key={}, txt='{}'",
                wdsSamples.size(), wdsSamples.get(0).getKey(), wdsSamples.get(0).getString("txt"));

        // Memmap flat .bin pretraining shard (UINT16) with causal-LM shift + loss_mask
        File shardFile = workDir.resolve("pretrain_u16.bin").toFile();
        long[] tokenStream = new long[40];
        for (int i = 0; i < tokenStream.length; i++) {
            tokenStream[i] = 10 + i;
        }
        MemmapTokenDatasetIterator.writeShard(shardFile, tokenStream, MemmapTokenDatasetIterator.TokenWidth.UINT16);
        try (MemmapTokenDatasetIterator memmapIt = new MemmapTokenDatasetIterator(
                shardFile, MemmapTokenDatasetIterator.TokenWidth.UINT16, 8, 2)) {
            MultiDataSet batch = memmapIt.next();
            log.info("Memmap UINT16 batch: input_ids={}, labels={}, loss_mask={}, shift check ({} -> {})",
                    Arrays.toString(batch.getFeatures(0).shape()),
                    Arrays.toString(batch.getLabels(0).shape()),
                    Arrays.toString(batch.getFeaturesMaskArrays()[0].shape()),
                    batch.getFeatures(0).getLong(0, 0),
                    batch.getLabels(0).getLong(0, 0));
        }

        // =====================================================================
        // 3. Modern ChatTemplates + Exact Token-Level SFT Masking + samediff-llm Bridge
        // =====================================================================
        log.info("=== 3. ChatTemplates (GEMMA/MISTRAL/QWEN) & Exact Response Masking ===");

        List<ConversationTurn> toolDialogue = Arrays.asList(
                ConversationTurn.system("You are a helpful assistant."),
                ConversationTurn.user("Compute 6 * 7"),
                ConversationTurn.tool("42", "call_mul"),
                ConversationTurn.assistant("The answer is 42.")
        );
        log.info("GEMMA formatted snippet:\n{}",
                InstructionDataFormatter.builder().template(ChatTemplate.GEMMA).build().format(toolDialogue).getText());
        log.info("MISTRAL formatted snippet:\n{}",
                InstructionDataFormatter.builder().template(ChatTemplate.MISTRAL).build().format(toolDialogue).getText());

        int vocabSize = 64;
        TokenizedTextDataIterator.TokenizerFunction byteTok = byteTokenizer(vocabSize);

        // Exact token-level masking (both unpacked and sequence-packed)
        TokenizedTextDataIterator packedIt = TokenizedTextDataIterator.forSFT(
                byteTok, alpacaConvs, ChatTemplate.QWEN, 128, 1, true);
        MultiDataSet packedBatch = packedIt.next();
        float activeTokens = packedBatch.getFeaturesMaskArrays()[0].sumNumber().floatValue();
        log.info("Packed SFT batch shape={}, active assistant tokens={}/{}",
                Arrays.toString(packedBatch.getFeatures(0).shape()),
                (int) activeTokens, packedBatch.getFeatures(0).length());

        // Bridge standard files directly into samediff-llm's ResponseMaskedDatasetBuilder
        List<GeneratedTrainingExample> llmExamples = FineTuneJsonl.readStandardExamples(alpacaFile, FineTuneDataFormat.AUTO);
        ResponseMaskedDatasetBuilder maskBuilder = new ResponseMaskedDatasetBuilder(simpleTokenizer(vocabSize), 256);
        ResponseMaskedTokens masked = maskBuilder.tokenize(llmExamples.get(0));
        log.info("ResponseMaskedDatasetBuilder bridge: responseStart={}, usedLength={}",
                masked.getResponseStart(), masked.getUsedLength());

        // =====================================================================
        // 4. End-to-End SFTTrainingPipeline.trainFromFile with Real Tokenizer
        // =====================================================================
        log.info("=== 4. SFTTrainingPipeline.trainFromFile(alpaca.jsonl) ===");

        SameDiff causalLm = buildTinyCausalLm(vocabSize, 16);
        INDArray before = causalLm.getVariable("lm_head.weight").getArr().dup();

        SFTConfig sftConfig = SFTConfig.builder()
                .learningRate(1e-2)
                .numEpochs(3)
                .maxSeqLength(96)
                .gradientAccumulationSteps(1)
                .computeDataType(DataType.FLOAT)
                .chatTemplate(ChatTemplate.CHATML)
                .packSequences(false)
                .build();

        SFTTrainingPipeline pipeline = new SFTTrainingPipeline(causalLm, sftConfig, byteTok)
                .withBatchSize(2);
        pipeline.trainFromFile(alpacaFile);

        double weightDelta = causalLm.getVariable("lm_head.weight").getArr().sub(before).norm2Number().doubleValue();
        log.info("SFT training complete! lm_head weight L2 delta = {}", String.format("%.6f", weightDelta));
    }

    private static SameDiff buildTinyCausalLm(int vocabSize, int hiddenDim) {
        Nd4j.getRandom().setSeed(42L);
        SameDiff sd = SameDiff.create();
        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, -1, -1);
        SDVariable labels = sd.placeHolder("labels", DataType.INT64, -1, -1);
        SDVariable lossMask = sd.placeHolder("loss_mask", DataType.FLOAT, -1, -1);

        SDVariable emb = sd.var("embed_tokens", Nd4j.randn(DataType.FLOAT, vocabSize, hiddenDim).muli(0.1));
        SDVariable proj = sd.var("lm_head.weight", Nd4j.randn(DataType.FLOAT, hiddenDim, vocabSize).muli(0.1));

        SDVariable h = sd.gather("emb_out", emb, inputIds, 0);
        SDVariable logits = sd.mmul("logits", h, proj);
        SDVariable oneHot = sd.oneHot("labels_oh", labels, vocabSize).castTo(DataType.FLOAT);
        SDVariable perTokenLoss = sd.math.square(logits.sub(oneHot)).mean(-1);
        perTokenLoss.mul(lossMask).sum().div(lossMask.sum().add(1e-6)).rename("loss");
        return sd;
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

    private static Tokenizer simpleTokenizer(int vocabSize) {
        TokenizedTextDataIterator.TokenizerFunction fn = byteTokenizer(vocabSize);
        return new Tokenizer() {
            @Override
            public Encoding encode(String text, boolean addSpecialTokens) {
                int[] ids = fn.encode(text);
                int[] mask = new int[ids.length];
                Arrays.fill(mask, 1);
                return Encoding.builder().ids(ids).attentionMask(mask).build();
            }

            @Override
            public List<Encoding> encodeBatch(List<String> texts, boolean addSpecialTokens) {
                List<Encoding> list = new ArrayList<>(texts.size());
                for (String t : texts) {
                    list.add(encode(t, addSpecialTokens));
                }
                return list;
            }

            @Override
            public String decode(int[] ids, boolean skipSpecialTokens) {
                return Arrays.toString(ids);
            }

            @Override
            public List<String> decodeBatch(List<int[]> idsBatch, boolean skipSpecialTokens) {
                List<String> list = new ArrayList<>(idsBatch.size());
                for (int[] ids : idsBatch) {
                    list.add(decode(ids, skipSpecialTokens));
                }
                return list;
            }

            @Override
            public String applyChatTemplate(List<Message> messages, boolean addGenerationPrompt) {
                StringBuilder sb = new StringBuilder();
                for (Message m : messages) {
                    sb.append("<|im_start|>").append(m.getRole()).append('\n')
                            .append(m.getContent() != null ? m.getContent() : "")
                            .append("<|im_end|>\n");
                }
                if (addGenerationPrompt) {
                    sb.append("<|im_start|>assistant\n");
                }
                return sb.toString();
            }

            @Override public int getVocabSize() { return vocabSize; }
            @Override public Integer getTokenId(String token) { return null; }
            @Override public String getToken(int id) { return "tok_" + id; }
            @Override public Map<String, Integer> getVocab() { return Collections.emptyMap(); }
            @Override public int getPadTokenId() { return 0; }
            @Override public int getBosTokenId() { return 1; }
            @Override public int getEosTokenId() { return 2; }
            @Override public int getUnkTokenId() { return 0; }
            @Override public boolean isValid() { return true; }
            @Override public void close() {}
        };
    }

    private static void writeTarGz(File outFile, Map<String, byte[]> entries) throws IOException {
        try (OutputStream raw = new FileOutputStream(outFile);
             OutputStream gz = new GzipCompressorOutputStream(raw);
             TarArchiveOutputStream tos = new TarArchiveOutputStream(gz)) {
            tos.setLongFileMode(TarArchiveOutputStream.LONGFILE_POSIX);
            for (Map.Entry<String, byte[]> e : entries.entrySet()) {
                TarArchiveEntry entry = new TarArchiveEntry(e.getKey());
                entry.setSize(e.getValue().length);
                tos.putArchiveEntry(entry);
                tos.write(e.getValue());
                tos.closeArchiveEntry();
            }
            tos.finish();
        }
    }
}
