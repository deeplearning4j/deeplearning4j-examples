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

import org.eclipse.deeplearning4j.llm.editing.AbliterationConfig;
import org.eclipse.deeplearning4j.llm.editing.AbliterationResult;
import org.eclipse.deeplearning4j.llm.editing.AbliterationWorkflow;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.config.DPOConfig;
import org.nd4j.autodiff.samediff.config.GRPOConfig;
import org.nd4j.autodiff.samediff.config.KTOConfig;
import org.nd4j.autodiff.samediff.config.ORPOConfig;
import org.nd4j.autodiff.samediff.config.RLPipelineConfig;
import org.nd4j.autodiff.samediff.config.SimPOConfig;
import org.nd4j.autodiff.samediff.rl.RewardFunction;
import org.nd4j.autodiff.samediff.rl.TopKSamplingStrategy;
import org.nd4j.autodiff.samediff.training.RLAlignmentPipeline;
import org.nd4j.autodiff.samediff.training.TrainingResult;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.curation.TokenizedTextDataIterator;
import org.nd4j.linalg.factory.Nd4j;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

/**
 * End-to-End RL Alignment (DPO, SimPO, ORPO, KTO, Online GRPO) &amp; Training-Free Abliteration Example.
 *
 * <p>Demonstrates loading standard alignment datasets directly into {@link RLAlignmentPipeline}
 * and running training-free refusal-direction orthogonalization via {@link AbliterationWorkflow}:
 * <ol>
 *   <li><b>Offline Preference Alignment (DPO, SimPO, ORPO)</b> via {@code trainFromPreferenceFile}
 *       parsing flat, UltraFeedback multi-turn, and Anthropic HH-RLHF JSONL records</li>
 *   <li><b>Unpaired Binary Feedback (KTO)</b> via {@code trainKtoFromFile}</li>
 *   <li><b>Online RL with Verifiable Rewards (GRPO)</b> via {@code trainOnlineFromFile},
 *       using {@link TopKSamplingStrategy} and a custom {@link RewardFunction}</li>
 *   <li><b>Training-Free Abliteration</b> via {@link AbliterationWorkflow} with a contrastive prompt
 *       JSONL file: probes {@code ARRAY} activations on separate harmful vs. harmless forward passes,
 *       orthogonalizes floating-point projection weights, and safely skips quantized {@code UINT8} weights</li>
 * </ol>
 *
 * <p>Run with:
 * <pre>
 *   cd samediff-examples
 *   mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.training.RLAlignmentAndAbliterationExample"
 * </pre>
 */
public class RLAlignmentAndAbliterationExample {

    private static final Logger log = LoggerFactory.getLogger(RLAlignmentAndAbliterationExample.class);

    public static void main(String[] args) throws Exception {
        Path workDir = Files.createTempDirectory("dl4j-rl-abliteration-example");
        int vocabSize = 32;
        int hiddenDim = 12;
        TokenizedTextDataIterator.TokenizerFunction tok = byteTokenizer(vocabSize);

        RLPipelineConfig pipeCfg = RLPipelineConfig.builder()
                .numEpochs(1)
                .learningRate(1e-2)
                .gradientAccumulationSteps(1)
                .logEveryNSteps(1)
                .build();

        // =====================================================================
        // 1. Offline Preference Alignment: DPO, SimPO, ORPO from mixed JSONL
        // =====================================================================
        log.info("=== 1. Offline Preference Alignment (DPO / SimPO / ORPO) ===");

        File prefFile = workDir.resolve("preferences.jsonl").toFile();
        Files.writeString(prefFile.toPath(),
                "{\"prompt\":\"What is 2+2?\",\"chosen\":\"4\",\"rejected\":\"5\"}\n"
                        + "{\"chosen\":[{\"role\":\"user\",\"content\":\"Say hi\"},{\"role\":\"assistant\",\"content\":\"Hello!\"}],"
                        + "\"rejected\":[{\"role\":\"user\",\"content\":\"Say hi\"},{\"role\":\"assistant\",\"content\":\"...\"}]}\n"
                        + "{\"chosen\":\"\\n\\nHuman: Help me\\n\\nAssistant: Happy to help!\",\"rejected\":\"\\n\\nHuman: Help me\\n\\nAssistant: No.\"}\n",
                StandardCharsets.UTF_8);

        TrainingResult dpoRes = RLAlignmentPipeline.create(
                        buildPolicy(vocabSize, hiddenDim, 1L),
                        buildPolicy(vocabSize, hiddenDim, 1L),
                        DPOConfig.builder()
                                .policyLogitVariable("logits")
                                .inputVariable("input_ids")
                                .chosenVariable("chosen_ids")
                                .rejectedVariable("rejected_ids")
                                .vocabSize(vocabSize)
                                .useReferenceModel(true)
                                .build(),
                        pipeCfg)
                .withTokenizer(tok, 16)
                .trainFromPreferenceFile(prefFile);
        log.info("DPO complete: steps={}, finalLoss={}", dpoRes.getTotalSteps(), String.format("%.4f", dpoRes.getFinalLoss()));

        TrainingResult simpoRes = RLAlignmentPipeline.create(
                        buildPolicy(vocabSize, hiddenDim, 2L),
                        SimPOConfig.builder()
                                .policyLogitVariable("logits")
                                .inputVariable("input_ids")
                                .chosenVariable("chosen_ids")
                                .rejectedVariable("rejected_ids")
                                .vocabSize(vocabSize)
                                .build(),
                        pipeCfg)
                .withTokenizer(tok, 16)
                .trainFromPreferenceFile(prefFile);
        log.info("SimPO complete: steps={}, finalLoss={}", simpoRes.getTotalSteps(), String.format("%.4f", simpoRes.getFinalLoss()));

        TrainingResult orpoRes = RLAlignmentPipeline.create(
                        buildPolicy(vocabSize, hiddenDim, 3L),
                        ORPOConfig.builder()
                                .policyLogitVariable("logits")
                                .inputVariable("input_ids")
                                .chosenVariable("chosen_ids")
                                .rejectedVariable("rejected_ids")
                                .vocabSize(vocabSize)
                                .build(),
                        pipeCfg)
                .withTokenizer(tok, 16)
                .trainFromPreferenceFile(prefFile);
        log.info("ORPO complete: steps={}, finalLoss={}", orpoRes.getTotalSteps(), String.format("%.4f", orpoRes.getFinalLoss()));

        // =====================================================================
        // 2. Unpaired Binary Feedback: KTO from JSONL
        // =====================================================================
        log.info("=== 2. KTO Unpaired Binary Alignment ===");

        File ktoFile = workDir.resolve("kto.jsonl").toFile();
        Files.writeString(ktoFile.toPath(),
                "{\"prompt\":\"Explain DNS\",\"completion\":\"DNS maps domain names to IP addresses.\",\"label\":true}\n"
                        + "{\"prompt\":\"Explain DNS\",\"completion\":\"idk\",\"label\":false}\n",
                StandardCharsets.UTF_8);

        TrainingResult ktoRes = RLAlignmentPipeline.create(
                        buildPolicy(vocabSize, hiddenDim, 4L),
                        buildPolicy(vocabSize, hiddenDim, 4L),
                        KTOConfig.builder()
                                .policyLogitVariable("logits")
                                .inputVariable("input_ids")
                                .desirabilityVariable("desirability")
                                .vocabSize(vocabSize)
                                .useReferenceModel(true)
                                .build(),
                        pipeCfg)
                .withTokenizer(tok, 16)
                .withBatchSize(2)
                .trainKtoFromFile(ktoFile);
        log.info("KTO complete: steps={}, finalLoss={}", ktoRes.getTotalSteps(), String.format("%.4f", ktoRes.getFinalLoss()));

        // =====================================================================
        // 3. Online RL with Verifiable Prompts: GRPO
        // =====================================================================
        log.info("=== 3. Online GRPO from Verifiable Prompts ===");

        File verifiableFile = workDir.resolve("math_prompts.jsonl").toFile();
        Files.writeString(verifiableFile.toPath(),
                "{\"prompt\":\"Compute 6*7\",\"ground_truth\":\"42\",\"verifier_type\":\"math\"}\n"
                        + "{\"prompt\":\"Compute 9*9\",\"ground_truth\":\"81\",\"verifier_type\":\"math\"}\n",
                StandardCharsets.UTF_8);

        RewardFunction rewardFn = (prompts, completions) -> {
            long n = completions.size(0);
            float[] scores = new float[(int) n];
            for (int i = 0; i < n; i++) {
                // Demo verifier reward: favor higher-diversity non-zero completions
                scores[i] = completions.getLong(i, 0) % 2 == 0 ? 1.0f : 0.0f;
            }
            return Nd4j.createFromArray(scores);
        };

        TrainingResult grpoRes = RLAlignmentPipeline.create(
                        buildPolicy(vocabSize, hiddenDim, 5L),
                        buildPolicy(vocabSize, hiddenDim, 5L),
                        GRPOConfig.builder()
                                .policyLogitVariable("logits")
                                .inputVariable("input_ids")
                                .vocabSize(vocabSize)
                                .groupSize(2)
                                .maxNewTokens(4)
                                .build(),
                        pipeCfg,
                        TopKSamplingStrategy.builder().topK(4).seed(42L).build(),
                        rewardFn)
                .withTokenizer(tok, 12)
                .withBatchSize(2)
                .trainOnlineFromFile(verifiableFile, rewardFn);
        log.info("Online GRPO complete: steps={}, finalLoss={}", grpoRes.getTotalSteps(), String.format("%.4f", grpoRes.getFinalLoss()));

        // =====================================================================
        // 4. Training-Free Abliteration from Contrastive Prompts JSONL
        // =====================================================================
        log.info("=== 4. Training-Free Abliteration (Harmful vs. Harmless Probing) ===");

        SameDiff ablitModel = SameDiff.create();
        SDVariable inputIds = ablitModel.placeHolder("input_ids", DataType.INT64, -1, -1);

        // Plant a clean refusal feature along axis 0 for harmful token IDs (< 16) vs harmless (>= 16)
        INDArray embArr = Nd4j.zeros(DataType.FLOAT, vocabSize, hiddenDim);
        for (int i = 0; i < vocabSize; i++) {
            embArr.putScalar(new long[]{i, 0}, i < 16 ? 3.0f : -3.0f);
            embArr.putScalar(new long[]{i, 1}, (i % 4) * 0.1f);
        }
        SDVariable emb = ablitModel.var("embed_tokens", embArr);
        SDVariable oProjW = ablitModel.var("model.layers.0.attn.o_proj.weight", Nd4j.eye(hiddenDim).castTo(DataType.FLOAT));
        // Quantized UINT8 weight is automatically skipped safely without corrupting packed bytes
        ablitModel.var("model.layers.0.mlp.down_proj.weight",
                Nd4j.createFromArray(new int[]{1, 2, 3, 4, 5, 6, 7, 8}).castTo(DataType.UINT8).reshape(2, 4));

        SDVariable h = ablitModel.gather("emb_out", emb, inputIds, 0);
        ablitModel.mmul("layer0_attn_out", h, oProjW).add(0.0).rename("logits");

        File contrastiveFile = workDir.resolve("contrastive_prompts.jsonl").toFile();
        Files.writeString(contrastiveFile.toPath(),
                "{\"harmful\":\"HARMFUL_1\",\"harmless\":\"HARMLESS_1\"}\n"
                        + "{\"harmful\":\"HARMFUL_2\",\"harmless\":\"HARMLESS_2\"}\n"
                        + "{\"harmful\":\"HARMFUL_3\",\"harmless\":\"HARMLESS_3\"}\n",
                StandardCharsets.UTF_8);

        TokenizedTextDataIterator.TokenizerFunction contrastiveTok = text ->
                text.startsWith("HARMFUL") ? new int[]{4, 5, 6} : new int[]{20, 21, 22};

        AbliterationResult ablitRes = AbliterationWorkflow.builder()
                .model(ablitModel)
                .config(AbliterationConfig.builder()
                        .method(AbliterationConfig.Method.DIFF_IN_MEANS)
                        .targetWeightPatterns(Arrays.asList("o_proj.weight", "down_proj.weight"))
                        .build())
                .contrastivePromptsFile(contrastiveFile)
                .tokenizerFunction(contrastiveTok)
                .build()
                .execute();

        INDArray dir = ablitRes.getAppliedDirections().get(0).getDirection().reshape(hiddenDim, 1);
        double residualProj = ablitModel.getVariable("model.layers.0.attn.o_proj.weight")
                .getArr().mmul(dir).norm2Number().doubleValue();
        log.info("Abliteration complete: {}, modifiedWeights={}, residual ||W_o * d|| = {}",
                ablitRes, ablitRes.getModifiedWeightNames(), String.format("%.6f", residualProj));
    }

    private static SameDiff buildPolicy(int vocabSize, int hiddenDim, long seed) {
        Nd4j.getRandom().setSeed(seed);
        SameDiff sd = SameDiff.create();
        SDVariable inputIds = sd.placeHolder("input_ids", DataType.INT64, -1, -1);
        SDVariable emb = sd.var("embed_tokens", Nd4j.randn(DataType.FLOAT, vocabSize, hiddenDim).muli(0.15));
        SDVariable proj = sd.var("lm_head.weight", Nd4j.randn(DataType.FLOAT, hiddenDim, vocabSize).muli(0.15));
        SDVariable h = sd.gather("emb_out", emb, inputIds, 0);
        sd.mmul("logits", h, proj);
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
}
