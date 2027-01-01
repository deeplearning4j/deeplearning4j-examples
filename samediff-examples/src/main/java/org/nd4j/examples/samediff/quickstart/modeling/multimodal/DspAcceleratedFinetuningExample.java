/* *****************************************************************************
 *
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

package org.nd4j.examples.samediff.quickstart.modeling.multimodal;

import org.bytedeco.javacpp.Pointer;
import org.nd4j.autodiff.samediff.DistillationTrainer;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.TrainingConfig;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.autodiff.samediff.config.DPOConfig;
import org.nd4j.autodiff.samediff.config.DistillationConfig;
import org.nd4j.autodiff.samediff.config.DistillationConfig.DistillationType;
import org.nd4j.autodiff.samediff.config.DoraConfig;
import org.nd4j.autodiff.samediff.config.IA3Config;
import org.nd4j.autodiff.samediff.config.LohaConfig;
import org.nd4j.autodiff.samediff.config.LoraConfig;
import org.nd4j.autodiff.samediff.config.ORPOConfig;
import org.nd4j.autodiff.samediff.config.PeftConfig;
import org.nd4j.autodiff.samediff.config.TaskType;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.autodiff.samediff.peft.PeftModel;
import org.nd4j.autodiff.samediff.rl.DPOTrainer;
import org.nd4j.autodiff.samediff.rl.ORPOTrainer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.MultiDataSet;
import org.nd4j.linalg.dataset.adapter.SingletonMultiDataSetIterator;
import org.nd4j.linalg.dataset.api.iterator.MultiDataSetIterator;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.learning.config.Adam;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * DSP-Accelerated Fine-Tuning &amp; Backward Plan Management Example.
 *
 * <p>Demonstrates how {@code DynamicShapePlan} (DSP) executes the full forward + backward pass
 * and reuses compiled native plans across every modern fine-tuning workflow without plan
 * teardown or stale constant-folding:</p>
 * <ol>
 *   <li><b>Repeated {@code fit(iter, 1)} Plan Reuse</b> — outer epoch loops (validation,
 *       checkpointing, LR scheduling) reuse the exact same {@code TrainingSession} and native
 *       DSP plan handle across calls, and cleanly invalidate on {@link PeftModel} wrap.</li>
 *   <li><b>PEFT Adapters Under DSP</b> — LoRA, DoRA, LoHa, and IA³ on rank-3 sequence
 *       activations and rectangular weights, verifying DSP execution and plan reuse.</li>
 *   <li><b>RL Preference Alignment Under DSP</b> — {@link DPOTrainer} (with EMA reference sync)
 *       and reference-free {@link ORPOTrainer} reusing the compiled {@code grad} DSP plan across
 *       {@code trainStep()} calls with automatic mutable-weight tracking and device sync.</li>
 *   <li><b>End-to-End Knowledge Distillation Under DSP</b> — {@link DistillationTrainer}
 *       ({@code COMBINED} logit KL + auto-projected feature MSE) with dynamic temperature
 *       annealing fed as a scalar placeholder so the DSP grad plan never recompiles.</li>
 * </ol>
 *
 * <p>Run with:
 * <pre>
 *   mvn -pl samediff-examples exec:java \
 *     -Dexec.mainClass=org.nd4j.examples.samediff.quickstart.modeling.multimodal.DspAcceleratedFinetuningExample
 * </pre>
 */
public class DspAcceleratedFinetuningExample {

    private static final int BATCH = 16;
    private static final int SEQ_LEN = 4;
    private static final int IN_DIM = 8;
    private static final int NUM_CLASSES = 4;
    private static final int VOCAB_SIZE = 12;

    public static void main(String[] args) {
        Nd4j.getRandom().setSeed(2026);
        InferenceSession.setDynamicShapePlanEnabled(true);

        System.out.println("=========================================================================");
        System.out.println("  DL4J DSP-Accelerated Fine-Tuning & Backward Plan Management Example");
        System.out.println("  Backend: " + Nd4j.getBackend().getClass().getSimpleName());
        System.out.println("=========================================================================\n");

        INDArray x = buildSeqFeatures(BATCH);
        INDArray y = buildSeqLabels(BATCH);

        runRepeatedFitPlanReuseDemo(x, y);
        runPeftDspDemo(x, y);
        runRlAlignmentDspDemo();
        runDistillationDspDemo(x);

        System.out.println("\nAll DSP fine-tuning workflows completed cleanly with native plan reuse.");
    }

    private static void runRepeatedFitPlanReuseDemo(INDArray x, INDArray y) {
        System.out.println("=== 1. Repeated fit(iter, 1) DSP Plan Reuse & Post-Fit Inference Sync ===");
        SameDiff sd = buildSeqClassifier();
        sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
        MultiDataSetIterator iter = new SingletonMultiDataSetIterator(
                new MultiDataSet(new INDArray[]{x}, new INDArray[]{y}));
        sd.setTrainingConfig(TrainingConfig.builder()
                .updater(new Adam(1.5e-2))
                .dataSetFeatureMapping("x")
                .dataSetLabelMapping("y")
                .build());

        try {
            double lossBefore = evalLoss(sd, x, y);
            long firstPlanAddr = 0L;
            int reusedEpochs = 0;
            int finalExecCount = 0;

            for (int epoch = 0; epoch < 10; epoch++) {
                sd.fit(iter, 1);
                iter.reset();

                DynamicShapePlanExecutor exec = sd.getLastTrainingSession().getDynamicShapePlanExecutor();
                Pointer handle = exec.getNativePlanHandle();
                long addr = handle.address();
                int execCount = Nd4j.getNativeOps().getPlanExecuteCount(handle);
                if (epoch == 0) {
                    firstPlanAddr = addr;
                } else if (addr == firstPlanAddr) {
                    reusedEpochs++;
                }
                finalExecCount = execCount;
            }

            double lossAfter = evalLoss(sd, x, y);
            System.out.printf("  Repeated fit(iter, 1) x10 | loss %.4f -> %.4f | plan=0x%x reused=%d/9 epochs | execCount=%d%n",
                    lossBefore, lossAfter, firstPlanAddr, reusedEpochs, finalExecCount);

            // Now wrap the already-trained model with LoRA — old TrainingSession invalidates cleanly
            LoraConfig lora = LoraConfig.builder()
                    .r(4).loraAlpha(8).loraDropout(0.0)
                    .targetModules(Arrays.asList("proj_1", "head"))
                    .taskType(TaskType.FEATURE_EXTRACTION)
                    .build();
            PeftModel peft = PeftModel.fromPretrained(sd, lora);
            SameDiff adapted = peft.getModel();
            adapted.setGraphExecutionMode(GraphExecutionMode.AUTO);
            adapted.setTrainingConfig(TrainingConfig.builder()
                    .updater(new Adam(1.5e-2))
                    .dataSetFeatureMapping("x")
                    .dataSetLabelMapping("y")
                    .build());

            double peftInit = evalLoss(adapted, x, y);
            adapted.fit(iter, 10);
            iter.reset();
            double peftEnd = evalLoss(adapted, x, y);
            Pointer peftHandle = adapted.getLastTrainingSession().getDynamicShapePlanExecutor().getNativePlanHandle();
            System.out.printf("  Post-fit LoRA wrap x10    | loss %.4f -> %.4f | freshPlan=0x%x | execCount=%d%n%n",
                    peftInit, peftEnd, peftHandle.address(), Nd4j.getNativeOps().getPlanExecuteCount(peftHandle));
        } finally {
            sd.close();
        }
    }

    private static void runPeftDspDemo(INDArray x, INDArray y) {
        System.out.println("=== 2. PEFT Adapters Under DSP (LoRA, DoRA, LoHa, IA3) ===");
        Map<String, PeftConfig> configs = new LinkedHashMap<>();
        configs.put("LoRA", LoraConfig.builder()
                .r(4).loraAlpha(8).loraDropout(0.0)
                .targetModules(Arrays.asList("proj_1", "head"))
                .taskType(TaskType.FEATURE_EXTRACTION).build());
        configs.put("DoRA", DoraConfig.builder()
                .r(4).loraAlpha(8).loraDropout(0.0).magnitudeInit("pretrained")
                .targetModules(Arrays.asList("proj_1", "head"))
                .taskType(TaskType.FEATURE_EXTRACTION).build());
        configs.put("LoHa", LohaConfig.builder()
                .dim(4).alpha(8.0)
                .targetModules(Arrays.asList("proj_1", "head"))
                .taskType(TaskType.FEATURE_EXTRACTION).build());
        configs.put("IA3 ", IA3Config.builder()
                .targetModules(Arrays.asList("proj_1", "head")).initToOne(true)
                .taskType(TaskType.FEATURE_EXTRACTION).build());

        MultiDataSetIterator iter = new SingletonMultiDataSetIterator(
                new MultiDataSet(new INDArray[]{x}, new INDArray[]{y}));

        for (Map.Entry<String, PeftConfig> entry : configs.entrySet()) {
            Nd4j.getRandom().setSeed(2026);
            SameDiff base = buildSeqClassifier();
            PeftModel peft = PeftModel.fromPretrained(base, entry.getValue());
            SameDiff model = peft.getModel();
            model.setGraphExecutionMode(GraphExecutionMode.AUTO);
            double lr = "IA3 ".equals(entry.getKey()) ? 4e-2 : 1.5e-2;
            model.setTrainingConfig(TrainingConfig.builder()
                    .updater(new Adam(lr))
                    .dataSetFeatureMapping("x")
                    .dataSetLabelMapping("y")
                    .build());

            try {
                double initLoss = evalLoss(model, x, y);
                model.fit(iter, 15);
                iter.reset();
                double endLoss = evalLoss(model, x, y);
                Pointer handle = model.getLastTrainingSession().getDynamicShapePlanExecutor().getNativePlanHandle();
                System.out.printf("  [%s] trainable=%4d params | loss %.4f -> %.4f | plan=0x%x | execCount=%d%n",
                        entry.getKey(), countTrainableParams(model), initLoss, endLoss,
                        handle.address(), Nd4j.getNativeOps().getPlanExecuteCount(handle));
            } finally {
                model.close();
            }
        }
        System.out.println();
    }

    private static void runRlAlignmentDspDemo() {
        System.out.println("=== 3. RL Preference Alignment Under DSP (DPO + ORPO) ===");
        INDArray chosen = Nd4j.createFromArray(new long[][]{
                {1, 2, 3, 4}, {2, 3, 4, 5}, {3, 4, 5, 6}, {4, 5, 6, 7}
        });
        INDArray rejected = Nd4j.createFromArray(new long[][]{
                {10, 9, 8, 7}, {9, 8, 7, 6}, {8, 7, 6, 5}, {7, 6, 5, 4}
        });
        Map<String, INDArray> batch = new HashMap<>();
        batch.put("chosen", chosen);
        batch.put("rejected", rejected);

        // DPO with EMA reference model
        Nd4j.getRandom().setSeed(2026);
        SameDiff dpoPolicy = buildTokenPolicy(VOCAB_SIZE);
        SameDiff dpoRef = dpoPolicy.dup();
        dpoPolicy.setGraphExecutionMode(GraphExecutionMode.AUTO);
        dpoRef.setGraphExecutionMode(GraphExecutionMode.AUTO);
        DPOConfig dpoCfg = DPOConfig.builder()
                .beta(0.1).learningRate(1.5e-2).maxGradNorm(1.0)
                .referenceModelEmaDecay(0.95)
                .inputVariable("input").policyLogitVariable("logits")
                .chosenVariable("chosen").rejectedVariable("rejected")
                .vocabSize(VOCAB_SIZE).build();
        DPOTrainer dpoTrainer = new DPOTrainer(dpoPolicy, dpoRef, dpoCfg);
        try {
            double first = 0.0;
            double last = 0.0;
            long planAddr = 0L;
            int reused = 0;
            for (int step = 0; step < 12; step++) {
                double loss = dpoTrainer.trainStep(batch);
                if (step == 0) first = loss;
                last = loss;
                long addr = dpoPolicy.getFunction("grad").dsp().getNativePlanHandle().address();
                if (step == 0) planAddr = addr;
                else if (addr == planAddr) reused++;
            }
            DspHandle gradDsp = dpoPolicy.getFunction("grad").dsp();
            System.out.printf("  [DPO ] loss %.4f -> %.4f | gradPlan=0x%x reused=%d/11 steps | execCount=%d%n",
                    first, last, planAddr, reused, gradDsp.executeCount());
        } finally {
            dpoPolicy.close();
            dpoRef.close();
        }

        // Reference-free ORPO
        Nd4j.getRandom().setSeed(2026);
        SameDiff orpoPolicy = buildTokenPolicy(VOCAB_SIZE);
        orpoPolicy.setGraphExecutionMode(GraphExecutionMode.AUTO);
        ORPOConfig orpoCfg = ORPOConfig.builder()
                .orpoLambda(0.2).useReferenceModel(false)
                .learningRate(1.5e-2).maxGradNorm(1.0)
                .inputVariable("input").policyLogitVariable("logits")
                .chosenVariable("chosen").rejectedVariable("rejected")
                .vocabSize(VOCAB_SIZE).build();
        ORPOTrainer orpoTrainer = new ORPOTrainer(orpoPolicy, orpoCfg);
        try {
            double first = 0.0;
            double last = 0.0;
            long planAddr = 0L;
            int reused = 0;
            for (int step = 0; step < 12; step++) {
                double loss = orpoTrainer.trainStep(batch);
                if (step == 0) first = loss;
                last = loss;
                long addr = orpoPolicy.getFunction("grad").dsp().getNativePlanHandle().address();
                if (step == 0) planAddr = addr;
                else if (addr == planAddr) reused++;
            }
            DspHandle gradDsp = orpoPolicy.getFunction("grad").dsp();
            System.out.printf("  [ORPO] loss %.4f -> %.4f | gradPlan=0x%x reused=%d/11 steps | execCount=%d%n%n",
                    first, last, planAddr, reused, gradDsp.executeCount());
        } finally {
            orpoPolicy.close();
        }
    }

    private static void runDistillationDspDemo(INDArray x) {
        System.out.println("=== 4. End-to-End Knowledge Distillation Under DSP (Temperature Annealing) ===");
        Nd4j.getRandom().setSeed(2026);
        SameDiff teacher = buildDistillTeacher("teacher_hidden", 64);
        SameDiff student = buildDistillModel("student_hidden", 12);
        long studentBaseParams = countTrainableParams(student);
        teacher.setGraphExecutionMode(GraphExecutionMode.AUTO);
        student.setGraphExecutionMode(GraphExecutionMode.AUTO);

        Map<String, String> featMap = Collections.singletonMap("student_hidden", "teacher_hidden");
        DistillationConfig kdCfg = DistillationConfig.builder()
                .distillationType(DistillationType.COMBINED)
                .studentLogitVariable("logits")
                .teacherLogitVariable("logits")
                .featureLayerMappings(featMap)
                .logitLossWeight(1.0)
                .featureLossWeight(1.0)
                .temperatureAnnealing(true)
                .initialTemperature(4.0)
                .finalTemperature(1.0)
                .learningRate(2e-2)
                .maxGradNorm(2.0)
                .build();

        DistillationTrainer kdTrainer = new DistillationTrainer(student, teacher, kdCfg);
        Map<String, INDArray> inputs = Collections.singletonMap("x", x);
        try {
            double first = 0.0;
            double last = 0.0;
            long planAddr = 0L;
            int reused = 0;
            for (int step = 0; step < 20; step++) {
                double loss = kdTrainer.trainStep(inputs);
                if (step == 0) first = loss;
                last = loss;
                long addr = student.getFunction("grad").dsp().getNativePlanHandle().address();
                if (step == 0) planAddr = addr;
                else if (addr == planAddr) reused++;
            }
            DspHandle gradDsp = student.getFunction("grad").dsp();
            System.out.printf("  [COMBINED KD] teacher=%d vs student=%d base params | loss %.4f -> %.4f | gradPlan=0x%x reused=%d/19 steps | execCount=%d%n",
                    countTrainableParams(teacher), studentBaseParams,
                    first, last, planAddr, reused, gradDsp.executeCount());
        } finally {
            teacher.close();
            student.close();
        }
    }

    private static SameDiff buildDistillTeacher(String hiddenName, int hiddenDim) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1, SEQ_LEN, IN_DIM);
        SDVariable w1 = sd.var("proj_1", Nd4j.randn(DataType.FLOAT, IN_DIM, hiddenDim).muli(0.2));
        SDVariable b1 = sd.var("bias_1", Nd4j.zeros(DataType.FLOAT, hiddenDim));
        SDVariable h1 = sd.nn().gelu(sd.mmul(x, w1).add(b1));
        SDVariable w2 = sd.var("proj_2", Nd4j.randn(DataType.FLOAT, hiddenDim, hiddenDim).muli(0.15));
        SDVariable b2 = sd.var("bias_2", Nd4j.zeros(DataType.FLOAT, hiddenDim));
        SDVariable hidden = sd.nn().gelu(sd.mmul(h1, w2).add(b2)).mean(false, 1).rename(hiddenName);
        SDVariable w3 = sd.var("head", Nd4j.randn(DataType.FLOAT, hiddenDim, NUM_CLASSES).muli(0.2));
        sd.mmul(hidden, w3).rename("logits");
        return sd;
    }

    private static SameDiff buildSeqClassifier() {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1, SEQ_LEN, IN_DIM);
        SDVariable y = sd.placeHolder("y", DataType.FLOAT, -1, NUM_CLASSES);
        SDVariable w1 = sd.var("proj_1", Nd4j.randn(DataType.FLOAT, IN_DIM, 16).muli(0.2));
        SDVariable b1 = sd.var("bias_1", Nd4j.zeros(DataType.FLOAT, 16));
        SDVariable pooled = sd.nn().gelu(sd.mmul(x, w1).add(b1)).mean(false, 1);
        SDVariable w2 = sd.var("head", Nd4j.randn(DataType.FLOAT, 16, NUM_CLASSES).muli(0.2));
        SDVariable logits = sd.mmul(pooled, w2).rename("logits");
        sd.loss().softmaxCrossEntropy("loss", y, logits, null);
        return sd;
    }

    private static SameDiff buildDistillModel(String hiddenName, int hiddenDim) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1, SEQ_LEN, IN_DIM);
        SDVariable w1 = sd.var("proj_1", Nd4j.randn(DataType.FLOAT, IN_DIM, hiddenDim).muli(0.25));
        SDVariable b1 = sd.var("bias_1", Nd4j.zeros(DataType.FLOAT, hiddenDim));
        SDVariable hidden = sd.nn().gelu(sd.mmul(x, w1).add(b1)).mean(false, 1).rename(hiddenName);
        SDVariable w2 = sd.var("head", Nd4j.randn(DataType.FLOAT, hiddenDim, NUM_CLASSES).muli(0.25));
        sd.mmul(hidden, w2).rename("logits");
        return sd;
    }

    private static SameDiff buildTokenPolicy(int vocabSize) {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.INT64, -1, SEQ_LEN);
        SDVariable emb = sd.var("token_emb", Nd4j.randn(DataType.FLOAT, vocabSize, 16).muli(0.2));
        SDVariable h = sd.gather(emb, input, 0);
        SDVariable w1 = sd.var("ffn_w1", Nd4j.randn(DataType.FLOAT, 16, 16).muli(0.2));
        SDVariable w2 = sd.var("lm_head", Nd4j.randn(DataType.FLOAT, 16, vocabSize).muli(0.2));
        SDVariable act = sd.nn().gelu(sd.mmul(h, w1));
        sd.mmul(act, w2).rename("logits");
        return sd;
    }

    private static INDArray buildSeqFeatures(int n) {
        INDArray x = Nd4j.zeros(DataType.FLOAT, n, SEQ_LEN, IN_DIM);
        for (int i = 0; i < n; i++) {
            int cls = i % NUM_CLASSES;
            for (int t = 0; t < SEQ_LEN; t++) {
                x.putScalar(new int[]{i, t, cls * 2}, 1.2f);
                x.putScalar(new int[]{i, t, cls * 2 + 1}, -0.8f);
            }
        }
        return x.addi(Nd4j.randn(DataType.FLOAT, n, SEQ_LEN, IN_DIM).muli(0.05));
    }

    private static INDArray buildSeqLabels(int n) {
        INDArray y = Nd4j.zeros(DataType.FLOAT, n, NUM_CLASSES);
        for (int i = 0; i < n; i++) {
            y.putScalar(new int[]{i, i % NUM_CLASSES}, 1.0f);
        }
        return y;
    }

    private static double evalLoss(SameDiff sd, INDArray x, INDArray y) {
        Map<String, INDArray> feed = new HashMap<>();
        feed.put("x", x);
        feed.put("y", y);
        return sd.outputSingle(feed, "loss").getDouble(0);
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
}
