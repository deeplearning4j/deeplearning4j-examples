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

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.TrainingConfig;
import org.nd4j.autodiff.samediff.config.DistillationConfig;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.loss.DistillationKLLoss;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.dataset.adapter.SingletonDataSetIterator;
import org.nd4j.linalg.learning.config.Adam;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * HuggingFace GGUF teacher-to-student knowledge distillation example.
 *
 * <p>The example follows the same real ingestion path as the adjacent full,
 * LoRA, and QLoRA examples: it downloads a HuggingFace GGUF model, inspects and
 * optionally imports it, and uses its tokenizer to create a small next-token
 * batch. A larger SameDiff probe then produces cached teacher logits. A
 * separately initialized student learns from those logits through
 * {@link DistillationKLLoss} with temperature scaling.</p>
 *
 * <p>The compact probes keep the training portion quick and observable while
 * preserving the production workflow: run the expensive teacher once, cache
 * its logits, close or offload the teacher, and train the student repeatedly.</p>
 *
 * <pre>
 *   -Dexample.import.real=false   skip the heavyweight real GGUF import/output read
 *   -Dexample.teacher.epochs=20   compact teacher preparation epochs
 *   -Dexample.epochs=20           student distillation epochs
 *   -Dexample.temperature=4.0     soft-target temperature
 *   -Dexample.lr=0.02             Adam learning rate
 * </pre>
 */
public class HuggingFaceGgufDistillationExample {

    private static final String TEACHER_LOGITS = "teacher_logits";
    private static final String DISTILLATION_LOSS = "distillation_loss";

    public static void main(String[] args) throws Exception {
        int teacherEpochs = Integer.getInteger("example.teacher.epochs", 20);
        int epochs = Integer.getInteger("example.epochs", 20);
        double temperature = Double.parseDouble(System.getProperty("example.temperature", "4.0"));
        double learningRate = Double.parseDouble(System.getProperty("example.lr", "0.02"));

        DistillationConfig config = DistillationConfig.logitKD(
                HfGgufFineTuneSupport.LOGITS_NAME, TEACHER_LOGITS, temperature, 1.0);
        config.validate();

        try (HfGgufFineTuneSupport.Artifacts artifacts =
                     HfGgufFineTuneSupport.loadArtifacts("GGUF knowledge distillation")) {
            HfGgufFineTuneSupport.TrainingBatch batch =
                    HfGgufFineTuneSupport.makeTrainingBatch(artifacts.tokenizer());
            HfGgufFineTuneSupport.printBatch(batch);

            SameDiff teacher = HfGgufFineTuneSupport.buildProbeModel(12345L, 96);
            SameDiff student = HfGgufFineTuneSupport.buildProbeModel(98765L, 32);
            try {
                // Stand in for a pretrained teacher by fitting the larger-authority probe first.
                // Its logits are then cached, so no teacher forward pass occurs during student fitting.
                HfGgufFineTuneSupport.trainFull(teacher, batch.dataSet, teacherEpochs, learningRate);
                INDArray teacherLogits = teacher.outputSingle(
                        inputFeed(batch.dataSet.getFeatures()), HfGgufFineTuneSupport.LOGITS_NAME).detach();

                addDistillationObjective(student, config);
                DataSet distillationBatch = new DataSet(batch.dataSet.getFeatures(), teacherLogits);
                student.setTrainingConfig(TrainingConfig.builder()
                        .updater(new Adam(learningRate))
                        .dataSetFeatureMapping(HfGgufFineTuneSupport.INPUT_NAME)
                        .dataSetLabelMapping(TEACHER_LOGITS)
                        .skipBuilderValidation(true)
                        .build());

                Snapshot before = snapshot(student, distillationBatch);
                student.fit(new SingletonDataSetIterator(distillationBatch), epochs);
                Snapshot after = snapshot(student, distillationBatch);

                System.out.println("\n=== Cached-logit distillation ===");
                System.out.println("Teacher parameters: " + HfGgufFineTuneSupport.countParameters(teacher));
                System.out.println("Student parameters: " + HfGgufFineTuneSupport.countParameters(student));
                System.out.println("Temperature: " + config.getTemperature());
                System.out.println("Before: loss=" + before.loss + ", teacher/student agreement=" + before.agreement);
                System.out.println("After:  loss=" + after.loss + ", teacher/student agreement=" + after.agreement);
            } finally {
                student.close();
                teacher.close();
            }
        }
    }

    private static void addDistillationObjective(SameDiff student, DistillationConfig config) {
        SDVariable teacherLogits = student.placeHolder(
                TEACHER_LOGITS, DataType.FLOAT, -1, HfGgufFineTuneSupport.OUTPUT_BUCKETS);
        SDVariable studentLogits = student.getVariable(config.getStudentLogitVariable());
        SDVariable loss = new DistillationKLLoss(
                student, studentLogits, teacherLogits, config.getTemperature(), config.getAlpha())
                .outputVariable()
                .rename(DISTILLATION_LOSS);
        student.setLossVariables(loss);
    }

    private static Snapshot snapshot(SameDiff student, DataSet batch) {
        Map<String, INDArray> feed = new LinkedHashMap<>();
        feed.put(HfGgufFineTuneSupport.INPUT_NAME, batch.getFeatures());
        feed.put(TEACHER_LOGITS, batch.getLabels());

        Map<String, INDArray> output = student.output(
                feed, DISTILLATION_LOSS, HfGgufFineTuneSupport.LOGITS_NAME);
        INDArray studentLogits = output.get(HfGgufFineTuneSupport.LOGITS_NAME);
        INDArray teacherLogits = batch.getLabels();

        INDArray studentTop = studentLogits.argMax(1);
        INDArray teacherTop = teacherLogits.argMax(1);
        double agreement = studentTop.eq(teacherTop).castTo(DataType.FLOAT).meanNumber().doubleValue();
        return new Snapshot(output.get(DISTILLATION_LOSS).getDouble(0), agreement);
    }

    private static Map<String, INDArray> inputFeed(INDArray features) {
        Map<String, INDArray> feed = new LinkedHashMap<>();
        feed.put(HfGgufFineTuneSupport.INPUT_NAME, features);
        return feed;
    }

    private static final class Snapshot {
        private final double loss;
        private final double agreement;

        private Snapshot(double loss, double agreement) {
            this.loss = loss;
            this.agreement = agreement;
        }
    }
}
