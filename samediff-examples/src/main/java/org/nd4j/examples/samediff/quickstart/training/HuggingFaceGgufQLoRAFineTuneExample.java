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

import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.config.QLoraConfig;
import org.nd4j.autodiff.samediff.peft.PeftModel;

/**
 * HuggingFace GGUF to SameDiff QLoRA fine-tuning example.
 *
 * <p>QLoRA is still a PEFT adapter flow in SameDiff: a quantized-base policy plus
 * LoRA trainable matrices. This example starts with the HuggingFace GGUF download
 * and SameDiff output read, then trains a compact graph with QLoRA configured for
 * 4-bit NF4/double-quant style adaptation. The run prints the model output,
 * decoded generated text, and loss before and after fitting so the example is
 * observable.</p>
 */
public class HuggingFaceGgufQLoRAFineTuneExample {

    public static void main(String[] args) throws Exception {
        int epochs = Integer.getInteger("example.epochs", 4);
        int rank = Integer.getInteger("example.qlora.rank", 8);
        int probeGenTokens = Integer.getInteger("example.probe.gen.tokens", 4);
        double learningRate = Double.parseDouble(System.getProperty("example.lr", "0.03"));

        try (HfGgufFineTuneSupport.Artifacts artifacts =
                     HfGgufFineTuneSupport.loadArtifacts("QLoRA PEFT fine-tune")) {
            HfGgufFineTuneSupport.TrainingBatch batch =
                    HfGgufFineTuneSupport.makeTrainingBatch(artifacts.tokenizer());
            HfGgufFineTuneSupport.printBatch(batch);

            SameDiff base = HfGgufFineTuneSupport.buildProbeModel(12345L);
            PeftModel peft = null;
            SameDiff merged = null;
            try {
                QLoraConfig config = HfGgufFineTuneSupport.qloraConfig(rank);
                long baseParams = HfGgufFineTuneSupport.countParameters(base);
                peft = PeftModel.fromPretrained(base, config);

                System.out.println("\n=== QLoRA adapter setup ===");
                System.out.println(config.getSummary());
                System.out.println("Estimated quantized+adapter bytes for compact probe: "
                        + config.estimateMemoryBytes(baseParams));
                System.out.println(peft.getSummary());

                HfGgufFineTuneSupport.GeneratedText beforeGenerated =
                        HfGgufFineTuneSupport.generateInitialPeftText(config, artifacts.tokenizer(), probeGenTokens);
                HfGgufFineTuneSupport.TrainingRun run =
                        HfGgufFineTuneSupport.trainPeft(peft, batch.dataSet, epochs, learningRate);
                HfGgufFineTuneSupport.printRun("QLoRA PEFT fine-tune", run, batch.firstTargetBucket);
                HfGgufFineTuneSupport.GeneratedText afterGenerated =
                        HfGgufFineTuneSupport.generateText(peft, artifacts.tokenizer(), batch, probeGenTokens);
                HfGgufFineTuneSupport.printGeneratedTextRun("QLoRA PEFT fine-tune", beforeGenerated, afterGenerated);

                merged = peft.mergeAndUnload();
                HfGgufFineTuneSupport.Snapshot mergedSnapshot =
                        HfGgufFineTuneSupport.snapshot(merged, batch.dataSet);
                System.out.println("\nMerged QLoRA adapter output read:");
                HfGgufFineTuneSupport.printSnapshot("Merged", mergedSnapshot);
                HfGgufFineTuneSupport.GeneratedText mergedGenerated =
                        HfGgufFineTuneSupport.generateText(merged, artifacts.tokenizer(), batch, probeGenTokens);
                HfGgufFineTuneSupport.printGeneratedText("Merged QLoRA generated", mergedGenerated);
            } finally {
                if (merged != null) {
                    merged.close();
                }
                if (peft != null) {
                    peft.getModel().close();
                }
                base.close();
            }
        }
    }
}
