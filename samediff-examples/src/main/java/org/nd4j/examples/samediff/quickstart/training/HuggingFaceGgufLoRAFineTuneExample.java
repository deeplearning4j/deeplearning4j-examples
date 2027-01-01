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
import org.nd4j.autodiff.samediff.config.LoraConfig;
import org.nd4j.autodiff.samediff.peft.PeftModel;

/**
 * HuggingFace GGUF to SameDiff LoRA fine-tuning example.
 *
 * <p>This follows the real ingestion path first: HuggingFace download, GGUF
 * metadata inspection, SameDiff import, and a generated-output read from the
 * imported model. It then applies LoRA to a compact SameDiff probe whose target
 * module names match the imported GGUF graph convention, trains only adapter
 * matrices, and prints the loss/output plus decoded generated text before and
 * after fitting.</p>
 */
public class HuggingFaceGgufLoRAFineTuneExample {

    public static void main(String[] args) throws Exception {
        int epochs = Integer.getInteger("example.epochs", 4);
        int rank = Integer.getInteger("example.lora.rank", 4);
        int probeGenTokens = Integer.getInteger("example.probe.gen.tokens", 4);
        double learningRate = Double.parseDouble(System.getProperty("example.lr", "0.03"));

        try (HfGgufFineTuneSupport.Artifacts artifacts =
                     HfGgufFineTuneSupport.loadArtifacts("LoRA PEFT fine-tune")) {
            HfGgufFineTuneSupport.TrainingBatch batch =
                    HfGgufFineTuneSupport.makeTrainingBatch(artifacts.tokenizer());
            HfGgufFineTuneSupport.printBatch(batch);

            SameDiff base = HfGgufFineTuneSupport.buildProbeModel(12345L);
            PeftModel peft = null;
            SameDiff merged = null;
            try {
                LoraConfig config = HfGgufFineTuneSupport.loraConfig(rank);
                peft = PeftModel.fromPretrained(base, config);

                System.out.println("\n=== LoRA adapter setup ===");
                System.out.println(config.getSummary());
                System.out.println(peft.getSummary());

                HfGgufFineTuneSupport.GeneratedText beforeGenerated =
                        HfGgufFineTuneSupport.generateInitialPeftText(config, artifacts.tokenizer(), probeGenTokens);
                HfGgufFineTuneSupport.TrainingRun run =
                        HfGgufFineTuneSupport.trainPeft(peft, batch.dataSet, epochs, learningRate);
                HfGgufFineTuneSupport.printRun("LoRA PEFT fine-tune", run, batch.firstTargetBucket);
                HfGgufFineTuneSupport.GeneratedText afterGenerated =
                        HfGgufFineTuneSupport.generateText(peft, artifacts.tokenizer(), batch, probeGenTokens);
                HfGgufFineTuneSupport.printGeneratedTextRun("LoRA PEFT fine-tune", beforeGenerated, afterGenerated);

                merged = peft.mergeAndUnload();
                HfGgufFineTuneSupport.Snapshot mergedSnapshot =
                        HfGgufFineTuneSupport.snapshot(merged, batch.dataSet);
                System.out.println("\nMerged adapter output read:");
                HfGgufFineTuneSupport.printSnapshot("Merged", mergedSnapshot);
                HfGgufFineTuneSupport.GeneratedText mergedGenerated =
                        HfGgufFineTuneSupport.generateText(merged, artifacts.tokenizer(), batch, probeGenTokens);
                HfGgufFineTuneSupport.printGeneratedText("Merged generated", mergedGenerated);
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
