/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.deeplearning4j.examples.sample;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.TrainingConfig;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;
import org.nd4j.linalg.dataset.adapter.SingletonDataSetIterator;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.weightinit.impl.XavierInitScheme;

import java.util.Collections;
import java.util.Map;

/**
 * Self-contained SameDiff starter example (primary API in DL4J 1.0.0-rewrite).
 *
 * <p>Builds a small 2-layer MLP in SameDiff, trains it on synthetic 2-class data with
 * {@code sd.fit(...)}, and runs DSP-compiled inference via {@code sd.output(...)}.</p>
 */
public class SameDiffQuickstart {

    public static void main(String[] args) {
        Nd4j.getRandom().setSeed(42);

        int nIn = 4;
        int hidden = 16;
        int nOut = 2;

        // 1. Define the SameDiff computation graph
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, -1, nIn);
        SDVariable label = sd.placeHolder("label", DataType.FLOAT, -1, nOut);

        SDVariable w1 = sd.var("w1", new XavierInitScheme('c', nIn, hidden), DataType.FLOAT, nIn, hidden);
        SDVariable b1 = sd.zero("b1", DataType.FLOAT, 1, hidden);
        SDVariable h1 = sd.nn.relu("h1", input.mmul(w1).add(b1), 0.0);

        SDVariable w2 = sd.var("w2", new XavierInitScheme('c', hidden, nOut), DataType.FLOAT, hidden, nOut);
        SDVariable b2 = sd.zero("b2", DataType.FLOAT, 1, nOut);
        SDVariable logits = h1.mmul(w2).add("logits", b2);
        SDVariable probs = sd.nn.softmax("probs", logits);

        SDVariable loss = sd.loss.softmaxCrossEntropy("loss", label, logits, null);
        sd.setLossVariables(loss);

        // 2. Configure training
        TrainingConfig config = new TrainingConfig.Builder()
            .updater(new Adam(1e-2))
            .dataSetFeatureMapping("input")
            .dataSetLabelMapping("label")
            .build();
        sd.setTrainingConfig(config);

        // 3. Synthetic dataset: class 0 if sum(x) < 0, class 1 if sum(x) >= 0
        int numSamples = 64;
        INDArray features = Nd4j.randn(DataType.FLOAT, numSamples, nIn);
        INDArray labels = Nd4j.zeros(DataType.FLOAT, numSamples, nOut);
        for (int i = 0; i < numSamples; i++) {
            int cls = features.getRow(i).sumNumber().doubleValue() >= 0.0 ? 1 : 0;
            labels.putScalar(i, cls, 1.0f);
        }

        DataSetIterator iter = new SingletonDataSetIterator(new DataSet(features, labels));
        sd.fit(iter, 25);

        // 4. DSP-compiled inference (DSP is active by default on sd.output)
        INDArray probe = Nd4j.createFromArray(new float[][]{
            {-1.5f, -0.5f, -1.0f, -0.2f},
            { 1.5f,  0.5f,  1.0f,  0.2f}
        });
        Map<String, INDArray> out = sd.output(Collections.singletonMap("input", probe), "probs");
        INDArray predProbs = out.get("probs");
        System.out.println("Predicted probabilities:\n" + predProbs);
        System.out.println("Predicted classes: " + predProbs.argMax(1));
    }
}
