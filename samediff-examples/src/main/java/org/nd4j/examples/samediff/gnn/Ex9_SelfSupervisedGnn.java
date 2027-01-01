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

package org.nd4j.examples.samediff.gnn;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.HashMap;
import java.util.Map;
import java.util.Random;

/**
 * Self-supervised graph representation learning with the GRACE contrastive objective,
 * followed by a linear probe that shows the learned embeddings separate communities
 * more accurately than raw node features.
 *
 * <h2>Approach — GRACE (Graph Contrastive Representation Learning)</h2>
 * <p>We build a synthetic two-community graph of 30 nodes. In each pretraining epoch we
 * produce <em>two stochastic views</em> of the graph by independently:
 * <ol>
 *   <li><b>Feature masking</b> — each feature dimension is zeroed-out with probability
 *       {@code pMask = 0.2}, independently per view.</li>
 *   <li><b>Edge dropping</b> — each edge is removed from the CSR adjacency with probability
 *       {@code pDrop = 0.2}, independently per view.</li>
 * </ol>
 * A shared two-layer GCN encoder maps each corrupted view to an embedding matrix
 * {@code Z1} and {@code Z2} of shape {@code [n, d]}. The GRACE loss
 * ({@link org.nd4j.autodiff.samediff.ops.SDGraph#graceLoss graceLoss})
 * then maximises agreement between the two embeddings for the <em>same</em> node while
 * pushing all other node pairs apart — an InfoNCE contrastive objective.
 *
 * <h2>Alternative self-supervised losses</h2>
 * <ul>
 *   <li><b>DGI</b> — {@code sd.graph().dgiLoss(H, Hneg, discW)} where {@code Hneg} is
 *       the embedding of the same graph with row-shuffled features.  The bilinear
 *       discriminator {@code discW} is a {@code [d, d]} weight matrix.</li>
 *   <li><b>BGRL</b> — {@code sd.graph().bgrlLoss(onlineZ, targetZ, predW)} uses two
 *       asymmetric encoders (online + target, target updated by EMA) with a predictor
 *       {@code predW} of shape {@code [d, d]}.  No negative samples needed.</li>
 * </ul>
 *
 * <h2>Linear probe</h2>
 * <p>After pretraining, the encoder is frozen and a logistic-regression probe (a single
 * weight matrix + bias, no activation) is trained for {@code PROBE_EPOCHS} steps on
 * four labelled nodes per community (8 labels total).  The same probe is trained on the
 * raw node features for comparison.  Because the graph convolutions incorporate
 * structural neighbourhood information that raw features lack, the embedding probe
 * consistently wins.
 *
 * <p><b>Expected output</b> — loss curve decreasing from ~4 to <1; probe accuracy on
 * raw features ~60–70 %; probe accuracy on GRACE embeddings ~90–100 %.
 */
public class Ex9_SelfSupervisedGnn {

    // -----------------------------------------------------------------------
    // Hyper-parameters
    // -----------------------------------------------------------------------
    static final int    N              = 30;    // total nodes
    static final int    COMMUNITY_SIZE = 15;    // nodes 0–14 = community 0, 15–29 = community 1
    static final int    F_IN           = 4;     // raw feature dimension
    static final int    HIDDEN         = 16;    // GCN hidden dimension (= embedding dimension)
    static final int    NUM_CLASSES    = 2;
    static final int    PRETRAIN_EPOCHS= 300;
    static final int    PROBE_EPOCHS   = 300;
    static final double LR_PRETRAIN    = 0.02;
    static final double LR_PROBE       = 0.05;
    static final double TAU            = 0.5;   // GRACE temperature
    static final double P_MASK         = 0.20;  // feature-mask probability per view
    static final double P_DROP         = 0.20;  // edge-drop probability per view
    static final long   SEED           = 42L;

    // -----------------------------------------------------------------------
    // Entry point
    // -----------------------------------------------------------------------

    public static void main(String[] args) {
        Nd4j.getRandom().setSeed(SEED);
        Random rng = new Random(SEED);

        // ----------------------------------------------------------------
        // 1. Synthetic graph: two dense communities + a few cross-edges
        // ----------------------------------------------------------------
        int[][] edges = buildTwoCommunityEdges(rng);
        GnnExampleGraphs.Csr fullGraph = GnnExampleGraphs.normalizedCsr(N, edges);

        // Node features: community-correlated signal + noise.
        // Dimensions 0–1 are biased by community membership; dims 2–3 are pure noise.
        INDArray rawFeatures = buildFeatures(rng);

        // Community labels: 0 for nodes 0–14, 1 for nodes 15–29.
        int[] labels = new int[N];
        for (int i = COMMUNITY_SIZE; i < N; i++) labels[i] = 1;

        // ----------------------------------------------------------------
        // 2. Build the encoder SameDiff graph (two-layer GCN, shared weights).
        // Weights are declared as sd.var so gradients can be computed.
        // The CSR arrays differ each epoch (edge-dropping), so they are
        // placeholders rather than constants.
        // ----------------------------------------------------------------
        SameDiff sd = SameDiff.create();

        // GCN layer 0 weights + bias: [F_IN -> HIDDEN]
        SDVariable w0 = sd.var("w0", Nd4j.randn(DataType.DOUBLE, F_IN, HIDDEN).muli(0.3));
        SDVariable b0 = sd.var("b0", Nd4j.zeros(DataType.DOUBLE, HIDDEN));
        // GCN layer 1 weights + bias: [HIDDEN -> HIDDEN]
        SDVariable w1 = sd.var("w1", Nd4j.randn(DataType.DOUBLE, HIDDEN, HIDDEN).muli(0.3));
        SDVariable b1 = sd.var("b1", Nd4j.zeros(DataType.DOUBLE, HIDDEN));

        // Placeholders for the two views (features + CSR arrays may differ each step).
        // View 1
        SDVariable X1      = sd.placeHolder("X1",      DataType.DOUBLE, N, F_IN);
        SDVariable aVals1  = sd.placeHolder("aVals1",  DataType.DOUBLE, -1);
        SDVariable colIdx1 = sd.placeHolder("colIdx1", DataType.INT32,  -1);
        SDVariable rowPtr1 = sd.placeHolder("rowPtr1", DataType.INT32,  N + 1);
        // View 2
        SDVariable X2      = sd.placeHolder("X2",      DataType.DOUBLE, N, F_IN);
        SDVariable aVals2  = sd.placeHolder("aVals2",  DataType.DOUBLE, -1);
        SDVariable colIdx2 = sd.placeHolder("colIdx2", DataType.INT32,  -1);
        SDVariable rowPtr2 = sd.placeHolder("rowPtr2", DataType.INT32,  N + 1);

        // Encoder: view 1
        SDVariable h1     = sd.gnn().gcnConv(X1, w0, b0, aVals1, colIdx1, rowPtr1, N, N, true);
        SDVariable z1     = sd.gnn().gcnConv(h1, w1, b1, aVals1, colIdx1, rowPtr1, N, N, false);

        // Encoder: view 2 (same weights, different augmented inputs)
        SDVariable h2     = sd.gnn().gcnConv(X2, w0, b0, aVals2, colIdx2, rowPtr2, N, N, true);
        SDVariable z2     = sd.gnn().gcnConv(h2, w1, b1, aVals2, colIdx2, rowPtr2, N, N, false);

        // GRACE contrastive loss — needs an [N, N] identity matrix as a mask
        // that tells the loss which pairs are positive (same node across views).
        SDVariable identity = sd.constant("identity", Nd4j.eye(N));
        SDVariable loss = sd.graph().graceLoss("graceLoss", z1, z2, identity, TAU);
        sd.setLossVariables(loss);

        String[] trainable = {"w0", "b0", "w1", "b1"};

        // ----------------------------------------------------------------
        // 3. Pretraining loop — stochastic augmentation each epoch
        // ----------------------------------------------------------------
        System.out.printf("Pretraining GRACE on a %d-node, 2-community graph "
                + "(%d epochs)...%n", N, PRETRAIN_EPOCHS);

        for (int epoch = 0; epoch <= PRETRAIN_EPOCHS; epoch++) {
            // Two independently augmented views
            INDArray xMasked1 = maskFeatures(rawFeatures, P_MASK, rng);
            INDArray xMasked2 = maskFeatures(rawFeatures, P_MASK, rng);

            GnnExampleGraphs.Csr csr1 = dropEdges(N, edges, P_DROP, rng);
            GnnExampleGraphs.Csr csr2 = dropEdges(N, edges, P_DROP, rng);

            Map<String, INDArray> feed = new HashMap<>();
            feed.put("X1",      xMasked1);
            feed.put("aVals1",  csr1.valuesArr());
            feed.put("colIdx1", csr1.colIdxArr());
            feed.put("rowPtr1", csr1.rowPtrArr());
            feed.put("X2",      xMasked2);
            feed.put("aVals2",  csr2.valuesArr());
            feed.put("colIdx2", csr2.colIdxArr());
            feed.put("rowPtr2", csr2.rowPtrArr());

            Map<String, INDArray> grads = sd.calculateGradients(feed, trainable);
            for (String name : trainable) {
                sd.getVariable(name).getArr().subi(grads.get(name).mul(LR_PRETRAIN));
            }

            if (epoch % 50 == 0) {
                double l = sd.output(feed, loss.name()).get(loss.name()).getDouble(0);
                System.out.printf("  epoch %3d   GRACE loss = %.4f%n", epoch, l);
            }
        }

        // ----------------------------------------------------------------
        // 4. Freeze encoder: extract embeddings on the FULL, clean graph
        // ----------------------------------------------------------------
        Map<String, INDArray> cleanFeed = new HashMap<>();
        cleanFeed.put("X1",      rawFeatures);
        cleanFeed.put("aVals1",  fullGraph.valuesArr());
        cleanFeed.put("colIdx1", fullGraph.colIdxArr());
        cleanFeed.put("rowPtr1", fullGraph.rowPtrArr());
        // View 2 feed required by the graph even though we only read z1.
        cleanFeed.put("X2",      rawFeatures);
        cleanFeed.put("aVals2",  fullGraph.valuesArr());
        cleanFeed.put("colIdx2", fullGraph.colIdxArr());
        cleanFeed.put("rowPtr2", fullGraph.rowPtrArr());

        INDArray embeddings = sd.output(cleanFeed, z1.name()).get(z1.name());  // [N, HIDDEN]

        // ----------------------------------------------------------------
        // 5. Linear probe: train a 1-layer logistic regression on 4 labeled
        //    nodes per community (8 total), test on the remaining 22.
        // ----------------------------------------------------------------
        int[] trainNodes = {0, 3, 6, 9, 15, 18, 21, 24};  // 4 per community
        System.out.println("\nTraining linear probe on 8 labeled nodes (4 per community)...");

        double rawAcc   = trainAndEvalProbe(rawFeatures, labels, trainNodes, PROBE_EPOCHS, LR_PROBE, "raw");
        double graceAcc = trainAndEvalProbe(embeddings,  labels, trainNodes, PROBE_EPOCHS, LR_PROBE, "GRACE");

        System.out.printf("%nLinear probe accuracy%n");
        System.out.printf("  On raw features  : %.1f%%%n", rawAcc   * 100.0);
        System.out.printf("  On GRACE embeddings: %.1f%%%n", graceAcc * 100.0);
        System.out.println("\n(GRACE embeddings should score higher — the GCN encoder");
        System.out.println(" bakes in neighbourhood structure that raw features lack.)");
    }

    // -----------------------------------------------------------------------
    // Linear probe — trained on trainNodes, tested on all OTHER nodes.
    // Uses a plain SameDiff softmax cross-entropy to stay consistent with
    // the rest of the example series.
    // -----------------------------------------------------------------------
    static double trainAndEvalProbe(INDArray features, int[] allLabels,
                                    int[] trainNodes, int epochs, double lr,
                                    String tag) {
        int d = (int) features.size(1);

        // Build train / test splits.
        boolean[] isTrain = new boolean[N];
        for (int idx : trainNodes) isTrain[idx] = true;

        // Gather train rows.
        int nTrain = trainNodes.length;
        INDArray trainX = Nd4j.zeros(DataType.DOUBLE, nTrain, d);
        INDArray trainYOneHot = Nd4j.zeros(DataType.DOUBLE, nTrain, NUM_CLASSES);
        for (int i = 0; i < nTrain; i++) {
            trainX.putRow(i, features.getRow(trainNodes[i]));
            trainYOneHot.putScalar(i, allLabels[trainNodes[i]], 1.0);
        }

        // Gather test rows.
        int nTest = N - nTrain;
        int[] testNodes = new int[nTest];
        int ti = 0;
        for (int i = 0; i < N; i++) if (!isTrain[i]) testNodes[ti++] = i;
        INDArray testX = Nd4j.zeros(DataType.DOUBLE, nTest, d);
        int[] testLabels = new int[nTest];
        for (int i = 0; i < nTest; i++) {
            testX.putRow(i, features.getRow(testNodes[i]));
            testLabels[i] = allLabels[testNodes[i]];
        }

        // Probe graph.
        SameDiff probe = SameDiff.create();
        SDVariable pX  = sd_const(probe, "pX",  trainX);
        SDVariable pY  = sd_const(probe, "pY",  trainYOneHot);
        SDVariable pW  = probe.var("pW", Nd4j.randn(DataType.DOUBLE, d, NUM_CLASSES).muli(0.1));
        SDVariable pB  = probe.var("pB", Nd4j.zeros(DataType.DOUBLE, NUM_CLASSES));

        SDVariable logits  = pX.mmul(pW).add(pB);                              // [nTrain, 2]
        SDVariable softmax = probe.nn().softmax("psoftmax", logits);
        SDVariable ce      = probe.math().neg(pY.mul(probe.math().log(softmax.add(1e-7))));
        probe.mean("ploss", ce);
        probe.setLossVariables("ploss");

        Map<String, INDArray> noFeed = new HashMap<>();
        for (int epoch = 0; epoch < epochs; epoch++) {
            Map<String, INDArray> g = probe.calculateGradients(noFeed, "pW", "pB");
            probe.getVariable("pW").getArr().subi(g.get("pW").mul(lr));
            probe.getVariable("pB").getArr().subi(g.get("pB").mul(lr));
        }

        // Inference: reuse probe weights on the test set.
        INDArray wArr = probe.getVariable("pW").getArr();
        INDArray bArr = probe.getVariable("pB").getArr();
        INDArray testLogits = testX.mmul(wArr).addRowVector(bArr);             // [nTest, 2]
        INDArray pred = testLogits.argMax(1);

        int correct = 0;
        for (int i = 0; i < nTest; i++) {
            if (pred.getInt(i) == testLabels[i]) correct++;
        }
        double acc = (double) correct / nTest;
        System.out.printf("  [%s probe] test accuracy: %d/%d = %.1f%%%n",
                tag, correct, nTest, acc * 100.0);
        return acc;
    }

    // -----------------------------------------------------------------------
    // Graph + feature construction helpers
    // -----------------------------------------------------------------------

    /** Two dense cliques (0–14 and 15–29) with a handful of cross-community edges. */
    static int[][] buildTwoCommunityEdges(Random rng) {
        java.util.List<int[]> edgeList = new java.util.ArrayList<>();
        // Intra-community edges: ~50 % random pairs within each community.
        addIntraCommunityEdges(edgeList, 0,            COMMUNITY_SIZE, rng, 0.5);
        addIntraCommunityEdges(edgeList, COMMUNITY_SIZE, N,            rng, 0.5);
        // A small number of cross edges (about 3).
        for (int k = 0; k < 3; k++) {
            edgeList.add(new int[]{rng.nextInt(COMMUNITY_SIZE),
                                   COMMUNITY_SIZE + rng.nextInt(COMMUNITY_SIZE)});
        }
        return edgeList.toArray(new int[0][]);
    }

    static void addIntraCommunityEdges(java.util.List<int[]> edges,
                                       int start, int end, Random rng, double prob) {
        for (int u = start; u < end; u++) {
            for (int v = u + 1; v < end; v++) {
                if (rng.nextDouble() < prob) edges.add(new int[]{u, v});
            }
        }
    }

    /** Community-correlated features: dims 0–1 biased by label, dims 2–3 pure noise. */
    static INDArray buildFeatures(Random rng) {
        INDArray X = Nd4j.randn(DataType.DOUBLE, N, F_IN);  // seed already set
        for (int i = 0; i < N; i++) {
            int label = (i < COMMUNITY_SIZE) ? 0 : 1;
            // Shift the first two dims by ±0.8 depending on community.
            double shift = (label == 0) ? 0.8 : -0.8;
            X.putScalar(i, 0, X.getDouble(i, 0) + shift);
            X.putScalar(i, 1, X.getDouble(i, 1) - shift);
        }
        return X;
    }

    /**
     * Returns a copy of {@code X} where each feature dimension is independently
     * zeroed with probability {@code p}.
     */
    static INDArray maskFeatures(INDArray X, double p, Random rng) {
        INDArray masked = X.dup();
        int cols = (int) X.size(1);
        for (int j = 0; j < cols; j++) {
            if (rng.nextDouble() < p) {
                // Zero out column j for all nodes.
                masked.getColumn(j).assign(0.0);
            }
        }
        return masked;
    }

    /**
     * Returns a new normalised CSR where each original edge is independently kept
     * with probability {@code 1 - pDrop}.  Self-loops are never dropped.
     */
    static GnnExampleGraphs.Csr dropEdges(int n, int[][] undirectedEdges,
                                          double pDrop, Random rng) {
        java.util.List<int[]> kept = new java.util.ArrayList<>();
        for (int[] e : undirectedEdges) {
            if (rng.nextDouble() >= pDrop) kept.add(e);
        }
        return GnnExampleGraphs.normalizedCsr(n, kept.toArray(new int[0][]));
    }

    /** Convenience: register an INDArray as an sd.constant with the given name. */
    static SDVariable sd_const(SameDiff sd, String name, INDArray arr) {
        return sd.constant(name, arr);
    }
}
