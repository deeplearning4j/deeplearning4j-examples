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

import java.util.*;

/**
 * Graph construction from tabular data, then GCN node classification.
 *
 * <p>The starting point is a purely tabular 2-class point cloud — no graph exists
 * yet.  This example walks through the complete pipeline:
 *
 * <ol>
 *   <li><b>Similarity</b> — compute a pairwise cosine-similarity matrix from raw
 *       features with {@code sd.graph().cosineSimilarity}.</li>
 *   <li><b>kNN graph</b> — select each node's k nearest neighbours with
 *       {@code sd.graph().knnGraph}, yielding a sparse directed adjacency.</li>
 *   <li><b>Symmetrize &amp; normalize</b> — make the adjacency undirected and
 *       convert it to the symmetric-normalised CSR form that {@code gcnConv}
 *       expects ({@code sd.sparse().denseToCsr} + Java-side re-normalisation).</li>
 *   <li><b>2-layer GCN</b> — train a node classifier on a small labeled subset
 *       in the same style as {@link Ex1_GcnNodeClassification}.</li>
 *   <li><b>No-graph baseline</b> — train the same architecture without graph
 *       smoothing (identity CSR) to show the constructed graph helps.</li>
 *   <li><b>Correlation matrix</b> — brief demo of an alternative graph
 *       construction using {@code sd.graph().correlationMatrix}, which builds a
 *       feature-space correlation graph useful for variable graphs rather than
 *       sample graphs.</li>
 * </ol>
 *
 * <p>The synthetic dataset: 40 samples × 8 features, 2 balanced classes.
 * Class means are set 1.5 units apart along alternate feature axes so the
 * classes are linearly separable but cosine similarity over the raw features
 * already reveals the community structure.  All randomness is seeded at 42.
 *
 * <p>All computations run on CPU and finish in well under a minute.
 */
public class Ex8_GraphConstruction {

    static final int N          = 40;   // samples (graph nodes)
    static final int F          = 8;    // features per sample
    static final int NUM_CLASS  = 2;
    static final int K_NN       = 5;    // neighbours per node
    static final int HIDDEN     = 16;   // GCN hidden dimension

    // Fraction of nodes to use as labeled training examples.
    static final int N_LABELED  = 10;   // 5 per class

    public static void main(String[] args) {
        Nd4j.getRandom().setSeed(42L);
        System.out.println("=== Ex8: Graph Construction from Tabular Data + GCN Classifier ===\n");

        // ---- (a) Build the synthetic dataset ----
        System.out.println("--- (a) Synthetic point cloud (40 samples × 8 features, 2 classes) ---");
        int[] labels = new int[N];
        INDArray features = buildPointCloud(labels);
        System.out.printf("  Dataset: %d samples, %d features, %d classes%n", N, F, NUM_CLASS);
        System.out.println();

        // ---- (b) Cosine similarity + kNN graph ----
        System.out.println("--- (b) Cosine similarity → kNN graph (k=" + K_NN + ") ---");
        INDArray knnAdj = buildKnnAdj(features);
        System.out.println("  kNN adjacency constructed (dense [40,40]).");
        System.out.println();

        // ---- (c) Symmetrize, normalize, convert to CSR ----
        System.out.println("--- (c) Symmetrize, D^{-1/2} A D^{-1/2} normalize, denseToCsr ---");
        GnnExampleGraphs.Csr normCsr = symmetrizeAndNormalize(N, knnAdj);
        System.out.printf("  CSR: nnz=%d (avg %.1f edges/node)%n",
                normCsr.nnz(), (double) normCsr.nnz() / N);
        System.out.println();

        // ---- (d) 2-layer GCN on the constructed graph ----
        System.out.println("--- (d) 2-layer GCN on constructed kNN graph ---");
        double gcnAcc = trainAndEval(features, labels, normCsr, "kNN-GCN");
        System.out.printf("  kNN-GCN test accuracy: %.1f%%%n", gcnAcc * 100);
        System.out.println();

        // ---- (e) No-graph baseline (identity adjacency, no smoothing) ----
        System.out.println("--- (e) No-graph baseline (identity adjacency) ---");
        GnnExampleGraphs.Csr identityCsr = identityCsr(N);
        double baseAcc = trainAndEval(features, labels, identityCsr, "NoGraph");
        System.out.printf("  No-graph baseline test accuracy: %.1f%%%n", baseAcc * 100);
        System.out.printf("  Graph helps: %s (GCN: %.1f%% vs baseline: %.1f%%)%n",
                gcnAcc >= baseAcc ? "YES" : "NO",
                gcnAcc * 100, baseAcc * 100);
        System.out.println();

        // ---- (f) Correlation matrix as an alternative construction ----
        System.out.println("--- (f) Correlation matrix: alternative variable-graph construction ---");
        sectionCorrelationMatrix(features);

        System.out.println("=== Done ===");
    }

    // =========================================================================
    // (a) Synthetic point cloud
    // =========================================================================

    /**
     * Generate a 2-class Gaussian point cloud with class-dependent feature means.
     *
     * <p>Class 0 nodes have mean +1.5 on even-indexed features and 0 elsewhere;
     * class 1 nodes have mean +1.5 on odd-indexed features.  Both classes share
     * unit-variance isotropic noise.  The classes are well-separated in cosine
     * space even without feature engineering.
     */
    static INDArray buildPointCloud(int[] labels) {
        INDArray X = Nd4j.randn(DataType.DOUBLE, N, F);
        for (int i = 0; i < N; i++) {
            labels[i] = i < N / 2 ? 0 : 1;
            // Shift class-specific features.
            for (int f = 0; f < F; f++) {
                if (f % 2 == labels[i]) {
                    X.putScalar(i, f, X.getDouble(i, f) + 1.5);
                }
            }
        }
        return X;
    }

    // =========================================================================
    // (b) Cosine similarity + kNN graph construction
    // =========================================================================

    /**
     * Build a kNN adjacency matrix from raw features using SameDiff.
     *
     * <p>{@code cosineSimilarity(features)} computes sim[i,j] = (x_i · x_j) /
     * (||x_i|| ||x_j||), a standard baseline for feature-based graph construction.
     * {@code knnGraph(similarity, k, n)} then keeps each node's k highest-scoring
     * neighbours (zeroing the rest), yielding a sparse directed adjacency.  We
     * evaluate and return the dense adjacency as a plain INDArray for the
     * symmetrisation step that follows.
     */
    static INDArray buildKnnAdj(INDArray features) {
        SameDiff sd = SameDiff.create();
        SDVariable feat = sd.constant("feat", features);

        // cosineSimilarity returns [n, n] with unit diagonal.
        SDVariable simMatrix = sd.graph().cosineSimilarity("cosim", feat);

        // knnGraph: keep top-k per row — returns [n, n] with k non-zeros per row.
        SDVariable knn = sd.graph().knnGraph("knn", simMatrix, K_NN, N);

        INDArray result = sd.output(Collections.emptyMap(), "knn").get("knn");
        return result;
    }

    // =========================================================================
    // (c) Symmetrize, D^{-1/2} A D^{-1/2}, denseToCsr
    // =========================================================================

    /**
     * Symmetrize a directed kNN adjacency and apply symmetric normalisation.
     *
     * <p>The kNN graph is directed (node i keeps k neighbours, but they may not
     * keep i back).  We symmetrize by taking {@code max(A, A^T)}: if either
     * direction has a non-zero weight we declare the edge undirected.  We then
     * add self-loops and apply D^{-1/2} (A+I) D^{-1/2} exactly as
     * {@link GnnExampleGraphs#normalizedCsr} does for hand-coded edge lists.
     *
     * <p>Rather than re-implementing the CSR builder in Java we use
     * {@code sd.sparse().denseToCsr(dense, threshold)} to obtain the CSR triplet
     * (values, colIdx, rowPtr) in one call.  We then reconstruct
     * {@link GnnExampleGraphs.Csr} from the extracted arrays so the rest of the
     * example can call {@code gcnConv} in exactly the same way as Ex1.
     */
    static GnnExampleGraphs.Csr symmetrizeAndNormalize(int n, INDArray knnDense) {
        // Symmetrize: A_sym = elementwise max(A, A^T).
        INDArray adjSym = Nd4j.zeros(DataType.DOUBLE, n, n);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                double v = Math.max(knnDense.getDouble(i, j), knnDense.getDouble(j, i));
                adjSym.putScalar(i, j, v);
            }
        }

        // Add self-loops (A + I) for GCN-style smoothing.
        for (int i = 0; i < n; i++) adjSym.putScalar(i, i, adjSym.getDouble(i, i) + 1.0);

        // Degree vector for D^{-1/2} computation.
        double[] deg = new double[n];
        for (int i = 0; i < n; i++) {
            double d = 0;
            for (int j = 0; j < n; j++) d += adjSym.getDouble(i, j);
            deg[i] = d;
        }

        // Compute D^{-1/2} A D^{-1/2} elementwise.
        INDArray normAdj = Nd4j.zeros(DataType.DOUBLE, n, n);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                double a = adjSym.getDouble(i, j);
                if (a != 0.0) {
                    normAdj.putScalar(i, j, a / Math.sqrt(deg[i] * deg[j]));
                }
            }
        }

        // Use denseToCsr to extract (values, colIdx, rowPtr) from the normalised
        // dense adjacency.  Threshold = 0.0 retains all structural non-zeros.
        SameDiff sdCsr = SameDiff.create();
        SDVariable denseVar = sdCsr.constant("norm_adj", normAdj);
        // denseToCsr returns SDVariable[3]: [values, colIdx, rowPtr]
        SDVariable[] csrParts = sdCsr.sparse().denseToCsr(denseVar, 0.0);
        Map<String, INDArray> csrOut = sdCsr.output(Collections.emptyMap(),
                csrParts[0].name(), csrParts[1].name(), csrParts[2].name());

        INDArray valuesArr = csrOut.get(csrParts[0].name());
        INDArray colIdxArr = csrOut.get(csrParts[1].name());
        INDArray rowPtrArr = csrOut.get(csrParts[2].name());

        double[] values = valuesArr.toDoubleVector();
        int[]    colIdx = colIdxArr.toIntVector();
        int[]    rowPtr = rowPtrArr.toIntVector();

        return new GnnExampleGraphs.Csr(n, rowPtr, colIdx, values);
    }

    // =========================================================================
    // (d/e) Train and evaluate a 2-layer GCN
    // =========================================================================

    /**
     * Train a 2-layer GCN on the supplied CSR adjacency, report test accuracy.
     *
     * <p>The architecture and training loop are identical to
     * {@link Ex1_GcnNodeClassification}: two stacked {@code gcnConv} layers
     * (the first with ReLU, the second producing raw logits), cross-entropy loss
     * over labeled nodes, and manual SGD updates on the weight variables.
     * Only {@code N_LABELED} nodes (5 per class) are labeled at training time;
     * the remaining nodes form the test set.
     *
     * <p>Passing the identity-CSR adjacency (section e) disables all neighbourhood
     * smoothing, so the classifier must rely on per-node features alone — giving
     * the no-graph baseline.
     */
    static double trainAndEval(INDArray features, int[] labels,
                               GnnExampleGraphs.Csr g, String tag) {

        // Build labeled / test splits (stratified: 5 per class).
        Set<Integer> labeledSet = new HashSet<>();
        int perClass = N_LABELED / NUM_CLASS;
        int[] countPerClass = new int[NUM_CLASS];
        for (int i = 0; i < N; i++) {
            if (countPerClass[labels[i]] < perClass) {
                labeledSet.add(i);
                countPerClass[labels[i]]++;
            }
        }

        // One-hot labels and a mask for the labeled nodes.
        INDArray yFull    = GnnExampleGraphs.oneHot(labels, NUM_CLASS);
        INDArray labelMask = Nd4j.zeros(DataType.DOUBLE, N, NUM_CLASS);
        for (int i : labeledSet) {
            labelMask.putScalar(i, 0, 1.0);
            labelMask.putScalar(i, 1, 1.0);
        }

        SameDiff sd = SameDiff.create();

        SDVariable colIdx  = sd.constant("col_" + tag,  g.colIdxArr());
        SDVariable rowPtr  = sd.constant("row_" + tag,  g.rowPtrArr());
        SDVariable aNorm   = sd.constant("a_"   + tag,  g.valuesArr());
        SDVariable X       = sd.constant("X_"   + tag,  features);
        SDVariable yOH     = sd.constant("y_"   + tag,  yFull);
        SDVariable mask    = sd.constant("msk_" + tag,  labelMask);

        SDVariable w0 = sd.var("w0_" + tag, Nd4j.randn(DataType.DOUBLE, F,      HIDDEN    ).muli(0.3));
        SDVariable b0 = sd.var("b0_" + tag, Nd4j.zeros(DataType.DOUBLE, HIDDEN));
        SDVariable w1 = sd.var("w1_" + tag, Nd4j.randn(DataType.DOUBLE, HIDDEN, NUM_CLASS ).muli(0.3));
        SDVariable b1 = sd.var("b1_" + tag, Nd4j.zeros(DataType.DOUBLE, NUM_CLASS));

        // Layer 1: gcnConv + ReLU.
        SDVariable h = sd.gnn().gcnConv(X, w0, b0, aNorm, colIdx, rowPtr, N, N, /*relu=*/true);
        // Layer 2: gcnConv, raw logits.
        SDVariable logits  = sd.gnn().gcnConv(h, w1, b1, aNorm, colIdx, rowPtr, N, N, /*relu=*/false);
        SDVariable softmax = sd.nn().softmax("sm_" + tag, logits);

        // Masked cross-entropy: only supervised nodes contribute to the loss.
        SDVariable ce   = sd.math().neg(yOH.mul(sd.math().log(softmax.add(1e-7))));
        SDVariable loss = sd.mean("loss_" + tag, ce.mul(mask));
        sd.setLossVariables("loss_" + tag);

        String[] trainable = {"w0_" + tag, "b0_" + tag, "w1_" + tag, "b1_" + tag};
        double lr = 0.05;
        Map<String, INDArray> empty = new HashMap<>();

        System.out.printf("  Training [%s] for 300 epochs (lr=%.2f, labeled=%d/%d)...%n",
                tag, lr, N_LABELED, N);
        for (int epoch = 0; epoch <= 300; epoch++) {
            Map<String, INDArray> grads = sd.calculateGradients(empty, trainable);
            for (String name : trainable) {
                sd.getVariable(name).getArr().subi(grads.get(name).mul(lr));
            }
            if (epoch % 100 == 0) {
                double lossVal = sd.output(empty, "loss_" + tag)
                                   .get("loss_" + tag).getDouble(0);
                System.out.printf("    epoch %3d  loss=%.4f%n", epoch, lossVal);
            }
        }

        // Evaluate on the test set (unlabeled nodes).
        INDArray pred = sd.output(empty, "sm_" + tag).get("sm_" + tag).argMax(1);
        int correct = 0, total = 0;
        for (int i = 0; i < N; i++) {
            if (!labeledSet.contains(i)) {
                if (pred.getInt(i) == labels[i]) correct++;
                total++;
            }
        }
        System.out.printf("  [%s] test: %d/%d correct%n", tag, correct, total);
        return total > 0 ? (double) correct / total : 0.0;
    }

    // =========================================================================
    // (f) Correlation matrix as alternative construction
    // =========================================================================

    /**
     * Build and display a feature-space correlation matrix.
     *
     * <p>{@code correlationMatrix(data)} treats the columns of {@code data} as
     * random variables and computes their Pearson correlation — ideal for
     * constructing a <em>variable graph</em> where nodes are features and edges
     * represent strong correlation.  This is orthogonal to the sample-based kNN
     * graph above and useful in e.g. biology (gene co-expression networks) or
     * finance (stock correlation networks).
     *
     * <p>We print the correlation matrix at 1 decimal place and note that the
     * even/odd feature groups created by {@link #buildPointCloud} should cluster
     * together (within-group correlations should be positive, cross-group weak).
     */
    static void sectionCorrelationMatrix(INDArray features) {
        SameDiff sd = SameDiff.create();
        SDVariable feat = sd.constant("feat_corr", features);
        SDVariable corr = sd.graph().correlationMatrix("corr_mat", feat);

        INDArray corrMat = sd.output(Collections.emptyMap(), "corr_mat").get("corr_mat");

        System.out.printf("  Correlation matrix [%d x %d] (features as nodes):%n", F, F);
        System.out.print("       ");
        for (int f = 0; f < F; f++) System.out.printf("  f%d  ", f);
        System.out.println();
        for (int i = 0; i < F; i++) {
            System.out.printf("  f%d  ", i);
            for (int j = 0; j < F; j++) {
                double v = corrMat.getDouble(i, j);
                System.out.printf("%+.2f ", v);
            }
            System.out.println();
        }
        System.out.println("  Interpretation: even-indexed features (used by class 0) should");
        System.out.println("  correlate positively with each other; same for odd-indexed (class 1).");
        System.out.println("  Thresholding |corr| > 0.3 with sd.sparse().denseToCsr() would give");
        System.out.println("  a feature-correlation graph for GCN-style variable embeddings.");
        System.out.println();
    }

    // =========================================================================
    // Utility: identity CSR (self-loops only — no neighbourhood smoothing)
    // =========================================================================

    /**
     * Build a CSR adjacency equal to the identity matrix.
     *
     * <p>Passing this to {@code gcnConv} in place of a real adjacency effectively
     * disables all neighbourhood aggregation: each node's "smoothed" representation
     * is just its own feature vector projected through the weight matrix.  This is
     * the no-graph baseline for section (e).
     */
    static GnnExampleGraphs.Csr identityCsr(int n) {
        // One self-loop per node: values = 1, colIdx[i] = i, rowPtr[i] = i.
        double[] values = new double[n];
        int[]    colIdx = new int[n];
        int[]    rowPtr = new int[n + 1];
        for (int i = 0; i < n; i++) {
            values[i] = 1.0;
            colIdx[i] = i;
            rowPtr[i] = i;
        }
        rowPtr[n] = n;
        return new GnnExampleGraphs.Csr(n, rowPtr, colIdx, values);
    }
}
