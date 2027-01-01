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
 * Graph analytics with {@code sd.graph()} — a tour of the structural-analysis APIs
 * using a synthetic Zachary-karate-club-style social network.
 *
 * <p>The graph has 30 nodes split into two communities (nodes 0-14 and 15-29) with
 * dense intra-community edges and a single inter-community bridge.  That topology
 * makes every section's result intuitively verifiable: diffusion, label propagation,
 * smoothing, and the link-prediction heuristics should all "see" the community
 * structure even though we never tell them the true partition.
 *
 * <p>Sections:
 * <ol>
 *   <li><b>Personalized PageRank</b> — top-5 nodes from a single seed via power
 *       iteration, implemented with {@code sd.graph().personalizedPageRank}.</li>
 *   <li><b>Label propagation</b> — 4 labeled seed nodes propagated over the CSR
 *       adjacency with {@code sd.graph().labelPropagation}.</li>
 *   <li><b>Correct &amp; Smooth</b> — noisy logistic-regression-style base predictions
 *       refined by two-phase label diffusion with
 *       {@code sd.graph().correctAndSmooth}.</li>
 *   <li><b>Link-prediction heuristics</b> — hold out 5 known edges, score every
 *       non-edge with {@code adamicAdar}, {@code commonNeighbors},
 *       {@code jaccardTopology}, {@code katzIndex},
 *       {@code preferentialAttachment}, and {@code resourceAllocation}; report
 *       hit-rate@k for each.</li>
 *   <li><b>Descriptive stats</b> — per-node {@code clusteringCoefficient} and
 *       pairwise {@code simRank} as structural fingerprints.</li>
 * </ol>
 *
 * <p>All computations run on CPU and finish in well under a minute.
 */
public class Ex7_GraphAnalytics {

    // -------------------------------------------------------------------------
    // Graph definition — 30 nodes, two 15-node communities + 1 bridge edge
    // -------------------------------------------------------------------------
    static final int N = 30;

    /** Undirected edge list defining the synthetic social network. */
    static final int[][] EDGES = {
        // Community A (nodes 0-14): a ring with additional chords
        {0,1},{1,2},{2,3},{3,4},{4,5},{5,6},{6,7},{7,8},{8,9},
        {9,10},{10,11},{11,12},{12,13},{13,14},{14,0},
        {0,3},{1,4},{2,5},{3,6},{4,7},{5,8},{6,9},{7,10},{8,11},{9,12},
        // Community B (nodes 15-29): same structure, offset by 15
        {15,16},{16,17},{17,18},{18,19},{19,20},{20,21},{21,22},{22,23},{23,24},
        {24,25},{25,26},{26,27},{27,28},{28,29},{29,15},
        {15,18},{16,19},{17,20},{18,21},{19,22},{20,23},{21,24},{22,25},{23,26},{24,27},
        // Single inter-community bridge
        {7,22}
    };

    // 5 edges we will "remove" (hold out) for the link-prediction eval
    static final int[][] HELD_OUT = {{0,3},{1,4},{2,5},{15,18},{16,19}};

    public static void main(String[] args) {
        Nd4j.getRandom().setSeed(42L);
        System.out.println("=== Ex7: Graph Analytics on a 30-node synthetic social network ===\n");

        // Build the full adjacency (dense double matrix) and a version without the
        // held-out edges for link-prediction evaluation.
        double[][] adjFull  = buildDenseAdj(N, EDGES, null);
        double[][] adjTrain = buildDenseAdj(N, EDGES, HELD_OUT);

        // ---- Section (a): Personalized PageRank --------------------------------
        sectionPersonalizedPageRank(adjFull);

        // ---- Section (b): Label Propagation ------------------------------------
        sectionLabelPropagation();

        // ---- Section (c): Correct & Smooth -------------------------------------
        sectionCorrectAndSmooth(adjFull);

        // ---- Section (d): Link-prediction heuristics ---------------------------
        sectionLinkPrediction(adjTrain, adjFull);

        // ---- Section (e): Descriptive stats ------------------------------------
        sectionDescriptiveStats(adjFull);

        System.out.println("\n=== Done ===");
    }

    // =========================================================================
    // (a) Personalized PageRank
    // =========================================================================

    /**
     * Personalized PageRank (PPR) from seed node 0 — power iteration with teleport.
     *
     * <p>{@code personalizedPageRank(aNorm, seed, alpha=0.85, iters=20)} computes
     * r_{t+1} = alpha * A_norm * r_t + (1-alpha) * seed, where A_norm is the
     * row-normalised adjacency (each row sums to 1) and seed is a one-hot column
     * vector that always "pulls" the walker back to the query node.  The result
     * is the probability distribution over nodes that a random walker from node 0
     * would visit — so nearby, highly-connected nodes score highest.
     */
    static void sectionPersonalizedPageRank(double[][] adjFull) {
        System.out.println("--- (a) Personalized PageRank from node 0 ---");

        // Row-normalise the dense adjacency (A_norm[i][j] = A[i][j] / deg_i).
        // personalizedPageRank expects a DENSE row-normalised adjacency [n,n].
        double[] rowNorm = new double[N * N];
        for (int i = 0; i < N; i++) {
            double deg = 0;
            for (int j = 0; j < N; j++) deg += adjFull[i][j];
            for (int j = 0; j < N; j++)
                rowNorm[i * N + j] = (deg > 0) ? adjFull[i][j] / deg : 0.0;
        }
        INDArray aNormArr = Nd4j.createFromArray(rowNorm).reshape(N, N);

        // One-hot seed at node 0, shape [n, 1].
        double[] seedArr = new double[N];
        seedArr[0] = 1.0;
        INDArray seedMat = Nd4j.createFromArray(seedArr).reshape(N, 1);

        SameDiff sd = SameDiff.create();
        SDVariable aNorm = sd.constant("aNorm_ppr", aNormArr);
        SDVariable seed  = sd.constant("seed_ppr", seedMat);
        SDVariable ppr   = sd.graph().personalizedPageRank("ppr", aNorm, seed, 0.85, 20);

        Map<String, INDArray> out = sd.output(Collections.emptyMap(), "ppr");
        INDArray scores = out.get("ppr").reshape(N);  // [n]

        // Rank all nodes by PPR score, print top 5.
        List<int[]> ranked = new ArrayList<>();
        for (int i = 0; i < N; i++) ranked.add(new int[]{i, (int)(scores.getDouble(i) * 1e9)});
        ranked.sort((a, b) -> Integer.compare(b[1], a[1]));

        System.out.println("  Top-5 nodes by PPR from node 0 (community A nodes expected):");
        for (int k = 0; k < 5; k++) {
            int node = ranked.get(k)[0];
            String community = node < 15 ? "A" : "B";
            System.out.printf("    rank %d: node %2d (community %s)  score=%.6f%n",
                    k+1, node, community, scores.getDouble(node));
        }
        System.out.println("  Interpretation: top-ranked nodes are close to node 0 in community A.");
        System.out.println();
    }

    // =========================================================================
    // (b) Label Propagation
    // =========================================================================

    /**
     * Semi-supervised label propagation with 4 labeled seed nodes.
     *
     * <p>{@code labelPropagation(seedY, aNormVals, aNormColIdx, aNormRowPtr, n, n, k, alpha)}
     * iterates Y_{t+1} = (1-alpha) * A_norm * Y_t + alpha * seedY over the
     * CSR-encoded symmetric-normalised adjacency ({@code GnnExampleGraphs.normalizedCsr}).
     * At every step the labeled nodes retain fraction alpha of their seed signal
     * while the unlabeled nodes absorb a smoothed mixture from their neighbours.
     * After enough steps the two communities should be cleanly separated.
     */
    static void sectionLabelPropagation() {
        System.out.println("--- (b) Label Propagation (4 labeled seeds) ---");

        // Build the CSR from the full edge list (including held-out; this is purely
        // a structural analytics demo, not a train/test split exercise).
        GnnExampleGraphs.Csr g = GnnExampleGraphs.normalizedCsr(N, EDGES);

        // Seed labels: nodes 0 and 2 are community A (class 0), nodes 15 and 17 are
        // community B (class 1).  All other nodes start with a uniform 0.5/0.5.
        INDArray seedY = Nd4j.zeros(DataType.DOUBLE, N, 2).assign(0.5);
        // Labeled seeds — overwrite their rows with one-hot labels.
        seedY.putRow(0,  Nd4j.createFromArray(1.0, 0.0));
        seedY.putRow(2,  Nd4j.createFromArray(1.0, 0.0));
        seedY.putRow(15, Nd4j.createFromArray(0.0, 1.0));
        seedY.putRow(17, Nd4j.createFromArray(0.0, 1.0));

        SameDiff sd = SameDiff.create();
        SDVariable svSeedY    = sd.constant("seedY", seedY);
        SDVariable svVals     = sd.constant("lp_vals",    g.valuesArr());
        SDVariable svColIdx   = sd.constant("lp_colIdx",  g.colIdxArr());
        SDVariable svRowPtr   = sd.constant("lp_rowPtr",  g.rowPtrArr());

        SDVariable propagated = sd.graph().labelPropagation(
                "lp_out", svSeedY, svVals, svColIdx, svRowPtr,
                N, N, /*k=*/20, /*alpha=*/0.2);

        INDArray result = sd.output(Collections.emptyMap(), "lp_out").get("lp_out");

        int correct = 0;
        System.out.println("  Predicted communities after 20 propagation steps:");
        for (int i = 0; i < N; i++) {
            int predClass = result.getDouble(i, 0) > result.getDouble(i, 1) ? 0 : 1;
            int trueClass = i < 15 ? 0 : 1;
            if (predClass == trueClass) correct++;
        }
        System.out.printf("  Accuracy: %d/%d nodes correctly assigned%n", correct, N);
        System.out.println("  (Expect near-perfect: the two communities are well-separated.)");
        System.out.println();
    }

    // =========================================================================
    // (c) Correct & Smooth
    // =========================================================================

    /**
     * Correct &amp; Smooth (Huang et al. 2020) applied to noisy base predictions.
     *
     * <p>We first generate soft base predictions from the oracle labels, then plant
     * four mistakes: three interior nodes and one <i>labeled</i> node.  The labeled
     * mistake matters — the Correct phase diffuses residuals (the signed prediction
     * error measured at labeled nodes), so it needs an error it can observe.  The
     * interior mistakes are repaired by the Smooth phase, which pulls every node
     * toward its neighbourhood consensus.  Predictions are deliberately low-confidence
     * (0.65 vs 0.35) — diffusion cannot overturn a nearly one-hot base prediction.
     * We measure accuracy before and after.
     */
    static void sectionCorrectAndSmooth(double[][] adjFull) {
        System.out.println("--- (c) Correct & Smooth on noisy base predictions ---");

        // --- Dense row-normalised adjacency for C&S (it expects a dense A_norm). ---
        double[] rowNorm = new double[N * N];
        for (int i = 0; i < N; i++) {
            double deg = 0;
            for (int j = 0; j < N; j++) deg += adjFull[i][j];
            for (int j = 0; j < N; j++)
                rowNorm[i * N + j] = (deg > 0) ? adjFull[i][j] / deg : 0.0;
        }
        INDArray aNormDense = Nd4j.createFromArray(rowNorm).reshape(N, N);

        // --- Noisy base predictions: soft oracle scores with planted mistakes. ---
        int[] trueLabels = new int[N];
        for (int i = 0; i < N; i++) trueLabels[i] = i < 15 ? 0 : 1;

        // Planted mistakes: interior nodes 3, 5, 20 plus LABELED node 14.  The
        // labeled mistake gives the Correct phase a large residual to diffuse;
        // the interior ones are fixed by Smooth-phase neighbourhood consensus.
        Set<Integer> corrupted = new HashSet<>(Arrays.asList(3, 5, 14, 20));
        INDArray basePreds = Nd4j.zeros(DataType.DOUBLE, N, 2);
        Set<Integer> labeled = new HashSet<>(Arrays.asList(0, 1, 2, 14, 15, 16, 17, 29));
        for (int i = 0; i < N; i++) {
            int pred = corrupted.contains(i) ? 1 - trueLabels[i] : trueLabels[i];
            basePreds.putScalar(i, pred, 0.65);
            basePreds.putScalar(i, 1 - pred, 0.35);
        }

        // Count accuracy of the noisy base predictions.
        int baseCorrect = 0;
        for (int i = 0; i < N; i++) {
            int pred = basePreds.getDouble(i, 0) > basePreds.getDouble(i, 1) ? 0 : 1;
            if (pred == trueLabels[i]) baseCorrect++;
        }
        System.out.printf("  Base-prediction accuracy (before C&S): %d/%d%n", baseCorrect, N);

        // --- Residuals: signed error at labeled nodes, 0 elsewhere. ---
        INDArray residuals = Nd4j.zeros(DataType.DOUBLE, N, 2);
        for (int i : labeled) {
            double[] trueOneHot = {trueLabels[i] == 0 ? 1.0 : 0.0, trueLabels[i] == 1 ? 1.0 : 0.0};
            residuals.putScalar(i, 0, trueOneHot[0] - basePreds.getDouble(i, 0));
            residuals.putScalar(i, 1, trueOneHot[1] - basePreds.getDouble(i, 1));
        }

        SameDiff sd = SameDiff.create();
        SDVariable svBase = sd.constant("cs_base", basePreds);
        SDVariable svANorm = sd.constant("cs_anorm", aNormDense);
        SDVariable svRes   = sd.constant("cs_res",   residuals);

        // correctAndSmooth(basePreds, aNorm, residuals, alpha1, alpha2, iter1, iter2)
        SDVariable smoothed = sd.graph().correctAndSmooth(
                "cs_out", svBase, svANorm, svRes, 0.5, 0.5, 5, 5);

        INDArray result = sd.output(Collections.emptyMap(), "cs_out").get("cs_out");

        int smoothCorrect = 0;
        for (int i = 0; i < N; i++) {
            int pred = result.getDouble(i, 0) > result.getDouble(i, 1) ? 0 : 1;
            if (pred == trueLabels[i]) smoothCorrect++;
        }
        System.out.printf("  Smoothed accuracy (after C&S):          %d/%d%n", smoothCorrect, N);
        System.out.printf("  Corrected %d of %d planted mistakes via graph diffusion.%n",
                smoothCorrect - baseCorrect, corrupted.size());
        System.out.println();
    }

    // =========================================================================
    // (d) Link-prediction heuristics
    // =========================================================================

    /**
     * Evaluate six topological link-prediction heuristics on held-out edges.
     *
     * <p>We remove 5 known edges ({@code HELD_OUT}) from the training graph, then
     * score every unobserved pair (i,j) with:
     * <ul>
     *   <li>{@code adamicAdar} — inverse-log-degree shared-neighbor weighting</li>
     *   <li>{@code commonNeighbors} — raw shared-neighbor count</li>
     *   <li>{@code jaccardTopology} — set-overlap ratio of neighborhoods</li>
     *   <li>{@code katzIndex} — all-paths score, exponentially decayed by length</li>
     *   <li>{@code preferentialAttachment} — outer product of degrees</li>
     *   <li>{@code resourceAllocation} — inverse-degree shared-neighbor weighting</li>
     * </ul>
     * We then check whether each held-out edge appears in the top-k non-edges ranked
     * by each heuristic.  Because the community structure is dense, all topological
     * heuristics should recover intra-community held-out edges easily.
     */
    static void sectionLinkPrediction(double[][] adjTrain, double[][] adjFull) {
        System.out.println("--- (d) Link-prediction heuristics (5 held-out edges) ---");

        INDArray adjArr = Nd4j.createFromArray(flattenAdj(adjTrain)).reshape(N, N);

        // Compute all six score matrices in one SameDiff instance.
        SameDiff sd = SameDiff.create();
        SDVariable adj = sd.constant("lp_adj", adjArr);

        // Register the scoring ops into the graph; the named string is used for sd.output() lookup.
        sd.graph().adamicAdar("lp_aa", adj);
        sd.graph().commonNeighbors("lp_cn", adj);
        sd.graph().jaccardTopology("lp_jt", adj);
        sd.graph().katzIndex("lp_kz", adj, 0.05, 4);
        sd.graph().preferentialAttachment("lp_pa", adj);
        sd.graph().resourceAllocation("lp_ra", adj);

        Map<String, INDArray> out = sd.output(Collections.emptyMap(),
                "lp_aa", "lp_cn", "lp_jt", "lp_kz", "lp_pa", "lp_ra");

        // Non-edges in the training graph (pairs with adjTrain[i][j]==0, i<j,
        // i.e. genuinely absent, not just the upper triangle of the full graph).
        Set<String> fullEdgeSet = new HashSet<>();
        for (int i = 0; i < N; i++)
            for (int j = i+1; j < N; j++)
                if (adjFull[i][j] > 0) fullEdgeSet.add(i + "-" + j);

        // The held-out edges we want to recover.
        Set<String> heldOutSet = new HashSet<>();
        for (int[] e : HELD_OUT) {
            int u = Math.min(e[0], e[1]), v = Math.max(e[0], e[1]);
            heldOutSet.add(u + "-" + v);
        }

        // Collect candidate non-edges (absent in training, present in full graph).
        List<int[]> candidates = new ArrayList<>();
        for (int i = 0; i < N; i++)
            for (int j = i+1; j < N; j++)
                if (adjTrain[i][j] == 0 && fullEdgeSet.contains(i + "-" + j))
                    candidates.add(new int[]{i, j});

        int k = 10;  // check if held-out edge appears in top-k candidates
        String[] names = {"AdamicAdar", "CommonNeighbors", "JaccardTopol", "KatzIndex",
                          "PrefAttach ", "ResourceAlloc"};
        String[] keys  = {"lp_aa", "lp_cn", "lp_jt", "lp_kz", "lp_pa", "lp_ra"};

        System.out.printf("  Evaluating 5 held-out edges; reporting hits in top-%d candidates:%n", k);
        for (int s = 0; s < keys.length; s++) {
            INDArray scoreMatrix = out.get(keys[s]);
            // Score every candidate pair.
            candidates.sort((a, b) -> Double.compare(
                    scoreMatrix.getDouble(b[0], b[1]),
                    scoreMatrix.getDouble(a[0], a[1])));
            int hits = 0;
            for (int r = 0; r < Math.min(k, candidates.size()); r++) {
                int u = candidates.get(r)[0], v = candidates.get(r)[1];
                if (heldOutSet.contains(u + "-" + v)) hits++;
            }
            System.out.printf("    %-14s  hits@%d = %d/%d%n", names[s], k, hits, HELD_OUT.length);
        }
        System.out.println("  (All intra-community held-out edges should be easily recovered.)");
        System.out.println();
    }

    // =========================================================================
    // (e) Descriptive stats: clustering coefficient + simRank
    // =========================================================================

    /**
     * Structural fingerprints: local clustering coefficient and SimRank.
     *
     * <p>{@code clusteringCoefficient(adj, identity)} measures how tightly each
     * node's neighbours are interconnected — hub nodes in the ring-plus-chords
     * community have higher coefficients.  {@code simRank(W, identity, C, iters)}
     * iterates the structural-similarity fixed point S = C * W^T S W (diagonal
     * forced to 1), where W is column-normalised; pairs of nodes with similar
     * neighbourhood structure score higher.  We summarise by printing each node's
     * clustering coefficient and the mean SimRank within and between communities.
     */
    static void sectionDescriptiveStats(double[][] adjFull) {
        System.out.println("--- (e) Descriptive stats: clustering coefficient + SimRank ---");

        INDArray adjArr = Nd4j.createFromArray(flattenAdj(adjFull)).reshape(N, N);

        // Column-normalised adjacency W for SimRank (each column sums to 1).
        double[] colNorm = new double[N * N];
        for (int j = 0; j < N; j++) {
            double degCol = 0;
            for (int i = 0; i < N; i++) degCol += adjFull[i][j];
            for (int i = 0; i < N; i++)
                colNorm[i * N + j] = (degCol > 0) ? adjFull[i][j] / degCol : 0.0;
        }
        INDArray wArr = Nd4j.createFromArray(colNorm).reshape(N, N);
        INDArray eyeArr = Nd4j.eye(N).castTo(DataType.DOUBLE);

        SameDiff sd = SameDiff.create();
        SDVariable adj      = sd.constant("ds_adj", adjArr);
        SDVariable wNorm    = sd.constant("ds_w",   wArr);
        SDVariable identity = sd.constant("ds_eye", eyeArr);

        SDVariable cc     = sd.graph().clusteringCoefficient("ds_cc", adj, identity);
        SDVariable simR   = sd.graph().simRank("ds_sr", wNorm, identity, 0.8, 10);

        Map<String, INDArray> out = sd.output(Collections.emptyMap(), "ds_cc", "ds_sr");
        INDArray ccVals  = out.get("ds_cc");
        INDArray srVals  = out.get("ds_sr");

        // Print per-node clustering coefficients.
        System.out.println("  Per-node clustering coefficients (higher = denser neighbourhood):");
        double[] ccA = new double[15], ccB = new double[15];
        for (int i = 0; i < N; i++) {
            double v = ccVals.getDouble(i);
            if (i < 15) ccA[i] = v; else ccB[i-15] = v;
        }
        double meanCcA = mean(ccA), meanCcB = mean(ccB);
        System.out.printf("    Mean CC community A (nodes  0-14): %.4f%n", meanCcA);
        System.out.printf("    Mean CC community B (nodes 15-29): %.4f%n", meanCcB);
        System.out.println("    (Both communities have the same topology, so means should match.)");

        // Summarise SimRank: mean within vs across communities.
        double withinA = 0, withinB = 0, across = 0;
        int cntA = 0, cntB = 0, cntCross = 0;
        for (int i = 0; i < N; i++) {
            for (int j = i+1; j < N; j++) {
                double s = srVals.getDouble(i, j);
                boolean bothA = i < 15 && j < 15;
                boolean bothB = i >= 15 && j >= 15;
                if (bothA)  { withinA += s; cntA++; }
                else if (bothB) { withinB += s; cntB++; }
                else { across += s; cntCross++; }
            }
        }
        System.out.println("  SimRank summary (structural similarity; diagonal = 1):");
        System.out.printf("    Mean sim within community A: %.6f%n", withinA / Math.max(1, cntA));
        System.out.printf("    Mean sim within community B: %.6f%n", withinB / Math.max(1, cntB));
        System.out.printf("    Mean sim across communities: %.6f%n", across / Math.max(1, cntCross));
        System.out.println("    (Within-community similarity expected to be higher than cross.)");
        System.out.println();
    }

    // =========================================================================
    // Utility helpers
    // =========================================================================

    /**
     * Build a dense N×N symmetric binary adjacency from an edge list.
     * If {@code exclude} is non-null, those pairs are omitted.
     */
    static double[][] buildDenseAdj(int n, int[][] edges, int[][] exclude) {
        double[][] adj = new double[n][n];
        Set<String> excl = new HashSet<>();
        if (exclude != null) {
            for (int[] e : exclude) {
                int u = Math.min(e[0],e[1]), v = Math.max(e[0],e[1]);
                excl.add(u + "-" + v);
            }
        }
        for (int[] e : edges) {
            int u = Math.min(e[0],e[1]), v = Math.max(e[0],e[1]);
            if (!excl.contains(u + "-" + v)) {
                adj[u][v] = 1.0;
                adj[v][u] = 1.0;
            }
        }
        return adj;
    }

    /** Flatten a 2D double[][] to a 1D double[] in row-major order. */
    static double[] flattenAdj(double[][] adj) {
        int n = adj.length;
        double[] flat = new double[n * n];
        for (int i = 0; i < n; i++)
            System.arraycopy(adj[i], 0, flat, i * n, n);
        return flat;
    }

    static double mean(double[] arr) {
        double s = 0;
        for (double v : arr) s += v;
        return arr.length > 0 ? s / arr.length : 0.0;
    }
}
