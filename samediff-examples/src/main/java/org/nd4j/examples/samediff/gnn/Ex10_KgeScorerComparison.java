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
import org.nd4j.linalg.api.ops.impl.graph.KgeEvaluation;
import org.nd4j.linalg.api.ops.impl.graph.KgeTripleSampler;
import org.nd4j.linalg.factory.Nd4j;

import java.util.HashMap;
import java.util.Map;
import java.util.Set;

/**
 * Side-by-side comparison of four knowledge-graph embedding (KGE) scorers on a synthetic
 * knowledge graph with planted structure.  All scorers use the same training loop:
 * {@link KgeTripleSampler} negative sampling + {@code sd.graph().marginRankingLoss} +
 * manual SGD, then {@link KgeEvaluation} MRR / Hits&#64;1 / Hits&#64;10 ranking.
 *
 * <h2>Scorers compared</h2>
 * <ol>
 *   <li><b>TransE</b> — translational geometry: relation {@code r} is a translation vector;
 *       the ideal triple satisfies {@code h + r ≈ t}.  Works well for 1-to-1 relations.
 *       Score = {@code −||h + r − t||}.
 *       Signature: {@code sd.graph().transE(head, relation, tail)} — all {@code [batch, de]}.</li>
 *
 *   <li><b>RotatE</b> — each relation is a per-dimension rotation in the complex plane;
 *       entity embeddings are split into real and imaginary halves.
 *       Score = {@code −||h ∘ r − t||} where {@code r = (cos(phase), sin(phase))}.
 *       Requires three inputs for phases and four for entities (re/im split).
 *       Signature: {@code sd.graph().rotatE(hRe, hIm, relPhase, tRe, tIm)}.</li>
 *
 *   <li><b>ComplEx</b> — complex bilinear factorisation; entity embeddings are again
 *       split re/im; captures anti-symmetric and asymmetric relations.
 *       Score = {@code Re(Σ_d h_d · r_d · conj(t_d))}.
 *       Signature: {@code sd.graph().complEx(hRe, hIm, rRe, rIm, tRe, tIm)}.</li>
 *
 *   <li><b>TuckER</b> — core-tensor (Tucker) factorisation; the score is a three-mode
 *       product {@code W ×1 h ×2 r ×3 t} where {@code W} is a trainable
 *       {@code [de, dr, de]} core tensor.  Highly expressive but has more parameters.
 *       Signature: {@code sd.graph().tuckER(head, relation, tail, coreW, de, dr)}.</li>
 * </ol>
 *
 * <h2>Re/Im embedding split convention</h2>
 * <p>RotatE and ComplEx require separate real and imaginary embedding halves.  We allocate
 * a single entity table of size {@code [numEntities, 2 * DIM_HALF]} and split it:
 * {@code eRe = entityEmb.get(NDArrayIndex.all(), NDArrayIndex.interval(0, DIM_HALF))} and
 * {@code eIm = entityEmb.get(NDArrayIndex.all(), NDArrayIndex.interval(DIM_HALF, 2*DIM_HALF))}.
 * Within the SameDiff graph this split is done at gather time:
 * {@code gatherRe = sd.gather(entityEmb, idx, 0)} then slice columns.
 * For brevity we use dedicated re/im variable tables ({@code entityRe}, {@code entityIm})
 * so each scorer's graph remains fully independent.
 *
 * <h2>TuckER core tensor shape</h2>
 * <p>The core tensor {@code coreW} has shape {@code [de, dr, de]} where {@code de} is the
 * entity embedding dimension and {@code dr} is the relation embedding dimension.  We use
 * the same value ({@code DE = DR = 8}) for simplicity; in practice {@code dr < de} is common.
 */
public class Ex10_KgeScorerComparison {

    // -----------------------------------------------------------------------
    // KG layout
    // -----------------------------------------------------------------------
    /** Number of entities — two groups of 6 connected by two bridging relation types. */
    static final int NUM_ENTITIES  = 12;
    /** Two relation types: 0 = "sameGroup", 1 = "bridgeTo". */
    static final int NUM_RELATIONS = 2;

    /**
     * Synthetic triples with planted structure:
     * <ul>
     *   <li>Relation 0 ("sameGroup"): forms two cliques {0-5} and {6-11}.</li>
     *   <li>Relation 1 ("bridgeTo"): pairs entity i with entity i+6 across groups.</li>
     * </ul>
     */
    static final int[][] TRIPLES = {
            // "sameGroup" within {0..5}
            {0, 0, 1}, {1, 0, 2}, {2, 0, 3}, {3, 0, 4}, {4, 0, 5}, {5, 0, 0},
            // "sameGroup" within {6..11}
            {6, 0, 7}, {7, 0, 8}, {8, 0, 9}, {9, 0, 10}, {10, 0, 11}, {11, 0, 6},
            // "bridgeTo" across groups (i <-> i+6)
            {0, 1, 6}, {1, 1, 7}, {2, 1, 8}, {3, 1, 9}, {4, 1, 10}, {5, 1, 11},
            {6, 1, 0}, {7, 1, 1}, {8, 1, 2}, {9, 1, 3}, {10, 1, 4}, {11, 1, 5}
    };

    // -----------------------------------------------------------------------
    // Embedding / training hyper-parameters
    // -----------------------------------------------------------------------
    /** Entity embedding dimension (and de for TuckER). */
    static final int    DE     = 8;
    /** Relation embedding dimension (dr for TuckER, dimension for phases in RotatE). */
    static final int    DR     = 8;
    /** Embedding half-size for re/im scorers (RotatE, ComplEx): full dim = 2 * DIM_HALF. */
    static final int    DIM_HALF = 4;   // full entity emb size = 8  (DIM_HALF * 2 = DE)
    static final int    EPOCHS    = 400;
    static final double LR        = 0.05;
    static final double MARGIN    = 1.0;
    static final int    NEG_PER_POS = 1;
    static final long   SEED      = 42L;

    // -----------------------------------------------------------------------
    // Entry point
    // -----------------------------------------------------------------------

    public static void main(String[] args) {
        Nd4j.getRandom().setSeed(SEED);

        Set<Long> known = KgeTripleSampler.knownSet(TRIPLES, NUM_ENTITIES, NUM_RELATIONS);

        System.out.printf("Knowledge-graph: %d entities, %d relations, %d triples%n",
                NUM_ENTITIES, NUM_RELATIONS, TRIPLES.length);
        System.out.println("Training 4 KGE scorers for " + EPOCHS + " epochs each...\n");

        // Run each scorer independently; collect final Metrics for comparison.
        KgeEvaluation.Metrics mTransE  = trainAndEval("TransE",  known, buildTransE(),  "transE");
        KgeEvaluation.Metrics mRotatE  = trainAndEval("RotatE",  known, buildRotatE(),  "rotatE");
        KgeEvaluation.Metrics mComplEx = trainAndEval("ComplEx", known, buildComplEx(), "complEx");
        KgeEvaluation.Metrics mTuckER  = trainAndEval("TuckER",  known, buildTuckER(),  "tuckER");

        // ----------------------------------------------------------------
        // Comparison table
        // ----------------------------------------------------------------
        System.out.println();
        System.out.println("=================================================================");
        System.out.println(" Scorer    MRR       Hits@1    Hits@10   Geometry");
        System.out.println("-----------------------------------------------------------------");
        printRow("TransE",  mTransE,  "translation           h + r ≈ t");
        printRow("RotatE",  mRotatE,  "rotation in C         h ∘ r = t");
        printRow("ComplEx", mComplEx, "complex bilinear      Re(h·r·t̄)");
        printRow("TuckER",  mTuckER,  "core-tensor W×1h×2r×3t");
        System.out.println("=================================================================");
    }

    static void printRow(String name, KgeEvaluation.Metrics m, String geometry) {
        System.out.printf(" %-9s %-9.4f %-9.4f %-9.4f %s%n",
                name, m.mrr, m.hitsAtK[0], m.hitsAtK[1], geometry);
    }

    // -----------------------------------------------------------------------
    // Generic train-and-eval loop
    // -----------------------------------------------------------------------

    /**
     * Trains a scorer described by {@link ScorerModel} for {@link #EPOCHS} epochs using
     * {@link KgeTripleSampler} negatives and {@code sd.graph().marginRankingLoss},
     * then evaluates with {@link KgeEvaluation#evaluate} and returns the {@link KgeEvaluation.Metrics}.
     */
    static KgeEvaluation.Metrics trainAndEval(String label, Set<Long> known,
                                              ScorerModel model, String scorerTag) {
        System.out.println("--- " + label + " ---");

        INDArray posH = Nd4j.createFromArray(KgeTripleSampler.column(TRIPLES, 0));
        INDArray posR = Nd4j.createFromArray(KgeTripleSampler.column(TRIPLES, 1));
        INDArray posT = Nd4j.createFromArray(KgeTripleSampler.column(TRIPLES, 2));

        for (int epoch = 0; epoch <= EPOCHS; epoch++) {
            int[][] negs = KgeTripleSampler.corrupt(TRIPLES, NUM_ENTITIES, NUM_RELATIONS,
                    NEG_PER_POS, known, SEED + epoch);

            Map<String, INDArray> feed = new HashMap<>();
            feed.put("posH", posH);
            feed.put("posR", posR);
            feed.put("posT", posT);
            feed.put("negH", Nd4j.createFromArray(KgeTripleSampler.column(negs, 0)));
            feed.put("negT", Nd4j.createFromArray(KgeTripleSampler.column(negs, 2)));

            String[] trainable = model.trainableNames();
            Map<String, INDArray> grads = model.sd().calculateGradients(feed, trainable);
            for (String name : trainable) {
                model.sd().getVariable(name).getArr().subi(grads.get(name).mul(LR));
            }

            if (epoch % 100 == 0) {
                double l = model.sd().output(feed, "loss").get("loss").getDouble(0);
                System.out.printf("  epoch %3d   margin loss = %.4f%n", epoch, l);
            }
        }

        // ---- Tail-ranking evaluation -----------------------------------
        double[][] scores = model.scoreAllTails(TRIPLES, NUM_ENTITIES);
        int[] trueTails   = KgeTripleSampler.column(TRIPLES, 2);
        KgeEvaluation.Metrics m = KgeEvaluation.evaluate(scores, trueTails, new int[]{1, 10});
        System.out.printf("  %s -> %s%n%n", label, m);
        return m;
    }

    // -----------------------------------------------------------------------
    // Model builders — one ScorerModel per scorer
    // -----------------------------------------------------------------------

    // --- TransE ------------------------------------------------------------

    /**
     * Builds a TransE scorer model.
     *
     * <p>TransE represents each relation as a <em>translation vector</em> in entity space.
     * Embeddings: {@code entityEmb [numEntities, DE]}, {@code relEmb [numRelations, DE]}.
     * Score = {@code −||h + r − t||₂} (higher = more plausible).
     */
    static ScorerModel buildTransE() {
        SameDiff sd = SameDiff.create();
        SDVariable entityEmb = sd.var("eEmb_te", randomEmb(NUM_ENTITIES, DE));
        SDVariable relEmb    = sd.var("rEmb_te", randomEmb(NUM_RELATIONS, DR));

        SDVariable hIdx = sd.placeHolder("posH", DataType.INT32, -1);
        SDVariable rIdx = sd.placeHolder("posR", DataType.INT32, -1);
        SDVariable tIdx = sd.placeHolder("posT", DataType.INT32, -1);
        SDVariable nhIdx = sd.placeHolder("negH", DataType.INT32, -1);
        SDVariable ntIdx = sd.placeHolder("negT", DataType.INT32, -1);

        SDVariable posScore = sd.graph().transE(
                sd.gather(entityEmb, hIdx,  0),
                sd.gather(relEmb,    rIdx,  0),
                sd.gather(entityEmb, tIdx,  0));
        SDVariable negScore = sd.graph().transE(
                sd.gather(entityEmb, nhIdx, 0),
                sd.gather(relEmb,    rIdx,  0),
                sd.gather(entityEmb, ntIdx, 0));
        SDVariable loss = sd.graph().marginRankingLoss("loss", posScore, negScore, MARGIN);
        sd.setLossVariables(loss);

        return new ScorerModel(sd, new String[]{"eEmb_te", "rEmb_te"}) {
            @Override
            public double[][] scoreAllTails(int[][] triples, int numEntities) {
                INDArray E  = sd.getVariable("eEmb_te").getArr();
                INDArray Rl = sd.getVariable("rEmb_te").getArr();
                double[][] out = new double[triples.length][numEntities];
                for (int i = 0; i < triples.length; i++) {
                    INDArray hr = E.getRow(triples[i][0]).add(Rl.getRow(triples[i][1]));
                    for (int e = 0; e < numEntities; e++) {
                        // score = -||h + r - t||
                        double norm = hr.sub(E.getRow(e)).norm2Number().doubleValue();
                        out[i][e] = -norm;
                    }
                }
                return out;
            }
        };
    }

    // --- RotatE ------------------------------------------------------------

    /**
     * Builds a RotatE scorer model.
     *
     * <p>RotatE models each relation as a rotation in the complex plane.  Entity embeddings
     * are split into real and imaginary halves of size {@link #DIM_HALF} each.
     * Separate variables {@code eRe [numEntities, DIM_HALF]} and
     * {@code eIm [numEntities, DIM_HALF]} hold the two halves; relation parameters are
     * {@code relPhase [numRelations, DIM_HALF]} (the rotation angle per complex dimension).
     *
     * <p>Score = {@code −||h ∘ r − t||} where the complex product is
     * {@code hRe·cos(phase) − hIm·sin(phase)} (real part) and
     * {@code hRe·sin(phase) + hIm·cos(phase)} (imaginary part), compared element-wise
     * to {@code tRe, tIm}.
     */
    static ScorerModel buildRotatE() {
        SameDiff sd = SameDiff.create();
        // Real and imaginary entity embedding tables (half-width each).
        SDVariable eRe    = sd.var("eRe_ro", randomEmb(NUM_ENTITIES,  DIM_HALF));
        SDVariable eIm    = sd.var("eIm_ro", randomEmb(NUM_ENTITIES,  DIM_HALF));
        SDVariable relPh  = sd.var("rPh_ro", randomEmb(NUM_RELATIONS, DIM_HALF));

        SDVariable hIdx = sd.placeHolder("posH", DataType.INT32, -1);
        SDVariable rIdx = sd.placeHolder("posR", DataType.INT32, -1);
        SDVariable tIdx = sd.placeHolder("posT", DataType.INT32, -1);
        SDVariable nhIdx = sd.placeHolder("negH", DataType.INT32, -1);
        SDVariable ntIdx = sd.placeHolder("negT", DataType.INT32, -1);

        SDVariable posScore = sd.graph().rotatE(
                sd.gather(eRe,   hIdx,  0), sd.gather(eIm,  hIdx,  0),
                sd.gather(relPh, rIdx,  0),
                sd.gather(eRe,   tIdx,  0), sd.gather(eIm,  tIdx,  0));
        SDVariable negScore = sd.graph().rotatE(
                sd.gather(eRe,   nhIdx, 0), sd.gather(eIm,  nhIdx, 0),
                sd.gather(relPh, rIdx,  0),
                sd.gather(eRe,   ntIdx, 0), sd.gather(eIm,  ntIdx, 0));
        SDVariable loss = sd.graph().marginRankingLoss("loss", posScore, negScore, MARGIN);
        sd.setLossVariables(loss);

        return new ScorerModel(sd, new String[]{"eRe_ro", "eIm_ro", "rPh_ro"}) {
            @Override
            public double[][] scoreAllTails(int[][] triples, int numEntities) {
                INDArray eReArr = sd.getVariable("eRe_ro").getArr();
                INDArray eImArr = sd.getVariable("eIm_ro").getArr();
                INDArray rPhArr = sd.getVariable("rPh_ro").getArr();
                double[][] out = new double[triples.length][numEntities];
                for (int i = 0; i < triples.length; i++) {
                    INDArray hRe = eReArr.getRow(triples[i][0]);
                    INDArray hIm = eImArr.getRow(triples[i][0]);
                    INDArray ph  = rPhArr.getRow(triples[i][1]);
                    // r = (cos(phase), sin(phase))
                    INDArray cosP = Nd4j.math().cos(ph);
                    INDArray sinP = Nd4j.math().sin(ph);
                    // h ∘ r: complex multiplication
                    INDArray rotRe = hRe.mul(cosP).sub(hIm.mul(sinP));
                    INDArray rotIm = hRe.mul(sinP).add(hIm.mul(cosP));
                    for (int e = 0; e < numEntities; e++) {
                        INDArray tRe = eReArr.getRow(e);
                        INDArray tIm = eImArr.getRow(e);
                        double diffRe = rotRe.sub(tRe).norm2Number().doubleValue();
                        double diffIm = rotIm.sub(tIm).norm2Number().doubleValue();
                        out[i][e] = -(diffRe + diffIm);
                    }
                }
                return out;
            }
        };
    }

    // --- ComplEx -----------------------------------------------------------

    /**
     * Builds a ComplEx scorer model.
     *
     * <p>ComplEx uses complex-valued embeddings for both entities and relations.
     * The score is the real part of the tri-linear product:
     * {@code Re(Σ_d h_d · r_d · conj(t_d))}
     * which expands to {@code Σ_d (hRe·rRe·tRe + hIm·rIm·tRe + hRe·rIm·tIm − hIm·rRe·tIm)}.
     *
     * <p>Real/imaginary split: separate tables {@code eRe, eIm} for entities and
     * {@code rRe, rIm} for relations, all of size {@link #DIM_HALF}.  The full
     * embedding dimension is effectively {@code 2 * DIM_HALF = DE}.
     */
    static ScorerModel buildComplEx() {
        SameDiff sd = SameDiff.create();
        SDVariable eRe = sd.var("eRe_cx", randomEmb(NUM_ENTITIES,  DIM_HALF));
        SDVariable eIm = sd.var("eIm_cx", randomEmb(NUM_ENTITIES,  DIM_HALF));
        SDVariable rRe = sd.var("rRe_cx", randomEmb(NUM_RELATIONS, DIM_HALF));
        SDVariable rIm = sd.var("rIm_cx", randomEmb(NUM_RELATIONS, DIM_HALF));

        SDVariable hIdx = sd.placeHolder("posH", DataType.INT32, -1);
        SDVariable rIdx = sd.placeHolder("posR", DataType.INT32, -1);
        SDVariable tIdx = sd.placeHolder("posT", DataType.INT32, -1);
        SDVariable nhIdx = sd.placeHolder("negH", DataType.INT32, -1);
        SDVariable ntIdx = sd.placeHolder("negT", DataType.INT32, -1);

        SDVariable posScore = sd.graph().complEx(
                sd.gather(eRe, hIdx,  0), sd.gather(eIm, hIdx,  0),
                sd.gather(rRe, rIdx,  0), sd.gather(rIm, rIdx,  0),
                sd.gather(eRe, tIdx,  0), sd.gather(eIm, tIdx,  0));
        SDVariable negScore = sd.graph().complEx(
                sd.gather(eRe, nhIdx, 0), sd.gather(eIm, nhIdx, 0),
                sd.gather(rRe, rIdx,  0), sd.gather(rIm, rIdx,  0),
                sd.gather(eRe, ntIdx, 0), sd.gather(eIm, ntIdx, 0));
        SDVariable loss = sd.graph().marginRankingLoss("loss", posScore, negScore, MARGIN);
        sd.setLossVariables(loss);

        return new ScorerModel(sd, new String[]{"eRe_cx", "eIm_cx", "rRe_cx", "rIm_cx"}) {
            @Override
            public double[][] scoreAllTails(int[][] triples, int numEntities) {
                INDArray eReArr = sd.getVariable("eRe_cx").getArr();
                INDArray eImArr = sd.getVariable("eIm_cx").getArr();
                INDArray rReArr = sd.getVariable("rRe_cx").getArr();
                INDArray rImArr = sd.getVariable("rIm_cx").getArr();
                double[][] out = new double[triples.length][numEntities];
                for (int i = 0; i < triples.length; i++) {
                    INDArray hRe = eReArr.getRow(triples[i][0]);
                    INDArray hIm = eImArr.getRow(triples[i][0]);
                    INDArray rRe2 = rReArr.getRow(triples[i][1]);
                    INDArray rIm2 = rImArr.getRow(triples[i][1]);
                    // Precompute h ⊙ r terms (complex product components).
                    INDArray hrRe = hRe.mul(rRe2).sub(hIm.mul(rIm2));  // Re(h·r)
                    INDArray hrIm = hRe.mul(rIm2).add(hIm.mul(rRe2));  // Im(h·r)
                    for (int e = 0; e < numEntities; e++) {
                        INDArray tRe = eReArr.getRow(e);
                        INDArray tIm = eImArr.getRow(e);
                        // Re(h·r·conj(t)) = hrRe·tRe + hrIm·tIm
                        double score = hrRe.mul(tRe).add(hrIm.mul(tIm))
                                .sumNumber().doubleValue();
                        out[i][e] = score;
                    }
                }
                return out;
            }
        };
    }

    // --- TuckER ------------------------------------------------------------

    /**
     * Builds a TuckER scorer model.
     *
     * <p>TuckER uses Tucker tensor decomposition: a shared core tensor
     * {@code W ∈ R^{de × dr × de}} and entity/relation embedding tables.
     * Score = {@code W ×₁ h ×₂ r ×₃ t} where {@code ×ₙ} denotes mode-n product.
     * This is equivalent to a bilinear form per relation slice, making it highly expressive.
     *
     * <p>Core tensor shape: {@code coreW [DE, DR, DE]} (entity dim × relation dim × entity dim).
     * With {@code DE = DR = 8} the core has 512 parameters — larger than simpler scorers but
     * manageable on a graph this size.
     */
    static ScorerModel buildTuckER() {
        SameDiff sd = SameDiff.create();
        SDVariable entityEmb = sd.var("eEmb_tu", randomEmb(NUM_ENTITIES,  DE));
        SDVariable relEmb    = sd.var("rEmb_tu", randomEmb(NUM_RELATIONS, DR));
        // Core tensor W [de, dr, de].
        SDVariable coreW = sd.var("coreW_tu",
                Nd4j.randn(DataType.DOUBLE, DE, DR, DE).muli(0.1));

        SDVariable hIdx = sd.placeHolder("posH", DataType.INT32, -1);
        SDVariable rIdx = sd.placeHolder("posR", DataType.INT32, -1);
        SDVariable tIdx = sd.placeHolder("posT", DataType.INT32, -1);
        SDVariable nhIdx = sd.placeHolder("negH", DataType.INT32, -1);
        SDVariable ntIdx = sd.placeHolder("negT", DataType.INT32, -1);

        SDVariable posScore = sd.graph().tuckER(
                sd.gather(entityEmb, hIdx,  0),
                sd.gather(relEmb,    rIdx,  0),
                sd.gather(entityEmb, tIdx,  0),
                coreW, DE, DR);
        SDVariable negScore = sd.graph().tuckER(
                sd.gather(entityEmb, nhIdx, 0),
                sd.gather(relEmb,    rIdx,  0),
                sd.gather(entityEmb, ntIdx, 0),
                coreW, DE, DR);
        SDVariable loss = sd.graph().marginRankingLoss("loss", posScore, negScore, MARGIN);
        sd.setLossVariables(loss);

        return new ScorerModel(sd, new String[]{"eEmb_tu", "rEmb_tu", "coreW_tu"}) {
            @Override
            public double[][] scoreAllTails(int[][] triples, int numEntities) {
                INDArray E  = sd.getVariable("eEmb_tu").getArr();  // [numEntities, DE]
                INDArray Rl = sd.getVariable("rEmb_tu").getArr();  // [numRelations, DR]
                INDArray W  = sd.getVariable("coreW_tu").getArr(); // [DE, DR, DE]
                double[][] out = new double[triples.length][numEntities];
                for (int i = 0; i < triples.length; i++) {
                    INDArray h  = E.getRow(triples[i][0]);   // [DE]
                    INDArray r  = Rl.getRow(triples[i][1]);  // [DR]
                    // W ×1 h: contract first mode of W with h -> [DR, DE]
                    // W is [DE, DR, DE]; reshape to [DE, DR*DE], multiply h [1,DE] -> [1, DR*DE]
                    INDArray W2d = W.reshape(DE, DR * DE);
                    INDArray wr  = h.reshape(1, DE).mmul(W2d).reshape(DR, DE); // [DR, DE]
                    // ×2 r: contract second mode with r -> [DE]
                    INDArray whr = r.reshape(1, DR).mmul(wr).reshape(DE);       // [DE]
                    for (int e = 0; e < numEntities; e++) {
                        // ×3 t: dot product with tail
                        out[i][e] = whr.mul(E.getRow(e)).sumNumber().doubleValue();
                    }
                }
                return out;
            }
        };
    }

    // -----------------------------------------------------------------------
    // Shared helpers
    // -----------------------------------------------------------------------

    static INDArray randomEmb(int rows, int cols) {
        return Nd4j.randn(DataType.DOUBLE, rows, cols).muli(0.3);
    }

    /**
     * A self-contained scorer: holds the {@link SameDiff} graph, the names of trainable
     * variables, and knows how to score all candidate tails for evaluation.
     */
    abstract static class ScorerModel {
        private final SameDiff sd;
        private final String[] trainableNames;

        ScorerModel(SameDiff sd, String[] trainableNames) {
            this.sd = sd;
            this.trainableNames = trainableNames;
        }

        SameDiff sd()               { return sd; }
        String[] trainableNames()   { return trainableNames; }

        /**
         * Returns a {@code [numTriples, numEntities]} score matrix for tail-ranking evaluation.
         * Called once after training completes.
         */
        public abstract double[][] scoreAllTails(int[][] triples, int numEntities);
    }
}
