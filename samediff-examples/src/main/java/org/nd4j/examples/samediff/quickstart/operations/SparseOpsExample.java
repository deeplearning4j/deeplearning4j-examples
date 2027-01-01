/*
 *
 * This program and the accompanying materials are made available under the
 *  terms of the Apache License, Version 2.0 which is available at
 *  https://www.apache.org/licenses/LICENSE-2.0.
 * See the NOTICE file distributed with this work for additional
 * information regarding copyright ownership.
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  License for the specific language governing permissions and limitations
 *  under the License.
 *
 *  SPDX-License-Identifier: Apache-2.0
 *
 */

package org.nd4j.examples.samediff.quickstart.operations;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Collections;
import java.util.Map;

/**
 * SameDiff / ND4J Sparse Operations (sd.sparse() / Nd4j.sparse()) - Complete API Tour
 *
 * <p>This example walks through the full sparse namespace available via both the
 * eager {@code Nd4j.sparse()} facade and the differentiable {@code sd.sparse()} namespace.
 * All computations use fixed literal data for reproducibility (seed-independent).
 *
 * <p>Sparse formats covered:
 * <ul>
 *   <li>CSR   - Compressed Sparse Row (primary format for this API)</li>
 *   <li>COO   - Coordinate list (index + value pairs)</li>
 *   <li>CSC   - Compressed Sparse Column (transpose-equivalent of CSR)</li>
 *   <li>BSR   - Block Sparse Row (blocked variant of CSR)</li>
 * </ul>
 *
 * <p>Operations demonstrated:
 * <pre>
 *   Eager (Nd4j.sparse()):
 *     denseToCsr / denseToCoo / denseToCsc
 *     csrToDense / cscToDense / bsrToDense
 *     csrToCsc  / csrToBsr / cooToCsr
 *     csrSpmv   - sparse-matrix x dense-vector  (A·x)
 *     csrSpmm   - sparse-matrix x dense-matrix  (A·B)
 *     csrAdd    - elementwise sparse addition    (A + B)
 *     csrSpgemm - sparse x sparse               (A·B -> CSR)
 *     spdiags   - build CSR diagonal matrix from vector
 *     csrDiagMm - diagonal-scaled sparse product (D_l · A · D_r)
 *     sddmm     - sampled dense-dense matmul at sparse positions
 *
 *   SameDiff (sd.sparse()):
 *     csrRowSoftmax - per-row softmax over CSR non-zeros (edge-softmax / GAT)
 *     csrEdgeGather  - pull node features onto edges
 *     csrEdgeAggregate - scatter-reduce edge messages onto nodes
 *     sddmm          - SDDMM in differentiable graph (sparse-attention scores)
 *     csrSpmm        - SpMM in differentiable graph
 *     spdiags / csrDiagMm - normalized graph Laplacian D^{-1/2} A D^{-1/2}
 * </pre>
 *
 * <p>Expected runtime: under 5 seconds on nd4j-native (CPU).
 */
public class SparseOpsExample {

    public static void main(String[] args) {

        // ============================================================
        // 1. FORMAT CONVERSIONS: dense -> CSR -> COO / CSC / BSR -> dense
        // ============================================================
        System.out.println("=== Section 1: Format Conversions ===");
        {
            // 6x6 matrix with ~25% fill — hand-written for determinism.
            // Non-zeros at positions: (0,1), (0,4), (1,2), (2,0), (2,5),
            //                        (3,3), (4,1), (4,3), (5,0), (5,5)
            INDArray dense = Nd4j.createFromArray(new float[][]{
                {0f, 1f, 0f, 0f, 2f, 0f},
                {0f, 0f, 3f, 0f, 0f, 0f},
                {4f, 0f, 0f, 0f, 0f, 5f},
                {0f, 0f, 0f, 6f, 0f, 0f},
                {0f, 7f, 0f, 8f, 0f, 0f},
                {9f, 0f, 0f, 0f, 0f, 10f}
            });
            System.out.println("  Dense 6x6 input (10 non-zeros):");
            System.out.println("  " + dense);

            // --- dense -> CSR ---
            // denseToCsr returns [values[nnz], colIdx[nnz], rowPtr[rows+1]]
            INDArray[] csr = Nd4j.sparse().denseToCsr(dense, 0.0);
            INDArray csrValues = csr[0];   // float32, [nnz]
            INDArray csrColIdx = csr[1];   // int32,   [nnz]
            INDArray csrRowPtr = csr[2];   // int32,   [rows+1]
            System.out.println("\n  CSR format:");
            System.out.println("    values  [nnz]:     " + csrValues);
            System.out.println("    colIdx  [nnz]:     " + csrColIdx);
            System.out.println("    rowPtr  [rows+1]:  " + csrRowPtr);

            // --- CSR -> dense (round-trip) ---
            INDArray roundTripped = Nd4j.sparse().csrToDense(csrValues, csrColIdx, csrRowPtr, 6, 6);
            // Verify round-trip: max absolute difference must be zero
            float maxErr = dense.sub(roundTripped).amaxNumber().floatValue();
            System.out.println("  Round-trip CSR->dense max error: " + maxErr + "  (expected 0.0)");

            // --- dense -> COO ---
            // denseToCoo returns [indices[nnz, 2] (INT64), values[nnz]]
            INDArray[] coo = Nd4j.sparse().denseToCoo(dense, 0.0);
            INDArray cooIndices = coo[0];   // int64, [nnz, 2]  (row, col pairs)
            INDArray cooValues  = coo[1];   // float32, [nnz]
            System.out.println("\n  COO format:");
            System.out.println("    indices [nnz, 2]: shape=" + Arrays.toString(cooIndices.shape()));
            System.out.println("    values  [nnz]:    " + cooValues);

            // --- COO -> CSR (via cooToCsr) ---
            // cooToCsr returns [csrValues[nnz], colIdx[nnz], rowPtr[rows+1]]
            INDArray[] csrFromCoo = Nd4j.sparse().cooToCsr(cooIndices, cooValues, 6, 6);
            INDArray cooRoundTrip = Nd4j.sparse().csrToDense(csrFromCoo[0], csrFromCoo[1], csrFromCoo[2], 6, 6);
            float cooErr = dense.sub(cooRoundTrip).amaxNumber().floatValue();
            System.out.println("  Round-trip COO->CSR->dense max error: " + cooErr + "  (expected 0.0)");

            // --- dense -> CSC ---
            // denseToCsc returns [cscValues[nnz], cscRowIdx[nnz], cscColPtr[cols+1]]
            INDArray[] csc = Nd4j.sparse().denseToCsc(dense, 0.0);
            INDArray cscValues = csc[0];
            INDArray cscRowIdx = csc[1];
            INDArray cscColPtr = csc[2];
            System.out.println("\n  CSC format:");
            System.out.println("    cscValues  [nnz]:     " + cscValues);
            System.out.println("    cscRowIdx  [nnz]:     " + cscRowIdx);
            System.out.println("    cscColPtr  [cols+1]:  " + cscColPtr);

            // --- CSC -> dense ---
            INDArray cscDense = Nd4j.sparse().cscToDense(cscValues, cscRowIdx, cscColPtr, 6, 6);
            float cscErr = dense.sub(cscDense).amaxNumber().floatValue();
            System.out.println("  Round-trip CSC->dense max error: " + cscErr + "  (expected 0.0)");

            // --- CSR -> CSC (for free sparse transpose) ---
            INDArray[] cscFromCsr = Nd4j.sparse().csrToCsc(csrValues, csrColIdx, csrRowPtr, 6, 6);
            System.out.println("\n  CSR->CSC conversion (provides a free sparse transpose):");
            System.out.println("    cscValues from CSR: " + cscFromCsr[0]);

            // --- CSR -> BSR (block size 2; rows and cols both divisible by 2) ---
            // denseToBsr via csrToBsr: blockDim=2 -> mb=3 block-rows, nb=3 block-cols
            INDArray[] bsr = Nd4j.sparse().csrToBsr(csrValues, csrColIdx, csrRowPtr, 6, 6, 2);
            INDArray bsrValues = bsr[0];  // float32, [nnzb * 4]
            INDArray bsrColIdx = bsr[1];  // int32,   [nnzb]
            INDArray bsrRowPtr = bsr[2];  // int32,   [mb+1]
            System.out.println("\n  BSR format (blockDim=2):");
            System.out.println("    bsrValues length=" + bsrValues.length()
                    + " (nnzb * blockDim^2)");
            System.out.println("    bsrRowPtr: " + bsrRowPtr);

            // --- BSR -> dense ---
            INDArray bsrDense = Nd4j.sparse().bsrToDense(bsrValues, bsrColIdx, bsrRowPtr, 6, 6, 2);
            float bsrErr = dense.sub(bsrDense).amaxNumber().floatValue();
            System.out.println("  Round-trip BSR->dense max error: " + bsrErr + "  (expected 0.0)");
        }

        // ============================================================
        // 2. SpMV + SpMM: verify sparse results equal dense matmul
        // ============================================================
        System.out.println("\n=== Section 2: SpMV and SpMM vs Dense Reference ===");
        {
            // 4x4 sparse matrix A (6 non-zeros)
            INDArray dense = Nd4j.createFromArray(new float[][]{
                {2f, 0f, 0f, 1f},
                {0f, 3f, 0f, 0f},
                {0f, 0f, 4f, 0f},
                {5f, 0f, 0f, 6f}
            });
            INDArray[] csr = Nd4j.sparse().denseToCsr(dense, 0.0);
            INDArray vals = csr[0];
            INDArray cols = csr[1];
            INDArray rowP = csr[2];

            // --- SpMV: y = A * x ---
            INDArray x = Nd4j.createFromArray(new float[]{1f, 2f, 3f, 4f});
            INDArray ySpMV = Nd4j.sparse().csrSpmv(vals, cols, rowP, x, 4, 4, false);
            INDArray yDense = dense.mmul(x.reshape(4, 1)).reshape(4);
            float spMVErr = ySpMV.sub(yDense).amaxNumber().floatValue();
            System.out.println("  SpMV result:     " + ySpMV);
            System.out.println("  Dense ref:       " + yDense);
            System.out.println("  SpMV max error:  " + spMVErr + "  (expected 0.0)");

            // --- SpMM: C = A * B (dense B) ---
            INDArray B = Nd4j.createFromArray(new float[][]{
                {1f, 0f},
                {0f, 2f},
                {3f, 0f},
                {0f, 4f}
            });
            // B must be [cols, n] for csrSpmm; here cols=4, n=2
            INDArray cSpMM   = Nd4j.sparse().csrSpmm(vals, cols, rowP, B, 4, 4, false);
            INDArray cDense  = dense.mmul(B);
            float spMMErr = cSpMM.sub(cDense).amaxNumber().floatValue();
            System.out.println("\n  SpMM result [4x2]:");
            System.out.println("  " + cSpMM);
            System.out.println("  Dense ref [4x2]:");
            System.out.println("  " + cDense);
            System.out.println("  SpMM max error: " + spMMErr + "  (expected 0.0)");
        }

        // ============================================================
        // 3. csrAdd (sparse + sparse) and csrSpgemm (sparse x sparse)
        // ============================================================
        System.out.println("\n=== Section 3: csrAdd and csrSpgemm ===");
        {
            // A is the 4x4 diagonal-ish matrix from section 2.
            // B is a complementary sparse 4x4 matrix.
            INDArray denseA = Nd4j.createFromArray(new float[][]{
                {2f, 0f, 0f, 1f},
                {0f, 3f, 0f, 0f},
                {0f, 0f, 4f, 0f},
                {5f, 0f, 0f, 6f}
            });
            INDArray denseB = Nd4j.createFromArray(new float[][]{
                {0f, 1f, 0f, 0f},
                {1f, 0f, 1f, 0f},
                {0f, 1f, 0f, 1f},
                {0f, 0f, 1f, 0f}
            });
            INDArray[] csrA = Nd4j.sparse().denseToCsr(denseA, 0.0);
            INDArray[] csrB = Nd4j.sparse().denseToCsr(denseB, 0.0);

            // --- csrAdd: C = A + B ---
            // Returns [cValues, cColIdx, cRowPtr]
            INDArray[] csrC = Nd4j.sparse().csrAdd(
                csrA[0], csrA[1], csrA[2],
                csrB[0], csrB[1], csrB[2],
                4, 4
            );
            INDArray addDense    = Nd4j.sparse().csrToDense(csrC[0], csrC[1], csrC[2], 4, 4);
            INDArray addRef      = denseA.add(denseB);
            float addErr = addDense.sub(addRef).amaxNumber().floatValue();
            System.out.println("  csrAdd (A+B) -> dense:");
            System.out.println("  " + addDense);
            System.out.println("  Dense A+B reference:");
            System.out.println("  " + addRef);
            System.out.println("  csrAdd max error: " + addErr + "  (expected 0.0)");

            // --- csrSpgemm: C = A * B (sparse x sparse -> sparse) ---
            // Returns [cValues, cColIdx, cRowPtr]
            INDArray[] csrAB = Nd4j.sparse().csrSpgemm(
                csrA[0], csrA[1], csrA[2],
                csrB[0], csrB[1], csrB[2],
                4, 4, 4
            );
            INDArray spgemmDense = Nd4j.sparse().csrToDense(csrAB[0], csrAB[1], csrAB[2], 4, 4);
            INDArray spgemmRef   = denseA.mmul(denseB);
            float spgemmErr = spgemmDense.sub(spgemmRef).amaxNumber().floatValue();
            System.out.println("\n  csrSpgemm (A*B) -> dense:");
            System.out.println("  " + spgemmDense);
            System.out.println("  Dense A*B reference:");
            System.out.println("  " + spgemmRef);
            System.out.println("  csrSpgemm max error: " + spgemmErr + "  (expected 0.0)");
        }

        // ============================================================
        // 4. Sparse attention: SDDMM -> csrRowSoftmax -> csrSpmm
        //    This is the GNN / graph-attention (GAT) building block.
        //    Instead of computing ALL pairwise scores (quadratic), we:
        //      (a) define a sparse connectivity pattern (the "mask"),
        //      (b) compute query-key dot products ONLY at pattern positions (SDDMM),
        //      (c) softmax per row over the pattern non-zeros (csrRowSoftmax),
        //      (d) aggregate values weighted by softmax alphas (csrSpmm).
        // ============================================================
        System.out.println("\n=== Section 4: Sparse Attention (SDDMM -> csrRowSoftmax -> csrSpmm) ===");
        {
            // 4 nodes, hidden dim 3. Attention pattern: lower triangular (causal mask).
            // Pattern non-zeros: (0,0),(1,0),(1,1),(2,0),(2,1),(2,2),(3,0),(3,1),(3,2),(3,3) -> 10 edges.
            // In CSR: rowPtr=[0,1,3,6,10], colIdx=[0, 0,1, 0,1,2, 0,1,2,3]
            int numNodes = 4;
            int hiddenDim = 3;

            // Queries and keys: each row is a node embedding.
            INDArray Q = Nd4j.createFromArray(new float[][]{
                {1f, 0f, 0f},
                {0f, 1f, 0f},
                {1f, 1f, 0f},
                {0f, 1f, 1f}
            });
            INDArray K = Nd4j.createFromArray(new float[][]{
                {1f, 0f, 0f},
                {0f, 1f, 0f},
                {1f, 1f, 0f},
                {0f, 1f, 1f}
            });
            // Values per node (what gets aggregated)
            INDArray V = Nd4j.createFromArray(new float[][]{
                {1f, 2f, 3f},
                {4f, 5f, 6f},
                {7f, 8f, 9f},
                {10f, 11f, 12f}
            });

            // Causal lower-triangular sparse pattern (CSR)
            INDArray patRowPtr = Nd4j.createFromArray(new int[]{0, 1, 3, 6, 10});
            INDArray patColIdx = Nd4j.createFromArray(new int[]{0,  0,1,  0,1,2,  0,1,2,3});

            // Use SameDiff for the differentiable path.
            SameDiff sd = SameDiff.create();

            SDVariable sdQ      = sd.constant("Q",         Q);
            SDVariable sdK      = sd.constant("K",         K);
            SDVariable sdV      = sd.constant("V",         V);
            SDVariable sdRowPtr = sd.constant("rowPtr",    patRowPtr);
            SDVariable sdColIdx = sd.constant("colIdx",    patColIdx);

            // (a) SDDMM: compute Q·K^T only at pattern positions.
            //     sddmm(rowPtr, colIdx, D1[rows,p], D2[cols,p], rows, cols)
            //     -> values[nnz] = sum_l Q[i,l]*K[j,l] for each edge (i,j) in pattern.
            SDVariable scores = sd.sparse().sddmm("scores",
                sdRowPtr, sdColIdx, sdQ, sdK,
                numNodes, numNodes);

            // (b) csrRowSoftmax: normalise each row's scores to attention weights.
            //     csrRowSoftmax(values[nnz], rowPtr[rows+1], rows) -> alpha[nnz]
            SDVariable alpha = sd.sparse().csrRowSoftmax("alpha", scores, sdRowPtr, numNodes);

            // (c) csrSpmm: weighted aggregation of values.
            //     csrSpmm(values[nnz], colIdx[nnz], rowPtr[rows+1], B[cols,n], rows, cols, transposeA)
            //     Here V is [numNodes, hiddenDim]; csrSpmm expects B as [cols, n].
            //     Our alpha sparse pattern has rows=cols=numNodes, so A[numNodes,numNodes] * V[numNodes,3].
            SDVariable attnOut = sd.sparse().csrSpmm("attnOut",
                alpha, sdColIdx, sdRowPtr, sdV,
                numNodes, numNodes, false);

            // Execute the graph.
            Map<String, INDArray> result = sd.output(Collections.emptyMap(),
                "scores", "alpha", "attnOut");

            System.out.println("  Attention scores at pattern positions (SDDMM):");
            System.out.println("    " + result.get("scores"));
            System.out.println("  Per-row softmax alphas (csrRowSoftmax):");
            System.out.println("    " + result.get("alpha"));
            System.out.println("  Aggregated attention output [4x3] (csrSpmm):");
            System.out.println("  " + result.get("attnOut"));
            System.out.println("  (Each row is a softmax-weighted sum of value vectors from connected nodes)");
        }

        // ============================================================
        // 5. Graph Laplacian: D^{-1/2} A D^{-1/2} via spdiags + csrDiagMm
        //    This is the GCN (Kipf & Welling 2017) normalized adjacency.
        //    Steps:
        //      (a) Build CSR for sparse adjacency A (including self-loops).
        //      (b) Compute degree vector d[i] = row-sum of A (number of neighbours).
        //      (c) d_inv_sqrt = 1 / sqrt(d[i]) for each node.
        //      (d) csrDiagMm(aValues, aColIdx, aRowPtr, dl=d_inv_sqrt, dr=d_inv_sqrt)
        //          computes the non-zero values of D^{-1/2} A D^{-1/2} in-place,
        //          preserving the sparsity pattern of A.
        // ============================================================
        System.out.println("\n=== Section 5: GCN Normalized Laplacian D^{-1/2} A D^{-1/2} ===");
        {
            // 5-node undirected graph (with self-loops added as per GCN paper).
            // Edges (0-indexed): 0-1, 0-2, 1-2, 1-3, 2-4, plus self-loops.
            // Adjacency with self-loops (5x5):
            INDArray adjDense = Nd4j.createFromArray(new float[][]{
                {1f, 1f, 1f, 0f, 0f},
                {1f, 1f, 1f, 1f, 0f},
                {1f, 1f, 1f, 0f, 1f},
                {0f, 1f, 0f, 1f, 0f},
                {0f, 0f, 1f, 0f, 1f}
            });
            INDArray[] csrAdj = Nd4j.sparse().denseToCsr(adjDense, 0.0);
            INDArray adjVals  = csrAdj[0];  // float32 [nnz]
            INDArray adjCols  = csrAdj[1];  // int32   [nnz]
            INDArray adjRowP  = csrAdj[2];  // int32   [6]

            // Degree vector: d[i] = row-sum of dense adjacency.
            // sum(keepDims, dims): first arg is boolean keepDims, second is int[] dims.
            INDArray degree = adjDense.sum(false, 1);   // shape [5]
            System.out.println("  Degree vector d: " + degree);

            // d_inv_sqrt[i] = 1 / sqrt(d[i])
            INDArray dInvSqrt = Nd4j.math().sqrt(degree).rdiv(1.0f);
            System.out.println("  D^{-1/2} diagonal: " + dInvSqrt);

            // csrDiagMm(aValues, aColIdx, aRowPtr, dl, dr, rows, cols)
            // computes outValues[e] = dl[i] * aValues[e] * dr[j] for each non-zero (i,j).
            // This is identical to the non-zero entries of D^{-1/2} A D^{-1/2}.
            INDArray normalizedVals = Nd4j.sparse().csrDiagMm(
                adjVals, adjCols, adjRowP,
                dInvSqrt, dInvSqrt,
                5, 5
            );
            System.out.println("  Normalized non-zero values (D^{-1/2}·A·D^{-1/2}):");
            System.out.println("  " + normalizedVals);

            // Reconstruct as dense to visualise.
            INDArray normDense = Nd4j.sparse().csrToDense(normalizedVals, adjCols, adjRowP, 5, 5);
            System.out.println("  Normalized adjacency (dense view) [5x5]:");
            System.out.println("  " + normDense);

            // Cross-check via SameDiff sd.sparse().spdiags (builds CSR diagonal matrix).
            // spdiags(diag, n) returns [values[n], colIdx[n], rowPtr[n+1]] for the diagonal CSR.
            SameDiff sd = SameDiff.create();
            SDVariable sdDiag   = sd.constant("dInvSqrt", dInvSqrt);
            SDVariable[] diagCsr = sd.sparse().spdiags(
                new String[]{"diagVals", "diagCols", "diagRowP"}, sdDiag, 5);
            // diagCsr[0]=values, diagCsr[1]=colIdx, diagCsr[2]=rowPtr
            Map<String, INDArray> diagResult = sd.output(
                Collections.emptyMap(),
                diagCsr[0].name(), diagCsr[1].name(), diagCsr[2].name()
            );
            System.out.println("  spdiags (CSR diagonal matrix non-zeros): "
                    + diagResult.get(diagCsr[0].name()));
            System.out.println("  (Diagonal CSR colIdx should be [0,1,2,3,4]): "
                    + diagResult.get(diagCsr[1].name()));
        }

        // ============================================================
        // 6. Differentiability: csrEdgeGather + csrEdgeAggregate + csrSpmm gradient
        //    Demonstrates that sparse ops participate in the SameDiff autograd graph.
        //    We build a tiny GCN-style forward pass:
        //      edgeFeats = csrEdgeGather(colIdx, X * W)   -- pull transformed source features
        //      nodeOut   = csrEdgeAggregate(rowPtr, edgeFeats, 4, SUM=0)  -- sum-aggregate
        //      loss      = mean(nodeOut^2)
        //    Then call calculateGradients to show dLoss/dW flows back through sparse ops.
        // ============================================================
        System.out.println("\n=== Section 6: Differentiability via csrEdgeGather + csrEdgeAggregate ===");
        {
            // 4-node graph, 2 features, 3 output features.
            // Edges: (0->1), (0->2), (1->2), (2->3), (3->1) -> 5 directed edges.
            // CSR for row=target node (incoming edges):
            //   node 0: no in-edges          rowPtr[0]=0, rowPtr[1]=0
            //   node 1: in from 0,3          rowPtr[1]=0, rowPtr[2]=2  colIdx: 0,3
            //   node 2: in from 0,1          rowPtr[2]=2, rowPtr[3]=4  colIdx: 0,1
            //   node 3: in from 2            rowPtr[3]=4, rowPtr[4]=5  colIdx: 2
            INDArray rowPtrArr = Nd4j.createFromArray(new int[]{0, 0, 2, 4, 5});
            INDArray colIdxArr = Nd4j.createFromArray(new int[]{0, 3, 0, 1, 2});
            int numNodes = 4;
            int numEdges = 5;

            // Node feature matrix X [4, 2].
            INDArray xData = Nd4j.createFromArray(new float[][]{
                {1f, 0f},
                {0f, 1f},
                {1f, 1f},
                {2f, 0f}
            });
            // Trainable weight W [2, 3].
            INDArray wData = Nd4j.createFromArray(new float[][]{
                {0.5f, -0.5f, 1.0f},
                {1.0f,  0.5f, 0.0f}
            });

            SameDiff sd = SameDiff.create();
            // W is the trainable variable; X and graph structure are constants.
            SDVariable W       = sd.var("W", wData);
            SDVariable X       = sd.constant("X", xData);
            SDVariable rowPtr  = sd.constant("rowPtr", rowPtrArr);
            SDVariable colIdx  = sd.constant("colIdx", colIdxArr);

            // Transform node features: H = X * W  -> [4, 3]
            SDVariable H = sd.linalg().mmul("H", X, W, false, false, false);

            // csrEdgeGather(colIdx[nnz], X[n, F], n)
            // -> edgeFeat[nnz, F]: for each edge e, pull H[colIdx[e], :] (source features)
            // n = numNodes (X.shape[0]) needed for backward shape reconstruction
            SDVariable edgeFeat = sd.sparse().csrEdgeGather("edgeFeat", colIdx, H, numNodes);

            // csrEdgeAggregate(rowPtr[rows+1], edgeMsg[nnz, F], rows, mode=0 SUM)
            // -> nodeOut[rows, F]: sum-aggregate incoming edge features per node
            SDVariable nodeOut = sd.sparse().csrEdgeAggregate(
                "nodeOut", rowPtr, edgeFeat, numNodes, 0);

            // Loss: mean squared output (scalar).
            SDVariable loss = sd.mean("loss", sd.math().square("sq", nodeOut));

            // Set loss variable so calculateGradients knows what to differentiate.
            sd.setLossVariables("loss");

            // Forward pass.
            Map<String, INDArray> fwd = sd.output(Collections.emptyMap(),
                "H", "edgeFeat", "nodeOut", "loss");
            System.out.println("  Transformed node features H = X*W [4x3]:");
            System.out.println("  " + fwd.get("H"));
            System.out.println("  Edge features pulled by csrEdgeGather [5x3] (edges: 0->1,3->1,0->2,1->2,2->3):");
            System.out.println("  " + fwd.get("edgeFeat"));
            System.out.println("  Aggregated node output via csrEdgeAggregate (SUM) [4x3]:");
            System.out.println("  " + fwd.get("nodeOut"));
            System.out.println("  Scalar loss (mean of output^2): " + fwd.get("loss"));

            // Backward pass: compute dLoss/dW through the sparse ops.
            Map<String, INDArray> grads = sd.calculateGradients(
                Collections.emptyMap(), "W");
            INDArray dW = grads.get("W");
            System.out.println("  Gradient dLoss/dW [2x3] (flows back through csrEdgeGather+Aggregate):");
            System.out.println("  " + dW);
            System.out.println("  (Non-null, non-zero gradient confirms sparse ops are differentiable)");
            boolean gradientsFlowed = dW != null && dW.amaxNumber().floatValue() > 0f;
            System.out.println("  Gradients flowed: " + gradientsFlowed + "  (expected true)");
        }

        System.out.println("\nAll sparse operations demonstrated successfully.");
    }
}
