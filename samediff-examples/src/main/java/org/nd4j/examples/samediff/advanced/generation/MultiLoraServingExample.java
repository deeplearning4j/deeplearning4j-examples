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

package org.nd4j.examples.samediff.advanced.generation;

import org.eclipse.deeplearning4j.llm.generation.batch.ContinuousBatchConfig;
import org.eclipse.deeplearning4j.llm.generation.batch.ContinuousBatchScheduler;
import org.eclipse.deeplearning4j.llm.generation.batch.MultiLoraAdapterRegistry;
import org.eclipse.deeplearning4j.llm.generation.batch.MultiLoraSgmv;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.Arrays;

/**
 * Multi-Tenant LoRA Serving via Punica-Style SGMV &amp; Continuous Batching.
 *
 * <p>Demonstrates how DL4J serves heterogeneous per-request LoRA adapters inside a single
 * batched forward pass without rank padding or adapter swapping:
 * <ol>
 *   <li>{@link MultiLoraAdapterRegistry} — registering mixed-rank adapters (rank 2, rank 4,
 *       rank 8) targeting both per-layer projections ({@code blk.0.attn_q}) and {@code lm_head}</li>
 *   <li>{@link MultiLoraSgmv#applyProjectionInPlace} &amp; {@link MultiLoraSgmv#applyLmHeadInPlace} —
 *       grouped exact-rank delta accumulation across a mixed batch (including base-only requests)</li>
 *   <li>Exact numerical verification against independent per-row matmuls</li>
 *   <li>{@link ContinuousBatchConfig} &amp; {@link ContinuousBatchScheduler} — configuring
 *       multi-tenant serving batch parameters</li>
 * </ol>
 */
public class MultiLoraServingExample {

    public static void main(String[] args) {
        Nd4j.getRandom().setSeed(42);

        int hiddenDim = 32;
        int vocabDim = 64;
        String projTarget = "blk.0.attn_q";

        // ============================================================
        // 1. Register Mixed-Rank Per-Tenant LoRA Adapters
        // ============================================================
        System.out.println("=== 1. MultiLoraAdapterRegistry (Mixed Ranks) ===");
        try (MultiLoraAdapterRegistry registry = new MultiLoraAdapterRegistry()) {
            // Tenant A: rank 4 on attn_q + lm_head
            MultiLoraAdapterRegistry.LoraAdapter tenantA = MultiLoraAdapterRegistry.LoraAdapter
                    .builder("tenant-legal", 4, 8.0f)
                    .projection(projTarget,
                            Nd4j.randn(DataType.FLOAT, hiddenDim, 4).muli(0.05),
                            Nd4j.randn(DataType.FLOAT, 4, hiddenDim).muli(0.05))
                    .lmHead(
                            Nd4j.randn(DataType.FLOAT, hiddenDim, 4).muli(0.05),
                            Nd4j.randn(DataType.FLOAT, 4, vocabDim).muli(0.05))
                    .build();

            // Tenant B: rank 8 on attn_q + lm_head
            MultiLoraAdapterRegistry.LoraAdapter tenantB = MultiLoraAdapterRegistry.LoraAdapter
                    .builder("tenant-medical", 8, 16.0f)
                    .projection(projTarget,
                            Nd4j.randn(DataType.FLOAT, hiddenDim, 8).muli(0.05),
                            Nd4j.randn(DataType.FLOAT, 8, hiddenDim).muli(0.05))
                    .lmHead(
                            Nd4j.randn(DataType.FLOAT, hiddenDim, 8).muli(0.05),
                            Nd4j.randn(DataType.FLOAT, 8, vocabDim).muli(0.05))
                    .build();

            // Tenant C: lightweight rank 2 adapter
            MultiLoraAdapterRegistry.LoraAdapter tenantC = MultiLoraAdapterRegistry.LoraAdapter
                    .builder("tenant-code", 2, 4.0f)
                    .projection(projTarget,
                            Nd4j.randn(DataType.FLOAT, hiddenDim, 2).muli(0.05),
                            Nd4j.randn(DataType.FLOAT, 2, hiddenDim).muli(0.05))
                    .build();

            registry.register(tenantA);
            registry.register(tenantB);
            registry.register(tenantC);
            System.out.println("  Registered " + registry.size() + " adapters (version="
                    + registry.getVersion() + "): " + registry.listAdapterIds());

            // ============================================================
            // 2. Mixed-Tenant Batch SGMV Projection & Parity Verification
            // ============================================================
            System.out.println("\n=== 2. MultiLoraSgmv.applyProjectionInPlace ===");
            // Batch of 6 concurrent requests: mixed tenants + 2 base-model-only (null) rows
            String[] batchAdapterIds = {
                    "tenant-legal",
                    "tenant-medical",
                    null,
                    "tenant-legal",
                    "tenant-code",
                    null
            };
            int activeCount = batchAdapterIds.length;

            INDArray hiddenStates = Nd4j.randn(DataType.FLOAT, activeCount, hiddenDim);
            INDArray baseOutput = Nd4j.randn(DataType.FLOAT, activeCount, hiddenDim);
            INDArray sgmvOutput = baseOutput.dup();

            MultiLoraSgmv.SgmvStepStats projStats = MultiLoraSgmv.applyProjectionInPlace(
                    hiddenStates, sgmvOutput, activeCount, batchAdapterIds, registry, projTarget);

            // Compute manual per-row reference to verify bit-accurate SGMV accumulation
            INDArray refOutput = baseOutput.dup();
            for (int r = 0; r < activeCount; r++) {
                String id = batchAdapterIds[r];
                if (id == null) {
                    continue;
                }
                MultiLoraAdapterRegistry.LoraMatrixPair pair = registry.get(id).getProjection(projTarget);
                if (pair != null) {
                    INDArray rowX = hiddenStates.getRow(r, true);
                    INDArray delta = pair.computeDelta(rowX);
                    refOutput.getRow(r, true).addi(delta);
                }
            }
            double maxDiff = Transforms.abs(sgmvOutput.sub(refOutput)).maxNumber().doubleValue();
            System.out.printf("  SGMV stats: totalRows=%d, activeAdapterRows=%d, skippedBaseRows=%d, segments=%d%n",
                    projStats.getTotalRows(), projStats.getActiveAdapterRows(),
                    projStats.getSkippedBaseRows(), projStats.getSegmentsExecuted());
            System.out.println("  Zero-pad work saved: " + projStats.getZeroPadWorkSaved()
                    + " (" + String.format("%.1f%%", projStats.getPaddingSavingsRatio() * 100.0) + ")");
            System.out.println("  Max abs diff vs per-row reference: " + String.format("%.2e", maxDiff));

            // ============================================================
            // 3. Mixed-Tenant LM Head Logit Adaptation
            // ============================================================
            System.out.println("\n=== 3. MultiLoraSgmv.applyLmHeadInPlace ===");
            INDArray logits = Nd4j.randn(DataType.FLOAT, activeCount, vocabDim);
            MultiLoraSgmv.SgmvStepStats lmStats = MultiLoraSgmv.applyLmHeadInPlace(
                    hiddenStates, logits, activeCount, batchAdapterIds, registry);
            System.out.printf("  LM head SGMV stats: totalRows=%d, activeAdapterRows=%d, skippedBaseRows=%d, segments=%d%n",
                    lmStats.getTotalRows(), lmStats.getActiveAdapterRows(),
                    lmStats.getSkippedBaseRows(), lmStats.getSegmentsExecuted());
            System.out.println("  Adapted logits shape: " + Arrays.toString(logits.shape()));

            // ============================================================
            // 4. ContinuousBatchConfig & Scheduler Pairing
            // ============================================================
            System.out.println("\n=== 4. ContinuousBatchConfig & Scheduler ===");
            ContinuousBatchConfig batchConfig = ContinuousBatchConfig.builder()
                    .maxStreams(16)
                    .maxContextLength(4096)
                    .blockSize(64)
                    .build();
            ContinuousBatchScheduler scheduler = new ContinuousBatchScheduler(batchConfig.getMaxStreams());
            int req0 = scheduler.submit(new int[]{1, 10, 20, 30}, 128);
            int req1 = scheduler.submit(new int[]{1, 42, 99}, 64);
            System.out.println("  Configured ContinuousBatchConfig: maxStreams="
                    + batchConfig.getMaxStreams()
                    + ", maxContextLength=" + batchConfig.getMaxContextLength()
                    + ", blockSize=" + batchConfig.getBlockSize());
            System.out.println("  Scheduled multi-tenant requests into slots: " + req0 + ", " + req1
                    + " (waiting=" + scheduler.getWaitingCount() + ")");
        }

        System.out.println("\nMulti-LoRA Serving example completed successfully.");
    }
}
