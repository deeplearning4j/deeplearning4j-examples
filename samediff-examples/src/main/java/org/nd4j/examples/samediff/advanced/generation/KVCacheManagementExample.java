/* *****************************************************************************
 *
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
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

import org.eclipse.deeplearning4j.llm.generation.kvcache.H2OEvictionPolicy;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KVCacheCheckpoint;
import org.eclipse.deeplearning4j.llm.generation.kvcache.KVCacheCheckpointManager;
import org.eclipse.deeplearning4j.llm.generation.kvcache.MLAKVCache;
import org.eclipse.deeplearning4j.llm.generation.kvcache.PagedKVCache;
import org.eclipse.deeplearning4j.llm.generation.kvcache.PrefixLookupResult;
import org.eclipse.deeplearning4j.llm.generation.kvcache.QuantizedPagedKVCache;
import org.eclipse.deeplearning4j.llm.generation.kvcache.RadixPrefixCache;
import org.eclipse.deeplearning4j.llm.generation.kvcache.StreamingLLMEvictionPolicy;
import org.eclipse.deeplearning4j.llm.generation.kvcache.TurboQuantCodebook;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

/**
 * Advanced KV Cache Management for LLM Serving & Long-Context Inference.
 *
 * <p>Demonstrates six complementary KV cache subsystems in SameDiff LLM:
 * <ol>
 *   <li><b>PagedKVCache</b>: vLLM-style paged physical blocks, copy-on-write prefix sharing
 *       ({@code registerPrefixBlocks} / {@code attachCachedPrefix}), speculative rollback, and
 *       active-tier INT8 quantization ({@link QuantizedPagedKVCache.QuantFormat}).</li>
 *   <li><b>RadixPrefixCache</b>: cross-request radix trie with global LRU eviction and disk
 *       persistence for sharing system-prompt KV blocks across requests.</li>
 *   <li><b>TurboQuantCodebook</b>: Lloyd-Max optimal Gaussian scalar quantizer codebooks
 *       (Stage 1 of TurboQuant) across bit-widths.</li>
 *   <li><b>Token Eviction Policies</b>: {@link StreamingLLMEvictionPolicy} (attention sinks +
 *       sliding window) and {@link H2OEvictionPolicy} (Heavy-Hitter Oracle cumulative scores).</li>
 *   <li><b>KVCacheCheckpointManager</b>: in-memory & on-disk KV snapshots for branching
 *       conversations and speculative/tool-call resumption.</li>
 *   <li><b>MLAKVCache</b>: DeepSeek-V2 style Multi-head Latent Attention shared compressed
 *       latent KV cache and memory-savings ratio.</li>
 * </ol>
 */
public class KVCacheManagementExample {

    public static void main(String[] args) throws Exception {
        Nd4j.getRandom().setSeed(42);
        System.out.println("=== Advanced KV Cache Management ===\n");

        demonstratePagedKvAndPrefixSharing();
        demonstrateRadixPrefixCache();
        demonstrateTurboQuantCodebook();
        demonstrateEvictionPolicies();
        demonstrateCheckpointing();
        demonstrateMlaKvCache();

        System.out.println("\nKV cache management example complete.");
    }

    private static void demonstratePagedKvAndPrefixSharing() {
        System.out.println("--- 1. PagedKVCache, Prefix Sharing & INT8 Active Quantization ---");
        int maxBatch = 4;
        int maxSeqLen = 64;
        int numKvHeads = 4;
        int headDim = 16;
        int blockSize = 8;

        try (PagedKVCache cache = new PagedKVCache(
                maxBatch, maxSeqLen, numKvHeads, headDim, blockSize, DataType.FLOAT, 1.25)) {

            // Sequence 0: 20-token prompt (2 full blocks of 8 tokens + 4 tail tokens)
            int[] promptA = new int[20];
            for (int i = 0; i < promptA.length; i++) {
                promptA[i] = 100 + i;
            }
            INDArray keysA = Nd4j.randn(DataType.FLOAT, 1, promptA.length, numKvHeads, headDim);
            INDArray valsA = Nd4j.randn(DataType.FLOAT, 1, promptA.length, numKvHeads, headDim);
            cache.append(0, keysA, valsA);
            int registered = cache.registerPrefixBlocks(0, promptA);

            // Sequence 1 shares the first 16 tokens (2 full blocks) and diverges on the last 4 tokens
            int[] promptB = Arrays.copyOf(promptA, 20);
            promptB[16] = 900;
            promptB[17] = 901;
            promptB[18] = 902;
            promptB[19] = 903;
            int attached = cache.attachCachedPrefix(1, promptB);

            // Only compute/append the 4 uncached suffix tokens for sequence 1
            INDArray suffixKeys = Nd4j.randn(DataType.FLOAT, 1, 4, numKvHeads, headDim);
            INDArray suffixVals = Nd4j.randn(DataType.FLOAT, 1, 4, numKvHeads, headDim);
            cache.append(1, suffixKeys, suffixVals);

            INDArray gatheredK = cache.gatherKeys(1);
            System.out.printf("Registered %d prefix blocks from seq 0; attached %d shared blocks to seq 1 (%d tokens skipped)%n",
                    registered, attached, attached * blockSize);
            System.out.printf("Seq 0 len=%d (blocks=%d), Seq 1 len=%d (blocks=%d), gatheredK=%s%n",
                    cache.getSequenceLength(0), cache.getNumAllocatedBlocks(0),
                    cache.getSequenceLength(1), cache.getNumAllocatedBlocks(1),
                    Arrays.toString(gatheredK.shape()));
            System.out.printf("Resident prefix blocks: %d, pool utilization: %.1f%%, free blocks: %d%n",
                    cache.getNumResidentPrefixBlocks(), cache.getUtilization() * 100.0, cache.getNumFreeBlocks());

            // Speculative decoding rollback: rewind seq 1 from 20 tokens back to 17
            int rolledBack = cache.rollbackSequence(1, 17);
            System.out.printf("Rollback seq 1 -> 17 tokens (reclaimed blocks=%d, new seqLen=%d)%n",
                    rolledBack, cache.getSequenceLength(1));

            cache.freeSequence(0);
            cache.freeSequence(1);
            keysA.close();
            valsA.close();
            suffixKeys.close();
            suffixVals.close();
            gatheredK.close();
        }

        // Compare FP32 vs INT8 active-tier paged KV cache memory footprint
        try (PagedKVCache quantCache = new PagedKVCache(
                maxBatch, maxSeqLen, numKvHeads, headDim, blockSize,
                DataType.FLOAT, 1.0, QuantizedPagedKVCache.QuantFormat.INT8)) {
            System.out.printf("Active INT8 PagedKVCache: quantized=%s, activeBytes=%d, unquantizedBytes=%d, compression=%.2fx%n%n",
                    quantCache.isActiveQuantized(),
                    quantCache.getActiveKvMemoryBytes(),
                    quantCache.getUnquantizedKvMemoryBytes(),
                    quantCache.getKvMemoryCompressionRatio());
        }
    }

    private static void demonstrateRadixPrefixCache() throws Exception {
        System.out.println("--- 2. Cross-Request RadixPrefixCache & Persistence ---");
        int blockSize = 4;
        long bytesPerBlock = 4L * 1024L;
        RadixPrefixCache radix = new RadixPrefixCache(blockSize, 64, bytesPerBlock);

        int[] systemPrompt = {1, 2, 3, 4, 5, 6, 7, 8};
        radix.register(systemPrompt, new int[]{10, 11});

        int[] userRequest = {1, 2, 3, 4, 5, 6, 7, 8, 99, 100, 101, 102};
        PrefixLookupResult hit = radix.lookup(userRequest);
        System.out.printf("Lookup matched %d tokens, shared blocks=%s, saved=%d bytes%n",
                hit.getMatchedTokenCount(), Arrays.toString(hit.getSharedBlockIds()), hit.getMemorySavedBytes());

        Path cacheFile = Files.createTempFile("dl4j-radix-prefix-", ".bin");
        try {
            radix.saveToDisk(cacheFile);
            RadixPrefixCache reloaded = RadixPrefixCache.loadFromDisk(cacheFile);
            PrefixLookupResult reloadedHit = reloaded.lookup(userRequest);
            System.out.printf("Reloaded from disk (%d entries): matched %d tokens, shared blocks=%s%n%n",
                    reloaded.size(), reloadedHit.getMatchedTokenCount(),
                    Arrays.toString(reloadedHit.getSharedBlockIds()));
        } finally {
            Files.deleteIfExists(cacheFile);
        }
    }

    private static void demonstrateTurboQuantCodebook() {
        System.out.println("--- 3. TurboQuant Lloyd-Max Optimal Scalar Codebooks ---");
        int headDim = 128;
        float sampleCoord = 0.075f;
        for (int bits : new int[]{2, 3, 4}) {
            TurboQuantCodebook.Codebook cb = TurboQuantCodebook.getCodebook(headDim, bits);
            int idx = TurboQuantCodebook.quantize(sampleCoord, cb);
            float recon = TurboQuantCodebook.dequantize(idx, cb);
            System.out.printf("  %d-bit (%2d levels, d=%d): distortion=%.3e, %.4f -> idx=%d -> %.4f (err=%.4f)%n",
                    bits, cb.centroids.length, headDim, cb.distortion,
                    sampleCoord, idx, recon, Math.abs(sampleCoord - recon));
        }
        System.out.println();
    }

    private static void demonstrateEvictionPolicies() {
        System.out.println("--- 4. StreamingLLM & H2O Token Eviction Policies ---");
        int currentLen = 20;
        int budget = 10;

        // StreamingLLM: keep 4 attention sinks [0..3] + 6 most recent [14..19], evict middle [4..13]
        StreamingLLMEvictionPolicy streaming = new StreamingLLMEvictionPolicy(4, 6);
        int[] streamingEvict = streaming.selectTokensToEvict(0, currentLen, budget);
        System.out.printf("StreamingLLM (sinks=4, window=6, len=%d, budget=%d) evicts %d tokens: %s%n",
                currentLen, budget, streamingEvict.length, Arrays.toString(streamingEvict));

        // H2O (Heavy-Hitter Oracle): track cumulative attention weights per layer
        H2OEvictionPolicy h2o = new H2OEvictionPolicy(64, 2, 4, 4);
        // Simulate attention weights [batch=1, heads=2, queryLen=1, keyLen=20]
        INDArray attn = Nd4j.zeros(DataType.FLOAT, 1, 2, 1, currentLen);
        // Make positions 0, 2, 5, 9 strong heavy hitters
        for (int heavy : new int[]{0, 2, 5, 9}) {
            attn.putScalar(new int[]{0, 0, 0, heavy}, 5.0f);
            attn.putScalar(new int[]{0, 1, 0, heavy}, 4.5f);
        }
        for (int pos = 0; pos < currentLen; pos++) {
            attn.putScalar(new int[]{0, 0, 0, pos}, attn.getFloat(0, 0, 0, pos) + 0.1f);
        }
        h2o.updateScores(0, attn);
        int[] h2oEvict = h2o.selectTokensToEvict(0, currentLen, budget);
        System.out.printf("H2O (topK=4, recent=4, len=%d, budget=%d) evicts %d low-score tokens: %s%n%n",
                currentLen, budget, h2oEvict.length, Arrays.toString(h2oEvict));
        attn.close();
    }

    private static void demonstrateCheckpointing() throws Exception {
        System.out.println("--- 5. KV Cache Checkpointing & Disk Serialization ---");
        Path ckptFile = Files.createTempFile("dl4j-kv-ckpt-", ".bin");
        try (PagedKVCache cache = new PagedKVCache(2, 32, 2, 8, 8, DataType.FLOAT, 1.0);
             KVCacheCheckpointManager mgr = new KVCacheCheckpointManager(4)) {

            INDArray k = Nd4j.randn(DataType.FLOAT, 1, 12, 2, 8);
            INDArray v = Nd4j.randn(DataType.FLOAT, 1, 12, 2, 8);
            cache.append(0, k, v);

            String ckptId = mgr.createCheckpoint(cache, 0);
            KVCacheCheckpoint ckpt = mgr.getCheckpoint(ckptId);
            ckpt.saveToDisk(ckptFile);
            KVCacheCheckpoint restored = KVCacheCheckpoint.loadFromDisk(ckptFile);

            System.out.printf("Saved checkpoint %s (%d bytes) -> restored from disk (%d bytes)%n%n",
                    ckptId.substring(0, 8), ckpt.getMemoryBytes(), restored.getMemoryBytes());

            restored.close();
            k.close();
            v.close();
        } finally {
            Files.deleteIfExists(ckptFile);
        }
    }

    private static void demonstrateMlaKvCache() {
        System.out.println("--- 6. Multi-head Latent Attention (MLA) Shared KV Cache ---");
        int batchSize = 1;
        int maxSeqLen = 512;
        int latentDim = 64;
        int ropeHeadDim = 16;
        int numLayers = 8;
        int numKvHeads = 4;
        int headDim = 64;

        try (MLAKVCache mla = new MLAKVCache(batchSize, maxSeqLen, latentDim, ropeHeadDim, numLayers, DataType.FLOAT)) {
            for (int layer = 0; layer < numLayers; layer++) {
                INDArray downProj = Nd4j.randn(DataType.FLOAT, latentDim, 2L * numKvHeads * headDim);
                mla.setLayerWeights(layer, downProj);
            }

            INDArray newLatent = Nd4j.randn(DataType.FLOAT, batchSize, 16, latentDim);
            INDArray newRope = Nd4j.randn(DataType.FLOAT, batchSize, 16, ropeHeadDim);
            mla.append(newLatent, newRope, 0);

            long mlaBytes = mla.getMemoryBytes();
            long standardBytes = mla.getEquivalentStandardMemoryBytes(numKvHeads, headDim);
            double savingsRatio = mla.getMemorySavingsRatio(numKvHeads, headDim);

            System.out.printf("MLA shared cache (%d layers, latentDim=%d, ropeDim=%d): %,d bytes vs standard GQA %,d bytes (%.2fx savings)%n",
                    numLayers, latentDim, ropeHeadDim, mlaBytes, standardBytes, savingsRatio);

            newLatent.close();
            newRope.close();
        }
    }
}
