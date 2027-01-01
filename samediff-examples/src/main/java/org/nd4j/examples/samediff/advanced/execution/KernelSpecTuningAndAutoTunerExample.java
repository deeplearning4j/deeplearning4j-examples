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

package org.nd4j.examples.samediff.advanced.execution;

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.contract.KernelSpecAutoTuner;
import org.nd4j.linalg.api.ops.contract.KernelSpecAutoTuner.AutoTuneReport;
import org.nd4j.linalg.api.ops.contract.KernelSpecAutoTuner.CandidateConfig;
import org.nd4j.linalg.api.ops.contract.KernelSpecBenchmarkReport;
import org.nd4j.linalg.api.ops.contract.KernelSpecPackProvider;
import org.nd4j.linalg.api.ops.contract.KernelSpecSideLoader;
import org.nd4j.linalg.api.ops.contract.KernelSpecTester;
import org.nd4j.linalg.factory.Nd4j;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.List;

/**
 * Per-Backend Tuning Packs & Verify-First Auto-Tuning Example.
 *
 * <p>Demonstrates how to optimize compiled kernels for a specific target device without
 * modifying or recompiling DL4J:
 *
 * <ol>
 *   <li>Captures golden outputs for a representative workload using
 *       {@link KernelSpecAutoTuner#exportStarterPack}.</li>
 *   <li>Generates backend-appropriate candidate schedules via
 *       {@link KernelSpecAutoTuner#defaultSearchSpace(String, String, boolean)}.</li>
 *   <li>Runs a verify-first auto-tuning sweep via {@link KernelSpecAutoTuner#autoTune},
 *       rejecting any candidate that fails numerical parity and emitting a ready-to-deploy
 *       JSON v2 tuning pack with its SHA-256 digest.</li>
 *   <li>Validates compatibility filtering via
 *       {@link KernelSpecSideLoader#checkCompatibility(String, String)} and runs a
 *       verify-then-benchmark comparison via {@link KernelSpecTester#benchmarkAndVerify}.</li>
 * </ol>
 *
 * <p>The emitted JSON pack can be dropped directly into {@code ~/.nd4j/kernelspecs/},
 * passed via {@code -Dnd4j.kernelspec.path=...}, or packaged in a zero-code SPI JAR
 * implementing {@link KernelSpecPackProvider}.
 */
public class KernelSpecTuningAndAutoTunerExample {
    private static final Logger log = LoggerFactory.getLogger(KernelSpecTuningAndAutoTunerExample.class);

    private static final String BUNDLE_ID = "example-silu-autotune";

    public static void main(String[] args) {
        String activeBackend = KernelSpecSideLoader.detectCanonicalBackend();
        log.info("=== KernelSpec Tuning Pack & Auto-Tuner Example (backend={}) ===", activeBackend);

        try (INDArray sampleInput = Nd4j.linspace(DataType.FLOAT, -3.0, 3.0, 256).reshape(16, 16)) {
            // 1. Export a JSON v2 starter pack with captured golden outputs for 'silu'
            String starterPackJson = KernelSpecAutoTuner.exportStarterPack(
                    BUNDLE_ID,
                    "silu",
                    "silu_16x16_f32",
                    new INDArray[] {sampleInput},
                    new double[0],
                    new long[0],
                    new boolean[0],
                    1e-4,
                    1e-4);

            log.info("Exported starter pack ({} chars) for backend '{}'",
                    starterPackJson.length(), activeBackend);

            // 2. Build a concise candidate search space for the active backend (CPU, CUDA, or Vulkan)
            List<CandidateConfig> allCandidates = KernelSpecAutoTuner.defaultSearchSpace(
                    activeBackend, "silu", false);
            int limit = Math.min(3, allCandidates.size());
            List<CandidateConfig> candidates = allCandidates.subList(0, limit);
            log.info("Sweeping {} candidate schedules (out of {} default candidates)...",
                    candidates.size(), allCandidates.size());

            // 3. Run verify-first auto-tuning: every candidate must pass numerical parity
            //    before its median latency is eligible to win
            AutoTuneReport tuneReport = KernelSpecAutoTuner.autoTune(starterPackJson, candidates, 1, 3);
            log.info("Auto-tune results:\n{}", tuneReport.format());

            if (!tuneReport.hasVerifiedWinner()) {
                throw new IllegalStateException("Expected at least one verified tuning candidate");
            }

            String winningPackJson = tuneReport.getBestPackJson();
            String winningSha256 = tuneReport.getBestPackSha256();
            log.info("Winning JSON v2 tuning pack (sha256={}):\n{}", winningSha256, winningPackJson);

            // 4. Verify backend compatibility metadata and pin via SHA-256
            String incompatReason = KernelSpecSideLoader.checkCompatibility(winningPackJson, activeBackend);
            if (incompatReason != null && !incompatReason.isEmpty()) {
                throw new IllegalStateException("Winning pack unexpectedly incompatible: " + incompatReason);
            }

            KernelSpecSideLoader.loadFromJsonWithSha256(winningPackJson, winningSha256, "autotuned-winner");
            log.info("Loaded winning pack. Side-loader state: {}", KernelSpecSideLoader.describe());

            // 5. Run verify-then-benchmark on a custom hardware-targeted tuning bundle
            float[] benchInputs = new float[] {-2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f};
            StringBuilder expectedSilu = new StringBuilder();
            for (int i = 0; i < benchInputs.length; i++) {
                double v = benchInputs[i];
                double y = v / (1.0 + Math.exp(-v));
                if (i > 0) {
                    expectedSilu.append(", ");
                }
                expectedSilu.append(y);
            }

            String manualPack = "{"
                    + "\"schemaVersion\": 2,"
                    + "\"bundleId\": \"example-manual-tuning-pack\","
                    + "\"compatibility\": {\"backends\": [\"" + activeBackend + "\"], \"minDl4jVersion\": \"1.0.0\"},"
                    + "\"tunings\": [{"
                    + "  \"id\": \"silu-workgroup-rule\","
                    + "  \"priority\": 10,"
                    + "  \"match\": {\"backend\": \"" + activeBackend + "\", \"op\": \"silu\", \"dtype\": [\"F32\"]},"
                    + "  \"schedule\": {\"preferredWorkgroupSize\": 128, \"positionsPerProgram\": 1},"
                    + "  \"vulkan\": {\"preferredWorkgroupSize\": 128, \"vecWidth\": 4},"
                    + "  \"cuda\": {\"blockSize\": 128, \"numWarps\": 4}"
                    + "}],"
                    + "\"tests\": [{"
                    + "  \"op\": \"silu\","
                    + "  \"name\": \"silu_2x4\","
                    + "  \"dtype\": \"F32\","
                    + "  \"inputs\": [{\"shape\": [2, 4], \"dtype\": \"F32\", "
                    + "    \"data\": [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]}],"
                    + "  \"tArgs\": [], \"iArgs\": [], \"bArgs\": [],"
                    + "  \"expectedOutputs\": [{\"shape\": [2, 4], \"dtype\": \"F32\", "
                    + "    \"data\": [" + expectedSilu + "]}],"
                    + "  \"atol\": 1e-4, \"rtol\": 1e-4,"
                    + "  \"checkLayouts\": false, \"checkSameDiff\": true"
                    + "}]"
                    + "}";

            KernelSpecBenchmarkReport benchReport = KernelSpecTester.benchmarkAndVerify(manualPack, 1, 3);
            log.info("Benchmark & verify report:\n{}", benchReport.format());
            if (!benchReport.isPassed()) {
                throw new IllegalStateException("Manual tuning pack verification failed");
            }
        } finally {
            unloadQuietly(BUNDLE_ID + "-tuned");
            unloadQuietly("example-manual-tuning-pack");
            log.info("Cleaned up tuning packs. Side-loader state: {}", KernelSpecSideLoader.describe());
        }
    }

    private static void unloadQuietly(String bundleId) {
        try {
            KernelSpecSideLoader.unloadBundle(bundleId);
        } catch (IllegalArgumentException ignored) {
            // Pack was not currently registered
        }
    }
}
