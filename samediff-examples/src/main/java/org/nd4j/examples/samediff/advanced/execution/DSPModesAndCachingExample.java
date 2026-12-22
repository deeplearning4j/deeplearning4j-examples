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

package org.nd4j.examples.samediff.advanced.execution;

import org.eclipse.deeplearning4j.model.benchmark.BenchmarkConfig;
import org.eclipse.deeplearning4j.model.benchmark.BenchmarkConfigApplier;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspCompilationMode;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanDiskCache;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlan;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.DiskCaches;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Stream;

/**
 * DSP Mode Comparisons &amp; End-to-End DSP Caching Guide.
 *
 * <p>Provides a side-by-side live benchmark and accuracy table across applicable
 * {@link GraphExecutionMode} and {@link DspCompilationMode} configurations on the
 * active ND4J backend, followed by a complete, runnable walkthrough of every DSP
 * caching layer:</p>
 *
 * <ol>
 *   <li><b>Live DSP Mode Comparison Matrix</b>: compares {@code SLOT_BY_SLOT} baseline
 *       (via {@link BenchmarkConfigApplier}), {@code AUTO}, {@code PORTABLE_REPLAY},
 *       {@code EMULATED_REPLAY}, backend-specific strict/JIT modes ({@code ONEDNN} /
 *       {@code OPENVINO} on CPU; {@code CUDA_GRAPHS} / {@code PTX_JIT} / {@code NVRTC_JIT} /
 *       {@code TRITON} on CUDA; {@code VULKAN} / {@code METAL} / {@code LEVEL_ZERO} on
 *       those backends), plus {@code SHAPE_INFERENCE_ONLY} and {@link DspCompilationMode}
 *       profiles ({@code REDUCE_OVERHEAD}, {@code SPLIT_STITCH}, {@code MAX_AUTOTUNE}).</li>
 *   <li><b>On-Disk DSP Plan Cache ({@link DspPlanDiskCache})</b>: isolated cold-compile →
 *       disk-store → warm-load cache hit round-trip in a temporary directory, model-identity
 *       lookup, {@code forceRecompile} bypass, explicit {@code invalidate(hash)}, and
 *       pre-compiled {@code overrideDir} / {@link DspHandle#setArtifactPolicy}.</li>
 *   <li><b>In-Memory Shape-Keyed Plan Cache &amp; Native Replay Cache</b>: alternating
 *       multiple batch sizes on one {@link SameDiff} instance without clearing the plan
 *       cache, plus live {@link DspHandle#replayCacheHits()}, {@link DspHandle#replayCacheMisses()},
 *       and {@link DspHandle#backendCacheStats()} telemetry.</li>
 *   <li><b>Unified Persistent Disk Cache Inventory ({@link DiskCaches})</b>: reports every
 *       Java + native cache tier and demonstrates safe stale-entry purging.</li>
 * </ol>
 *
 * <p>Run with:
 * <pre>
 *   cd samediff-examples
 *   mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.advanced.execution.DSPModesAndCachingExample"
 * </pre>
 */
public class DSPModesAndCachingExample {

    private static final int DIM_IN = 128;
    private static final int DIM_HIDDEN = 256;
    private static final int DIM_OUT = 32;
    private static final int BATCH = 16;
    private static final int WARMUP_ITERS = 6;
    private static final int BENCH_ITERS = 25;

    private static final class ModeResult {
        final String label;
        final double coldMs;
        final double steadyMs;
        final double maxDiff;
        final int planPhase;
        final int segments;
        final String backends;
        final String note;

        ModeResult(String label, double coldMs, double steadyMs, double maxDiff,
                   int planPhase, int segments, String backends, String note) {
            this.label = label;
            this.coldMs = coldMs;
            this.steadyMs = steadyMs;
            this.maxDiff = maxDiff;
            this.planPhase = planPhase;
            this.segments = segments;
            this.backends = backends;
            this.note = note;
        }
    }

    public static void main(String[] args) throws Exception {
        Nd4j.getRandom().setSeed(42);
        String backendName = Nd4j.getBackend().getClass().getSimpleName();
        System.out.println("=== DSP Mode Comparisons & Caching Guide (active backend: " + backendName + ") ===\n");

        // Shared deterministic weights and input so every mode computes the exact same math
        INDArray w1 = Nd4j.randn(DataType.FLOAT, DIM_IN, DIM_HIDDEN).muli(0.05);
        INDArray b1 = Nd4j.zeros(DataType.FLOAT, DIM_HIDDEN);
        INDArray w2 = Nd4j.randn(DataType.FLOAT, DIM_HIDDEN, DIM_HIDDEN).muli(0.05);
        INDArray b2 = Nd4j.zeros(DataType.FLOAT, DIM_HIDDEN);
        INDArray w3 = Nd4j.randn(DataType.FLOAT, DIM_HIDDEN, DIM_OUT).muli(0.05);
        INDArray b3 = Nd4j.zeros(DataType.FLOAT, DIM_OUT);
        INDArray fixedInput = Nd4j.randn(DataType.FLOAT, BATCH, DIM_IN);

        try {
            demonstrateModeComparisons(backendName, w1, b1, w2, b2, w3, b3, fixedInput);
            demonstrateDiskPlanCache(w1, b1, w2, b2, w3, b3, fixedInput);
            demonstrateInMemoryAndReplayCache(w1, b1, w2, b2, w3, b3);
            demonstrateUnifiedDiskCachesReport();
        } finally {
            w1.close();
            b1.close();
            w2.close();
            b2.close();
            w3.close();
            b3.close();
            fixedInput.close();
        }

        System.out.println("\nDSP Mode Comparisons & Caching Guide completed successfully.");
    }

    // =========================================================================
    // 1. Live Side-by-Side DSP Mode Comparison Matrix
    // =========================================================================

    private static void demonstrateModeComparisons(
            String backendName,
            INDArray w1, INDArray b1, INDArray w2, INDArray b2, INDArray w3, INDArray b3,
            INDArray fixedInput) {

        System.out.println("--- 1. Live Side-by-Side DSP Mode Comparison ---");
        Map<String, INDArray> ph = Collections.singletonMap("input", fixedInput);

        // Baseline: SLOT_BY_SLOT via BenchmarkConfigApplier (always reset to AUTO in finally)
        SameDiff sdBaseline = buildMlpGraph(w1, b1, w2, b2, w3, b3);
        BenchmarkConfig autoReset = BenchmarkConfig.create("AUTO").executionMode(GraphExecutionMode.AUTO);
        INDArray refOutput;
        ModeResult baselineResult;
        BenchmarkConfigApplier.apply(BenchmarkConfig.cpuSlotBySlot());
        try {
            long t0 = System.nanoTime();
            refOutput = sdBaseline.outputSingle(ph, "output").dup();
            double coldMs = (System.nanoTime() - t0) / 1e6;
            for (int i = 0; i < WARMUP_ITERS; i++) {
                sdBaseline.outputSingle(ph, "output");
            }
            long tStart = System.nanoTime();
            for (int i = 0; i < BENCH_ITERS; i++) {
                sdBaseline.outputSingle(ph, "output");
            }
            double steadyMs = (System.nanoTime() - tStart) / 1e6 / BENCH_ITERS;
            baselineResult = new ModeResult(
                    "SLOT_BY_SLOT", coldMs, steadyMs, 0.0, 0,
                    sdBaseline.dsp().isCompiled() ? sdBaseline.dsp().numSegments() : 0,
                    "slot_by_slot", "baseline");
        } finally {
            BenchmarkConfigApplier.apply(autoReset);
        }

        List<ModeResult> results = new ArrayList<>();
        results.add(baselineResult);

        // Build list of GraphExecutionModes relevant to the active ND4J backend
        String lowerBackend = backendName.toLowerCase();
        List<GraphExecutionMode> modesToTest = new ArrayList<>();
        modesToTest.add(GraphExecutionMode.AUTO);
        modesToTest.add(GraphExecutionMode.PORTABLE_REPLAY);
        modesToTest.add(GraphExecutionMode.EMULATED_REPLAY);

        if (lowerBackend.contains("cuda")) {
            modesToTest.add(GraphExecutionMode.CUDA_GRAPHS);
            modesToTest.add(GraphExecutionMode.PTX_JIT);
            modesToTest.add(GraphExecutionMode.NVRTC_JIT);
            modesToTest.add(GraphExecutionMode.TRITON);
        } else if (lowerBackend.contains("vulkan")) {
            modesToTest.add(GraphExecutionMode.VULKAN);
        } else if (lowerBackend.contains("metal")) {
            modesToTest.add(GraphExecutionMode.METAL);
        } else if (lowerBackend.contains("levelzero")) {
            modesToTest.add(GraphExecutionMode.LEVEL_ZERO);
        } else {
            // CPU backend: compare strict oneDNN Graph, OpenVINO, and Triton CPU if compiled in
            modesToTest.add(GraphExecutionMode.ONEDNN);
            modesToTest.add(GraphExecutionMode.OPENVINO);
            modesToTest.add(GraphExecutionMode.TRITON);
        }

        String availableBackendsJson = null;
        for (GraphExecutionMode mode : modesToTest) {
            SameDiff sd = buildMlpGraph(w1, b1, w2, b2, w3, b3);
            sd.setGraphExecutionMode(mode);
            ModeResult r = benchmarkMode(mode.name(), sd, ph, refOutput);
            results.add(r);
            if (availableBackendsJson == null && sd.dsp().isCompiled()) {
                availableBackendsJson = sd.dsp().availableBackends();
            }
        }

        // Also compare the 3 DspCompilationMode profiles
        // Note: REDUCE_OVERHEAD selects PTX_JIT (CUDA-only fast-compile path); SPLIT_STITCH and
        // MAX_AUTOTUNE select TRITON (runs on CUDA Triton or Triton CPU).
        boolean isCuda = lowerBackend.contains("cuda");
        for (DspCompilationMode profile : DspCompilationMode.values()) {
            String label = "PROFILE/" + profile.name();
            if (profile == DspCompilationMode.REDUCE_OVERHEAD && !isCuda) {
                results.add(new ModeResult(label, -1, -1, -1, -1, 0, "",
                        "CUDA-only (maps to PTX_JIT fast-compile path)"));
                continue;
            }
            SameDiff sd = buildMlpGraph(w1, b1, w2, b2, w3, b3);
            sd.setDspCompilationMode(profile);
            results.add(benchmarkMode(label, sd, ph, refOutput));
        }

        // Demonstrate SHAPE_INFERENCE_ONLY (propagates output shapes with zero kernel compute)
        SameDiff sdShape = buildMlpGraph(w1, b1, w2, b2, w3, b3);
        sdShape.setGraphExecutionMode(GraphExecutionMode.SHAPE_INFERENCE_ONLY);
        long tShape0 = System.nanoTime();
        INDArray shapeOnlyOut = sdShape.outputSingle(ph, "output");
        double shapeMs = (System.nanoTime() - tShape0) / 1e6;

        System.out.printf("  %-22s %9s %11s %8s %10s %5s %4s  %s%n",
                "Mode", "Cold(ms)", "Steady(ms)", "Speedup", "MaxDiff", "Phase", "Segs", "Resolved Backend / Note");
        System.out.println("  " + "-".repeat(102));
        for (ModeResult r : results) {
            if (r.steadyMs < 0) {
                System.out.printf("  %-22s %9s %11s %8s %10s %5s %4s  %s%n",
                        r.label, "-", "-", "-", "-", "-", "-", r.note);
            } else {
                double speedup = baselineResult.steadyMs / Math.max(r.steadyMs, 1e-6);
                System.out.printf("  %-22s %9.2f %11.3f %7.2fx %10.2e %5d %4d  %s%n",
                        r.label, r.coldMs, r.steadyMs, speedup, r.maxDiff, r.planPhase, r.segments,
                        r.backends.isEmpty() ? r.note : r.backends);
            }
        }
        System.out.printf("  %-22s %9.2f %11s %8s %10s %5s %4s  shape=%s (no kernel compute)%n",
                "SHAPE_INFERENCE_ONLY", shapeMs, "-", "-", "n/a", "-", "-",
                Arrays.toString(shapeOnlyOut.shape()));

        if (availableBackendsJson != null) {
            System.out.println("  Available native DSP backends on this host: " + availableBackendsJson);
        }
        System.out.println("  Phase legend: 0=SLOT_BY_SLOT, 1=SHAPES_FROZEN, 2=REPLAYING\n");
        refOutput.close();
    }

    private static ModeResult benchmarkMode(String label, SameDiff sd, Map<String, INDArray> ph, INDArray refOutput) {
        try {
            long t0 = System.nanoTime();
            INDArray first = sd.outputSingle(ph, "output");
            double coldMs = (System.nanoTime() - t0) / 1e6;

            for (int i = 0; i < WARMUP_ITERS; i++) {
                sd.outputSingle(ph, "output");
            }
            long tStart = System.nanoTime();
            INDArray last = first;
            for (int i = 0; i < BENCH_ITERS; i++) {
                last = sd.outputSingle(ph, "output");
            }
            double steadyMs = (System.nanoTime() - tStart) / 1e6 / BENCH_ITERS;
            double maxDiff = Transforms.abs(last.sub(refOutput)).maxNumber().doubleValue();

            DspHandle dsp = sd.dsp();
            int phase = dsp.isCompiled() ? dsp.planPhase() : -1;
            int segs = dsp.isCompiled() ? dsp.numSegments() : 0;
            String segBackends = summarizeSegmentBackends(dsp);
            return new ModeResult(label, coldMs, steadyMs, maxDiff, phase, segs, segBackends, "ok");
        } catch (Throwable t) {
            String msg = t.getMessage();
            if (msg != null && msg.length() > 55) {
                msg = msg.substring(0, 55) + "...";
            }
            return new ModeResult(label, -1, -1, -1, -1, 0, "", "unavailable: " + msg);
        }
    }

    private static String summarizeSegmentBackends(DspHandle dsp) {
        if (!dsp.isCompiled() || dsp.numSegments() == 0) {
            return "";
        }
        Map<String, Integer> counts = new HashMap<>();
        for (int s = 0; s < dsp.numSegments(); s++) {
            String name = dsp.segmentBackendName(s);
            if (name == null || name.isEmpty()) {
                name = dsp.segmentCompiledBackend(s);
            }
            if (name == null || name.isEmpty()) {
                name = "default";
            }
            counts.merge(name, 1, Integer::sum);
        }
        return counts.toString();
    }

    // =========================================================================
    // 2. End-to-End On-Disk DSP Plan Cache (Cold -> Warm Hit -> Invalidate)
    // =========================================================================

    private static void demonstrateDiskPlanCache(
            INDArray w1, INDArray b1, INDArray w2, INDArray b2, INDArray w3, INDArray b3,
            INDArray fixedInput) throws IOException {

        System.out.println("--- 2. On-Disk DSP Plan Cache (Cold -> Warm Hit -> Invalidate) ---");

        // Isolate the cache directory inside a temp directory so this example never touches ~/.kompile/cache/dsp
        Path tempCacheDir = Files.createTempDirectory("dl4j-dsp-plan-cache-");
        Path tempOverrideDir = Files.createTempDirectory("dl4j-dsp-override-");
        String prevDiskDir = System.getProperty(ND4JSystemProperties.DSP_PLAN_CACHE_DISK_DIR);
        String prevOverrideDir = System.getProperty(ND4JSystemProperties.DSP_PLAN_CACHE_OVERRIDE_DIR);
        String prevDiskEnabled = System.getProperty(ND4JSystemProperties.DSP_PLAN_CACHE_DISK_ENABLED);
        String prevForce = System.getProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE);

        try {
            System.setProperty(ND4JSystemProperties.DSP_PLAN_CACHE_DISK_ENABLED, "true");
            System.setProperty(ND4JSystemProperties.DSP_PLAN_CACHE_DISK_DIR, tempCacheDir.toString());
            System.setProperty(ND4JSystemProperties.DSP_PLAN_CACHE_OVERRIDE_DIR, tempOverrideDir.toString());
            System.setProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE, "false");

            Map<String, INDArray> ph = Collections.singletonMap("input", fixedInput);
            Set<String> outputs = Collections.singleton("output");

            // Step A: Cold run on fresh SameDiff instance #1 (compiles plan & writes dsp_<hash>.bin + .meta)
            SameDiff sdCold = buildMlpGraph(w1, b1, w2, b2, w3, b3);
            long tCold0 = System.nanoTime();
            INDArray coldOut = sdCold.outputSingle(ph, "output").dup();
            double coldMs = (System.nanoTime() - tCold0) / 1e6;

            DynamicShapePlan plan = sdCold.compileDynamicShapePlan("output");
            byte[] serialized = plan.serialize();
            long structureHash = DynamicShapePlan.computeStructureHash(serialized);
            long identityHash = DspPlanDiskCache.computeModelIdentityHash(
                    outputs, plan.getExternalInputKeys(), plan.getSlots());

            // Ensure plan + identity index are persisted (normally written automatically by DSP auto-compile)
            if (!DspPlanDiskCache.exists(structureHash)) {
                DspPlanDiskCache.store(structureHash, serialized,
                        plan.getSlots().length, plan.getExternalInputKeys().length, 1, "output");
                DspPlanDiskCache.storeModelIdentityIndex(
                        outputs, plan.getExternalInputKeys(), plan.getSlots(), structureHash);
            }

            List<String> cachedHashes = DspPlanDiskCache.listCachedHashes();
            byte[] hitByHash = DspPlanDiskCache.tryLoadByHash(structureHash);
            byte[] hitByIdentity = DspPlanDiskCache.tryLoadByModelIdentity(
                    outputs, plan.getExternalInputKeys(), plan.getSlots());

            System.out.printf("  Cache dir:         %s (enabled=%s)%n",
                    DspPlanDiskCache.getCacheDir(), DspPlanDiskCache.isEnabled());
            System.out.printf("  Cold compile+exec: %.2f ms (slots=%d, serialized=%d bytes)%n",
                    coldMs, plan.getSlots().length, serialized.length);
            System.out.printf("  Disk cache state:  entries=%d, structureHash=0x%016x, identityHash=0x%016x%n",
                    cachedHashes.size(), structureHash, identityHash);
            System.out.printf("  Lookup verify:     byHash=%s (%d bytes), byModelIdentity=%s (%d bytes)%n",
                    hitByHash != null, hitByHash != null ? hitByHash.length : 0,
                    hitByIdentity != null, hitByIdentity != null ? hitByIdentity.length : 0);

            // Step B: Warm run on brand-new SameDiff instance #2 with identical topology
            SameDiff sdWarm = buildMlpGraph(w1, b1, w2, b2, w3, b3);
            long tWarm0 = System.nanoTime();
            INDArray warmOut = sdWarm.outputSingle(ph, "output");
            double warmMs = (System.nanoTime() - tWarm0) / 1e6;
            double diff = Transforms.abs(coldOut.sub(warmOut)).maxNumber().doubleValue();
            System.out.printf("  Warm fresh graph:  %.2f ms, maxDiff vs cold=%.2e%n", warmMs, diff);

            // Step C: Force-recompile bypass vs normal hit
            System.setProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE, "true");
            byte[] bypassed = DspPlanDiskCache.tryLoadByHash(structureHash);
            System.out.printf("  forceRecompile=true: tryLoadByHash returned %s (read bypassed)%n",
                    bypassed == null ? "null" : bypassed.length + " bytes");
            System.setProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE, "false");

            // Step D: Explicit invalidation
            DspPlanDiskCache.invalidate(structureHash);
            System.out.printf("  After invalidate(0x%016x): exists=%s%n",
                    structureHash, DspPlanDiskCache.exists(structureHash));

            // Step E: Pre-compiled AOT / override deployment reference
            System.out.println("  Production pre-compiled deployment options:");
            System.out.println("    1) -D" + ND4JSystemProperties.DSP_PLAN_CACHE_OVERRIDE_DIR
                    + "=/readonly/precompiled/plans (checked before diskDir, never written to)");
            System.out.println("    2) dsp.setArtifactPolicy(false, artifactBundleDir, null) for bundle-only AOT serving\n");

            coldOut.close();
        } finally {
            restoreProperty(ND4JSystemProperties.DSP_PLAN_CACHE_DISK_DIR, prevDiskDir);
            restoreProperty(ND4JSystemProperties.DSP_PLAN_CACHE_OVERRIDE_DIR, prevOverrideDir);
            restoreProperty(ND4JSystemProperties.DSP_PLAN_CACHE_DISK_ENABLED, prevDiskEnabled);
            restoreProperty(ND4JSystemProperties.DSP_PLAN_CACHE_FORCE_RECOMPILE, prevForce);
            deleteRecursively(tempCacheDir);
            deleteRecursively(tempOverrideDir);
        }
    }

    // =========================================================================
    // 3. In-Memory Shape-Keyed Plan Cache & Native Replay Cache Telemetry
    // =========================================================================

    private static void demonstrateInMemoryAndReplayCache(
            INDArray w1, INDArray b1, INDArray w2, INDArray b2, INDArray w3, INDArray b3) {

        System.out.println("--- 3. In-Memory Shape-Keyed Plan Cache & Native Replay Cache ---");
        SameDiff sd = buildMlpGraph(w1, b1, w2, b2, w3, b3);
        INDArray batch4 = Nd4j.randn(DataType.FLOAT, 4, DIM_IN);
        INDArray batch16 = Nd4j.randn(DataType.FLOAT, 16, DIM_IN);

        try {
            // Warm two distinct batch shapes — DSP caches one compiled plan per shape key automatically.
            // Never call clearDynamicShapePlanCache() between shapes of the same model.
            for (int i = 0; i < 4; i++) {
                sd.outputSingle(Collections.singletonMap("input", batch4), "output");
                sd.outputSingle(Collections.singletonMap("input", batch16), "output");
            }

            DspHandle dsp = sd.dsp();
            System.out.printf("  Shape-keyed plans active: compiled=%s, planPhase=%d, executeCount=%d, totalGraphReplays=%d%n",
                    dsp.isCompiled(), dsp.planPhase(), dsp.executeCount(), dsp.totalGraphReplays());
            System.out.printf("  Native replay cache: enabled=%s, hits=%d, misses=%d%n",
                    dsp.isReplayCacheEnabled(), dsp.replayCacheHits(), dsp.replayCacheMisses());
            System.out.println("  Backend cache stats: " + dsp.backendCacheStats());
            System.out.println("  In-memory plan cache sizing properties:");
            System.out.println("    -D" + ND4JSystemProperties.DSP_PLAN_CACHE_MAX_PLANS + "=<N>           (max cached shape plans)");
            System.out.println("    -D" + ND4JSystemProperties.DSP_PLAN_CACHE_BUDGET_FRACTION + "=<0..1>  (memory budget cap)\n");
        } finally {
            batch4.close();
            batch16.close();
        }
    }

    // =========================================================================
    // 4. Unified Persistent Disk Cache Report & Stale-Entry Purge (DiskCaches)
    // =========================================================================

    private static void demonstrateUnifiedDiskCachesReport() {
        System.out.println("--- 4. Unified Persistent Disk Caches Report (DiskCaches) ---");
        System.out.print(DiskCaches.formatReport(5));
        System.out.println("  Safe maintenance: DiskCaches.purge(DiskCaches.ALL, DiskCaches.SCOPE_STALE, null)");
        System.out.println("  CLI equivalent:   java -cp ... org.nd4j.linalg.factory.DiskCaches report 10");
        System.out.println("                    java -cp ... org.nd4j.linalg.factory.DiskCaches purge all stale");
    }

    private static SameDiff buildMlpGraph(
            INDArray w1, INDArray b1, INDArray w2, INDArray b2, INDArray w3, INDArray b3) {
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, -1, DIM_IN);
        SDVariable vW1 = sd.var("w1", w1.dup());
        SDVariable vB1 = sd.var("b1", b1.dup());
        SDVariable vW2 = sd.var("w2", w2.dup());
        SDVariable vB2 = sd.var("b2", b2.dup());
        SDVariable vW3 = sd.var("w3", w3.dup());
        SDVariable vB3 = sd.var("b3", b3.dup());

        SDVariable h1 = sd.nn.relu(input.mmul(vW1).add(vB1), 0.0);
        SDVariable h2 = sd.nn.relu(h1.mmul(vW2).add(vB2), 0.0);
        SDVariable logits = h2.mmul(vW3).add(vB3);
        sd.nn.softmax("output", logits, -1);
        return sd;
    }

    private static void restoreProperty(String key, String previousValue) {
        if (previousValue == null) {
            System.clearProperty(key);
        } else {
            System.setProperty(key, previousValue);
        }
    }

    private static void deleteRecursively(Path root) throws IOException {
        if (root == null || !Files.exists(root)) {
            return;
        }
        try (Stream<Path> walk = Files.walk(root)) {
            walk.sorted((a, b) -> b.compareTo(a)).forEach(path -> {
                try {
                    Files.deleteIfExists(path);
                } catch (IOException ignored) {
                    // Best-effort cleanup of temp cache directory
                }
            });
        }
    }
}
