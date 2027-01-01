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

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.SameDiffOp;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.contract.KernelSpecGraphRewriter;
import org.nd4j.linalg.api.ops.contract.KernelSpecGraphRewriter.RewriteReport;
import org.nd4j.linalg.api.ops.contract.KernelSpecSideLoader;
import org.nd4j.linalg.factory.Nd4j;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.Arrays;
import java.util.Collections;
import java.util.Map;

/**
 * Data-Driven Subgraph Rewrites & Runtime Policy Overrides Example.
 *
 * <p>Demonstrates how JSON v2 bundles can fuse unfused SameDiff subgraphs and adjust
 * runtime execution policies without changing model code or rebuilding DL4J:
 *
 * <ol>
 *   <li><b>Subgraph Fusion ({@code rewrites[]}):</b> Loads a bundle containing both a custom
 *       fused op ({@code example_fused_swish}) and a declarative pattern matching
 *       {@code x * sigmoid(x)}. When {@link SameDiff#output} runs, {@link KernelSpecGraphRewriter}
 *       automatically fuses the 2-op chain into 1 fused op before DSP compilation.</li>
 *   <li><b>Fan-Out &amp; Protected-Output Safety:</b> Shows that internal nodes consumed by
 *       another op or requested as explicit outputs are never elided.</li>
 *   <li><b>Runtime Policy Overrides ({@code policies[]}):</b> Applies a policy pack that sets
 *       {@code allowGraphCapture=false}, {@code forceComputePrecision="F32"}, and
 *       {@code workspaceBudgetMB=2} for targeted ops, and demonstrates fail-closed rejection
 *       of invalid policies.</li>
 * </ol>
 */
public class KernelSpecRewritesAndPoliciesExample {
    private static final Logger log = LoggerFactory.getLogger(KernelSpecRewritesAndPoliciesExample.class);

    private static final String FUSION_BUNDLE_ID = "example-swish-fusion-pack";
    private static final String POLICY_BUNDLE_ID = "example-runtime-policy-pack";

    public static void main(String[] args) {
        log.info("=== KernelSpec Subgraph Rewrites & Runtime Policies Example (backend={}) ===",
                KernelSpecSideLoader.detectCanonicalBackend());

        try {
            runEndToEndSubgraphFusionDemo();
            runRewriteSafetyDemo();
            runRuntimePolicyDemo();
        } finally {
            unloadQuietly(FUSION_BUNDLE_ID);
            unloadQuietly(POLICY_BUNDLE_ID);
            log.info("Cleaned up bundles. Side-loader state: {}", KernelSpecSideLoader.describe());
        }
    }

    private static void unloadQuietly(String bundleId) {
        try {
            KernelSpecSideLoader.unloadBundle(bundleId);
        } catch (IllegalArgumentException ignored) {
            // Bundle was already unloaded
        }
    }

    private static void runEndToEndSubgraphFusionDemo() {
        log.info("--- 1. Declarative Subgraph Rewrite & Fusion ---");

        String fusionPack = "{"
                + "\"schemaVersion\": 2,"
                + "\"bundleId\": \"" + FUSION_BUNDLE_ID + "\","
                + "\"ops\": [{"
                + "  \"name\": \"example_fused_swish\","
                + "  \"category\": \"UNARY_ELEMENTWISE\","
                + "  \"numInputs\": 1,"
                + "  \"dtypes\": [\"F32\", \"F64\", \"F16\", \"BF16\"],"
                + "  \"shapeRule\": \"SAME_AS_INPUT0\","
                + "  \"body\": {"
                + "    \"op\": \"DIV\","
                + "    \"args\": ["
                + "      {\"input\": 0},"
                + "      {\"op\": \"ADD\", \"args\": [{\"const\": 1.0}, {\"op\": \"EXP\", \"args\": [{\"op\": \"NEG\", \"args\": [{\"input\": 0}]}]}]}"
                + "    ]"
                + "  }"
                + "}],"
                + "\"rewrites\": [{"
                + "  \"id\": \"fuse-x-mul-sigmoid-x\","
                + "  \"priority\": 10,"
                + "  \"match\": {"
                + "    \"backend\": \"*\","
                + "    \"dtypes\": [\"F32\", \"F64\"],"
                + "    \"nodes\": ["
                + "      {\"var\": \"s\", \"op\": \"sigmoid\", \"inputs\": [\"$x\"]},"
                + "      {\"var\": \"m\", \"ops\": [\"multiply\", \"mul\"], \"inputs\": [\"$x\", \"s\"]}"
                + "    ],"
                + "    \"root\": \"m\""
                + "  },"
                + "  \"replace\": {"
                + "    \"op\": \"example_fused_swish\","
                + "    \"inputs\": [\"$x\"]"
                + "  }"
                + "}]"
                + "}";

        KernelSpecSideLoader.loadFromJson(fusionPack, "example-fusion-pack");
        log.info("Loaded fusion pack: {}", KernelSpecSideLoader.describe());

        // Build an unfused SameDiff graph: y = x * sigmoid(x)
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 4);
        SDVariable sig = sd.nn.sigmoid("sig", x);
        SDVariable y = x.mul("swish_out", sig);
        log.info("Ops before inference: {}", sd.getOps().size());

        float[] vals = new float[] {-2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f};
        try (INDArray inputArr = Nd4j.create(vals, new long[] {2, 4})) {
            Map<String, INDArray> outMap = sd.output(Collections.singletonMap("x", inputArr), y.name());
            try (INDArray actual = outMap.get(y.name())) {
                log.info("Ops after automatic inference rewrite: {}", sd.getOps().size());
                for (SameDiffOp op : sd.getOps().values()) {
                    log.info("  Active graph op: {} (outputs={})", op.getOp().opName(), op.getOutputsOfOp());
                }
                if (sd.getOps().size() != 1) {
                    throw new IllegalStateException("Expected 2-op chain to fuse into 1 op");
                }
                float[] got = actual.reshape(vals.length).toFloatVector();
                for (int i = 0; i < vals.length; i++) {
                    double expected = vals[i] / (1.0 + Math.exp(-vals[i]));
                    if (Math.abs(expected - got[i]) > 1e-4) {
                        throw new IllegalStateException("Fused swish mismatch at " + i);
                    }
                }
                log.info("Fused output verified against analytical swish: {}", actual);
            }
        }
    }

    private static void runRewriteSafetyDemo() {
        log.info("--- 2. External Fan-Out & Protected-Output Safety ---");

        // Case A: internal node 'sig' has another consumer ('extra') -> must NOT elide 'sig'
        SameDiff sdFanout = SameDiff.create();
        SDVariable x1 = sdFanout.placeHolder("x", DataType.FLOAT, 4);
        SDVariable sig1 = sdFanout.nn.sigmoid("sig", x1);
        SDVariable prod1 = x1.mul("prod", sig1);
        SDVariable extra1 = sig1.add("extra", 1.0);

        RewriteReport fanoutReport = KernelSpecGraphRewriter.apply(
                sdFanout, Arrays.asList(prod1.name(), extra1.name()));
        log.info("External fan-out graph: applied={} (expected 0), ops={}",
                fanoutReport.getAppliedCount(), sdFanout.getOps().size());

        // Case B: internal node 'sig' is requested directly in protectedOutputs -> must NOT elide 'sig'
        SameDiff sdProt = SameDiff.create();
        SDVariable x2 = sdProt.placeHolder("x", DataType.FLOAT, 4);
        SDVariable sig2 = sdProt.nn.sigmoid("sig", x2);
        SDVariable prod2 = x2.mul("prod", sig2);

        RewriteReport protReport = KernelSpecGraphRewriter.apply(
                sdProt, Arrays.asList(sig2.name(), prod2.name()));
        log.info("Protected intermediate graph: applied={} (expected 0), ops={}",
                protReport.getAppliedCount(), sdProt.getOps().size());

        // Case C: only 'prod' requested -> safe to fuse
        RewriteReport safeReport = KernelSpecGraphRewriter.apply(
                sdProt, Collections.singletonList(prod2.name()));
        log.info("Root-only requested graph: applied={} (expected 1), ops={}",
                safeReport.getAppliedCount(), sdProt.getOps().size());

        KernelSpecSideLoader.unloadBundle(FUSION_BUNDLE_ID);
    }

    private static void runRuntimePolicyDemo() {
        log.info("--- 3. Runtime Policy Overrides (Capture Deny, Precision Floor, Workspace Budget) ---");

        String policyPack = "{"
                + "\"schemaVersion\": 2,"
                + "\"bundleId\": \"" + POLICY_BUNDLE_ID + "\","
                + "\"policies\": [{"
                + "  \"id\": \"safe-tanh-policy\","
                + "  \"match\": {\"backend\": \"*\", \"op\": \"tanh\"},"
                + "  \"policy\": {"
                + "    \"allowGraphCapture\": false,"
                + "    \"forceComputePrecision\": \"F32\","
                + "    \"workspaceBudgetMB\": 2"
                + "  }"
                + "}]"
                + "}";

        KernelSpecSideLoader.loadFromJson(policyPack, "example-policy-pack");
        log.info("Loaded runtime policy pack: {}", KernelSpecSideLoader.describe());

        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 4);
        SDVariable y = sd.math.tanh("y", x);

        float[] vals = new float[] {-1.5f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, -2.0f};
        try (INDArray arr = Nd4j.create(vals, new long[] {2, 4})) {
            Map<String, INDArray> outMap = sd.output(Collections.singletonMap("x", arr), y.name());
            try (INDArray out = outMap.get(y.name())) {
                float[] got = out.reshape(vals.length).toFloatVector();
                for (int i = 0; i < vals.length; i++) {
                    if (Math.abs(Math.tanh(vals[i]) - got[i]) > 1e-4) {
                        throw new IllegalStateException("tanh mismatch under runtime policy at " + i);
                    }
                }
                log.info("tanh output under runtime policy verified: {}", out);
            }
        }

        // Demonstrate fail-closed validation: narrowing/unsupported precision values are rejected atomically
        String invalidPolicy = "{"
                + "\"schemaVersion\": 2,"
                + "\"bundleId\": \"invalid-policy-demo\","
                + "\"policies\": [{\"id\": \"bad-prec\", \"policy\": {\"forceComputePrecision\": \"INT4\"}}]"
                + "}";
        try {
            KernelSpecSideLoader.loadFromJson(invalidPolicy, "invalid-policy-demo");
            throw new IllegalStateException("Expected invalid precision policy to be rejected");
        } catch (IllegalArgumentException expected) {
            log.info("Invalid precision policy rejected fail-closed as expected: {}", expected.getMessage());
        }
    }
}
