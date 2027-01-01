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

package org.deeplearning4j.modelimportexamples.keras.advanced.layertypes;

import org.deeplearning4j.nn.conf.ComputationGraphConfiguration;
import org.deeplearning4j.nn.conf.ConvolutionMode;
import org.deeplearning4j.nn.conf.NeuralNetConfiguration;
import org.deeplearning4j.nn.conf.graph.MergeVertex;
import org.deeplearning4j.nn.conf.inputs.InputType;
import org.deeplearning4j.nn.conf.layers.BatchNormalization;
import org.deeplearning4j.nn.conf.layers.DenseLayer;
import org.deeplearning4j.nn.conf.layers.DepthwiseConvolution2D;
import org.deeplearning4j.nn.conf.layers.GlobalPoolingLayer;
import org.deeplearning4j.nn.conf.layers.OutputLayer;
import org.deeplearning4j.nn.conf.layers.PoolingType;
import org.deeplearning4j.nn.conf.layers.SeparableConvolution2D;
import org.deeplearning4j.nn.conf.layers.Upsampling2D;
import org.deeplearning4j.nn.conf.layers.ZeroPaddingLayer;
import org.deeplearning4j.nn.graph.ComputationGraph;
import org.deeplearning4j.nn.graph.ComputationGraphSameDiffConverter;
import org.deeplearning4j.nn.modelimport.keras.KerasModelImport;
import org.deeplearning4j.nn.weights.WeightInit;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.lossfunctions.LossFunctions;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.Arrays;
import java.util.Collections;

/**
 * Keras Advanced Layer Import &amp; SameDiff Conversion Example.
 *
 * <p>Demonstrates the advanced multi-branch layer types supported by DL4J's
 * Keras model importer and {@link ComputationGraphSameDiffConverter} —
 * {@link SeparableConvolution2D}, {@link DepthwiseConvolution2D},
 * {@link ZeroPaddingLayer}, {@link BatchNormalization}, {@link MergeVertex},
 * {@link Upsampling2D}, and {@link GlobalPoolingLayer}.
 *
 * <p>Runs out of the box by constructing an equivalent multi-branch
 * {@link ComputationGraph}, converting it to a {@link SameDiff} graph (the exact
 * conversion step used by {@link KerasModelImport#importKerasModelToSameDiff(String)}),
 * and verifying numerical parity between {@link ComputationGraph} and {@link SameDiff}
 * forward inference.
 *
 * <p>If a Keras {@code .h5} model path is passed as {@code args[0]} or via
 * {@code -Dexample.keras.h5=/path/to/model.h5}, it also imports that Keras model
 * directly to {@link SameDiff}.
 */
public class KerasAdvancedLayerImportExample {
    private static final Logger log = LoggerFactory.getLogger(KerasAdvancedLayerImportExample.class);

    public static void main(String[] args) throws Exception {
        String h5Path = (args != null && args.length > 0 && args[0] != null && !args[0].isEmpty())
                ? args[0]
                : System.getProperty("example.keras.h5");

        if (h5Path != null && !h5Path.isEmpty()) {
            log.info("=== Importing user-supplied Keras HDF5 model to SameDiff: {} ===", h5Path);
            SameDiff imported = KerasModelImport.importKerasModelToSameDiff(h5Path);
            log.info("  Imported SameDiff graph: {} variables, inputs={}, outputs={}",
                    imported.variables().size(), imported.inputs(), imported.outputs());
            log.info("**************** Keras Advanced Layer Import Example finished ********************");
            return;
        }

        // =====================================================================
        // 1. Build a multi-branch ComputationGraph using advanced Keras-backed layers
        // =====================================================================
        log.info("=== 1. Building multi-branch ComputationGraph with advanced layers ===");
        Nd4j.getRandom().setSeed(42);

        ComputationGraphConfiguration conf = new NeuralNetConfiguration.Builder()
                .seed(42)
                .weightInit(WeightInit.XAVIER)
                .graphBuilder()
                .addInputs("image_input")
                .setInputTypes(InputType.convolutional(8, 8, 3))
                // Branch A: ZeroPadding2D -> SeparableConv2D -> BatchNorm
                .addLayer("pad_a", new ZeroPaddingLayer.Builder(1, 1).build(), "image_input")
                .addLayer("sep_conv_a", new SeparableConvolution2D.Builder(3, 3)
                        .nIn(3)
                        .nOut(6)
                        .convolutionMode(ConvolutionMode.Truncate)
                        .activation(Activation.RELU)
                        .build(), "pad_a")
                .addLayer("bn_a", new BatchNormalization.Builder().build(), "sep_conv_a")
                // Branch B: DepthwiseConv2D (depthMultiplier=2 -> 6 channels) -> BatchNorm
                .addLayer("dw_conv_b", new DepthwiseConvolution2D.Builder(3, 3)
                        .nIn(3)
                        .depthMultiplier(2)
                        .convolutionMode(ConvolutionMode.Same)
                        .activation(Activation.RELU)
                        .build(), "image_input")
                .addLayer("bn_b", new BatchNormalization.Builder().build(), "dw_conv_b")
                // Merge branches along channel axis (6 + 6 = 12 channels), upsample 2x, global pool
                .addVertex("concat", new MergeVertex(), "bn_a", "bn_b")
                .addLayer("upsample", new Upsampling2D.Builder(2).build(), "concat")
                .addLayer("gap", new GlobalPoolingLayer.Builder(PoolingType.AVG).build(), "upsample")
                .addLayer("dense", new DenseLayer.Builder()
                        .nOut(8)
                        .activation(Activation.RELU)
                        .build(), "gap")
                .addLayer("predictions", new OutputLayer.Builder(LossFunctions.LossFunction.NEGATIVELOGLIKELIHOOD)
                        .nOut(4)
                        .activation(Activation.SOFTMAX)
                        .build(), "dense")
                .setOutputs("predictions")
                .build();

        ComputationGraph graph = new ComputationGraph(conf);
        graph.init();
        log.info("  ComputationGraph initialized: {} layers, {} parameters",
                graph.getNumLayers(), graph.numParams());

        // =====================================================================
        // 2. Convert ComputationGraph -> SameDiff (same path as importKerasModelToSameDiff)
        // =====================================================================
        log.info("=== 2. Converting ComputationGraph to SameDiff ===");
        SameDiff sd = ComputationGraphSameDiffConverter.toSameDiff(graph);
        log.info("  SameDiff graph created: {} variables, inputs={}, outputs={}",
                sd.variables().size(), sd.inputs(), sd.outputs());

        // =====================================================================
        // 3. Run forward inference on both and verify parity
        // =====================================================================
        log.info("=== 3. Verifying ComputationGraph vs SameDiff inference parity ===");
        INDArray input = Nd4j.randn(DataType.FLOAT, 2, 3, 8, 8);
        INDArray cgOut = graph.outputSingle(false, input);

        String inputName = sd.inputs().get(0);
        String outputName = sd.outputs().get(0);
        INDArray sdOut = sd.outputSingle(Collections.singletonMap(inputName, input), outputName);

        double maxDiff = Transforms.abs(cgOut.sub(sdOut)).maxNumber().doubleValue();
        log.info("  ComputationGraph output shape: {}", Arrays.toString(cgOut.shape()));
        log.info("  SameDiff output shape:         {}", Arrays.toString(sdOut.shape()));
        log.info("  Max abs diff (CG vs SameDiff): {}", String.format("%.2e", maxDiff));
        log.info("  Predictions:\n{}", sdOut);

        log.info("**************** Keras Advanced Layer Import Example finished ********************");
    }
}
