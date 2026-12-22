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

package org.nd4j.examples.samediff.quickstart.pipeline;

import org.eclipse.deeplearning4j.pipeline.diffusion.NoiseScheduler;
import org.eclipse.deeplearning4j.pipeline.diffusion.NoiseSchedulerFactory;
import org.eclipse.deeplearning4j.pipeline.diffusion.SameDiffImageGenerator;
import org.eclipse.deeplearning4j.pipeline.diffusion.SameDiffVideoGenerator;
import org.eclipse.deeplearning4j.pipeline.media.GeneratedMediaArtifact;
import org.eclipse.deeplearning4j.pipeline.media.ImageFileWriter;
import org.eclipse.deeplearning4j.pipeline.media.MediaGenerationRequest;
import org.eclipse.deeplearning4j.pipeline.media.VideoFileWriter;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

/**
 * SameDiff Diffusion &amp; Flow-Matching Media Generation Example.
 *
 * <p>Demonstrates the generative media stack in {@code samediff-pipeline-core}:
 * <ol>
 *   <li><b>{@link NoiseSchedulerFactory}</b>: instantiating and stepping DDIM, Euler Discrete,
 *       and Rectified Flow-Matching schedulers across denoising timesteps.</li>
 *   <li><b>{@link SameDiffImageGenerator}</b>: multi-component latent diffusion pipeline
 *       (prompt encoder → UNet denoiser with Classifier-Free Guidance → VAE decoder → PNG via
 *       {@link ImageFileWriter}).</li>
 *   <li><b>{@link SameDiffVideoGenerator}</b>: spatio-temporal video diffusion pipeline
 *       exporting pure-Java MJPEG {@code .avi} artifacts via {@link VideoFileWriter}.</li>
 * </ol>
 *
 * <p>Runs completely self-contained using compact synthetic SameDiff graphs matching the exact
 * HuggingFace Diffusers / SameDiff {@code Pipeline} tensor contract.</p>
 */
public class DiffusionGenerationExample {

    public static void main(String[] args) throws Exception {
        Nd4j.getRandom().setSeed(42);
        Path outDir = Files.createTempDirectory("dl4j-diffusion-demo-");
        outDir.toFile().deleteOnExit();

        System.out.println("=== 1. NoiseSchedulerFactory (DDIM, Euler, FlowMatch) ===");
        for (String type : new String[]{"ddim", "euler", "flow_match"}) {
            NoiseScheduler scheduler = NoiseSchedulerFactory.create(type, null);
            float[] timesteps = scheduler.setTimesteps(4);
            INDArray sample = Nd4j.randn(DataType.FLOAT, 1, 3, 4, 4);
            INDArray scaled = scheduler.scaleModelInput(sample, 0);
            INDArray eps = Nd4j.randn(DataType.FLOAT, 1, 3, 4, 4).muli(0.1);
            INDArray next = scheduler.step(eps, 0, sample);
            System.out.printf("  %-12s | initSigma=%.2f | timesteps=%s | stepped shape=%s%n",
                    scheduler.getClass().getSimpleName(),
                    scheduler.initialNoiseSigma(),
                    Arrays.toString(timesteps),
                    Arrays.toString(next.shape()));
            sample.close();
            scaled.close();
            eps.close();
            next.close();
        }

        System.out.println("\n=== 2. SameDiffImageGenerator (Latent Diffusion + CFG -> PNG) ===");
        try (SameDiffImageGenerator imageGen = SameDiffImageGenerator.builder()
                .denoiser(buildSyntheticImageDenoiser())
                .vaeDecoder(buildSyntheticImageVae())
                .scheduler(NoiseSchedulerFactory.create("ddim", null))
                .defaultWidth(16)
                .defaultHeight(16)
                .latentChannels(3)
                .vaeScaleFactor(1)
                .defaultSteps(3)
                .defaultGuidanceScale(3.5)
                .defaultFormat(ImageFileWriter.Format.PNG)
                .tensorLayout(ImageFileWriter.TensorLayout.NCHW)
                .valueRange(ImageFileWriter.ValueRange.MINUS_ONE_TO_ONE)
                .modelId("synthetic-diffusion-img")
                .build()) {

            MediaGenerationRequest imgReq = MediaGenerationRequest.builder()
                    .prompt("a sunrise over alpine peaks")
                    .negativePrompt("blurry, low contrast")
                    .width(16)
                    .height(16)
                    .numInferenceSteps(3)
                    .guidanceScale(3.5)
                    .seed(1234L)
                    .build();

            GeneratedMediaArtifact imgArtifact = imageGen.generate(imgReq, outDir);
            imgArtifact.getCompletedFile().toFile().deleteOnExit();
            System.out.printf("  Generated %s (%s): %s (%d bytes)%n",
                    imgArtifact.getModality(), imgArtifact.getMediaType(),
                    imgArtifact.getCompletedFile().getFileName(),
                    Files.size(imgArtifact.getCompletedFile()));
        }

        System.out.println("\n=== 3. SameDiffVideoGenerator (Flow-Matching Video -> MJPEG AVI) ===");
        try (SameDiffVideoGenerator videoGen = SameDiffVideoGenerator.builder()
                .denoiser(buildSyntheticVideoDenoiser())
                .vaeDecoder(buildSyntheticVideoVae())
                .scheduler(NoiseSchedulerFactory.create("flow_match", null))
                .defaultWidth(16)
                .defaultHeight(16)
                .defaultNumFrames(4)
                .defaultFps(8.0)
                .latentChannels(3)
                .spatialScaleFactor(1)
                .temporalScaleFactor(1)
                .channelsFirstLatent(true)
                .defaultSteps(2)
                .defaultGuidanceScale(2.0)
                .defaultFormat(VideoFileWriter.Format.AVI_MJPEG)
                .frameLayout(ImageFileWriter.TensorLayout.NCHW)
                .valueRange(ImageFileWriter.ValueRange.MINUS_ONE_TO_ONE)
                .modelId("synthetic-diffusion-vid")
                .build()) {

            MediaGenerationRequest vidReq = MediaGenerationRequest.builder()
                    .prompt("waves rolling across a moonlit ocean")
                    .width(16)
                    .height(16)
                    .numFrames(4)
                    .fps(8.0)
                    .numInferenceSteps(2)
                    .seed(5678L)
                    .build();

            GeneratedMediaArtifact vidArtifact = videoGen.generate(vidReq, outDir);
            vidArtifact.getCompletedFile().toFile().deleteOnExit();
            System.out.printf("  Generated %s (%s): %s (%d bytes)%n",
                    vidArtifact.getModality(), vidArtifact.getMediaType(),
                    vidArtifact.getCompletedFile().getFileName(),
                    Files.size(vidArtifact.getCompletedFile()));
        }

        System.out.println("\nDiffusion media generation example completed successfully.");
    }

    private static SameDiff buildSyntheticImageDenoiser() {
        SameDiff sd = SameDiff.create();
        SDVariable sample = sd.placeHolder("sample", DataType.FLOAT, -1, 3, -1, -1);
        SDVariable timestep = sd.placeHolder("timestep", DataType.FLOAT, 1);
        SDVariable scale = timestep.mul(0.0005).add(0.1);
        SDVariable out = sd.nn.tanh("out_sample", sample.mul(scale));
        sd.setOutputs(out.name());
        return sd;
    }

    private static SameDiff buildSyntheticImageVae() {
        SameDiff sd = SameDiff.create();
        SDVariable latents = sd.placeHolder("latent_sample", DataType.FLOAT, -1, 3, -1, -1);
        SDVariable decoded = sd.nn.tanh("sample", latents);
        sd.setOutputs(decoded.name());
        return sd;
    }

    private static SameDiff buildSyntheticVideoDenoiser() {
        SameDiff sd = SameDiff.create();
        SDVariable sample = sd.placeHolder("sample", DataType.FLOAT, -1, 3, -1, -1, -1);
        SDVariable timestep = sd.placeHolder("timestep", DataType.FLOAT, 1);
        SDVariable scale = timestep.mul(0.0005).add(0.1);
        SDVariable out = sd.nn.tanh("out_sample", sample.mul(scale));
        sd.setOutputs(out.name());
        return sd;
    }

    private static SameDiff buildSyntheticVideoVae() {
        SameDiff sd = SameDiff.create();
        SDVariable latents = sd.placeHolder("latent_sample", DataType.FLOAT, -1, 3, -1, -1, -1);
        SDVariable decoded = sd.nn.tanh("sample", latents);
        sd.setOutputs(decoded.name());
        return sd;
    }
}
