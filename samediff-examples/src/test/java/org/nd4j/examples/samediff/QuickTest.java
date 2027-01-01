package org.nd4j.examples.samediff;

import org.junit.jupiter.api.Test;
import org.nd4j.examples.samediff.advanced.execution.DSPExecutionExample;
import org.nd4j.examples.samediff.advanced.execution.DSPModesAndCachingExample;
import org.nd4j.examples.samediff.advanced.execution.KernelSpecRewritesAndPoliciesExample;
import org.nd4j.examples.samediff.advanced.execution.KernelSpecSideLoaderExample;
import org.nd4j.examples.samediff.advanced.execution.KernelSpecTuningAndAutoTunerExample;
import org.nd4j.examples.samediff.advanced.generation.ConstrainedJsonAndToolCallingExample;
import org.nd4j.examples.samediff.advanced.generation.KVCacheManagementExample;
import org.nd4j.examples.samediff.advanced.generation.MultiLoraServingExample;
import org.nd4j.examples.samediff.gnn.Ex1_GcnNodeClassification;
import org.nd4j.examples.samediff.quickstart.basics.Ex1_SameDiff_Basics;
import org.nd4j.examples.samediff.quickstart.basics.Ex2_LinearRegression;
import org.nd4j.examples.samediff.quickstart.basics.Ex3_Variables;
import org.nd4j.examples.samediff.quickstart.modeling.MNISTCNN;
import org.nd4j.examples.samediff.quickstart.modeling.audio.TtsSpeechSynthesisExample;
import org.nd4j.examples.samediff.quickstart.modeling.vlm.VlmTrainingAndEvalExample;
import org.nd4j.examples.samediff.quickstart.operations.SparseOpsExample;
import org.nd4j.examples.samediff.quickstart.pipeline.DiffusionGenerationExample;
import org.nd4j.examples.samediff.quickstart.pipeline.MultiModelPipelineExample;

public class QuickTest {

    @Test
    public void test() throws Exception {
        System.out.println("Begin running Ex1_SameDiff_Basics");
        Ex1_SameDiff_Basics.main(new String[]{});
        System.out.println("End running Ex1_SameDiff_Basics");
        System.out.println("Begin running Ex2_LinearRegression");
        Ex2_LinearRegression.main(new String[]{});
        System.out.println("End running Ex2_LinearRegression");
        System.out.println("Begin running Ex3_Variables");
        Ex3_Variables.main(new String[]{});
        System.out.println("End running Ex3_Variables");
        System.out.println("Begin running MNISTCNN");
        MNISTCNN.main(new String[]{});
        System.out.println("End running MNISTCNN");
        System.out.println("Begin running DSPExecutionExample");
        DSPExecutionExample.main(new String[]{});
        System.out.println("End running DSPExecutionExample");
        System.out.println("Begin running DSPModesAndCachingExample");
        DSPModesAndCachingExample.main(new String[]{});
        System.out.println("End running DSPModesAndCachingExample");
        System.out.println("Begin running Ex1_GcnNodeClassification");
        Ex1_GcnNodeClassification.main(new String[]{});
        System.out.println("End running Ex1_GcnNodeClassification");
        System.out.println("Begin running SparseOpsExample");
        SparseOpsExample.main(new String[]{});
        System.out.println("End running SparseOpsExample");
        System.out.println("Begin running TtsSpeechSynthesisExample");
        TtsSpeechSynthesisExample.main(new String[]{});
        System.out.println("End running TtsSpeechSynthesisExample");
        System.out.println("Begin running ConstrainedJsonAndToolCallingExample");
        ConstrainedJsonAndToolCallingExample.main(new String[]{});
        System.out.println("End running ConstrainedJsonAndToolCallingExample");
        System.out.println("Begin running KVCacheManagementExample");
        KVCacheManagementExample.main(new String[]{});
        System.out.println("End running KVCacheManagementExample");
        System.out.println("Begin running MultiLoraServingExample");
        MultiLoraServingExample.main(new String[]{});
        System.out.println("End running MultiLoraServingExample");
        System.out.println("Begin running VlmTrainingAndEvalExample");
        VlmTrainingAndEvalExample.main(new String[]{});
        System.out.println("End running VlmTrainingAndEvalExample");
        System.out.println("Begin running MultiModelPipelineExample");
        MultiModelPipelineExample.main(new String[]{});
        System.out.println("End running MultiModelPipelineExample");
        System.out.println("Begin running DiffusionGenerationExample");
        DiffusionGenerationExample.main(new String[]{});
        System.out.println("End running DiffusionGenerationExample");
    }

    @Test
    public void testKernelSpecSideLoaderAndTuningExamples() throws Exception {
        System.out.println("Begin running KernelSpecSideLoaderExample");
        KernelSpecSideLoaderExample.main(new String[]{});
        System.out.println("End running KernelSpecSideLoaderExample");
        System.out.println("Begin running KernelSpecTuningAndAutoTunerExample");
        KernelSpecTuningAndAutoTunerExample.main(new String[]{});
        System.out.println("End running KernelSpecTuningAndAutoTunerExample");
        System.out.println("Begin running KernelSpecRewritesAndPoliciesExample");
        KernelSpecRewritesAndPoliciesExample.main(new String[]{});
        System.out.println("End running KernelSpecRewritesAndPoliciesExample");
    }

}
