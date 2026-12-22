package org.deeplearning4j.modelimportexamples;

import org.deeplearning4j.modelimportexamples.keras.advanced.layertypes.KerasAdvancedLayerImportExample;
import org.deeplearning4j.modelimportexamples.keras.quickstart.SimpleFunctionalMlpImport;
import org.deeplearning4j.modelimportexamples.keras.quickstart.SimpleSequentialMlpImport;
import org.deeplearning4j.modelimportexamples.tf.advanced.mobilenet.ImportMobileNetExample;
import org.deeplearning4j.modelimportexamples.tf.advanced.tfgraphrunnerinjava.TFGraphRunnerExample;
import org.deeplearning4j.modelimportexamples.tf.quickstart.MNISTMLP;
import org.deeplearning4j.modelimportexamples.tf.quickstart.TensorFlowLiteRunnerExample;
import org.junit.jupiter.api.Test;

public class QuickTest {


    @Test
    public void runExamples() throws Exception {
        System.out.println("Beginning MNISTMLP");
        MNISTMLP.main(new String[]{});
        System.out.println("Ended MNISTMLP");
        System.out.println("Beginning ImportMobileNetExample");
        ImportMobileNetExample.main(new String[]{});
        System.out.println("Ended ImportMobileNetExample");
        System.out.println("Beginning TFGraphRunnerExample");
        TFGraphRunnerExample.main(new String[]{});
        System.out.println("Ended TFGraphRunnerExample");
        System.out.println("Beginning TensorFlowLiteRunnerExample");
        TensorFlowLiteRunnerExample.main(new String[]{});
        System.out.println("Ended TensorFlowLiteRunnerExample");
        System.out.println("Beginning SimpleFunctionalMlpImport");
        SimpleFunctionalMlpImport.main(new String[]{});
        System.out.println("Ended SimpleFunctionalMlpImport");
        System.out.println("Beginning SimpleSequentialMlpImport");
        SimpleSequentialMlpImport.main(new String[]{});
        System.out.println("Ended SimpleSequentialMlpImport");
        System.out.println("Beginning KerasAdvancedLayerImportExample");
        KerasAdvancedLayerImportExample.main(new String[]{});
        System.out.println("Ended KerasAdvancedLayerImportExample");

    }

}
