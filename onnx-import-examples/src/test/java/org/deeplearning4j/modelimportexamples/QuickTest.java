package org.deeplearning4j.modelimportexamples;


import org.deeplearning4j.modelimportexamples.omnihub.GGMLModelImportExample;
import org.deeplearning4j.modelimportexamples.omnihub.SafeTensorsImportExample;
import org.deeplearning4j.modelimportexamples.omnihub.TorchScriptImportExample;
import org.deeplearning4j.modelimportexamples.onnx.OnnxImportLoad;
import org.deeplearning4j.modelimportexamples.onnx.OnnxImportSave;
import org.deeplearning4j.modelimportexamples.onnx.OnnxRuntimeRunnerExample;
import org.junit.jupiter.api.Test;

public class QuickTest {


    @Test
    public void runExamples() throws Exception {
        OnnxRuntimeRunnerExample.main(new String[]{});
        SafeTensorsImportExample.main(new String[]{});
        TorchScriptImportExample.main(new String[]{});
        GGMLModelImportExample.main(new String[]{});
        OnnxImportSave.main();
        OnnxImportLoad.main();
    }

}
