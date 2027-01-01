/*******************************************************************************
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

package org.deeplearning4j.datapipelineexamples.transform.basic;

import org.apache.commons.io.FileUtils;
import org.datavec.api.records.reader.RecordReader;
import org.datavec.api.records.reader.impl.csv.CSVRecordReader;
import org.datavec.api.split.StringSplit;
import org.datavec.api.transform.TransformProcess;
import org.datavec.api.transform.schema.Schema;
import org.datavec.api.writable.Writable;
import org.datavec.local.transforms.LocalTransformExecutor;

import java.io.File;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Collectors;

/**
 * Basic preprocessing and filtering example using {@link LocalTransformExecutor}.
 * Downloads the raw UCI Iris dataset and transforms it:
 * <ol>
 *   <li>Filters out empty lines.</li>
 *   <li>Converts string species labels to integer class indices.</li>
 * </ol>
 */
public class IrisCSVTransform {

    public static void main(String[] args) throws Exception {

        String filename = "iris.data";
        URL url = new URL("https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data");

        File irisText = new File(filename);
        if (!irisText.exists()) {
            FileUtils.copyURLToFile(url, irisText);
        }

        List<String> inputDataCollected = Files.readAllLines(irisText.toPath(), StandardCharsets.UTF_8);

        // Parse non-empty CSV lines into Writables
        RecordReader rr = new CSVRecordReader();
        List<List<Writable>> parsedInputData = new ArrayList<>();
        for (String line : inputDataCollected) {
            if (!line.trim().isEmpty()) {
                rr.initialize(new StringSplit(line));
                if (rr.hasNext()) {
                    parsedInputData.add(rr.next());
                }
            }
        }

        System.out.println("\n\n---- Original Data ----");
        for (String s : inputDataCollected) {
            System.out.println("'" + s + "'");
        }

        System.out.println("\n\n---- Parsed Data ----");
        for (List<Writable> row : parsedInputData) {
            System.out.println("'" + joinCsv(row) + "'");
        }

        // Convert categorical species strings to integer labels
        Schema schema = new Schema.Builder()
            .addColumnsDouble("Sepal length", "Sepal width", "Petal length", "Petal width")
            .addColumnCategorical("Species", "Iris-setosa", "Iris-versicolor", "Iris-virginica")
            .build();

        TransformProcess tp = new TransformProcess.Builder(schema)
            .categoricalToInteger("Species")
            .build();

        List<List<Writable>> processedData = LocalTransformExecutor.execute(parsedInputData, tp);

        System.out.println("\n\n---- Parsed and filtered data ----");
        for (List<Writable> row : processedData) {
            System.out.println(joinCsv(row));
        }
    }

    private static String joinCsv(List<Writable> row) {
        return row.stream().map(Object::toString).collect(Collectors.joining(","));
    }
}
