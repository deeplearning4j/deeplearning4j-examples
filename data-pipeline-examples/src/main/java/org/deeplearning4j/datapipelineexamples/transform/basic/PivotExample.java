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

import org.datavec.api.records.reader.RecordReader;
import org.datavec.api.records.reader.impl.csv.CSVRecordReader;
import org.datavec.api.split.FileSplit;
import org.datavec.api.transform.ReduceOp;
import org.datavec.api.transform.TransformProcess;
import org.datavec.api.transform.reduce.Reducer;
import org.datavec.api.transform.schema.Schema;
import org.datavec.api.writable.Writable;
import org.datavec.local.transforms.LocalTransformExecutor;
import org.deeplearning4j.datapipelineexamples.utils.DownloaderUtility;
import org.joda.time.DateTimeZone;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.stream.Collectors;

/**
 * Combines multiple independent records by key using {@link LocalTransformExecutor}.
 * Given {@code person,country_visited,entry_time}, computes how many times each person
 * visited each country and their most recent entry timestamp.
 *
 * @author Alex Black
 */
public class PivotExample {

    public static String dataLocalPath;

    public static void main(String[] args) throws Exception {
        dataLocalPath = DownloaderUtility.BASICDATAVECEXAMPLE.Download();

        //=====================================================================
        //                 Step 1: Define the input data schema
        //=====================================================================

        Schema inputDataSchema = new Schema.Builder()
            .addColumnString("person")
            .addColumnCategorical("country_visited", Arrays.asList("USA", "Japan", "China", "India"))
            .addColumnString("entry_time")
            .build();

        //=====================================================================
        //            Step 2: Define the operations we want to do
        //=====================================================================

        TransformProcess tp = new TransformProcess.Builder(inputDataSchema)
            .stringToTimeTransform("entry_time", "YYYY/MM/dd", DateTimeZone.UTC)
            .categoricalToOneHot("country_visited")
            .reduce(new Reducer.Builder(ReduceOp.Sum)
                .keyColumns("person")
                .maxColumn("entry_time")
                .build())
            .renameColumn("max(entry_time)", "most_recent_entry")
            .build();

        //=====================================================================
        //      Step 3: Load data and execute transforms locally via DataVec
        //=====================================================================

        File inputFile = new File(dataLocalPath, "PivotExampleData.csv");
        List<String> inputDataCollected = Files.readAllLines(inputFile.toPath(), StandardCharsets.UTF_8);

        RecordReader rr = new CSVRecordReader();
        rr.initialize(new FileSplit(inputFile));

        List<List<Writable>> parsedInputData = new ArrayList<>();
        while (rr.hasNext()) {
            parsedInputData.add(rr.next());
        }

        List<List<Writable>> processedData = LocalTransformExecutor.execute(parsedInputData, tp);
        List<String> processedCollected = processedData.stream()
            .map(row -> row.stream().map(Object::toString).collect(Collectors.joining(",")))
            .collect(Collectors.toList());

        // Print schemas and results
        System.out.println("\n\n---- Original Data Schema ----");
        System.out.println(inputDataSchema);

        System.out.println("\n\n---- Final Data Schema ----");
        Schema finalDataSchema = tp.getFinalSchema();
        System.out.println(finalDataSchema);

        System.out.println("\n\n---- Original Data ----");
        for (String s : inputDataCollected) {
            System.out.println(s);
        }

        System.out.println("\n\n---- Processed Data ----");
        for (String s : processedCollected) {
            System.out.println(s);
        }

        System.out.println("\n\nDONE");
    }
}
