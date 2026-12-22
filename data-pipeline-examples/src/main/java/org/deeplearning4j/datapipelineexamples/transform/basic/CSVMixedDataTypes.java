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
import org.datavec.api.transform.TransformProcess;
import org.datavec.api.transform.condition.ConditionOp;
import org.datavec.api.transform.condition.column.CategoricalColumnCondition;
import org.datavec.api.transform.condition.column.DoubleColumnCondition;
import org.datavec.api.transform.filter.ConditionFilter;
import org.datavec.api.transform.schema.Schema;
import org.datavec.api.transform.transform.time.DeriveColumnsFromTimeTransform;
import org.datavec.api.writable.DoubleWritable;
import org.datavec.api.writable.Writable;
import org.datavec.local.transforms.LocalTransformExecutor;
import org.deeplearning4j.datapipelineexamples.utils.DownloaderUtility;
import org.joda.time.DateTimeFieldType;
import org.joda.time.DateTimeZone;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.stream.Collectors;

/**
 * Basic DataVec example for preprocessing operations on mixed-type CSV data using
 * {@link LocalTransformExecutor}.
 *
 * <p>Operations demonstrated:
 * <ol>
 *   <li>Removing unnecessary columns</li>
 *   <li>Filtering examples to keep only "USA" or "CAN" for "MerchantCountryCode"</li>
 *   <li>Replacing invalid negative values in "TransactionAmountUSD" with 0.0</li>
 *   <li>Parsing the date string and deriving an "HourOfDay" column</li>
 * </ol>
 *
 * @author Alex Black
 */
public class CSVMixedDataTypes {

    public static String dataLocalPath;

    public static void main(String[] args) throws Exception {
        dataLocalPath = DownloaderUtility.BASICDATAVECEXAMPLE.Download();
        //=====================================================================
        //                 Step 1: Define the input data schema
        //=====================================================================

        Schema inputDataSchema = new Schema.Builder()
            .addColumnString("DateTimeString")
            .addColumnsString("CustomerID", "MerchantID")
            .addColumnInteger("NumItemsInTransaction")
            .addColumnCategorical("MerchantCountryCode", Arrays.asList("USA", "CAN", "FR", "MX"))
            .addColumnDouble("TransactionAmountUSD", 0.0, null, false, false)
            .addColumnCategorical("FraudLabel", Arrays.asList("Fraud", "Legit"))
            .build();

        System.out.println("Input data schema details:");
        System.out.println(inputDataSchema);

        System.out.println("\n\nOther information obtainable from schema:");
        System.out.println("Number of columns: " + inputDataSchema.numColumns());
        System.out.println("Column names: " + inputDataSchema.getColumnNames());
        System.out.println("Column types: " + inputDataSchema.getColumnTypes());

        //=====================================================================
        //            Step 2: Define the operations we want to do
        //=====================================================================

        TransformProcess tp = new TransformProcess.Builder(inputDataSchema)
            .removeColumns("CustomerID", "MerchantID")
            .filter(new ConditionFilter(
                new CategoricalColumnCondition("MerchantCountryCode", ConditionOp.NotInSet,
                    new HashSet<>(Arrays.asList("USA", "CAN")))))
            .conditionalReplaceValueTransform(
                "TransactionAmountUSD",
                new DoubleWritable(0.0),
                new DoubleColumnCondition("TransactionAmountUSD", ConditionOp.LessThan, 0.0))
            .stringToTimeTransform("DateTimeString", "YYYY-MM-DD HH:mm:ss.SSS", DateTimeZone.UTC)
            .renameColumn("DateTimeString", "DateTime")
            .transform(new DeriveColumnsFromTimeTransform.Builder("DateTime")
                .addIntegerDerivedColumn("HourOfDay", DateTimeFieldType.hourOfDay())
                .build())
            .removeColumns("DateTime")
            .build();

        Schema outputSchema = tp.getFinalSchema();

        System.out.println("\n\n\nSchema after transforming data:");
        System.out.println(outputSchema);

        //=====================================================================
        //      Step 3: Load data and execute transforms locally via DataVec
        //=====================================================================

        File inputFile = new File(dataLocalPath, "exampledata.csv");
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
