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
import org.datavec.api.transform.join.Join;
import org.datavec.api.transform.schema.Schema;
import org.datavec.api.writable.Writable;
import org.datavec.local.transforms.LocalTransformExecutor;
import org.deeplearning4j.datapipelineexamples.utils.DownloaderUtility;
import org.joda.time.DateTimeZone;

import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * This example shows how to perform SQL-style joins in DataVec using
 * {@link LocalTransformExecutor#executeJoin}.
 *
 * <p>Loads mock customer information and customer purchase records from two CSV files
 * and joins them by {@code customerID}.
 *
 * @author Alex Black
 */
public class JoinExample {

    public static String dataLocalPath;

    public static void main(String[] args) throws Exception {

        dataLocalPath = DownloaderUtility.JOINEXAMPLE.Download();
        File customerInfoFile = new File(dataLocalPath, "CustomerInfo.csv");
        File purchaseInfoFile = new File(dataLocalPath, "CustomerPurchases.csv");

        // Define both schemas
        Schema customerInfoSchema = new Schema.Builder()
            .addColumnLong("customerID")
            .addColumnString("customerName")
            .addColumnCategorical("customerCountry", Arrays.asList("USA", "France", "Japan", "UK"))
            .build();

        Schema customerPurchasesSchema = new Schema.Builder()
            .addColumnLong("customerID")
            .addColumnTime("purchaseTimestamp", DateTimeZone.UTC)
            .addColumnLong("productID")
            .addColumnInteger("purchaseQty")
            .addColumnDouble("unitPriceUSD")
            .build();

        // Load both CSV datasets locally
        List<List<Writable>> customerInfoList = readCsv(customerInfoFile);
        List<List<Writable>> purchaseInfoList = readCsv(purchaseInfoFile);

        // Join the two datasets by customerID
        Join join = new Join.Builder(Join.JoinType.Inner)
            .setJoinColumns("customerID")
            .setSchemas(customerInfoSchema, customerPurchasesSchema)
            .build();

        List<List<Writable>> joinedDataList = LocalTransformExecutor.executeJoin(
            join, customerInfoList, purchaseInfoList);

        // Print the original data
        System.out.println("\n\n----- Customer Information -----");
        System.out.println("Source file: " + customerInfoFile.getAbsolutePath());
        System.out.println(customerInfoSchema);
        System.out.println("Customer Information Data:");
        for (List<Writable> line : customerInfoList) {
            System.out.println(line);
        }

        System.out.println("\n\n----- Purchase Information -----");
        System.out.println("Source file: " + purchaseInfoFile.getAbsolutePath());
        System.out.println(customerPurchasesSchema);
        System.out.println("Purchase Information Data:");
        for (List<Writable> line : purchaseInfoList) {
            System.out.println(line);
        }

        // Print the joined data
        System.out.println("\n\n----- Joined Data -----");
        System.out.println(join.getOutputSchema());
        System.out.println("Joined Data:");
        for (List<Writable> line : joinedDataList) {
            System.out.println(line);
        }
    }

    private static List<List<Writable>> readCsv(File file) throws Exception {
        RecordReader rr = new CSVRecordReader();
        rr.initialize(new FileSplit(file));
        List<List<Writable>> records = new ArrayList<>();
        while (rr.hasNext()) {
            records.add(rr.next());
        }
        return records;
    }
}
