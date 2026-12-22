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
import org.apache.commons.io.FilenameUtils;
import org.datavec.api.records.reader.impl.collection.CollectionRecordReader;
import org.datavec.api.transform.ReduceOp;
import org.datavec.api.transform.TransformProcess;
import org.datavec.api.transform.analysis.DataAnalysis;
import org.datavec.api.transform.condition.ConditionOp;
import org.datavec.api.transform.condition.column.LongColumnCondition;
import org.datavec.api.transform.condition.string.StringRegexColumnCondition;
import org.datavec.api.transform.filter.ConditionFilter;
import org.datavec.api.transform.quality.DataQualityAnalysis;
import org.datavec.api.transform.reduce.Reducer;
import org.datavec.api.transform.schema.Schema;
import org.datavec.api.writable.IntWritable;
import org.datavec.api.writable.Text;
import org.datavec.api.writable.Writable;
import org.datavec.local.transforms.AnalyzeLocal;
import org.datavec.local.transforms.LocalTransformExecutor;
import org.joda.time.DateTimeZone;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.zip.GZIPInputStream;

/**
 * Preprocessing and aggregation example on NASA HTTP web log data using DataVec Local
 * ({@link LocalTransformExecutor} and {@link AnalyzeLocal}).
 *
 * <p>Operations performed:
 * <ul>
 *   <li>Load and regex-filter raw log lines</li>
 *   <li>Perform data quality analysis</li>
 *   <li>Clean non-integer byte entries and parse timestamps</li>
 *   <li>Group records by host and compute request/byte aggregates</li>
 *   <li>Analyze the final aggregated dataset</li>
 * </ul>
 *
 * @author Alex Black
 */
public class WebLogDataExample {

    /** Data URL for downloading */
    public static final String DATA_URL = "ftp://ita.ee.lbl.gov/traces/NASA_access_log_Jul95.gz";
    /** Location to save and extract the training/testing data */
    public static final String DATA_PATH = FilenameUtils.concat(System.getProperty("java.io.tmpdir"), "datavec_log_example/");
    public static final String EXTRACTED_PATH = FilenameUtils.concat(DATA_PATH, "data");

    private static final String LOG_REGEX = "(\\S+) - - \\[(\\S+ -\\d{4})\\] \"(.+)\" (\\d+) (\\d+|-)";

    public static void main(String[] args) throws Exception {
        downloadData();

        //=====================================================================
        //                 Step 1: Define the input data schema
        //=====================================================================

        Schema schema = new Schema.Builder()
            .addColumnString("host")
            .addColumnString("timestamp")
            .addColumnString("request")
            .addColumnInteger("httpReplyCode")
            .addColumnInteger("replyBytes")
            .build();

        //=====================================================================
        //       Step 2 & 3: Clean invalid lines, parse, and analyze quality
        //=====================================================================

        Pattern pattern = Pattern.compile(LOG_REGEX);
        File extractedFile = new File(EXTRACTED_PATH, "access_log_July95.txt");
        List<List<Writable>> parsed = new ArrayList<>();

        try (BufferedReader reader = new BufferedReader(
                new InputStreamReader(new FileInputStream(extractedFile), StandardCharsets.ISO_8859_1))) {
            String line;
            while ((line = reader.readLine()) != null) {
                Matcher matcher = pattern.matcher(line);
                if (matcher.matches()) {
                    List<Writable> record = new ArrayList<>(5);
                    for (int g = 1; g <= 5; g++) {
                        record.add(new Text(matcher.group(g)));
                    }
                    parsed.add(record);
                }
            }
        }

        DataQualityAnalysis dqa = AnalyzeLocal.analyzeQuality(schema, new CollectionRecordReader(parsed));
        System.out.println("----- Data Quality -----");
        System.out.println(dqa);    // One issue: non-integer values ("-") in "replyBytes" column

        //=====================================================================
        //          Step 4: Perform Cleaning, Parsing and Aggregation
        //=====================================================================

        TransformProcess tp = new TransformProcess.Builder(schema)
            .conditionalReplaceValueTransform("replyBytes", new IntWritable(0),
                new StringRegexColumnCondition("replyBytes", "\\D+"))
            .stringToTimeTransform("timestamp", "dd/MMM/YYYY:HH:mm:ss Z", DateTimeZone.forOffsetHours(-4))
            .reduce(new Reducer.Builder(ReduceOp.CountUnique)
                .keyColumns("host")
                .countColumns("timestamp")
                .countUniqueColumns("request", "httpReplyCode")
                .sumColumns("replyBytes")
                .build())
            .renameColumn("count(timestamp)", "numRequests")
            .filter(new ConditionFilter(new LongColumnCondition("sum(replyBytes)", ConditionOp.LessThan, 1000000)))
            .build();

        List<List<Writable>> processed = LocalTransformExecutor.execute(parsed, tp);

        //=====================================================================
        //       Step 5: Perform Analysis on Final Data; Display Results
        //=====================================================================

        Schema finalDataSchema = tp.getFinalSchema();
        long finalDataCount = processed.size();
        List<List<Writable>> sample = processed.subList(0, Math.min(10, processed.size()));

        DataAnalysis analysis = AnalyzeLocal.analyze(finalDataSchema, new CollectionRecordReader(processed));

        System.out.println("----- Final Data Schema -----");
        System.out.println(finalDataSchema);

        System.out.println("\n\nFinal data count: " + finalDataCount);

        System.out.println("\n\n----- Samples of final data -----");
        for (List<Writable> l : sample) {
            System.out.println(l);
        }

        System.out.println("\n\n----- Analysis -----");
        System.out.println(analysis);
    }

    private static void downloadData() throws Exception {
        File directory = new File(DATA_PATH);
        if (!directory.exists()) {
            directory.mkdirs();
        }

        String archivePath = DATA_PATH + "NASA_access_log_Jul95.gz";
        File archiveFile = new File(archivePath);
        File extractedFile = new File(EXTRACTED_PATH, "access_log_July95.txt");
        new File(extractedFile.getParent()).mkdirs();

        if (!archiveFile.exists()) {
            System.out.println("Starting data download (20MB)...");
            FileUtils.copyURLToFile(new URL(DATA_URL), archiveFile);
            System.out.println("Data (.gz file) downloaded to " + archiveFile.getAbsolutePath());
            extractGzip(archivePath, extractedFile.getAbsolutePath());
        } else {
            System.out.println("Data (.gz file) already exists at " + archiveFile.getAbsolutePath());
            if (!extractedFile.exists()) {
                extractGzip(archivePath, extractedFile.getAbsolutePath());
            } else {
                System.out.println("Data (extracted) already exists at " + extractedFile.getAbsolutePath());
            }
        }
    }

    private static final int BUFFER_SIZE = 4096;

    private static void extractGzip(String filePath, String outputPath) throws IOException {
        System.out.println("Extracting files...");
        byte[] buffer = new byte[BUFFER_SIZE];

        try (GZIPInputStream gzis = new GZIPInputStream(new FileInputStream(new File(filePath)));
             FileOutputStream out = new FileOutputStream(new File(outputPath))) {
            int len;
            while ((len = gzis.read(buffer)) > 0) {
                out.write(buffer, 0, len);
            }
            System.out.println("Done");
        }
    }
}
