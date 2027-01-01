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

package org.deeplearning4j.datapipelineexamples.analysis;

import org.datavec.api.records.reader.RecordReader;
import org.datavec.api.records.reader.impl.csv.CSVRecordReader;
import org.datavec.api.split.FileSplit;
import org.datavec.api.transform.analysis.DataAnalysis;
import org.datavec.api.transform.analysis.columns.DoubleAnalysis;
import org.datavec.api.transform.schema.Schema;
import org.datavec.api.transform.ui.HtmlAnalysis;
import org.datavec.local.transforms.AnalyzeLocal;
import org.deeplearning4j.datapipelineexamples.utils.DownloaderUtility;

import java.io.File;

/**
 * Conduct and export basic statistical analysis on the Iris dataset as a stand-alone
 * {@code .html} report using DataVec Local ({@link AnalyzeLocal}).
 *
 * @author Alex Black
 */
public class IrisAnalysis {

    public static void main(String[] args) throws Exception {

        Schema schema = new Schema.Builder()
            .addColumnsDouble("Sepal length", "Sepal width", "Petal length", "Petal width")
            .addColumnInteger("Species")
            .build();

        String directory = DownloaderUtility.IRISDATA.Download();

        // Parse comma-delimited (CSV) records locally using CSVRecordReader:
        RecordReader rr = new CSVRecordReader();
        rr.initialize(new FileSplit(new File(directory)));

        int maxHistogramBuckets = 10;
        DataAnalysis dataAnalysis = AnalyzeLocal.analyze(schema, rr, maxHistogramBuckets);

        System.out.println(dataAnalysis);

        // We can get statistics on a per-column basis:
        DoubleAnalysis da = (DoubleAnalysis) dataAnalysis.getColumnAnalysis("Sepal length");
        double minValue = da.getMin();
        double maxValue = da.getMax();
        double mean = da.getMean();
        System.out.printf("Sepal length -> min=%.2f, max=%.2f, mean=%.2f%n", minValue, maxValue, mean);

        HtmlAnalysis.createHtmlAnalysisFile(dataAnalysis, new File("DataVecIrisAnalysis.html"));
    }
}
