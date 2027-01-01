/* *****************************************************************************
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

package org.nd4j.examples.samediff.quickstart.pipeline;

import org.eclipse.deeplearning4j.llm.pipeline.ModelType;
import org.eclipse.deeplearning4j.llm.pipeline.MultiModelPipelineConfig;
import org.eclipse.deeplearning4j.llm.pipeline.PipelineStage;
import org.eclipse.deeplearning4j.llm.pipeline.resolution.EntityStore;
import org.eclipse.deeplearning4j.llm.pipeline.resolution.LocationResolutionStrategy;
import org.eclipse.deeplearning4j.llm.pipeline.resolution.OrganizationResolutionStrategy;
import org.eclipse.deeplearning4j.llm.pipeline.resolution.PersonResolutionStrategy;
import org.eclipse.deeplearning4j.llm.pipeline.resolution.ResolvedEntity;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Multi-Model Orchestration Pipelines &amp; Cross-Document Entity Resolution.
 *
 * <p>Demonstrates DL4J's multi-stage LLM pipeline abstractions and entity-resolution store:
 * <ol>
 *   <li>{@link ModelType} built-in roles — prompt rendering and structured output parsing for
 *       summarization, classification, NER, and relation extraction</li>
 *   <li>{@link PipelineStage} &amp; {@link MultiModelPipelineConfig} — chaining multi-model
 *       workflows with stage-to-stage data routing</li>
 *   <li>{@link EntityStore} — cross-document entity resolution using
 *       {@link PersonResolutionStrategy}, {@link OrganizationResolutionStrategy}, and
 *       {@link LocationResolutionStrategy}, including candidate duplicate discovery and manual
 *       merge/split operations</li>
 * </ol>
 */
public class MultiModelPipelineExample {

    public static void main(String[] args) {

        // ============================================================
        // 1. ModelType Built-In Roles: Prompting & Structured Parsing
        // ============================================================
        System.out.println("=== 1. ModelType Roles & Output Parsers ===");
        String doc1 = "Dr. Elena Vance, Chief Scientist at Apex Robotics Inc., met with "
                + "representatives in San Francisco, CA to review the Q4 autonomy roadmap.";

        String nerPrompt = ModelType.NER_MODEL.buildPrompt(doc1, Collections.emptyMap());
        System.out.println("  NER prompt preview: " + nerPrompt.replace('\n', ' '));

        ModelType.ParsedOutput nerParsed = ModelType.NER_MODEL.parseOutput(
                "PERSON: Dr. Elena Vance\nORGANIZATION: Apex Robotics Inc.\nLOCATION: San Francisco, CA");
        System.out.println("  Parsed NER output: " + nerParsed.getStructuredData());

        ModelType.ParsedOutput relParsed = ModelType.RELATION_EXTRACTOR.parseOutput(
                "(Elena Vance, leads_research_at, Apex Robotics)\n(Apex Robotics, hosted_meeting_in, San Francisco)");
        System.out.println("  Parsed relations:  " + relParsed.getStructuredData());

        ModelType.ParsedOutput clsParsed = ModelType.CLASSIFIER.parseOutput("technology");
        System.out.println("  Parsed category:   " + clsParsed.getStructuredData());

        // ============================================================
        // 2. Chaining PipelineStage Definitions & Config
        // ============================================================
        System.out.println("\n=== 2. PipelineStage & MultiModelPipelineConfig ===");
        List<PipelineStage> stages = Arrays.asList(
                PipelineStage.builder()
                        .modelId("lang-detector")
                        .stageId("detect_language")
                        .build(),
                PipelineStage.builder()
                        .modelId("summarizer-3b")
                        .stageId("summarize")
                        .parameter("max_words", "50")
                        .build(),
                PipelineStage.builder()
                        .modelId("ner-extractor")
                        .stageId("extract_entities")
                        .inputFromStage("summarize")
                        .build(),
                PipelineStage.builder()
                        .modelId("relation-extractor")
                        .stageId("extract_relations")
                        .inputFromStage("summarize")
                        .build());

        MultiModelPipelineConfig pipelineConfig = MultiModelPipelineConfig.builder()
                .maxTokensPerModel(256)
                .dspEnabled(true)
                .freeMemoryPerStage(true)
                .build();

        System.out.println("  Configured " + stages.size() + " stages (maxTokens="
                + pipelineConfig.getMaxTokensPerModel()
                + ", kvCacheStrategy=" + pipelineConfig.getKvCacheStrategy()
                + ", freeMemoryPerStage=" + pipelineConfig.isFreeMemoryPerStage() + ")");
        for (PipelineStage stage : stages) {
            System.out.println("    Stage '" + stage.getStageId() + "' -> model=" + stage.getModelId()
                    + (stage.getInputFromStage() != null ? " (input from '" + stage.getInputFromStage() + "')" : ""));
        }

        // ============================================================
        // 3. Cross-Document Entity Resolution via EntityStore
        // ============================================================
        System.out.println("\n=== 3. Cross-Document EntityStore Resolution ===");
        EntityStore store = new EntityStore();
        store.registerStrategy(new PersonResolutionStrategy());
        store.registerStrategy(new OrganizationResolutionStrategy());
        store.registerStrategy(new LocationResolutionStrategy());

        // Ingest mentions from three different documents with surface-form variations
        store.ingest("Dr. Elena Vance", "PERSON", "doc-001");
        store.ingest("Elena Vance", "PERSON", "doc-002");
        store.ingest("E. Vance", "PERSON", "doc-003");

        store.ingest("Apex Robotics Inc.", "ORGANIZATION", "doc-001");
        store.ingest("Apex Robotics", "ORGANIZATION", "doc-002");
        store.ingest("Apex Robotics Corporation", "ORGANIZATION", "doc-003");

        store.ingest("San Francisco, CA", "LOCATION", "doc-001");
        store.ingest("San Francisco", "LOCATION", "doc-003");
        store.ingest("New York City", "LOCATION", "doc-002");

        System.out.println("  Ingested 9 raw mentions -> resolved into " + store.entityCount() + " canonical entities:");
        for (ResolvedEntity entity : store.getAllEntities()) {
            System.out.println("    [" + entity.getId() + "] " + entity.getType()
                    + " : canonical=\"" + entity.getCanonicalName() + "\""
                    + ", mentions=" + entity.mentionCount()
                    + ", surfaceForms=" + entity.surfaceForms());
        }

        // Discover borderline duplicate candidates for review
        List<?> candidates = store.findCandidates(0.5);
        System.out.println("  Borderline merge candidates (score >= 0.5): " + candidates.size());

        System.out.println("\nMulti-Model Pipeline & Entity Resolution example completed successfully.");
    }
}
