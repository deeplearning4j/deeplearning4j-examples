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

package org.nd4j.examples.samediff.advanced.generation;

import org.eclipse.deeplearning4j.llm.generation.ToolCallParser;
import org.eclipse.deeplearning4j.llm.generation.ToolSchemaValidator;
import org.eclipse.deeplearning4j.llm.generation.constraint.ConstraintConfig;
import org.eclipse.deeplearning4j.llm.generation.constraint.ConstraintMasker;
import org.eclipse.deeplearning4j.llm.generation.constraint.JsonSchemaConstraint;
import org.eclipse.deeplearning4j.llm.generation.constraint.TextConstraint;
import org.eclipse.deeplearning4j.llm.template.FamilyChatOptions;
import org.eclipse.deeplearning4j.llm.template.FamilyChatTemplates;
import org.eclipse.deeplearning4j.llm.template.FamilyMessage;
import org.eclipse.deeplearning4j.llm.tokenizer.ChatTemplate;

import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.IntFunction;

/**
 * Constrained JSON Schema Decoding, Tool Calling &amp; Family Chat Templates.
 *
 * <p>Demonstrates DL4J's structured-output and agentic-tool-use generation stack:
 * <ol>
 *   <li>{@link JsonSchemaConstraint} &amp; {@link ConstraintMasker} — token-level logit masking
 *       that forces decoded output to conform to a JSON Schema</li>
 *   <li>{@link ConstraintConfig#toolCall(String...)} — canonical tool-call grammar constraint</li>
 *   <li>{@link ToolCallParser} &amp; {@link ToolSchemaValidator} — parsing XML/JSON tool calls
 *       and validating arguments against JSON Schema definitions</li>
 *   <li>{@link FamilyChatTemplates} — architecture-accurate chat &amp; thinking templates for
 *       Qwen, DeepSeek, GLM, and MuseGlimmer</li>
 * </ol>
 */
public class ConstrainedJsonAndToolCallingExample {

    public static void main(String[] args) throws Exception {

        // ============================================================
        // 1. JSON Schema-Constrained Decoding via ConstraintMasker
        // ============================================================
        System.out.println("=== 1. JsonSchemaConstraint + ConstraintMasker ===");
        String personSchemaJson = "{"
                + "\"type\":\"object\","
                + "\"properties\":{"
                + "  \"city\":{\"type\":\"string\"},"
                + "  \"temp_c\":{\"type\":\"integer\"}"
                + "},"
                + "\"required\":[\"city\",\"temp_c\"],"
                + "\"additionalProperties\":false"
                + "}";

        JsonSchemaConstraint schemaConstraint = JsonSchemaConstraint.fromJson(personSchemaJson);

        // Mini vocabulary containing both valid schema tokens and invalid distractor tokens
        String[] vocab = {
                "<eos>", "INVALID_TEXT", "```json",
                "{", "\"city\"", ":", "\"Tokyo\"", ",", "\"temp_c\"", "22", "}"
        };
        int eosId = 0;
        IntFunction<String> idToPiece = id -> vocab[id];

        ConstraintMasker masker = new ConstraintMasker(schemaConstraint, vocab.length);
        // Deliberately give invalid distractor tokens the highest raw logits at every step
        // to prove ConstraintMasker masks them to -Infinity and forces valid schema JSON.
        int[] targetOrder = {3, 4, 5, 6, 7, 8, 5, 9, 10, 0};
        for (int step = 0; step < targetOrder.length && !masker.isComplete(); step++) {
            float[] rawLogits = new float[vocab.length];
            Arrays.fill(rawLogits, -5.0f);
            rawLogits[1] = 10.0f;                 // "INVALID_TEXT" (highest raw logit — must be masked!)
            rawLogits[2] = 9.0f;                  // "```json" (must be masked!)
            rawLogits[targetOrder[step]] = 2.0f;  // Valid schema token

            float[] masked = masker.maskLogits(rawLogits, eosId, idToPiece);
            int picked = argmax(masked);
            if (picked == eosId) {
                break;
            }
            masker.tokenEmitted(picked, idToPiece);
        }

        String emittedJson = masker.getEmittedText();
        System.out.println("  Constrained output: " + emittedJson);
        System.out.println("  Schema accepting:   " + schemaConstraint.isAccepting(emittedJson));
        System.out.println("  Prefix cache hits:  " + schemaConstraint.getPrefixCacheHits());

        // ============================================================
        // 2. Tool-Call Constraint Grammar
        // ============================================================
        System.out.println("\n=== 2. ToolCallConstraint ===");
        ConstraintConfig toolCfg = ConstraintConfig.toolCall("get_weather", "search_docs");
        TextConstraint toolConstraint = toolCfg.buildConstraint();

        String validCall = "{\"tool\": \"get_weather\", \"args\": {\"city\": \"Tokyo\"}}";
        String unknownTool = "{\"tool\": \"delete_db\", \"args\": {}}";
        System.out.println("  Allowed tool call accepted:   " + toolConstraint.isAccepting(validCall));
        System.out.println("  Unknown tool call accepted:   " + toolConstraint.isAccepting(unknownTool));

        // ============================================================
        // 3. ToolCallParser + ToolSchemaValidator
        // ============================================================
        System.out.println("\n=== 3. ToolCallParser & ToolSchemaValidator ===");
        Map<String, Object> weatherParams = new LinkedHashMap<>();
        weatherParams.put("type", "object");
        Map<String, Object> props = new LinkedHashMap<>();
        props.put("city", Collections.singletonMap("type", "string"));
        props.put("units", Collections.singletonMap("enum", Arrays.asList("celsius", "fahrenheit")));
        weatherParams.put("properties", props);
        weatherParams.put("required", Collections.singletonList("city"));

        ChatTemplate.Tool weatherTool = ChatTemplate.Tool.function(
                "get_weather",
                "Fetch current weather for a city.",
                weatherParams);

        String modelResponse = "Let me check that for you.\n"
                + "<tool_call><function=get_weather>"
                + "<parameter=city>Tokyo</parameter>"
                + "<parameter=units>celsius</parameter>"
                + "</function></tool_call>";

        ToolCallParser.ParseResult parsed = ToolCallParser.parse(
                modelResponse, Collections.singletonList(weatherTool), ToolCallParser.Protocol.XML);
        System.out.println("  Assistant text:  " + parsed.getContent().trim());
        System.out.println("  Parsed calls:    " + parsed.getToolCalls().size() + " (clean=" + parsed.isClean() + ")");
        for (ChatTemplate.ToolCall call : parsed.getToolCalls()) {
            List<String> errors = ToolSchemaValidator.validateArguments(weatherTool, call.getArguments());
            System.out.println("  Call name=" + call.getName()
                    + ", args=" + call.getArguments()
                    + ", schemaErrors=" + errors);
        }

        // Demonstrate catching invalid arguments with ToolSchemaValidator
        Map<String, Object> badArgs = new LinkedHashMap<>();
        badArgs.put("city", "Tokyo");
        badArgs.put("units", "kelvin");
        List<String> badErrors = ToolSchemaValidator.validateArguments(weatherTool, badArgs);
        System.out.println("  Invalid args validation errors: " + badErrors);

        // ============================================================
        // 4. Architecture-Family Chat Templates (Qwen, DeepSeek, GLM)
        // ============================================================
        System.out.println("\n=== 4. FamilyChatTemplates ===");
        List<FamilyMessage> conversation = Arrays.asList(
                FamilyMessage.system("You are a concise scientific assistant."),
                FamilyMessage.user("What is the boiling point of water at sea level?"),
                FamilyMessage.assistantThinking(
                        "100 degrees Celsius.",
                        "Standard atmospheric pressure is 1 atm; water boils at 100 C."),
                FamilyMessage.user("And in Kelvin?"));

        FamilyChatOptions genOpts = FamilyChatOptions.builder()
                .addGenerationPrompt(true)
                .enableThinking(true)
                .build();

        String qwenPrompt = FamilyChatTemplates.qwen4().apply(conversation, genOpts);
        String deepseekPrompt = FamilyChatTemplates.deepseek().apply(conversation, genOpts);
        String glmPrompt = FamilyChatTemplates.glm().apply(conversation, genOpts);

        System.out.println("  Qwen4 template length:    " + qwenPrompt.length() + " chars");
        System.out.println("  DeepSeek template length: " + deepseekPrompt.length() + " chars");
        System.out.println("  GLM template length:      " + glmPrompt.length() + " chars");
        System.out.println("  Qwen4 snippet:\n" + qwenPrompt);

        System.out.println("Constrained JSON & Tool Calling example completed successfully.");
    }

    private static int argmax(float[] logits) {
        int best = 0;
        float bestVal = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < logits.length; i++) {
            if (logits[i] > bestVal) {
                bestVal = logits[i];
                best = i;
            }
        }
        return best;
    }
}
