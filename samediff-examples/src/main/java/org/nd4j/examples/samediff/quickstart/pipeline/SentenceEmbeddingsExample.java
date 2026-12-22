/*
 * ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * See the NOTICE file distributed with this work for additional
 * information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 * *****************************************************************************
 */

package org.nd4j.examples.samediff.quickstart.pipeline;

import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader;
import org.eclipse.deeplearning4j.llm.tokenizer.Encoding;
import org.eclipse.deeplearning4j.llm.tokenizer.HuggingFaceTokenizer;
import org.eclipse.deeplearning4j.model.download.ModelDownloader;
import org.eclipse.deeplearning4j.vlm.model.loading.OnnxModelCache;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Sentence Embeddings and Semantic Search with BGE-Small-EN-v1.5
 *
 * <p>This example demonstrates dense-vector retrieval — the core building block of
 * Retrieval-Augmented Generation (RAG). Pair this with {@link QwenTextGenerationExample}
 * to build a complete RAG loop: retrieve the top-k documents with this example, then
 * pass them as context to Qwen for answer generation.</p>
 *
 * <p><strong>What this example does:</strong></p>
 * <ol>
 *   <li>Downloads {@code bge-small-en-v1.5} ONNX (~66 MB) and its WordPiece tokenizer
 *       from HuggingFace into {@code ~/.cache/dl4j-embedding-models/}.</li>
 *   <li>Tokenizes 10 short documents and 3 queries using the WordPiece tokenizer
 *       (the same tokenizer family used by BERT).</li>
 *   <li>Encodes ALL documents in a single batched forward pass through the BERT-style
 *       encoder ({@code [B, seq] -> last_hidden_state [B, seq, 384]}). Batching exercises
 *       the DSP encoder path and amortizes JNI overhead.</li>
 *   <li>Applies <strong>CLS pooling</strong>: extracts the first token ({@code [CLS]})
 *       from {@code last_hidden_state} as the sentence embedding per BGE's convention.
 *       BGE is trained with CLS pooling + L2 normalization — NOT mean pooling. Using
 *       mean pooling here would lower cosine similarity scores by 2-5 points.</li>
 *   <li>L2-normalises every embedding vector so cosine similarity reduces to a dot product.</li>
 *   <li>Ranks all documents for each query by cosine similarity and prints the top 3.</li>
 * </ol>
 *
 * <p><strong>Model:</strong> {@code BAAI/bge-small-en-v1.5}
 * (<a href="https://huggingface.co/BAAI/bge-small-en-v1.5">HuggingFace</a>),
 * 33M parameters, 384-dim embeddings, MIT License.
 * ONNX export by Xenova ({@code Xenova/bge-small-en-v1.5}) is used for import.</p>
 *
 * <p><strong>Cache:</strong> ONNX model and tokenizer land in
 * {@code ~/.cache/dl4j-embedding-models/}. On first run the ONNX is imported
 * and cached as an SDZ file; subsequent runs load the SDZ directly (~5 s vs ~90 s).</p>
 *
 * <p><strong>Risk:</strong> the Xenova ONNX export targets a fixed opset; if the SameDiff
 * ONNX importer is missing an operator it will throw with the operator name.
 * {@code OnnxModelCache} is a VLM-module internal — if its API changes, replace
 * with a direct {@code OnnxFrameworkImporter.runImport()} call.</p>
 */
public class SentenceEmbeddingsExample {

    // ---------------------------------------------------------------------------
    // Model download URLs (Xenova's ONNX export of BAAI/bge-small-en-v1.5)
    // ---------------------------------------------------------------------------
    private static final String ONNX_URL =
            "https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/main/onnx/model.onnx";
    private static final String TOKENIZER_URL =
            "https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/main/tokenizer.json";

    private static final String CACHE_DIR_PROPERTY = "embedding.model.cache.dir";
    private static final String DEFAULT_CACHE_DIR =
            System.getProperty("user.home") + "/.cache/dl4j-embedding-models";

    // Model output name as exported by the Xenova ONNX pipeline.
    // Shape: [batch, seq_len, 384]  dtype: FLOAT32
    private static final String OUTPUT_LAST_HIDDEN_STATE = "last_hidden_state";

    // Maximum sequence length the model accepts (fixed by BGE-small's position embeddings)
    private static final int MAX_SEQ_LEN = 512;

    // ---------------------------------------------------------------------------
    // Corpus: 10 short documents spanning diverse topics
    // ---------------------------------------------------------------------------
    private static final String[] DOCUMENTS = {
        "The transformer architecture uses self-attention to encode sequence relationships.",
        "Vector databases store high-dimensional embeddings for fast approximate nearest-neighbor search.",
        "Retrieval-augmented generation grids an LLM with a knowledge base retrieved at inference time.",
        "Java's garbage collector automatically manages heap memory to prevent leaks.",
        "Convolutional neural networks excel at image classification by learning local spatial features.",
        "The Renaissance was a cultural movement that began in Florence in the 14th century.",
        "Photosynthesis converts sunlight, carbon dioxide, and water into glucose and oxygen.",
        "Recommender systems predict user preferences using collaborative or content-based filtering.",
        "Gradient descent iteratively adjusts model weights by following the negative gradient of the loss.",
        "The mitochondria generate ATP through oxidative phosphorylation in the inner membrane."
    };

    // ---------------------------------------------------------------------------
    // Queries: 3 questions that should semantically match different documents
    // ---------------------------------------------------------------------------
    private static final String[] QUERIES = {
        "How do large language models retrieve external knowledge?",
        "What algorithm updates neural network parameters during training?",
        "Which organelle produces energy in a cell?"
    };

    // Expected best matches (for human validation, not asserted in code):
    //   Query 0 -> doc 2 (RAG), doc 1 (vector DB), doc 0 (transformer)
    //   Query 1 -> doc 8 (gradient descent), doc 0 (transformer), doc 4 (CNN)
    //   Query 2 -> doc 9 (mitochondria), doc 6 (photosynthesis)

    public static void main(String[] args) throws Exception {

        // ================================================================
        // 1. Download model artifacts (skip if already cached)
        // ================================================================
        System.out.println("=== 1. Downloading BGE-small-en-v1.5 artifacts ===");

        File cacheDir = new File(System.getProperty(CACHE_DIR_PROPERTY, DEFAULT_CACHE_DIR));
        cacheDir.mkdirs();

        File onnxFile = ModelDownloader.download(ONNX_URL, "bge-small-en-v1.5.onnx", cacheDir)
                .getModelFile();
        File tokenizerFile = LLMModelDownloader
                .downloadCustom(TOKENIZER_URL, "bge-small-en-v1.5-tokenizer.json");

        System.out.println("  ONNX model: " + onnxFile.getAbsolutePath()
                + " (" + onnxFile.length() / (1024 * 1024) + " MB)");
        System.out.println("  Tokenizer:  " + tokenizerFile.getAbsolutePath());

        // ================================================================
        // 2. Load model (ONNX import + SDZ cache; ~90 s first run, ~5 s cached)
        // ================================================================
        System.out.println("\n=== 2. Loading model via OnnxModelCache ===");
        System.out.println("  (First run imports ONNX and caches SDZ; subsequent runs load SDZ directly.)");

        long loadStart = System.currentTimeMillis();
        SameDiff model = OnnxModelCache.importWithCache(onnxFile.getAbsolutePath());
        long loadMs = System.currentTimeMillis() - loadStart;

        List<String> modelInputs = model.inputs();
        List<String> modelOutputs = model.outputs();
        System.out.println("  Loaded in " + loadMs + " ms");
        System.out.println("  Inputs:  " + modelInputs);
        System.out.println("  Outputs: " + modelOutputs);

        // ================================================================
        // 3. Load WordPiece tokenizer (BERT-family)
        // ================================================================
        System.out.println("\n=== 3. Loading WordPiece tokenizer ===");

        HuggingFaceTokenizer tokenizer = HuggingFaceTokenizer.fromFile(tokenizerFile);
        System.out.println("  Vocab size: " + tokenizer.getVocabSize());
        System.out.println("  Native tokenizers library available: "
                + HuggingFaceTokenizer.isNativeAvailable());

        // Quick smoke-test: encode one sentence and show the tokens
        Encoding smoke = tokenizer.encode("Sentence embeddings for semantic search.", true);
        System.out.println("  Smoke encode: " + smoke.getIds().length
                + " tokens: " + Arrays.toString(smoke.getTokens()));

        // ================================================================
        // 4. Tokenize documents and queries
        //
        // BGE follows the BERT convention: encode with special tokens (addSpecialTokens=true).
        // This prepends [CLS]=101 and appends [SEP]=102. CLS pooling then reads the
        // [CLS] position's hidden state as the sentence embedding.
        // ================================================================
        System.out.println("\n=== 4. Tokenizing corpus (" + DOCUMENTS.length + " docs) ===");

        // Encode documents, padding to a uniform length for batched inference
        int docMaxLen = 0;
        List<Encoding> docEncodings = new ArrayList<>(DOCUMENTS.length);
        for (String doc : DOCUMENTS) {
            Encoding enc = tokenizer.encode(doc, /*addSpecialTokens=*/true);
            // Truncate if over the model's positional-embedding limit
            if (enc.getIds().length > MAX_SEQ_LEN) {
                enc = enc.truncate(MAX_SEQ_LEN, /*truncateFromRight=*/true);
            }
            docEncodings.add(enc);
            docMaxLen = Math.max(docMaxLen, enc.getIds().length);
        }

        System.out.println("  Max document token count: " + docMaxLen);

        // Pad all document encodings to docMaxLen (padding token ID = 0 for BERT);
        // attention_mask keeps the padded positions out of attention.
        final int padId = 0;
        List<Encoding> paddedDocs = new ArrayList<>(DOCUMENTS.length);
        for (Encoding enc : docEncodings) {
            paddedDocs.add(enc.pad(docMaxLen, padId, /*padOnRight=*/true));
        }

        // ================================================================
        // 5. Batched document encoding in a single forward pass
        //
        // Shape layout: [numDocs, docMaxLen] as INT64
        // This exercises the DSP encoder path (one execution call, not N separate calls).
        // ================================================================
        System.out.println("\n=== 5. Batched document encoding (single forward pass) ===");

        INDArray docEmbeddings = encodeTexts(model, modelInputs, paddedDocs,
                DOCUMENTS.length, docMaxLen);

        System.out.println("  Document embeddings shape: " + Arrays.toString(docEmbeddings.shape()));

        // Pad-invariance regression probe: the same document encoded padded-in-batch
        // and alone at natural length must produce the same embedding (cos ~ 1.0).
        // If this drifts below ~0.999, attention_mask is leaking padded positions
        // into attention again (historically: the attention-fusion optimizer fusing
        // BERT's additive bias mask into a boolean-mask attention op).
        INDArray solo = encodeTexts(model, modelInputs,
                Collections.singletonList(docEncodings.get(0)), 1,
                docEncodings.get(0).getIds().length);
        double padAgreement = docEmbeddings.getRow(0).mul(solo.reshape(-1)).sumNumber().doubleValue();
        System.out.printf("  Pad-invariance check (doc 0, in-batch vs natural): cos=%.4f%n", padAgreement);
        if (padAgreement < 0.999) {
            throw new IllegalStateException("Pad-invariance violated (cos=" + padAgreement
                    + ") — attention_mask is not suppressing padded positions.");
        }

        // ================================================================
        // 6. Encode queries (individually, to keep the example readable)
        // ================================================================
        System.out.println("\n=== 6. Encoding queries ===");

        // BGE recommends prepending "Represent this sentence: " to queries for retrieval tasks.
        // The instruction prefix improves retrieval quality by about 1-2 MTEB points.
        final String QUERY_PREFIX = "Represent this sentence: ";

        List<INDArray> queryEmbeddingList = new ArrayList<>(QUERIES.length);
        for (String query : QUERIES) {
            String prefixed = QUERY_PREFIX + query;
            Encoding enc = tokenizer.encode(prefixed, true);
            if (enc.getIds().length > MAX_SEQ_LEN) {
                enc = enc.truncate(MAX_SEQ_LEN, true);
            }
            int qLen = enc.getIds().length;
            // Single-query batch; pad is unnecessary but we call pad() for API symmetry
            List<Encoding> singleBatch = Collections.singletonList(enc);
            INDArray qEmb = encodeTexts(model, modelInputs, singleBatch, 1, qLen);
            queryEmbeddingList.add(qEmb); // shape [384] after squeeze in encodeTexts
            System.out.println("  Query \"" + query.substring(0, Math.min(40, query.length()))
                    + "...\" -> " + enc.getIds().length + " tokens");
        }

        // ================================================================
        // 7. Cosine similarity ranking and top-3 results per query
        //
        // After L2 normalization, cosine_sim(a, b) == dot(a, b).
        // docEmbeddings: [numDocs, 384]   queryEmbedding: [384]
        // scores = docEmbeddings.mmul(queryEmbedding.reshape(384,1)) -> [numDocs, 1]
        // ================================================================
        System.out.println("\n=== 7. Cosine similarity ranking ===");
        System.out.println();

        int topK = 3;
        for (int q = 0; q < QUERIES.length; q++) {
            INDArray queryVec = queryEmbeddingList.get(q);   // shape [384]
            INDArray colVec = queryVec.reshape(queryVec.length(), 1); // [384, 1]

            // scores[i] = dot(docEmbeddings[i], queryVec)
            // docEmbeddings is [numDocs, 384]; result [numDocs, 1]
            INDArray scores = docEmbeddings.mmul(colVec).reshape(DOCUMENTS.length);

            // Build a ranked index (simple insertion sort — corpus is tiny)
            Integer[] idx = new Integer[DOCUMENTS.length];
            for (int i = 0; i < idx.length; i++) idx[i] = i;
            final float[] scoreArr = scores.toFloatVector();
            Arrays.sort(idx, (a, b) -> Float.compare(scoreArr[b], scoreArr[a]));

            System.out.println("Query: \"" + QUERIES[q] + "\"");
            System.out.printf("  Top-%d results:%n", topK);
            for (int r = 0; r < Math.min(topK, DOCUMENTS.length); r++) {
                int docIdx = idx[r];
                System.out.printf("    #%d (score=%.4f): %s%n",
                        r + 1, scoreArr[docIdx], DOCUMENTS[docIdx]);
            }
            System.out.println();
        }

        // ================================================================
        // 8. Cleanup
        // ================================================================
        tokenizer.close();
        model.close();

        System.out.println("SentenceEmbeddingsExample complete.");
        System.out.println();
        System.out.println("RAG next step: pass the top-k documents as context to QwenTextGenerationExample");
        System.out.println("to form a complete Retrieve-then-Generate pipeline.");
    }

    // =========================================================================
    // Helper: run a batched forward pass and return L2-normalised CLS embeddings
    //
    // Inputs (BERT convention, all INT64):
    //   input_ids       [batch, seqLen]
    //   attention_mask  [batch, seqLen]
    //   token_type_ids  [batch, seqLen]  (all zeros for single-sentence input)
    //
    // Model output: last_hidden_state [batch, seqLen, hiddenDim]
    // CLS pooling:  last_hidden_state[:, 0, :] -> [batch, hiddenDim]
    // L2-normalise: divide each row by its L2 norm -> cosine-ready embeddings
    //
    // Returns: [batch, hiddenDim]
    // =========================================================================
    private static INDArray encodeTexts(SameDiff model,
                                        List<String> modelInputNames,
                                        List<Encoding> encodings,
                                        int batch,
                                        int seqLen) {

        // Assemble [batch, seqLen] INT64 tensors from the Encoding objects
        long[] shape = {batch, seqLen};
        INDArray inputIds      = Nd4j.zeros(DataType.INT64, shape);
        INDArray attentionMask = Nd4j.zeros(DataType.INT64, shape);
        INDArray tokenTypeIds  = Nd4j.zeros(DataType.INT64, shape);   // all zeros: single-segment

        for (int b = 0; b < batch; b++) {
            Encoding enc = encodings.get(b);
            int[] ids  = enc.getIds();
            int[] mask = enc.getAttentionMask();
            int len = Math.min(ids.length, seqLen);
            for (int t = 0; t < len; t++) {
                inputIds     .putScalar(new long[]{b, t}, ids[t]);
                attentionMask.putScalar(new long[]{b, t}, mask[t]);
                // tokenTypeIds stays 0 (already zero-initialized)
            }
        }

        // Build the input map — only feed inputs the model actually declares
        Map<String, INDArray> inputMap = new HashMap<>();
        for (String name : modelInputNames) {
            switch (name) {
                case "input_ids":
                    inputMap.put(name, inputIds);
                    break;
                case "attention_mask":
                    inputMap.put(name, attentionMask);
                    break;
                case "token_type_ids":
                    inputMap.put(name, tokenTypeIds);
                    break;
                default:
                    // Unknown input: leave absent (model may have optional inputs)
                    System.out.println("  [WARN] Skipping unknown model input: " + name);
                    break;
            }
        }

        // Forward pass -> last_hidden_state [batch, seqLen, hiddenDim]
        Map<String, INDArray> outputs = model.output(inputMap,
                Collections.singletonList(OUTPUT_LAST_HIDDEN_STATE));
        INDArray lastHidden = outputs.get(OUTPUT_LAST_HIDDEN_STATE);

        // CLS pooling: take position 0 of the sequence dimension -> [batch, hiddenDim]
        // lastHidden shape: [batch, seqLen, hiddenDim]
        // Slice: all batches, token 0, all hidden dims
        INDArray clsTokens = lastHidden.get(
                NDArrayIndex.all(),          // batch dim
                NDArrayIndex.point(0),       // CLS token
                NDArrayIndex.all()           // hidden dim
        );  // -> [batch, hiddenDim]

        // Ensure contiguous layout (slice may return a view)
        INDArray cls = clsTokens.dup();

        // L2 normalise row-wise: cls[i] /= ||cls[i]||_2
        // norms: [batch, 1]
        INDArray norms = cls.norm2(1).reshape(batch, 1);
        // Add epsilon to avoid division-by-zero on all-zero rows (degenerate padding)
        norms.addi(1e-12);
        INDArray normalised = cls.div(norms);

        // Free the raw outputs to limit peak memory on CPU
        lastHidden.close();

        return normalised;  // [batch, hiddenDim], L2-normalised
    }
}
