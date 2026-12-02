package com.example.chatbox.rag;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentParser;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.document.parser.TextDocumentParser;
import dev.langchain4j.data.document.parser.apache.pdfbox.ApachePdfBoxDocumentParser;
import dev.langchain4j.data.document.parser.apache.poi.ApachePoiDocumentParser;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.HuggingFaceTokenCountEstimator;
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.filter.Filter;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.UUID;
import java.util.concurrent.CopyOnWriteArrayList;

import static dev.langchain4j.store.embedding.filter.MetadataFilterBuilder.metadataKey;

/**
 * The RAG (Retrieval-Augmented Generation) engine.
 *
 * <pre>
 * INGEST (when a file is uploaded)
 *   file ──parse──▶ plain text ──chunk (by tokens, with overlap)──▶ chunks
 *        ──embed (all-MiniLM-L6-v2, 384-dim vectors)──▶ vector store (saved to ./data)
 *
 * RETRIEVE (for every question in "documents" mode)
 *   question ──embed──▶ query vector ──cosine similarity search──▶ top-k most similar chunks
 * </pre>
 *
 * The embedding model runs inside this Java process (ONNX runtime), so it needs no API key
 * and no internet. The vector store is in memory and saved to a JSON file; because it is used
 * through LangChain4j's EmbeddingStore interface it could be swapped for pgvector, Qdrant, etc.
 */
@Service
public class DocumentStore {

    private static final Logger log = LoggerFactory.getLogger(DocumentStore.class);

    /** One uploaded file, as shown in the documents list. */
    public record DocInfo(String id, String name, long sizeBytes, int chunks, int tokens, int characters, long uploadedAt) {}

    /** One retrieved chunk plus how similar it was to the question (0..1, higher is closer). */
    public record Hit(String docId, String fileName, int chunkIndex, double score, String text) {}

    private final EmbeddingModel embeddingModel = new AllMiniLmL6V2EmbeddingModel();
    /** The same WordPiece tokenizer the embedding model uses, so chunk sizes are measured in real tokens. */
    private final HuggingFaceTokenCountEstimator tokenizer = new HuggingFaceTokenCountEstimator();
    private final DocumentSplitter splitter;
    private final ObjectMapper mapper;
    private final Path storeFile;
    private final Path indexFile;
    private final int topK;
    private final double minScore;
    private final int fullDocTokens;

    private InMemoryEmbeddingStore<TextSegment> store;
    private final List<DocInfo> docs = new CopyOnWriteArrayList<>();

    public DocumentStore(ObjectMapper mapper,
                         @Value("${rag.data-dir:./data}") String dataDir,
                         @Value("${rag.chunk-size-tokens:120}") int chunkTokens,
                         @Value("${rag.chunk-overlap-tokens:25}") int overlapTokens,
                         @Value("${rag.top-k:5}") int topK,
                         @Value("${rag.min-score:0.57}") double minScore,
                         @Value("${rag.full-doc-tokens:2500}") int fullDocTokens) throws IOException {
        this.fullDocTokens = fullDocTokens;
        this.mapper = mapper;
        this.topK = topK;
        this.minScore = minScore;
        // Recursive splitter: tries paragraphs first, then lines, sentences, words, so chunks end at natural
        // boundaries. Neighbouring chunks share `overlapTokens` tokens so an idea split across a border isn't lost.
        this.splitter = DocumentSplitters.recursive(chunkTokens, overlapTokens, tokenizer);

        Path dir = Path.of(dataDir);
        Files.createDirectories(dir);
        this.storeFile = dir.resolve("vector-store.json");
        this.indexFile = dir.resolve("documents.json");
        load();
    }

    private void load() {
        try {
            store = Files.exists(storeFile) ? InMemoryEmbeddingStore.fromFile(storeFile) : new InMemoryEmbeddingStore<>();
            if (Files.exists(indexFile)) docs.addAll(mapper.readValue(indexFile.toFile(), new TypeReference<List<DocInfo>>() {}));
            log.info("RAG store loaded: {} documents, {} chunks", docs.size(), docs.stream().mapToInt(DocInfo::chunks).sum());
        } catch (Exception e) {
            log.warn("Could not read the saved RAG store, starting empty: {}", e.getMessage());
            store = new InMemoryEmbeddingStore<>();
            docs.clear();
        }
    }

    private void save() throws IOException {
        store.serializeToFile(storeFile);
        mapper.writerWithDefaultPrettyPrinter().writeValue(indexFile.toFile(), docs);
    }

    public List<DocInfo> list() {
        List<DocInfo> out = new ArrayList<>(docs);
        out.sort(Comparator.comparingLong(DocInfo::uploadedAt).reversed());
        return out;
    }

    public boolean isEmpty() { return docs.isEmpty(); }

    /** Parse → chunk → embed → store. */
    public synchronized DocInfo ingest(String fileName, long size, InputStream in) throws IOException {
        Document doc = parser(fileName).parse(in);
        String text = doc.text() == null ? "" : doc.text().strip();
        if (text.isBlank()) throw new IllegalArgumentException("No text found in " + fileName + " (is it a scanned image?)");

        String id = UUID.randomUUID().toString();
        Document clean = Document.from(text, Metadata.from("docId", id).put("fileName", fileName));

        // 1) Chunking
        List<TextSegment> chunks = new ArrayList<>();
        int i = 0;
        for (TextSegment s : splitter.split(clean)) {
            Metadata md = s.metadata().copy().put("chunk", i++);
            chunks.add(TextSegment.from(s.text(), md));
        }

        // 2) Embedding: each chunk becomes a 384-number vector that captures its meaning.
        List<Embedding> vectors = embeddingModel.embedAll(chunks).content();

        // 3) Storing the vectors (with the chunk text and metadata) in the vector store.
        List<String> ids = chunks.stream().map(c -> UUID.randomUUID().toString()).toList();
        store.addAll(ids, vectors, chunks);

        DocInfo info = new DocInfo(id, fileName, size, chunks.size(), tokenizer.estimateTokenCountInText(text),
                text.length(), System.currentTimeMillis());
        docs.add(info);
        save();
        log.info("Ingested {}: {} chunks, {} tokens", fileName, info.chunks(), info.tokens());
        return info;
    }

    public synchronized boolean delete(String id) throws IOException {
        boolean removed = docs.removeIf(d -> d.id().equals(id));
        if (removed) {
            store.removeAll(metadataKey("docId").isEqualTo(id));
            save();
        }
        return removed;
    }

    public synchronized void deleteAll() throws IOException {
        docs.clear();
        store.removeAll();
        save();
    }

    /** Embed the question and return the most similar chunks (from all documents) above the similarity threshold. */
    public List<Hit> search(String question) { return search(question, null, topK, minScore); }

    /**
     * Picks the context for a question.
     * <ul>
     *   <li>No files attached to the chat: semantic search over the whole document library.</li>
     *   <li>Files attached and small (≤ fullDocTokens): send the whole file(s), in order. Retrieval would only
     *       lose information here, and it makes "summarize this" questions work.</li>
     *   <li>Files attached and large: semantic search limited to those files. If nothing passes the
     *       threshold (e.g. "summarize it"), fall back to the first chunks so the model sees the opening.</li>
     * </ul>
     */
    public List<Hit> contextFor(String question, List<String> docIds) {
        if (docIds == null || docIds.isEmpty()) return search(question);
        List<String> known = docIds.stream().filter(id -> docs.stream().anyMatch(d -> d.id().equals(id))).distinct().toList();
        if (known.isEmpty()) return List.of();
        int tokens = docs.stream().filter(d -> known.contains(d.id())).mapToInt(DocInfo::tokens).sum();
        if (tokens <= fullDocTokens) return inOrder(search(question, known, 10_000, 0));
        List<Hit> hits = search(question, known, topK, minScore);
        if (!hits.isEmpty()) return hits;
        return inOrder(search(question, known, 10_000, 0)).stream().limit(topK + 1).toList();
    }

    private static List<Hit> inOrder(List<Hit> hits) {
        List<Hit> out = new ArrayList<>(hits);
        out.sort(Comparator.comparing(Hit::fileName).thenComparingInt(Hit::chunkIndex));
        return out;
    }

    private List<Hit> search(String question, Collection<String> onlyDocIds, int maxResults, double threshold) {
        if (docs.isEmpty() || question == null || question.isBlank()) return List.of();
        Embedding q = embeddingModel.embed(question).content();
        Filter filter = onlyDocIds == null || onlyDocIds.isEmpty() ? null : metadataKey("docId").isIn(onlyDocIds);
        List<EmbeddingMatch<TextSegment>> matches = store.search(EmbeddingSearchRequest.builder()
                .queryEmbedding(q)
                .maxResults(maxResults)
                .minScore(threshold)
                .filter(filter)
                .build()).matches();
        List<Hit> hits = new ArrayList<>();
        for (EmbeddingMatch<TextSegment> m : matches) {
            Metadata md = m.embedded().metadata();
            hits.add(new Hit(md.getString("docId"), md.getString("fileName"),
                    md.getInteger("chunk") == null ? 0 : md.getInteger("chunk"), m.score(), m.embedded().text()));
        }
        return hits;
    }

    public int countTokens(String text) { return tokenizer.estimateTokenCountInText(text); }

    private static DocumentParser parser(String fileName) {
        String n = fileName.toLowerCase(Locale.ROOT);
        if (n.endsWith(".pdf")) return new ApachePdfBoxDocumentParser();
        if (n.matches(".*\\.(docx?|pptx?|xlsx?)$")) return new ApachePoiDocumentParser();
        if (n.matches(".*\\.(txt|md|markdown|csv|json|xml|html?|java|py|js|ts|sql|yml|yaml|properties|log)$")) return new TextDocumentParser();
        throw new IllegalArgumentException("Unsupported file type: " + fileName + ". Use PDF, Word, PowerPoint, Excel, TXT, MD or a code/text file.");
    }
}
