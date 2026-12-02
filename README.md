# Nova: AI chat assistant with RAG (Java, Spring Boot, Groq)

A ChatGPT-style web app with a Spring Boot backend. It streams answers from LLMs on the Groq API and can **chat with your own documents** using a local Retrieval-Augmented Generation (RAG) pipeline: tokenization, chunking, embeddings, a vector store and semantic search.

```
Browser (index.html)  ──▶  Spring Boot server  ──▶  Groq API (LLM)
                            │  API key lives here only
                            └─ RAG: parse → chunk → embed (local ONNX model) → vector store → retrieve
```

## Features
- **Streaming chat** with Markdown, code highlighting, stop and regenerate, and edit-and-resend
- **Chat history sidebar**: search, rename, pin, duplicate, delete, export (Markdown/TXT/JSON/PDF), import
- **Model picker** (lists the models available to your Groq key), custom instructions, creativity slider
- **Chat with your documents (RAG)**: upload PDF, Word, PowerPoint, Excel, text or code files in the chat; answers come only from your files
- Light/dark theme, voice input, read-aloud, keyboard shortcuts, mobile layout

## Tech stack
Java 21 · Spring Boot 3 · LangChain4j · all-MiniLM-L6-v2 (ONNX, in-process embeddings) · Apache PDFBox and POI · Groq API (OpenAI-compatible) · vanilla HTML/CSS/JS

## Requirements
- Java 21+
- Maven (or IntelliJ IDEA, which has it built in)
- A free Groq API key (https://console.groq.com/keys)

## Run

1. Copy `secret.properties.example` to `secret.properties` (next to `pom.xml`) and paste your key after `groq.api-key=`. This file is git-ignored, so the key is never committed.
   Or set the `GROQ_API_KEY` environment variable instead.
2. Start the app: run `ChatboxApplication` in IntelliJ, or `mvn spring-boot:run`.
3. Open http://localhost:8080

## Project structure
- `src/main/java/com/example/chatbox/ChatController.java`: `POST /api/chat` (streams the reply from Groq, adds document context in RAG mode) and `GET /api/models`
- `src/main/java/com/example/chatbox/rag/DocumentStore.java`: the RAG engine (parse, chunk, embed, store, search)
- `src/main/java/com/example/chatbox/rag/DocumentController.java`: document upload, list, delete and search API
- `src/main/resources/application.properties`: model, system prompt and RAG settings
- `src/main/resources/static/index.html`: the whole chat UI

---

## Chat with your documents (RAG)

Nova can answer questions from your own files (PDF, Word, PowerPoint, Excel, TXT, Markdown, CSV, code), with citations.

**How to use it:** click **Upload document** in the message box (or drag a file onto the page, or paste it). The file shows up as a chip, gets indexed, and the **Documents** switch turns ON. Ask your question, or just press send to get a summary.

- **Files attached to a chat:** that chat answers only from those files. Small files (≤ 2,500 tokens) are sent whole; bigger ones are searched.
- **Documents ON, nothing attached:** Nova searches your whole document library (*My documents* in the sidebar).
- **Documents OFF:** normal chat with the model.

Everything except the final answer runs **locally**: the embedding model runs inside the Java process, so no extra API key or account is needed.

### How the pipeline works

```
INGESTION (once per uploaded file)                         RETRIEVAL + GENERATION (every question)

 file.pdf ─▶ 1. Parse ─▶ plain text                          question
                │                                               │
                ▼                                               ▼
           2. Chunk (120 tokens, 25 overlap)              5. Embed question ─▶ 384-dim vector
                │                                               │
                ▼                                               ▼
           3. Embed each chunk ─▶ 384-dim vectors         6. Vector search: cosine similarity,
                │   (all-MiniLM-L6-v2, ONNX, local)          top-5 chunks with score ≥ 0.57
                ▼                                               │
           4. Store in vector store  ◀──────────────────────────┘
              (data/vector-store.json)                          │
                                                                ▼
                                       7. Nothing relevant? ─▶ reply "not in your documents" (no LLM call)
                                                                │ otherwise
                                                                ▼
                                       8. Prompt = rules + numbered chunks + chat ─▶ Groq LLM ─▶ cited answer
```

| Step | What happens | Where in the code |
|---|---|---|
| 1. Parsing | PDFs are read with Apache PDFBox, Word/PowerPoint/Excel with Apache POI, text files as-is | `rag/DocumentStore.java` → `parser()` |
| 2. Tokenization + chunking | Text is split into ~120-token chunks with 25 tokens of overlap, so an idea that crosses a chunk border isn't lost. Sizes are measured with the embedding model's own WordPiece tokenizer (`HuggingFaceTokenCountEstimator`). The recursive splitter breaks at paragraphs first, then sentences, then words. | `DocumentStore` constructor, `ingest()` |
| 3. Embeddings | Each chunk is turned into a 384-number vector by **all-MiniLM-L6-v2**, a sentence-transformer that runs in-process through ONNX Runtime. Chunks with similar meaning get vectors that point in similar directions. | `ingest()` → `embeddingModel.embedAll()` |
| 4. Vector store | Vectors, chunk text and metadata (document id, file name, chunk number) go into LangChain4j's `InMemoryEmbeddingStore`, saved to `data/vector-store.json` so they survive restarts. It is used through the `EmbeddingStore` interface, so it could be swapped for pgvector, Qdrant or Chroma. | `ingest()`, `save()` |
| 5–6. Retrieval (semantic search) | The question is embedded with the same model, and the store returns the 5 chunks with the highest cosine similarity above a 0.57 threshold, optionally filtered by metadata to only the files attached to the chat. Very short follow-ups ("tell me more") are combined with the previous question. | `DocumentStore.contextFor()` / `search()`, `ChatController.retrievalQuery()` |
| 7–8. Grounded generation | The chunks are numbered and put in the system prompt with strict rules: use only these sources, cite them as `[n]`, say so if the answer isn't there. | `ChatController.groundingPrompt()` |

### How it reduces hallucinations

1. **Retrieval threshold.** If no chunk is similar enough, the server answers "I couldn't find that in your documents" itself and never calls the LLM.
2. **Grounding prompt.** The model is told to use only the numbered sources and to say when they don't cover the question.
3. **Citations.** Every claim must cite a source number, and the UI shows the exact chunk text and similarity score, so the user can verify it.
4. **Low temperature.** In documents mode the temperature is capped at 0.3.

### Try it / debug it

- **Test retrieval** in *My documents* shows the chunks and similarity scores a question finds, without calling the LLM.
- REST API: `POST /api/docs` (multipart upload), `GET /api/docs`, `DELETE /api/docs/{id}`, `GET /api/docs/search?q=...`
- Tuning lives in `application.properties`: `rag.chunk-size-tokens`, `rag.chunk-overlap-tokens`, `rag.top-k`, `rag.min-score`, `rag.full-doc-tokens`.

### Ideas for further improvement

Hybrid search (BM25 keyword + vector), re-ranking with a cross-encoder, query rewriting with the LLM, per-page citations for PDFs, and evaluating answer quality with a test set of questions.
