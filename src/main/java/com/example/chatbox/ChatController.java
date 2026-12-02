package com.example.chatbox;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.example.chatbox.rag.DocumentStore;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.servlet.mvc.method.annotation.StreamingResponseBody;

import java.io.IOException;
import java.io.OutputStream;
import java.io.UncheckedIOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Base64;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;
import java.util.stream.Stream;

/**
 * Receives the conversation from the browser, sends it to the Groq API,
 * and streams the reply back to the browser piece by piece.
 * The API key stays on this server and is never sent to the browser.
 */
@RestController
public class ChatController {

    private static final String GROQ_URL = "https://api.groq.com/openai/v1/chat/completions";

    /** One chat turn as sent by the browser. role is "user" or "assistant". */
    public record ChatMessage(String role, String content) {}

    /** model, system and temperature are optional overrides chosen in the browser. */
    public record ChatRequest(List<ChatMessage> messages, String model, String system, Double temperature, Boolean useDocs, List<String> docIds) {}

    /** Sent instead of calling the LLM when retrieval finds nothing relevant: the simplest hallucination guard. */
    static final String NOT_IN_DOCS = "I couldn't find anything about that in your uploaded documents, so I won't guess. "
            + "Try rephrasing the question, upload a document that covers it, or turn off **Answer from documents** to ask the model directly.";

    private final HttpClient http = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(15)).build();
    private final ObjectMapper mapper;
    private final String apiKey;
    private final String model;
    private final String systemPrompt;
    private final DocumentStore docs;

    public ChatController(ObjectMapper mapper, DocumentStore docs,
                          @Value("${groq.api-key:}") String apiKey,
                          @Value("${groq.model}") String model,
                          @Value("${chat.system-prompt}") String systemPrompt) {
        this.mapper = mapper;
        // secret.properties wins over the environment variable, so if it still holds the
        // "PASTE_..." placeholder, fall back to GROQ_API_KEY from the environment.
        String key = apiKey == null ? "" : apiKey.trim();
        if (key.isEmpty() || key.startsWith("PASTE_")) {
            String env = System.getenv("GROQ_API_KEY");
            if (env != null && !env.isBlank()) key = env.trim();
        }
        this.apiKey = key;
        this.model = model;
        this.systemPrompt = systemPrompt;
        this.docs = docs;
    }

    @PostMapping(value = "/api/chat", produces = MediaType.TEXT_PLAIN_VALUE)
    public ResponseEntity<StreamingResponseBody> chat(@RequestBody ChatRequest request) {
        if (request == null || request.messages() == null || request.messages().isEmpty()) {
            return ResponseEntity.badRequest().build();
        }

        // RAG step: find the chunks of the user's documents that are most similar to the question.
        boolean useDocs = Boolean.TRUE.equals(request.useDocs());
        List<DocumentStore.Hit> hits = useDocs ? docs.contextFor(retrievalQuery(request.messages()), request.docIds()) : List.of();

        StreamingResponseBody body = out -> {
            if (useDocs && hits.isEmpty()) {
                write(out, docs.isEmpty() ? "You haven't uploaded any documents yet. Click **Upload document** to add a PDF, Word or text file." : NOT_IN_DOCS);
                return;
            }
            if (apiKey == null || apiKey.isBlank() || apiKey.startsWith("PASTE_")) {
                write(out, "[The server has no Groq API key. Paste your key into secret.properties (next to pom.xml), or set the GROQ_API_KEY environment variable, then restart the app.]");
                return;
            }
            try {
                streamFromGroq(request, hits, out);
            } catch (UncheckedIOException e) {
                // The browser closed the connection (e.g. the user clicked Stop). Nothing to send.
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            } catch (IOException e) {
                write(out, "\n\n[Could not reach Groq: " + e.getMessage() + "]");
            } catch (RuntimeException e) {
                write(out, "\n\n[Error: " + e.getMessage() + "]");
            }
        };

        ResponseEntity.BodyBuilder ok = ResponseEntity.ok();
        if (!hits.isEmpty()) {
            // The browser shows these as clickable source cards under the answer.
            try {
                ok.header("X-Rag-Sources", Base64.getEncoder().encodeToString(mapper.writeValueAsBytes(hits)));
            } catch (IOException ignored) { }
        }
        return ok
                .contentType(new MediaType("text", "plain", StandardCharsets.UTF_8))
                .header("Cache-Control", "no-cache")
                .header("X-Accel-Buffering", "no")
                .body(body);
    }

    /** Lists the chat models available to this API key, for the model picker in the browser. */
    @GetMapping("/api/models")
    public Map<String, Object> models() {
        boolean keyOk = apiKey != null && !apiKey.isBlank() && !apiKey.startsWith("PASTE_");
        List<String> ids = new ArrayList<>();
        if (keyOk) {
            try {
                HttpRequest req = HttpRequest.newBuilder(URI.create("https://api.groq.com/openai/v1/models"))
                        .header("Authorization", "Bearer " + apiKey)
                        .timeout(Duration.ofSeconds(15)).GET().build();
                HttpResponse<String> resp = http.send(req, HttpResponse.BodyHandlers.ofString());
                if (resp.statusCode() == 200) {
                    for (JsonNode m : mapper.readTree(resp.body()).path("data")) {
                        String id = m.path("id").asText();
                        String lower = id.toLowerCase();
                        // Skip models that can't chat (speech, text-to-speech, safety classifiers).
                        if (id.isEmpty() || lower.contains("whisper") || lower.contains("tts") || lower.contains("guard")
                                || lower.contains("playai") || lower.contains("orpheus")) continue;
                        if (m.has("active") && !m.path("active").asBoolean(true)) continue;
                        ids.add(id);
                    }
                    ids.sort(String::compareToIgnoreCase);
                }
            } catch (IOException e) {
                // Fall through: the browser will just show the default model.
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
        if (!ids.contains(model)) ids.add(0, model);
        return Map.of("default", model, "models", ids, "keyConfigured", keyOk);
    }

    /**
     * The text we search the vector store with: the latest question. A very short follow-up such as
     * "tell me more" carries little meaning on its own, so the previous question is added to it.
     */
    private String retrievalQuery(List<ChatMessage> messages) {
        List<String> userTurns = messages.stream()
                .filter(m -> !"assistant".equals(m.role()) && m.content() != null && !m.content().isBlank())
                .map(ChatMessage::content).toList();
        if (userTurns.isEmpty()) return "";
        String last = userTurns.get(userTurns.size() - 1);
        if (userTurns.size() > 1 && docs.countTokens(last) < 8) return userTurns.get(userTurns.size() - 2) + "\n" + last;
        return last;
    }

    /** Builds the grounding instructions plus the context chunks the model must answer from. */
    private static String groundingPrompt(List<DocumentStore.Hit> hits) {
        StringBuilder sb = new StringBuilder();
        sb.append("\n\nANSWER FROM DOCUMENTS MODE.\n")
          .append("Answer the user's latest question using ONLY the information in the excerpts below, which come from the user's own documents.\n")
          .append("- Reply in a natural, conversational way, like a person explaining it: short paragraphs of plain sentences. Avoid tables unless the user asks for one.\n")
          .append("- Do not show source numbers, brackets like [1], or phrases like 'according to excerpt 2'. You may mention the file name naturally if it helps.\n")
          .append("- If the excerpts do not contain the answer, say so plainly. Do not use outside knowledge and do not guess.\n")
          .append("- Do not invent quotes, numbers or names that are not in the excerpts.\n\nEXCERPTS:\n");
        for (int i = 0; i < hits.size(); i++) {
            DocumentStore.Hit h = hits.get(i);
            sb.append("\n[").append(i + 1).append("] (file: ").append(h.fileName()).append(", part ").append(h.chunkIndex() + 1).append(")\n")
              .append(h.text()).append("\n");
        }
        return sb.toString();
    }

    private void streamFromGroq(ChatRequest request, List<DocumentStore.Hit> hits, OutputStream out) throws IOException, InterruptedException {
        // Build the JSON body: { model, stream: true, messages: [ {role, content}, ... ] }
        ObjectNode payload = mapper.createObjectNode();
        String chosenModel = request.model() == null || request.model().isBlank() ? model : request.model().trim();
        payload.put("model", chosenModel);
        payload.put("stream", true);
        Double temperature = request.temperature();
        if (!hits.isEmpty()) {
            // Low temperature = the model sticks closer to the sources (less "creative" invention).
            temperature = Math.min(temperature == null ? 0.2 : temperature, 0.3);
        }
        if (temperature != null) {
            payload.put("temperature", Math.max(0.0, Math.min(2.0, temperature)));
        }
        String fullPrompt = systemPrompt;
        if (request.system() != null && !request.system().isBlank()) {
            fullPrompt += "\n\nThe user's custom instructions (follow them):\n" + request.system().trim();
        }
        if (!hits.isEmpty()) fullPrompt += groundingPrompt(hits);
        ArrayNode msgs = payload.putArray("messages");
        msgs.addObject().put("role", "system").put("content", fullPrompt);
        for (ChatMessage m : request.messages()) {
            if (m.content() == null || m.content().isBlank()) continue;
            String role = "assistant".equals(m.role()) ? "assistant" : "user";
            msgs.addObject().put("role", role).put("content", m.content());
        }

        HttpRequest req = HttpRequest.newBuilder(URI.create(GROQ_URL))
                .header("Authorization", "Bearer " + apiKey)
                .header("Content-Type", "application/json")
                .timeout(Duration.ofMinutes(5))
                .POST(HttpRequest.BodyPublishers.ofString(mapper.writeValueAsString(payload)))
                .build();

        HttpResponse<Stream<String>> resp = http.send(req, HttpResponse.BodyHandlers.ofLines());

        try (Stream<String> lines = resp.body()) {
            if (resp.statusCode() != 200) {
                String error = lines.collect(Collectors.joining("\n"));
                write(out, "[Groq API error " + resp.statusCode() + ": " + extractError(error) + "]");
                return;
            }
            // Groq streams Server-Sent Events: lines like  data: {...}  and finally  data: [DONE]
            for (String line : (Iterable<String>) lines::iterator) {
                if (!line.startsWith("data:")) continue;
                String data = line.substring(5).trim();
                if (data.equals("[DONE]")) break;

                JsonNode choice = mapper.readTree(data).path("choices").path(0);
                String text = choice.path("delta").path("content").asText("");
                if (!text.isEmpty()) write(out, text);
                if ("length".equals(choice.path("finish_reason").asText())) {
                    write(out, "\n\n[Reply was cut off because it got too long.]");
                }
            }
        }
    }

    /** Pulls the readable message out of Groq's JSON error, if there is one. */
    private String extractError(String raw) {
        try {
            String msg = mapper.readTree(raw).path("error").path("message").asText();
            return msg.isEmpty() ? raw : msg;
        } catch (IOException e) {
            return raw;
        }
    }

    private static void write(OutputStream out, String text) {
        try {
            out.write(text.getBytes(StandardCharsets.UTF_8));
            out.flush();
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}
