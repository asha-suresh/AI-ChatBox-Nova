package com.example.chatbox.rag;

import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

import java.io.IOException;
import java.io.InputStream;
import java.util.List;
import java.util.Map;

/** REST API for the "chat with your documents" feature. */
@RestController
@RequestMapping("/api/docs")
public class DocumentController {

    private final DocumentStore store;

    public DocumentController(DocumentStore store) { this.store = store; }

    @GetMapping
    public List<DocumentStore.DocInfo> list() { return store.list(); }

    @PostMapping(consumes = "multipart/form-data")
    public ResponseEntity<?> upload(@RequestParam("file") MultipartFile file) {
        String name = file.getOriginalFilename() == null ? "document" : file.getOriginalFilename().replaceAll("^.*[\\\\/]", "");
        try (InputStream in = file.getInputStream()) {
            return ResponseEntity.ok(store.ingest(name, file.getSize(), in));
        } catch (IllegalArgumentException e) {
            return ResponseEntity.badRequest().body(Map.of("error", e.getMessage()));
        } catch (Exception e) {
            return ResponseEntity.internalServerError().body(Map.of("error", "Could not read " + name + ": " + e.getMessage()));
        }
    }

    @DeleteMapping("/{id}")
    public ResponseEntity<?> delete(@PathVariable String id) throws IOException {
        return store.delete(id) ? ResponseEntity.noContent().build() : ResponseEntity.notFound().build();
    }

    @DeleteMapping
    public ResponseEntity<?> deleteAll() throws IOException {
        store.deleteAll();
        return ResponseEntity.noContent().build();
    }

    /** Debug view: which chunks would be retrieved for a question, with their similarity scores. */
    @GetMapping("/search")
    public Map<String, Object> search(@RequestParam("q") String q) {
        return Map.of("query", q, "queryTokens", store.countTokens(q), "hits", store.search(q));
    }
}
