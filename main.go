package main

import (
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"time"
)

const (
	uploadsDir   = "uploads"   // photos captured from the glasses
	landmarksDir = "landmarks" // reference photos ingested via /ingest
)

func main() {
	if err := os.MkdirAll(uploadsDir, 0o755); err != nil {
		log.Fatalf("failed to create uploads dir: %v", err)
	}
	if err := os.MkdirAll(landmarksDir, 0o755); err != nil {
		log.Fatalf("failed to create landmarks dir: %v", err)
	}
	if err := initVectorDB(); err != nil {
		log.Fatalf("failed to init vector db: %v", err)
	}

	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", handleHealth)
	mux.HandleFunc("POST /upload", handleUpload)
	mux.HandleFunc("POST /ingest", handleIngest)

	addr := ":8787"
	log.Printf("aisee-server listening on %s (uploads -> ./%s, landmarks db has %d entries)",
		addr, uploadsDir, landmarks.Count())
	if err := http.ListenAndServe(addr, mux); err != nil {
		log.Fatal(err)
	}
}

func handleHealth(w http.ResponseWriter, r *http.Request) {
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte("ok"))
}

// handleUpload receives a photo captured from the glasses, saves it, then
// checks the vector db for a similar reference photo. If one is found above
// the similarity threshold, its "interesting fact" is printed to the
// console (for now — this is the hook point for surfacing it in the app).
func handleUpload(w http.ResponseWriter, r *http.Request) {
	dstPath, filename, err := saveUploadedPhoto(r, uploadsDir)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	log.Printf("saved %s", filename)

	resp := map[string]string{"saved": filename}

	ctx := r.Context()
	result, ok, err := findSimilarLandmark(ctx, dstPath)
	if err != nil {
		log.Printf("vector search failed for %s: %v", filename, err)
	} else if ok {
		placeName := result.Metadata["place_name"]
		interestingFact := result.Metadata["interesting_fact"]
		log.Printf("MATCH (similarity %.3f): %s — %s", result.Similarity, placeName, interestingFact)
		resp["place_name"] = placeName
		resp["interesting_fact"] = interestingFact
	} else {
		log.Printf("no similar landmark found for %s", filename)
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(resp)
}

// handleIngest adds a reference photo + metadata to the vector db, so future
// uploads can be matched against it. Multipart fields: photo, place_name,
// interesting_fact.
func handleIngest(w http.ResponseWriter, r *http.Request) {
	dstPath, filename, err := saveUploadedPhoto(r, landmarksDir)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}

	placeName := r.FormValue("place_name")
	interestingFact := r.FormValue("interesting_fact")
	if placeName == "" || interestingFact == "" {
		http.Error(w, "missing 'place_name' or 'interesting_fact' field", http.StatusBadRequest)
		return
	}

	if err := ingestLandmark(r.Context(), dstPath, placeName, interestingFact); err != nil {
		http.Error(w, fmt.Sprintf("failed to ingest: %v", err), http.StatusInternalServerError)
		return
	}

	log.Printf("ingested landmark %q from %s (db now has %d entries)", placeName, filename, landmarks.Count())

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(map[string]string{"ingested": filename, "place_name": placeName})
}

// saveUploadedPhoto reads the multipart "photo" field from the request and
// writes it to dir, returning the saved path and filename.
func saveUploadedPhoto(r *http.Request, dir string) (path string, filename string, err error) {
	file, header, err := r.FormFile("photo")
	if err != nil {
		return "", "", fmt.Errorf("missing 'photo' field: %w", err)
	}
	defer file.Close()

	filename = fmt.Sprintf("%d_%s", time.Now().UnixNano(), filepath.Base(header.Filename))
	dstPath := filepath.Join(dir, filename)

	dst, err := os.Create(dstPath)
	if err != nil {
		return "", "", fmt.Errorf("failed to save file: %w", err)
	}
	defer dst.Close()

	if _, err := io.Copy(dst, file); err != nil {
		return "", "", fmt.Errorf("failed to write file: %w", err)
	}

	return dstPath, filename, nil
}
