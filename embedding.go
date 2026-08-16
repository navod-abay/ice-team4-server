package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"os"
	"path/filepath"
	"time"
)

// Dev-only: the CLIP sidecar (sidecar/main.py) run separately via uvicorn.
const sidecarURL = "http://localhost:8000/embed"

var embedHTTPClient = &http.Client{Timeout: 30 * time.Second}

// embedImagePath reads the image at path and asks the CLIP sidecar for its
// embedding vector. Used directly as a chromem-go EmbeddingFunc, where
// "text" is actually a file path rather than literal text — see vectordb.go.
func embedImagePath(ctx context.Context, path string) ([]float32, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("opening image for embedding: %w", err)
	}
	defer f.Close()

	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	part, err := writer.CreateFormFile("photo", filepath.Base(path))
	if err != nil {
		return nil, err
	}
	if _, err := io.Copy(part, f); err != nil {
		return nil, err
	}
	if err := writer.Close(); err != nil {
		return nil, err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, sidecarURL, &body)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", writer.FormDataContentType())

	resp, err := embedHTTPClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("calling embedding sidecar (is it running? see sidecar/main.py): %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		respBody, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("embedding sidecar returned %d: %s", resp.StatusCode, respBody)
	}

	var parsed struct {
		Vector []float32 `json:"vector"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&parsed); err != nil {
		return nil, fmt.Errorf("decoding embedding response: %w", err)
	}
	return parsed.Vector, nil
}
