package main

import (
	"context"
	"fmt"
	"log"

	chromem "github.com/philippgille/chromem-go"
)

const (
	vectorDBDir       = "vectordb"
	landmarksCollName = "landmarks"

	// Cosine similarity threshold above which we consider two photos to be
	// of the same landmark. Calibrated against real glasses captures of a
	// single reference landmark, which scored 0.61-0.75 (CLIP image-image
	// similarity for the same subject at a different angle/lighting/crop is
	// much lower than for near-duplicate images) — 0.85 was way too strict
	// and rejected every real match. Revisit once there's more reference
	// data, including negative examples, to check for false positives.
	similarityThreshold = 0.6
)

var landmarks *chromem.Collection

func initVectorDB() error {
	db, err := chromem.NewPersistentDB(vectorDBDir, false)
	if err != nil {
		return fmt.Errorf("opening vector db: %w", err)
	}

	coll, err := db.GetOrCreateCollection(landmarksCollName, nil, embedImagePath)
	if err != nil {
		return fmt.Errorf("creating collection: %w", err)
	}
	landmarks = coll
	return nil
}

// ingestLandmark adds a reference photo + its metadata to the vector store.
func ingestLandmark(ctx context.Context, photoPath, placeName, interestingFact string) error {
	doc, err := chromem.NewDocument(ctx, photoPath, map[string]string{
		"place_name":       placeName,
		"interesting_fact": interestingFact,
	}, nil, photoPath, embedImagePath)
	if err != nil {
		return fmt.Errorf("embedding landmark photo: %w", err)
	}
	return landmarks.AddDocument(ctx, doc)
}

// findSimilarLandmark looks up the closest reference photo to the one just
// captured. Returns ok=false if the store is empty or nothing clears the
// similarity threshold.
func findSimilarLandmark(ctx context.Context, photoPath string) (result chromem.Result, ok bool, err error) {
	if landmarks.Count() == 0 {
		return chromem.Result{}, false, nil
	}

	results, err := landmarks.Query(ctx, photoPath, 1, nil, nil)
	if err != nil {
		return chromem.Result{}, false, fmt.Errorf("querying vector db: %w", err)
	}
	if len(results) == 0 {
		return chromem.Result{}, false, nil
	}
	log.Printf("top match: %q similarity=%.4f (threshold=%.2f)",
		results[0].Metadata["place_name"], results[0].Similarity, similarityThreshold)
	if results[0].Similarity < similarityThreshold {
		return chromem.Result{}, false, nil
	}
	return results[0], true, nil
}
