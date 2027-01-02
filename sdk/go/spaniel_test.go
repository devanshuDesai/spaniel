package spaniel_test

import (
	"context"
	"errors"
	"os"
	"strconv"
	"testing"

	"github.com/devanshuDesai/spaniel/sdk/go"
)

// Run via tests/native_smoke.py, which truncates five replies after commit.
func TestRecovery(t *testing.T) {
	path := os.Getenv("SPANIEL_TEST_FRAME")
	if path == "" {
		t.Skip("requires the native smoke fixture")
	}
	frame, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	port, err := strconv.ParseUint(os.Getenv("SPANIEL_PORT"), 10, 16)
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	client := spaniel.New(uint16(port), os.Getenv("SPANIEL_TOKEN"))
	qs := []spaniel.Question{{ID: "red", Text: "Red?", Filter: map[string]int{"votes": 3}}}
	stream, err := client.Connect(ctx, qs)
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close(ctx)
	send := func(i int64) (spaniel.Result, error) {
		ms := i * 200
		return stream.Send(ctx, frame, &ms, false)
	}
	lost := func(_ spaniel.Result, err error) {
		t.Helper()
		var api *spaniel.APIError
		if err == nil || errors.As(err, &api) {
			t.Fatalf("expected a lost response, got %v", err)
		}
	}
	lost(send(0))
	if r, err := send(0); err != nil || r.Seq != 0 || len(r.Changes) != 0 {
		t.Fatalf("retry: %v %v", r, err)
	}
	lost(send(1))
	qs = append(qs, spaniel.Question{ID: "blue", Text: "Blue?"})
	lost(stream.Replace(ctx, qs))
	var conflict *spaniel.APIError
	if _, err = send(2); !errors.As(err, &conflict) || conflict.Code != "version_conflict" {
		t.Fatalf("expected version conflict, got %v", err)
	}
	current, err := stream.Refresh(ctx)
	if err != nil || current.NextSeq != 2 || current.Version != 2 || len(current.Questions) != 2 || current.Questions[1].ID != "blue" {
		t.Fatalf("refresh: %v %v", current, err)
	}
	if r, err := send(2); err != nil || r.Seq != 2 || len(r.Changes) != 1 || r.Changes[0].ID != "red" {
		t.Fatalf("votes: %v %v", r, err)
	}
	if r, err := stream.Replace(ctx, current.Questions); err != nil || r.Version != 2 {
		t.Fatalf("unchanged edit: %v %v", r, err)
	}
	lost(send(3))
	if r, err := stream.Disconnect(ctx); err != nil || r.Seq != 4 {
		t.Fatalf("reset: %v %v", r, err)
	}
	if r, err := send(4); err != nil || r.Seq != 4 {
		t.Fatalf("after reset: %v %v", r, err)
	}
	lost(send(5))
	if _, err := stream.Replace(ctx, qs[:1]); err != nil {
		t.Fatal(err)
	}
	if r, err := send(6); err != nil || r.Seq != 6 || r.Version != 3 {
		t.Fatalf("after edit: %v %v", r, err)
	}
}
