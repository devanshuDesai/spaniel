// Run from sdk/go with: go run ./cmd/measure frame-*.jpg
package main

import (
	"context"
	"encoding/json"
	"errors"
	"log"
	"os"
	"strconv"

	"github.com/devanshuDesai/spaniel/sdk/go"
)

func run() (err error) {
	if len(os.Args) < 2 {
		return errors.New("pass one or more JPEG or PNG files in capture order")
	}
	var port uint64
	if value := os.Getenv("SPANIEL_PORT"); value != "" {
		port, err = strconv.ParseUint(value, 10, 16)
		if err != nil {
			return err
		}
	}
	client := spaniel.New(uint16(port), os.Getenv("SPANIEL_TOKEN"))
	ctx := context.Background()
	questions := []spaniel.Question{{ID: "crew", Type: "count", Text: "How many workers are visible?"}}
	stream, err := client.Connect(ctx, questions)
	if err != nil {
		return err
	}
	out := json.NewEncoder(os.Stdout)
	defer func() {
		end, closeErr := stream.Close(ctx)
		if err == nil {
			err = closeErr
		}
		if err == nil {
			err = out.Encode(end)
		}
	}()
	for i, path := range os.Args[1:] {
		if i == 3 {
			questions[0].Text = "How many workers are wearing orange vests?"
			update, err := stream.Replace(ctx, questions)
			if err != nil {
				return err
			}
			if err := out.Encode(update); err != nil {
				return err
			}
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		ms := int64(i) * 200
		result, err := stream.Send(ctx, data, &ms, false)
		if err != nil {
			return err
		}
		if err := out.Encode(result); err != nil {
			return err
		}
	}
	return nil
}

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}
