// Package spaniel streams JPEG and PNG samples to a local Spaniel engine.
package spaniel

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"time"
)

type Question struct {
	ID         string         `json:"id"`
	Text       string         `json:"text"`
	Type       string         `json:"type,omitempty"`
	Options    []string       `json:"options,omitempty"`
	Filter     map[string]int `json:"filter,omitempty"`
	Threshold  float64        `json:"threshold,omitempty"`
	Heatmap    bool           `json:"heatmap,omitempty"`
	CooldownMS *int           `json:"cooldown_ms,omitempty"`
}

type Event struct {
	ID       string `json:"id"`
	Question string `json:"question"`
	Type     string `json:"type"`
	// Value is a boolean, number, string, location array or null. Decode it according to Type.
	Value      json.RawMessage `json:"value"`
	TimeMS     int64           `json:"time_ms"`
	Confidence *float64        `json:"confidence"`
	Reason     string          `json:"reason,omitempty"`
	Evidence   json.RawMessage `json:"evidence,omitempty"`
	Heatmap    json.RawMessage `json:"heatmap,omitempty"`
}

type Result struct {
	Kind      string           `json:"kind"`
	Seq       int64            `json:"seq"`
	TimeMS    int64            `json:"time_ms"`
	Version   int64            `json:"version"`
	LatencyMS *float64         `json:"latency_ms"`
	Dropped   int              `json:"dropped"`
	Answers   map[string]Event `json:"answers"`
	Changes   []Event          `json:"changes"`
}

type APIError struct {
	Status  int    `json:"-"`
	Code    string `json:"code"`
	Message string `json:"message"`
	NextSeq *int64 `json:"next_seq"`
	Version *int64 `json:"version"`
}

func (e *APIError) Error() string {
	return fmt.Sprintf("spaniel: HTTP %d %s: %s", e.Status, e.Code, e.Message)
}

type Client struct {
	base, token string
	http        *http.Client
}

// New connects directly to loopback. A zero port selects the default, 8765.
func New(port uint16, token string) *Client {
	if port == 0 {
		port = 8765
	}
	return &Client{
		base:  fmt.Sprintf("http://127.0.0.1:%d/v1/streams", port),
		token: token,
		http: &http.Client{Transport: &http.Transport{IdleConnTimeout: 30 * time.Second}, Timeout: 120 * time.Second,
			CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }},
	}
}

func (c *Client) request(ctx context.Context, method, path string, body any, out any) error {
	var data []byte
	var err error
	content := "application/json"
	switch value := body.(type) {
	case nil:
	case []byte:
		data = value
		content = "image/jpeg"
		if bytes.HasPrefix(data, []byte("\x89PNG")) {
			content = "image/png"
		}
	default:
		data, err = json.Marshal(body)
		if err != nil {
			return err
		}
	}
	req, err := http.NewRequestWithContext(ctx, method, c.base+path, bytes.NewReader(data))
	if err != nil {
		return err
	}
	if c.token != "" {
		req.Header.Set("Authorization", "Bearer "+c.token)
	}
	if body != nil {
		req.Header.Set("Content-Type", content)
	}
	res, err := c.http.Do(req)
	if err != nil {
		return err
	}
	defer res.Body.Close()
	decoder := json.NewDecoder(res.Body)
	if res.StatusCode/100 != 2 {
		var failure struct {
			Error APIError `json:"error"`
		}
		if err := decoder.Decode(&failure); err != nil {
			return err
		}
		failure.Error.Status = res.StatusCode
		return &failure.Error
	}
	return decoder.Decode(out)
}

// Stream has one writer. Await each response before submitting another request.
type Stream struct {
	client       *Client
	path         string
	seq, version int64
	end          *Result
}

// Metadata is the server's snapshot of the active questions and counters.
type Metadata struct {
	ID        string     `json:"id"`
	Version   int64      `json:"version"`
	NextSeq   int64      `json:"next_seq"`
	Questions []Question `json:"questions"`
}

func (c *Client) Connect(ctx context.Context, questions []Question) (*Stream, error) {
	var created Metadata
	if err := c.request(ctx, "POST", "", map[string]any{"questions": questions}, &created); err != nil {
		return nil, err
	}
	return &Stream{client: c, path: "/" + created.ID, seq: created.NextSeq, version: created.Version}, nil
}

// Refresh recovers after an uncertain edit. It skips unacknowledged frame results.
func (s *Stream) Refresh(ctx context.Context) (Metadata, error) {
	if s.end != nil {
		return Metadata{}, fmt.Errorf("spaniel: stream is closed")
	}
	var current Metadata
	if err := s.client.request(ctx, "GET", s.path, nil, &current); err != nil {
		return Metadata{}, err
	}
	// A default window_ms is returned as JSON null, decoded as zero in a map
	// of integers. Omit it so the questions can be reused in Replace.
	for _, q := range current.Questions {
		if q.Filter["window_ms"] == 0 {
			delete(q.Filter, "window_ms")
		}
	}
	s.seq, s.version = current.NextSeq, current.Version
	return current, nil
}

func (s *Stream) command(ctx context.Context, method, suffix string, body any) (Result, error) {
	var r Result
	if s.end != nil {
		return r, fmt.Errorf("spaniel: stream is closed")
	}
	if err := s.client.request(ctx, method, s.path+suffix, body, &r); err != nil {
		return Result{}, err
	}
	s.version, s.seq = r.Version, r.Seq
	if r.Kind == "frame" {
		s.seq++
	}
	return r, nil
}

// Send accepts a JPEG or PNG. Use nil for the server clock. After a lost
// response, call Send with the same arguments to replay the last result.
func (s *Stream) Send(ctx context.Context, image []byte, timeMS *int64, gap bool) (Result, error) {
	path := fmt.Sprintf("/frames?seq=%d&version=%d&gap=%t", s.seq, s.version, gap)
	if timeMS != nil {
		path += fmt.Sprintf("&time_ms=%d", *timeMS)
	}
	return s.command(ctx, "POST", path, image)
}

// Replace atomically edits the whole question set.
func (s *Stream) Replace(ctx context.Context, questions []Question) (Result, error) {
	return s.command(ctx, "PUT", "/questions", map[string]any{"questions": questions, "version": s.version})
}

// Disconnect clears partial comparisons and votes, keeping this stream open.
func (s *Stream) Disconnect(ctx context.Context) (Result, error) {
	return s.command(ctx, "POST", fmt.Sprintf("/gap?version=%d", s.version), nil)
}

// Close releases the stream and returns any unresolved temporal verdict.
func (s *Stream) Close(ctx context.Context) (Result, error) {
	if s.end != nil {
		return *s.end, nil
	}
	result, err := s.command(ctx, "DELETE", "", nil)
	if err == nil {
		s.end = &result
	}
	return result, err
}
