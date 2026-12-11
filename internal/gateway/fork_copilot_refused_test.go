package gateway

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/tidwall/gjson"

	"github.com/yetone/magpie/internal/provider"
)

func TestGatewayCopilot200ClearsRefusedModelFromCatalog(t *testing.T) {
	provider.ForgetCopilotForTest()
	t.Cleanup(provider.ForgetCopilotForTest)

	var failNeon atomic.Bool
	failNeon.Store(true)
	copilotFake(t, "gho_copilot_recover", func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/models":
			io.WriteString(w, `{"data":[
				{"id":"gemini-4-neon","name":"Gemini 4 Neon","model_picker_enabled":true,"supported_endpoints":["/chat/completions"],"capabilities":{"type":"chat"}},
				{"id":"gemini-4-hydrogen","name":"Gemini 4 Hydrogen","model_picker_enabled":true,"supported_endpoints":["/chat/completions"],"capabilities":{"type":"chat"}}
			]}`)
		case "/chat/completions":
			if failNeon.Load() {
				w.WriteHeader(http.StatusBadRequest)
				io.WriteString(w, `{"error":{"code":"model_not_supported","message":"The requested model is not supported."}}`)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, `{"id":"chatcmpl-1","object":"chat.completion","model":"gemini-4-neon","choices":[{"index":0,"message":{"role":"assistant","content":"OK"},"finish_reason":"stop"}]}`)
		default:
			http.NotFound(w, r)
		}
	})

	p, err := provider.Find("copilot")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := p.Fetch(context.Background()); err != nil {
		t.Fatal(err)
	}

	s := New()
	listModels := func() []string {
		rec := httptest.NewRecorder()
		s.Handler().ServeHTTP(rec, httptest.NewRequest("GET", "/v1/models", nil))
		if rec.Code != 200 {
			t.Fatalf("/v1/models: %d %s", rec.Code, rec.Body.String())
		}
		var ids []string
		gjson.GetBytes(rec.Body.Bytes(), "data.#.id").ForEach(func(_, v gjson.Result) bool {
			ids = append(ids, v.String())
			return true
		})
		return ids
	}

	if !slices.Contains(listModels(), "copilot/gemini-4-neon") {
		t.Fatalf("expected copilot/gemini-4-neon initially, got %v", listModels())
	}

	// Upstream returns transient 400 model_not_supported -> model leaves /v1/models.
	reqBody := `{"model":"copilot/gemini-4-neon","messages":[{"role":"user","content":"hi"}],"stream":false}`
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(reqBody)))
	if rec.Code != 400 {
		t.Fatalf("expected 400 during outage, got %d: %s", rec.Code, rec.Body.String())
	}
	if slices.Contains(listModels(), "copilot/gemini-4-neon") {
		t.Fatalf("expected copilot/gemini-4-neon hidden after 400, got %v", listModels())
	}

	// Upstream recovers and serves 200 -> model immediately returns to /v1/models.
	failNeon.Store(false)
	rec = httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(reqBody)))
	if rec.Code != 200 {
		t.Fatalf("expected 200 after recovery, got %d: %s", rec.Code, rec.Body.String())
	}
	if !slices.Contains(listModels(), "copilot/gemini-4-neon") {
		t.Fatalf("expected copilot/gemini-4-neon back in /v1/models after 200, got %v", listModels())
	}
}
