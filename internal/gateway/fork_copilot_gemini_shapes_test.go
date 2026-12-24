package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"github.com/yetone/magpie/internal/provider"
)

func TestForkCopilotGeminiToolShapesNullableArrayWithType(t *testing.T) {
	p := provider.Provider{
		ID:      "copilot",
		Account: &provider.Account{Agent: "copilot"},
	}
	in := []byte(`{"model":"gemini-4-neon","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"edit","parameters":{"type":"object","properties":{"text_ranges":{"type":"array","anyOf":[{"type":"array","items":{"type":"string"}},{"type":"null"}]},"alt_ranges":{"type":"array","oneOf":[{"type":"array","items":{"type":"string"}},{"type":"null"}]},"enum_union":{"type":"array","enum":["a","b"],"anyOf":[{"type":"array","items":{"type":"string"}},{"type":"null"}]},"bare_list":{"type":"array"}}}}}]}`)

	shaped := copilotGeminiToolShapes(p, provider.Chat, in)
	out := geminiTypes(shaped, copilotGemini(p, shaped))

	var doc struct {
		Tools []struct {
			Function struct {
				Parameters struct {
					Properties map[string]map[string]any `json:"properties"`
				} `json:"parameters"`
			} `json:"function"`
		} `json:"tools"`
	}
	if err := json.Unmarshal(out, &doc); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	props := doc.Tools[0].Function.Parameters.Properties

	for _, name := range []string{"text_ranges", "enum_union"} {
		prop := props[name]
		if _, has := prop["type"]; has {
			t.Fatalf("%s still has outer type beside anyOf: %#v", name, prop)
		}
		if _, has := prop["items"]; has {
			t.Fatalf("%s gained orphaned items beside anyOf: %#v", name, prop)
		}
		if _, ok := prop["anyOf"].([]any); !ok {
			t.Fatalf("%s lost anyOf: %#v", name, prop)
		}
	}
	if _, has := props["alt_ranges"]["items"]; has {
		t.Fatalf("alt_ranges gained orphaned items beside oneOf: %#v", props["alt_ranges"])
	}
	bareItems, _ := props["bare_list"]["items"].(map[string]any)
	if bareItems == nil || bareItems["type"] != "string" {
		t.Fatalf("bare_list should still gain typed items, got %#v", props["bare_list"])
	}
}

func TestForkCopilotGeminiNullableArrayTypeList(t *testing.T) {
	p := provider.Provider{
		ID:      "copilot",
		Account: &provider.Account{Agent: "copilot"},
	}
	in := []byte(`{"model":"gemini-4-neon","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"missing_items":{"type":["array","null"]},"str_enum":{"type":["array","null"],"enum":["a","b"],"items":{"type":["string","null"]}},"int_enum":{"type":["array","null"],"enum":[0,1,2],"items":{"type":"integer"}}}}}}]}`)

	shaped := copilotGeminiToolShapes(p, provider.Chat, in)
	var doc struct {
		Tools []struct {
			Function struct {
				Parameters struct {
					Properties map[string]map[string]any `json:"properties"`
				} `json:"parameters"`
			} `json:"function"`
		} `json:"tools"`
	}
	if err := json.Unmarshal(shaped, &doc); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	props := doc.Tools[0].Function.Parameters.Properties

	if _, ok := props["missing_items"]["items"].(map[string]any); !ok {
		t.Fatalf("missing_items should gain items: {}, got %#v", props["missing_items"])
	}
	if _, has := props["str_enum"]["enum"]; has {
		t.Fatalf("str_enum should move array enum into items, got %#v", props["str_enum"])
	}
	strItems, _ := props["str_enum"]["items"].(map[string]any)
	if strItems == nil || len(asList(strItems["enum"])) != 2 {
		t.Fatalf("str_enum items missing moved enum: %#v", props["str_enum"])
	}
	if _, has := props["int_enum"]["enum"]; has {
		t.Fatalf("int_enum should drop non-string array enum, got %#v", props["int_enum"])
	}
	intItems, _ := props["int_enum"]["items"].(map[string]any)
	if intItems == nil || intItems["type"] != "integer" {
		t.Fatalf("int_enum should keep integer items: %#v", props["int_enum"])
	}

	alreadyFit := []byte(`{"model":"gemini-4-neon","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"ok_list":{"type":["array","null"],"items":{"type":"string"}}}}}}]}`)
	if got := copilotGeminiToolShapes(p, provider.Chat, alreadyFit); !bytes.Equal(got, alreadyFit) {
		t.Fatalf("already-fit nullable array should stay byte-for-byte unchanged:\ngot:  %s\nwant: %s", got, alreadyFit)
	}
}

func TestForkRemoteMagpieSkipsGeminiTypesOnForward(t *testing.T) {
	var (
		mu   sync.Mutex
		seen []byte
	)
	remote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		seen = b
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"id":"chatcmpl-1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
	}))
	defer remote.Close()

	s := New()
	p := provider.Provider{
		ID:     "remote-magpie",
		Name:   "Remote Magpie",
		Key:    "k",
		Preset: provider.RemoteMagpiePreset,
		Chat:   remote.URL + "/v1",
	}
	body := []byte(`{"model":"copilot/gemini-4-neon","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"send_email","parameters":{"type":"object","properties":{"cc":{"anyOf":[{"type":"array","items":{"type":"string"}},{"type":"null"}]}}}}}]}`)

	res, err := s.forwardOnce(context.Background(), p, provider.Chat, "/chat/completions", body, http.Header{})
	if err != nil {
		t.Fatalf("forwardOnce: %v", err)
	}
	res.Body.Close()

	mu.Lock()
	got := seen
	mu.Unlock()
	if len(got) == 0 {
		t.Fatalf("remote server received empty body")
	}

	var doc struct {
		Tools []struct {
			Function struct {
				Parameters struct {
					Properties map[string]map[string]any `json:"properties"`
				} `json:"parameters"`
			} `json:"function"`
		} `json:"tools"`
	}
	if err := json.Unmarshal(got, &doc); err != nil {
		t.Fatalf("unmarshal forwarded body: %v", err)
	}
	cc := doc.Tools[0].Function.Parameters.Properties["cc"]
	if _, has := cc["type"]; has {
		t.Fatalf("first hop injected type beside anyOf before remote magpie: %#v", cc)
	}
	if _, has := cc["items"]; has {
		t.Fatalf("first hop injected items beside anyOf before remote magpie: %#v", cc)
	}
	if _, ok := cc["anyOf"].([]any); !ok {
		t.Fatalf("first hop dropped anyOf: %#v", cc)
	}
}
