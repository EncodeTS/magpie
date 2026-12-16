package gateway

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/yetone/magpie/internal/provider"
)

// hasOrphanedRequired reports whether any object under node lists a required
// key that is absent from its own properties map (rejected 400 by Copilot's
// Gemini backend).
func hasOrphanedRequired(node any) string {
	switch v := node.(type) {
	case []any:
		for _, e := range v {
			if bad := hasOrphanedRequired(e); bad != "" {
				return bad
			}
		}
	case map[string]any:
		if req, ok := v["required"].([]any); ok {
			props, _ := v["properties"].(map[string]any)
			for _, r := range req {
				if name, ok := r.(string); ok {
					if _, has := props[name]; !has {
						return name
					}
				}
			}
		}
		for _, e := range v {
			if bad := hasOrphanedRequired(e); bad != "" {
				return bad
			}
		}
	}
	return ""
}

func TestCopilotGeminiMergeUnionPreservesPropertiesWithSiblingEmptyProperties(t *testing.T) {
	p := provider.Provider{Account: &provider.Account{Agent: "copilot"}}
	in := `{"model":"gemini-4-neon","tools":[{"type":"function","function":{"name":"query_records","parameters":{
		"type":"object",
		"properties":{
			"filter":{
				"type":"object",
				"properties":{},
				"anyOf":[
					{"type":"object","properties":{"mode":{"type":"string","enum":["summary"]},"limit":{"type":"integer"}},"required":["mode"],"additionalProperties":false},
					{"type":"object","properties":{"mode":{"type":"string","enum":["detail"]},"offset":{"type":"integer"}},"required":["mode"],"additionalProperties":false}
				]
			}
		},
		"required":["filter"]
	}}}]}`
	out := copilotGeminiToolShapes(p, provider.Chat, []byte(in))

	var parsed struct {
		Tools []struct {
			Function struct {
				Parameters map[string]any `json:"parameters"`
			} `json:"function"`
		} `json:"tools"`
	}
	if err := json.Unmarshal(out, &parsed); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	params := parsed.Tools[0].Function.Parameters
	if bad := hasOrphanedRequired(params); bad != "" {
		t.Fatalf("orphaned required field %q in %s", bad, string(out))
	}
	filter := params["properties"].(map[string]any)["filter"].(map[string]any)
	if _, hasAnyOf := filter["anyOf"]; hasAnyOf {
		t.Fatalf("expected anyOf folded, got %s", string(out))
	}
	props := filter["properties"].(map[string]any)
	for _, key := range []string{"mode", "limit", "offset"} {
		if _, ok := props[key]; !ok {
			t.Fatalf("missing merged property %q in %s", key, string(out))
		}
	}
	modeEnum := props["mode"].(map[string]any)["enum"].([]any)
	var gotEnum []string
	for _, e := range modeEnum {
		gotEnum = append(gotEnum, e.(string))
	}
	if !slices.Equal(gotEnum, []string{"summary", "detail"}) {
		t.Fatalf("mode enum = %v, want [summary detail]", gotEnum)
	}
	req := filter["required"].([]any)
	if len(req) != 1 || req[0] != "mode" {
		t.Fatalf("required = %v, want [mode]", req)
	}
}

func TestCopilotGeminiMergeUnionMergesNonEmptyParentAndBranchPropertiesAndRequired(t *testing.T) {
	p := provider.Provider{Account: &provider.Account{Agent: "copilot"}}
	in := `{"model":"gemini-4-neon","tools":[{"type":"function","function":{"name":"query_records","parameters":{
		"type":"object",
		"properties":{
			"filter":{
				"type":"object",
				"properties":{"tenant":{"type":"string"},"mode":{"type":"string","enum":["base"]}},
				"required":["tenant"],
				"anyOf":[
					{"type":"object","properties":{"mode":{"type":"string","enum":["summary"]},"limit":{"type":"integer"}},"required":["mode"]},
					{"type":"object","properties":{"mode":{"type":"string","enum":["detail"]},"offset":{"type":"integer"}},"required":["mode"]}
				]
			}
		}
	}}}]}`
	out := copilotGeminiToolShapes(p, provider.Chat, []byte(in))

	var parsed struct {
		Tools []struct {
			Function struct {
				Parameters map[string]any `json:"parameters"`
			} `json:"function"`
		} `json:"tools"`
	}
	if err := json.Unmarshal(out, &parsed); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	filter := parsed.Tools[0].Function.Parameters["properties"].(map[string]any)["filter"].(map[string]any)
	props := filter["properties"].(map[string]any)
	for _, key := range []string{"tenant", "mode", "limit", "offset"} {
		if _, ok := props[key]; !ok {
			t.Fatalf("missing property %q in %s", key, string(out))
		}
	}
	var gotReq []string
	for _, r := range filter["required"].([]any) {
		gotReq = append(gotReq, r.(string))
	}
	if !slices.Equal(gotReq, []string{"mode", "tenant"}) {
		t.Fatalf("required = %v, want [mode tenant]", gotReq)
	}
}

func TestCopilotGeminiMergeUnionEmptySecondBranchKeepsFirstBranchProperties(t *testing.T) {
	p := provider.Provider{Account: &provider.Account{Agent: "copilot"}}
	in := `{"model":"gemini-4-neon","tools":[{"type":"function","function":{"name":"compare_items","parameters":{
		"type":"object",
		"properties":{
			"left":{
				"type":"object",
				"properties":{},
				"anyOf":[
					{"type":"object","properties":{"id":{"type":"string"},"kind":{"type":"string","enum":["ref"]}},"required":["id","kind"]},
					{"type":"object","properties":{}}
				]
			}
		}
	}}}]}`
	out := copilotGeminiToolShapes(p, provider.Chat, []byte(in))
	if !strings.Contains(string(out), `"id":{"type":"string"}`) || !strings.Contains(string(out), `"kind":{"enum":["ref"],"type":"string"}`) {
		t.Fatalf("expected branch properties preserved when parent had properties:{}, got %s", string(out))
	}
}

func TestCopilotGeminiMergeUnionNullableWithSiblingEmptyProperties(t *testing.T) {
	p := provider.Provider{Account: &provider.Account{Agent: "copilot"}}
	// Multi-branch nullable union with outer properties:{}
	inMulti := `{"model":"gemini-4-neon","tools":[{"type":"function","function":{"name":"t","parameters":{
		"type":"object",
		"properties":{
			"filter":{
				"type":"object",
				"properties":{},
				"anyOf":[
					{"type":"object","properties":{"mode":{"type":"string","enum":["a"]}},"required":["mode"]},
					{"type":"object","properties":{"mode":{"type":"string","enum":["b"]}},"required":["mode"]},
					{"type":"null"}
				]
			}
		}
	}}}]}`
	outMulti := copilotGeminiToolShapes(p, provider.Chat, []byte(inMulti))
	var parsed map[string]any
	if err := json.Unmarshal(outMulti, &parsed); err != nil {
		t.Fatal(err)
	}
	if bad := hasOrphanedRequired(parsed); bad != "" {
		t.Fatalf("orphaned required %q in nullable multi-branch union: %s", bad, string(outMulti))
	}
	if !strings.Contains(string(outMulti), `"mode":{"enum":["a","b"],"type":"string"}`) {
		t.Fatalf("expected merged mode property inside nullable anyOf, got %s", string(outMulti))
	}

	// Single-branch nullable union with outer type + empty properties:{}
	inSingle := `{"model":"gemini-4-neon","tools":[{"type":"function","function":{"name":"t","parameters":{
		"type":"object",
		"properties":{
			"filter":{
				"type":"object",
				"properties":{},
				"anyOf":[
					{"type":"object","properties":{"mode":{"type":"string"}},"required":["mode"]},
					{"type":"null"}
				]
			}
		}
	}}}]}`
	outSingle := copilotGeminiToolShapes(p, provider.Chat, []byte(inSingle))
	var parsedSingle struct {
		Tools []struct {
			Function struct {
				Parameters map[string]any `json:"parameters"`
			} `json:"function"`
		} `json:"tools"`
	}
	if err := json.Unmarshal(outSingle, &parsedSingle); err != nil {
		t.Fatal(err)
	}
	filter := parsedSingle.Tools[0].Function.Parameters["properties"].(map[string]any)["filter"].(map[string]any)
	if _, hasType := filter["type"]; hasType {
		t.Fatalf("expected outer type stripped beside nullable anyOf, got %s", string(outSingle))
	}
	if _, hasProps := filter["properties"]; hasProps {
		t.Fatalf("expected outer empty properties stripped beside nullable anyOf, got %s", string(outSingle))
	}
}

func TestCopilotGeminiEndToEndSiblingEmptyPropertiesAnyOf(t *testing.T) {
	var sent []string
	copilotTurnFake(t, map[string]string{"gemini-4-neon": `["/chat/completions"]`}, nil,
		func(m string, b []byte) bool {
			var body struct {
				Tools []struct {
					Function struct {
						Parameters any `json:"parameters"`
					} `json:"function"`
				} `json:"tools"`
			}
			json.Unmarshal(b, &body)
			for _, tool := range body.Tools {
				if badGeminiShape(tool.Function.Parameters, true) != "" || hasOrphanedRequired(tool.Function.Parameters) != "" {
					return true
				}
			}
			return false
		}, "invalid request body", http.StatusBadRequest, &sent)

	req := `{"model":"copilot/gemini-4-neon","stream":false,"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"query_records","parameters":{
		"type":"object",
		"properties":{
			"filter":{
				"type":"object",
				"properties":{},
				"anyOf":[
					{"type":"object","properties":{"mode":{"type":"string","enum":["summary"]},"limit":{"type":"integer"}},"required":["mode"],"additionalProperties":false},
					{"type":"object","properties":{"mode":{"type":"string","enum":["detail"]},"offset":{"type":"integer"}},"required":["mode"],"additionalProperties":false}
				]
			}
		},
		"required":["filter"]
	}}}]}`
	rec := httptest.NewRecorder()
	New().Handler().ServeHTTP(rec, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(req)))
	if rec.Code != 200 {
		t.Fatalf("status=%d body=%s", rec.Code, rec.Body.String())
	}
	if len(sent) != 1 || !strings.Contains(sent[0], `"limit":{"type":"integer"}`) || !strings.Contains(sent[0], `"required":["mode"]`) {
		t.Fatalf("unexpected upstream body: %v", sent)
	}
}
