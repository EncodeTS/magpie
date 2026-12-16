package gateway

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/tidwall/gjson"
)

func TestOpenRouterWebSearchUsesServerTool(t *testing.T) {
	parallel := true
	fnTool := Tool{
		Name:        "exec_command",
		Description: "run shell",
		Schema:      json.RawMessage(`{"type":"object","properties":{"cmd":{"type":"string"}}}`),
	}

	t.Run("standalone web_search emits server tool without legacy plugin", func(t *testing.T) {
		r := &Request{
			Model:     "deepseek/deepseek-v4.1-flash-1214",
			Messages:  []Message{{Role: "user", Parts: []Part{{Kind: Text, Text: "hi"}}}},
			WebSearch: true,
		}
		got := buildChat(r, r.Model, "openrouter.ai", false)
		if gjson.GetBytes(got, "plugins").Exists() {
			t.Fatalf("unexpected legacy plugins field: %s", got)
		}
		tools := gjson.GetBytes(got, "tools").Array()
		if len(tools) != 1 || tools[0].Get("type").String() != "openrouter:web_search" {
			t.Fatalf("want single openrouter:web_search tool, got %s", got)
		}
	})

	t.Run("agent loop preserves function tools and appends openrouter:web_search", func(t *testing.T) {
		r := &Request{
			Model:      "deepseek/deepseek-v4.1-flash-1214",
			Messages:   []Message{{Role: "user", Parts: []Part{{Kind: Text, Text: "inspect repo"}}}},
			Tools:      []Tool{fnTool},
			ToolChoice: "auto",
			Parallel:   &parallel,
			WebSearch:  true,
		}
		got := buildChat(r, r.Model, "openrouter.ai", false)
		if gjson.GetBytes(got, "plugins").Exists() {
			t.Fatalf("unexpected legacy plugins field: %s", got)
		}
		tools := gjson.GetBytes(got, "tools").Array()
		if len(tools) != 2 {
			t.Fatalf("want 2 tools, got %d: %s", len(tools), got)
		}
		if tools[0].Get("type").String() != "function" || tools[0].Get("function.name").String() != "exec_command" {
			t.Fatalf("first tool altered: %s", tools[0].Raw)
		}
		if tools[1].Get("type").String() != "openrouter:web_search" {
			t.Fatalf("second tool not openrouter:web_search: %s", tools[1].Raw)
		}
		if gjson.GetBytes(got, "tool_choice").String() != "auto" || !gjson.GetBytes(got, "parallel_tool_calls").Bool() {
			t.Fatalf("tool_choice/parallel_tool_calls lost: %s", got)
		}
	})

	t.Run("cache-only external_web_access false suppresses OpenRouter web search", func(t *testing.T) {
		body := []byte(`{
			"model": "openrouter/deepseek/deepseek-v4.1-flash-1214",
			"input": "Reply OK.",
			"stream": true,
			"tools": [
				{"type": "web_search", "external_web_access": false},
				{"type": "function", "name": "read_file", "parameters": {"type": "object"}}
			]
		}`)
		r, err := parseResponses(body)
		if err != nil {
			t.Fatalf("parseResponses: %v", err)
		}
		got := buildChat(r, "deepseek/deepseek-v4.1-flash-1214", "openrouter.ai", false)
		if gjson.GetBytes(got, "plugins").Exists() {
			t.Fatalf("unexpected plugins on cache-only request: %s", got)
		}
		if strings.Contains(string(got), "openrouter:web_search") {
			t.Fatalf("unexpected openrouter:web_search on cache-only request: %s", got)
		}
		tools := gjson.GetBytes(got, "tools").Array()
		if len(tools) != 1 || tools[0].Get("function.name").String() != "read_file" {
			t.Fatalf("function tool should be preserved alone, got: %s", got)
		}
	})

	t.Run("live external_web_access true emits openrouter:web_search alongside functions", func(t *testing.T) {
		body := []byte(`{
			"model": "openrouter/deepseek/deepseek-v4.1-flash-1214",
			"input": "Inspect repo.",
			"stream": true,
			"tools": [
				{"type": "web_search", "external_web_access": true},
				{"type": "function", "name": "read_file", "parameters": {"type": "object"}}
			]
		}`)
		r, err := parseResponses(body)
		if err != nil {
			t.Fatalf("parseResponses: %v", err)
		}
		got := buildChat(r, "deepseek/deepseek-v4.1-flash-1214", "openrouter.ai", false)
		if gjson.GetBytes(got, "plugins").Exists() {
			t.Fatalf("unexpected legacy plugins: %s", got)
		}
		tools := gjson.GetBytes(got, "tools").Array()
		if len(tools) != 2 || tools[0].Get("function.name").String() != "read_file" || tools[1].Get("type").String() != "openrouter:web_search" {
			t.Fatalf("unexpected tools: %s", got)
		}
	})

	t.Run("tool_choice none suppresses openrouter:web_search", func(t *testing.T) {
		r := &Request{
			Model:      "deepseek/deepseek-v4.1-flash-1214",
			Messages:   []Message{{Role: "user", Parts: []Part{{Kind: Text, Text: "hi"}}}},
			Tools:      []Tool{fnTool},
			ToolChoice: "none",
			WebSearch:  true,
		}
		got := buildChat(r, r.Model, "openrouter.ai", false)
		if gjson.GetBytes(got, "plugins").Exists() || strings.Contains(string(got), "openrouter:web_search") {
			t.Fatalf("unexpected web search when tool_choice=none: %s", got)
		}
	})

	t.Run("parseChat recognizes openrouter:web_search", func(t *testing.T) {
		r, err := parseChat([]byte(`{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"openrouter:web_search"}]}`))
		if err != nil {
			t.Fatalf("parseChat: %v", err)
		}
		if !r.WebSearch {
			t.Fatalf("expected WebSearch=true")
		}
		if len(r.Tools) != 0 {
			t.Fatalf("expected 0 function tools, got %+v", r.Tools)
		}
	})
}
