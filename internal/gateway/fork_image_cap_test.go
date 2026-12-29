package gateway

import (
	"encoding/json"
	"fmt"
	"image/png"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/yetone/magpie/internal/codexsummary"
	"github.com/yetone/magpie/internal/provider"
)

func postCodexResponses(t *testing.T, s *Server, body string) *httptest.ResponseRecorder {
	t.Helper()
	rec := httptest.NewRecorder()
	req := httptest.NewRequest("POST", CodexPath+"/responses", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	s.Handler().ServeHTTP(rec, req)
	return rec
}

func postV1Responses(t *testing.T, s *Server, body string) *httptest.ResponseRecorder {
	t.Helper()
	rec := httptest.NewRecorder()
	req := httptest.NewRequest("POST", "/v1/responses", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	s.Handler().ServeHTTP(rec, req)
	return rec
}

func compactedResponsesBody(model string, histShots int, currShots int, includeToolFollowUp bool) string {
	var items []any
	for i := range histShots {
		items = append(items, map[string]any{
			"type": "message",
			"role": "user",
			"content": []any{
				map[string]any{"type": "input_text", "text": fmt.Sprintf("old turn %d", i)},
				map[string]any{"type": "input_image", "image_url": capShot(i)},
			},
		})
	}
	items = append(items,
		map[string]any{
			"type":    "message",
			"role":    "developer",
			"content": []any{map[string]any{"type": "input_text", "text": "system instructions"}},
		},
		map[string]any{
			"type":    "message",
			"role":    "user",
			"content": []any{map[string]any{"type": "input_text", "text": "# AGENTS.md instructions"}},
		},
		map[string]any{
			"type":    "function_call_output",
			"call_id": "",
			"output":  "orphaned notification",
		},
	)
	currContent := []any{map[string]any{"type": "input_text", "text": "deploy now"}}
	for i := range currShots {
		currContent = append(currContent, map[string]any{"type": "input_image", "image_url": capShot(90 + i)})
	}
	items = append(items,
		map[string]any{
			"type":    "message",
			"role":    "user",
			"content": currContent,
		},
		map[string]any{
			"type":              "compaction",
			"id":                "cmp_magpie_test",
			"encrypted_content": codexsummary.Encrypted("Earlier turns were compacted."),
		},
	)
	if includeToolFollowUp {
		items = append(items,
			map[string]any{
				"type":      "function_call",
				"call_id":   "call_follow_1",
				"name":      "exec_command",
				"arguments": `{"cmd":"git status"}`,
			},
			map[string]any{
				"type":    "function_call_output",
				"call_id": "call_follow_1",
				"output":  "clean",
			},
		)
	}
	payload := map[string]any{
		"model":            model,
		"stream":           false,
		"store":            false,
		"prompt_cache_key": "sess-post-compact-test",
		"tools": []any{
			map[string]any{
				"type":       "function",
				"name":       "exec_command",
				"parameters": map[string]any{"type": "object"},
			},
		},
		"input": items,
	}
	b, _ := json.Marshal(payload)
	return string(b)
}

func TestForkImageCapPostCompactionZeroCurrentImages(t *testing.T) {
	var sent []string
	var refused atomic.Int32
	copilotTurnFake(t, map[string]string{"gemini-4-neon": `["/chat/completions"]`}, nil,
		overTen(&refused), "too many images: maximum allowed for model gemini-4-neon is 10, got 12", http.StatusBadRequest, &sent)
	s := New()

	body := compactedResponsesBody("copilot/gemini-4-neon", 12, 0, false)
	rec := postCodexResponses(t, s, body)
	if rec.Code != 200 {
		t.Fatalf("post-compact 0-current failed: %d %s", rec.Code, rec.Body.String())
	}
	if len(sent) != 1 || refused.Load() != 1 {
		t.Fatalf("expected 1 answered and 1 cap-learning refusal, got %d answered %d refused", len(sent), refused.Load())
	}
	got := sent[0]
	if n := strings.Count(got, `"type":"image_url"`); n != 10 {
		t.Fatalf("expected 10 images sent, got %d", n)
	}
	if strings.Contains(got, "SHOT00") || strings.Contains(got, "SHOT01") || !strings.Contains(got, "SHOT02") || !strings.Contains(got, "SHOT11") {
		t.Fatalf("expected oldest 2 history shots omitted and SHOT02..SHOT11 kept")
	}
	if strings.Contains(got, chatImgOriginKey) {
		t.Fatalf("internal sentinel key %q leaked into wire JSON", chatImgOriginKey)
	}

	rec = postCodexResponses(t, s, body)
	if rec.Code != 200 || len(sent) != 2 || refused.Load() != 1 {
		t.Fatalf("second post-compact turn: code=%d sent=%d refused=%d", rec.Code, len(sent), refused.Load())
	}
}

func TestForkImageCapPostCompactionOneCurrentImage(t *testing.T) {
	var sent []string
	var refused atomic.Int32
	copilotTurnFake(t, map[string]string{"gemini-4-neon": `["/chat/completions"]`}, nil,
		overTen(&refused), "too many images: maximum allowed for model gemini-4-neon is 10, got 13", http.StatusBadRequest, &sent)
	s := New()

	body := compactedResponsesBody("copilot/gemini-4-neon", 12, 1, false)
	rec := postCodexResponses(t, s, body)
	if rec.Code != 200 {
		t.Fatalf("post-compact 1-current failed: %d %s", rec.Code, rec.Body.String())
	}
	got := sent[0]
	if n := strings.Count(got, `"type":"image_url"`); n != 10 {
		t.Fatalf("expected 10 images sent, got %d", n)
	}
	if strings.Contains(got, "SHOT00") || strings.Contains(got, "SHOT01") || strings.Contains(got, "SHOT02") {
		t.Fatalf("expected oldest 3 historical shots omitted")
	}
	if !strings.Contains(got, "SHOT03") || !strings.Contains(got, "SHOT11") || !strings.Contains(got, "SHOT90") {
		t.Fatalf("expected newest 9 history shots + current SHOT90 kept")
	}
}

func TestForkImageCapPostCompactionToolFollowUp(t *testing.T) {
	var sent []string
	var refused atomic.Int32
	copilotTurnFake(t, map[string]string{"gemini-4-neon": `["/chat/completions"]`}, nil,
		overTen(&refused), "too many images: maximum allowed for model gemini-4-neon is 10, got 12", http.StatusBadRequest, &sent)
	s := New()

	body := compactedResponsesBody("copilot/gemini-4-neon", 12, 0, true)
	rec := postCodexResponses(t, s, body)
	if rec.Code != 200 {
		t.Fatalf("post-compact tool follow-up failed: %d %s", rec.Code, rec.Body.String())
	}
	got := sent[0]
	if n := strings.Count(got, `"type":"image_url"`); n != 10 {
		t.Fatalf("expected 10 images sent, got %d", n)
	}
	if strings.Contains(got, "SHOT00") || strings.Contains(got, "SHOT01") || !strings.Contains(got, "SHOT02") {
		t.Fatalf("expected oldest 2 historical shots omitted on tool follow-up turn")
	}
}

func TestForkImageCapToolCarrierDoesNotDropCurrentHumanImage(t *testing.T) {
	var sent []string
	var refused atomic.Int32
	copilotTurnFake(t, map[string]string{"gemini-4-neon": `["/chat/completions"]`}, nil,
		overTen(&refused), "too many images: maximum allowed for model gemini-4-neon is 10, got 12", http.StatusBadRequest, &sent)
	s := New()

	var toolOut []any
	toolOut = append(toolOut, map[string]any{"type": "input_text", "text": "captured screenshots"})
	for i := range 10 {
		toolOut = append(toolOut, map[string]any{"type": "input_image", "image_url": capShot(i)})
	}
	toolOut = append(toolOut, map[string]any{"type": "input_image", "image_url": capShot(90)})

	payload := map[string]any{
		"model":  "copilot/gemini-4-neon",
		"stream": false,
		"input": []any{
			map[string]any{
				"type": "message",
				"role": "user",
				"content": []any{
					map[string]any{"type": "input_text", "text": "inspect this reference screenshot"},
					map[string]any{"type": "input_image", "image_url": capShot(90)},
				},
			},
			map[string]any{
				"type":      "function_call",
				"call_id":   "call_shot_1",
				"name":      "capture",
				"arguments": `{}`,
			},
			map[string]any{
				"type":    "function_call_output",
				"call_id": "call_shot_1",
				"output":  toolOut,
			},
		},
	}
	b, _ := json.Marshal(payload)
	rec := postV1Responses(t, s, string(b))
	if rec.Code != 200 {
		t.Fatalf("tool carrier turn failed: %d %s", rec.Code, rec.Body.String())
	}
	got := sent[0]
	if n := strings.Count(got, `"type":"image_url"`); n != 10 {
		t.Fatalf("expected 10 images sent, got %d", n)
	}
	if !strings.Contains(got, "SHOT90") {
		t.Fatalf("current human image SHOT90 was dropped")
	}
	if strings.Contains(got, "SHOT00") {
		t.Fatalf("expected oldest tool image SHOT00 to be dropped")
	}
	if !strings.Contains(got, "SHOT01") || !strings.Contains(got, "SHOT09") {
		t.Fatalf("expected newest 9 tool images SHOT01..SHOT09 to remain")
	}
	if !strings.Contains(got, imageShownEarlier) {
		t.Fatalf("expected duplicate tool image after kept human image to use imageShownEarlier: %.400s", got)
	}
	if strings.Contains(got, imageShownLater) {
		t.Fatalf("post-anchor duplicate must not claim image appears later")
	}
}

func TestForkImageCapSearchAndSilentAssistantMergesPreserveProvenance(t *testing.T) {
	req := &Request{
		Model: "gemini-4-neon",
		Messages: []Message{
			{Role: "user", Parts: []Part{
				{Kind: Text, Text: "earlier"},
				{Kind: Image, MediaType: "image/png", Data: "iVBORw0KGgoOLD00" + strings.Repeat("A", 64)},
				{Kind: Image, MediaType: "image/png", Data: "iVBORw0KGgoOLD01" + strings.Repeat("A", 64)},
			}},
			{Role: "assistant", Parts: []Part{{Kind: Text, Text: ""}}},
			{Role: "user", Parts: []Part{
				{Kind: Text, Text: "latest"},
				{Kind: Image, MediaType: "image/png", Data: "iVBORw0KGgoCUR99" + strings.Repeat("A", 64)},
			}},
		},
	}
	markLatestUserImages(req.Messages)
	req.imagesMarked = true
	body, prov := buildChatWithProvenance(req, "gemini-4-neon", "api.githubcopilot.com", false)
	if prov == nil || len(prov.roles) != 3 {
		t.Fatalf("expected 3 provenance entries, got %+v", prov)
	}
	if prov.roles[0] != imgOriginHistory || prov.roles[1] != imgOriginHistory || prov.roles[2] != imgOriginCurrentUser {
		t.Fatalf("unexpected roles after silent-assistant merge: %+v", prov.roles)
	}
	out, left, nextProv, ok := withoutImagesOverWithProvenance(provider.Chat, body, 2, prov)
	if !ok || left != 1 || nextProv == nil || len(nextProv.roles) != 2 {
		t.Fatalf("trim failed: ok=%v left=%d nextProv=%+v", ok, left, nextProv)
	}
	if strings.Contains(string(out), "OLD00") || !strings.Contains(string(out), "OLD01") || !strings.Contains(string(out), "CUR99") {
		t.Fatalf("expected OLD00 dropped and OLD01+CUR99 kept: %s", out)
	}

	rawResp := `{"model":"gemini-4-neon","input":[` +
		`{"type":"message","role":"user","content":[{"type":"input_text","text":"old"},{"type":"input_image","image_url":"` + capShot(1) + `"},{"type":"input_image","image_url":"` + capShot(2) + `"}]},` +
		`{"type":"web_search_call","id":"ws_1","action":{"query":"go test"}},` +
		`{"type":"message","role":"user","content":[{"type":"input_text","text":"now"},{"type":"input_image","image_url":"` + capShot(95) + `"}]}` +
		`]}`
	parsed, err := parseResponses([]byte(rawResp))
	if err != nil {
		t.Fatal(err)
	}
	parsed.Messages = searchRoundsBack(parsed.Messages, "web_search")
	body2, prov2 := buildChatWithProvenance(parsed, "gemini-4-neon", "api.githubcopilot.com", false)
	if prov2 == nil || len(prov2.roles) != 3 {
		t.Fatalf("expected 3 provenance entries after searchRoundsBack, got %+v", prov2)
	}
	if prov2.roles[0] != imgOriginHistory || prov2.roles[1] != imgOriginHistory || prov2.roles[2] != imgOriginCurrentUser {
		t.Fatalf("unexpected roles after searchRoundsBack: %+v", prov2.roles)
	}
	out2, left2, _, ok2 := withoutImagesOverWithProvenance(provider.Chat, body2, 2, prov2)
	if !ok2 || left2 != 1 || strings.Contains(string(out2), "SHOT01") || !strings.Contains(string(out2), "SHOT95") {
		t.Fatalf("searchRoundsBack trim failed: ok=%v left=%d out=%s", ok2, left2, out2)
	}
}

func TestForkImageCapMixedURLAndInlineAlignment(t *testing.T) {
	resetImageBudgetCacheForTest()
	oldPNG := makeTestOpaquePNG(520, 520, 11, png.BestCompression, nil)
	oldURL := toDataURL("image/png", oldPNG)
	body := []byte(fmt.Sprintf(`{"model":"gemini-4-neon","messages":[{"role":"user","content":[`+
		`{"type":"text","text":"old"},`+
		`{"type":"image_url","image_url":{"url":%q}},`+
		`{"type":"text","text":"new"},`+
		`{"type":"image_url","image_url":{"url":"https://example.com/cur.png"}}`+
		`]}]}`, oldURL))
	prov := &imageProvenance{roles: []imageOrigin{imgOriginHistory, imgOriginCurrentUser}}

	imgs, totalOcc := collectBudgetImagesWithProvenance(provider.Chat, body, prov)
	if totalOcc != 2 || len(imgs) != 1 {
		t.Fatalf("expected totalOcc=2 len(imgs)=1, got totalOcc=%d len=%d", totalOcc, len(imgs))
	}
	if imgs[0].isProtected {
		t.Fatalf("old inline image must remain unprotected history when current image is a filtered remote URL")
	}

	out, dropped, _, nextProv, ok := fitImageBudgetWithProvenance(provider.Chat, body, budgetFitOptions{
		hardCap:     1024,
		triggerCap:  1024,
		softTarget:  1024,
		protTarget:  1024,
		dropTrigger: 1024,
		prov:        prov,
	})
	if !ok || dropped != 1 || !strings.Contains(string(out), "https://example.com/cur.png") {
		t.Fatalf("expected old inline image dropped and current URL preserved: ok=%v dropped=%d", ok, dropped)
	}
	if nextProv == nil || len(nextProv.roles) != 1 || nextProv.roles[0] != imgOriginCurrentUser {
		t.Fatalf("expected filtered nextProv=[current], got %+v", nextProv)
	}
}

func TestForkImageCapStickyTierSkipsProtectedCurrentImage(t *testing.T) {
	resetImageBudgetCacheForTest()
	shotPNG := makeTestOpaquePNG(480, 480, 29, png.BestCompression, nil)
	shotURL := toDataURL("image/png", shotPNG)
	body := []byte(fmt.Sprintf(`{"model":"gemini-4-neon","messages":[{"role":"user","content":[`+
		`{"type":"image_url","image_url":{"url":%q}},`+
		`{"type":"image_url","image_url":{"url":%q}}`+
		`]}]}`, shotURL, shotURL))
	prov := &imageProvenance{roles: []imageOrigin{imgOriginHistory, imgOriginCurrentUser}}
	imgs, _ := collectBudgetImagesWithProvenance(provider.Chat, body, prov)
	if len(imgs) != 2 || imgs[0].isProtected || !imgs[1].isProtected {
		t.Fatalf("expected [history, protected], got %+v", imgs)
	}

	out, _, _, _, ok := fitImageBudgetWithProvenance(provider.Chat, body, budgetFitOptions{
		hardCap:     10 << 20,
		triggerCap:  10 << 20,
		softTarget:  10 << 20,
		protTarget:  10 << 20,
		dropTrigger: 10 << 20,
		prov:        prov,
		stickyTier: func(msgIdx int, hash [32]byte) int {
			if msgIdx == 0 && hash == imgs[0].hash {
				return 2
			}
			return 0
		},
	})
	if !ok {
		t.Fatalf("fit failed")
	}
	if strings.Count(string(out), "data:image/jpeg;base64,") != 1 || strings.Count(string(out), "data:image/png;base64,") != 1 {
		t.Fatalf("expected 1 JPEG (history sticky) and 1 PNG (protected current), got jpeg=%d png=%d",
			strings.Count(string(out), "data:image/jpeg;base64,"),
			strings.Count(string(out), "data:image/png;base64,"))
	}
}

func TestForkImageCapCombinedCountAndByteBudgetPostCompaction(t *testing.T) {
	resetImageBudgetCacheForTest()
	var sent []string
	var refused atomic.Int32
	copilotTurnFake(t, map[string]string{"gemini-4-neon": `["/chat/completions"]`}, nil,
		func(_ string, b []byte) bool {
			if strings.Count(string(b), `"type":"image_url"`) > 10 {
				refused.Add(1)
				return true
			}
			if len(b) > copilotChatHardCap {
				t.Errorf("request exceeded 5 MiB byte cap after count cap: %d", len(b))
			}
			return false
		},
		"too many images: maximum allowed for model gemini-4-neon is 10, got 12", http.StatusBadRequest, &sent)
	s := New()

	var items []any
	for i := range 12 {
		raw := makeTestOpaquePNG(920, 620, byte(i+1), png.NoCompression, nil)
		items = append(items, map[string]any{
			"type": "message",
			"role": "user",
			"content": []any{
				map[string]any{"type": "input_text", "text": fmt.Sprintf("old big shot %d", i)},
				map[string]any{"type": "input_image", "image_url": toDataURL("image/png", raw)},
			},
		})
	}
	items = append(items,
		map[string]any{"type": "message", "role": "user", "content": []any{map[string]any{"type": "input_text", "text": "continue"}}},
		map[string]any{"type": "compaction", "id": "cmp_1", "encrypted_content": codexsummary.Encrypted("compacted")},
	)
	b, _ := json.Marshal(map[string]any{"model": "copilot/gemini-4-neon", "stream": false, "input": items})
	rec := postCodexResponses(t, s, string(b))
	if rec.Code != 200 {
		t.Fatalf("combined count+byte post-compact failed: %d %s", rec.Code, rec.Body.String())
	}
	if len(sent) != 1 {
		t.Fatalf("expected 1 successful upstream call, got %d", len(sent))
	}
	if n := strings.Count(sent[0], `"type":"image_url"`); n > 10 {
		t.Fatalf("expected <= 10 images, got %d", n)
	}
	if len(sent[0]) > copilotChatHardCap {
		t.Fatalf("expected wire body <= 5 MiB, got %d", len(sent[0]))
	}
}

func TestForkImageCapSingleMessageOverflowNoBlindRetriesAndNote(t *testing.T) {
	var sent []string
	var refused atomic.Int32
	copilotTurnFake(t, map[string]string{"gemini-4-neon": `["/chat/completions"]`}, nil,
		overTen(&refused), "too many images: maximum allowed for model gemini-4-neon is 10, got 12", http.StatusBadRequest, &sent)
	s := New()

	content := []any{map[string]any{"type": "input_text", "text": "compare all 12 screens"}}
	for i := range 12 {
		content = append(content, map[string]any{"type": "input_image", "image_url": capShot(i)})
	}
	payload := map[string]any{
		"model":            "copilot/gemini-4-neon",
		"stream":           false,
		"prompt_cache_key": "sess-no-blind-retry",
		"tools": []any{
			map[string]any{"type": "image_generation"},
			map[string]any{"type": "function", "name": "shell", "parameters": map[string]any{"type": "object"}},
		},
		"input": []any{
			map[string]any{"type": "message", "role": "user", "content": content},
		},
	}
	b, _ := json.Marshal(payload)
	rec := postV1Responses(t, s, string(b))
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400, got %d %s", rec.Code, rec.Body.String())
	}
	if refused.Load() != 1 || len(sent) != 0 {
		t.Fatalf("expected exactly 1 upstream refusal and 0 blind retries, got refused=%d sent=%d", refused.Load(), len(sent))
	}
	errText := rec.Body.String()
	if !strings.Contains(errText, "too many images") || !strings.Contains(errText, "accepts at most 10 images per request") {
		t.Fatalf("expected actionable image cap note in error, got: %s", errText)
	}
}

func TestForkImageCapGroupFailoverPreservesAllImagesAndDoesNotRest(t *testing.T) {
	var copilotSent []string
	var copilotRefused atomic.Int32
	copilotTurnFake(t, map[string]string{"gemini-4-neon": `["/chat/completions"]`}, nil,
		overTen(&copilotRefused), "too many images: maximum allowed for model gemini-4-neon is 10, got 12", http.StatusBadRequest, &copilotSent)

	var fallbackMu sync.Mutex
	var fallbackBodies []string
	fallbackUp := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		fallbackMu.Lock()
		fallbackBodies = append(fallbackBodies, string(b))
		fallbackMu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, sse(
			`data: {"id":"fb1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":"ALL12SEEN"}}]}`,
			`data: {"id":"fb1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2}}`,
			`data: [DONE]`))
	}))
	t.Cleanup(fallbackUp.Close)
	if err := provider.Save(provider.Provider{
		ID:     "vision-spare",
		Name:   "Vision Spare",
		Key:    "k",
		Chat:   fallbackUp.URL + "/v1",
		Models: []string{"m1"},
	}); err != nil {
		t.Fatal(err)
	}
	if err := provider.SaveGroup(provider.Group{
		ID:       "vision-group",
		Name:     "Vision Group",
		Members:  []string{"copilot/gemini-4-neon", "vision-spare/m1"},
		Routing:  provider.Ordered,
		Affinity: provider.AffinityOff,
	}); err != nil {
		t.Fatal(err)
	}

	s := New()
	content := []any{map[string]any{"type": "input_text", "text": "analyze all 12"}}
	for i := range 12 {
		content = append(content, map[string]any{"type": "input_image", "image_url": capShot(i)})
	}
	b, _ := json.Marshal(map[string]any{
		"model":  "group/vision-group",
		"stream": false,
		"input":  []any{map[string]any{"type": "message", "role": "user", "content": content}},
	})
	rec := postV1Responses(t, s, string(b))
	if rec.Code != 200 {
		t.Fatalf("group failover failed: %d %s", rec.Code, rec.Body.String())
	}
	if copilotRefused.Load() != 1 {
		t.Fatalf("expected 1 refusal from copilot, got %d", copilotRefused.Load())
	}
	fallbackMu.Lock()
	fbCount := len(fallbackBodies)
	fbFirst := ""
	if fbCount > 0 {
		fbFirst = fallbackBodies[0]
	}
	fallbackMu.Unlock()
	if fbCount != 1 {
		t.Fatalf("expected 1 call to vision-spare, got %d", fbCount)
	}
	if n := strings.Count(fbFirst, `"type":"image_url"`); n != 12 {
		t.Fatalf("fallback member should receive all 12 images intact, got %d", n)
	}

	b1, _ := json.Marshal(map[string]any{
		"model":  "group/vision-group",
		"stream": false,
		"input": []any{
			map[string]any{"type": "message", "role": "user", "content": []any{
				map[string]any{"type": "input_text", "text": "one image"},
				map[string]any{"type": "input_image", "image_url": capShot(1)},
			}},
		},
	})
	rec1 := postV1Responses(t, s, string(b1))
	if rec1.Code != 200 || len(copilotSent) != 1 {
		t.Fatalf("copilot should not be rested after image-cap failover: code=%d copilotSent=%d", rec1.Code, len(copilotSent))
	}

	// Verify errors=pass on an API-key provider disables image-cap group failover.
	passUp := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		fmt.Fprintf(w, `{"error":{"message":%q,"type":"invalid_request_error"}}`, milionseekImageCap)
	}))
	t.Cleanup(passUp.Close)
	if err := provider.Save(provider.Provider{
		ID:         "pass-relay",
		Name:       "Pass Relay",
		Key:        "k",
		Chat:       passUp.URL + "/v1",
		Models:     []string{"m1"},
		PassErrors: true,
	}); err != nil {
		t.Fatal(err)
	}
	if err := provider.SaveGroup(provider.Group{
		ID:       "pass-group",
		Name:     "Pass Group",
		Members:  []string{"pass-relay/m1", "vision-spare/m1"},
		Routing:  provider.Ordered,
		Affinity: provider.AffinityOff,
	}); err != nil {
		t.Fatal(err)
	}
	bPass, _ := json.Marshal(map[string]any{
		"model":  "group/pass-group",
		"stream": false,
		"input":  []any{map[string]any{"type": "message", "role": "user", "content": content}},
	})
	recPass := postV1Responses(t, s, string(bPass))
	if recPass.Code != http.StatusBadRequest {
		t.Fatalf("errors=pass should return 400 directly without failover, got %d %s", recPass.Code, recPass.Body.String())
	}
	fallbackMu.Lock()
	fbAfter := len(fallbackBodies)
	fallbackMu.Unlock()
	if fbAfter != 1 {
		t.Fatalf("errors=pass must not call fallback member, got %d fallback calls", fbAfter)
	}
}

func TestForkImageCapLatestUserSkipsPureSummaryNotImageBearingUser(t *testing.T) {
	pureSummary := fmt.Sprintf(`{"model":"m","input":[`+
		`{"type":"message","role":"user","content":[{"type":"input_text","text":"old"},{"type":"input_image","image_url":%q}]},`+
		`{"type":"message","role":"user","content":[{"type":"input_text","text":"curr"},{"type":"input_image","image_url":%q}]},`+
		`{"type":"message","role":"user","content":[{"type":"input_text","text":%q}]}`+
		`]}`, capShot(1), capShot(90), codexsummary.Prefix+"\nsummary body")
	out, left, ok := withoutImagesOver(provider.Responses, []byte(pureSummary), 1)
	if !ok || left != 1 || strings.Contains(string(out), "SHOT01") || !strings.Contains(string(out), "SHOT90") {
		t.Fatalf("pure summary should skip summary and keep SHOT90: ok=%v left=%d out=%s", ok, left, out)
	}

	userWithPrefixAndImage := fmt.Sprintf(`{"model":"m","input":[`+
		`{"type":"message","role":"user","content":[{"type":"input_text","text":"old"},{"type":"input_image","image_url":%q}]},`+
		`{"type":"message","role":"user","content":[{"type":"input_text","text":%q},{"type":"input_image","image_url":%q}]}`+
		`]}`, capShot(1), codexsummary.Prefix+"\ncheck this screenshot", capShot(91))
	out2, left2, ok2 := withoutImagesOver(provider.Responses, []byte(userWithPrefixAndImage), 1)
	if !ok2 || left2 != 1 || strings.Contains(string(out2), "SHOT01") || !strings.Contains(string(out2), "SHOT91") {
		t.Fatalf("image-bearing user message starting with summary prefix must remain protected: ok=%v left=%d out=%s", ok2, left2, out2)
	}

	prov := &imageProvenance{roles: []imageOrigin{imgOriginHistory, imgOriginCurrentUser}}
	bigA := "data:image/png;base64," + strings.Repeat("A", 1200)
	bigB := "data:image/png;base64," + strings.Repeat("B", 1200)
	mergedChat := []byte(fmt.Sprintf(`{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}},{"type":"image_url","image_url":{"url":%q}}]}]}`, bigA, bigB))
	if got := historyImagesCount(provider.Chat, mergedChat, prov); got != 1 {
		t.Fatalf("historyImagesCount = %d, want 1", got)
	}
}

func TestForkImageCapMultiRoundToolLoopDemotesEarlierToolImages(t *testing.T) {
	resetImageBudgetCacheForTest()
	userURL := toDataURL("image/png", makeTexturedOpaquePNG(960, 960, 1, png.DefaultCompression))
	freshURL0 := toDataURL("image/png", makeTexturedOpaquePNG(960, 960, 101, png.DefaultCompression))
	freshURL1 := toDataURL("image/png", makeTexturedOpaquePNG(960, 960, 102, png.DefaultCompression))

	input := []any{
		map[string]any{
			"type": "message",
			"role": "user",
			"content": []any{
				map[string]any{"type": "input_text", "text": "draft report " + strings.Repeat("x", 1_600_000)},
				map[string]any{"type": "input_image", "image_url": userURL},
			},
		},
	}
	const earlierRounds = 4
	const imgsPerEarlierRound = 3
	earlierCount := earlierRounds * imgsPerEarlierRound
	for round := range earlierRounds {
		callID := fmt.Sprintf("call_old_%d", round)
		input = append(input, map[string]any{
			"type":      "function_call",
			"call_id":   callID,
			"name":      "view_image",
			"arguments": `{}`,
		})
		outParts := []any{map[string]any{"type": "input_text", "text": "rendered"}}
		for j := range imgsPerEarlierRound {
			seed := uint32(10 + round*10 + j)
			u := toDataURL("image/png", makeTexturedOpaquePNG(960, 960, seed, png.DefaultCompression))
			outParts = append(outParts, map[string]any{"type": "input_image", "image_url": u})
		}
		input = append(input, map[string]any{
			"type":    "function_call_output",
			"call_id": callID,
			"output":  outParts,
		})
	}
	input = append(input,
		map[string]any{"type": "function_call", "call_id": "call_new_0", "name": "view_image", "arguments": `{}`},
		map[string]any{"type": "function_call", "call_id": "call_new_1", "name": "view_image", "arguments": `{}`},
		map[string]any{"type": "function_call_output", "call_id": "call_new_0", "output": []any{
			map[string]any{"type": "input_image", "image_url": freshURL0},
		}},
		map[string]any{"type": "function_call_output", "call_id": "call_new_1", "output": []any{
			map[string]any{"type": "input_image", "image_url": freshURL1},
		}},
	)

	rawResp, err := json.Marshal(map[string]any{
		"model":  "copilot/gemini-4-neon",
		"stream": false,
		"input":  input,
	})
	if err != nil {
		t.Fatal(err)
	}
	parsed, err := parseResponses(rawResp)
	if err != nil {
		t.Fatal(err)
	}
	body, prov := buildChatWithProvenance(parsed, "gemini-4-neon", "api.githubcopilot.com", false)
	if len(body) <= copilotChatHardCap {
		t.Fatalf("fixture should exceed 5 MiB hardCap, got %d", len(body))
	}
	wantTotal := 1 + earlierCount + 2
	if prov == nil || len(prov.roles) != wantTotal {
		t.Fatalf("expected %d provenance roles, got %+v", wantTotal, prov)
	}
	if prov.roles[0] != imgOriginCurrentUser {
		t.Fatalf("role[0] = %v, want imgOriginCurrentUser", prov.roles[0])
	}
	for i := 1; i <= earlierCount; i++ {
		if prov.roles[i] != imgOriginHistory {
			t.Fatalf("earlier tool role[%d] = %v, want imgOriginHistory", i, prov.roles[i])
		}
	}
	for i := earlierCount + 1; i < wantTotal; i++ {
		if prov.roles[i] != imgOriginTrailingTool {
			t.Fatalf("newest tool role[%d] = %v, want imgOriginTrailingTool", i, prov.roles[i])
		}
	}

	out, dropped, _, nextProv, ok := fitImageBudgetWithProvenance(provider.Chat, body, budgetFitOptions{
		hardCap:     copilotChatHardCap,
		triggerCap:  copilotChatHardCap,
		softTarget:  copilotChatSoftCap,
		protTarget:  copilotChatHardCap,
		dropTrigger: copilotChatHardCap,
		prov:        prov,
	})
	if !ok || len(out) > copilotChatHardCap {
		t.Fatalf("multi-round tool loop failed to fit under 5 MiB: ok=%v len=%d hardCap=%d", ok, len(out), copilotChatHardCap)
	}
	if dropped == 0 {
		t.Fatalf("expected at least one earlier tool image dropped to fit under 5 MiB, got dropped=0")
	}
	if nextProv == nil {
		t.Fatalf("expected non-nil nextProv")
	}
	var curCount, trailingCount int
	for _, r := range nextProv.roles {
		switch r {
		case imgOriginCurrentUser:
			curCount++
		case imgOriginTrailingTool:
			trailingCount++
		}
	}
	if curCount != 1 || trailingCount != 2 {
		t.Fatalf("expected current user attachment and both newest tool images preserved, got cur=%d trailing=%d roles=%+v", curCount, trailingCount, nextProv.roles)
	}
	if urls := extractChatDataURLs(t, out); len(urls) != len(nextProv.roles) {
		t.Fatalf("wire image count %d != nextProv length %d", len(urls), len(nextProv.roles))
	}

	countOut, countLeft, countProv, countOK := withoutImagesOverWithProvenance(provider.Chat, body, 2, prov)
	if !countOK || countLeft != wantTotal-2 || countProv == nil || len(countProv.roles) != 2 {
		t.Fatalf("count cap failed: ok=%v left=%d prov=%+v", countOK, countLeft, countProv)
	}
	if countProv.roles[0] != imgOriginCurrentUser || countProv.roles[1] != imgOriginTrailingTool {
		t.Fatalf("count cap should keep current human image and newest tool image, got %+v", countProv.roles)
	}
	if len(extractChatDataURLs(t, countOut)) != 2 {
		t.Fatalf("count cap wire image count = %d, want 2", len(extractChatDataURLs(t, countOut)))
	}
}

func TestForkImageCapAssistantBoundaryEdgeCases(t *testing.T) {
	shot := func(tag string) Part {
		return Part{Kind: Image, MediaType: "image/png", Data: "iVBORw0KGgo" + tag + strings.Repeat("A", 64)}
	}

	// Non-substantive trailing assistant messages (thinking-only, blank text, search-only)
	// must not demote unseen tool images that follow the last substantive assistant message.
	for _, tc := range []struct {
		name string
		tail Message
	}{
		{name: "thinking-only", tail: Message{Role: "assistant", Parts: []Part{{Kind: Thinking, Text: "hmm"}}}},
		{name: "blank-text", tail: Message{Role: "assistant", Parts: []Part{{Kind: Text, Text: "   \n\t"}}}},
		{name: "search-only", tail: Message{Role: "assistant", Parts: []Part{{Kind: Search, Text: "query"}}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			msgs := []Message{
				{Role: "user", Parts: []Part{{Kind: Text, Text: "check pages"}}},
				{Role: "assistant", Parts: []Part{{Kind: ToolCall, ID: "c1", Name: "view_image"}}},
				{Role: "user", Parts: []Part{{Kind: ToolResult, CallID: "c1", Images: []Part{shot("OLD1")}}}},
				{Role: "assistant", Parts: []Part{{Kind: ToolCall, ID: "c2", Name: "view_image"}}},
				{Role: "user", Parts: []Part{{Kind: ToolResult, CallID: "c2", Images: []Part{shot("NEW2")}}}},
				tc.tail,
			}
			markLatestUserImages(msgs)
			if msgs[2].Parts[0].Images[0].trailingToolImg {
				t.Fatalf("earlier tool image OLD1 should be demoted to history")
			}
			if !msgs[4].Parts[0].Images[0].trailingToolImg {
				t.Fatalf("unseen tool image NEW2 must stay protected before %s assistant", tc.name)
			}
		})
	}

	// Mixed lastRealUser containing both a ToolResult image and user text/image with no later assistant.
	mixed := []Message{
		{Role: "user", Parts: []Part{{Kind: Text, Text: "start"}}},
		{Role: "assistant", Parts: []Part{{Kind: ToolCall, ID: "c1", Name: "view_image"}}},
		{Role: "user", Parts: []Part{
			{Kind: ToolResult, CallID: "c1", Images: []Part{shot("MIXTOOL")}},
			{Kind: Text, Text: "also check this"},
			shot("MIXUSER"),
		}},
	}
	markLatestUserImages(mixed)
	if !mixed[2].Parts[0].Images[0].trailingToolImg {
		t.Fatalf("tool result inside lastRealUser must be protected when no later assistant exists")
	}
	if !mixed[2].Parts[2].currentImg {
		t.Fatalf("user image inside lastRealUser must be protected")
	}

	// Compaction summary (lastRealUser == -1) + multi-round tool loop still demotes earlier tool results.
	compacted := []Message{
		{Role: "user", Parts: []Part{{Kind: Text, Text: codexsummary.Prefix + "\nsummary"}}},
		{Role: "assistant", Parts: []Part{{Kind: ToolCall, ID: "c1", Name: "view_image"}}},
		{Role: "user", Parts: []Part{{Kind: ToolResult, CallID: "c1", Images: []Part{shot("COMPOLD")}}}},
		{Role: "assistant", Parts: []Part{{Kind: Text, Text: "next page"}, {Kind: ToolCall, ID: "c2", Name: "view_image"}}},
		{Role: "user", Parts: []Part{{Kind: ToolResult, CallID: "c2", Images: []Part{shot("COMPNEW")}}}},
	}
	markLatestUserImages(compacted)
	if compacted[2].Parts[0].Images[0].trailingToolImg {
		t.Fatalf("earlier tool image after compaction summary should be demoted to history")
	}
	if !compacted[4].Parts[0].Images[0].trailingToolImg {
		t.Fatalf("newest tool image after compaction summary must stay protected")
	}
}
