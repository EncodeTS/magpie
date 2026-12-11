package provider

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"sync/atomic"
	"testing"
	"time"

	"github.com/yetone/magpie/internal/plugin"
)

func TestCopilotRefusedUsesWallClockAcrossSleep(t *testing.T) {
	origNow := copilotRefusedNow
	t.Cleanup(func() {
		copilotRefusedNow = origNow
		copilotRefusedMu.Lock()
		copilotRefusedAt = map[string]map[string]time.Time{}
		copilotRefusedMu.Unlock()
	})

	copilotRefusedMu.Lock()
	copilotRefusedAt = map[string]map[string]time.Time{}
	copilotRefusedMu.Unlock()

	start := time.Date(2026, 12, 11, 0, 57, 0, 0, time.UTC)
	now := start
	copilotRefusedNow = func() time.Time { return now }

	app := copilotApp{Token: "gho_sleep"}
	copilotRefused(context.Background(), app, "gemini-4-neon", 400, []byte(`{"error":{"code":"model_not_supported","message":"The requested model is not supported."}}`))

	// Stored timestamp must have no monotonic reading so OS sleep does not
	// freeze the 6h TTL.
	copilotRefusedMu.Lock()
	recorded := copilotRefusedAt[app.Token]["gemini-4-neon"]
	copilotRefusedMu.Unlock()
	if !recorded.Equal(recorded.Round(0)) || recorded.String() != recorded.Round(0).String() {
		t.Fatalf("recorded timestamp kept monotonic reading: %s", recorded.String())
	}

	// 5h59m of wall clock later: still refused.
	now = start.Add(copilotRefusedFor - time.Minute)
	if !copilotRefuses(app.Token, "gemini-4-neon") {
		t.Fatalf("expected refusal to remain active before %v", copilotRefusedFor)
	}

	// 6h+ of wall clock later (even if OS slept 18h and monotonic moved 1h): expired.
	now = start.Add(copilotRefusedFor)
	if copilotRefuses(app.Token, "gemini-4-neon") {
		t.Fatalf("expected refusal to expire after %v wall-clock time", copilotRefusedFor)
	}

	// Backward wall-clock jump (e.g. NTP step) must not extend refusal past TTL.
	now = start.Add(-time.Minute)
	if copilotRefuses(app.Token, "gemini-4-neon") {
		t.Fatalf("expected backward wall-clock jump not to keep refusal active")
	}
}

func TestCopilotUserRefreshClearsRefusalWhileBackgroundFetchKeepsIt(t *testing.T) {
	p, up := student371Provider(t, false)
	if code := up.send(t, context.Background(), p, `{"model":"gpt-5.6-luna","messages":[]}`); code != 400 {
		t.Fatalf("expected 400, got %d", code)
	}
	if slices.Contains(modelIDs(p.Available()), "gpt-5.6-luna") {
		t.Fatalf("gpt-5.6-luna should be hidden after 400 refusal")
	}

	// Automatic background relist (without plugin.UserRefresh) keeps the refusal
	// so Student plans (#371) do not lose suppression every hour.
	if _, err := p.Fetch(context.Background()); err != nil {
		t.Fatal(err)
	}
	if slices.Contains(modelIDs(p.Available()), "gpt-5.6-luna") {
		t.Fatalf("background Fetch must not clear copilot refusal")
	}

	// Explicit user refresh (GUI "Fetch models again", CLI refresh, sync) clears it.
	if _, err := p.Fetch(plugin.UserRefresh(context.Background())); err != nil {
		t.Fatal(err)
	}
	if !slices.Contains(modelIDs(p.Available()), "gpt-5.6-luna") {
		t.Fatalf("UserRefresh Fetch must clear copilot refusal and show gpt-5.6-luna again")
	}
}

func TestCopilotNoteServedAndProbeClearOnlyThatModelRefusal(t *testing.T) {
	signIn(t)
	var failNeon atomic.Bool
	failNeon.Store(true)
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/models":
			io.WriteString(w, `{"data":[
				{"id":"gemini-4-neon","name":"Gemini 4 Neon","model_picker_enabled":true,"supported_endpoints":["/chat/completions"],"capabilities":{"type":"chat"}},
				{"id":"gpt-6-luna","name":"GPT-6 Luna","model_picker_enabled":true,"supported_endpoints":["/chat/completions"],"capabilities":{"type":"chat"}}
			]}`)
		default:
			b, _ := io.ReadAll(r.Body)
			m := bodyModel(b)
			if m == "gemini-4-neon" && failNeon.Load() {
				w.WriteHeader(400)
				io.WriteString(w, `{"error":{"code":"model_not_supported","message":"The requested model is not supported."}}`)
				return
			}
			if m == "gpt-6-luna" {
				w.WriteHeader(400)
				io.WriteString(w, `{"error":{"code":"model_not_supported","message":"The requested model is not supported."}}`)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, `{"choices":[{"message":{"role":"assistant","content":"ok"}}]}`)
		}
	}))
	t.Cleanup(api.Close)
	tokens := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(map[string]any{"token": "sess", "expires_at": time.Now().Add(time.Hour).Unix(), "endpoints": map[string]string{"api": api.URL}})
	}))
	t.Cleanup(tokens.Close)
	old := CopilotTokenURL
	CopilotTokenURL = tokens.URL
	t.Cleanup(func() { CopilotTokenURL = old })
	ForgetCopilotForTest()
	t.Cleanup(ForgetCopilotForTest)

	p, _ := find(All(), "copilot")
	if _, err := p.Fetch(context.Background()); err != nil {
		t.Fatal(err)
	}

	// Refuse both models.
	p.Retry(context.Background(), []byte(`{"model":"gemini-4-neon"}`), 400, []byte(`{"error":{"code":"model_not_supported"}}`))
	p.Retry(context.Background(), []byte(`{"model":"gpt-6-luna"}`), 400, []byte(`{"error":{"code":"model_not_supported"}}`))
	if slices.Contains(modelIDs(p.Available()), "gemini-4-neon") || slices.Contains(modelIDs(p.Available()), "gpt-6-luna") {
		t.Fatalf("both refused models should be hidden: %v", modelIDs(p.Available()))
	}

	// Upstream recovers for neon; TestModels probe gets 200 and clears neon only.
	failNeon.Store(false)
	res := p.TestModels(context.Background(), []string{"gemini-4-neon"})
	if len(res) != 1 || !res[0].OK {
		t.Fatalf("expected neon test to pass, got %+v", res)
	}
	avail := modelIDs(p.Available())
	if !slices.Contains(avail, "gemini-4-neon") {
		t.Fatalf("gemini-4-neon should reappear after 200 probe, got %v", avail)
	}
	if slices.Contains(avail, "gpt-6-luna") {
		t.Fatalf("gpt-6-luna should remain refused, got %v", avail)
	}
}

func TestCopilotSavePicksPreservesTemporarilyRefusedPicks(t *testing.T) {
	p, up := student371Provider(t, false)

	initial := []string{"gpt-5.6-sol", "gpt-5.6-luna", "gpt-4.1"}
	if err := SetModels("copilot", initial); err != nil {
		t.Fatal(err)
	}

	// Refuse gpt-5.6-luna so the editor hides it from Available()/Exposed().
	if code := up.send(t, context.Background(), p, `{"model":"gpt-5.6-luna","messages":[]}`); code != 400 {
		t.Fatalf("expected 400, got %d", code)
	}
	cur, err := Find("copilot")
	if err != nil {
		t.Fatal(err)
	}
	if slices.Contains(modelIDs(cur.Exposed()), "gpt-5.6-luna") {
		t.Fatalf("gpt-5.6-luna must stay hidden from Exposed while refused")
	}

	// Simulate GUI editor SavePicks sending only the visible picks.
	edited := *cur
	edited.Models = []string{"gpt-5.6-sol", "gpt-4.1"}
	if err := SavePicks(edited); err != nil {
		t.Fatal(err)
	}

	saved, err := Find("copilot")
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(saved.Models, initial) {
		t.Fatalf("SavePicks dropped temporarily refused pick: got %v, want %v", saved.Models, initial)
	}
	if !slices.Contains(saved.PickedFrom, "gpt-5.6-luna") {
		t.Fatalf("SavePicks dropped temporarily refused model from PickedFrom: %v", saved.PickedFrom)
	}

	// Once user refreshes Copilot, gpt-5.6-luna returns to Exposed automatically.
	if _, err := saved.Fetch(plugin.UserRefresh(context.Background())); err != nil {
		t.Fatal(err)
	}
	after, err := Find("copilot")
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Contains(modelIDs(after.Exposed()), "gpt-5.6-luna") {
		t.Fatalf("gpt-5.6-luna should return to Exposed after user refresh: %v", modelIDs(after.Exposed()))
	}

	// Explicit Select none must still clear all picks even while a model is refused.
	if code := up.send(t, context.Background(), *after, `{"model":"gpt-5.6-luna","messages":[]}`); code != 400 {
		t.Fatalf("expected 400, got %d", code)
	}
	none := *after
	none.Models = nil
	none.NoModels = true
	if err := SavePicks(none); err != nil {
		t.Fatal(err)
	}
	afterNone, err := Find("copilot")
	if err != nil {
		t.Fatal(err)
	}
	if !afterNone.ServesNone() || len(afterNone.Models) != 0 {
		t.Fatalf("Select none should not keep refused picks: noModels=%v models=%v", afterNone.NoModels, afterNone.Models)
	}
}
