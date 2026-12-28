package gateway

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/yetone/magpie/internal/provider"
)

const copilotOrgModelRateLimit = `{"error":{"message":"Your organization has exceeded its rate limit for this model. Please try again later. Please review our [Terms of Service](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service).","code":"rate_limited"}}`

func TestForkModelRateLimitRestsModelOnly(t *testing.T) {
	fresh(t)
	acct := func(model string) candidate {
		return candidate{
			p:     provider.Provider{ID: "copilot", Account: &provider.Account{Agent: "copilot", User: "octocat"}},
			model: model,
			rest:  "copilot",
		}
	}
	s := &Server{}
	neon := acct("gemini-4-neon")
	carbon := acct("gemini-4-carbon")
	luna := acct("gpt-6-luna")

	r := s.restAfter(&neon, http.StatusTooManyRequests, http.Header{}, []byte(copilotOrgModelRateLimit))
	if r.Why != failRate {
		t.Fatalf("Why = %q, want %q", r.Why, failRate)
	}
	if r.Key != neon.restID() || r.Model != neon.model {
		t.Fatalf("rest = %+v, want model-scoped key %q and model %q", r, neon.restID(), neon.model)
	}
	if _, ok := restingOf(neon); !ok {
		t.Fatal("neon should be resting")
	}
	if got, ok := restingOf(carbon); ok {
		t.Fatalf("sibling carbon should not be resting, got %+v", got)
	}
	if got, ok := restingOf(luna); ok {
		t.Fatalf("sibling luna should not be resting, got %+v", got)
	}

	// A generic account-wide rate limit without "for this model" still rests the account.
	fresh(t)
	acctWide := []byte(`{"error":{"message":"Rate limit exceeded. Please try again later.","code":"rate_limited"}}`)
	r2 := s.restAfter(&neon, http.StatusTooManyRequests, http.Header{}, acctWide)
	if r2.Key != neon.restKey() || r2.Model != "" {
		t.Fatalf("account-wide 429 rested %+v, want account key %q", r2, neon.restKey())
	}
	if _, ok := restingOf(carbon); !ok {
		t.Fatal("account-wide 429 should rest sibling models on the same account")
	}

	// Quota wording ("usage limit reached for this model") must stay out of thisModelRateLimited.
	if thisModelRateLimited(neon, failQuota, []byte(`{"error":{"message":"usage limit reached for this model"}}`)) {
		t.Fatal("failQuota usage limit must not match thisModelRateLimited")
	}
}

func TestForkRoutingGroupSameAccountModelRateLimitFailover(t *testing.T) {
	var mu sync.Mutex
	var calls []string
	copilotAPIFake(t, map[string]string{
		"gemini-4-neon":   `["/chat/completions"]`,
		"gemini-4-carbon": `["/chat/completions"]`,
	}, func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		if r.URL.Path != "/chat/completions" {
			io.WriteString(w, `{"data":[]}`)
			return
		}
		m := modelOf(b)
		mu.Lock()
		calls = append(calls, "copilot/"+m)
		mu.Unlock()
		if m == "gemini-4-neon" {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusTooManyRequests)
			io.WriteString(w, copilotOrgModelRateLimit)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"id":"c1","model":"`+m+`","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"ok from `+m+`"}}],"usage":{"prompt_tokens":10,"completion_tokens":4,"total_tokens":14}}`)
	})

	spareUp := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		calls = append(calls, "spare/m1")
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"id":"s1","model":"m1","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"ok from spare"}}],"usage":{"prompt_tokens":10,"completion_tokens":4,"total_tokens":14}}`)
	}))
	t.Cleanup(spareUp.Close)

	if err := provider.Save(provider.Provider{
		ID:     "spare",
		Name:   "Spare",
		Key:    "k",
		Chat:   spareUp.URL + "/v1",
		Models: []string{"m1"},
	}); err != nil {
		t.Fatal(err)
	}
	if err := provider.SaveGroup(provider.Group{
		ID:       "gemini-rate-group",
		Name:     "Gemini Rate Group",
		Members:  []string{"copilot/gemini-4-neon", "copilot/gemini-4-carbon", "spare/m1"},
		Routing:  provider.Ordered,
		Affinity: provider.AffinityOff,
	}); err != nil {
		t.Fatal(err)
	}

	s := New()
	reqBody := `{"model":"group/gemini-rate-group","stream":false,"messages":[{"role":"user","content":"hi"}]}`

	// Turn 1: neon hits org model rate limit (429) -> fails over to sibling carbon (200), spare untouched.
	out1 := postOpaque(t, s, "/v1/chat/completions", reqBody)
	if !strings.Contains(out1, "ok from gemini-4-carbon") {
		t.Fatalf("turn 1 = %s, want failover to gemini-4-carbon", out1)
	}

	// Turn 2 (while neon rests): must go directly to carbon without re-hitting neon or skipping to spare.
	out2 := postOpaque(t, s, "/v1/chat/completions", reqBody)
	if !strings.Contains(out2, "ok from gemini-4-carbon") {
		t.Fatalf("turn 2 = %s, want direct route to gemini-4-carbon", out2)
	}

	mu.Lock()
	gotCalls := append([]string(nil), calls...)
	mu.Unlock()
	want := []string{"copilot/gemini-4-neon", "copilot/gemini-4-carbon", "copilot/gemini-4-carbon"}
	if strings.Join(gotCalls, ",") != strings.Join(want, ",") {
		t.Fatalf("upstream call sequence = %v, want %v", gotCalls, want)
	}
}
