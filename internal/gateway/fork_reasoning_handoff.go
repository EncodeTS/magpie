package gateway

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/tidwall/gjson"

	"github.com/yetone/magpie/internal/claudeseal"
	"github.com/yetone/magpie/internal/provider"
	"github.com/yetone/magpie/internal/settings"
	"github.com/yetone/magpie/internal/steady"
)

const (
	sealIssuerLimit      = 4096
	sealIssuerTTL        = 14 * 24 * time.Hour
	sealIssuerRefreshGap = time.Hour
	sealPersistDebounce  = 500 * time.Millisecond
)

type opaqueHandoffState struct {
	stage   int
	body    []byte
	pending [][sha256.Size]byte
}

type sealIssuersDiskEntry struct {
	Issuer string `json:"i"`
	AtUnix int64  `json:"t"`
}

type sealIssuersDisk struct {
	Version int                             `json:"v"`
	Entries map[string]sealIssuersDiskEntry `json:"entries"`
}

var sealIssuersPath = func() string {
	return filepath.Join(settings.Dir(), "fork-seal-issuers.json")
}

// sealPersist coordinates lazy loading and coalesced asynchronous disk snapshots
// of observed entries in sealedWho (#7410).
// Lock ordering: always acquire sealPersist.ioMu before sealedWho.Mutex, never
// sealedWho.Mutex before sealPersist.ioMu.
var sealPersist = struct {
	ioMu       sync.Mutex
	loadedPath string
	gen        uint64
	savedGen   uint64
	timer      *time.Timer
	timerPath  string
}{}

func loadSealIssuersFile(path string, now time.Time) map[[sha256.Size]byte]sealing {
	m := map[[sha256.Size]byte]sealing{}
	if path == "" {
		return m
	}
	raw, err := steady.ReadFile(path)
	if err != nil || len(raw) == 0 {
		return m
	}
	var disk sealIssuersDisk
	if json.Unmarshal(raw, &disk) != nil || len(disk.Entries) == 0 {
		return m
	}
	type loadedItem struct {
		key [sha256.Size]byte
		ent sealing
	}
	items := make([]loadedItem, 0, len(disk.Entries))
	for hexKey, rec := range disk.Entries {
		if rec.Issuer == "" || rec.AtUnix <= 0 {
			continue
		}
		at := time.Unix(rec.AtUnix, 0)
		if now.Sub(at) > sealIssuerTTL {
			continue
		}
		b, err := hex.DecodeString(hexKey)
		if err != nil || len(b) != sha256.Size {
			continue
		}
		var key [sha256.Size]byte
		copy(key[:], b)
		items = append(items, loadedItem{key: key, ent: sealing{who: rec.Issuer, at: at, observed: true}})
	}
	if len(items) > sealIssuerLimit {
		slices.SortFunc(items, func(a, b loadedItem) int {
			return b.ent.at.Compare(a.ent.at)
		})
		items = items[:sealIssuerLimit]
	}
	for _, it := range items {
		m[it.key] = it.ent
	}
	return m
}

func ensureSealIssuersLoaded(now time.Time) string {
	path := sealIssuersPath()
	sealedWho.Lock()
	if sealPersist.loadedPath == path && path != "" {
		sealedWho.Unlock()
		return path
	}
	if path == "" && sealPersist.loadedPath == "" {
		sealedWho.Unlock()
		return ""
	}
	sealedWho.Unlock()

	sealPersist.ioMu.Lock()
	defer sealPersist.ioMu.Unlock()

	sealedWho.Lock()
	if sealPersist.loadedPath == path {
		sealedWho.Unlock()
		return path
	}
	sealedWho.Unlock()

	loaded := loadSealIssuersFile(path, now)

	sealedWho.Lock()
	if sealPersist.loadedPath != path {
		for k, v := range loaded {
			if cur, exists := sealedWho.m[k]; !exists || !cur.observed {
				sealedWho.m[k] = v
			}
		}
		sealPersist.loadedPath = path
		sealPersist.gen = 0
		sealPersist.savedGen = 0
	}
	sealedWho.Unlock()
	return path
}

func scheduleSealPersistLocked(path string) {
	if path == "" {
		return
	}
	if sealPersist.timer != nil {
		if sealPersist.timerPath == path {
			return
		}
		sealPersist.timer.Stop()
		sealPersist.timer = nil
	}
	sealPersist.timerPath = path
	sealPersist.timer = time.AfterFunc(sealPersistDebounce, func() {
		persistSealIssuers(path)
	})
}

func persistSealIssuers(path string) {
	if path == "" {
		return
	}
	sealPersist.ioMu.Lock()
	defer sealPersist.ioMu.Unlock()

	now := time.Now()
	sealedWho.Lock()
	if sealPersist.timer != nil && sealPersist.timerPath == path {
		sealPersist.timer.Stop()
		sealPersist.timer = nil
		sealPersist.timerPath = ""
	}
	if sealPersist.loadedPath != path || sealPersist.savedGen >= sealPersist.gen {
		sealedWho.Unlock()
		return
	}
	snapGen := sealPersist.gen
	type obsItem struct {
		key [sha256.Size]byte
		ent sealing
	}
	obs := make([]obsItem, 0, min(len(sealedWho.m), sealIssuerLimit))
	for k, v := range sealedWho.m {
		if !v.observed {
			continue
		}
		if now.Sub(v.at) > sealIssuerTTL {
			delete(sealedWho.m, k)
			continue
		}
		obs = append(obs, obsItem{key: k, ent: v})
	}
	sealedWho.Unlock()

	if len(obs) > sealIssuerLimit {
		slices.SortFunc(obs, func(a, b obsItem) int {
			return b.ent.at.Compare(a.ent.at)
		})
		obs = obs[:sealIssuerLimit]
	}
	entries := make(map[string]sealIssuersDiskEntry, len(obs))
	for _, it := range obs {
		entries[hex.EncodeToString(it.key[:])] = sealIssuersDiskEntry{
			Issuer: it.ent.who,
			AtUnix: it.ent.at.Unix(),
		}
	}

	data, err := json.Marshal(sealIssuersDisk{Version: 1, Entries: entries})
	if err != nil {
		return
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return
	}
	if err := steady.WriteFile(path, data, 0o600); err != nil {
		return
	}
	sealedWho.Lock()
	if sealPersist.loadedPath == path && snapGen > sealPersist.savedGen {
		sealPersist.savedGen = snapGen
	}
	sealedWho.Unlock()
}

// flushSealIssuers synchronously persists any pending observed seal issuers.
func flushSealIssuers() {
	path := sealIssuersPath()
	if path == "" {
		return
	}
	persistSealIssuers(path)
}

func recordSealIssuer(enc, issuer string) {
	if enc == "" || issuer == "" || claudeseal.Is(enc) {
		return
	}
	sum := sha256.Sum256([]byte(enc))
	now := time.Now()
	path := ensureSealIssuersLoaded(now)

	sealedWho.Lock()
	if prev, ok := sealedWho.m[sum]; ok && prev.observed && prev.who == issuer && now.Sub(prev.at) < sealIssuerRefreshGap {
		sealedWho.Unlock()
		return
	}
	sealedWho.m[sum] = sealing{who: issuer, at: now, observed: true}
	if len(sealedWho.m) > sealedWhoMost {
		for h, sg := range sealedWho.m {
			ttl := stickKeep
			if sg.observed {
				ttl = sealIssuerTTL
			}
			if now.Sub(sg.at) > ttl {
				delete(sealedWho.m, h)
			}
		}
		for h := range sealedWho.m {
			if len(sealedWho.m) <= sealedWhoMost*3/4 {
				break
			}
			delete(sealedWho.m, h)
		}
	}
	sealPersist.gen++
	scheduleSealPersistLocked(path)
	sealedWho.Unlock()
}

func sealIssuerOf(enc string) (string, bool) {
	if enc == "" || claudeseal.Is(enc) {
		return "", false
	}
	sum := sha256.Sum256([]byte(enc))
	now := time.Now()
	ensureSealIssuersLoaded(now)
	sealedWho.Lock()
	defer sealedWho.Unlock()
	e, ok := sealedWho.m[sum]
	if !ok || !e.observed {
		return "", false
	}
	if now.Sub(e.at) > sealIssuerTTL {
		delete(sealedWho.m, sum)
		return "", false
	}
	return e.who, true
}

func providerIssuer(p provider.Provider, model string) string {
	return candidate{p: p, model: model}.vendor()
}

func codexIssuer(on *provider.Provider, base, model string) string {
	if on != nil {
		return candidate{p: *on, model: model}.vendor()
	}
	if h := provider.HostOf(base); h != "" {
		return "codex-relay|" + h
	}
	return "codex-relay"
}

func copilotHandoffScope(c candidate) string {
	return c.vendor() + "|" + c.model
}

// observeResponseSeals records reasoning encrypted_content issuers directly
// from parsed Responses SSE events and whole JSON bodies inside usageSniffer.
func observeResponseSeals(b []byte, issuer string) {
	if issuer == "" || !bytes.Contains(b, []byte("encrypted_content")) || !bytes.Contains(b, []byte("reasoning")) {
		return
	}
	root := gjson.ParseBytes(b)
	if it := root.Get("item"); it.IsObject() && it.Get("type").String() == "reasoning" {
		if enc := it.Get("encrypted_content").String(); enc != "" {
			recordSealIssuer(enc, issuer)
		}
	}
	scanOutputSeals(root.Get("response.output"), issuer)
	scanOutputSeals(root.Get("output"), issuer)
}

func scanOutputSeals(arr gjson.Result, issuer string) {
	if !arr.IsArray() {
		return
	}
	arr.ForEach(func(_, it gjson.Result) bool {
		if it.Get("type").String() == "reasoning" {
			if enc := it.Get("encrypted_content").String(); enc != "" {
				recordSealIssuer(enc, issuer)
			}
		}
		return true
	})
}

func isRawEmptyInvalidBodyJSON(raw []byte) bool {
	if !json.Valid(raw) {
		return false
	}
	root := gjson.ParseBytes(raw)
	if !root.IsObject() {
		return false
	}
	if e := root.Get("error"); e.IsObject() {
		code := e.Get("code")
		msg := e.Get("message")
		return code.Type == gjson.String && code.String() == "invalid_request_body" &&
			msg.Exists() && msg.Type == gjson.String && msg.String() == ""
	}
	if root.Get("error").Exists() {
		return false
	}
	code := root.Get("code")
	msg := root.Get("message")
	return code.Type == gjson.String && code.String() == "invalid_request_body" &&
		msg.Exists() && msg.Type == gjson.String && msg.String() == ""
}

func isASCIIStatusWords(s string) bool {
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == ' ') {
			return false
		}
	}
	return true
}

func unwrapWrappedEmptyInvalidBody(msg string) bool {
	idx := strings.Index(msg, ": 400")
	if idx <= 0 {
		return false
	}
	after := msg[idx+len(": 400"):]
	brace := strings.IndexByte(after, '{')
	if brace < 2 {
		return false
	}
	between := after[:brace]
	trimmed := strings.TrimRight(between, " ")
	if !strings.HasSuffix(trimmed, ":") {
		return false
	}
	statusWords := strings.TrimSpace(strings.TrimSuffix(trimmed, ":"))
	if !isASCIIStatusWords(statusWords) {
		return false
	}
	return isRawEmptyInvalidBodyJSON([]byte(after[brace:]))
}

// isCopilotEmptyInvalidBody matches Copilot's silent HTTP 400 rejection of a
// foreign reasoning encrypted_content item: status 400 with code
// "invalid_request_body" and strictly empty message (raw or wrapped by
// writeKeptError / writeVendorError). Non-empty messages such as " " or
// "  bad" are rejected.
func isCopilotEmptyInvalidBody(status int, errBody []byte) bool {
	if status != http.StatusBadRequest {
		return false
	}
	b := bytes.TrimSpace(errBody)
	if len(b) == 0 {
		return false
	}
	if isRawEmptyInvalidBodyJSON(b) {
		return true
	}
	if !json.Valid(b) {
		if i := bytes.IndexByte(b, '{'); i > 0 {
			prefix := bytes.TrimSpace(b[:i])
			if bytes.HasSuffix(prefix, []byte(":")) && !bytes.ContainsAny(prefix, "{}") {
				return isRawEmptyInvalidBodyJSON(b[i:])
			}
		}
		return false
	}
	root := gjson.ParseBytes(b)
	e := root.Get("error")
	if !e.IsObject() {
		return false
	}
	code := e.Get("code")
	msg := e.Get("message")
	if msg.Type != gjson.String {
		return false
	}
	keptShape := code.Type == gjson.String && code.String() == "invalid_request_body"
	flatWrappedShape := e.Get("type").String() == "invalid_request_error" && (code.Type == gjson.Null || !code.Exists())
	if !keptShape && !flatWrappedShape {
		return false
	}
	return unwrapWrappedEmptyInvalidBody(msg.String())
}

func isGenericInvalidBodyText(s string) bool {
	s = strings.TrimSpace(s)
	if strings.HasSuffix(s, ")") {
		for _, marker := range []string{" (HTTP 400", " (invalid_request_error", " (invalid_body"} {
			if i := strings.LastIndex(s, marker); i >= 0 {
				s = strings.TrimSpace(s[:i])
				break
			}
		}
	}
	s = strings.ToLower(strings.TrimSpace(strings.TrimSuffix(s, ".")))
	switch s {
	case "", "upstream rejected the request", "invalid body", "invalid request body", "bad request", "400 bad request", "request rejected":
		return true
	default:
		return false
	}
}

// isOpaqueInvalidBody matches a Responses provider's sanitized HTTP 400
// rejection whose code is generic "invalid_body" with no param and an empty or
// generic rejection message (raw or wrapped by writeKeptError /
// writeVendorError), where foreign reasoning encrypted_content cannot be
// identified from the error wording alone.
func isOpaqueInvalidBody(status int, errBody []byte) bool {
	if status != http.StatusBadRequest {
		return false
	}
	b := bytes.TrimSpace(errBody)
	if len(b) == 0 || !json.Valid(b) {
		return false
	}
	root := gjson.ParseBytes(b)
	if !root.IsObject() {
		return false
	}
	obj := root
	if e := root.Get("error"); e.IsObject() {
		obj = e
	} else if e.Exists() {
		return false
	}
	code := obj.Get("code")
	if code.Type != gjson.String || code.String() != "invalid_body" {
		return false
	}
	if param := obj.Get("param"); param.Exists() && param.Type != gjson.Null {
		if param.Type != gjson.String || strings.TrimSpace(param.String()) != "" {
			return false
		}
	}
	msg := obj.Get("message")
	if msg.Exists() && msg.Type != gjson.String {
		return false
	}
	text := strings.TrimSpace(msg.String())
	if isGenericInvalidBodyText(text) {
		return true
	}
	if i := strings.Index(text, ": "); i > 0 && !strings.ContainsAny(text[:i], "{}") {
		return isGenericInvalidBodyText(text[i+2:])
	}
	return false
}

func isOpaqueReasoningRefusal(c candidate, status int, errBody []byte) bool {
	if accountAgent(c.p) == "copilot" {
		return isCopilotEmptyInvalidBody(status, errBody)
	}
	return isOpaqueInvalidBody(status, errBody)
}

// withoutObservedForeignReasoning removes ONLY type == "reasoning" input items
// whose encrypted_content has a known observed issuer distinct from targetIssuer.
// Target-owned seals, unknown seals, compactions, messages, tool items, images,
// include, and prompt_cache_key stay byte-for-byte untouched.
func withoutObservedForeignReasoning(body []byte, targetIssuer string) ([]byte, [][sha256.Size]byte, bool) {
	return stripCopilotReasoningSeals(body, targetIssuer, false)
}

// withoutUnverifiedForeignReasoning is the stateless fallback after Copilot
// still rejects a request with empty invalid_request_body: it strips reasoning
// items whose encrypted_content is not known to belong to targetIssuer, while
// keeping target-owned seals, compactions, messages, tool items, and images.
func withoutUnverifiedForeignReasoning(body []byte, targetIssuer string) ([]byte, [][sha256.Size]byte, bool) {
	return stripCopilotReasoningSeals(body, targetIssuer, true)
}

func stripCopilotReasoningSeals(body []byte, targetIssuer string, dropUnknown bool) ([]byte, [][sha256.Size]byte, bool) {
	if targetIssuer == "" {
		return nil, nil, false
	}
	var q map[string]json.RawMessage
	if decodeJSONView(body, &q) != nil {
		return nil, nil, false
	}
	items, isList := inputList(q["input"])
	if !isList {
		return nil, nil, false
	}
	kept := make([]json.RawMessage, 0, len(items))
	var dropped [][sha256.Size]byte
	for _, it := range items {
		var t sealedItem
		if decodeJSONView(it, &t) == nil && t.Type == "reasoning" && t.Enc != "" {
			issuer, known := sealIssuerOf(t.Enc)
			if (known && issuer != targetIssuer) || (dropUnknown && !known) {
				dropped = append(dropped, sha256.Sum256([]byte(t.Enc)))
				continue
			}
		}
		kept = append(kept, it)
	}
	if len(dropped) == 0 {
		return nil, nil, false
	}
	q["input"], _ = json.Marshal(kept)
	out, err := marshalJSON(q)
	if err != nil {
		return nil, nil, false
	}
	return out, dropped, true
}

// nextCopilotHandoffBody advances Copilot's #7410 recovery in at most two
// stages: stage 0->1 strips only observed foreign seals; stage 1->2 (or 0->2
// when no observed foreign seal exists) falls back to stripping unobserved
// reasoning seals while keeping known target-owned seals intact.
func nextCopilotHandoffBody(body []byte, targetIssuer string, stage int) ([]byte, [][sha256.Size]byte, int, bool) {
	if stage < 1 {
		if b, dropped, ok := withoutObservedForeignReasoning(body, targetIssuer); ok {
			return b, dropped, 1, true
		}
	}
	if stage < 2 {
		if b, dropped, ok := withoutUnverifiedForeignReasoning(body, targetIssuer); ok {
			return b, dropped, 2, true
		}
	}
	return nil, nil, stage, false
}
