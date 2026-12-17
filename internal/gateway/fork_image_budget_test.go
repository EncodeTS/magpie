package gateway

import (
	"bytes"
	"container/list"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"hash/crc32"
	"image"
	"image/color"
	"image/gif"
	"image/jpeg"
	"image/png"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tidwall/gjson"

	"github.com/yetone/magpie/internal/provider"
)

func resetImageBudgetCacheForTest() {
	fitted.Lock()
	fitted.m = map[[32]byte]*list.Element{}
	fitted.order.Init()
	fitted.bytes = 0
	fitted.Unlock()
}

func makeRawPNGChunk(typ string, data []byte) []byte {
	var out bytes.Buffer
	_ = binary.Write(&out, binary.BigEndian, uint32(len(data)))
	out.WriteString(typ)
	out.Write(data)
	sum := crc32.NewIEEE()
	sum.Write([]byte(typ))
	sum.Write(data)
	_ = binary.Write(&out, binary.BigEndian, sum.Sum32())
	return out.Bytes()
}

func makeTestOpaquePNG(w, h int, seed byte, level png.CompressionLevel, extraChunks ...[]byte) []byte {
	img := image.NewNRGBA(image.Rect(0, 0, w, h))
	st := uint32(seed)*747796405 + 2891336453
	for y := range h {
		for x := range w {
			// Smooth diagonal/sinusoidal bands + micro-dither (every 3rd pixel stepped)
			// simulates UI/photographic detail so BestCompression shrinks NoCompression
			// PNG and JPEG Q85 shrinks compressed PNG significantly, without white-noise timeouts.
			st = st*1664525 + 1013904223
			dither := uint8((st >> 28) & 0x0f)
			r := uint8((x*255/max(1, w) + (y/8)*13 + int(seed)*7 + int(dither)) & 0xff)
			g := uint8((y*255/max(1, h) + (x/8)*17 + int(dither>>1)) & 0xff)
			b := uint8(((x+y)*127/max(1, w+h) + ((x^y)/4)*5 + int(dither)) & 0xff)
			img.SetNRGBA(x, y, color.NRGBA{R: r, G: g, B: b, A: 255})
		}
	}
	var buf bytes.Buffer
	enc := png.Encoder{CompressionLevel: level}
	_ = enc.Encode(&buf, img)
	raw := buf.Bytes()
	if len(extraChunks) == 0 {
		return raw
	}
	var res []byte
	for _, ch := range extraChunks {
		res = append(res, ch...)
	}
	ihdrEnd := 8 + 12 + 13
	var combined bytes.Buffer
	combined.Write(raw[:ihdrEnd])
	combined.Write(res)
	combined.Write(raw[ihdrEnd:])
	return combined.Bytes()
}

func makeTestAlphaPNG(w, h int, level png.CompressionLevel) []byte {
	img := image.NewNRGBA(image.Rect(0, 0, w, h))
	st := uint32(0x13579bdf)
	for y := range h {
		for x := range w {
			st = st*1664525 + 1013904223
			a := uint8(255)
			if x%4 == 0 && y%4 == 0 {
				a = 128
			}
			dither := uint8((st >> 28) & 0x0f)
			img.SetNRGBA(x, y, color.NRGBA{
				R: uint8((x*255/max(1, w) + (y/6)*11 + int(dither)) & 0xff),
				G: uint8((y*255/max(1, h) + (x/6)*19 + int(dither)) & 0xff),
				B: uint8(((x ^ y) * 3) + int(dither)),
				A: a,
			})
		}
	}
	var buf bytes.Buffer
	enc := png.Encoder{CompressionLevel: level}
	_ = enc.Encode(&buf, img)
	return buf.Bytes()
}

func makeCorruptCRCPNG(raw []byte) []byte {
	out := bytes.Clone(raw)
	// Corrupt CRC byte inside IEND at tail.
	if len(out) >= 4 {
		out[len(out)-1] ^= 0xff
	}
	return out
}

func makeFakeDimensionPNG(w, h int) []byte {
	base := makeTestOpaquePNG(16, 16, 1, png.DefaultCompression)
	out := bytes.Clone(base)
	binary.BigEndian.PutUint32(out[8+8:8+12], uint32(w))
	binary.BigEndian.PutUint32(out[8+12:8+16], uint32(h))
	crc := crc32.ChecksumIEEE(out[8+4 : 8+8+13])
	binary.BigEndian.PutUint32(out[8+8+13:8+12+13], crc)
	return out
}

func makeInterlacedPNG(w, h int) []byte {
	base := makeTestOpaquePNG(w, h, 3, png.DefaultCompression)
	out := bytes.Clone(base)
	out[8+8+12] = 1 // Adam7 interlaced flag
	crc := crc32.ChecksumIEEE(out[8+4 : 8+8+13])
	binary.BigEndian.PutUint32(out[8+8+13:8+12+13], crc)
	return out
}

func toDataURL(mime string, raw []byte) string {
	return "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(raw)
}

func extractChatDataURLs(t *testing.T, body []byte) []string {
	t.Helper()
	var urls []string
	gjson.GetBytes(body, "messages").ForEach(func(_, m gjson.Result) bool {
		m.Get("content").ForEach(func(_, p gjson.Result) bool {
			if p.Get("type").String() == "image_url" {
				urls = append(urls, p.Get("image_url.url").String())
			}
			return true
		})
		return true
	})
	return urls
}

type budgetMockCopilot struct {
	mu       sync.Mutex
	calls    [][]byte
	paths    []string
	maxBytes int
}

func (m *budgetMockCopilot) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	b, _ := io.ReadAll(r.Body)
	m.mu.Lock()
	m.calls = append(m.calls, b)
	m.paths = append(m.paths, r.URL.Path)
	m.mu.Unlock()

	if m.maxBytes > 0 && len(b) > m.maxBytes {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusRequestEntityTooLarge)
		io.WriteString(w, `{"error":{"message":"Request Entity Too Large","code":"payload_too_large"}}`)
		return
	}
	if r.URL.Path == "/responses" {
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"id":"resp_ok","object":"response","status":"completed","output":[{"type":"message","id":"msg_1","role":"assistant","content":[{"type":"output_text","text":"RESP_OK"}]}],"usage":{"input_tokens":3,"output_tokens":1}}`)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	io.WriteString(w, `{"id":"chat_ok","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"CHAT_OK"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":1}}`)
}

func (m *budgetMockCopilot) asked() [][]byte {
	m.mu.Lock()
	defer m.mu.Unlock()
	return append([][]byte(nil), m.calls...)
}

func setupBudgetCopilot(t *testing.T, maxBytes int, extraBody provider.ExtraBody) *budgetMockCopilot {
	t.Helper()
	fresh(t)
	resetImageBudgetCacheForTest()

	mock := &budgetMockCopilot{maxBytes: maxBytes}
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/models":
			io.WriteString(w, `{"data":[`+
				`{"id":"gemini-4-carbon","name":"Gemini 4 Carbon","model_picker_enabled":true,"policy":{"state":"enabled"},"supported_endpoints":["/chat/completions"],"capabilities":{"type":"chat","supports":{}}},`+
				`{"id":"gemini-4-neon","name":"Gemini 4 Neon","model_picker_enabled":true,"policy":{"state":"enabled"},"supported_endpoints":["/chat/completions"],"capabilities":{"type":"chat","supports":{}}},`+
				`{"id":"gemini-4-hydrogen","name":"Gemini 4 Hydrogen","model_picker_enabled":true,"policy":{"state":"enabled"},"supported_endpoints":["/chat/completions"],"capabilities":{"type":"chat","supports":{}}},`+
				`{"id":"gemini-4-argon","name":"Gemini 4 Argon","model_picker_enabled":true,"policy":{"state":"enabled"},"supported_endpoints":["/chat/completions"],"capabilities":{"type":"chat","supports":{}}},`+
				`{"id":"gpt-4.1","name":"GPT-4.1","model_picker_enabled":true,"policy":{"state":"enabled"},"supported_endpoints":["/chat/completions"],"capabilities":{"type":"chat","supports":{}}},`+
				`{"id":"gemini-5-future","name":"Gemini 5 Future","model_picker_enabled":true,"policy":{"state":"enabled"},"supported_endpoints":["/chat/completions"],"capabilities":{"type":"chat","supports":{}}},`+
				`{"id":"gpt-6.2-sol","name":"GPT-6.2-Sol","model_picker_enabled":true,"policy":{"state":"enabled"},"supported_endpoints":["/responses"],"capabilities":{"type":"chat","supports":{"reasoning_effort":["low","medium","high"]}}}`+
				`]}`)
		case "/chat/completions", "/responses":
			mock.ServeHTTP(w, r)
		default:
			w.WriteHeader(404)
		}
	}))
	t.Cleanup(api.Close)

	cfg := os.Getenv("XDG_CONFIG_HOME")
	os.MkdirAll(filepath.Join(cfg, "github-copilot"), 0o755)
	os.WriteFile(filepath.Join(cfg, "github-copilot", "apps.json"), mustJSON(map[string]any{
		"github.com:Iv1.x": map[string]any{"user": "alice", "oauth_token": "gho_alice"},
	}), 0o600)

	gh := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/token") {
			json.NewEncoder(w).Encode(map[string]any{
				"token":      "sess",
				"expires_at": time.Now().Add(time.Hour).Unix(),
				"endpoints":  map[string]string{"api": api.URL},
			})
			return
		}
		io.WriteString(w, `{"copilot_plan":"individual"}`)
	}))
	t.Cleanup(gh.Close)
	oldTok, oldUser := provider.CopilotTokenURL, provider.CopilotUserURL
	provider.CopilotTokenURL, provider.CopilotUserURL = gh.URL+"/token", gh.URL+"/user"
	t.Cleanup(func() { provider.CopilotTokenURL, provider.CopilotUserURL = oldTok, oldUser })

	if extraBody != nil {
		p, err := provider.Find("copilot")
		if err != nil {
			t.Fatal(err)
		}
		q := *p
		q.ExtraBody = extraBody
		if err := provider.Save(q); err != nil {
			t.Fatal(err)
		}
	}
	return mock
}

func makePaddedChatImageRequest(model, dataURL string, totalBytes int) []byte {
	prefix := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":%q,"detail":"high"}},{"type":"text","text":"`, model, dataURL)
	suffix := `"}]}]}`
	pad := totalBytes - len(prefix) - len(suffix)
	if pad < 0 {
		panic(fmt.Sprintf("payload already exceeds %d bytes (prefix=%d)", totalBytes, len(prefix)))
	}
	return []byte(prefix + strings.Repeat("a", pad) + suffix)
}

func TestForkCopilotChat5MiBBoundaryAllModels(t *testing.T) {
	// Generate uncompressed noisy PNG so lossless stays PNG or Tier 2 converts to small JPEG.
	rawPNG := makeTestOpaquePNG(420, 420, 9, png.NoCompression)
	dataURL := toDataURL("image/png", rawPNG)

	models := []string{
		"gemini-4-carbon",
		"gemini-4-neon",
		"gemini-4-hydrogen",
		"gemini-4-argon",
		"gpt-4.1",
		"gemini-5-future",
	}
	for _, m := range models {
		t.Run(m, func(t *testing.T) {
			mock := setupBudgetCopilot(t, copilotChatHardCap, nil)
			s := New()

			// Exact 5,242,880 B -> must pass byte-for-byte untouched.
			exact := makePaddedChatImageRequest("copilot/"+m, dataURL, copilotChatHardCap)
			if len(exact) != copilotChatHardCap {
				t.Fatalf("bad exact payload len %d", len(exact))
			}
			// Request rewrites model to upstream name ("copilot/" prefix stripped in upstream wire).
			// Test model name without "copilot/" prefix inside exact wire measurement? Wait: rewriteModel
			// changes "copilot/<m>" -> "<m>" (shrinks 8 bytes)! Let's test both via fitImageBudget AND gateway!
			// For gateway exact byte test, check fitImageBudget directly at 5,242,880 B and 5,242,881 B,
			// AND test gateway with copilot/<m> accounting for "copilot/" removal!
			directExact := makePaddedChatImageRequest(m, dataURL, copilotChatHardCap)
			gotExact, _, ok := fitImageBudget(provider.Chat, directExact, copilotChatHardCap)
			if !ok || !bytes.Equal(gotExact, directExact) {
				t.Fatalf("exact %d B must stay byte-for-byte untouched (ok=%v, gotLen=%d)", copilotChatHardCap, ok, len(gotExact))
			}

			// 5,242,881 B -> must compress and fit <= 5,242,880 B while keeping high-detail metadata.
			// Account for gateway stripping "copilot/" (8 bytes) on the wire by adding 8+1 bytes.
			overWire := makePaddedChatImageRequest("copilot/"+m, dataURL, copilotChatHardCap+len("copilot/")+1)
			rec := httptest.NewRecorder()
			req := httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(overWire))
			req.Header.Set("Content-Type", "application/json")
			s.Handler().ServeHTTP(rec, req)
			if rec.Code != 200 {
				t.Fatalf("%s failed: %d %s", m, rec.Code, rec.Body.String())
			}
			calls := mock.asked()
			if len(calls) != 1 {
				t.Fatalf("calls = %d, want 1", len(calls))
			}
			if len(calls[0]) > copilotChatHardCap {
				t.Fatalf("sent %d bytes > %d", len(calls[0]), copilotChatHardCap)
			}
			if !strings.Contains(string(calls[0]), `"detail":"high"`) {
				t.Fatalf("detail field lost during compression")
			}

			// Exact 5,242,880 B on the wire via gateway stays untouched byte-for-byte (same PNG dataURL!).
			exactWireReq := makePaddedChatImageRequest("copilot/"+m, dataURL, copilotChatHardCap+len("copilot/"))
			rec2 := httptest.NewRecorder()
			req2 := httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(exactWireReq))
			req2.Header.Set("Content-Type", "application/json")
			s.Handler().ServeHTTP(rec2, req2)
			if rec2.Code != 200 {
				t.Fatalf("%s exact failed: %d %s", m, rec2.Code, rec2.Body.String())
			}
			calls = mock.asked()
			if len(calls) != 2 || len(calls[1]) != copilotChatHardCap || !bytes.Contains(calls[1], []byte(dataURL)) {
				t.Fatalf("gateway 5,242,880 B modified unexpectedly (len=%d)", len(calls[1]))
			}
		})
	}
}

func TestForkCopilotResponsesIsolationAndNoPoison(t *testing.T) {
	rawPNG := makeTestOpaquePNG(400, 400, 3, png.NoCompression)
	dataURL := toDataURL("image/png", rawPNG)
	mock := setupBudgetCopilot(t, 0, nil)
	s := New()

	// 1. Copilot /chat/completions learns a smaller 2 MiB body cap.
	s.bodyCaps.learn(bodyCapKey(provider.Provider{ID: "copilot"}, provider.Chat), 2<<20)

	// 2. Copilot /responses (gpt-6.2-sol) with > 5 MiB request MUST remain untouched on the wire.
	prefix := fmt.Sprintf(`{"model":"copilot/gpt-6.2-sol","store":false,"input":[{"type":"message","role":"user","content":[{"type":"input_image","image_url":%q},{"type":"input_text","text":"`, dataURL)
	suffix := `"}]}]}`
	target := copilotChatHardCap + 300_000
	pad := target - len(prefix) - len(suffix)
	respBody := []byte(prefix + strings.Repeat("r", pad) + suffix)

	rec := httptest.NewRecorder()
	req := httptest.NewRequest("POST", "/v1/responses", bytes.NewReader(respBody))
	req.Header.Set("Content-Type", "application/json")
	s.Handler().ServeHTTP(rec, req)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "RESP_OK") {
		t.Fatalf("/responses failed: %d %s", rec.Code, rec.Body.String())
	}
	calls := mock.asked()
	if len(calls) != 1 || len(calls[0]) <= copilotChatHardCap || !bytes.Contains(calls[0], []byte(dataURL)) {
		t.Fatalf("Copilot /responses was altered or poisoned by /chat/completions cap: len=%d", len(calls[0]))
	}
}

func TestForkExtraBodyPushesOverCapCaughtAndFitted(t *testing.T) {
	fresh(t)
	resetImageBudgetCacheForTest()

	rawPNG := makeTestOpaquePNG(450, 450, 5, png.NoCompression)
	dataURL := toDataURL("image/png", rawPNG)

	var mu sync.Mutex
	var calls [][]byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		calls = append(calls, b)
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"id":"c1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"CHAT_OK"},"finish_reason":"stop"}]}`)
	}))
	t.Cleanup(srv.Close)

	const capBytes = 2 << 20 // 2 MiB learned cap -> capNear = 1.8 MiB, capRoom = 1.5 MiB
	extraPad := `"` + strings.Repeat("x", 150_000) + `"`
	if err := provider.Save(provider.Provider{
		ID:        "extrabody",
		Name:      "ExtraBody",
		Key:       "sk-eb",
		Models:    []string{"m1"},
		Chat:      srv.URL + "/v1",
		ExtraBody: provider.ExtraBody{"fork_extra_pad": json.RawMessage(extraPad)},
	}); err != nil {
		t.Fatal(err)
	}

	s := New()
	s.bodyCaps.learn(bodyCapKey(provider.Provider{ID: "extrabody"}, provider.Chat), capBytes)

	// Wire body BEFORE ExtraBody is ~1.72 MiB (< capNear(2 MiB) = 1.8 MiB),
	// so after ExtraBody (+150 KB = ~1.87 MiB > 1.8 MiB) only post-ExtraBody withinCap catches it!
	preExtraTarget := capNear(capBytes) - 80_000
	reqBytes := makePaddedChatImageRequest("extrabody/m1", dataURL, preExtraTarget)

	rec := httptest.NewRecorder()
	req := httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(reqBytes))
	req.Header.Set("Content-Type", "application/json")
	s.Handler().ServeHTTP(rec, req)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "CHAT_OK") {
		t.Fatalf("extraBody budget fit failed: %d %s", rec.Code, rec.Body.String())
	}
	mu.Lock()
	defer mu.Unlock()
	if len(calls) != 1 {
		t.Fatalf("calls = %d, want 1", len(calls))
	}
	if len(calls[0]) > capRoom(capBytes) {
		t.Fatalf("wire body exceeded capRoom despite ExtraBody ordering: len=%d capRoom=%d", len(calls[0]), capRoom(capBytes))
	}
	if !strings.Contains(string(calls[0]), `"fork_extra_pad"`) {
		t.Fatalf("ExtraBody field missing from wire body")
	}
}

func TestForkImageBudgetTier1LosslessPNGMetadata(t *testing.T) {
	resetImageBudgetCacheForTest()
	srgb := makeRawPNGChunk("sRGB", []byte{0})
	phys := makeRawPNGChunk("pHYs", []byte{0, 0, 0x0b, 0x13, 0, 0, 0x0b, 0x13, 1})
	cicp := makeRawPNGChunk("cICP", []byte{1, 13, 0, 1})
	idot := makeRawPNGChunk("iDOT", bytes.Repeat([]byte{0xaa}, 4096))
	textJunk := makeRawPNGChunk("tEXt", append([]byte("Comment\x00"), bytes.Repeat([]byte("z"), 40_000)...))

	rawPNG := makeTestOpaquePNG(300, 300, 11, png.NoCompression, srgb, phys, cicp, idot, textJunk)
	body := makePaddedChatImageRequest("gemini-4-carbon", toDataURL("image/png", rawPNG), len(toDataURL("image/png", rawPNG))+2000)
	hardCap := len(body) - 10_000 // Tier 1 lossless alone saves far more than 10 KB

	out, dropped, ok := fitImageBudget(provider.Chat, body, hardCap)
	if !ok || dropped != 0 || len(out) > hardCap {
		t.Fatalf("Tier 1 lossless failed: ok=%v dropped=%d len=%d hardCap=%d", ok, dropped, len(out), hardCap)
	}
	urls := extractChatDataURLs(t, out)
	if len(urls) != 1 || !strings.HasPrefix(urls[0], "data:image/png;base64,") {
		t.Fatalf("expected lossless PNG output, got %q", urls)
	}
	_, b64, _ := parseSupportedDataURL(urls[0])
	decBytes, err := base64.StdEncoding.DecodeString(b64)
	if err != nil {
		t.Fatal(err)
	}
	info, err := parsePNGChunks(decBytes)
	if err != nil {
		t.Fatalf("invalid Tier 1 PNG: %v", err)
	}
	has := map[string]bool{}
	for _, ch := range info.chunks {
		has[ch.typ] = true
	}
	if has["iDOT"] || has["tEXt"] {
		t.Fatalf("expected iDOT/tEXt to be stripped, chunks=%v", has)
	}
	for _, want := range []string{"sRGB", "pHYs", "cICP"} {
		if !has[want] {
			t.Fatalf("expected %s chunk preserved, chunks=%v", want, has)
		}
	}
}

func TestForkImageBudgetTier2OpaqueJPEGvsAlphaAndHDRPreserved(t *testing.T) {
	resetImageBudgetCacheForTest()

	// 1. Opaque non-HDR PNG -> JPEG Q85 in Tier 2.
	opaquePNG := makeTestOpaquePNG(500, 500, 22, png.BestCompression)
	req1 := makePaddedChatImageRequest("gemini-4-carbon", toDataURL("image/png", opaquePNG), len(toDataURL("image/png", opaquePNG))+500)
	out1, dropped1, ok1 := fitImageBudget(provider.Chat, req1, len(req1)/2)
	if !ok1 || dropped1 != 0 {
		t.Fatalf("opaque Tier 2 failed: ok=%v dropped=%d", ok1, dropped1)
	}
	urls1 := extractChatDataURLs(t, out1)
	if len(urls1) != 1 || !strings.HasPrefix(urls1[0], "data:image/jpeg;base64,") {
		t.Fatalf("expected opaque PNG -> JPEG, got %q", urls1)
	}
	_, b64, _ := parseSupportedDataURL(urls1[0])
	rawJPEG, _ := base64.StdEncoding.DecodeString(b64)
	if _, err := jpeg.Decode(bytes.NewReader(rawJPEG)); err != nil {
		t.Fatalf("Tier 2 JPEG invalid: %v", err)
	}

	// 2. Alpha PNG & HDR (cICP) PNG -> NEVER converted to JPEG, resize in Tier 3 as PNG!
	makeNoisePNG := func(w, h int, seed uint32, withAlpha bool, extra ...[]byte) []byte {
		im := image.NewNRGBA(image.Rect(0, 0, w, h))
		st := seed
		for y := range h {
			for x := range w {
				st = st*1664525 + 1013904223
				a := uint8(255)
				if withAlpha && x%2 == 0 && y%2 == 0 {
					a = 128
				}
				im.SetNRGBA(x, y, color.NRGBA{
					R: uint8((st >> 24) & 0xff),
					G: uint8((st >> 16) & 0xff),
					B: uint8((st >> 8) & 0xff),
					A: a,
				})
			}
		}
		var b bytes.Buffer
		_ = (&png.Encoder{CompressionLevel: png.BestCompression}).Encode(&b, im)
		raw := b.Bytes()
		if len(extra) == 0 {
			return raw
		}
		var ex []byte
		for _, ch := range extra {
			ex = append(ex, ch...)
		}
		return bytes.Join([][]byte{raw[:8+12+13], ex, raw[8+12+13:]}, nil)
	}
	alphaPNG := makeNoisePNG(900, 900, 0x13579bdf, true)
	cicp := makeRawPNGChunk("cICP", []byte{9, 16, 0, 1})
	hdrPNG := makeNoisePNG(900, 900, 0x2468ace0, false, cicp)

	req2 := []byte(fmt.Sprintf(`{"model":"gemini-4-carbon","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}},{"type":"image_url","image_url":{"url":%q}}]}]}`,
		toDataURL("image/png", alphaPNG), toDataURL("image/png", hdrPNG)))
	// Force Tier 3 resize (alpha+HDR skip Tier 2).
	out2, dropped2, ok2 := fitImageBudget(provider.Chat, req2, len(req2)*9/10)
	if !ok2 || dropped2 != 0 {
		t.Fatalf("alpha/HDR resize failed: ok=%v dropped=%d", ok2, dropped2)
	}
	for i, u := range extractChatDataURLs(t, out2) {
		if !strings.HasPrefix(u, "data:image/png;base64,") {
			t.Fatalf("image %d converted away from PNG (alpha/HDR violation): %.40s", i, u)
		}
	}
}

func TestForkImageBudgetResizeMinShortSideAndAspectGuard(t *testing.T) {
	if w, h, ok := computeBudgetResizeDims(600, 600, 0.85); ok || w != 0 || h != 0 {
		t.Fatalf("short<=720 should skip resize, got %dx%d ok=%v", w, h, ok)
	}
	if w, h, ok := computeBudgetResizeDims(3200, 800, 0.85); ok || w != 0 || h != 0 {
		t.Fatalf("aspect>3:1 should skip resize, got %dx%d ok=%v", w, h, ok)
	}
	if w, h, ok := computeBudgetResizeDims(800, 800, 0.70); !ok || min(w, h) != 720 {
		t.Fatalf("expected min short side clamped to 720, got %dx%d ok=%v", w, h, ok)
	}
	if w, h, ok := computeBudgetResizeDims(2400, 1600, 0.85); !ok || w != 2040 || h != 1360 {
		t.Fatalf("expected 2040x1360, got %dx%d ok=%v", w, h, ok)
	}
	if w, h, ok := computeBudgetResizeDims(2400, 1600, 0.70); !ok || w != 1680 || h != 1120 {
		t.Fatalf("expected 1680x1120, got %dx%d ok=%v", w, h, ok)
	}
}

func TestForkImageBudgetTier5HistoryDropProtectsCurrentTurn(t *testing.T) {
	resetImageBudgetCacheForTest()
	histShot0 := "data:image/png;base64,HIST0_" + strings.Repeat("Z", 1_500_000)
	histShot1 := "data:image/png;base64,HIST1_" + strings.Repeat("Y", 1_500_000)
	currUserShot := "data:image/png;base64,CURR_USER_" + strings.Repeat("X", 500_000)
	currToolShot := "data:image/png;base64,CURR_TOOL_" + strings.Repeat("W", 500_000)

	body := []byte(fmt.Sprintf(`{"model":"gemini-4-carbon","messages":[`+
		`{"role":"user","content":[{"type":"text","text":"old turn"},{"type":"image_url","image_url":{"url":%q}}]},`+
		`{"role":"tool","tool_call_id":"t1","content":[{"type":"image_url","image_url":{"url":%q}}]},`+
		`{"role":"user","content":[{"type":"text","text":"current turn"},{"type":"image_url","image_url":{"url":%q}}]},`+
		`{"role":"assistant","content":"","tool_calls":[{"id":"t2","type":"function","function":{"name":"view","arguments":"{}"}}]},`+
		`{"role":"tool","tool_call_id":"t2","content":[{"type":"image_url","image_url":{"url":%q}}]}`+
		`]}`, histShot0, histShot1, currUserShot, currToolShot))

	out, dropped, ok := fitImageBudget(provider.Chat, body, 1_800_000)
	if !ok || dropped != 2 || len(out) > 1_800_000 {
		t.Fatalf("Tier 5 failed: ok=%v dropped=%d len=%d", ok, dropped, len(out))
	}
	s := string(out)
	if strings.Contains(s, "HIST0_") || strings.Contains(s, "HIST1_") {
		t.Fatalf("expected both history images to be dropped")
	}
	if !strings.Contains(s, "CURR_USER_") || !strings.Contains(s, "CURR_TOOL_") {
		t.Fatalf("protected current-turn images (user + trailing tool) must remain")
	}
	if strings.Count(s, imageLeftOut) != 2 {
		t.Fatalf("expected 2 imageLeftOut placeholders, got %d", strings.Count(s, imageLeftOut))
	}
}

func TestForkImageBudgetStepwiseRollback(t *testing.T) {
	resetImageBudgetCacheForTest()

	// Smooth multi-tone texture (like a UI gradient / screenshot without white-noise dithering)
	// compresses moderately in PNG (~250 KB) and shrinks dramatically in JPEG Q85 (~30 KB).
	photoImg := image.NewNRGBA(image.Rect(0, 0, 760, 760))
	for y := range 760 {
		for x := range 760 {
			r := uint8(((x * 255 / 760) + (y/16)*19 + ((x ^ y) & 0x1f)) & 0xff)
			g := uint8(((y * 255 / 760) + (x/16)*23 + (((x + y) >> 1) & 0x1f)) & 0xff)
			b := uint8((((x + y) * 127 / 760) + ((x * y) >> 8)) & 0xff)
			photoImg.SetNRGBA(x, y, color.NRGBA{R: r, G: g, B: b, A: 255})
		}
	}
	var hBuf bytes.Buffer
	_ = (&png.Encoder{CompressionLevel: png.BestCompression}).Encode(&hBuf, photoImg)
	// Add 120 KB compressible text chunk so Tier 1 strips it cleanly, while Tier 2 JPEG saves ~150+ KB more.
	histJunk := makeRawPNGChunk("tEXt", append([]byte("History\x00"), bytes.Repeat([]byte("h"), 120_000)...))
	histPNG := bytes.Join([][]byte{hBuf.Bytes()[:8+12+13], histJunk, hBuf.Bytes()[8+12+13:]}, nil)

	protJunk := makeRawPNGChunk("tEXt", append([]byte("Comment\x00"), bytes.Repeat([]byte("k"), 30_000)...))
	protPNG := makeTestOpaquePNG(240, 240, 42, png.BestCompression, protJunk) // Tier 1 strips ~30 KB

	histURL := toDataURL("image/png", histPNG)
	protURL := toDataURL("image/png", protPNG)
	body := []byte(fmt.Sprintf(`{"model":"gemini-4-carbon","messages":[`+
		`{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]},`+
		`{"role":"user","content":[{"type":"text","text":"keep me sharp"},{"type":"image_url","image_url":{"url":%q}}]}`+
		`]}`, histURL, protURL))

	histDummy := &budgetImage{kind: imgKindDataURL, origMIME: "image/png", origB64: strings.SplitN(histURL, ",", 2)[1], hash: sha256.Sum256([]byte(histURL))}
	protDummy := &budgetImage{kind: imgKindDataURL, origMIME: "image/png", origB64: strings.SplitN(protURL, ",", 2)[1], hash: sha256.Sum256([]byte(protURL))}
	t1Hist, _, okHist := encodeTierCandidate(histDummy, 1, nil, nil)
	t1Prot, _, okProt := encodeTierCandidate(protDummy, 1, nil, nil)
	t2Hist, _, okHistT2 := encodeTierCandidate(histDummy, 2, nil, nil)
	if !okHist || !okProt || !okHistT2 {
		t.Fatalf("expected Tier 1/2 improvements on fixtures (okHist=%v okProt=%v okHistT2=%v)", okHist, okProt, okHistT2)
	}
	wireLen := func(mime string, raw []byte) int {
		return len(jsonStringLiteral("data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(raw)))
	}
	overhead := len(body) - (len(histURL) + len(protURL) + 4)
	afterT1Len := overhead + wireLen("image/png", t1Hist) + wireLen("image/png", t1Prot)
	afterT2WithOrigProt := overhead + wireLen("image/jpeg", t2Hist) + (len(protURL) + 2)
	if afterT2WithOrigProt >= afterT1Len {
		t.Fatalf("fixture assumptions violated: afterT2WithOrigProt=%d >= afterT1Len=%d", afterT2WithOrigProt, afterT1Len)
	}
	// Target 100 bytes below afterT1Len -> Tier 1 alone cannot meet hardCap, so Tier 2 runs on hist
	// and creates enough headroom for stepwise rollback to revert prot back to original!
	hardCap := afterT1Len - 100

	out, dropped, ok := fitImageBudget(provider.Chat, body, hardCap)
	if !ok || dropped != 0 || len(out) > hardCap {
		t.Fatalf("rollback scenario failed: ok=%v dropped=%d len=%d hardCap=%d", ok, dropped, len(out), hardCap)
	}
	urls := extractChatDataURLs(t, out)
	if len(urls) != 2 {
		t.Fatalf("expected 2 images preserved, got %d", len(urls))
	}
	if !strings.HasPrefix(urls[0], "data:image/jpeg;base64,") {
		t.Fatalf("expected hist compressed to JPEG, got %.40s", urls[0])
	}
	if urls[1] != protURL {
		t.Fatalf("expected stepwise rollback to revert unnecessary Tier 1 on protected image")
	}
}

func TestForkImageBudgetSingleLargeImageUnder5MiBPassesUntouched(t *testing.T) {
	resetImageBudgetCacheForTest()

	// 1080x1080 NoCompression 3-byte RGB PNG is ~3.34 MiB raw (~4.45 MiB base64 JSON, < 5 MiB).
	// Upstream Copilot Chat accepts >3 MiB single images whenever total wire <= 5 MiB, so
	// the request must pass byte-for-byte untouched without preemptively degrading quality.
	bigRawPNG := makeTestOpaquePNG(1080, 1080, 77, png.NoCompression)
	if len(bigRawPNG) <= 3*1024*1024 {
		t.Fatalf("fixture should exceed 3 MiB raw, got %d", len(bigRawPNG))
	}
	dataURL := toDataURL("image/png", bigRawPNG)
	body := []byte(fmt.Sprintf(`{"model":"gemini-4-neon","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]}]}`, dataURL))
	if len(body) > copilotChatHardCap {
		t.Fatalf("fixture body=%d should be under 5 MiB", len(body))
	}

	out, dropped, ok := fitImageBudget(provider.Chat, body, copilotChatHardCap)
	if !ok || dropped != 0 || !bytes.Equal(out, body) {
		t.Fatalf("expected >3 MiB single image under 5 MiB body cap to pass untouched (ok=%v dropped=%d eq=%v)", ok, dropped, bytes.Equal(out, body))
	}
}

func TestForkImageBudgetLRUCacheReuse(t *testing.T) {
	resetImageBudgetCacheForTest()

	bigRawPNG := makeTestOpaquePNG(1030, 1030, 77, png.NoCompression)
	dataURL := toDataURL("image/png", bigRawPNG)
	body := makePaddedChatImageRequest("gemini-4-carbon", dataURL, copilotChatHardCap+100_000)

	out1, dropped1, ok1 := fitImageBudget(provider.Chat, body, copilotChatHardCap)
	if !ok1 || dropped1 != 0 || len(out1) > copilotChatHardCap || bytes.Equal(out1, body) {
		t.Fatalf("expected compression under 5 MiB: ok=%v dropped=%d len=%d", ok1, dropped1, len(out1))
	}

	// Second identical request hits LRU cache and yields byte-identical JSON for prefix caching.
	out2, dropped2, ok2 := fitImageBudget(provider.Chat, body, copilotChatHardCap)
	if !ok2 || dropped2 != 0 || !bytes.Equal(out1, out2) {
		t.Fatalf("cache hit produced non-identical output (ok=%v dropped=%d eq=%v)", ok2, dropped2, bytes.Equal(out1, out2))
	}
}

func TestForkImageBudgetSafetyGuards(t *testing.T) {
	resetImageBudgetCacheForTest()

	validPNG := makeTestOpaquePNG(300, 300, 1, png.DefaultCompression)
	badCRC := toDataURL("image/png", makeCorruptCRCPNG(validPNG))
	interlaced := toDataURL("image/png", makeInterlacedPNG(300, 300))
	bomb := toDataURL("image/png", makeFakeDimensionPNG(10000, 10000))
	actlChunk := makeRawPNGChunk("acTL", []byte{0, 0, 0, 2, 0, 0, 0, 0})
	animated := toDataURL("image/png", makeTestOpaquePNG(64, 64, 2, png.DefaultCompression, actlChunk))
	corrupt := "data:image/png;base64,NOT_VALID_BASE64!!!"

	for _, tc := range []struct {
		name string
		url  string
	}{
		{"bad_crc", badCRC},
		{"interlaced", interlaced},
		{"decompression_bomb", bomb},
		{"animated", animated},
		{"corrupt_b64", corrupt},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var used int64
			body := []byte(fmt.Sprintf(`{"model":"gemini-4-carbon","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]}]}`, tc.url))
			// Latest user message protected -> Tiers 1..4 must skip cleanly without panicking, Tier 5 cannot drop -> ok=false, body untouched.
			out, dropped, ok := fitImageBudget(provider.Chat, body, len(body)-100)
			_ = used
			if ok || dropped != 0 || !bytes.Equal(out, body) {
				t.Fatalf("%s unexpectedly modified or crashed: ok=%v dropped=%d", tc.name, ok, dropped)
			}
		})
	}
}

func TestForkRefitOverCapSingle075StepWhenNoStatedSize(t *testing.T) {
	fresh(t)
	resetImageBudgetCacheForTest()

	// Build a 6 MB session of uncompressible fake 1 MB screenshots in history + latest user screenshot.
	var sb strings.Builder
	sb.WriteString(`{"model":"fake/m1","messages":[`)
	for i := range 5 {
		fmt.Fprintf(&sb, `{"role":"user","content":[{"type":"text","text":"h%d"},{"type":"image_url","image_url":{"url":"data:image/png;base64,FAKE%02d%s"}}]},`, i, i, strings.Repeat("A", 1_000_000))
	}
	fmt.Fprintf(&sb, `{"role":"user","content":[{"type":"text","text":"latest"},{"type":"image_url","image_url":{"url":"data:image/png;base64,LAST%s"}}]}]}`, strings.Repeat("B", 1_000_000))
	reqBody := sb.String()

	var mu sync.Mutex
	var calls [][]byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		calls = append(calls, b)
		n := len(calls)
		mu.Unlock()
		if n == 1 {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusRequestEntityTooLarge)
			io.WriteString(w, `{"error":{"message":"Request body is too large"}}`) // NO stated size!
			return
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"id":"c1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"OK"},"finish_reason":"stop"}]}`)
	}))
	t.Cleanup(srv.Close)

	if err := provider.Save(provider.Provider{
		ID: "fake", Name: "Fake", Key: "sk", Models: []string{"m1"}, Chat: srv.URL + "/v1",
	}); err != nil {
		t.Fatal(err)
	}

	s := New()
	rec := httptest.NewRecorder()
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(reqBody))
	req.Header.Set("Content-Type", "application/json")
	s.Handler().ServeHTTP(rec, req)
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "OK") {
		t.Fatalf("refit failed: %d %s", rec.Code, rec.Body.String())
	}
	mu.Lock()
	defer mu.Unlock()
	if len(calls) != 2 {
		t.Fatalf("calls = %d, want 2", len(calls))
	}
	sent0, sent1 := len(calls[0]), len(calls[1])
	// Single 0.75x step from ~6 MB drops 2 oldest screenshots (~4 MB), whereas double 0.75x (0.5625x = ~3.375 MB)
	// would drop 3 screenshots (~3 MB). Verify sent1 > sent0*60/100 and sent1 <= capRoom(sent0).
	if sent1 > capRoom(sent0) || sent1 <= sent0*60/100 {
		t.Fatalf("expected single 0.75x refit step: sent0=%d sent1=%d capRoom=%d", sent0, sent1, capRoom(sent0))
	}
}

func TestForkCopilotChat5MiBHysteresisAndMultiTurnPrefixCache(t *testing.T) {
	mock := setupBudgetCopilot(t, copilotChatHardCap, nil)
	s := New()

	// Two ~2.13 MB PNG data URLs (730x730 NoCompression -> ~1.60 MB raw each).
	img0URL := toDataURL("image/png", makeTestOpaquePNG(730, 730, 13, png.NoCompression))
	img1URL := toDataURL("image/png", makeTestOpaquePNG(730, 730, 29, png.NoCompression))

	m0 := fmt.Sprintf(`{"role":"user","content":[{"type":"text","text":"oldest shot"},{"type":"image_url","image_url":{"url":%q,"detail":"high"}}]}`, img0URL)
	a0 := `{"role":"assistant","content":"noted shot 0"}`
	m1 := fmt.Sprintf(`{"role":"user","content":[{"type":"text","text":"newer shot"},{"type":"image_url","image_url":{"url":%q}}]}`, img1URL)
	a1 := `{"role":"assistant","content":"noted shot 1"}`

	postTurn := func(msgs ...string) {
		t.Helper()
		reqBody := fmt.Sprintf(`{"model":"copilot/gemini-4-carbon","messages":[%s]}`, strings.Join(msgs, ","))
		rec := httptest.NewRecorder()
		req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(reqBody))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Magpie-Session", "sess-hysteresis-1")
		s.Handler().ServeHTTP(rec, req)
		if rec.Code != 200 {
			t.Fatalf("gateway turn failed: %d %s", rec.Code, rec.Body.String())
		}
	}

	// Turn 1: single image < 5 MiB -> untouched byte-for-byte.
	postTurn(m0)

	// Turn 2: crosses 5 MiB (> 5,242,880 B) -> tail-first compresses M1 down under 4.0 MiB (softTarget),
	// leaving older M0 untouched byte-for-byte.
	turn2Text := fmt.Sprintf(`{"role":"user","content":%q}`, "turn2 "+strings.Repeat("b", 1_150_000))
	postTurn(m0, a0, m1, a1, turn2Text)

	// Turns 3..5: each adds +150 KB pure text (raw request stays > 5 MiB, sticky M1 keeps wire < 5 MiB).
	msgs := []string{m0, a0, m1, a1, turn2Text, `{"role":"assistant","content":"ok 2"}`}
	for turn := 3; turn <= 5; turn++ {
		msgs = append(msgs,
			fmt.Sprintf(`{"role":"user","content":%q}`, fmt.Sprintf("turn%d %s", turn, strings.Repeat("c", 150_000))),
			fmt.Sprintf(`{"role":"assistant","content":"ok %d"}`, turn),
		)
		postTurn(msgs[:len(msgs)-1]...)
	}

	calls := mock.asked()
	if len(calls) != 5 {
		t.Fatalf("calls = %d, want 5", len(calls))
	}
	if !bytes.Contains(calls[0], []byte(img0URL)) {
		t.Fatalf("Turn 1 (< 5 MiB) modified img0 unexpectedly")
	}
	if len(calls[1]) > copilotChatSoftCap {
		t.Fatalf("Turn 2 expected hysteresis fit <= %d (softTarget), got %d", copilotChatSoftCap, len(calls[1]))
	}
	if !bytes.Contains(calls[1], []byte(img0URL)) {
		t.Fatalf("Turn 2 touched oldest cached img0 instead of compressing newer history img1 first")
	}
	m2OnTurn2 := gjson.GetBytes(calls[1], "messages.2").Raw
	if !strings.Contains(m2OnTurn2, "data:image/jpeg;base64,") {
		t.Fatalf("expected newer history img1 compressed to JPEG on Turn 2, got %.80s", m2OnTurn2)
	}

	m0OnTurn2 := gjson.GetBytes(calls[1], "messages.0").Raw
	for i := 2; i < len(calls); i++ {
		if len(calls[i]) > copilotChatHardCap {
			t.Fatalf("Turn %d exceeded 5 MiB hardCap: %d", i+1, len(calls[i]))
		}
		if gjson.GetBytes(calls[i], "messages.0").Raw != m0OnTurn2 {
			t.Fatalf("Turn %d broke prefix at messages[0]", i+1)
		}
		if gjson.GetBytes(calls[i], "messages.2").Raw != m2OnTurn2 {
			t.Fatalf("Turn %d drifted/bounced messages[2] away from Turn 2 sticky wire bytes", i+1)
		}
	}
}

func TestForkImageBudgetStickyFloorPreventsRollbackFlip(t *testing.T) {
	resetImageBudgetCacheForTest()

	// img0: smooth PNG + text chunk (Tier 1 strips text chunk, Tier 2 JPEG shrinks much smaller).
	// img1: large uncompressed gradient PNG (Tier 2 JPEG shrinks by > 1.5 MB).
	img0Raw := makeTestOpaquePNG(500, 500, 19, png.NoCompression,
		makeRawPNGChunk("tEXt", append([]byte("Meta\x00"), bytes.Repeat([]byte("m"), 40_000)...)))
	img0URL := toDataURL("image/png", img0Raw)
	img1URL := toDataURL("image/png", makeTestOpaquePNG(1200, 1200, 23, png.NoCompression))

	body := []byte(fmt.Sprintf(`{"model":"gemini-4-carbon","messages":[`+
		`{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]},`+
		`{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]},`+
		`{"role":"user","content":"latest question"}`+
		`]}`, img0URL, img1URL))

	imgs := collectBudgetImages(provider.Chat, body)
	if len(imgs) != 2 {
		t.Fatalf("expected 2 images, got %d", len(imgs))
	}
	// Simulate img0 already sticky at Tier 2 (JPEG). Compute img0/img1 Tier 2 wire sizes so total
	// starts above triggerCap before img1 compresses, yet after img1 -> T2 leaves > len(img0URL) room.
	t2Img0, _, ok0 := encodeTierCandidate(&imgs[0], 2, nil, nil)
	t2Img1, _, ok1 := encodeTierCandidate(&imgs[1], 2, nil, nil)
	if !ok0 || !ok1 {
		t.Fatalf("fixture encode failed (ok0=%v ok1=%v)", ok0, ok1)
	}
	afterStickyOnlyLen := len(body) + makeCompressedSnapshot(&imgs[0], 2, t2Img0, "image/jpeg").delta
	afterBothT2Len := afterStickyOnlyLen + makeCompressedSnapshot(&imgs[1], 2, t2Img1, "image/jpeg").delta

	opts := budgetFitOptions{
		hardCap:     afterStickyOnlyLen - 10_000,
		triggerCap:  afterStickyOnlyLen - 10_000,
		softTarget:  afterStickyOnlyLen - 10_000,
		protTarget:  afterStickyOnlyLen - 10_000,
		dropTrigger: afterStickyOnlyLen - 10_000,
		stickyTier: func(msgIdx int, hash [sha256.Size]byte) int {
			if msgIdx == 0 && hash == imgs[0].hash {
				return 2
			}
			return 0
		},
	}
	if opts.softTarget-afterBothT2Len <= len(img0URL)-len(t2Img0) {
		t.Fatalf("expected sufficient slack after img1->T2 so only floorVer prevents img0 rollback (slack=%d)", opts.softTarget-afterBothT2Len)
	}

	out, dropped, updates, ok := fitImageBudgetWithOptions(provider.Chat, body, opts)
	if !ok || dropped != 0 || len(out) > opts.hardCap {
		t.Fatalf("fit failed: ok=%v dropped=%d len=%d hardCap=%d", ok, dropped, len(out), opts.hardCap)
	}
	urls := extractChatDataURLs(t, out)
	if len(urls) != 2 {
		t.Fatalf("expected 2 images, got %d", len(urls))
	}
	if !strings.HasPrefix(urls[0], "data:image/jpeg;base64,") {
		t.Fatalf("sticky Tier 2 on img0 bounced back! got %.50s", urls[0])
	}
	var gotTier0 int
	for _, u := range updates {
		if u.msgIdx == 0 {
			gotTier0 = u.tier
		}
	}
	if gotTier0 < 2 {
		t.Fatalf("expected sticky update tier >= 2 for img0, got %d", gotTier0)
	}
}

func TestForkImageBudgetStickyIsolationAndFailedAttemptNoPoison(t *testing.T) {
	fresh(t)
	resetImageBudgetCacheForTest()

	imgURL := toDataURL("image/png", makeTestOpaquePNG(640, 640, 37, png.NoCompression))

	var mu sync.Mutex
	var failNext bool
	var calls [][]byte
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/models":
			io.WriteString(w, `{"data":[{"id":"gemini-4-carbon","name":"Gemini 4 Carbon","model_picker_enabled":true,"policy":{"state":"enabled"},"supported_endpoints":["/chat/completions"],"capabilities":{"type":"chat","supports":{}}}]}`)
		case "/chat/completions":
			b, _ := io.ReadAll(r.Body)
			mu.Lock()
			calls = append(calls, b)
			fail := failNext
			mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			if fail {
				w.WriteHeader(http.StatusInternalServerError)
				io.WriteString(w, `{"error":{"message":"upstream hiccup"}}`)
				return
			}
			io.WriteString(w, `{"id":"chat_ok","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"OK"},"finish_reason":"stop"}]}`)
		default:
			w.WriteHeader(404)
		}
	}))
	t.Cleanup(api.Close)

	cfg := os.Getenv("XDG_CONFIG_HOME")
	os.MkdirAll(filepath.Join(cfg, "github-copilot"), 0o755)
	os.WriteFile(filepath.Join(cfg, "github-copilot", "apps.json"), mustJSON(map[string]any{
		"github.com:Iv1.x": map[string]any{"user": "alice", "oauth_token": "gho_alice"},
	}), 0o600)
	gh := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/token") {
			json.NewEncoder(w).Encode(map[string]any{"token": "sess", "expires_at": time.Now().Add(time.Hour).Unix(), "endpoints": map[string]string{"api": api.URL}})
			return
		}
		io.WriteString(w, `{"copilot_plan":"individual"}`)
	}))
	t.Cleanup(gh.Close)
	oldTok, oldUser := provider.CopilotTokenURL, provider.CopilotUserURL
	provider.CopilotTokenURL, provider.CopilotUserURL = gh.URL+"/token", gh.URL+"/user"
	t.Cleanup(func() { provider.CopilotTokenURL, provider.CopilotUserURL = oldTok, oldUser })

	s := New()
	send := func(sess string, body []byte) int {
		rec := httptest.NewRecorder()
		req := httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Magpie-Session", sess)
		s.Handler().ServeHTTP(rec, req)
		return rec.Code
	}

	lastCall := func() []byte {
		mu.Lock()
		defer mu.Unlock()
		return calls[len(calls)-1]
	}

	// 1. Failing upstream (HTTP 500, even across retries) on > 5 MiB request MUST NOT commit sticky tier.
	mu.Lock()
	failNext = true
	mu.Unlock()
	overBody := []byte(fmt.Sprintf(`{"model":"copilot/gemini-4-carbon","messages":[`+
		`{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]},`+
		`{"role":"user","content":%q}]}`, imgURL, strings.Repeat("p", copilotChatHardCap-len(imgURL)+200_000)))
	if code := send("sess-fail", overBody); code != 500 {
		t.Fatalf("expected 500, got %d", code)
	}

	mu.Lock()
	failNext = false
	mu.Unlock()
	underSameSess := []byte(fmt.Sprintf(`{"model":"copilot/gemini-4-carbon","messages":[`+
		`{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]},`+
		`{"role":"user","content":"small follow-up"}]}`, imgURL))
	if code := send("sess-fail", underSameSess); code != 200 {
		t.Fatalf("expected 200, got %d", code)
	}
	if !bytes.Contains(lastCall(), []byte(imgURL)) {
		t.Fatalf("failed HTTP 500 turn poisoned sticky state for sess-fail")
	}

	// 2. Successful > 5 MiB request on sess-a commits sticky tier on msgIdx=0;
	// sess-b sending same imgURL < 5 MiB MUST remain untouched;
	// sess-a re-pasting same imgURL at msgIdx=2 keeps msgIdx=0 sticky and msgIdx=2 original!
	if code := send("sess-a", overBody); code != 200 {
		t.Fatalf("expected 200 for sess-a overBody, got %d", code)
	}
	if code := send("sess-b", underSameSess); code != 200 {
		t.Fatalf("expected 200 for sess-b, got %d", code)
	}
	sessBCall := lastCall()
	repasted := []byte(fmt.Sprintf(`{"model":"copilot/gemini-4-carbon","messages":[`+
		`{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]},`+
		`{"role":"assistant","content":"ack"},`+
		`{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]}]}`, imgURL, imgURL))
	if code := send("sess-a", repasted); code != 200 {
		t.Fatalf("expected 200 for sess-a repasted, got %d", code)
	}
	sessARepasteCall := lastCall()

	if !bytes.Contains(sessBCall, []byte(imgURL)) {
		t.Fatalf("sess-a sticky tier leaked to sess-b")
	}
	urls := extractChatDataURLs(t, sessARepasteCall)
	if len(urls) != 2 {
		t.Fatalf("expected 2 images in repaste call, got %d", len(urls))
	}
	if urls[0] == imgURL {
		t.Fatalf("expected sess-a msgIdx=0 to stay sticky compressed")
	}
	if urls[1] != imgURL {
		t.Fatalf("expected newly pasted sess-a msgIdx=2 to start fresh uncompressed")
	}
}

func TestForkImageBudgetSoftTargetUnreachableStillMeetsHardCap(t *testing.T) {
	resetImageBudgetCacheForTest()

	imgURL := toDataURL("image/png", makeTestOpaquePNG(520, 520, 17, png.NoCompression))
	// 4.35 MiB of uncompressible text + ~1.08 MiB PNG -> ~5.43 MiB (> 5.0 MiB hardCap).
	// Compressing image drops total to ~4.39 MiB: still > 4.0 MiB softTarget, but <= 5.0 MiB hardCap!
	hugeText := strings.Repeat("t", 4_550_000)
	body := []byte(fmt.Sprintf(`{"model":"gemini-4-carbon","messages":[`+
		`{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]},`+
		`{"role":"user","content":%q}]}`, imgURL, hugeText))

	out, dropped, _, ok := fitImageBudgetWithOptions(provider.Chat, body, budgetFitOptions{
		hardCap:     copilotChatHardCap,
		triggerCap:  copilotChatHardCap,
		softTarget:  copilotChatSoftCap,
		protTarget:  copilotChatHardCap,
		dropTrigger: copilotChatHardCap,
	})
	if !ok {
		t.Fatalf("expected ok=true when total <= hardCap despite exceeding softTarget")
	}
	if dropped != 0 {
		t.Fatalf("expected dropped=0 (no Tier 5 drop once <= hardCap), got %d", dropped)
	}
	if len(out) > copilotChatHardCap || len(out) <= copilotChatSoftCap {
		t.Fatalf("unexpected len(out)=%d (want between %d and %d)", len(out), copilotChatSoftCap, copilotChatHardCap)
	}
}

func TestForkImageBudgetProtectedLosslessBeforeHistoryTouch(t *testing.T) {
	resetImageBudgetCacheForTest()

	histURL := toDataURL("image/png", makeTestOpaquePNG(450, 450, 31, png.BestCompression))
	protJunk := makeRawPNGChunk("tEXt", append([]byte("Comment\x00"), bytes.Repeat([]byte("z"), 1_150_000)...))
	protURL := toDataURL("image/png", makeTestOpaquePNG(240, 240, 41, png.BestCompression, protJunk))

	// Construct body right above 5 MiB so stripping prot's metadata chunk alone brings it <= 4.0 MiB softTarget.
	prefix := fmt.Sprintf(`{"model":"gemini-4-carbon","messages":[`+
		`{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]},`+
		`{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}},{"type":"text","text":"`, histURL, protURL)
	suffix := `"}]}]}`
	pad := (copilotChatHardCap + 50_000) - len(prefix) - len(suffix)
	if pad < 0 {
		t.Fatalf("unexpected negative pad %d", pad)
	}
	body := []byte(prefix + strings.Repeat("w", pad) + suffix)

	out, dropped, _, ok := fitImageBudgetWithOptions(provider.Chat, body, budgetFitOptions{
		hardCap:     copilotChatHardCap,
		triggerCap:  copilotChatHardCap,
		softTarget:  copilotChatSoftCap,
		protTarget:  copilotChatHardCap,
		dropTrigger: copilotChatHardCap,
	})
	if !ok || dropped != 0 || len(out) > copilotChatSoftCap {
		t.Fatalf("Pass 0 protected lossless failed: ok=%v dropped=%d len=%d softCap=%d", ok, dropped, len(out), copilotChatSoftCap)
	}
	urls := extractChatDataURLs(t, out)
	if len(urls) != 2 {
		t.Fatalf("expected 2 images, got %d", len(urls))
	}
	if urls[0] != histURL {
		t.Fatalf("Pass 0 should leave cached history image untouched when protected Tier 1 reaches softTarget")
	}
	if !strings.HasPrefix(urls[1], "data:image/png;base64,") {
		t.Fatalf("expected protected image to remain lossless PNG, got %.40s", urls[1])
	}
}

func makeTexturedOpaquePNG(w, h int, seed uint32, level png.CompressionLevel, extra ...[]byte) []byte {
	im := image.NewRGBA(image.Rect(0, 0, w, h))
	phase := float64(seed%37) * 0.17
	for y := range h {
		fy := float64(y) / float64(max(h, 1))
		sy := math.Sin(fy*41.0 + phase)
		cy := math.Cos(fy*29.0 - phase)
		for x := range w {
			// Smooth multi-frequency shading (similar entropy to rendered illustrations)
			// so PNG stays ~1-1.5 MB while JPEG Q85 shrinks ~85-90%.
			fx := float64(x) / float64(max(w, 1))
			v1 := math.Sin(fx*37.0+fy*23.0+phase) + 0.5*math.Cos((fx-fy)*53.0)
			v2 := math.Cos(fx*31.0-fy*43.0+phase*1.3) + 0.5*sy
			v3 := math.Sin((fx*fx+fy*fy)*79.0+phase*0.7) + 0.5*cy
			im.SetRGBA(x, y, color.RGBA{
				R: uint8(128 + 52*v1 + 24*v2),
				G: uint8(128 + 48*v2 + 26*v3),
				B: uint8(128 + 50*v3 + 22*v1),
				A: 255,
			})
		}
	}
	var b bytes.Buffer
	_ = (&png.Encoder{CompressionLevel: level}).Encode(&b, im)
	raw := b.Bytes()
	if len(extra) == 0 {
		return raw
	}
	var ex []byte
	for _, ch := range extra {
		ex = append(ex, ch...)
	}
	return bytes.Join([][]byte{raw[:8+12+13], ex, raw[8+12+13:]}, nil)
}

func TestForkImageBudgetFourLargeProtectedPNGsFitFastUnder5MiB(t *testing.T) {
	resetImageBudgetCacheForTest()

	histURL := toDataURL("image/png", makeTexturedOpaquePNG(900, 900, 101, png.DefaultCompression))
	cabx := makeRawPNGChunk("caBX", bytes.Repeat([]byte{0x5a}, 20_000))
	protURLs := make([]string, 4)
	for i := range 4 {
		protURLs[i] = toDataURL("image/png", makeTexturedOpaquePNG(1254, 1254, uint32(200+i), png.DefaultCompression, cabx))
	}

	body := []byte(fmt.Sprintf(`{"model":"gemini-4-neon","messages":[`+
		`{"role":"user","content":[{"type":"text","text":"earlier"},{"type":"image_url","image_url":{"url":%q}}]},`+
		`{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"imagegen","arguments":"{}"}}]},`+
		`{"role":"tool","tool_call_id":"c1","content":"ok"},`+
		`{"role":"user","content":[{"type":"text","text":%q},`+
		`{"type":"image_url","image_url":{"url":%q}},`+
		`{"type":"image_url","image_url":{"url":%q}},`+
		`{"type":"image_url","image_url":{"url":%q}},`+
		`{"type":"image_url","image_url":{"url":%q}}]}]}`,
		histURL, strings.Repeat("a", 1_500_000), protURLs[0], protURLs[1], protURLs[2], protURLs[3]))

	if len(body) <= copilotChatHardCap {
		t.Fatalf("fixture should exceed 5 MiB hardCap, got %d", len(body))
	}
	prov := &imageProvenance{
		roles: []imageOrigin{
			imgOriginHistory,
			imgOriginTrailingTool,
			imgOriginTrailingTool,
			imgOriginTrailingTool,
			imgOriginTrailingTool,
		},
	}

	out, dropped, _, _, ok := fitImageBudgetWithProvenance(provider.Chat, body, budgetFitOptions{
		hardCap:     copilotChatHardCap,
		triggerCap:  copilotChatHardCap,
		softTarget:  copilotChatSoftCap,
		protTarget:  copilotChatHardCap,
		dropTrigger: copilotChatHardCap,
		prov:        prov,
	})

	if !ok || len(out) > copilotChatHardCap {
		t.Fatalf("4 protected 1254x1254 PNGs failed to fit under 5 MiB: ok=%v len=%d hardCap=%d", ok, len(out), copilotChatHardCap)
	}
	if dropped != 0 {
		t.Fatalf("expected Phase C rollback to restore history image once protected PNGs fit as JPEG, got dropped=%d (len=%d)", dropped, len(out))
	}
	urls := extractChatDataURLs(t, out)
	if len(urls) != 5 {
		t.Fatalf("expected all 5 images preserved, got %d", len(urls))
	}
	jpegCount := 0
	for i := 1; i < 5; i++ {
		if strings.HasPrefix(urls[i], "data:image/jpeg;base64,") {
			jpegCount++
		}
	}
	if jpegCount < 2 {
		t.Fatalf("expected protected PNGs to convert to JPEG under 5 MiB cap, got jpegCount=%d", jpegCount)
	}
}

func TestForkImageBudgetDropsOldHistoryBeforeLossyProtected(t *testing.T) {
	resetImageBudgetCacheForTest()

	// Two uncompressible drop-only history images (~1.6 MB each) + 1 crisp protected opaque PNG (~1.2 MB)
	// + ~1.5 MB text = ~5.9 MB (> 5 MiB hardCap).
	// Dropping old history brings body to ~2.7 MB (<= 4 MiB softTarget), so the protected PNG must stay lossless.
	hist0 := "data:image/png;base64,HIST0_" + strings.Repeat("Z", 1_600_000)
	hist1 := "data:image/png;base64,HIST1_" + strings.Repeat("Y", 1_600_000)
	protPNG := makeTexturedOpaquePNG(900, 900, 77, png.DefaultCompression)
	protURL := toDataURL("image/png", protPNG)

	body := []byte(fmt.Sprintf(`{"model":"gemini-4-neon","messages":[`+
		`{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]},`+
		`{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]},`+
		`{"role":"user","content":[{"type":"text","text":%q},{"type":"image_url","image_url":{"url":%q}}]}]}`,
		hist0, hist1, strings.Repeat("t", 1_500_000), protURL))

	if len(body) <= copilotChatHardCap {
		t.Fatalf("fixture should exceed 5 MiB hardCap, got %d", len(body))
	}
	out, dropped, _, _, ok := fitImageBudgetWithProvenance(provider.Chat, body, budgetFitOptions{
		hardCap:     copilotChatHardCap,
		triggerCap:  copilotChatHardCap,
		softTarget:  copilotChatSoftCap,
		protTarget:  copilotChatHardCap,
		dropTrigger: copilotChatHardCap,
	})
	if !ok || len(out) > copilotChatHardCap {
		t.Fatalf("expected fit under 5 MiB: ok=%v len=%d", ok, len(out))
	}
	if dropped == 0 {
		t.Fatalf("expected old history images to be dropped before lossy-compressing protected PNG (len=%d)", len(out))
	}
	urls := extractChatDataURLs(t, out)
	if len(urls) == 0 || urls[len(urls)-1] != protURL {
		t.Fatalf("protected current-turn PNG should stay byte-identical lossless when dropping history suffices")
	}
}

func TestForkImageBudgetProtectedDecodeNotStarvedByHistoryDecodeBudget(t *testing.T) {
	resetImageBudgetCacheForTest()

	// 18 distinct 1254x1254 history PNGs genuinely exceed the 96 MiB (100,663,296 B) cumulative RGBA
	// decode budget: 18 * 1254 * 1254 * 4 = 113,221,152 B. Protected current-turn PNGs must still
	// reclaim decoded history memory and convert to JPEG to meet hardCap.
	var msgs []string
	var roles []imageOrigin
	for i := range 18 {
		im := image.NewRGBA(image.Rect(0, 0, 1254, 1254))
		im.SetRGBA(i, i, color.RGBA{R: uint8(i + 1), G: 100, B: 200, A: 255})
		var buf bytes.Buffer
		_ = (&png.Encoder{CompressionLevel: png.BestSpeed}).Encode(&buf, im)
		u := toDataURL("image/png", buf.Bytes())
		msgs = append(msgs, fmt.Sprintf(`{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]}`, u))
		roles = append(roles, imgOriginHistory)
	}
	prot0 := toDataURL("image/png", makeTexturedOpaquePNG(1254, 1254, 301, png.DefaultCompression))
	prot1 := toDataURL("image/png", makeTexturedOpaquePNG(1254, 1254, 302, png.DefaultCompression))
	msgs = append(msgs, fmt.Sprintf(`{"role":"user","content":[{"type":"text","text":%q},{"type":"image_url","image_url":{"url":%q}},{"type":"image_url","image_url":{"url":%q}}]}`,
		strings.Repeat("x", 2_800_000), prot0, prot1))
	roles = append(roles, imgOriginTrailingTool, imgOriginTrailingTool)

	body := []byte(`{"model":"gemini-4-neon","messages":[` + strings.Join(msgs, ",") + `]}`)
	if len(body) <= copilotChatHardCap {
		t.Fatalf("fixture should exceed 5 MiB hardCap, got %d", len(body))
	}

	out, _, _, _, ok := fitImageBudgetWithProvenance(provider.Chat, body, budgetFitOptions{
		hardCap:         copilotChatHardCap,
		triggerCap:      copilotChatHardCap,
		softTarget:      copilotChatSoftCap,
		protTarget:      copilotChatHardCap,
		dropTrigger:     copilotChatHardCap,
		prov:            &imageProvenance{roles: roles},
		historyDeadline: 30 * time.Second,
	})
	if !ok || len(out) > copilotChatHardCap {
		t.Fatalf("protected images were starved by history decode budget: ok=%v len=%d hardCap=%d", ok, len(out), copilotChatHardCap)
	}
}

func TestForkImageBudgetDecodeReclaimAccounting(t *testing.T) {
	// Deterministic unit test for total decode budget exhaustion, reclaim, retry, and accounting.
	raw := makeTestOpaquePNG(1000, 1000, 9, png.BestSpeed) // 4,000,000 B RGBA
	imgs := make([]budgetImage, 2)
	for i := range imgs {
		imgs[i] = budgetImage{
			origMIME:   "image/png",
			origRaw:    raw,
			origLoaded: true,
		}
	}

	var decodeUsed int64
	if !imgs[0].ensureDecoded(&decodeUsed, nil) {
		t.Fatal("first decode failed unexpectedly")
	}
	const rgba1000 = int64(1000 * 1000 * 4)
	if decodeUsed != rgba1000 || imgs[0].decBytes != rgba1000 {
		t.Fatalf("expected decodeUsed=%d decBytes=%d, got %d / %d", rgba1000, rgba1000, decodeUsed, imgs[0].decBytes)
	}

	// Push decodeUsed just shy of forkTotalDecodeBudget so imgs[1] triggers errTotalDecodeBudget.
	decodeUsed = forkTotalDecodeBudget - rgba1000 + 1
	imgs[0].decBytes = decodeUsed
	reclaimed := 0
	reclaim := func() {
		reclaimed++
		imgs[0].releaseDecoded(&decodeUsed)
	}

	// Without reclaim, failure must stay retryable (unusable == false, decLoaded == false).
	if imgs[1].ensureDecoded(&decodeUsed, nil) {
		t.Fatal("expected decode to fail when budget exhausted without reclaim")
	}
	if imgs[1].unusable || imgs[1].decLoaded {
		t.Fatalf("total decode budget failure must remain retryable: unusable=%v decLoaded=%v", imgs[1].unusable, imgs[1].decLoaded)
	}

	// With reclaim, imgs[0] is evicted, decodeUsed drops to 0, and imgs[1] succeeds cleanly.
	if !imgs[1].ensureDecoded(&decodeUsed, reclaim) {
		t.Fatal("expected decode to succeed after reclaim")
	}
	if reclaimed != 1 {
		t.Fatalf("expected reclaim called once, got %d", reclaimed)
	}
	if imgs[0].decImg != nil || imgs[0].decLoaded || imgs[0].decBytes != 0 {
		t.Fatalf("expected imgs[0] released after reclaim")
	}
	if decodeUsed != rgba1000 || imgs[1].decBytes != rgba1000 {
		t.Fatalf("expected decodeUsed=%d after reclaim+decode, got %d (decBytes=%d)", rgba1000, decodeUsed, imgs[1].decBytes)
	}
}

func TestForkImageBudgetProtectedRescueSurvivesExpiredHistoryDeadline(t *testing.T) {
	resetImageBudgetCacheForTest()

	prot0 := toDataURL("image/png", makeTexturedOpaquePNG(1254, 1254, 401, png.DefaultCompression))
	prot1 := toDataURL("image/png", makeTexturedOpaquePNG(1254, 1254, 402, png.DefaultCompression))
	body := []byte(fmt.Sprintf(`{"model":"gemini-4-neon","messages":[{"role":"user","content":[{"type":"text","text":%q},{"type":"image_url","image_url":{"url":%q}},{"type":"image_url","image_url":{"url":%q}}]}]}`,
		strings.Repeat("x", 2_800_000), prot0, prot1))
	if len(body) <= copilotChatHardCap {
		t.Fatalf("fixture should exceed 5 MiB hardCap, got %d", len(body))
	}

	out, dropped, _, _, ok := fitImageBudgetWithProvenance(provider.Chat, body, budgetFitOptions{
		hardCap:         copilotChatHardCap,
		triggerCap:      copilotChatHardCap,
		softTarget:      copilotChatSoftCap,
		protTarget:      copilotChatHardCap,
		dropTrigger:     copilotChatHardCap,
		historyDeadline: time.Nanosecond,
	})
	if !ok || dropped != 0 || len(out) > copilotChatHardCap {
		t.Fatalf("protected rescue failed after expired history deadline: ok=%v dropped=%d len=%d", ok, dropped, len(out))
	}
}

func TestForkImageBudgetUncompressedAlphaPNGAtFloorFitsLosslessly(t *testing.T) {
	resetImageBudgetCacheForTest()
	// Metadata-free 720x720 NoCompression RGBA PNG (~2.08 MB raw, ~2.77 MB b64) at the 720px resize floor:
	// Tier 1 chunk strip saves 0, Tiers 3-4 cannot resize <= 720px, Tier 2 lossless PNG re-encode must shrink it.
	im := image.NewNRGBA(image.Rect(0, 0, 720, 720))
	for y := range 720 {
		for x := range 720 {
			a := uint8(255)
			if (x+y)%4 == 0 {
				a = 180
			}
			im.SetNRGBA(x, y, color.NRGBA{R: uint8(x / 3), G: uint8(y / 3), B: 120, A: a})
		}
	}
	var rawBuf bytes.Buffer
	if err := (&png.Encoder{CompressionLevel: png.NoCompression}).Encode(&rawBuf, im); err != nil {
		t.Fatal(err)
	}
	rawPNG := rawBuf.Bytes()
	alphaURL := toDataURL("image/png", rawPNG)
	body := []byte(fmt.Sprintf(`{"model":"gemini-4-neon","messages":[{"role":"user","content":[{"type":"text","text":%q},{"type":"image_url","image_url":{"url":%q}}]}]}`,
		strings.Repeat("t", 2_700_000), alphaURL))
	if len(body) <= copilotChatHardCap {
		t.Fatalf("fixture should exceed 5 MiB hardCap, got %d", len(body))
	}

	out, dropped, _, _, ok := fitImageBudgetWithProvenance(provider.Chat, body, budgetFitOptions{
		hardCap:     copilotChatHardCap,
		triggerCap:  copilotChatHardCap,
		softTarget:  copilotChatSoftCap,
		protTarget:  copilotChatHardCap,
		dropTrigger: copilotChatHardCap,
	})
	if !ok || dropped != 0 || len(out) > copilotChatHardCap {
		t.Fatalf("uncompressed 720x720 alpha PNG failed to fit: ok=%v dropped=%d len=%d", ok, dropped, len(out))
	}
	urls := extractChatDataURLs(t, out)
	if len(urls) != 1 || !strings.HasPrefix(urls[0], "data:image/png;base64,") {
		t.Fatalf("expected lossless PNG output with alpha preserved, got %.40s", urls)
	}
	_, b64, _ := parseSupportedDataURL(urls[0])
	decRaw, err := base64.StdEncoding.DecodeString(b64)
	if err != nil {
		t.Fatal(err)
	}
	decImg, err := png.Decode(bytes.NewReader(decRaw))
	if err != nil {
		t.Fatal(err)
	}
	if isOpaqueImage(decImg) {
		t.Fatal("expected alpha transparency to be preserved")
	}
}

func TestForkImageBudgetOpaqueCheckerboardAtFloorFitsLosslessly(t *testing.T) {
	resetImageBudgetCacheForTest()
	// Metadata-free 720x720 NoCompression 2-color checkerboard: lossless PNG is ~5 KB, while JPEG Q75 is ~216 KB.
	// Pad text so available image budget (~60 KB) lies strictly between lossless PNG and JPEG Q75.
	im := image.NewRGBA(image.Rect(0, 0, 720, 720))
	for y := range 720 {
		for x := range 720 {
			c := color.RGBA{255, 255, 255, 255}
			if (x/2+y/2)%2 == 0 {
				c = color.RGBA{0, 0, 0, 255}
			}
			im.SetRGBA(x, y, c)
		}
	}
	var rawBuf bytes.Buffer
	if err := (&png.Encoder{CompressionLevel: png.NoCompression}).Encode(&rawBuf, im); err != nil {
		t.Fatal(err)
	}
	checkerURL := toDataURL("image/png", rawBuf.Bytes())
	padLen := copilotChatHardCap - 60_000
	body := []byte(fmt.Sprintf(`{"model":"gemini-4-neon","messages":[{"role":"user","content":[{"type":"text","text":%q},{"type":"image_url","image_url":{"url":%q}}]}]}`,
		strings.Repeat("c", padLen), checkerURL))
	if len(body) <= copilotChatHardCap {
		t.Fatalf("fixture should exceed 5 MiB hardCap, got %d", len(body))
	}

	out, dropped, _, _, ok := fitImageBudgetWithProvenance(provider.Chat, body, budgetFitOptions{
		hardCap:     copilotChatHardCap,
		triggerCap:  copilotChatHardCap,
		softTarget:  copilotChatSoftCap,
		protTarget:  copilotChatHardCap,
		dropTrigger: copilotChatHardCap,
	})
	if !ok || dropped != 0 || len(out) > copilotChatHardCap {
		t.Fatalf("opaque checkerboard PNG at 720px floor failed to fit losslessly: ok=%v dropped=%d len=%d", ok, dropped, len(out))
	}
	urls := extractChatDataURLs(t, out)
	if len(urls) != 1 || !strings.HasPrefix(urls[0], "data:image/png;base64,") {
		t.Fatalf("expected lossless PNG output for checkerboard, got %.40s", urls)
	}
}

func TestForkImageBudgetProtectedOnlyStopsAtHardCapNotSoftTarget(t *testing.T) {
	resetImageBudgetCacheForTest()
	// Two ~1.5 MB b64 protected PNGs + ~2.4 MB text = ~5.4 MB (> 5 MiB hardCap), no history images.
	// Converting just the first PNG to JPEG drops total to ~4.1-4.3 MB (<= 5 MiB hardCap, > 4 MiB softTarget).
	// Because no history was dropped, Tier 2 must stop at protCap (5 MiB) and keep the 2nd PNG lossless!
	prot0 := toDataURL("image/png", makeTexturedOpaquePNG(1254, 1254, 701, png.DefaultCompression))
	prot1 := toDataURL("image/png", makeTexturedOpaquePNG(1254, 1254, 702, png.DefaultCompression))
	padLen := copilotChatHardCap + 200_000 - len(prot0) - len(prot1)
	body := []byte(fmt.Sprintf(`{"model":"gemini-4-neon","messages":[{"role":"user","content":[{"type":"text","text":%q},{"type":"image_url","image_url":{"url":%q}},{"type":"image_url","image_url":{"url":%q}}]}]}`,
		strings.Repeat("p", padLen), prot0, prot1))

	out, dropped, _, _, ok := fitImageBudgetWithProvenance(provider.Chat, body, budgetFitOptions{
		hardCap:     copilotChatHardCap,
		triggerCap:  copilotChatHardCap,
		softTarget:  copilotChatSoftCap,
		protTarget:  copilotChatHardCap,
		dropTrigger: copilotChatHardCap,
	})
	if !ok || dropped != 0 || len(out) > copilotChatHardCap {
		t.Fatalf("protected-only fit failed: ok=%v dropped=%d len=%d", ok, dropped, len(out))
	}
	urls := extractChatDataURLs(t, out)
	if len(urls) != 2 {
		t.Fatalf("expected 2 images, got %d", len(urls))
	}
	if !strings.HasPrefix(urls[0], "data:image/jpeg;base64,") {
		t.Fatalf("expected first protected PNG converted to JPEG, got %.40s", urls[0])
	}
	if urls[1] != prot1 {
		t.Fatalf("expected second protected PNG to remain byte-identical lossless PNG when hardCap is already met")
	}
}

func TestForkImageBudgetColdStickyReplayRespectsHistoryDeadline(t *testing.T) {
	resetImageBudgetCacheForTest()
	histRaw := makeTexturedOpaquePNG(900, 900, 801, png.DefaultCompression)
	histURL := toDataURL("image/png", histRaw)
	protURL := toDataURL("image/png", makeTexturedOpaquePNG(1254, 1254, 802, png.DefaultCompression))
	body := []byte(fmt.Sprintf(`{"model":"gemini-4-neon","messages":[`+
		`{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]},`+
		`{"role":"user","content":[{"type":"text","text":%q},{"type":"image_url","image_url":{"url":%q}}]}]}`,
		histURL, strings.Repeat("s", 100_000), protURL))

	stickyAllT2 := func(_ int, _ [sha256.Size]byte) int { return 2 }

	// 1. Cold cache + expired historyDeadline -> Step 0 skips cold re-encode so history stays original PNG.
	outCold, _, _, _, okCold := fitImageBudgetWithProvenance(provider.Chat, body, budgetFitOptions{
		hardCap:         copilotChatHardCap,
		triggerCap:      copilotChatHardCap,
		softTarget:      copilotChatSoftCap,
		stickyTier:      stickyAllT2,
		historyDeadline: time.Nanosecond,
	})
	if !okCold {
		t.Fatal("cold sticky test failed")
	}
	if urls := extractChatDataURLs(t, outCold); urls[0] != histURL {
		t.Fatalf("expected cold sticky miss skipped after historyDeadline, got %.40s", urls[0])
	}

	// 2. Warm the cache for histRaw at Tier 2, then re-run with expired historyDeadline -> warm cache hit MUST apply!
	_, _, _, _, okWarmSeed := fitImageBudgetWithProvenance(provider.Chat, body, budgetFitOptions{
		hardCap:         copilotChatHardCap,
		triggerCap:      copilotChatHardCap,
		softTarget:      copilotChatSoftCap,
		stickyTier:      stickyAllT2,
		historyDeadline: 10 * time.Second,
	})
	if !okWarmSeed {
		t.Fatal("warm seed failed")
	}
	outWarm, _, _, _, okWarm := fitImageBudgetWithProvenance(provider.Chat, body, budgetFitOptions{
		hardCap:         copilotChatHardCap,
		triggerCap:      copilotChatHardCap,
		softTarget:      copilotChatSoftCap,
		stickyTier:      stickyAllT2,
		historyDeadline: time.Nanosecond,
	})
	if !okWarm {
		t.Fatal("warm sticky replay failed")
	}
	if urls := extractChatDataURLs(t, outWarm); !strings.HasPrefix(urls[0], "data:image/jpeg;base64,") {
		t.Fatalf("expected warm sticky cache hit to apply even after historyDeadline, got %.40s", urls[0])
	}
}

func TestForkImageBudgetOnFailReportsDiagnosticReason(t *testing.T) {
	resetImageBudgetCacheForTest()
	// Text alone exceeds 5 MiB -> impossible to fit even with no droppable images; onFail must fire with reason.
	prot := toDataURL("image/png", makeTexturedOpaquePNG(200, 200, 501, png.DefaultCompression))
	body := []byte(fmt.Sprintf(`{"model":"gemini-4-neon","messages":[{"role":"user","content":[{"type":"text","text":%q},{"type":"image_url","image_url":{"url":%q}}]}]}`,
		strings.Repeat("z", copilotChatHardCap+100_000), prot))

	var gotReason string
	var gotTotal, gotProt int
	_, _, _, _, ok := fitImageBudgetWithProvenance(provider.Chat, body, budgetFitOptions{
		hardCap:     copilotChatHardCap,
		triggerCap:  copilotChatHardCap,
		softTarget:  copilotChatSoftCap,
		protTarget:  copilotChatHardCap,
		dropTrigger: copilotChatHardCap,
		onFail: func(reason string, totalImgs, protImgs int, _ time.Duration) {
			gotReason, gotTotal, gotProt = reason, totalImgs, protImgs
		},
	})
	if ok {
		t.Fatal("expected ok=false when text alone exceeds hardCap")
	}
	if gotReason == "" || gotTotal != 1 || gotProt != 1 {
		t.Fatalf("unexpected onFail args: reason=%q total=%d prot=%d", gotReason, gotTotal, gotProt)
	}

	// Text-only request with zero images exceeding hardCap must also fire onFail("no_images_over_cap").
	textOnly := []byte(fmt.Sprintf(`{"model":"gemini-4-neon","messages":[{"role":"user","content":%q}]}`,
		strings.Repeat("q", copilotChatHardCap+100_000)))
	gotReason, gotTotal, gotProt = "", -1, -1
	_, _, _, _, ok2 := fitImageBudgetWithProvenance(provider.Chat, textOnly, budgetFitOptions{
		hardCap:    copilotChatHardCap,
		triggerCap: copilotChatHardCap,
		onFail: func(reason string, totalImgs, protImgs int, _ time.Duration) {
			gotReason, gotTotal, gotProt = reason, totalImgs, protImgs
		},
	})
	if ok2 || gotReason != "no_images_over_cap" || gotTotal != 0 || gotProt != 0 {
		t.Fatalf("unexpected text-only onFail: ok=%v reason=%q total=%d prot=%d", ok2, gotReason, gotTotal, gotProt)
	}
}

func makeTestGIF(t *testing.T, w, h, frames int) []byte {
	t.Helper()
	pal := color.Palette{
		color.RGBA{R: 20, G: 40, B: 200, A: 255},
		color.RGBA{R: 220, G: 210, B: 50, A: 255},
		color.RGBA{R: 40, G: 180, B: 90, A: 255},
	}
	anim := &gif.GIF{}
	for f := range frames {
		im := image.NewPaletted(image.Rect(0, 0, w, h), pal)
		for y := range h {
			for x := range w {
				im.SetColorIndex(x, y, uint8((x+y+f)%len(pal)))
			}
		}
		anim.Image = append(anim.Image, im)
		anim.Delay = append(anim.Delay, 10)
	}
	var b bytes.Buffer
	if err := gif.EncodeAll(&b, anim); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

func TestForkCopilotGeminiGIFTranscodedToPNG(t *testing.T) {
	resetImageBudgetCacheForTest()
	staticGIF := makeTestGIF(t, 32, 32, 1)
	animGIF := makeTestGIF(t, 40, 24, 3)
	staticURL := toDataURL("image/gif", staticGIF)
	animURL := toDataURL("image/GIF", animGIF)

	// 1. Small (< 5 MiB) static + animated GIF on copilot/gemini-4-neon Chat -> transcoded to frame-0 PNG
	//    and cached byte-identically across repeated turns; text containing "image/gif" stays untouched.
	mock := setupBudgetCopilot(t, copilotChatHardCap, nil)
	s := New()
	smallReq := []byte(fmt.Sprintf(`{"model":"copilot/gemini-4-neon","messages":[{"role":"user","content":[`+
		`{"type":"text","text":"literal image/gif mention"},`+
		`{"type":"image_url","image_url":{"url":%q}},`+
		`{"type":"image_url","image_url":{"url":%q}}]}]}`,
		staticURL, animURL))
	for turn := range 2 {
		rec := httptest.NewRecorder()
		req := httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(smallReq))
		req.Header.Set("Content-Type", "application/json")
		s.Handler().ServeHTTP(rec, req)
		if rec.Code != 200 {
			t.Fatalf("turn %d failed: %d %s", turn, rec.Code, rec.Body.String())
		}
	}
	calls := mock.asked()
	if len(calls) != 2 {
		t.Fatalf("expected 2 upstream calls, got %d", len(calls))
	}
	if !bytes.Equal(calls[0], calls[1]) {
		t.Fatalf("expected cached GIF->PNG transcode to produce byte-identical wire bodies across turns")
	}
	if !strings.Contains(string(calls[0]), "literal image/gif mention") {
		t.Fatalf("text field was unexpectedly altered")
	}
	urls := extractChatDataURLs(t, calls[0])
	if len(urls) != 2 {
		t.Fatalf("expected 2 images, got %d", len(urls))
	}
	for i, u := range urls {
		if !strings.HasPrefix(u, "data:image/png;base64,") {
			t.Fatalf("image %d expected transcoded PNG, got %.40s", i, u)
		}
		_, b64, _ := parseSupportedDataURL(u)
		rawPNG, err := base64.StdEncoding.DecodeString(b64)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := png.Decode(bytes.NewReader(rawPNG)); err != nil {
			t.Fatalf("image %d invalid PNG: %v", i, err)
		}
	}

	// 2. Non-Gemini Copilot Chat model (gpt-4.1) supports GIF natively -> must leave GIF untouched.
	gptReq := []byte(fmt.Sprintf(`{"model":"copilot/gpt-4.1","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]}]}`, staticURL))
	recGPT := httptest.NewRecorder()
	reqGPT := httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(gptReq))
	reqGPT.Header.Set("Content-Type", "application/json")
	s.Handler().ServeHTTP(recGPT, reqGPT)
	if recGPT.Code != 200 {
		t.Fatalf("gpt-4.1 GIF request failed: %d %s", recGPT.Code, recGPT.Body.String())
	}
	gptCalls := mock.asked()
	gptURLs := extractChatDataURLs(t, gptCalls[len(gptCalls)-1])
	if len(gptURLs) != 1 || gptURLs[0] != staticURL {
		t.Fatalf("expected gpt-4.1 GIF preserved untouched, got %.40s", gptURLs)
	}

	// 3. Oversized (> 5 MiB) Copilot Gemini request carrying a large GIF: transcodes GIF -> PNG first,
	//    then fits under 5 MiB through the normal image-budget ladder instead of dropping/failing.
	pal256 := make(color.Palette, 256)
	for i := range 256 {
		pal256[i] = color.RGBA{R: uint8(i), G: uint8((i * 3) & 255), B: uint8((i * 7) & 255), A: 255}
	}
	animBig := &gif.GIF{}
	for f := range 2 {
		im := image.NewPaletted(image.Rect(0, 0, 1100, 1100), pal256)
		for y := range 1100 {
			fy := float64(y) / 1100.0
			for x := range 1100 {
				fx := float64(x) / 1100.0
				v := 128 + 120*math.Sin(fx*29.0+fy*19.0+float64(f))
				im.SetColorIndex(x, y, uint8(int(v)&255))
			}
		}
		animBig.Image = append(animBig.Image, im)
		animBig.Delay = append(animBig.Delay, 10)
	}
	var bigGIFBuf bytes.Buffer
	if err := gif.EncodeAll(&bigGIFBuf, animBig); err != nil {
		t.Fatal(err)
	}
	bigGIFURL := toDataURL("image/gif", bigGIFBuf.Bytes())
	if len(bigGIFURL) < 400_000 {
		t.Fatalf("expected large GIF fixture >= 400 KB b64, got %d", len(bigGIFURL))
	}
	// Keep text strictly under 5 MiB (text + ~100 KB JPEG fits easily, while text + GIF exceeds 5 MiB).
	padLen := copilotChatHardCap - 350_000
	bigReq := []byte(fmt.Sprintf(`{"model":"copilot/gemini-4-neon","messages":[{"role":"user","content":[{"type":"text","text":%q},{"type":"image_url","image_url":{"url":%q}}]}]}`,
		strings.Repeat("g", padLen), bigGIFURL))
	if len(bigReq) <= copilotChatHardCap {
		t.Fatalf("expected oversized GIF fixture > 5 MiB, got %d", len(bigReq))
	}
	recBig := httptest.NewRecorder()
	reqBig := httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(bigReq))
	reqBig.Header.Set("Content-Type", "application/json")
	s.Handler().ServeHTTP(recBig, reqBig)
	if recBig.Code != 200 {
		t.Fatalf("oversized GIF on gemini-4-neon failed: %d %s", recBig.Code, recBig.Body.String())
	}
	bigCalls := mock.asked()
	lastWire := bigCalls[len(bigCalls)-1]
	if len(lastWire) > copilotChatHardCap {
		t.Fatalf("oversized GIF wire exceeded 5 MiB: %d", len(lastWire))
	}
	bigURLs := extractChatDataURLs(t, lastWire)
	if len(bigURLs) != 1 || strings.HasPrefix(strings.ToLower(bigURLs[0]), "data:image/gif") {
		t.Fatalf("expected oversized GIF converted & fitted, got %.40s", bigURLs)
	}

	// 4. Corrupt GIF stays untouched safely without panicking.
	corruptBody := []byte(`{"model":"gemini-4-neon","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/gif;base64,R0lGODlhBAD!!"}}]}]}`)
	if got := transcodeChatGIFsToPNG(context.Background(), corruptBody); !bytes.Equal(got, corruptBody) {
		t.Fatalf("corrupt GIF unexpectedly modified")
	}

	// 5. Partial-canvas offset frame 0 (100x100 logical screen, 10x10 frame at (70,70)) must be
	//    composited onto a 100x100 transparent PNG preserving placement and pixel color.
	palOff := color.Palette{color.RGBA{R: 0, G: 0, B: 0, A: 0}, color.RGBA{R: 210, G: 50, B: 30, A: 255}}
	sub := image.NewPaletted(image.Rect(70, 70, 80, 80), palOff)
	for y := 70; y < 80; y++ {
		for x := 70; x < 80; x++ {
			sub.SetColorIndex(x, y, 1)
		}
	}
	var offBuf bytes.Buffer
	if err := gif.EncodeAll(&offBuf, &gif.GIF{
		Image:           []*image.Paletted{sub},
		Delay:           []int{10},
		Config:          image.Config{Width: 100, Height: 100, ColorModel: palOff},
		BackgroundIndex: 0,
	}); err != nil {
		t.Fatal(err)
	}
	offURL := toDataURL("image/gif", offBuf.Bytes())
	// Also test JSON-escaped slash ("data:image\/gif;base64,...") in raw wire JSON.
	escapedURL := strings.Replace(offURL, "image/gif", `image\/gif`, 1)
	offBody := []byte(`{"model":"gemini-4-neon","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"` + escapedURL + `"}}]}]}`)
	offOut := transcodeChatGIFsToPNG(context.Background(), offBody)
	offURLs := extractChatDataURLs(t, offOut)
	if len(offURLs) != 1 || !strings.HasPrefix(offURLs[0], "data:image/png;base64,") {
		t.Fatalf("escaped/offset GIF not transcoded to PNG: %.40s", offURLs)
	}
	_, offB64, _ := parseSupportedDataURL(offURLs[0])
	offPNGRaw, err := base64.StdEncoding.DecodeString(offB64)
	if err != nil {
		t.Fatal(err)
	}
	offImg, err := png.Decode(bytes.NewReader(offPNGRaw))
	if err != nil {
		t.Fatal(err)
	}
	if offImg.Bounds() != image.Rect(0, 0, 100, 100) {
		t.Fatalf("offset GIF canvas lost: got bounds %v, want (0,0)-(100,100)", offImg.Bounds())
	}
	_, _, _, a0 := offImg.At(0, 0).RGBA()
	if a0 != 0 {
		t.Fatalf("expected transparent background outside offset frame at (0,0), got alpha=%d", a0)
	}
	r75, g75, b75, a75 := offImg.At(75, 75).RGBA()
	if r75>>8 != 210 || g75>>8 != 50 || b75>>8 != 30 || a75>>8 != 255 {
		t.Fatalf("expected frame-0 pixel (210,50,30,255) at (75,75), got (%d,%d,%d,%d)", r75>>8, g75>>8, b75>>8, a75>>8)
	}

	// 6. Canceled context stops transcoding without modifying body.
	resetImageBudgetCacheForTest()
	canceledCtx, cancel := context.WithCancel(context.Background())
	cancel()
	uncachedBody := []byte(fmt.Sprintf(`{"model":"gemini-4-neon","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]}]}`, staticURL))
	if got := transcodeChatGIFsToPNG(canceledCtx, uncachedBody); !bytes.Equal(got, uncachedBody) {
		t.Fatalf("expected canceled context to skip GIF transcoding")
	}

	// 7. Cumulative canvas admission budget bounds many distinct large-canvas GIFs (2000x2000 = 16 MiB RGBA each;
	//    96 MiB cap allows 6 on both cold and warm runs, preserving identical output across turns).
	resetImageBudgetCacheForTest()
	var parts []string
	for i := range 8 {
		im := image.NewPaletted(image.Rect(0, 0, 2000, 2000), color.Palette{
			color.RGBA{R: uint8(i + 1), G: 20, B: 30, A: 255},
			color.RGBA{R: 200, G: uint8(i + 10), B: 40, A: 255},
		})
		im.SetColorIndex(i, i, 1)
		var gb bytes.Buffer
		if err := gif.Encode(&gb, im, nil); err != nil {
			t.Fatal(err)
		}
		parts = append(parts, fmt.Sprintf(`{"type":"image_url","image_url":{"url":%q}}`, toDataURL("image/gif", gb.Bytes())))
	}
	manyBody := []byte(`{"model":"gemini-4-neon","messages":[{"role":"user","content":[` + strings.Join(parts, ",") + `]}]}`)
	fixedClock := func() time.Time { return time.Date(2026, 12, 2, 12, 0, 0, 0, time.UTC) }
	manyCold := transcodeChatGIFsToPNGAt(context.Background(), manyBody, fixedClock)
	manyWarm := transcodeChatGIFsToPNGAt(context.Background(), manyBody, fixedClock)
	if !bytes.Equal(manyCold, manyWarm) {
		t.Fatalf("expected cold and warm GIF admission to produce byte-identical output")
	}
	for label, out := range map[string][]byte{"cold": manyCold, "warm": manyWarm} {
		manyURLs := extractChatDataURLs(t, out)
		pngCount, gifCount := 0, 0
		for _, u := range manyURLs {
			if strings.HasPrefix(u, "data:image/png;base64,") {
				pngCount++
			} else if strings.HasPrefix(u, "data:image/gif;base64,") {
				gifCount++
			}
		}
		if pngCount != 6 || gifCount != 2 {
			t.Fatalf("%s: expected cumulative 96 MiB canvas cap to transcode 6 of 8 2000x2000 GIFs, got png=%d gif=%d", label, pngCount, gifCount)
		}
	}

	// 8. Copilot Auto unresolved ("auto") normalizes GIF safely, while non-Copilot provider skips it.
	resetImageBudgetCacheForTest()
	autoBody := []byte(fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]}]}`, provider.CopilotAuto, staticURL))
	copProv := provider.Provider{Account: &provider.Account{Agent: "copilot"}}
	if got := normalizeChatMedia(context.Background(), copProv, provider.Chat, "/chat/completions", autoBody); bytes.Equal(got, autoBody) {
		t.Fatalf("expected copilot_auto to normalize GIF to PNG")
	}
	otherProv := provider.Provider{Name: "custom"}
	otherBody := []byte(fmt.Sprintf(`{"model":"gemini-4-neon","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]}]}`, staticURL))
	if got := normalizeChatMedia(context.Background(), otherProv, provider.Chat, "/chat/completions", otherBody); !bytes.Equal(got, otherBody) {
		t.Fatalf("expected non-Copilot Chat provider to skip Copilot GIF normalization")
	}
}

func TestForkCopilotAutoRepickToGeminiTranscodesGIF(t *testing.T) {
	resetImageBudgetCacheForTest()
	gifURL := toDataURL("image/gif", makeTestGIF(t, 24, 24, 2))
	const modelsJSON = `{"data":[
		{"id":"gpt-4.1","name":"GPT-4.1","model_picker_enabled":true,"is_chat_default":true,"policy":{"state":"enabled"},"supported_endpoints":["/chat/completions"],"capabilities":{"type":"chat"}},
		{"id":"gemini-4-neon","name":"Gemini 4 Neon","model_picker_enabled":true,"policy":{"state":"enabled"},"supported_endpoints":["/chat/completions"],"capabilities":{"type":"chat"}}
	]}`

	type wireCall struct {
		model string
		urls  []string
	}
	var mu sync.Mutex
	var calls []wireCall
	sessionCalls := 0
	copilotFake(t, "gho_autorepickgif", func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		defer mu.Unlock()
		switch r.URL.Path {
		case "/models":
			io.WriteString(w, modelsJSON)
		case "/auto":
			w.WriteHeader(404)
		case "/models/session":
			sessionCalls++
			pick := "gpt-4.1"
			if sessionCalls > 1 {
				pick = "gemini-4-neon"
			}
			io.WriteString(w, fmt.Sprintf(`{"session_token":"auto-tok-%d","selected_model":%q,"available_models":["gpt-4.1","gemini-4-neon"],"expires_at":%d}`,
				sessionCalls, pick, time.Now().Add(time.Hour).Unix()))
		case "/chat/completions":
			m := modelOf(b)
			var urls []string
			gjson.GetBytes(b, "messages").ForEach(func(_, msg gjson.Result) bool {
				msg.Get("content").ForEach(func(_, p gjson.Result) bool {
					if p.Get("type").String() == "image_url" {
						urls = append(urls, p.Get("image_url.url").String())
					}
					return true
				})
				return true
			})
			calls = append(calls, wireCall{model: m, urls: urls})
			if m == "gpt-4.1" {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusBadRequest)
				io.WriteString(w, copilotNotSupported)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, `{"id":"c1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`)
		default:
			w.WriteHeader(404)
		}
	})

	s := New()
	reqBody := []byte(fmt.Sprintf(`{"model":"copilot/auto","messages":[{"role":"user","content":[{"type":"text","text":"look"},{"type":"image_url","image_url":{"url":%q}}]}]}`, gifURL))
	rec := httptest.NewRecorder()
	req := httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(reqBody))
	req.Header.Set("Content-Type", "application/json")
	s.Handler().ServeHTTP(rec, req)
	if rec.Code != 200 {
		t.Fatalf("Auto repick to Gemini with GIF failed: %d %s", rec.Code, rec.Body.String())
	}
	mu.Lock()
	defer mu.Unlock()
	if len(calls) != 2 {
		t.Fatalf("expected 2 Chat attempts (gpt-4.1 then gemini-4-neon), got %d: %+v", len(calls), calls)
	}
	if calls[0].model != "gpt-4.1" || len(calls[0].urls) != 1 || !strings.HasPrefix(calls[0].urls[0], "data:image/gif;base64,") {
		t.Fatalf("attempt 1 expected gpt-4.1 with native GIF, got model=%q urls=%.40v", calls[0].model, calls[0].urls)
	}
	if calls[1].model != "gemini-4-neon" || len(calls[1].urls) != 1 || !strings.HasPrefix(calls[1].urls[0], "data:image/png;base64,") {
		t.Fatalf("attempt 2 expected gemini-4-neon with transcoded PNG, got model=%q urls=%.40v", calls[1].model, calls[1].urls)
	}
}

func TestForkCopilotAutoRepickGeminiToGPTPreservesNativeGIF(t *testing.T) {
	resetImageBudgetCacheForTest()
	gifURL := toDataURL("image/gif", makeTestGIF(t, 24, 24, 2))
	const modelsJSON = `{"data":[
		{"id":"gemini-4-neon","name":"Gemini 4 Neon","model_picker_enabled":true,"policy":{"state":"enabled"},"supported_endpoints":["/chat/completions"],"capabilities":{"type":"chat"}},
		{"id":"gpt-4.1","name":"GPT-4.1","model_picker_enabled":true,"is_chat_default":true,"policy":{"state":"enabled"},"supported_endpoints":["/chat/completions"],"capabilities":{"type":"chat"}}
	]}`

	type wireCall struct {
		model string
		urls  []string
	}
	var mu sync.Mutex
	var calls []wireCall
	sessionCalls := 0
	copilotFake(t, "gho_autorepickgpt", func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		defer mu.Unlock()
		switch r.URL.Path {
		case "/models":
			io.WriteString(w, modelsJSON)
		case "/auto":
			w.WriteHeader(404)
		case "/models/session":
			sessionCalls++
			pick := "gemini-4-neon"
			if sessionCalls > 1 {
				pick = "gpt-4.1"
			}
			io.WriteString(w, fmt.Sprintf(`{"session_token":"auto-rev-%d","selected_model":%q,"available_models":["gemini-4-neon","gpt-4.1"],"expires_at":%d}`,
				sessionCalls, pick, time.Now().Add(time.Hour).Unix()))
		case "/chat/completions":
			m := modelOf(b)
			var urls []string
			gjson.GetBytes(b, "messages").ForEach(func(_, msg gjson.Result) bool {
				msg.Get("content").ForEach(func(_, p gjson.Result) bool {
					if p.Get("type").String() == "image_url" {
						urls = append(urls, p.Get("image_url.url").String())
					}
					return true
				})
				return true
			})
			calls = append(calls, wireCall{model: m, urls: urls})
			if m == "gemini-4-neon" {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusBadRequest)
				io.WriteString(w, copilotNotSupported)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, `{"id":"c2","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`)
		default:
			w.WriteHeader(404)
		}
	})

	s := New()
	reqBody := []byte(fmt.Sprintf(`{"model":"copilot/auto","messages":[{"role":"user","content":[{"type":"text","text":"look"},{"type":"image_url","image_url":{"url":%q}}]}]}`, gifURL))
	rec := httptest.NewRecorder()
	req := httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(reqBody))
	req.Header.Set("Content-Type", "application/json")
	s.Handler().ServeHTTP(rec, req)
	if rec.Code != 200 {
		t.Fatalf("Auto repick Gemini->GPT with GIF failed: %d %s", rec.Code, rec.Body.String())
	}
	mu.Lock()
	defer mu.Unlock()
	if len(calls) != 2 {
		t.Fatalf("expected 2 Chat attempts (gemini-4-neon then gpt-4.1), got %d: %+v", len(calls), calls)
	}
	if calls[0].model != "gemini-4-neon" || len(calls[0].urls) != 1 || !strings.HasPrefix(calls[0].urls[0], "data:image/png;base64,") {
		t.Fatalf("attempt 1 expected gemini-4-neon with transcoded PNG, got model=%q urls=%.40v", calls[0].model, calls[0].urls)
	}
	if calls[1].model != "gpt-4.1" || len(calls[1].urls) != 1 || calls[1].urls[0] != gifURL {
		t.Fatalf("attempt 2 expected gpt-4.1 with original untouched GIF, got model=%q urls=%.40v", calls[1].model, calls[1].urls)
	}
}

func TestForkCopilotAutoStaleSessionSigningRestartAndCrossAPI(t *testing.T) {
	gifURL := toDataURL("image/gif", makeTestGIF(t, 24, 24, 2))

	t.Run("same_api_stale_repick_restarts_from_raw_body", func(t *testing.T) {
		resetImageBudgetCacheForTest()
		const modelsJSON = `{"data":[
			{"id":"gemini-4-neon","name":"Gemini 4 Neon","model_picker_enabled":true,"policy":{"state":"enabled"},"supported_endpoints":["/chat/completions"],"capabilities":{"type":"chat"}},
			{"id":"gpt-4.1","name":"GPT-4.1","model_picker_enabled":true,"is_chat_default":true,"policy":{"state":"enabled"},"supported_endpoints":["/chat/completions"],"capabilities":{"type":"chat"}}
		]}`
		type wireCall struct {
			model string
			urls  []string
		}
		var mu sync.Mutex
		var calls []wireCall
		sessionCalls := 0
		copilotFake(t, "gho_stalesignsame", func(w http.ResponseWriter, r *http.Request) {
			b, _ := io.ReadAll(r.Body)
			mu.Lock()
			defer mu.Unlock()
			switch r.URL.Path {
			case "/models":
				io.WriteString(w, modelsJSON)
			case "/auto":
				w.WriteHeader(404)
			case "/models/session":
				sessionCalls++
				pick := "gemini-4-neon"
				if sessionCalls > 1 {
					pick = "gpt-4.1"
				}
				io.WriteString(w, fmt.Sprintf(`{"session_token":"stale-same-%d","selected_model":%q,"available_models":["gemini-4-neon","gpt-4.1"],"expires_at":%d}`,
					sessionCalls, pick, time.Now().Add(time.Hour).Unix()))
			case "/chat/completions":
				var urls []string
				gjson.GetBytes(b, "messages").ForEach(func(_, msg gjson.Result) bool {
					msg.Get("content").ForEach(func(_, p gjson.Result) bool {
						if p.Get("type").String() == "image_url" {
							urls = append(urls, p.Get("image_url.url").String())
						}
						return true
					})
					return true
				})
				calls = append(calls, wireCall{model: modelOf(b), urls: urls})
				w.Header().Set("Content-Type", "application/json")
				io.WriteString(w, `{"id":"c-stale","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`)
			default:
				w.WriteHeader(404)
			}
		})

		s := New()
		var cop provider.Provider
		for _, p := range provider.All() {
			if p.Account != nil && p.Account.Agent == "copilot" {
				cop = p
				break
			}
		}
		ctx, firstModel, err := cop.ResolveAuto(context.Background(), provider.CopilotAuto)
		if err != nil || firstModel != "gemini-4-neon" {
			t.Fatalf("ResolveAuto got model=%q err=%v", firstModel, err)
		}
		rawBody := []byte(fmt.Sprintf(`{"model":"gemini-4-neon","messages":[{"role":"user","content":[{"type":"text","text":"look"},{"type":"image_url","image_url":{"url":%q}}]}]}`, gifURL))
		// Simulate concurrent invalidation of gemini-4-neon AFTER ResolveAuto and BEFORE p.Sign.
		if !cop.Retry(ctx, rawBody, http.StatusBadRequest, []byte(copilotNotSupported)) {
			t.Fatal("expected Retry to mark gemini-4-neon refused and invalidate Auto session")
		}

		res, err := s.forwardOnce(ctx, cop, provider.Chat, "/chat/completions", rawBody, http.Header{})
		if err != nil || res.StatusCode != 200 {
			t.Fatalf("stale-session restart failed: err=%v res=%v", err, res)
		}
		res.Body.Close()
		mu.Lock()
		defer mu.Unlock()
		if len(calls) != 1 {
			t.Fatalf("expected exactly 1 upstream Chat call after signing-time restart, got %d: %+v", len(calls), calls)
		}
		if calls[0].model != "gpt-4.1" || len(calls[0].urls) != 1 || calls[0].urls[0] != gifURL {
			t.Fatalf("expected gpt-4.1 to receive original untouched GIF from rawBody, got model=%q urls=%.40v", calls[0].model, calls[0].urls)
		}
	})

	t.Run("cross_api_stale_repick_aborts_before_sending_wrong_endpoint", func(t *testing.T) {
		resetImageBudgetCacheForTest()
		const modelsJSON = `{"data":[
			{"id":"gemini-4-neon","name":"Gemini 4 Neon","model_picker_enabled":true,"policy":{"state":"enabled"},"supported_endpoints":["/chat/completions"],"capabilities":{"type":"chat"}},
			{"id":"gpt-5.3-codex","name":"GPT-5.3-Codex","model_picker_enabled":true,"policy":{"state":"enabled"},"supported_endpoints":["/responses"],"capabilities":{"type":"chat"}}
		]}`
		var mu sync.Mutex
		chatHits := 0
		sessionCalls := 0
		copilotFake(t, "gho_stalesigncross", func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			defer mu.Unlock()
			switch r.URL.Path {
			case "/models":
				io.WriteString(w, modelsJSON)
			case "/auto":
				w.WriteHeader(404)
			case "/models/session":
				sessionCalls++
				pick := "gemini-4-neon"
				if sessionCalls > 1 {
					pick = "gpt-5.3-codex"
				}
				io.WriteString(w, fmt.Sprintf(`{"session_token":"stale-cross-%d","selected_model":%q,"available_models":["gemini-4-neon","gpt-5.3-codex"],"expires_at":%d}`,
					sessionCalls, pick, time.Now().Add(time.Hour).Unix()))
			case "/chat/completions":
				chatHits++
				w.WriteHeader(http.StatusOK)
			default:
				w.WriteHeader(404)
			}
		})

		s := New()
		var cop provider.Provider
		for _, p := range provider.All() {
			if p.Account != nil && p.Account.Agent == "copilot" {
				cop = p
				break
			}
		}
		ctx, firstModel, err := cop.ResolveAuto(context.Background(), provider.CopilotAuto)
		if err != nil || firstModel != "gemini-4-neon" {
			t.Fatalf("ResolveAuto got model=%q err=%v", firstModel, err)
		}
		rawBody := []byte(fmt.Sprintf(`{"model":"gemini-4-neon","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]}]}`, gifURL))
		if !cop.Retry(ctx, rawBody, http.StatusBadRequest, []byte(copilotNotSupported)) {
			t.Fatal("expected Retry to invalidate Auto session")
		}
		res, err := s.forwardOnce(ctx, cop, provider.Chat, "/chat/completions", rawBody, http.Header{})
		if err == nil {
			if res != nil && res.Body != nil {
				res.Body.Close()
			}
			t.Fatal("expected error when signing repicks Responses-only model on Chat endpoint")
		}
		mu.Lock()
		defer mu.Unlock()
		if chatHits != 0 {
			t.Fatalf("expected 0 /chat/completions calls when signing repicked Responses-only model, got %d", chatHits)
		}
	})
}

func TestForkPNGSDRCICPAllowsJPEGWhileHDRWideGamutAnd16BitStayPNG(t *testing.T) {
	resetImageBudgetCacheForTest()
	base := makeTexturedOpaquePNG(900, 900, 910, png.DefaultCompression)
	injectChunk := func(raw []byte, ch []byte) []byte {
		return bytes.Join([][]byte{raw[:8+12+13], ch, raw[8+12+13:]}, nil)
	}

	for _, tc := range []struct {
		name string
		cicp []byte
		want bool // true = standard SDR (allow JPEG), false = keep PNG
	}{
		{"bt709_sdr", []byte{1, 1, 0, 1}, true},
		{"srgb_sdr", []byte{1, 13, 0, 1}, true},
		{"pq_hdr", []byte{9, 16, 0, 1}, false},
		{"hlg_hdr", []byte{9, 18, 0, 1}, false},
		{"display_p3", []byte{12, 13, 0, 1}, false},
		{"limited_range", []byte{1, 1, 0, 0}, false},
		{"malformed_short", []byte{1, 1, 0}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			raw := injectChunk(base, makeRawPNGChunk("cICP", tc.cicp))
			info, err := parsePNGChunks(raw)
			if err != nil {
				t.Fatalf("parsePNGChunks: %v", err)
			}
			if info.hdr == tc.want {
				t.Fatalf("cICP=%v: info.hdr=%v, want %v", tc.cicp, info.hdr, !tc.want)
			}
			url := toDataURL("image/png", raw)
			body := makePaddedChatImageRequest("gemini-4-neon", url, len(url)+500)
			out, dropped, ok := fitImageBudget(provider.Chat, body, len(body)*4/5)
			if !ok || dropped != 0 {
				t.Fatalf("fit failed: ok=%v dropped=%d", ok, dropped)
			}
			urls := extractChatDataURLs(t, out)
			isJPEG := len(urls) == 1 && strings.HasPrefix(urls[0], "data:image/jpeg;base64,")
			if isJPEG != tc.want {
				t.Fatalf("cICP=%v: got jpeg=%v (%.40s), want jpeg=%v", tc.cicp, isJPEG, urls[0], tc.want)
			}
		})
	}

	// 16-bit PNG must stay PNG even when opaque and without cICP.
	img16 := image.NewRGBA64(image.Rect(0, 0, 800, 800))
	st := uint32(0x55aa3311)
	for y := range 800 {
		for x := range 800 {
			st = st*1664525 + 1013904223
			img16.SetRGBA64(x, y, color.RGBA64{
				R: uint16(st >> 16),
				G: uint16((st >> 8) ^ st),
				B: uint16(st),
				A: 0xffff,
			})
		}
	}
	var buf16 bytes.Buffer
	if err := (&png.Encoder{CompressionLevel: png.NoCompression}).Encode(&buf16, img16); err != nil {
		t.Fatal(err)
	}
	info16, err := parsePNGChunks(buf16.Bytes())
	if err != nil || !info16.highBitDepth || info16.bitDepth != 16 {
		t.Fatalf("expected 16-bit PNG metadata, got info=%+v err=%v", info16, err)
	}
	url16 := toDataURL("image/png", buf16.Bytes())
	body16 := makePaddedChatImageRequest("gemini-4-neon", url16, len(url16)+500)
	out16, dropped16, ok16 := fitImageBudget(provider.Chat, body16, len(body16)*9/10)
	if !ok16 || dropped16 != 0 {
		t.Fatalf("16-bit PNG fit failed: ok=%v dropped=%d", ok16, dropped16)
	}
	if urls := extractChatDataURLs(t, out16); len(urls) != 1 || !strings.HasPrefix(urls[0], "data:image/png;base64,") {
		t.Fatalf("expected 16-bit PNG preserved as PNG, got %.40s", urls)
	}
}

func TestForkStatedCapExactParsingAndUnderCapPassThrough(t *testing.T) {
	cases := []struct {
		name      string
		msg       string
		sent      int
		wantBytes int
		wantExact bool
	}{
		{"binary_mib", `{"error":{"message":"Request body exceeds the 12 MiB limit."}}`, 20 << 20, 12 << 20, true},
		{"mb_with_bytes", commandCodeCap, 42 << 20, 32 << 20, true},
		{"decimal_mb_only", `{"error":{"message":"Request body exceeds the 10 MB limit."}}`, 20 << 20, 10 << 20, false},
		{"no_size", `{"error":{"message":"Request entity too large"}}`, 20 << 20, 0, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, exact := statedCapExact([]byte(tc.msg), tc.sent)
			if got != tc.wantBytes || exact != tc.wantExact {
				t.Fatalf("statedCapExact(%s) = (%d, %v), want (%d, %v)", tc.name, got, exact, tc.wantBytes, tc.wantExact)
			}
		})
	}

	// End-to-end exact stated cap (4 MiB):
	// 1. Over-cap compressible Anthropic request -> 413 once, compresses with 0 drops, succeeds.
	// 2. Next request between 90% and 100% of cap (3.8 MiB) -> passes untouched with 0 drops.
	resetImageBudgetCacheForTest()
	fresh(t)
	const capLimit = 4 << 20
	var mu sync.Mutex
	var seenSizes []int
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		seenSizes = append(seenSizes, len(b))
		mu.Unlock()
		if len(b) > capLimit {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusRequestEntityTooLarge)
			io.WriteString(w, `{"error":{"type":"request_too_large","message":"Request body exceeds the 4 MiB limit."}}`)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"id":"msg_ok","type":"message","role":"assistant","model":"m1","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":10,"output_tokens":2}}`)
	}))
	defer up.Close()
	p := provider.Provider{ID: "exactcap", Name: "ExactCap", Key: "k", Anthropic: up.URL}
	s := New()

	// Build a ~4.8 MiB Anthropic /v1/messages body with compressible opaque history PNGs.
	pngRaw := makeTexturedOpaquePNG(1200, 1200, 921, png.NoCompression)
	b64 := base64.StdEncoding.EncodeToString(pngRaw)
	overBody := []byte(fmt.Sprintf(`{"model":"m1","max_tokens":16,"messages":[`+
		`{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":%q}},{"type":"text","text":"hist 1"}]},`+
		`{"role":"assistant","content":"ok"},`+
		`{"role":"user","content":[{"type":"text","text":"latest"}]}]}`, b64))
	if len(overBody) <= capLimit {
		t.Fatalf("expected overBody > %d, got %d", capLimit, len(overBody))
	}
	res, err := s.forward(context.Background(), p, provider.Anthropic, "m1", "/v1/messages", overBody, http.Header{})
	if err != nil {
		t.Fatalf("forward over-cap: %v", err)
	}
	res.Body.Close()
	if res.StatusCode != 200 {
		t.Fatalf("expected 200 after exact-cap compression retry, got %d", res.StatusCode)
	}
	if learned, exact := s.bodyCaps.ofCap(bodyCapKey(p, provider.Anthropic)); learned != capLimit || !exact {
		t.Fatalf("expected learned exact cap (%d, true), got (%d, %v)", capLimit, learned, exact)
	}

	// Send a fresh 3.85 MiB (>90% of 4 MiB, <= 4 MiB) body on a new conversation: must pass untouched!
	smallImg := makeTexturedOpaquePNG(600, 600, 922, png.NoCompression)
	smallB64 := base64.StdEncoding.EncodeToString(smallImg)
	pad := capLimit*96/100 - len(smallB64) - 400
	nearBody := []byte(fmt.Sprintf(`{"model":"m1","max_tokens":16,"messages":[`+
		`{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":%q}},{"type":"text","text":%q}]},`+
		`{"role":"assistant","content":"ok"},`+
		`{"role":"user","content":"latest"}]}`, smallB64, strings.Repeat("a", pad)))
	if len(nearBody) <= capNear(capLimit) || len(nearBody) > capLimit {
		t.Fatalf("expected nearBody in (%d, %d], got %d", capNear(capLimit), capLimit, len(nearBody))
	}
	res2, err := s.forward(context.Background(), p, provider.Anthropic, "m1", "/v1/messages", nearBody, http.Header{})
	if err != nil {
		t.Fatalf("forward near-cap: %v", err)
	}
	res2.Body.Close()
	if res2.StatusCode != 200 {
		t.Fatalf("expected 200 for near-cap body, got %d", res2.StatusCode)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(seenSizes) != 3 {
		t.Fatalf("expected 3 upstream calls (413 + retry + untouched near-cap), got %d: %v", len(seenSizes), seenSizes)
	}
	if seenSizes[2] != len(nearBody) {
		t.Fatalf("expected 96%% exact-cap body sent untouched (%d), got %d", len(nearBody), seenSizes[2])
	}
}

func TestForkImageBudgetMandatoryDeadlinePreventsDropAndSkipsStaleStickyDropUnderCap(t *testing.T) {
	resetImageBudgetCacheForTest()
	hist0 := toDataURL("image/png", makeTexturedOpaquePNG(1000, 1000, 931, png.NoCompression))
	hist1 := toDataURL("image/png", makeTexturedOpaquePNG(1000, 1000, 932, png.NoCompression))
	body := []byte(fmt.Sprintf(`{"model":"m1","messages":[`+
		`{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]},`+
		`{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]},`+
		`{"role":"user","content":"latest"}]}`, hist0, hist1))

	// Fake clock jumps to +3s after first call (>2s optional deadline, <15s mandatory deadline).
	baseTime := time.Date(2026, 12, 7, 12, 0, 0, 0, time.UTC)
	calls := 0
	fakeNow := func() time.Time {
		calls++
		if calls == 1 {
			return baseTime
		}
		return baseTime.Add(3 * time.Second)
	}
	// Hard cap sits between compressed size and original size: mandatory budget must compress instead of dropping!
	hardCap := len(body) * 3 / 4
	out, dropped, _, _, ok := fitImageBudgetWithProvenance(provider.Chat, body, budgetFitOptions{
		hardCap:     hardCap,
		triggerCap:  hardCap,
		softTarget:  hardCap * 3 / 4,
		protTarget:  hardCap,
		dropTrigger: hardCap,
		now:         fakeNow,
	})
	if !ok || dropped != 0 || len(out) > hardCap {
		t.Fatalf("expected mandatory deadline to compress without dropping: ok=%v dropped=%d len=%d hardCap=%d", ok, dropped, len(out), hardCap)
	}

	// Stale sticky tier-5 drop must NOT replay when raw body already fits hardCap.
	outFit, droppedFit, _, _, okFit := fitImageBudgetWithProvenance(provider.Chat, body, budgetFitOptions{
		hardCap:     len(body) + 1000,
		triggerCap:  len(body) + 1000,
		softTarget:  len(body) / 2,
		protTarget:  len(body) + 1000,
		dropTrigger: len(body) + 1000,
		stickyTier:  func(_ int, _ [sha256.Size]byte) int { return 5 },
	})
	if !okFit || droppedFit != 0 || len(outFit) != len(body) {
		t.Fatalf("expected stale sticky tier-5 drop skipped when raw body fits hardCap: ok=%v dropped=%d len=%d/%d", okFit, droppedFit, len(outFit), len(body))
	}

	// Canceled context stops compression promptly.
	resetImageBudgetCacheForTest()
	cctx, cancel := context.WithCancel(context.Background())
	cancel()
	outCanc, droppedCanc, _, _, okCanc := fitImageBudgetWithProvenance(provider.Chat, body, budgetFitOptions{
		ctx:         cctx,
		hardCap:     hardCap,
		triggerCap:  hardCap,
		softTarget:  hardCap * 3 / 4,
		protTarget:  hardCap,
		dropTrigger: hardCap,
	})
	if okCanc || droppedCanc != 0 || len(outCanc) != len(body) {
		t.Fatalf("expected canceled ctx to abort cleanly without dropping or mutating body: ok=%v dropped=%d len=%d/%d", okCanc, droppedCanc, len(outCanc), len(body))
	}

	// Cancellation occurring mid-Step 0 sticky replay must also abort instead of
	// returning modified sticky output through the !needTrigger fast path.
	cctx2, cancel2 := context.WithCancel(context.Background())
	outCanc2, droppedCanc2, _, _, okCanc2 := fitImageBudgetWithProvenance(provider.Chat, body, budgetFitOptions{
		ctx:         cctx2,
		hardCap:     len(body) + 1000,
		triggerCap:  len(body) + 1000,
		softTarget:  len(body) / 2,
		protTarget:  len(body) + 1000,
		dropTrigger: len(body) + 1000,
		stickyTier: func(_ int, _ [sha256.Size]byte) int {
			cancel2()
			return 2
		},
	})
	if okCanc2 || droppedCanc2 != 0 || len(outCanc2) != len(body) {
		t.Fatalf("expected mid-Step-0 cancel to abort without returning edits: ok=%v dropped=%d len=%d/%d", okCanc2, droppedCanc2, len(outCanc2), len(body))
	}
}

func TestForkRefitOverCapTightensPastPostCapOverheadNoLoop(t *testing.T) {
	// Regression: an Anthropic provider with StreamOff rewrites "stream":true to
	// "stream":false (+1 B) AFTER withinCap. If prefit lands on exact cap n,
	// wire sends n+1 -> 413. refitOverCap must account for postOverhead (+1 B)
	// and tighten retryHard to n-1 instead of resending the same n+1 body.
	resetImageBudgetCacheForTest()
	fresh(t)

	protRaw := makeTexturedOpaquePNG(1200, 1200, 941, png.NoCompression)
	protB64 := base64.StdEncoding.EncodeToString(protRaw)
	body := []byte(fmt.Sprintf(`{"model":"m1","stream":true,"max_tokens":16,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":%q}},{"type":"text","text":"latest"}]}]}`, protB64))

	// Find exact Tier 2 fitted length of body so prefit hits capLimit exactly.
	var used int64
	imgs := collectBudgetImages(provider.Anthropic, body)
	if len(imgs) != 1 {
		t.Fatalf("expected 1 image, got %d", len(imgs))
	}
	t2Raw, t2MIME, ok := encodeTierCandidate(&imgs[0], 2, &used, nil)
	if !ok {
		t.Fatal("expected Tier 2 candidate")
	}
	snapT2 := makeCompressedSnapshot(&imgs[0], 2, t2Raw, t2MIME)
	capLimit := len(body) + snapT2.delta
	if capLimit >= len(body) {
		t.Fatalf("expected Tier 2 to shrink body: cap=%d body=%d", capLimit, len(body))
	}

	var mu sync.Mutex
	var seenSizes []int
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		seenSizes = append(seenSizes, len(b))
		mu.Unlock()
		if len(b) > capLimit {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusRequestEntityTooLarge)
			io.WriteString(w, fmt.Sprintf(`{"error":{"type":"request_too_large","message":"Request body exceeds %d bytes limit."}}`, capLimit))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"id":"msg_ok","type":"message","role":"assistant","model":"m1","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":10,"output_tokens":2}}`)
	}))
	defer up.Close()

	p := provider.Provider{ID: "streamoff-cap", Name: "StreamOffCap", Key: "k", Anthropic: up.URL, StreamOff: true}
	s := New()
	// Seed exact cap so initial forwardOnce pre-fits to capLimit, then StreamOff (+1 B) sends capLimit+1 -> 413.
	s.bodyCaps.learnCap(bodyCapKey(p, provider.Anthropic), capLimit, true)

	res, err := s.forward(context.Background(), p, provider.Anthropic, "m1", "/v1/messages", body, http.Header{})
	if err != nil {
		t.Fatalf("forward failed: %v", err)
	}
	res.Body.Close()
	if res.StatusCode != 200 {
		t.Fatalf("expected 200 after tightening past StreamOff +1 B overhead, got %d (seen=%v)", res.StatusCode, seenSizes)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(seenSizes) != 2 {
		t.Fatalf("expected exactly 2 calls (capLimit+1 -> 413, then tightened -> 200), got %d: %v", len(seenSizes), seenSizes)
	}
	if seenSizes[0] != capLimit+1 || seenSizes[1] > capLimit {
		t.Fatalf("unexpected wire sizes: got %v, want [%d, <=%d]", seenSizes, capLimit+1, capLimit)
	}

	// Also verify pre-withinCap rewrite (Chat max_tokens -> max_completion_tokens,
	// +11 B) combined with post-withinCap StreamOff (+1 B) does not loop.
	resetImageBudgetCacheForTest()
	chatURL := toDataURL("image/png", protRaw)
	chatBody := []byte(fmt.Sprintf(`{"model":"m1","stream":true,"max_tokens":16,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}},{"type":"text","text":"latest"}]}]}`, chatURL))
	chatImgs := collectBudgetImages(provider.Chat, chatBody)
	if len(chatImgs) != 1 {
		t.Fatalf("expected 1 chat image, got %d", len(chatImgs))
	}
	var usedChat int64
	ct2Raw, ct2MIME, okChat := encodeTierCandidate(&chatImgs[0], 2, &usedChat, nil)
	if !okChat {
		t.Fatal("expected Chat Tier 2 candidate")
	}
	chatSnapT2 := makeCompressedSnapshot(&chatImgs[0], 2, ct2Raw, ct2MIME)
	// Exact cap equals Tier 2 body AFTER max_tokens -> max_completion_tokens (+11 B);
	// StreamOff (+1 B) pushes wire to chatCap+1 -> 413 -> retry must reserve +12 B.
	const tokenFieldDelta = len("max_completion_tokens") - len("max_tokens")
	chatCap := len(chatBody) + tokenFieldDelta + chatSnapT2.delta

	var mu2 sync.Mutex
	var seenChat []int
	up2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu2.Lock()
		seenChat = append(seenChat, len(b))
		mu2.Unlock()
		if len(b) > chatCap {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusRequestEntityTooLarge)
			io.WriteString(w, fmt.Sprintf(`{"error":{"type":"request_too_large","message":"Request body exceeds %d bytes limit."}}`, chatCap))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"id":"chatcmpl_ok","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}`)
	}))
	defer up2.Close()

	pChat := provider.Provider{ID: "chat-token-streamoff", Name: "ChatTokenStreamOff", Key: "k", Chat: up2.URL, StreamOff: true}
	s2 := New()
	s2.markUnfit(pChat.ID, tokenFieldRefused+provider.MaxTokensField, provider.Chat)
	s2.bodyCaps.learnCap(bodyCapKey(pChat, provider.Chat), chatCap, true)

	res2, err := s2.forward(context.Background(), pChat, provider.Chat, "m1", "/chat/completions", chatBody, http.Header{})
	if err != nil {
		t.Fatalf("chat forward failed: %v", err)
	}
	res2.Body.Close()
	if res2.StatusCode != 200 {
		t.Fatalf("expected 200 after tightening past chatTokenField+StreamOff overhead, got %d (seen=%v)", res2.StatusCode, seenChat)
	}
	mu2.Lock()
	defer mu2.Unlock()
	if len(seenChat) != 2 {
		t.Fatalf("expected exactly 2 chat calls (chatCap+1 -> 413, then tightened -> 200), got %d: %v", len(seenChat), seenChat)
	}
	if seenChat[0] != chatCap+1 || seenChat[1] > chatCap {
		t.Fatalf("unexpected chat wire sizes: got %v, want [%d, <=%d]", seenChat, chatCap+1, chatCap)
	}

	// Composition edge: when an image-count cap (max 1 image) drops a large
	// history image in withinImageCapCtx, that negative delta must not mask the
	// +11 B chatTokenField rewrite in preOverhead.
	resetImageBudgetCacheForTest()
	histRaw := makeTexturedOpaquePNG(900, 900, 942, png.NoCompression)
	histURL := toDataURL("image/png", histRaw)
	composedBody := []byte(fmt.Sprintf(`{"model":"m1","stream":true,"max_tokens":16,"messages":[`+
		`{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}},{"type":"text","text":"old"}]},`+
		`{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}},{"type":"text","text":"latest"}]}]}`, histURL, chatURL))
	var mu3 sync.Mutex
	var seenComposed []int
	var composedCap int
	// Compute exact wire cap after 1-image drop + tokenFieldDelta + Tier 2 on protRaw.
	s3 := New()
	pComp := provider.Provider{ID: "chat-imgcap-token-streamoff", Name: "ChatImgCapTokenStreamOff", Key: "k", StreamOff: true}
	s3.imageCaps.learn(imageCapKey(pComp, composedBody), 1)
	trimmed, _ := s3.withinImageCapCtx(context.Background(), pComp, provider.Chat, "/chat/completions", composedBody)
	trimImgs := collectBudgetImages(provider.Chat, trimmed)
	if len(trimImgs) != 1 {
		t.Fatalf("expected 1 image after image-count cap, got %d", len(trimImgs))
	}
	var usedComp int64
	compT2, compMIME, okComp := encodeTierCandidate(&trimImgs[0], 2, &usedComp, nil)
	if !okComp {
		t.Fatal("expected Tier 2 candidate on composed body")
	}
	composedCap = len(trimmed) + tokenFieldDelta + makeCompressedSnapshot(&trimImgs[0], 2, compT2, compMIME).delta

	up3 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu3.Lock()
		seenComposed = append(seenComposed, len(b))
		mu3.Unlock()
		if len(b) > composedCap {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusRequestEntityTooLarge)
			io.WriteString(w, fmt.Sprintf(`{"error":{"type":"request_too_large","message":"Request body exceeds %d bytes limit."}}`, composedCap))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"id":"chatcmpl_ok","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}`)
	}))
	defer up3.Close()
	pComp.Chat = up3.URL
	s3.markUnfit(pComp.ID, tokenFieldRefused+provider.MaxTokensField, provider.Chat)
	s3.bodyCaps.learnCap(bodyCapKey(pComp, provider.Chat), composedCap, true)

	res3, err := s3.forward(context.Background(), pComp, provider.Chat, "m1", "/chat/completions", composedBody, http.Header{})
	if err != nil {
		t.Fatalf("composed forward failed: %v", err)
	}
	res3.Body.Close()
	if res3.StatusCode != 200 {
		t.Fatalf("expected 200 on composed imgcap+tokenField+StreamOff, got %d (seen=%v)", res3.StatusCode, seenComposed)
	}
	mu3.Lock()
	defer mu3.Unlock()
	if len(seenComposed) != 2 {
		t.Fatalf("expected exactly 2 composed calls (no duplicate 413), got %d: %v", len(seenComposed), seenComposed)
	}
	if seenComposed[0] != composedCap+1 || seenComposed[1] > composedCap {
		t.Fatalf("unexpected composed wire sizes: got %v, want [%d, <=%d]", seenComposed, composedCap+1, composedCap)
	}

	// Mandatory budget must track compression spend (not wall-clock I/O wait),
	// and even an exhausted shared budget floors at budgetHistoryDeadline (2s).
	resetImageBudgetCacheForTest()
	baseTime := time.Date(2026, 12, 7, 12, 0, 0, 0, time.UTC)
	ticks := 0
	fakeNow := func() time.Time {
		ticks++
		if ticks == 1 {
			return baseTime
		}
		return baseTime.Add(500 * time.Millisecond) // < 2s floor
	}
	histBody := []byte(fmt.Sprintf(`{"model":"m1","messages":[`+
		`{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]},`+
		`{"role":"user","content":"latest"}]}`, histURL))
	hardCap := len(histBody) * 3 / 4
	outFloor, droppedFloor, _, _, okFloor := fitImageBudgetWithProvenance(provider.Chat, histBody, budgetFitOptions{
		hardCap:            hardCap,
		triggerCap:         hardCap,
		softTarget:         hardCap * 3 / 4,
		protTarget:         hardCap,
		dropTrigger:        hardCap,
		mandatoryBudget:    0,
		hasMandatoryBudget: true,
		now:                fakeNow,
	})
	if !okFloor || droppedFloor != 0 || len(outFloor) > hardCap {
		t.Fatalf("expected exhausted mandatoryBudget to floor at 2s historyDeadline and compress without dropping: ok=%v dropped=%d len=%d/%d", okFloor, droppedFloor, len(outFloor), hardCap)
	}
}

func TestForkImageBudgetNegativeCacheSkipsBase64DecodeOnWarmTurns(t *testing.T) {
	resetImageBudgetCacheForTest()
	// Create a low-quality JPEG so Tier 2 (JPEG Q85) is strictly larger than origRaw -> deterministic noShrink.
	src := image.NewRGBA(image.Rect(0, 0, 800, 800))
	st := uint32(0x11223344)
	for y := range 800 {
		for x := range 800 {
			st = st*1664525 + 1013904223
			src.SetRGBA(x, y, color.RGBA{R: uint8(st >> 24), G: uint8(st >> 16), B: uint8(st >> 8), A: 255})
		}
	}
	var smallBuf bytes.Buffer
	if err := jpeg.Encode(&smallBuf, src, &jpeg.Options{Quality: 45}); err != nil {
		t.Fatal(err)
	}
	dataURL := toDataURL("image/jpeg", smallBuf.Bytes())
	_, b64, _ := parseSupportedDataURL(dataURL)
	sum := sha256.Sum256([]byte(dataURL))

	im1 := budgetImage{kind: imgKindDataURL, origMIME: "image/jpeg", origB64: b64, hash: sum}
	var used int64
	if raw, mime, ok := encodeTierCandidate(&im1, 2, &used, nil); ok || raw != nil || mime != "" {
		t.Fatalf("expected Q85 on Q45 JPEG not to shrink, got ok=%v len=%d mime=%q", ok, len(raw), mime)
	}
	if _, _, state := budgetCacheGet(sum, "t2-q85"); state != budgetCacheNoShrink {
		t.Fatalf("expected budgetCacheNoShrink cached, got state=%v", state)
	}
	// Second call on a fresh budgetImage must hit negative cache BEFORE ensureOrig (origLoaded stays false).
	im2 := budgetImage{kind: imgKindDataURL, origMIME: "image/jpeg", origB64: b64, hash: sum}
	if raw, mime, ok := encodeTierCandidate(&im2, 2, &used, nil); ok || raw != nil || mime != "" {
		t.Fatalf("expected negative cache hit, got ok=%v len=%d mime=%q", ok, len(raw), mime)
	}
	if im2.origLoaded {
		t.Fatalf("expected warm negative cache hit to skip base64 ensureOrig")
	}
	fitted.Lock()
	_, accounted := fitted.m[budgetCacheFitKey(sum, "t2-q85")]
	fittedCount := len(fitted.m)
	fitted.Unlock()
	if !accounted || fittedCount == 0 {
		t.Fatalf("expected negative cache entry accounted in shared fitted LRU (accounted=%v count=%d)", accounted, fittedCount)
	}
}

func TestForkCopilotAutoSigningRepickToGemini413Refit(t *testing.T) {
	resetImageBudgetCacheForTest()
	const modelsJSON = `{"data":[
		{"id":"gpt-4.1","name":"GPT-4.1","model_picker_enabled":true,"is_chat_default":true,"policy":{"state":"enabled"},"supported_endpoints":["/chat/completions"],"capabilities":{"type":"chat"}},
		{"id":"gemini-4-neon","name":"Gemini 4 Neon","model_picker_enabled":true,"policy":{"state":"enabled"},"supported_endpoints":["/chat/completions"],"capabilities":{"type":"chat"}}
	]}`
	gifURL := toDataURL("image/gif", makeTestGIF(t, 24, 24, 2))
	histPNG := toDataURL("image/png", makeTestOpaquePNG(900, 800, 0x33, png.NoCompression))

	type wireCall struct {
		model string
		size  int
		urls  []string
	}
	var mu sync.Mutex
	var calls []wireCall
	sessionCalls := 0
	const capLimit = 900 * 1024 // forces 413 on attempt 1, fits after refit

	copilotFake(t, "gho_stalesign413", func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		defer mu.Unlock()
		switch r.URL.Path {
		case "/models":
			io.WriteString(w, modelsJSON)
		case "/auto":
			w.WriteHeader(404)
		case "/models/session":
			sessionCalls++
			pick := "gpt-4.1"
			if sessionCalls > 1 {
				pick = "gemini-4-neon"
			}
			io.WriteString(w, fmt.Sprintf(`{"session_token":"stale-413-%d","selected_model":%q,"available_models":["gpt-4.1","gemini-4-neon"],"expires_at":%d}`,
				sessionCalls, pick, time.Now().Add(time.Hour).Unix()))
		case "/chat/completions":
			var urls []string
			gjson.GetBytes(b, "messages").ForEach(func(_, msg gjson.Result) bool {
				msg.Get("content").ForEach(func(_, p gjson.Result) bool {
					if p.Get("type").String() == "image_url" {
						urls = append(urls, p.Get("image_url.url").String())
					}
					return true
				})
				return true
			})
			calls = append(calls, wireCall{model: modelOf(b), size: len(b), urls: urls})
			if len(b) > capLimit {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusRequestEntityTooLarge)
				io.WriteString(w, fmt.Sprintf(`{"error":{"message":"request body exceeds %d bytes"}}`, capLimit))
				return
			}
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, `{"id":"c-413-ok","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`)
		default:
			w.WriteHeader(404)
		}
	})

	s := New()
	var cop provider.Provider
	for _, p := range provider.All() {
		if p.Account != nil && p.Account.Agent == "copilot" {
			cop = p
			break
		}
	}
	ctx, firstModel, err := cop.ResolveAuto(context.Background(), provider.CopilotAuto)
	if err != nil || firstModel != "gpt-4.1" {
		t.Fatalf("ResolveAuto got model=%q err=%v", firstModel, err)
	}
	rawBody := []byte(fmt.Sprintf(`{"model":"gpt-4.1","messages":[`+
		`{"role":"user","content":[{"type":"text","text":"hist"},{"type":"image_url","image_url":{"url":%q}}]},`+
		`{"role":"assistant","content":"seen"},`+
		`{"role":"user","content":[{"type":"text","text":"now"},{"type":"image_url","image_url":{"url":%q}}]}]}`,
		histPNG, gifURL))
	// Invalidate gpt-4.1 so signing repicks gemini-4-neon inside forwardOnce.
	if !cop.Retry(ctx, rawBody, http.StatusBadRequest, []byte(copilotNotSupported)) {
		t.Fatal("expected Retry to invalidate gpt-4.1 session")
	}

	res, err := s.forward(ctx, cop, provider.Chat, "gpt-4.1", "/chat/completions", rawBody, http.Header{})
	if err != nil || res.StatusCode != 200 {
		var bodyStr string
		if res != nil {
			rb, _ := io.ReadAll(res.Body)
			bodyStr = string(rb)
			res.Body.Close()
		}
		t.Fatalf("signing-repick -> Gemini -> 413 -> refit failed: err=%v status=%v body=%s", err, res, bodyStr)
	}
	res.Body.Close()

	mu.Lock()
	defer mu.Unlock()
	if len(calls) != 2 {
		t.Fatalf("expected 2 upstream Chat calls (413 then refitted 200), got %d: %+v", len(calls), calls)
	}
	for idx, c := range calls {
		if c.model != "gemini-4-neon" {
			t.Fatalf("call %d model = %q, want gemini-4-neon", idx, c.model)
		}
		for _, u := range c.urls {
			if strings.HasPrefix(strings.ToLower(u), "data:image/gif") {
				t.Fatalf("call %d sent raw GIF to gemini-4-neon", idx)
			}
		}
	}
	if calls[1].size > capLimit {
		t.Fatalf("refitted call size %d exceeds capLimit %d", calls[1].size, capLimit)
	}
}

func TestForkAutoSigningRepickPropagatesToForwardRetryAnd413Refit(t *testing.T) {
	resetImageBudgetCacheForTest()
	const modelsJSON = `{"data":[
		{"id":"gpt-4.1","name":"GPT-4.1","model_picker_enabled":true,"is_chat_default":true,"policy":{"state":"enabled"},"supported_endpoints":["/chat/completions"],"capabilities":{"type":"chat"}},
		{"id":"gemini-4-carbon","name":"Gemini 4 Carbon","model_picker_enabled":true,"policy":{"state":"enabled"},"supported_endpoints":["/chat/completions"],"capabilities":{"type":"chat"}},
		{"id":"gemini-4-neon","name":"Gemini 4 Neon","model_picker_enabled":true,"policy":{"state":"enabled"},"supported_endpoints":["/chat/completions"],"capabilities":{"type":"chat"}}
	]}`
	histPNG := toDataURL("image/png", makeTestOpaquePNG(900, 800, 0x44, png.NoCompression))
	const capLimit = 900 * 1024

	type wireCall struct {
		model   string
		session string
		size    int
	}
	var mu sync.Mutex
	var calls []wireCall
	sessionCalls := 0

	copilotFake(t, "gho_repickchain", func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		defer mu.Unlock()
		switch r.URL.Path {
		case "/models":
			io.WriteString(w, modelsJSON)
		case "/auto":
			w.WriteHeader(404)
		case "/models/session":
			sessionCalls++
			var pick string
			switch sessionCalls {
			case 1:
				pick = "gpt-4.1"
			case 2:
				pick = "gemini-4-carbon"
			default:
				pick = "gemini-4-neon"
			}
			io.WriteString(w, fmt.Sprintf(`{"session_token":"chain-%d","selected_model":%q,"available_models":["gpt-4.1","gemini-4-carbon","gemini-4-neon"],"expires_at":%d}`,
				sessionCalls, pick, time.Now().Add(time.Hour).Unix()))
		case "/chat/completions":
			m := modelOf(b)
			calls = append(calls, wireCall{model: m, session: r.Header.Get("Copilot-Session-Token"), size: len(b)})
			if m == "gemini-4-carbon" {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusBadRequest)
				io.WriteString(w, copilotNotSupported)
				return
			}
			if m == "gemini-4-neon" && len(b) > capLimit {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusRequestEntityTooLarge)
				io.WriteString(w, fmt.Sprintf(`{"error":{"message":"request body exceeds %d bytes"}}`, capLimit))
				return
			}
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, `{"id":"c-chain-ok","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`)
		default:
			w.WriteHeader(404)
		}
	})

	s := New()
	var cop provider.Provider
	for _, p := range provider.All() {
		if p.Account != nil && p.Account.Agent == "copilot" {
			cop = p
			break
		}
	}
	ctx, firstModel, err := cop.ResolveAuto(context.Background(), provider.CopilotAuto)
	if err != nil || firstModel != "gpt-4.1" {
		t.Fatalf("ResolveAuto got model=%q err=%v", firstModel, err)
	}
	rawBody := []byte(fmt.Sprintf(`{"model":"gpt-4.1","messages":[`+
		`{"role":"user","content":[{"type":"text","text":"hist"},{"type":"image_url","image_url":{"url":%q}}]},`+
		`{"role":"assistant","content":"seen"},`+
		`{"role":"user","content":"now"}]}`, histPNG))
	if !cop.Retry(ctx, rawBody, http.StatusBadRequest, []byte(copilotNotSupported)) {
		t.Fatal("expected Retry to invalidate gpt-4.1")
	}

	res, err := s.forward(ctx, cop, provider.Chat, "gpt-4.1", "/chat/completions", rawBody, http.Header{})
	if err != nil || res.StatusCode != 200 {
		var bodyStr string
		if res != nil {
			rb, _ := io.ReadAll(res.Body)
			bodyStr = string(rb)
			res.Body.Close()
		}
		t.Fatalf("A -> signing repick B (400) -> C (413) -> refit failed: err=%v status=%v body=%s", err, res, bodyStr)
	}
	res.Body.Close()

	mu.Lock()
	defer mu.Unlock()
	if len(calls) != 3 {
		t.Fatalf("expected 3 upstream calls (B 400 -> C 413 -> C refitted 200), got %d: %+v", len(calls), calls)
	}
	if calls[0].model != "gemini-4-carbon" || calls[0].session != "chain-2" {
		t.Fatalf("call 0 = %+v, want gemini-4-carbon/chain-2", calls[0])
	}
	if calls[1].model != "gemini-4-neon" || calls[1].session != "chain-3" || calls[1].size <= capLimit {
		t.Fatalf("call 1 = %+v, want oversized gemini-4-neon/chain-3", calls[1])
	}
	if calls[2].model != "gemini-4-neon" || calls[2].session != "chain-3" || calls[2].size > capLimit {
		t.Fatalf("call 2 = %+v, want refitted gemini-4-neon/chain-3 <= %d", calls[2], capLimit)
	}
}
