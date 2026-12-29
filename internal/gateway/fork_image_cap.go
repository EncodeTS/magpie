package gateway

import (
	"bytes"
	"context"
	"crypto/sha256"
	"fmt"
	"log"
	"net/http"
	"strings"

	"github.com/tidwall/gjson"
	"github.com/yetone/magpie/internal/codexsummary"
	"github.com/yetone/magpie/internal/provider"
)

type imageOrigin uint8

const (
	imgOriginHistory imageOrigin = iota
	imgOriginCurrentUser
	imgOriginTrailingTool
)

const chatImgOriginKey = "_magpie_img_origin"

type imageProvenance struct {
	roles []imageOrigin
}

type imageProvenanceKey struct{}

func withImageProvenance(ctx context.Context, prov *imageProvenance) context.Context {
	if prov == nil {
		return ctx
	}
	return context.WithValue(ctx, imageProvenanceKey{}, prov)
}

func imageProvenanceOf(ctx context.Context) *imageProvenance {
	if ctx == nil {
		return nil
	}
	prov, _ := ctx.Value(imageProvenanceKey{}).(*imageProvenance)
	return prov
}

func filterImageProvenance(prov *imageProvenance, removed []bool) *imageProvenance {
	if prov == nil || len(removed) != len(prov.roles) {
		return prov
	}
	kept := make([]imageOrigin, 0, len(prov.roles))
	for i, role := range prov.roles {
		if !removed[i] {
			kept = append(kept, role)
		}
	}
	return &imageProvenance{roles: kept}
}

func isPureTextParts(parts []Part) (string, bool) {
	if len(parts) == 0 {
		return "", false
	}
	var b strings.Builder
	for _, p := range parts {
		if p.Kind != Text {
			return "", false
		}
		b.WriteString(p.Text)
	}
	return strings.TrimSpace(b.String()), true
}

func isSyntheticUserMessageParts(parts []Part) bool {
	if len(parts) == 0 {
		return true
	}
	allResults := true
	for _, p := range parts {
		if p.Kind != ToolResult {
			allResults = false
			break
		}
	}
	if allResults {
		return true
	}
	txt, pureText := isPureTextParts(parts)
	if !pureText {
		return false
	}
	if txt == strings.TrimSpace(codexCompactPrompt) {
		return true
	}
	if strings.HasPrefix(txt, codexsummary.Prefix) {
		return true
	}
	if strings.HasPrefix(txt, "<system-reminder>") && strings.HasSuffix(txt, "</system-reminder>") {
		return true
	}
	return false
}

func isTrustedCompactionSummaryContent(content gjson.Result) bool {
	if !content.IsArray() {
		return strings.HasPrefix(strings.TrimSpace(content.String()), codexsummary.Prefix)
	}
	var b strings.Builder
	hasText := false
	ok := true
	content.ForEach(func(_, part gjson.Result) bool {
		t := part.Get("type").String()
		if t != "" && t != "text" && t != "input_text" {
			ok = false
			return false
		}
		if part.Get("inlineData").Exists() || part.Get("inline_data").Exists() ||
			part.Get("fileData").Exists() || part.Get("file_data").Exists() ||
			part.Get("image_url").Exists() || part.Get("source").Exists() {
			ok = false
			return false
		}
		b.WriteString(part.Get("text").String())
		hasText = true
		return true
	})
	return ok && hasText && strings.HasPrefix(strings.TrimSpace(b.String()), codexsummary.Prefix)
}

func isSubstantiveAssistantMessage(m Message) bool {
	if m.Role != "assistant" {
		return false
	}
	for _, p := range m.Parts {
		switch p.Kind {
		case ToolCall, Image, File:
			return true
		case Text:
			if strings.TrimSpace(p.Text) != "" {
				return true
			}
		}
	}
	return false
}

func markLatestUserImages(msgs []Message) {
	for i := range msgs {
		for j := range msgs[i].Parts {
			msgs[i].Parts[j].currentImg = false
			for k := range msgs[i].Parts[j].Images {
				msgs[i].Parts[j].Images[k].trailingToolImg = false
			}
		}
	}
	lastRealUser := -1
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Role != "user" {
			continue
		}
		if isSyntheticUserMessageParts(msgs[i].Parts) {
			continue
		}
		lastRealUser = i
		break
	}
	if lastRealUser >= 0 {
		for j := range msgs[lastRealUser].Parts {
			if msgs[lastRealUser].Parts[j].Kind == Image {
				msgs[lastRealUser].Parts[j].currentImg = true
			}
		}
	}
	lastAssistant := -1
	for i := len(msgs) - 1; i >= 0; i-- {
		if isSubstantiveAssistantMessage(msgs[i]) {
			lastAssistant = i
			break
		}
	}
	toolStart := lastRealUser
	if toolStart < 0 {
		toolStart = 0
	}
	if lastAssistant > lastRealUser {
		toolStart = lastAssistant + 1
	}
	for i := toolStart; i < len(msgs); i++ {
		for j := range msgs[i].Parts {
			if msgs[i].Parts[j].Kind != ToolResult {
				continue
			}
			for k := range msgs[i].Parts[j].Images {
				msgs[i].Parts[j].Images[k].trailingToolImg = true
			}
		}
	}
}

func extractChatImageProvenance(msgs any) *imageProvenance {
	var roles []imageOrigin
	sawTagged := false
	var walk func(v any, depth int)
	walk = func(v any, depth int) {
		if depth > 6 || v == nil {
			return
		}
		switch x := v.(type) {
		case *chatItem:
			if x == nil {
				return
			}
			for _, pt := range x.parts {
				if pt.media != nil {
					walk(pt.media, depth+1)
				}
			}
		case map[string]any:
			if t, _ := x["type"].(string); t == "image_url" || t == "input_image" {
				role := imgOriginHistory
				if raw, ok := x[chatImgOriginKey]; ok {
					delete(x, chatImgOriginKey)
					if r, ok := raw.(imageOrigin); ok {
						role = r
						sawTagged = true
					}
				}
				roles = append(roles, role)
				return
			}
			if c, ok := x["content"]; ok {
				walk(c, depth+1)
			}
		case []map[string]any:
			for _, elem := range x {
				walk(elem, depth+1)
			}
		case []any:
			for _, elem := range x {
				walk(elem, depth+1)
			}
		}
	}
	walk(msgs, 0)
	if !sawTagged {
		return nil
	}
	return &imageProvenance{roles: roles}
}

const imageShownEarlier = "[This image is omitted here; the same image appears earlier in this conversation.]"

func withoutImagesOverWithProvenance(to provider.Protocol, body []byte, most int, prov *imageProvenance) (out []byte, left int, nextProv *imageProvenance, ok bool) {
	all := bodyImages(to, body, 0, true, imageOverCap)
	if len(all) <= most {
		return body, 0, prov, true
	}
	useProv := prov != nil && len(prov.roles) == len(all)
	protected := make([]bool, len(all))
	gone := make(map[int]string, len(all))
	if useProv {
		for i, im := range all {
			protected[i] = prov.roles[i] == imgOriginCurrentUser
			gone[im.at] = im.with
		}
	} else {
		history := make(map[int]bool, len(all))
		for _, im := range bodyImages(to, body, 0, false, imageOverCap) {
			history[im.at], gone[im.at] = true, im.with
		}
		for i, im := range all {
			protected[i] = !history[im.at]
		}
	}
	later := make(map[int]string, len(all))
	for _, im := range bodyImages(to, body, 0, true, imageShownLater) {
		later[im.at] = im.with
	}
	earlier := make(map[int]string, len(all))
	for _, im := range bodyImages(to, body, 0, true, imageShownEarlier) {
		earlier[im.at] = im.with
	}

	hashes := make([][32]byte, len(all))
	latest := 0
	inLatest := map[[32]byte]bool{}
	protectedMaxAt := map[[32]byte]int{}
	copiesOf := map[[32]byte][]int{}
	for i, im := range all {
		h := sha256.Sum256(body[im.at:im.end])
		hashes[i] = h
		if !protected[i] {
			copiesOf[h] = append(copiesOf[h], im.at)
		} else {
			latest++
			inLatest[h] = true
			if im.at > protectedMaxAt[h] {
				protectedMaxAt[h] = im.at
			}
		}
	}

	var hist [][]int
	for i, im := range all {
		h := hashes[i]
		if c := copiesOf[h]; !protected[i] && !inLatest[h] && c[len(c)-1] == im.at {
			hist = append(hist, c)
		}
	}
	over := latest + len(hist) - most
	if over > len(hist) {
		return body, 0, prov, false
	}

	with := map[int]string{}
	for h, c := range copiesOf {
		if inLatest[h] {
			for _, at := range c {
				if at < protectedMaxAt[h] {
					with[at] = later[at]
				} else {
					with[at] = earlier[at]
				}
			}
		}
	}
	for i, c := range hist {
		for j, at := range c {
			switch {
			case i < over:
				with[at] = gone[at]
			case j < len(c)-1:
				with[at] = later[at]
			}
		}
	}

	var b bytes.Buffer
	b.Grow(len(body))
	last := 0
	removed := make([]bool, len(all))
	for i, im := range all {
		if w, drop := with[im.at]; drop {
			removed[i] = true
			b.Write(body[last:im.at])
			b.WriteString(w)
			last = im.end
		}
	}
	b.Write(body[last:])
	if useProv {
		nextProv = filterImageProvenance(prov, removed)
	}
	return b.Bytes(), len(with), nextProv, true
}

func (s *Server) withinImageCapCtx(ctx context.Context, p provider.Provider, to provider.Protocol, path string, body []byte) ([]byte, context.Context) {
	if countsTokens(path) {
		return body, ctx
	}
	n := s.imageCap(p, body)
	if n <= 0 {
		return body, ctx
	}
	prov := imageProvenanceOf(ctx)
	out, left, nextProv, ok := withoutImagesOverWithProvenance(to, body, n, prov)
	if ok && left > 0 {
		log.Printf("%s: the request has more images than the %d %s takes; %d earlier ones left out", p.Name, n, modelOf(body), left)
		if nextProv != nil {
			ctx = withImageProvenance(ctx, nextProv)
		}
		return out, ctx
	}
	return body, ctx
}

func historyImagesCount(to provider.Protocol, body []byte, prov *imageProvenance) int {
	all := bodyImages(to, body, 0, true, imageLeftOut)
	if prov != nil && len(prov.roles) == len(all) {
		n := 0
		for i, im := range all {
			if prov.roles[i] == imgOriginHistory && im.end-im.at >= 1<<10 {
				n++
			}
		}
		return n
	}
	return images(to, body)
}

func imageCapNote(p provider.Provider, status int, body []byte) string {
	if status != http.StatusBadRequest {
		return ""
	}
	n := learnedImageCap(p, body)
	if n <= 0 {
		return ""
	}
	return fmt.Sprintf("this model accepts at most %d images per request; resend with fewer images or switch to a model with a higher image limit", n)
}
