package provider

// Fireworks Nexus' model list, as Fireworks' own Nexus CLI makes it
// (models.mjs in fw-ai-external/nexus-cli): auto, and for a plan that lets
// a model be chosen, the coding models of /v1/serverless/models with their
// faster and cheaper modes.

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"slices"
	"strings"

	"github.com/yetone/magpie/internal/catalog"
)

const nexusAPI = "https://api.fireworks.ai"

// IsNexus says p is Fireworks Nexus at Fireworks itself. Moved to a relay's
// address it isn't: the key is the relay's, and Fireworks isn't asked with it.
func (p Provider) IsNexus() bool {
	return p.Preset == "fireworks-nexus" && p.Account == nil &&
		p.Host() == "api.fireworks.ai" &&
		!slices.ContainsFunc([]string{p.Chat, p.Responses, p.Anthropic}, func(u string) bool {
			return u != "" && HostOf(u) != "api.fireworks.ai"
		})
}

// nexusModels is what p's key may use: auto alone on a plan held to it.
func (p Provider) nexusModels(ctx context.Context) ([]catalog.Model, error) {
	auto := p.planModels(nil)
	account, err := nexusAccount(ctx, p.Key)
	if err != nil {
		return nil, err
	}
	chooses, err := nexusChooses(ctx, p.Key, account)
	if err != nil {
		return nil, err
	}
	if !chooses {
		return auto, nil
	}
	rows, err := nexusServerless(ctx, p.Key)
	if err != nil {
		return nil, err
	}
	b, err := json.Marshal(map[string]any{"data": nexusRows(rows)})
	if err != nil {
		return nil, err
	}
	ms, _, _, err := catalog.ReadPage(nexusAPI+"/v1/serverless/models", b, nil)
	if err != nil {
		return nil, err
	}
	return append(auto, ms...), nil
}

// nexusAccount asks whose key this is, the account the Nexus CLI asks its
// plan with. The account is not kept in an error: it can hold the start of
// the user's email.
func nexusAccount(ctx context.Context, key string) (string, error) {
	head, _, status, err := nexusGet(ctx, key, "/verifyApiKey")
	if err != nil {
		return "", err
	}
	account := strings.TrimPrefix(strings.TrimSpace(head.Get("x-fireworks-account-id")), "accounts/")
	if status != http.StatusOK || account == "" {
		return "", nexusRefused(status)
	}
	return account, nil
}

// nexusChooses says whether account's plan lets a model be named. Pro and
// Team take only auto, and answer 403 to any other, unless the plan says
// allowModelChoice; an Enterprise account, and one on no plan, may name any.
func nexusChooses(ctx context.Context, key, account string) (bool, error) {
	_, b, status, err := nexusGet(ctx, key, "/v1/accounts/"+url.PathEscape(account)+"/nexusPlans")
	if err != nil {
		return false, err
	}
	if nexusDenied(status) {
		return true, nil
	}
	type plan struct {
		Tier             string `json:"tier"`
		State            string `json:"state"`
		AllowModelChoice bool   `json:"allowModelChoice"`
	}
	var r struct {
		NexusPlans []plan `json:"nexusPlans"`
	}
	if status != http.StatusOK || json.Unmarshal(b, &r) != nil {
		return false, nexusRefused(status)
	}
	if len(r.NexusPlans) == 0 {
		return true, nil
	}
	// the plan in force, or the last one there was
	in := r.NexusPlans[0]
	for _, p := range r.NexusPlans {
		if p.State != "ENDED" {
			in = p
			break
		}
	}
	if in.Tier != "PRO" && in.Tier != "TEAMS" {
		return true, nil
	}
	return in.AllowModelChoice && (in.State == "ACTIVE" || in.State == "CANCELING"), nil
}

func nexusDenied(status int) bool {
	return status == http.StatusForbidden || status == http.StatusNotFound
}

// nexusRefused is a reply that told nothing, without its words, which name
// the account.
func nexusRefused(status int) error {
	if status == http.StatusOK {
		return errors.New("fireworks: a reply that can't be read")
	}
	return fmt.Errorf("fireworks: HTTP %d", status)
}

// nexusGet asks Fireworks' API for path with key. Its error is without the
// URL, which names the account and may hold the email.
func nexusGet(ctx context.Context, key, path string) (http.Header, []byte, int, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, nexusAPI+path, nil)
	if err != nil {
		return nil, nil, 0, errors.New("fireworks: not an address")
	}
	req.Header.Set("Authorization", "Bearer "+key)
	req.Header.Set("Accept", "application/json")
	res, err := Keyed(http.DefaultClient).Do(req)
	for ue := (*url.Error)(nil); errors.As(err, &ue); {
		err = ue.Err
	}
	if err != nil {
		return nil, nil, 0, err
	}
	defer res.Body.Close()
	b, err := io.ReadAll(io.LimitReader(res.Body, 8<<20))
	return res.Header, b, res.StatusCode, err
}

// nexusServerlessRow is a row of /v1/serverless/models: a model in one
// mode. The name is the model's id; a mode other than standard is asked
// for by its usage_identifier.
type nexusServerlessRow struct {
	ID       string   `json:"id"`
	Name     string   `json:"name"`
	Label    string   `json:"display_name"`
	Mode     string   `json:"serverless_mode"`
	UsageID  string   `json:"usage_identifier"`
	UseCases []string `json:"use_cases"`
	whole    map[string]any
}

func (r *nexusServerlessRow) UnmarshalJSON(b []byte) error {
	type plain nexusServerlessRow
	return errors.Join(json.Unmarshal(b, (*plain)(r)), json.Unmarshal(b, &r.whole))
}

func (r nexusServerlessRow) model() string { return cmp.Or(r.Name, r.ID) }
func (r nexusServerlessRow) coding() bool  { return slices.Contains(r.UseCases, "coding") }

// nexusServerless reads the whole list: half of it would take away models
// the user picked.
func nexusServerless(ctx context.Context, key string) ([]nexusServerlessRow, error) {
	var rows []nexusServerlessRow
	path := "/v1/serverless/models"
	for range 20 {
		_, b, status, err := nexusGet(ctx, key, path)
		if err != nil {
			return nil, err
		}
		var r struct {
			Data  []nexusServerlessRow `json:"data"`
			Next  string               `json:"nextPageToken"`
			Snake string               `json:"next_page_token"`
		}
		if status != http.StatusOK || json.Unmarshal(b, &r) != nil {
			return nil, nexusRefused(status)
		}
		rows = append(rows, r.Data...)
		next := cmp.Or(r.Next, r.Snake)
		if next == "" {
			return rows, nil
		}
		path = "/v1/serverless/models?pageToken=" + url.QueryEscape(next)
	}
	return nil, errors.New("fireworks: the model list has no end")
}

var nexusModes = map[string]string{"ultrafast": "Ultra-fast", "fast": "Fast", "flex": "Flex"}

// nexusRows are the rows to list, each under the id it is asked for by, and
// a mode's named after it: "GLM 5.3 (Fast)". Left out are Spot, which
// Fireworks refuses (403) to accounts below its Tier 3, Priority, which is
// asked for with the model's own id and a service_tier, and a model not
// tagged for coding. No Flex row is tagged, so a mode goes by its model's.
func nexusRows(rows []nexusServerlessRow) []map[string]any {
	tagged, coding := false, map[string]bool{}
	for _, r := range rows {
		tagged = tagged || len(r.UseCases) > 0
		coding[r.model()] = coding[r.model()] || r.coding()
	}
	out, seen := []map[string]any{}, map[string]bool{"auto": true}
	for _, r := range rows {
		base := r.model()
		if base == "" || lastPart(base) == "auto" {
			continue // auto is already first, with its documented facts
		}
		id, name := base, cmp.Or(r.Label, lastPart(base))
		if r.Mode != "" && r.Mode != "standard" {
			id, name = r.UsageID, name+" ("+cmp.Or(nexusModes[r.Mode], r.Mode)+")"
		}
		if r.Mode == "priority" || strings.HasSuffix(r.Mode, "spot") || seen[id] || id == "" ||
			tagged && !r.coding() && (len(r.UseCases) > 0 || !coding[base]) {
			continue
		}
		seen[id] = true
		if r.whole == nil {
			r.whole = map[string]any{}
		}
		r.whole["id"], r.whole["name"], r.whole["display_name"] = id, name, name
		if r.whole["supports_images"] == nil {
			r.whole["supports_images"] = r.whole["supports_image_input"]
		}
		out = append(out, r.whole)
	}
	return out
}
