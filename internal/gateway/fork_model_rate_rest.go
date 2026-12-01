package gateway

import "github.com/yetone/magpie/internal/lazyre"

// modelRateLimitWords matches a 429 rate-limit refusal explicitly scoped to
// the requested model without naming its id (e.g. GitHub Copilot's
// "Your organization has exceeded its rate limit for this model. Please try
// again later."). Its rest, backoff ladder, and sink belong to that model
// alone so sibling models on the same account stay available in routing groups.
var modelRateLimitWords = lazyre.New(`(?i)\brate[\s-]+limits?(?:\s+(?:reached|exceeded))?\s+(?:for|on)\s+this\s+model\b`)

func thisModelRateLimited(c candidate, why string, body []byte) bool {
	return why == failRate && c.model != "" && modelRateLimitWords.Match(wordsOf(body))
}
