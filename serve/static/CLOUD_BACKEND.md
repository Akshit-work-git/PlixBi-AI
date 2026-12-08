# Optional Cloud boost

PlixBi remains local-first. The browser sends no chat prompt to this server unless the user explicitly enables **Cloud boost** in Settings.

## Contract

- `GET /health` returns `{ "mode": "model" }` only when Cloud boost is enabled and all provider variables exist. Otherwise it returns `{ "mode": "local" }`.
- `POST /v1/chat/completions` accepts OpenAI-compatible `messages`, `stream: true`, `max_tokens`, `temperature`, `frequency_penalty`, and `presence_penalty`.
- A successful response is OpenAI-compatible server-sent events ending in `data: [DONE]`.
- Failures use a small JSON body such as `{ "error": "cloud_unavailable" }`. Prompts are never written to application logs.

## Vercel environment variables

Set these for Production (and Preview if wanted):

- `CLOUD_LLM_ENABLED=true`
- `CLOUD_LLM_API_KEY=<provider secret>`
- `CLOUD_LLM_BASE_URL=https://api.openai.com/v1` (or another OpenAI-compatible `/v1` base)
- `CLOUD_LLM_MODEL=<provider model id>`
- `CLOUD_LLM_PROVIDER=<short provider name>` (documentation/operations label)
- `PLIXBI_SITE_ORIGIN=https://your-plixbi-domain.example`

Redeploy after changing environment variables. Never place provider keys in `plixbi-config.js` or any browser file.

Vercel serverless functions are suitable for proxying to a hosted provider. They are not suitable for a long-running GPU model process. Host a self-managed GPU model on a separate service, expose this same OpenAI-compatible contract, and set `CLOUD_LLM_BASE_URL` to it.
