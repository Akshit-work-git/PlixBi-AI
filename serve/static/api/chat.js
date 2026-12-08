'use strict';

const { configured, cors, rateLimit, providerUrl } = require('./_shared');

const MAX_BODY_BYTES = 64 * 1024;
const MAX_MESSAGES = 24;
const TIMEOUT_MS = 28_000;

function fail(res, status, error) {
  if (res.headersSent) return res.end();
  res.statusCode = status;
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.end(JSON.stringify({ error }));
}

function safeBody(body) {
  const raw = typeof body === 'string' ? body : JSON.stringify(body || {});
  if (Buffer.byteLength(raw, 'utf8') > MAX_BODY_BYTES) throw new Error('request_too_large');
  const parsed = typeof body === 'string' ? JSON.parse(body) : body;
  if (!parsed || !Array.isArray(parsed.messages) || !parsed.messages.length) throw new Error('invalid_messages');
  const messages = parsed.messages.slice(-MAX_MESSAGES).map(message => {
    const role = ['system', 'user', 'assistant'].includes(message?.role) ? message.role : null;
    const content = typeof message?.content === 'string' ? message.content.slice(0, 12_000) : null;
    if (!role || content === null) throw new Error('invalid_messages');
    return { role, content };
  });
  return {
    model: process.env.CLOUD_LLM_MODEL,
    messages,
    stream: true,
    max_tokens: Math.min(1600, Math.max(32, Number(parsed.max_tokens) || 600)),
    temperature: Math.min(1, Math.max(0, Number(parsed.temperature) || 0.2)),
    frequency_penalty: Math.min(2, Math.max(-2, Number(parsed.frequency_penalty) || 0)),
    presence_penalty: Math.min(2, Math.max(-2, Number(parsed.presence_penalty) || 0))
  };
}

module.exports = async function chat(req, res) {
  if (!cors(req, res)) return;
  if (req.method === 'OPTIONS') {
    res.statusCode = 204;
    return res.end();
  }
  if (req.method !== 'POST') return fail(res, 405, 'method_not_allowed');
  if (!configured()) return fail(res, 503, 'cloud_unavailable');
  if (!rateLimit(req)) return fail(res, 429, 'rate_limited');

  let payload;
  try {
    payload = safeBody(req.body);
  } catch (error) {
    return fail(res, error.message === 'request_too_large' ? 413 : 400, error.message || 'invalid_request');
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  try {
    const upstream = await fetch(providerUrl(), {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${process.env.CLOUD_LLM_API_KEY}`,
        'Content-Type': 'application/json'
      },
      body: JSON.stringify(payload),
      signal: controller.signal
    });
    if (!upstream.ok || !upstream.body) return fail(res, 502, 'provider_unavailable');
    res.statusCode = 200;
    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');
    const reader = upstream.body.getReader();
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      res.write(Buffer.from(value));
    }
    res.end();
  } catch {
    fail(res, 502, 'cloud_unavailable');
  } finally {
    clearTimeout(timer);
  }
};
