import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import path from 'node:path';

const require = createRequire(import.meta.url);
const ROOT = path.resolve(import.meta.dirname, '..', 'serve', 'static');
const health = require(path.join(ROOT, 'api', 'health.js'));
const chat = require(path.join(ROOT, 'api', 'chat.js'));
const ORIGIN = 'https://plixbi-ai.akshitpruthi3.chatgpt.site';

function response() {
  return {
    statusCode: 200,
    headers: {},
    chunks: [],
    headersSent: false,
    setHeader(name, value) { this.headers[name.toLowerCase()] = value; },
    write(value) { this.headersSent = true; this.chunks.push(Buffer.from(value)); },
    end(value) { if (value) this.chunks.push(Buffer.from(value)); this.ended = true; },
    text() { return Buffer.concat(this.chunks).toString('utf8'); }
  };
}

function request(method, body) {
  return { method, body, headers: { origin: ORIGIN, 'x-forwarded-for': `127.0.0.${Math.floor(Math.random() * 200) + 1}` }, socket: { remoteAddress: '127.0.0.1' } };
}

function clearEnv() {
  for (const name of ['CLOUD_LLM_ENABLED', 'CLOUD_LLM_API_KEY', 'CLOUD_LLM_BASE_URL', 'CLOUD_LLM_MODEL', 'CLOUD_LLM_PROVIDER']) delete process.env[name];
}

clearEnv();
let res = response();
health(request('GET'), res);
assert.equal(res.statusCode, 200);
assert.deepEqual(JSON.parse(res.text()), { mode: 'local' });

process.env.CLOUD_LLM_ENABLED = 'true';
process.env.CLOUD_LLM_API_KEY = 'test-only-provider-key';
process.env.CLOUD_LLM_BASE_URL = 'https://provider.invalid/v1';
process.env.CLOUD_LLM_MODEL = 'test-model';
process.env.CLOUD_LLM_PROVIDER = 'test';
res = response();
health(request('GET'), res);
assert.deepEqual(JSON.parse(res.text()), { mode: 'model' });

const originalFetch = global.fetch;
let upstream;
global.fetch = async (url, options) => {
  upstream = { url, options, parsed: JSON.parse(options.body) };
  return new Response('data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n', {
    status: 200,
    headers: { 'content-type': 'text/event-stream' }
  });
};

res = response();
await chat(request('POST', {
  messages: [{ role: 'user', content: 'private test prompt' }],
  stream: true,
  temperature: 0.7,
  max_tokens: 120
}), res);
assert.equal(res.statusCode, 200);
assert.match(res.text(), /data: \[DONE\]/);
assert.equal(upstream.url, 'https://provider.invalid/v1/chat/completions');
assert.equal(upstream.options.headers.Authorization, 'Bearer test-only-provider-key');
assert.equal(upstream.parsed.model, 'test-model');
assert.equal(upstream.parsed.messages[0].content, 'private test prompt');

res = response();
await chat(request('POST', { messages: [{ role: 'user', content: 'x'.repeat(70_000) }] }), res);
assert.equal(res.statusCode, 413);
assert.deepEqual(JSON.parse(res.text()), { error: 'request_too_large' });

global.fetch = originalFetch;
clearEnv();
console.log(JSON.stringify({ passed: 4, failed: 0, tests: ['health local', 'health model', 'SSE proxy', 'size limit'] }, null, 2));
