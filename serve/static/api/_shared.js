'use strict';

const DEFAULT_ORIGIN = 'https://plixbi-ai.akshitpruthi3.chatgpt.site';
const rateBuckets = new Map();

function configured() {
  return process.env.CLOUD_LLM_ENABLED === 'true' &&
    Boolean(process.env.CLOUD_LLM_API_KEY) &&
    Boolean(process.env.CLOUD_LLM_BASE_URL) &&
    Boolean(process.env.CLOUD_LLM_MODEL);
}

function cors(req, res) {
  const allowed = process.env.PLIXBI_SITE_ORIGIN || DEFAULT_ORIGIN;
  const origin = req.headers.origin;
  if (origin && origin !== allowed) {
    res.statusCode = 403;
    res.setHeader('Content-Type', 'application/json; charset=utf-8');
    res.end(JSON.stringify({ error: 'origin_not_allowed' }));
    return false;
  }
  res.setHeader('Access-Control-Allow-Origin', allowed);
  res.setHeader('Vary', 'Origin');
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
  res.setHeader('Access-Control-Max-Age', '600');
  return true;
}

function clientIp(req) {
  return String(req.headers['x-forwarded-for'] || req.socket?.remoteAddress || 'unknown')
    .split(',')[0].trim();
}

function rateLimit(req, limit = 20, windowMs = 60_000) {
  const now = Date.now();
  const key = clientIp(req);
  const current = rateBuckets.get(key);
  if (!current || current.resetAt <= now) {
    rateBuckets.set(key, { count: 1, resetAt: now + windowMs });
    return true;
  }
  current.count += 1;
  if (rateBuckets.size > 5_000) {
    for (const [ip, bucket] of rateBuckets) if (bucket.resetAt <= now) rateBuckets.delete(ip);
  }
  return current.count <= limit;
}

function providerUrl() {
  return `${process.env.CLOUD_LLM_BASE_URL.replace(/\/$/, '')}/chat/completions`;
}

module.exports = { configured, cors, rateLimit, providerUrl };
