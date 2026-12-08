import { createHash } from 'node:crypto';
import { spawn } from 'node:child_process';
import { createServer } from 'node:http';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync, mkdirSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

const ROOT = path.resolve(import.meta.dirname, '..', 'serve', 'static');
const ARTIFACTS = path.resolve(import.meta.dirname, 'artifacts');
mkdirSync(ARTIFACTS, { recursive: true });

const EDGE_CANDIDATES = [
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
  'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe'
];
const EDGE = EDGE_CANDIDATES.find(existsSync);
if (!EDGE) throw new Error('Chrome or Edge was not found');

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const mime = file => file.endsWith('.html') ? 'text/html; charset=utf-8'
  : file.endsWith('.js') || file.endsWith('.mjs') ? 'text/javascript; charset=utf-8'
    : file.endsWith('.json') ? 'application/json'
      : file.endsWith('.png') ? 'image/png'
        : file.endsWith('.webp') ? 'image/webp'
          : file.endsWith('.svg') ? 'image/svg+xml'
            : 'application/octet-stream';

async function startStaticServer(options = {}) {
  const requests = [];
  const server = createServer(async (request, response) => {
    const pathname = decodeURIComponent(new URL(request.url, 'http://localhost').pathname);
    requests.push({ method: request.method, pathname });
    if (pathname === '/health' && options.cloud) {
      response.writeHead(200, { 'content-type': 'application/json', 'cache-control': 'no-store' });
      response.end(JSON.stringify({ mode: 'model' }));
      return;
    }
    if (pathname === '/v1/chat/completions' && options.cloud) {
      if (options.cloud.fail) {
        response.writeHead(502, { 'content-type': 'application/json' });
        response.end(JSON.stringify({ error: 'cloud_unavailable' }));
        return;
      }
      response.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache' });
      response.write('data: {"choices":[{"delta":{"content":"Cloud "}}]}\n\n');
      response.write('data: {"choices":[{"delta":{"content":"reply"}}]}\n\n');
      response.end('data: [DONE]\n\n');
      return;
    }
    if (options.blockMaleRest && pathname === '/assets/male/rest.webp') {
      response.writeHead(404, { 'content-type': 'text/plain' });
      response.end('blocked for fallback test');
      return;
    }
    const delay = pathname === '/portrait-engine.js' ? options.delayEngine || 0
      : pathname === '/assets/male/rest.webp' ? options.delayMaleRest || 0 : 0;
    if (delay) await sleep(delay);
    const relative = pathname === '/' ? 'index.html' : pathname.slice(1);
    const file = path.resolve(ROOT, relative);
    if (!file.startsWith(ROOT) || !existsSync(file) || !statSync(file).isFile()) {
      response.writeHead(404, { 'content-type': 'text/plain' });
      response.end('not found');
      return;
    }
    response.writeHead(200, { 'content-type': mime(file), 'cache-control': 'no-store' });
    response.end(readFileSync(file));
  });
  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', resolve);
  });
  const port = server.address().port;
  return { server, url: `http://127.0.0.1:${port}`, requests, options };
}

class CDP {
  constructor(socket) {
    this.socket = socket;
    this.id = 0;
    this.pending = new Map();
    this.listeners = new Map();
    this.sessionId = null;
    this.closedReason = '';
    socket.onclose = event => { this.closedReason = `code=${event.code} reason=${event.reason}`; };
    socket.onmessage = async event => {
      const payload = typeof event.data === 'string' ? event.data
        : event.data instanceof ArrayBuffer ? Buffer.from(event.data).toString('utf8')
          : typeof event.data?.text === 'function' ? await event.data.text()
            : Buffer.from(event.data).toString('utf8');
      const message = JSON.parse(payload);
      if (message.id) {
        const pending = this.pending.get(message.id);
        if (!pending) return;
        this.pending.delete(message.id);
        clearTimeout(pending.timer);
        if (message.error) pending.reject(new Error(message.error.message));
        else pending.resolve(message.result);
        return;
      }
      for (const listener of this.listeners.get(message.method) || []) listener(message.params);
    };
  }
  static async connect(url) {
    const socket = new WebSocket(url);
    await new Promise((resolve, reject) => {
      socket.onopen = resolve;
      socket.onerror = reject;
    });
    return new CDP(socket);
  }
  send(method, params = {}, sessionId = this.sessionId) {
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`CDP timeout: ${method}; readyState=${this.socket.readyState}; ${this.closedReason}`));
      }, 15000);
      this.pending.set(id, { resolve, reject, timer });
      this.socket.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
    });
  }
  on(method, listener) {
    const list = this.listeners.get(method) || [];
    list.push(listener);
    this.listeners.set(method, list);
  }
  close() { this.socket.close(); }
}

async function launchBrowser(extraFlags = []) {
  const profile = mkdtempSync(path.join(tmpdir(), 'plixbi-edge-'));
  const child = spawn(EDGE, [
    '--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`,
    '--remote-allow-origins=*', '--no-first-run', '--no-default-browser-check', '--disable-background-networking',
    '--no-sandbox', '--disable-dev-shm-usage', '--enable-webgl', '--ignore-gpu-blocklist',
    '--enable-precise-memory-info', '--js-flags=--expose-gc', '--window-size=1440,900',
    ...extraFlags, 'about:blank'
  ], { stdio: ['ignore', 'ignore', 'ignore'], windowsHide: true });
  const portFile = path.join(profile, 'DevToolsActivePort');
  for (let i = 0; i < 160 && !existsSync(portFile); i++) await sleep(50);
  if (!existsSync(portFile)) throw new Error('Browser DevTools port did not start');
  const [port, browserPath] = readFileSync(portFile, 'utf8').trim().split(/\r?\n/);
  const cdp = await CDP.connect(`ws://127.0.0.1:${port}${browserPath}`);
  const { targetId } = await cdp.send('Target.createTarget', { url: 'about:blank' }, null);
  const attached = await cdp.send('Target.attachToTarget', { targetId, flatten: true }, null);
  cdp.sessionId = attached.sessionId;
  await Promise.all([
    cdp.send('Page.enable'), cdp.send('Runtime.enable'), cdp.send('Log.enable'), cdp.send('Network.enable')
  ]);
  const close = async () => {
    try { await Promise.race([cdp.send('Browser.close', {}, null), sleep(1000)]); } catch {}
    cdp.close();
    await sleep(150);
    if (!child.killed) child.kill();
    try { rmSync(profile, { recursive: true, force: true }); } catch {}
  };
  return { cdp, close };
}

async function evaluate(cdp, expression) {
  const result = await cdp.send('Runtime.evaluate', {
    expression, awaitPromise: true, returnByValue: true, userGesture: true
  });
  if (result.exceptionDetails) throw new Error(result.exceptionDetails.text || 'Browser evaluation failed');
  return result.result.value;
}

async function waitFor(cdp, expression, timeout = 10000, interval = 50) {
  const started = Date.now();
  let last;
  while (Date.now() - started < timeout) {
    try { last = await evaluate(cdp, expression); } catch {}
    if (last) return last;
    await sleep(interval);
  }
  throw new Error(`Timed out waiting for: ${expression}; last=${JSON.stringify(last)}`);
}

async function navigate(cdp, url) {
  const before = await evaluate(cdp, 'performance.timeOrigin');
  const result = await cdp.send('Page.navigate', { url });
  if (result.errorText) throw new Error(`Navigation failed: ${result.errorText}`);
  await waitFor(cdp, `performance.timeOrigin !== ${before} && document.readyState !== "loading"`, 15000);
}

async function reload(cdp) {
  const before = await evaluate(cdp, 'performance.timeOrigin');
  await cdp.send('Page.reload', { ignoreCache: true });
  await waitFor(cdp, `performance.timeOrigin !== ${before} && document.readyState !== "loading"`, 15000);
}

async function setViewport(cdp, width, height, mobile = false) {
  await cdp.send('Emulation.setDeviceMetricsOverride', {
    width, height, deviceScaleFactor: 1, mobile, screenWidth: width, screenHeight: height
  });
}

async function mouse(cdp, type, x, y, button = 'none', buttons = 0) {
  await cdp.send('Input.dispatchMouseEvent', { type, x, y, button, buttons, clickCount: type === 'mousePressed' || type === 'mouseReleased' ? 1 : 0 });
}

async function clickAt(cdp, x, y) {
  await mouse(cdp, 'mouseMoved', x, y);
  await mouse(cdp, 'mousePressed', x, y, 'left', 1);
  await mouse(cdp, 'mouseReleased', x, y, 'left', 0);
}

async function screenshot(cdp, name) {
  const result = await cdp.send('Page.captureScreenshot', { format: 'png', fromSurface: true });
  const file = path.join(ARTIFACTS, name);
  writeFileSync(file, Buffer.from(result.data, 'base64'));
  return file;
}

const debugExpression = 'window.__plixbiPortraitEngine?.debug?.() || null';
const headBoundsExpression = `(${debugExpression})?.headBounds || null`;

async function run() {
  const normal = await startStaticServer();
  const slow = await startStaticServer({ delayEngine: 700, delayMaleRest: 700 });
  const blocked = await startStaticServer({ blockMaleRest: true });
  const cloud = await startStaticServer({ cloud: { fail: false } });
  const results = [];
  const record = (name, pass, details) => results.push({ name, pass: Boolean(pass), details });
  let browser, noWebgl;
  try {
    console.log('[avatar-test] launching WebGL browser');
    browser = await launchBrowser();
    const { cdp } = browser;
    const errors = [];
    cdp.on('Runtime.exceptionThrown', event => errors.push(`exception: ${event.exceptionDetails?.text || 'unknown'}`));
    cdp.on('Runtime.consoleAPICalled', event => { if (['error', 'assert'].includes(event.type)) errors.push(`console: ${event.args?.map(arg => arg.value || arg.description).join(' ')}`); });
    cdp.on('Log.entryAdded', event => { if (event.entry?.level === 'error' && !/favicon\.ico/.test(event.entry.text || '')) errors.push(`log: ${event.entry.text}`); });
    await setViewport(cdp, 1440, 900);

    console.log('[avatar-test] a fresh female');
    await navigate(cdp, normal.url);
    await evaluate(cdp, 'localStorage.clear()');
    const freshErrorStart = errors.length;
    await reload(cdp);
    try { await waitFor(cdp, 'document.getElementById("portraitStatus")?.textContent === "Female AI · live"', 15000); }
    catch (error) {
      console.error('[avatar-test] fresh-load diagnostics', await evaluate(cdp, `({status:document.getElementById('portraitStatus')?.textContent,ready:document.readyState,engine:!!window.__plixbiPortraitEngine,scripts:[...document.scripts].map(s=>s.src||'inline'),body:document.body?.dataset})`), errors);
      throw error;
    }
    const fresh = await evaluate(cdp, `(() => ({webgl:!!document.getElementById('faceGl')?.getContext('webgl'),debug:${debugExpression},scripts:document.querySelectorAll('script[data-avatar-engine-file="portrait-engine.js"]').length,canvasReady:document.getElementById('faceGl')?.classList.contains('ready')}))()`);
    const freshConsole = errors.slice(freshErrorStart);
    const freshAppErrors = freshConsole.filter(entry => !entry.includes('ERR_NETWORK_ACCESS_DENIED'));
    record('a. Fresh female load', fresh.webgl && fresh.debug?.avatar === 'female' && fresh.debug?.ready && fresh.scripts === 1 && fresh.canvasReady && freshAppErrors.length === 0, { ...fresh, consoleErrors: freshConsole, appErrors: freshAppErrors });

    console.log('[avatar-test] b-c male switch and saved reload');
    const navOrigin = await evaluate(cdp, 'performance.timeOrigin');
    const maleStart = Date.now();
    const maleClick = await evaluate(cdp, `(() => {const b=document.querySelector('[data-avatar-choice="male"]'),before=document.getElementById('portraitStatus')?.textContent,setter=typeof window.__plixbiSetAvatar;b.click();return{before,after:document.getElementById('portraitStatus')?.textContent,setter,disabled:b.disabled,connected:b.isConnected,html:b.outerHTML}})()`);
    try { await waitFor(cdp, 'document.getElementById("portraitStatus")?.textContent === "Male AI · live"', 5000); }
    catch (error) {
      console.error('[avatar-test] male-switch diagnostics', maleClick, await evaluate(cdp, `(async()=>({status:document.getElementById('portraitStatus')?.textContent,avatar:document.getElementById('magnetWrap')?.dataset.avatar,debug:${debugExpression},engine:!!window.__plixbiPortraitEngine,sourceHasSetter:(await (await fetch('avatar-control.js?v=2')).text()).includes('__plixbiSetAvatar')}))()`), errors);
      throw error;
    }
    const maleMs = Date.now() - maleStart;
    const male = await evaluate(cdp, `(() => ({debug:${debugExpression},scripts:document.querySelectorAll('script[data-avatar-engine-file="portrait-engine.js"]').length,canvases:document.querySelectorAll('#faceGl').length,navSame:performance.timeOrigin===${navOrigin},fallbackVisible:getComputedStyle(document.getElementById('maleAvatar')).display}))()`);
    record('b. Male switch under one second', maleMs <= 1100 && male.debug?.avatar === 'male' && male.debug?.ready && male.scripts === 1 && male.canvases === 1 && male.navSame, { milliseconds: maleMs, ...male });

    await evaluate(cdp, `localStorage.setItem('plixbi.avatar','male')`);
    await reload(cdp);
    await waitFor(cdp, 'document.getElementById("portraitStatus")?.textContent === "Male AI · live"', 10000);
    const savedMale = await evaluate(cdp, `(() => ({status:document.getElementById('portraitStatus').textContent,debug:${debugExpression},saved:localStorage.getItem('plixbi.avatar')}))()`);
    record('c. Reload with saved male', savedMale.saved === 'male' && savedMale.status === 'Male AI · live' && savedMale.debug?.avatar === 'male' && savedMale.debug?.ready, savedMale);

    console.log('[avatar-test] d rapid switches');
    await evaluate(cdp, 'window.__engineIdentity = window.__plixbiPortraitEngine; if(globalThis.gc)gc()');
    const heapBefore = await evaluate(cdp, 'performance.memory?.usedJSHeapSize || 0');
    await evaluate(cdp, `(() => {const f=document.querySelector('[data-avatar-choice="female"]'),m=document.querySelector('[data-avatar-choice="male"]'); for(let i=0;i<5;i++){f.click();m.click();}})()`);
    await waitFor(cdp, 'document.getElementById("portraitStatus")?.textContent === "Male AI · live"', 8000);
    await sleep(1200);
    await evaluate(cdp, 'if(globalThis.gc)gc()');
    const rapid = await evaluate(cdp, `(() => ({status:document.getElementById('portraitStatus').textContent,debug:${debugExpression},same:window.__engineIdentity===window.__plixbiPortraitEngine,scripts:document.querySelectorAll('script[data-avatar-engine-file="portrait-engine.js"]').length,canvases:document.querySelectorAll('#faceGl').length,heap:performance.memory?.usedJSHeapSize||0}))()`);
    const heapDelta = rapid.heap - heapBefore;
    const maleFrames = new Set(['rest','closed','half','left','right','up','down','upright','downleft','downright','ene','nne','nnw','wnw','wsw','ssw','sse','ese','pink','blue','blonde','grin','puff','raised']);
    record('d. Rapid switching ×10', rapid.status === 'Male AI · live' && rapid.debug?.avatar === 'male' && rapid.same && rapid.scripts === 1 && rapid.canvases === 1 && rapid.debug.textures <= 24 && maleFrames.has(rapid.debug.face) && heapDelta < 5_000_000, { ...rapid, heapBefore, heapDelta });

    console.log('[avatar-test] e-f interactions and expressions');
    await waitFor(cdp, `(${debugExpression})?.textures >= 20`, 15000);
    const wrapRect = await evaluate(cdp, `(() => {const r=document.getElementById('magnetWrap').getBoundingClientRect();return {left:r.left,top:r.top,width:r.width,height:r.height}})()`);
    await mouse(cdp, 'mouseMoved', wrapRect.left + wrapRect.width * .36, wrapRect.top + wrapRect.height * .46);
    await sleep(160);
    const eyeLeft = (await evaluate(cdp, debugExpression)).eye;
    await mouse(cdp, 'mouseMoved', wrapRect.left + wrapRect.width * .64, wrapRect.top + wrapRect.height * .46);
    await sleep(160);
    const eyeRight = (await evaluate(cdp, debugExpression)).eye;
    await mouse(cdp, 'mouseMoved', 2, 2);
    await sleep(100);
    const blinkSeen = new Set();
    let closedStarted = null, closedDuration = null;
    const blinkDeadline = Date.now() + 12000;
    while (Date.now() < blinkDeadline && closedDuration === null) {
      const eye = (await evaluate(cdp, debugExpression)).eye;
      blinkSeen.add(eye);
      if (eye === 'closed' && closedStarted === null) closedStarted = performance.now();
      if (closedStarted !== null && eye !== 'closed') closedDuration = performance.now() - closedStarted;
      await sleep(8);
    }
    const hairStates = [];
    const hairX = wrapRect.left + wrapRect.width * .5, hairY = wrapRect.top + wrapRect.height * .16;
    for (let i = 0; i < 4; i++) { await clickAt(cdp, hairX, hairY); await sleep(180); hairStates.push((await evaluate(cdp, debugExpression)).hairIndex); }
    const energyBefore = (await evaluate(cdp, debugExpression)).motionEnergy;
    const dragX = wrapRect.left + wrapRect.width * .5, dragY = wrapRect.top + wrapRect.height * .52;
    await mouse(cdp, 'mouseMoved', dragX, dragY);
    await mouse(cdp, 'mousePressed', dragX, dragY, 'left', 1);
    await mouse(cdp, 'mouseMoved', dragX + 55, dragY + 28, 'left', 1);
    await mouse(cdp, 'mouseReleased', dragX + 55, dragY + 28, 'left', 0);
    await sleep(80);
    const energyAfter = (await evaluate(cdp, debugExpression)).motionEnergy;
    record('e. Male interaction parity', eyeLeft !== eyeRight && blinkSeen.has('closed') && closedDuration !== null && closedDuration < 300 && JSON.stringify(hairStates) === '[0,1,2,-1]' && energyAfter > energyBefore, { eyeLeft, eyeRight, blinkStates: [...blinkSeen], closedDurationMs: closedDuration, hairStates, energyBefore, energyAfter });

    await evaluate(cdp, `window.dispatchEvent(new CustomEvent('plixbi-ai-state',{detail:{level:'high',state:'speaking'}}))`);
    const mouthFrames = new Set();
    for (let i = 0; i < 12; i++) { mouthFrames.add((await evaluate(cdp, debugExpression)).face); await sleep(90); }
    await evaluate(cdp, `window.dispatchEvent(new CustomEvent('plixbi-ai-state',{detail:{level:'medium',state:'thinking'}}))`);
    await waitFor(cdp, `(${debugExpression})?.face === 'raised'`, 1500);
    const thinking = await evaluate(cdp, debugExpression);
    record('f. Speaking and thinking expressions', mouthFrames.has('grin') && mouthFrames.has('puff') && thinking.face === 'raised', { mouthFrames: [...mouthFrames], thinking });

    console.log('[avatar-test] g states');
    const stateChecks = [];
    for (const avatar of ['female', 'male']) {
      await evaluate(cdp, `document.querySelector('[data-avatar-choice="${avatar}"]').click()`);
      await waitFor(cdp, `document.getElementById('portraitStatus')?.textContent === '${avatar === 'male' ? 'Male' : 'Female'} AI · live'`, 15000);
      for (const [level, state] of [['high','idle'],['medium','thinking'],['unsure','listening'],['high','speaking']]) {
        stateChecks.push(await evaluate(cdp, `(() => {setTrustState('${level}','test','${state}'); const d=${debugExpression}; return {avatar:'${avatar}',level:'${level}',state:'${state}',engineAvatar:d.avatar,engineState:d.state,engineTrust:d.trust,wrapState:document.getElementById('magnetWrap').dataset.state,glow:getComputedStyle(document.getElementById('portraitStatus'),'::before').backgroundColor}})()`));
      }
    }
    record('g. Trust glow and state parity', stateChecks.every(item => item.avatar === item.engineAvatar && item.state === item.engineState && item.level === item.engineTrust && item.wrapState === item.state && item.glow !== 'rgba(0, 0, 0, 0)'), stateChecks);

    console.log('[avatar-test] h blocked male rest');
    await navigate(cdp, blocked.url);
    await evaluate(cdp, `localStorage.setItem('plixbi.avatar','male')`);
    const blockErrors = errors.length;
    await reload(cdp);
    await waitFor(cdp, 'document.getElementById("portraitStatus")?.textContent === "Male AI · fallback"', 5000);
    const blockedMale = await evaluate(cdp, `(() => ({status:document.getElementById('portraitStatus').textContent,klass:document.getElementById('magnetWrap').classList.contains('male-avatar-fallback'),display:getComputedStyle(document.getElementById('maleAvatar')).display,ready:${debugExpression}?.ready}))()`);
    const blockUnhandled = errors.slice(blockErrors).filter(message => /exception|Unhandled/i.test(message));
    record('h. Missing male rest fallback', blockedMale.status === 'Male AI · fallback' && blockedMale.klass && blockedMale.display === 'block' && blockedMale.ready?.ready === false && blockUnhandled.length === 0, { ...blockedMale, console: errors.slice(blockErrors), unhandled: blockUnhandled });

    console.log('[avatar-test] i mobile');
    await setViewport(cdp, 390, 844, true);
    await navigate(cdp, normal.url);
    await evaluate(cdp, `localStorage.setItem('plixbi.avatar','male')`);
    await reload(cdp);
    await waitFor(cdp, 'document.getElementById("portraitStatus")?.textContent === "Male AI · live"', 5000);
    await sleep(400);
    const mobileShot = await screenshot(cdp, 'avatar-mobile-male.png');
    const mobile = await evaluate(cdp, `(() => {const s=document.getElementById('portraitStatus').getBoundingClientRect(),b=document.querySelector('.avatar-switch').getBoundingClientRect(),h=${headBoundsExpression}; const overlap=(a,c)=>a.left<c.left+c.width&&a.left+a.width>c.left&&a.top<c.top+c.height&&a.top+a.height>c.top; return {status:{left:s.left,top:s.top,width:s.width,height:s.height},buttons:{left:b.left,top:b.top,width:b.width,height:b.height},head:h,statusButtonsOverlap:overlap(s,b),statusHairOverlap:h?overlap(s,h):null,viewport:{w:innerWidth,h:innerHeight},scrollWidth:document.documentElement.scrollWidth};})()`);
    record('i. Mobile 390 px layout', mobile.viewport.w === 390 && mobile.scrollWidth <= 390 && !mobile.statusButtonsOverlap && mobile.statusHairOverlap === false && mobile.buttons.left >= 0 && mobile.buttons.left + mobile.buttons.width <= 390 && mobile.buttons.top >= 0 && mobile.buttons.top + mobile.buttons.height <= mobile.viewport.h, { ...mobile, screenshot: mobileShot });

    console.log('[avatar-test] j chat pause');
    await setViewport(cdp, 1440, 900, false);
    await navigate(cdp, normal.url);
    await waitFor(cdp, 'document.getElementById("portraitStatus")?.textContent?.endsWith("live")', 10000);
    await sleep(250);
    const drawBefore = (await evaluate(cdp, debugExpression)).drawCount;
    await evaluate(cdp, `document.querySelector('[data-open-chat]').click()`);
    await sleep(650);
    const during = await evaluate(cdp, debugExpression);
    await evaluate(cdp, `document.querySelector('.close-chat').click()`);
    await sleep(650);
    const after = await evaluate(cdp, debugExpression);
    record('j. Chat pauses and resumes avatar', during.paused && during.drawCount - drawBefore <= 1 && !after.paused && after.drawCount > during.drawCount, { drawBefore, during, after });

    console.log('[product-test] instant routing and labels');
    await navigate(cdp, normal.url);
    const casualCases = await evaluate(cdp, `(() => {
      const prompts=['hello','thanks','नमस्ते','धन्यवाद','ਸਤ ਸ੍ਰੀ ਅਕਾਲ','ਧੰਨਵਾਦ','kaise ho','shukriya','Aaj mausam kaisa hai?','Recursion samjhao'];
      return prompts.map(prompt=>({prompt,route:window.__plixbiQA.routeForPrompt(prompt),first:window.__plixbiQA.instantAnswer(prompt),second:window.__plixbiQA.instantAnswer(prompt)}));
    })()`);
    const pure = casualCases.slice(0, 8), tasks = casualCases.slice(8);
    record('Casual routing: 10 prompts ×2', pure.every(item => item.route === 'instant' && item.first && item.second && item.first !== item.second) && tasks.every(item => item.route !== 'instant' && !item.first && !item.second), casualCases);
    const labels = await evaluate(cdp, `['hello','Aaj mausam kaisa hai?','Recursion samjhao'].map(prompt=>({prompt,route:window.__plixbiQA.routeForPrompt(prompt)}))`);
    record('Weather and recursion avoid instant path', labels[0].route === 'instant' && labels.slice(1).every(item => item.route === 'sourced' || item.route === 'model'), labels);

    console.log('[product-test] workflow controls');
    await cdp.send('Network.setBlockedURLs', { urls: ['*esm.run/@mlc-ai/web-llm*'] });
    await navigate(cdp, normal.url);
    await evaluate(cdp, `document.documentElement.style.scrollBehavior='auto';document.querySelector('[data-workflow-action="open"]').scrollIntoView({block:'center',behavior:'instant'})`);
    await sleep(80);
    const firstRect = await evaluate(cdp, `(() => {const q=document.querySelector('[data-workflow-action="open"]').getBoundingClientRect();return{x:q.left+q.width/2,y:q.top+q.height/2}})()`);
    await clickAt(cdp, firstRect.x, firstRect.y);
    const mouseOpen = await evaluate(cdp, `({open:document.getElementById('chatApp').classList.contains('open'),banner:document.getElementById('backendBanner').textContent})`);
    await evaluate(cdp, `document.getElementById('closeChat').click()`);
    await navigate(cdp, normal.url);
    await evaluate(cdp, `document.documentElement.style.scrollBehavior='auto';document.querySelector('[data-workflow-action="load"]').scrollIntoView({block:'center',behavior:'instant'})`);
    await sleep(80);
    await cdp.send('Page.bringToFront');
    await evaluate(cdp, `document.querySelector('[data-workflow-action="load"]').focus()`);
    await sleep(80);
    await cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Enter', code: 'Enter', text: '\r', unmodifiedText: '\r', windowsVirtualKeyCode: 13 });
    await cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 });
    await sleep(250);
    const keyboardLoad = await evaluate(cdp, `({open:document.getElementById('chatApp').classList.contains('open'),banner:document.getElementById('backendBanner').textContent})`);
    await navigate(cdp, normal.url);
    await setViewport(cdp, 390, 844, true);
    await cdp.send('Page.bringToFront');
    await sleep(300);
    await evaluate(cdp, `(() => {document.documentElement.style.scrollBehavior='auto';const b=document.querySelector('[data-workflow-action="start"]');scrollTo(0,b.getBoundingClientRect().top+scrollY-innerHeight/2+b.offsetHeight/2)})()`);
    await sleep(160);
    const thirdRect = await evaluate(cdp, `(() => {const b=document.querySelector('[data-workflow-action="start"]'),r=b.getBoundingClientRect();return{x:r.left+r.width/2,y:r.top+r.height/2,w:r.width,h:r.height}})()`);
    await cdp.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x: thirdRect.x, y: thirdRect.y, radiusX: 2, radiusY: 2, force: 1, id: 1 }] });
    await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
    await sleep(180);
    const touchStart = await evaluate(cdp, `({open:document.getElementById('chatApp').classList.contains('open'),value:document.getElementById('chatInput').value,focused:document.activeElement===document.getElementById('chatInput')})`);
    record('Workflow cards: mouse, keyboard, touch', mouseOpen.open && /Checking for an available model/.test(mouseOpen.banner) && keyboardLoad.open && !/Checking for an available model/.test(keyboardLoad.banner) && touchStart.open && touchStart.focused && touchStart.value === 'Help me make progress on: ' && thirdRect.h >= 44, { mouseOpen, keyboardLoad, touchStart, thirdRect });

    console.log('[product-test] optional cloud route');
    await setViewport(cdp, 1200, 800, false);
    await cdp.send('Network.setBlockedURLs', { urls: [] });
    await navigate(cdp, cloud.url);
    await evaluate(cdp, `openSettings()`);
    await waitFor(cdp, '!document.getElementById("cloudBoostToggle").disabled', 4000);
    const chatPostsBefore = cloud.requests.filter(item => item.pathname === '/v1/chat/completions').length;
    await sleep(150);
    const offState = await evaluate(cdp, `({checked:document.getElementById('cloudBoostToggle').checked,badge:document.getElementById('cloudBadge').classList.contains('active')})`);
    await evaluate(cdp, `document.getElementById('cloudBoostToggle').click()`);
    await waitFor(cdp, 'document.getElementById("cloudBadge").classList.contains("active")', 2000);
    await evaluate(cdp, `openChat(false);document.getElementById('chatInput').value='Write a tiny poem about loops';document.getElementById('chatInput').dispatchEvent(new Event('input'));document.getElementById('chatForm').requestSubmit()`);
    await waitFor(cdp, `[...document.querySelectorAll('.message.assistant .bubble')].some(node=>node.textContent.includes('Cloud reply'))`, 4000);
    const cloudState = await evaluate(cdp, `({badge:document.getElementById('cloudBadge').classList.contains('active'),reply:[...document.querySelectorAll('.message.assistant .bubble')].at(-1)?.textContent,chip:[...document.querySelectorAll('.message.assistant .confidence-chip')].at(-1)?.textContent})`);
    const chatPostsAfter = cloud.requests.filter(item => item.pathname === '/v1/chat/completions').length;
    record('Cloud boost: off by default, opt-in streaming', !offState.checked && !offState.badge && chatPostsBefore === 0 && cloudState.badge && cloudState.reply === 'Cloud reply' && cloudState.chip === 'Local model' && chatPostsAfter === 1, { offState, cloudState, chatPostsBefore, chatPostsAfter, requests: cloud.requests });

    console.log('[avatar-test] race loading');
    await navigate(cdp, slow.url);
    await evaluate(cdp, 'localStorage.clear()');
    await reload(cdp);
    await waitFor(cdp, `document.querySelector('script[data-avatar-engine-file="portrait-engine.js"]')`, 2000, 10);
    await evaluate(cdp, `document.querySelector('[data-avatar-choice="male"]').click()`);
    await sleep(850);
    const loadingMale = await evaluate(cdp, `(() => ({status:document.getElementById('portraitStatus').textContent,scripts:document.querySelectorAll('script[data-avatar-engine-file="portrait-engine.js"]').length,avatar:document.getElementById('magnetWrap').dataset.avatar,fallback:document.getElementById('magnetWrap').classList.contains('male-avatar-fallback'),still:getComputedStyle(document.getElementById('maleAvatar')).display}))()`);
    let raceWaitError = null;
    try { await waitFor(cdp, 'document.getElementById("portraitStatus")?.textContent === "Male AI · live"', 5000); }
    catch (error) { raceWaitError = error.message; }
    const raceFinal = await evaluate(cdp, `(() => ({status:document.getElementById('portraitStatus').textContent,scripts:document.querySelectorAll('script[data-avatar-engine-file="portrait-engine.js"]').length,debug:${debugExpression}}))()`);
    raceFinal.waitError = raceWaitError;
    record('Race: switch before first engine load', loadingMale.status === 'Male AI · loading' && loadingMale.scripts === 1 && loadingMale.avatar === 'male' && loadingMale.fallback && loadingMale.still === 'block' && raceFinal.status === 'Male AI · live' && raceFinal.scripts === 1 && raceFinal.debug?.avatar === 'male', { loadingMale, raceFinal });

    console.log('[avatar-test] framing screenshots');
    await setViewport(cdp, 1440, 900, false);
    await navigate(cdp, normal.url);
    await evaluate(cdp, `localStorage.setItem('plixbi.avatar','female')`);
    await reload(cdp);
    await waitFor(cdp, 'document.getElementById("portraitStatus")?.textContent === "Female AI · live"', 15000);
    await waitFor(cdp, `(${debugExpression})?.avatar === 'female' && (${debugExpression})?.ready && !!(${headBoundsExpression})`, 15000);
    await sleep(450);
    const femaleBounds = await evaluate(cdp, headBoundsExpression);
    const femaleShot = await screenshot(cdp, 'avatar-desktop-female.png');
    await evaluate(cdp, `document.querySelector('[data-avatar-choice="male"]').click()`);
    await waitFor(cdp, 'document.getElementById("portraitStatus")?.textContent === "Male AI · live"', 5000);
    await sleep(450);
    const maleBounds = await evaluate(cdp, headBoundsExpression);
    const maleShot = await screenshot(cdp, 'avatar-desktop-male.png');
    const sizeRatio = maleBounds && femaleBounds ? maleBounds.height / femaleBounds.height : null;
    const femaleCenter = femaleBounds ? {x:femaleBounds.left+femaleBounds.width/2,y:femaleBounds.top+femaleBounds.height/2} : null;
    const maleCenter = maleBounds ? {x:maleBounds.left+maleBounds.width/2,y:maleBounds.top+maleBounds.height/2} : null;
    const centerDelta = femaleCenter && maleCenter ? {x:maleCenter.x-femaleCenter.x,y:maleCenter.y-femaleCenter.y} : null;
    record('Framing: rendered head size and position', Boolean(femaleBounds && maleBounds && sizeRatio > .9 && sizeRatio < 1.1 && Math.abs(centerDelta.x) < 20 && Math.abs(centerDelta.y) < 20), { femaleBounds, maleBounds, sizeRatio, centerDelta, femaleShot, maleShot });

    console.log('[avatar-test] WebGL-disabled fallbacks');
    noWebgl = await launchBrowser(['--disable-webgl', '--disable-webgl2']);
    const wc = noWebgl.cdp, webglErrors = [];
    wc.on('Runtime.exceptionThrown', event => webglErrors.push(`exception: ${event.exceptionDetails?.text || 'unknown'}`));
    wc.on('Runtime.consoleAPICalled', event => { if (event.type === 'error') webglErrors.push(`console: ${event.args?.map(arg => arg.value || arg.description).join(' ')}`); });
    await setViewport(wc, 1200, 800);
    await navigate(wc, normal.url);
    const fallbacks = [];
    for (const avatar of ['female', 'male']) {
      await evaluate(wc, `localStorage.setItem('plixbi.avatar','${avatar}')`);
      await reload(wc);
      const label = avatar === 'male' ? 'Male' : 'Female';
      await waitFor(wc, `document.getElementById('portraitStatus')?.textContent === '${label} AI · fallback'`, 5000);
      fallbacks.push(await evaluate(wc, `(() => {const api=window.PlixBiAvatarEngines?.${avatar};return {avatar:'${avatar}',status:document.getElementById('portraitStatus').textContent,klass:document.getElementById('magnetWrap').classList.contains('${avatar}-avatar-fallback'),guard:!!window.__plixbiPortraitEngine,api:api&&['init','setState','setTrust','destroy'].every(k=>typeof api[k]==='function'),scripts:document.querySelectorAll('script[data-avatar-engine-file="portrait-engine.js"]').length}})()`));
    }
    const unexpectedWebgl = webglErrors.filter(message => /Unhandled|exception:/i.test(message));
    record('WebGL disabled: female and male fallbacks', fallbacks.every(item => item.status === `${item.avatar === 'male' ? 'Male' : 'Female'} AI · fallback` && item.klass && !item.guard && item.api && item.scripts === 1) && unexpectedWebgl.length === 0, { fallbacks, console: webglErrors, unhandled: unexpectedWebgl });

    const femaleRegex = /\b(?:female|zira|samantha|aria|sonia|heera|veena|priya|kajal)\b/i;
    const maleRegex = /\b(?:male|david|mark|guy|ravi|hemant|madhur|prabhat)\b/i;
    const voiceCases = ['Microsoft Female', 'English Female Voice', 'Microsoft Zira Desktop'].map(name => ({name,chosenForMale:maleRegex.test(name)&&!femaleRegex.test(name)}));
    const pitchSource = readFileSync(path.join(ROOT, 'index.html'), 'utf8').match(/function speakAnswer[\s\S]*?window\.speechSynthesis\.speak\(utterance\)}/)?.[0] || '';
    const matchedMalePitchOne = /selection\.pitchFallback \? \.88 : 1/.test(pitchSource);
    record('Voice regression', voiceCases.every(test => !test.chosenForMale) && matchedMalePitchOne, { voiceCases, matchedMalePitchOne });
    console.log('[avatar-test] closing browsers');
  } finally {
    if (noWebgl) await noWebgl.close();
    if (browser) await browser.close();
    await Promise.all([normal, slow, blocked, cloud].map(item => new Promise(resolve => item.server.close(resolve))));
  }

  const report = { generatedAt: new Date().toISOString(), browser: EDGE, results, passed: results.filter(r => r.pass).length, failed: results.filter(r => !r.pass).length };
  const reportPath = path.join(ARTIFACTS, 'avatar-browser-report.json');
  writeFileSync(reportPath, JSON.stringify(report, null, 2));
  console.log(JSON.stringify({ reportPath, ...report }, null, 2));
  process.exitCode = report.failed ? 1 : 0;
}

run().catch(error => {
  console.error(error.stack || error);
  process.exitCode = 1;
});
