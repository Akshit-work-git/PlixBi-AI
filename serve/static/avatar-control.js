(() => {
  const wrap = document.getElementById('magnetWrap');
  const status = document.getElementById('portraitStatus');
  const buttons = [...document.querySelectorAll('[data-avatar-choice]')];
  if (!wrap || !status || !buttons.length) return;

  const key = 'plixbi.avatar';
  const registry = window.PlixBiAvatarEngines ||= {};
  const engineFile = 'portrait-engine.js';
  const engineLoads = new Map();
  const engineScripts = new Map();
  let activeAvatar = 'female';
  let activeEngine = null;
  let activationToken = 0;
  let aiState = 'idle';
  let trust = 'medium';

  function fallback(avatar, error) {
    wrap.classList.toggle('female-avatar-fallback', avatar === 'female');
    wrap.classList.toggle('male-avatar-fallback', avatar === 'male');
    status.textContent = `${avatar === 'male' ? 'Male' : 'Female'} AI · fallback`;
    if (error) console.error(`[PlixBi avatar] ${avatar} engine failed; using the animated image fallback.`, error);
  }

  function clearFallback(avatar) {
    wrap.classList.remove(`${avatar}-avatar-fallback`);
  }

  function resetEngineFile(file, engine) {
    engineLoads.delete(file);
    const script = engineScripts.get(file) || document.querySelector(`script[data-avatar-engine-file="${file}"]`);
    script?.remove();
    engineScripts.delete(file);
    for (const avatar of ['female', 'male']) if (registry[avatar] === engine) delete registry[avatar];
    if (window.__plixbiPortraitEngine === engine) delete window.__plixbiPortraitEngine;
  }

  function loadEngine(file = engineFile) {
    const failedEngine = registry.female?.retryable ? registry.female : registry.male?.retryable ? registry.male : null;
    if (failedEngine) resetEngineFile(file, failedEngine);
    if (registry.female && registry.male) return Promise.resolve();
    if (engineLoads.has(file)) return engineLoads.get(file);

    const task = new Promise((resolve, reject) => {
      let script = engineScripts.get(file) || document.querySelector(`script[data-avatar-engine-file="${file}"]`);
      const fail = error => {
        script?.remove();
        engineScripts.delete(file);
        engineLoads.delete(file);
        reject(error);
      };
      const finish = () => {
        const valid = ['female', 'male'].every(avatar => {
          const engine = registry[avatar];
          return engine && ['init', 'setState', 'setTrust', 'destroy'].every(method => typeof engine[method] === 'function');
        });
        if (!valid) {
          fail(new Error('Shared portrait engine did not register both avatar interfaces'));
          return;
        }
        resolve();
      };

      if (script) {
        if (script.dataset.loaded === 'true') finish();
        else {
          script.addEventListener('load', finish, { once: true });
          script.addEventListener('error', () => fail(new Error(`${file} could not be loaded`)), { once: true });
        }
        return;
      }

      script = document.createElement('script');
      script.src = file;
      script.async = true;
      script.dataset.avatarEngineFile = file;
      engineScripts.set(file, script);
      script.addEventListener('load', () => {
        script.dataset.loaded = 'true';
        finish();
      }, { once: true });
      script.addEventListener('error', () => fail(new Error(`${file} could not be loaded`)), { once: true });
      document.body.append(script);
    });
    engineLoads.set(file, task);
    return task;
  }

  async function activate(avatar) {
    const token = ++activationToken;
    try {
      await loadEngine();
      const engine = registry[avatar];
      await engine.init();
      if (token !== activationToken || avatar !== activeAvatar) return;
      activeEngine = engine;
      clearFallback(avatar);
      engine.setTrust(trust);
      engine.setState(aiState);
      status.textContent = `${avatar === 'male' ? 'Male' : 'Female'} AI · live`;
    } catch (error) {
      if (token === activationToken && avatar === activeAvatar) fallback(avatar, error);
    }
  }

  function setAvatar(value) {
    const avatar = value === 'male' ? 'male' : 'female';
    activeAvatar = avatar;
    activeEngine = registry[avatar] || null;
    wrap.dataset.avatar = avatar;
    status.textContent = `${avatar === 'male' ? 'Male' : 'Female'} AI · loading`;
    wrap.classList.toggle('female-avatar-fallback', avatar === 'female');
    wrap.classList.toggle('male-avatar-fallback', avatar === 'male');
    buttons.forEach(button => {
      const active = button.dataset.avatarChoice === avatar;
      button.classList.toggle('active', active);
      button.setAttribute('aria-pressed', String(active));
    });
    try { localStorage.setItem(key, avatar); } catch {}
    window.dispatchEvent(new CustomEvent('plixbi-avatar-change', { detail: { avatar } }));
    activate(avatar);
  }

  window.__plixbiSetAvatar = setAvatar;
  window.addEventListener('plixbi-ai-state', event => {
    const detail = event.detail || {};
    trust = ['high', 'medium', 'unsure'].includes(detail.level) ? detail.level : trust;
    aiState = ['idle', 'thinking', 'listening', 'speaking'].includes(detail.state) ? detail.state : aiState;
    activeEngine?.setTrust(trust);
    activeEngine?.setState(aiState);
  });
  window.addEventListener('plixbi-avatar-speech', event => {
    aiState = event.detail?.speaking ? 'speaking' : 'idle';
    activeEngine?.setState(aiState);
  });
  window.addEventListener('beforeunload', () => {
    new Set(Object.values(registry)).forEach(engine => engine?.destroy?.());
  }, { once: true });

  setAvatar(localStorage.getItem(key) || 'female');
})();
