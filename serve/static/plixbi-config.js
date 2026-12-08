(function configurePlixBi(global) {
  global.PLIXBI_CONFIG = Object.freeze({
    apiBase: '',
    ...(global.PLIXBI_CONFIG || {})
  });
})(window);
