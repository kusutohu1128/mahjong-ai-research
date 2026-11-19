/* Tiny WebAudio-synthesised sound effects (no asset files). Exposes window.MJSfx.
 * The AudioContext is created lazily on the first user gesture (autoplay policy); every call is
 * wrapped in try/catch so a missing / blocked audio stack never affects the game. */
(function () {
  'use strict';
  let ctx = null;
  let master = null;
  let enabled = true;
  let noiseBuf = null;
  let lastAt = 0;

  function ensure() {
    if (ctx) return ctx;
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return null;
      ctx = new AC();
      master = ctx.createGain();
      master.gain.value = 0.55;
      master.connect(ctx.destination);
      const n = Math.floor(ctx.sampleRate * 0.25);
      noiseBuf = ctx.createBuffer(1, n, ctx.sampleRate);
      const d = noiseBuf.getChannelData(0);
      for (let i = 0; i < n; i++) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / n, 3);
    } catch (e) { ctx = null; }
    return ctx;
  }
  function unlock() {
    if (!enabled) return;
    const c = ensure();
    try { if (c && c.state === 'suspended') c.resume(); } catch (e) { /* ignore */ }
  }
  // only events that carry user activation may create / resume the context
  ['pointerup', 'keydown', 'click', 'touchend'].forEach(t => window.addEventListener(t, unlock, { capture: true, passive: true }));

  function env(g, t, a, peak, dur) {
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(peak, t + a);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  }
  function tone(freq, t, dur, peak, type, glideTo) {
    const o = ctx.createOscillator(); const g = ctx.createGain();
    o.type = type || 'sine';
    o.frequency.setValueAtTime(freq, t);
    if (glideTo) o.frequency.exponentialRampToValueAtTime(glideTo, t + dur);
    env(g, t, 0.006, peak, dur);
    o.connect(g); g.connect(master);
    o.start(t); o.stop(t + dur + 0.02);
  }
  function knock(t, freq, q, peak, dur) {
    const s = ctx.createBufferSource(); s.buffer = noiseBuf;
    const f = ctx.createBiquadFilter(); f.type = 'bandpass'; f.frequency.value = freq; f.Q.value = q;
    const g = ctx.createGain(); env(g, t, 0.002, peak, dur);
    s.connect(f); f.connect(g); g.connect(master);
    s.start(t); s.stop(t + dur + 0.02);
  }

  const SOUNDS = {
    // tile set down on the felt: short woody clack
    clack(t) { knock(t, 2300, 2.2, 0.9, 0.07); tone(820, t, 0.05, 0.18, 'triangle', 420); },
    // a tile comes to your hand: soft tick
    draw(t) { knock(t, 3400, 4, 0.28, 0.04); },
    // your turn: two-note blip
    turn(t) { tone(880, t, 0.09, 0.16, 'sine'); tone(1318, t + 0.08, 0.12, 0.14, 'sine'); },
    // chi / pon / kan: bright punch
    call(t) { knock(t, 1800, 1.5, 0.7, 0.08); tone(660, t, 0.16, 0.22, 'square', 990); tone(990, t + 0.05, 0.16, 0.12, 'triangle'); },
    // riichi: rising shimmer
    riichi(t) { tone(523, t, 0.2, 0.2, 'triangle', 1046); tone(1568, t + 0.12, 0.3, 0.1, 'sine'); },
    // win: short major arpeggio
    win(t) { [523, 659, 784, 1046].forEach((f, i) => tone(f, t + i * 0.07, 0.4 - i * 0.04, 0.2, 'triangle')); knock(t, 1500, 1, 0.5, 0.12); },
    // draw (流局): low soft tone
    ryukyoku(t) { tone(392, t, 0.35, 0.16, 'sine', 330); },
  };

  function play(kind) {
    if (!enabled || !ctx || !SOUNDS[kind]) return;
    try {
      if (ctx.state !== 'running') return;
      const t = Math.max(ctx.currentTime + 0.005, lastAt);
      lastAt = t + 0.03; // never stack more than ~30 sounds per second
      SOUNDS[kind](t);
    } catch (e) { /* ignore */ }
  }
  function setEnabled(on) {
    enabled = !!on;
    try { if (enabled && ctx && ctx.state === 'suspended') ctx.resume(); } catch (e) { /* ignore */ }
  }
  window.MJSfx = { play, setEnabled, unlock, get ready() { return !!ctx && ctx.state === 'running'; } };
}());
