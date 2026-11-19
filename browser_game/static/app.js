/* Browser mahjong table controller: live play against the local server + replay viewer.
 * Depends on MJCore (core.js), MJStore (store.js), MJUI (ui.js). No inline code (CSP). */
(function () {
  'use strict';
  const C = window.MJCore, S = window.MJStore, U = window.MJUI;
  const el = U.el, clear = U.clear;
  const $ = (id) => document.getElementById(id);

  // ------------------------------------------------------------ settings
  const SPEEDS = { fast: 150, normal: 350, slow: 700, instant: 0 };
  const SETTINGS_KEY = 'mj.settings.v1';
  const ACTIVE_KEY = 'mj.active.v1';
  const settings = { speed: 'normal', tap: 'auto', autoTsumogiri: true, sound: true };
  function safeLS() { try { const ls = window.localStorage; ls.getItem('x'); return ls; } catch (e) { return null; } }
  function loadSettings() {
    const ls = safeLS(); if (!ls) return;
    try {
      const v = JSON.parse(ls.getItem(SETTINGS_KEY) || 'null');
      if (v && typeof v === 'object') {
        if (Object.prototype.hasOwnProperty.call(SPEEDS, v.speed)) settings.speed = v.speed;
        if (['auto', 'double', 'single'].includes(v.tap)) settings.tap = v.tap;
        if (typeof v.autoTsumogiri === 'boolean') settings.autoTsumogiri = v.autoTsumogiri;
        if (typeof v.sound === 'boolean') settings.sound = v.sound;
      }
    } catch (e) { /* ignore */ }
  }
  function saveSettings() { const ls = safeLS(); if (ls) try { ls.setItem(SETTINGS_KEY, JSON.stringify(settings)); } catch (e) { /* ignore */ } }
  function readActive() {
    const ls = safeLS(); if (!ls) return null;
    try {
      const v = JSON.parse(ls.getItem(ACTIVE_KEY) || 'null');
      if (v && typeof v.gameId === 'string' && v.gameId.length < 200) return { gameId: v.gameId, historyId: typeof v.historyId === 'string' ? v.historyId : null, created: typeof v.created === 'string' ? v.created : null, mode: v.mode === 'half' ? 'half' : 'east' };
    } catch (e) { /* ignore */ }
    return null;
  }
  function writeActive() {
    const ls = safeLS(); if (!ls) return;
    try {
      if (live.gameId && !live.done && !live.lost) ls.setItem(ACTIVE_KEY, JSON.stringify({ gameId: live.gameId, historyId: live.historyId, created: live.created, mode: live.mode }));
      else ls.removeItem(ACTIVE_KEY);
    } catch (e) { /* ignore */ }
  }
  const reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ------------------------------------------------------------ app state
  let screen = 'top';
  let store = null;
  let health = null;
  let lastPointer = 'mouse';
  const live = newLive();
  function newLive() {
    return {
      gameId: null, seq: null, mode: 'east', events: [], choices: [], done: false, scores: null, ranks: null, ai: null,
      state: C.createState(), shown: 0, timer: null, blocked: false, pending: false, error: null, lost: false,
      historyId: null, created: null, riichiSel: null, callSel: null, selTile: null, autoTimer: null, pollTimer: null,
      pollCount: 0, logs: [], revealRecord: null, resumeView: null,
    };
  }
  function resetLive() {
    clearTimeout(live.timer); clearTimeout(live.autoTimer); clearTimeout(live.pollTimer);
    Object.assign(live, newLive());
  }
  const replay = { record: null, pos: 0, state: null, logs: [], playing: false, timer: null, source: null, label: '', kyokus: [] };

  // ------------------------------------------------------------ utilities
  let toastTimer = null;
  function toast(msg, ms) {
    const t = $('toast'); t.textContent = msg; t.hidden = false;
    clearTimeout(toastTimer); toastTimer = setTimeout(() => { t.hidden = true; }, ms || 3500);
  }
  function announce(msg) {
    const r = $('live-region');
    const p = el('p', null, msg);
    r.appendChild(p);
    while (r.childNodes.length > 5) r.removeChild(r.firstChild);
  }
  function fmtDate(iso) {
    const d = new Date(iso);
    if (isNaN(d.getTime())) return '日時不明';
    const p = (n) => String(n).padStart(2, '0');
    return d.getFullYear() + '/' + p(d.getMonth() + 1) + '/' + p(d.getDate()) + ' ' + p(d.getHours()) + ':' + p(d.getMinutes());
  }
  function cleanAi(a) {
    if (!a || typeof a !== 'object') return null;
    const s = (v, n) => typeof v === 'string' ? v.slice(0, n) : null;
    return { name: s(a.name, 60), family: s(a.family, 60), steps: Number.isInteger(a.steps) ? a.steps : null, device: s(a.device, 20) };
  }
  function knownEvents(list) { return list.filter(e => e && typeof e === 'object' && C.EVENT_TYPES.includes(e.type)); }

  async function api(path, body) {
    let res;
    const init = body === undefined ? { cache: 'no-store' }
      : { method: 'POST', cache: 'no-store', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
    try { res = await fetch(path, init); } catch (e) { throw { status: 0, code: 'network', message: 'サーバーに接続できません' }; }
    let data = null;
    try { data = await res.json(); } catch (e) { data = null; }
    if (!res.ok) {
      throw { status: res.status, code: data && typeof data.code === 'string' ? data.code : (res.status >= 500 ? 'engine' : 'http'),
        message: data && typeof data.error === 'string' ? data.error.slice(0, 200) : 'HTTP ' + res.status };
    }
    if (!data || typeof data !== 'object' || Array.isArray(data)) throw { status: res.status, code: 'bad_response', message: 'サーバーの応答が不正です' };
    return data;
  }

  // ------------------------------------------------------------ screens
  function showScreen(which) {
    screen = which;
    $('screen-top').hidden = which !== 'top';
    $('screen-game').hidden = which === 'top';
    $('btn-home').hidden = which === 'top';
    $('btn-menu').hidden = which === 'top';
    if (which === 'top') closeDrawer(false);
    clearSame();
    document.body.classList.toggle('in-game', which !== 'top');
    document.body.classList.toggle('in-replay', which === 'replay');
    $('replay-bar').hidden = which !== 'replay';
    $('hand-area').classList.toggle('replay-mode', which === 'replay');
    renderAutos();
    if (which !== 'replay') stopReplayPlay();
    if (which === 'top') { renderTop(); updateTopbar(); }
    else if (which === 'live') {
      renderLogList(live.logs);
      renderLive();
      if (live.blocked) {
        clearTimeout(live.timer);
        showKyokuResult(live.state.results.slice());
      } else pump();
    }
    else renderReplay();
    $('main').focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }
  function updateTopbar() {
    const t = $('topbar-status');
    if (screen === 'live') t.textContent = (live.done ? '対局終了 · ' : '対局中 · ') + C.modeName(live.mode) + (live.state.started ? ' · ' + C.roundName(live.state.bakaze, live.state.kyoku) : '');
    else if (screen === 'replay') t.textContent = '牌譜再生(閲覧のみ)';
    else t.textContent = '';
    $('side-status').textContent = t.textContent;
  }

  // ------------------------------------------------------------ drawer (TABLE NOTES: 牌譜 buttons, warnings, 局ログ)
  let drawerReturn = null;
  function drawerOpen() { return document.body.classList.contains('drawer-open'); }
  function openDrawer() {
    if (screen === 'top' || drawerOpen()) return;
    const d = $('side-drawer');
    drawerReturn = document.activeElement;
    d.inert = false; d.removeAttribute('inert'); d.setAttribute('aria-hidden', 'false');
    $('drawer-scrim').hidden = false;
    document.body.classList.add('drawer-open');
    $('btn-menu').setAttribute('aria-expanded', 'true');
    const ol = $('log'); ol.scrollTop = ol.scrollHeight;
    setTimeout(() => { if (drawerOpen()) $('btn-drawer-close').focus(); }, 0);
  }
  function closeDrawer(restoreFocus) {
    const d = $('side-drawer');
    const wasOpen = drawerOpen();
    document.body.classList.remove('drawer-open');
    d.inert = true; d.setAttribute('inert', ''); d.setAttribute('aria-hidden', 'true');
    $('drawer-scrim').hidden = true;
    $('btn-menu').setAttribute('aria-expanded', 'false');
    if (wasOpen && restoreFocus !== false) {
      const r = drawerReturn && document.contains(drawerReturn) && !drawerReturn.disabled && drawerReturn.offsetParent !== null ? drawerReturn : $('btn-menu');
      if (r && r.offsetParent !== null) r.focus(); else $('main').focus({ preventScroll: true });
    }
    drawerReturn = null;
  }

  // ------------------------------------------------------------ same-kind highlight (hand tile -> table tiles)
  function clearSame() {
    const t = $('table'); if (!t) return;
    t.querySelectorAll('.tile.same').forEach(x => x.classList.remove('same'));
  }
  function markSame(pai) {
    clearSame();
    if (!C.isKnownTile(pai)) return;
    const k = C.tileKind(pai);
    $('table').querySelectorAll('.tile[data-kind]').forEach(x => { if (x.dataset.kind === k) x.classList.add('same'); });
  }
  let handPais = Object.create(null); // hand button key -> tile (filled by renderHand)
  /** After hover/focus leaves a hand tile: keep the highlight of the selected (2-tap) tile, else clear. */
  function restoreSame() {
    const sel = screen === 'live' && live.selTile ? handPais[live.selTile] : null;
    if (sel) markSame(sel); else clearSame();
  }

  // ------------------------------------------------------------ auto toggles (per game, never persisted)
  const autos = { win: false, nocall: false, tsumogiri: false };
  const AUTO_IDS = { win: 'auto-win', nocall: 'auto-nocall', tsumogiri: 'auto-tsumogiri' };
  function resetAutos() { autos.win = false; autos.nocall = false; autos.tsumogiri = false; renderAutos(); }
  function renderAutos() {
    const inReplay = screen !== 'live';
    for (const k of Object.keys(AUTO_IDS)) {
      const b = $(AUTO_IDS[k]);
      b.setAttribute('aria-pressed', autos[k] ? 'true' : 'false');
      b.classList.toggle('on', autos[k]);
      b.disabled = inReplay || live.done || live.lost;
    }
  }
  function toggleAuto(k) {
    if (screen !== 'live') return;
    autos[k] = !autos[k];
    renderAutos();
    toast(($(AUTO_IDS[k]).textContent || '').trim() + ': ' + (autos[k] ? 'オン(この対局のみ)' : 'オフ'), 1800);
    // re-evaluate the current decision (starts or cancels a pending automatic action)
    if (!live.riichiSel && !live.callSel) renderControls();
  }
  let blipSeq = null; // "your turn" sound plays once per decision
  const NAKI_TYPES = ['CHI', 'PON', 'DAIMINKAN'];
  /** Decide whether one of the player's auto toggles applies to the current choices.
   * Returns {choice, discard?, text} or null. Conservative: anything unexpected -> null (player decides). */
  function autoDecision(choices, s) {
    if (!Array.isArray(choices) || !choices.length) return null;
    const types = choices.map(c => c.type);
    if (autos.win) {
      const w = choices.find(c => c.type === 'TSUMO' || c.type === 'RON');
      if (w) return { choice: w, text: w.type === 'TSUMO' ? '自動和了: ツモ' : '自動和了: ロン' };
    }
    // 鳴きなし: only chi/pon/daiminkan + PASS on offer (never a win, never an own-turn decision)
    if (autos.nocall && types.every(t => t === 'PASS' || NAKI_TYPES.includes(t)) && types.some(t => NAKI_TYPES.includes(t))) {
      const pass = choices.filter(c => c.type === 'PASS');
      if (pass.length === 1) return { choice: pass[0], text: '鳴きなし: 自動でスキップ' };
    }
    // ツモ切り: own turn with nothing but plain discards on offer and a drawn tile to cut
    if (autos.tsumogiri && types.every(t => t === 'DISCARD')) {
      const me = s.players[0];
      if (me.declaring || me.drawn === null || me.drawn === undefined || !C.isKnownTile(me.drawn)) return null;
      const d = C.matchDiscard(choices, me.drawn, true);
      if (d && d.tsumogiri !== false) return { choice: d, text: '自動ツモ切り: ' + C.tileText(me.drawn) };
    }
    return null;
  }

  // ------------------------------------------------------------ top screen
  async function checkHealth() {
    const box = $('server-box');
    try {
      const h = await api('/api/health');
      health = h;
      const ai = cleanAi(h.ai) || {};
      box.className = 'server-box ok';
      clear(box);
      box.appendChild(el('span', 'dot', ''));
      box.appendChild(el('strong', 'sb-state', 'サーバー接続OK'));
      box.appendChild(el('span', 'sb-ai', 'AI: ' + (ai.family || 'Mortal V4') + ' (' + (ai.name || 'mortal-582500') + ') ×3 · ' + (ai.device ? ai.device.toUpperCase() : 'CPU') + ' 推論'));
      $('btn-new').disabled = false;
    } catch (err) {
      health = null;
      box.className = 'server-box ng';
      clear(box);
      box.appendChild(el('span', 'dot', ''));
      box.appendChild(el('strong', 'sb-state', 'サーバーに接続できません。'));
      const hint = el('span', 'sb-hint');
      hint.appendChild(document.createTextNode('ターミナルでプロジェクトのフォルダから '));
      hint.appendChild(el('code', null, 'browser_game/run.sh'));
      hint.appendChild(document.createTextNode(' を実行し、表示されたアドレスをこのブラウザで開き直してください。牌譜の閲覧はサーバーなしでも可能です。'));
      box.appendChild(hint);
      $('btn-new').disabled = true;
    }
  }
  async function checkActive() {
    if (live.gameId) { renderTop(); return; }
    const a = readActive();
    if (!a) return;
    try {
      const v = await api('/api/state', { game_id: a.gameId });
      live.gameId = a.gameId; live.historyId = a.historyId || S.newId(); live.created = a.created; live.mode = a.mode;
      live.resumeView = v;
    } catch (err) {
      if (err.code === 'no_game') {
        showLost();
        const ls = safeLS(); if (ls) try { ls.removeItem(ACTIVE_KEY); } catch (e) { /* ignore */ }
        if (store && a.historyId) {
          try { const ent = await store.get(a.historyId); if (ent) { ent.status = 'interrupted'; await store.save(ent); } } catch (e) { /* ignore */ }
        }
      }
    }
    renderTop();
  }
  function showLost() {
    const b = $('lost-box');
    b.textContent = 'サーバーにこの対局がありません(サーバーの再起動、または別の対局への置き換え)。この対局は再開できません。途中までの牌譜は履歴に残っています。';
    b.hidden = false;
  }
  function renderTop() {
    $('btn-resume').hidden = !(live.gameId && !live.lost && !live.done);
    renderHistory();
  }

  async function renderHistory() {
    const list = $('history-list');
    const note = $('history-note');
    if (!store) { note.textContent = '履歴を準備しています…'; return; }
    let entries = [];
    try { entries = await store.list(); } catch (e) { note.textContent = '履歴を読み込めませんでした。'; return; }
    const msgs = ['このブラウザ内に最大 ' + store.MAX_ENTRIES + ' 件まで自動保存します(超えた分は古い順に整理されます)。'];
    if (store.kind === 'localStorage') msgs.push('保存先: localStorage(容量が小さいため、大事な牌譜はファイルに書き出してください)。');
    if (store.note) msgs.push(store.note);
    note.textContent = msgs.join(' ');
    clear(list);
    const cnt = $('history-count'); if (cnt) cnt.textContent = entries.length ? entries.length + ' 件' : '';
    if (!entries.length) { list.appendChild(el('li', 'empty', 'まだ対局の記録はありません。対局すると、ここに牌譜が自動で残ります。')); return; }
    for (const ent of entries) {
      const sm = store.summarize(ent);
      const li = el('li', 'h-item');
      const myRank = sm.final && Array.isArray(sm.final.ranks) && [1, 2, 3, 4].includes(sm.final.ranks[0]) ? sm.final.ranks[0] : 0;
      const place = el('span', 'h-place p' + myRank, myRank ? String(myRank) : '—');
      if (myRank) place.appendChild(el('small', null, '位'));
      place.setAttribute('aria-hidden', 'true');
      li.appendChild(place);
      const head = el('div', 'h-head');
      head.appendChild(el('span', 'h-date', fmtDate(sm.created || sm.updated)));
      head.appendChild(el('span', 'h-mode', C.modeName(sm.mode)));
      const isActive = live.gameId && ent.gameId === live.gameId && !live.done && !live.lost;
      const st = sm.complete ? ['done', '完了'] : isActive ? ['active', '進行中'] : ['partial', '途中まで(未完)'];
      head.appendChild(el('span', 'badge b-' + st[0], st[1]));
      if (sm.reveal === 'all') head.appendChild(el('span', 'badge b-reveal', '全開示'));
      li.appendChild(head);
      const sc = sm.final ? sm.final.scores : (Array.isArray(sm.lastScores) ? sm.lastScores : null);
      const rk = sm.final ? sm.final.ranks : null;
      if (sc && sc.length === 4) {
        const line = el('p', 'h-scores');
        [0, 1, 2, 3].forEach(i => {
          const s = el('span', i === 0 ? 'me' : null, C.seatLabel(i) + ' ' + C.fmtScore(sc[i]) + (rk ? '(' + rk[i] + '位)' : ''));
          line.appendChild(s);
        });
        li.appendChild(line);
      }
      li.appendChild(el('p', 'h-meta', sm.eventCount + ' イベント · 更新 ' + fmtDate(sm.updated)));
      const btns = el('div', 'h-btns');
      const view = el('button', 'secondary small', '見る'); view.type = 'button';
      view.addEventListener('click', () => openHistory(ent.id));
      const exp = el('button', 'quiet small', '書き出し'); exp.type = 'button';
      exp.addEventListener('click', () => exportHistory(ent.id));
      const del = el('button', 'quiet small danger', '削除'); del.type = 'button';
      del.addEventListener('click', async () => {
        if (isActive) { toast('進行中の対局の記録は削除できません'); return; }
        if (!(await confirmDialog(fmtDate(sm.created || sm.updated) + ' の牌譜を履歴から削除します。元に戻せません。よろしいですか?', '削除する'))) return;
        try { await store.remove(ent.id); toast('削除しました'); } catch (e) { toast('削除に失敗しました'); }
        renderHistory();
      });
      [view, exp, del].forEach(b => { b.setAttribute('aria-label', b.textContent + ': ' + fmtDate(sm.created || sm.updated) + ' ' + C.modeName(sm.mode)); btns.appendChild(b); });
      li.appendChild(btns);
      list.appendChild(li);
    }
  }
  async function openHistory(id) {
    const ent = store && await store.get(id);
    if (!ent) { toast('牌譜が見つかりません'); return; }
    let rec;
    try { rec = C.validateReplay(ent.record); } catch (err) { toast('この牌譜は読み込めません: ' + err.message, 6000); return; }
    openReplay(rec, 'history', '履歴: ' + fmtDate(rec.created) + ' ' + C.modeName(rec.mode));
  }
  async function exportHistory(id) {
    const ent = store && await store.get(id);
    if (!ent) { toast('牌譜が見つかりません'); return; }
    try { download(exportable(C.validateReplay(ent.record))); } catch (err) { toast('書き出せません: ' + err.message); }
  }

  function confirmDialog(text, okLabel) {
    return new Promise(resolve => {
      const d = $('confirm-dialog');
      $('confirm-text').textContent = text;
      $('confirm-ok').textContent = okLabel || 'OK';
      d.returnValue = '';
      const onClose = () => { d.removeEventListener('close', onClose); resolve(d.returnValue === 'ok'); };
      d.addEventListener('close', onClose);
      d.showModal();
    });
  }

  // ------------------------------------------------------------ live game
  async function newGame() {
    if (live.gameId && !live.done && !live.lost) {
      if (!(await confirmDialog('進行中の対局を終了して、新しい対局を始めます(途中までの牌譜は履歴に残ります)。よろしいですか?', '新しく始める'))) return;
      await saveHistory();
    }
    const mode = (document.querySelector('input[name="mode"]:checked') || {}).value === 'half' ? 'half' : 'east';
    const btn = $('btn-new'); btn.disabled = true; btn.setAttribute('aria-busy', 'true');
    try {
      const v = await api('/api/new', { mode });
      closeDialogs();
      resetLive();
      resetAutos();
      live.mode = mode; live.historyId = S.newId(); live.created = new Date().toISOString();
      $('lost-box').hidden = true;
      clear($('log'));
      acceptView(v, {});
      writeActive();
      showScreen('live');
    } catch (err) {
      toast('対局を開始できません: ' + err.message, 6000);
      if (err.code === 'network') checkHealth();
    } finally { btn.disabled = !health; btn.removeAttribute('aria-busy'); }
  }

  function resumeGame() {
    if (!live.gameId) return;
    if (live.resumeView) {
      const v = live.resumeView; live.resumeView = null;
      acceptView(v, { instant: true });
    }
    showScreen('live');
  }

  function validChoice(c) {
    return c && typeof c === 'object' && Number.isInteger(c.index) && typeof c.type === 'string' &&
      (c.pai === null || c.pai === undefined || C.isTile(c.pai));
  }

  /** Merge a server View into live state. opts.instant: fold silently (resume). */
  function acceptView(v, opts) {
    const o = opts || {};
    if (!v || typeof v.game_id !== 'string') { setError('サーバーの応答が不正です', 'bad_response'); return; }
    if (live.gameId && v.game_id !== live.gameId) { setError('別の対局の応答を受け取りました。トップから対局をやり直してください。', 'bad_response'); return; }
    live.gameId = v.game_id;
    const m = C.mergeEvents(live.events, v);
    if (!m.ok) {
      if (o.full) { setError('サーバーから受け取った牌譜の整合性が取れません。', 'bad_response'); return; }
      resync(true); return;
    }
    live.events = m.events;
    live.seq = Number.isInteger(v.seq) ? v.seq : live.seq;
    live.mode = v.mode === 'half' ? 'half' : v.mode === 'east' ? 'east' : live.mode;
    live.choices = Array.isArray(v.choices) ? v.choices.filter(validChoice) : [];
    live.done = v.done === true;
    live.scores = Array.isArray(v.scores) ? v.scores : null;
    live.ranks = Array.isArray(v.ranks) ? v.ranks : null;
    live.ai = cleanAi(v.ai) || live.ai;
    live.riichiSel = null; live.callSel = null; live.selTile = null; live.error = null;
    $('error-box').hidden = true;
    if (live.shown > live.events.length) { live.state = C.createState(); live.shown = 0; }
    if (o.instant) catchUp();
    writeActive();
    saveHistorySoon(live.done);
    if (screen === 'live') { renderLive(); pump(); }
  }

  function catchUp() {
    while (live.shown < live.events.length) {
      const out = C.applyEvent(live.state, live.events[live.shown]);
      live.shown += 1;
      if (out.log) pushLog(live.logs, out.log, out.announce);
    }
    renderLogList(live.logs);
  }

  function isQuiet(e) { return !e || ['tsumo', 'start_game', 'reach_accepted', 'dora', 'end_kyoku', 'reach'].includes(e.type); }

  /** Play queued events one by one. */
  function pump() {
    clearTimeout(live.timer);
    if (screen !== 'live' || live.blocked) return;
    if (live.shown >= live.events.length) { renderLive(); return; }
    const delay = SPEEDS[settings.speed];
    let rendered = false;
    let snd = null;
    try {
    while (live.shown < live.events.length) {
      const i = live.shown;
      const e = live.events[i];
      const out = C.applyEvent(live.state, e);
      live.shown += 1;
      snd = sfxPick(snd, e);
      if (out.log) { pushLog(live.logs, out.log, out.announce); appendLog(out.log, out.announce); }
      if (out.call && delay > 0 && !(e.type === 'start_kyoku')) U.callout($('callouts'), out.call.actor, out.call.text, reducedMotion);
      if (out.call && delay === 0 && (e.type === 'hora' || e.type === 'ryukyoku')) announce(out.log || out.call.text);
      if (e && (e.type === 'hora' || e.type === 'ryukyoku')) {
        const next = live.events[i + 1];
        if (!next || next.type !== 'hora') {
          renderLive();
          live.blocked = true;
          const results = live.state.results.slice();
          live.timer = setTimeout(() => showKyokuResult(results), delay > 0 ? 700 : 0);
          return;
        }
      }
      if (e && e.type === 'end_game') { renderLive(); showFinal(); return; }
      if (delay > 0 && !isQuiet(e) && live.shown < live.events.length) {
        renderLive(); rendered = true;
        live.timer = setTimeout(pump, delay);
        return;
      }
    }
    if (!rendered) renderLive();
    } finally { sfxPlay(snd); }
  }

  // ------------------------------------------------------------ sound effects (sfx.js; live playback + replay playback only)
  const SFX_RANK = { draw: 1, clack: 2, call: 3, riichi: 4, ryukyoku: 5, win: 6 };
  function sfxPick(cur, e) {
    if (!e) return cur;
    let k = null;
    if (e.type === 'dahai') k = 'clack';
    else if (e.type === 'tsumo' && e.actor === 0) k = 'draw';
    else if (['chi', 'pon', 'daiminkan', 'ankan', 'kakan'].includes(e.type)) k = 'call';
    else if (e.type === 'reach') k = 'riichi';
    else if (e.type === 'hora') k = 'win';
    else if (e.type === 'ryukyoku') k = 'ryukyoku';
    if (!k) return cur;
    return !cur || SFX_RANK[k] > SFX_RANK[cur] ? k : cur;
  }
  function sfxPlay(kind) {
    if (!kind || !settings.sound || !window.MJSfx) return;
    try { window.MJSfx.play(kind); } catch (e) { /* ignore */ }
  }

  function pushLog(arr, text, important) {
    arr.push({ text, important });
    if (arr.length > 400) arr.splice(0, arr.length - 400);
  }
  function appendLog(text, important) {
    const ol = $('log');
    const li = el('li', important ? 'imp' : null, text);
    ol.appendChild(li);
    while (ol.childNodes.length > 300) ol.removeChild(ol.firstChild);
    ol.scrollTop = ol.scrollHeight;
  }
  function renderLogList(arr) {
    const ol = $('log'); clear(ol);
    for (const x of arr.slice(-300)) ol.appendChild(el('li', x.important ? 'imp' : null, x.text));
    ol.scrollTop = ol.scrollHeight;
  }

  function playbackDone() { return live.shown >= live.events.length && !live.blocked; }
  function myChoicesReady() { return screen === 'live' && playbackDone() && !live.pending && !live.error && live.choices.length > 0; }

  function renderLive() {
    if (screen !== 'live') return;
    const s = live.state;
    U.renderTable($('table'), s, { revealAll: false });
    renderHand(s, true);
    renderControls();
    renderSide();
    renderAutos();
    updateTopbar();
    const b = $('mode-banner');
    b.className = 'mode-banner live';
    b.hidden = true; // the top bar already shows the live status
    b.textContent = '対局中 · ' + C.modeName(live.mode) + ' · あなた vs Mortal V4 ×3';
  }

  function tapModeFor(ev) {
    if (settings.tap !== 'auto') return settings.tap;
    if (ev && ev.detail === 0) return 'single'; // keyboard activation
    return lastPointer === 'touch' || lastPointer === 'pen' ? 'double' : 'single';
  }

  function renderHand(s, interactive) {
    const hand = $('hand'); clear(hand);
    handPais = Object.create(null);
    let selPai = null;
    const me = s.players[0];
    const canAct = interactive && myChoicesReady();
    const tiles = me.revealed && me.revealed.length && !me.hand.length ? me.revealed : me.hand;
    const items = tiles.map((t, i) => ({ pai: t, drawn: false, key: 'h' + i }));
    if (me.drawn !== null) items.push({ pai: me.drawn, drawn: true, key: 'd' });
    const riichiSel = live.riichiSel;
    for (const it of items) {
      let target = null;
      if (canAct) target = riichiSel ? C.matchRiichiDiscard(riichiSel, it.pai, it.drawn) : (live.callSel ? null : C.matchDiscard(live.choices, it.pai, it.drawn));
      const b = el('button', 'hand-tile' + (it.drawn ? ' drawn' : ''));
      b.type = 'button';
      U.paintTile(b, it.pai);
      let label = C.tileName(it.pai) + (it.drawn ? '(ツモ牌)' : '');
      if (target) {
        b.classList.add('can');
        if (riichiSel) { b.classList.add('riichi-cand'); label += '、リーチ宣言牌として打牌'; }
        else label += '、打牌' + (it.drawn ? '(ツモ切り)' : '');
        if (live.selTile === it.key) { b.classList.add('selected'); label += '(選択中。もう一度押すと打牌)'; selPai = it.pai; }
        b.addEventListener('click', (ev) => onTileClick(ev, it, target));
      } else {
        b.disabled = true;
        if (canAct && riichiSel) b.classList.add('nope');
      }
      b.setAttribute('aria-label', label);
      b.dataset.key = it.key;
      handPais[it.key] = it.pai;
      b.addEventListener('pointerenter', () => markSame(it.pai));
      b.addEventListener('focus', () => markSame(it.pai));
      b.addEventListener('pointerleave', restoreSame);
      b.addEventListener('blur', restoreSame);
      hand.appendChild(b);
    }
    if (selPai) markSame(selPai); else clearSame();
    const mm = $('my-melds'); clear(mm);
    for (const m of me.melds.slice().reverse()) mm.appendChild(U.meld(m, { fromLabel: m.from !== 0 ? C.seatLabel(m.from) : null }));
    mm.hidden = me.melds.length === 0;
    $('me-wind').textContent = C.seatWind(0, s.oya) + (s.oya === 0 ? '·親' : '');
    $('me-score').textContent = C.fmtScore(s.scores[0]);
    $('me-riichi').hidden = !(me.riichi || me.declaring);
  }

  function onTileClick(ev, it, target) {
    if (!myChoicesReady()) return;
    const mode = tapModeFor(ev);
    if (mode === 'double' && live.selTile !== it.key) {
      live.selTile = it.key;
      renderHand(live.state, true);
      const nb = $('hand').querySelector('[data-key="' + it.key + '"]');
      if (nb) nb.focus();
      $('turn-status').textContent = C.tileText(it.pai) + ' を選択中。もう一度タップで打牌します。';
      return;
    }
    if (live.riichiSel) send(live.riichiSel, { pai: target.pai, tsumogiri: target.tsumogiri === true });
    else send(target);
  }

  /** Per-action colour class for .act buttons (fixed whitelist; choice types come from the server). */
  const KIND_CLASS = { TSUMO: 'k-tsumo', RON: 'k-ron', RIICHI: 'k-riichi', CHI: 'k-chi', PON: 'k-pon', DAIMINKAN: 'k-kan', ANKAN: 'k-kan', KAKAN: 'k-kan', KYUSHU_KYUHAI: 'k-kyushu', PASS: 'k-pass' };
  function actionButton(label, cls, onClick, tilesList, aria) {
    const b = el('button', 'act ' + (cls || ''));
    b.type = 'button';
    b.appendChild(el('span', 'act-label', label));
    if (tilesList && tilesList.length) b.appendChild(U.tileRow(tilesList, 'mini'));
    if (aria) b.setAttribute('aria-label', aria);
    b.addEventListener('click', onClick);
    return b;
  }

  function renderControls() {
    const box = $('actions'); clear(box);
    const status = $('turn-status');
    clearTimeout(live.autoTimer);
    box.classList.remove('has-win');
    if (screen !== 'live') return;
    if (live.error) { status.textContent = '操作できません(エラー)'; return; }
    if (live.pending) { status.textContent = '送信しました。AI の手番を待っています…'; box.appendChild(el('p', 'wait', 'AI が考えています…')); return; }
    if (!playbackDone()) { status.textContent = live.blocked ? '局の結果を表示しています' : '進行中…'; return; }
    if (live.done) {
      status.textContent = '対局は終了しました';
      const fin = el('button', 'end-btn primary', '最終結果'); fin.type = 'button'; fin.addEventListener('click', showFinal);
      const rp = el('button', 'end-btn secondary', '牌譜を見る'); rp.type = 'button'; rp.addEventListener('click', viewLiveReplay);
      const row = el('div', 'end-row'); row.append(fin, rp);
      if (!live.lost) { const rv = el('button', 'end-btn secondary', '全員の手牌を開示'); rv.type = 'button'; rv.addEventListener('click', reveal); row.append(rv); }
      box.appendChild(row);
      return;
    }
    if (!live.choices.length) {
      status.textContent = '他家の手番です(操作できません)';
      schedulePoll();
      return;
    }
    live.pollCount = 0;
    const s = live.state;
    const hasDiscard = live.choices.some(c => c.type === 'DISCARD');
    if (live.riichiSel) {
      status.textContent = 'リーチ: 宣言牌を選んでください(枠が光っている牌だけ選べます)';
      box.appendChild(el('p', 'hint', '宣言牌は横向きで河に置かれます。'));
      box.appendChild(actionButton('キャンセル', 'pass', () => { live.riichiSel = null; live.selTile = null; renderHand(s, true); renderControls(); }));
      focusFirst('#hand button.can');
      return;
    }
    if (live.callSel) {
      status.textContent = (C.ACTION_LABEL[live.callSel.type] || '') + ': どの組み合わせで鳴くか選んでください';
      const wrap = el('div', 'call-options'); wrap.setAttribute('role', 'group'); wrap.setAttribute('aria-label', '鳴きの候補');
      for (const c of live.callSel.choices) wrap.appendChild(actionButton(C.ACTION_LABEL[c.type] || c.type, 'call ' + (KIND_CLASS[c.type] || ''), () => send(c), C.choiceTiles(c), C.describeChoice(c)));
      box.appendChild(wrap);
      box.appendChild(actionButton('戻る', 'pass', () => { live.callSel = null; renderHand(s, true); renderControls(); }));
      focusFirst('#actions .call-options button');
      return;
    }
    if (settings.autoTsumogiri && C.isAutoTsumogiri(live.choices, s)) {
      const c = live.choices[0]; const seq = live.seq;
      status.textContent = '自動ツモ切り(リーチ中)…';
      box.appendChild(el('p', 'auto', '自動ツモ切り'));
      live.autoTimer = setTimeout(() => { if (live.seq === seq && myChoicesReady()) send(c); }, reducedMotion ? 300 : 650);
      return;
    }
    const ad = autoDecision(live.choices, s);
    if (ad) {
      const seq = live.seq; const choices = live.choices; const c = ad.choice;
      const key = c.type === 'TSUMO' || c.type === 'RON' ? 'win' : c.type === 'PASS' ? 'nocall' : 'tsumogiri';
      status.textContent = ad.text + '…(下の「' + $(AUTO_IDS[key]).textContent.trim() + '」を押すと取り消し)';
      box.appendChild(el('p', 'auto', ad.text));
      announce(ad.text);
      live.autoTimer = setTimeout(() => {
        // the decision must still be exactly the one we looked at
        if (live.seq !== seq || live.choices !== choices || !myChoicesReady() || !autos[key] || live.riichiSel || live.callSel) return;
        send(c);
      }, reducedMotion ? 450 : 800);
      return;
    }
    if (blipSeq !== live.seq) { blipSeq = live.seq; setTimeout(() => sfxPlay('turn'), 110); } // after the draw tick
    const groups = C.groupActions(live.choices);
    for (const g of groups) {
      const cls = g.type === 'TSUMO' || g.type === 'RON' ? 'win' : g.type === 'PASS' ? 'pass' : g.type === 'RIICHI' ? 'riichi' : 'call';
      if (cls === 'win') box.classList.add('has-win');
      const single = g.choices.length === 1 ? g.choices[0] : null;
      let tilesList = single && ['CHI', 'PON', 'DAIMINKAN', 'ANKAN', 'KAKAN'].includes(g.type) ? C.choiceTiles(single) : null;
      if (g.type === 'RON' || g.type === 'TSUMO') tilesList = single && C.isTile(single.pai) ? [single.pai] : null;
      const label = g.type === 'PASS' ? 'スキップ' : g.label + (g.choices.length > 1 && cls === 'call' ? '(' + g.choices.length + '通り)' : '');
      const onClick = () => {
        if (g.type === 'RIICHI') {
          const rc = g.choices[0];
          if (Array.isArray(rc.discards) && rc.discards.length) { live.riichiSel = rc; live.selTile = null; renderHand(s, true); renderControls(); }
          else send(rc);
          return;
        }
        if (g.choices.length > 1) { live.callSel = g; renderHand(s, true); renderControls(); return; }
        send(g.choices[0]);
      };
      box.appendChild(actionButton(label, cls + ' ' + (KIND_CLASS[g.type] || ''), onClick, tilesList, single ? C.describeChoice(single) : label));
    }
    const ld = s.lastDiscard && s.lastDiscard.actor !== 0 ? s.players[s.lastDiscard.actor].river[s.lastDiscard.index] : null;
    if (hasDiscard) {
      const tm = settings.tap === 'double' || (settings.tap === 'auto' && lastPointer === 'touch') ? '(タップで選択、もう一度で打牌)' : '';
      status.textContent = (s.players[0].declaring ? 'リーチ宣言牌を選んでください' : 'あなたの手番です。打牌する牌を選んでください') + tm;
      announce('あなたの手番です');
    } else {
      status.textContent = '選択してください' + (ld ? '(' + C.seatLabel(s.lastDiscard.actor) + 'の打牌: ' + C.tileText(ld.pai) + ')' : '');
      announce('鳴き・和了の選択肢があります' + (ld ? '。' + C.seatLabel(s.lastDiscard.actor) + 'の打牌 ' + C.tileName(ld.pai) : ''));
    }
  }
  function focusFirst(sel) { setTimeout(() => { const b = document.querySelector(sel); if (b) b.focus(); }, 0); }

  function schedulePoll() {
    clearTimeout(live.pollTimer);
    if (live.pollCount >= 30 || !live.gameId) return;
    live.pollTimer = setTimeout(() => { live.pollCount += 1; resync(false); }, 1500);
  }

  async function send(choice, discard) {
    if (live.pending || live.seq === null || !live.gameId) return;
    clearTimeout(live.autoTimer);
    live.pending = true;
    const body = { game_id: live.gameId, seq: live.seq, choice: choice.index, since: live.events.length };
    if (discard) body.discard = { pai: discard.pai, tsumogiri: discard.tsumogiri === true };
    live.choices = []; live.riichiSel = null; live.callSel = null; live.selTile = null;
    renderHand(live.state, true); renderControls();
    try {
      const v = await api('/api/action', body);
      live.pending = false;
      acceptView(v, {});
    } catch (err) {
      live.pending = false;
      handleError(err);
    }
  }

  async function resync(full) {
    if (!live.gameId) return;
    const body = { game_id: live.gameId };
    if (!full) body.since = live.events.length;
    try {
      const v = await api('/api/state', body);
      if (full) { live.events = live.events.slice(0, live.shown); }
      acceptView(v, { full: !!full });
    } catch (err) { handleError(err, true); }
  }

  function handleError(err, fromResync) {
    const code = err && err.code;
    if (code === 'stale' && !fromResync) { toast('画面の状態が古くなっていたため、最新の状態を取得します'); resync(false); return; }
    if (code === 'no_game') {
      live.lost = true; writeActive(); saveHistorySoon(true);
      setError('サーバーにこの対局がありません(サーバーの再起動、または別の対局への置き換え)。この対局は再開できません。途中までの牌譜は履歴に残っています。', code);
      return;
    }
    if (code === 'engine') { setError('AIエンジンでエラーが発生しました。別のAIへの切り替えは行いません。(' + err.message + ')', code); return; }
    if (code === 'network') { setError('サーバーに接続できません。サーバーが動いているか確認して「状態を再取得」を押してください。', code); return; }
    setError('エラー: ' + (err && err.message ? err.message : '不明なエラー'), code || 'unknown');
  }
  function setError(msg, code) {
    live.error = { msg, code };
    clearTimeout(live.autoTimer); clearTimeout(live.pollTimer);
    $('error-text').textContent = msg;
    $('error-box').hidden = false;
    $('btn-resync').hidden = code === 'no_game';
    saveHistorySoon(true);
    if (screen === 'live') { renderControls(); }
    else toast(msg, 6000);
  }

  // ------------------------------------------------------------ results
  function seatTable(rows, headers) {
    const t = el('table', 'score-table');
    const thead = el('thead'); const tr = el('tr');
    headers.forEach(h => { const th = el('th', null, h); th.scope = 'col'; tr.appendChild(th); });
    thead.appendChild(tr); t.appendChild(thead);
    const tb = el('tbody');
    for (const r of rows) {
      const row = el('tr', r.cls || null);
      r.cells.forEach((c, i) => {
        const td = el(i === 0 ? 'th' : 'td');
        if (i === 0) td.scope = 'row';
        if (c instanceof Node) td.appendChild(c); else td.textContent = c;
        row.appendChild(td);
      });
      tb.appendChild(row);
    }
    t.appendChild(tb);
    return t;
  }
  function deltaSpan(d) { return el('span', 'delta ' + (d > 0 ? 'plus' : d < 0 ? 'minus' : 'zero'), C.fmtDelta(d)); }

  /** Limit-hand title from han/fu (standard riichi limits). null below mangan or when unknown. */
  function handRank(d) {
    if (!d) return null;
    if (d.yakuman === true) return { name: '役満', cls: 'r-yakuman' };
    const han = Number.isInteger(d.han) ? d.han : null;
    const fu = Number.isInteger(d.fu) ? d.fu : null;
    if (han === null || han < 1) return null;
    if (han >= 13) return { name: '数え役満', cls: 'r-yakuman' };
    if (han >= 11) return { name: '三倍満', cls: 'r-sanbaiman' };
    if (han >= 8) return { name: '倍満', cls: 'r-baiman' };
    if (han >= 6) return { name: '跳満', cls: 'r-haneman' };
    if (han === 5 || (fu !== null && ((han === 4 && fu >= 40) || (han === 3 && fu >= 70)))) return { name: '満貫', cls: 'r-mangan' };
    return null;
  }
  const COMPASS = ['at-bottom', 'at-right', 'at-top', 'at-left'];
  /** Score movement as a compass (seat 0 bottom, like the table). roles: {win:[seats], deal:seat|null} */
  function scoreMoves(r, state, roles) {
    const box = el('div', 'res-scores');
    box.appendChild(el('h4', 'res-sub', '点数移動'));
    const ul = el('ul', 'score-cross');
    ul.setAttribute('aria-label', '点数移動');
    const oya = state && Number.isInteger(state.oya) && state.oya >= 0 && state.oya < 4 ? state.oya : null;
    for (let i = 0; i < 4; i++) {
      const cls = ['sc', COMPASS[i]];
      if (i === 0) cls.push('me');
      if (roles.win.includes(i)) cls.push('win');
      if (roles.deal === i) cls.push('deal');
      const li = el('li', cls.join(' '));
      const nm = el('span', 'sc-name');
      if (oya !== null) nm.appendChild(el('span', 'sc-wind' + (i === oya ? ' oya' : ''), C.seatWind(i, oya)));
      nm.appendChild(el('span', 'sc-who', C.seatLabel(i)));
      if (roles.win.includes(i)) nm.appendChild(el('span', 'sc-tag t-win', '和了'));
      if (roles.deal === i) nm.appendChild(el('span', 'sc-tag t-deal', '放銃'));
      li.appendChild(nm);
      li.appendChild(r.deltas ? deltaSpan(r.deltas[i]) : el('span', 'delta zero', '—'));
      const mv = el('span', 'sc-move');
      mv.appendChild(el('span', 'sc-before', C.fmtScore(r.before ? r.before[i] : NaN)));
      const ar = el('span', 'sc-arrow', ' → '); ar.setAttribute('aria-hidden', 'true'); mv.appendChild(ar);
      mv.appendChild(el('span', 'sc-after', C.fmtScore(r.after ? r.after[i] : NaN)));
      li.appendChild(mv);
      ul.appendChild(li);
    }
    const mid = el('li', 'sc-center');
    mid.setAttribute('aria-hidden', 'true');
    mid.appendChild(el('span', 'scc-round', r.round || ''));
    mid.appendChild(el('span', 'scc-sub', (Number.isInteger(r.honba) ? r.honba : 0) + '本場'));
    ul.appendChild(mid);
    box.appendChild(ul);
    return box;
  }
  function resHead(kindCls, kindText, parts, r) {
    const head = el('header', 'res-head');
    const h = el('h3', 'res-title');
    const k = el('span', 'res-kind ' + kindCls);
    k.appendChild(el('span', 'rk-text', kindText));
    h.appendChild(k);
    const main = el('span', 'rt-main');
    for (const p of parts) main.appendChild(el('span', p[0], p[1]));
    h.appendChild(main);
    head.appendChild(h);
    head.appendChild(el('p', 'res-round', r.round + ' ' + r.honba + '本場 · 供託 ' + r.kyotaku));
    return head;
  }

  function buildResult(container, results, state) {
    for (const r of results) {
      const sec = el('section', 'result ' + (r.kind === 'hora' ? 'hora' : 'ryukyoku'));
      if (r.kind === 'hora') {
        const d = r.detail || {};
        const who = r.actor !== null ? C.seatLabel(r.actor) : '?';
        const parts = [['rt-who', who], ['rt-verb', r.tsumo ? ' のツモ和了' : ' の和了']];
        if (!r.tsumo && r.target !== null) parts.push(['rt-deal', '放銃: ' + C.seatLabel(r.target)]);
        sec.appendChild(resHead(r.tsumo ? 'tsumo' : 'ron', r.tsumo ? 'ツモ' : 'ロン', parts, r));
        const handLine = el('div', 'res-hand');
        let hand = Array.isArray(d.hand) ? d.hand.filter(C.isKnownTile) : null;
        if (!hand && r.actor !== null && state && state.players[r.actor].known) {
          const p = state.players[r.actor];
          hand = p.hand.slice();
          if (p.drawn && p.drawn !== '?' && p.drawn !== d.win_tile) hand.push(p.drawn);
        }
        const tilesBox = el('div', 'rh-tiles');
        if (hand && hand.length) {
          tilesBox.appendChild(U.tileRow(C.sortTiles(hand), 'res-tiles'));
          const melds = Array.isArray(d.melds) ? d.melds : [];
          for (const m of melds) {
            if (!m || !Array.isArray(m.tiles)) continue;
            const tiles = m.tiles.filter(C.isKnownTile).map((x, i) => ({ pai: x, down: m.type === 'ankan' && (i === 0 || i === 3) }));
            tilesBox.appendChild(U.meld({ type: m.type, tiles }));
          }
          if (C.isKnownTile(d.win_tile)) {
            const w = el('span', 'win-tile');
            w.appendChild(el('span', 'wlabel', r.tsumo ? 'ツモ牌' : 'ロン牌'));
            w.appendChild(U.tile(d.win_tile, { glow: true, label: '和了牌 ' + C.tileName(d.win_tile) }));
            tilesBox.appendChild(w);
          }
        } else tilesBox.appendChild(el('p', 'muted', '手牌の詳細はありません'));
        handLine.appendChild(tilesBox);
        const dm = Array.isArray(d.dora_markers) && d.dora_markers.length ? d.dora_markers : r.doraMarkers;
        const um = Array.isArray(d.ura_markers) && d.ura_markers.length ? d.ura_markers : r.uraMarkers;
        const dl = el('div', 'res-dora');
        const dd = el('div', 'dora-row'); dd.appendChild(el('span', 'lbl', 'ドラ表示牌'));
        const dTiles = (dm || []).filter(C.isKnownTile);
        if (dTiles.length) dd.appendChild(U.tileRow(dTiles, 'mini')); else dd.appendChild(el('span', 'muted', '—'));
        dl.appendChild(dd);
        const ud = el('div', 'dora-row ura'); ud.appendChild(el('span', 'lbl', '裏ドラ表示牌'));
        const uTiles = (um || []).filter(C.isKnownTile);
        if (uTiles.length) ud.appendChild(U.tileRow(uTiles, 'mini')); else ud.appendChild(el('span', 'muted', 'なし'));
        dl.appendChild(ud);
        handLine.appendChild(dl);
        sec.appendChild(handLine);

        const grid = el('div', 'res-grid');
        const left = el('div', 'res-yakubox');
        const yaku = (Array.isArray(d.yaku) ? d.yaku : []).filter(y => y && typeof y.name === 'string');
        if (yaku.length) {
          const ul = el('ul', 'yaku');
          for (const y of yaku) {
            const li = el('li');
            li.appendChild(el('span', 'y-name', y.name.slice(0, 40)));
            li.appendChild(el('span', 'y-han', d.yakuman ? '役満' : Number.isInteger(y.han) ? y.han + '翻' : '—'));
            ul.appendChild(li);
          }
          left.appendChild(ul);
        }
        const total = el('div', 'res-total yn-' + Math.min(yaku.length, 12));
        const pts = el('p', 'res-points');
        if (d.yakuman) { /* the rank title below says 役満 */ }
        else if (Number.isInteger(d.han) || Number.isInteger(d.fu)) pts.appendChild(el('strong', 'hanfu', (Number.isInteger(d.han) ? d.han + '翻 ' : '') + (Number.isInteger(d.fu) ? d.fu + '符' : '')));
        const rank = handRank(d);
        if (rank) pts.appendChild(el('span', 'res-rank ' + rank.cls, rank.name));
        const pv = el('span', 'pts');
        if (Number.isInteger(d.points)) { pv.textContent = C.fmtScore(d.points); pv.appendChild(el('small', 'pts-unit', '点')); }
        else if (r.deltas && r.actor !== null) { pv.textContent = C.fmtDelta(r.deltas[r.actor]); pv.appendChild(el('small', 'pts-unit', '点(供託・本場込み)')); }
        else { pv.textContent = '点数不明'; pv.classList.add('unknown'); }
        pts.appendChild(pv);
        total.appendChild(pts);
        left.appendChild(total);
        grid.appendChild(left);
        grid.appendChild(scoreMoves(r, state, { win: r.actor !== null ? [r.actor] : [], deal: !r.tsumo && r.target !== null ? r.target : null }));
        sec.appendChild(grid);
      } else {
        const d = r.detail || {};
        sec.appendChild(resHead('ryukyoku', '流局', [['rt-who', r.reason || '流局']], r));
        const hands = d.hands && typeof d.hands === 'object' ? d.hands : {};
        const grid = el('div', 'res-grid');
        const ul = el('ul', 'tenpai-list');
        ul.setAttribute('aria-label', '聴牌と公開手牌');
        for (let i = 0; i < 4; i++) {
          const h = Object.prototype.hasOwnProperty.call(hands, String(i)) && Array.isArray(hands[String(i)]) ? hands[String(i)].filter(C.isKnownTile) : null;
          const tp = Array.isArray(d.tenpai) ? (d.tenpai[i] ? 'tenpai' : 'noten') : 'unknown';
          const li = el('li', 'tp-row ' + tp + (i === 0 ? ' me' : ''));
          li.appendChild(el('span', 'tp-name', C.seatLabel(i)));
          li.appendChild(el('span', 'tp-badge', tp === 'tenpai' ? '聴牌' : tp === 'noten' ? 'ノーテン' : '—'));
          li.appendChild(h && h.length ? U.tileRow(C.sortTiles(h), 'mini') : el('span', 'tp-closed', '非公開'));
          ul.appendChild(li);
        }
        grid.appendChild(ul);
        grid.appendChild(scoreMoves(r, state, { win: [], deal: null }));
        sec.appendChild(grid);
      }
      container.appendChild(sec);
    }
  }

  const PLACE_MSG = ['', 'トップ獲得、おめでとうございます。', '2着。あと一歩でした。', '3着。次の対局で巻き返しましょう。', '4着。次の対局で巻き返しましょう。'];
  function buildFinal(container, fin) {
    const sec = el('section', 'result final');
    sec.appendChild(el('h3', 'res-title sr-only', '最終結果'));
    const rk = (x) => [1, 2, 3, 4].includes(x) ? x : 0;
    const my = rk(fin.ranks[0]);
    const call = el('p', 'final-place p' + my);
    call.appendChild(el('span', 'fp-lbl', 'あなたの順位'));
    const big = el('strong', 'fp-rank', my ? String(my) : '—');
    if (my) big.appendChild(el('small', null, '位'));
    call.appendChild(big);
    if (PLACE_MSG[my]) call.appendChild(el('span', 'fp-msg', PLACE_MSG[my]));
    sec.appendChild(call);
    const order = [0, 1, 2, 3].sort((a, b) => fin.ranks[a] - fin.ranks[b]);
    const ol = el('ol', 'rank-cards');
    ol.setAttribute('aria-label', '最終順位');
    for (const i of order) {
      const n = rk(fin.ranks[i]);
      const li = el('li', 'rank-card r' + n + (i === 0 ? ' me' : ''));
      const badge = el('span', 'rc-rank', n ? String(n) : '—');
      if (n) badge.appendChild(el('small', null, '位'));
      li.appendChild(badge);
      li.appendChild(el('span', 'rc-name', C.seatLabel(i)));
      const sc = el('span', 'rc-score', C.fmtScore(fin.scores[i]));
      sc.appendChild(el('small', null, '点'));
      li.appendChild(sc);
      ol.appendChild(li);
    }
    sec.appendChild(ol);
    container.appendChild(sec);
  }

  let dialogPurpose = null;
  function openResultDialog(title, build, actions, purpose) {
    const d = $('result-dialog');
    const body = $('result-body'); clear(body);
    const h = el('h2', 'result-heading', title); h.id = 'result-title';
    body.appendChild(h);
    build(body);
    d.classList.toggle('is-final', purpose === 'final');
    d.classList.toggle('is-kyoku', purpose === 'kyoku');
    d.classList.toggle('is-ryukyoku', purpose === 'kyoku' && !body.querySelector('.result.hora'));
    d.classList.toggle('is-multi', body.querySelectorAll('.result').length > 1);
    const act = $('result-actions'); clear(act);
    let first = null;
    for (const a of actions) {
      const b = el('button', a.cls || 'secondary', a.label); b.type = 'button';
      b.addEventListener('click', a.onClick);
      act.appendChild(b);
      if (a.primary) first = b;
    }
    dialogPurpose = purpose;
    if (!d.open) d.showModal();
    body.scrollTop = 0;
    (first || act.querySelector('button')).focus();
  }
  function closeDialogs() {
    for (const id of ['result-dialog', 'settings-dialog', 'confirm-dialog']) { const d = $(id); if (d.open) d.close(); }
  }
  function showKyokuResult(results) {
    if (screen !== 'live') { live.blocked = true; return; }
    const title = results.some(r => r.kind === 'hora') ? (results.length > 1 ? '和了(ダブロン)' : '和了') : '流局';
    announce(title + 'しました。結果を表示しています');
    openResultDialog(title, (body) => buildResult(body, results, live.state),
      [{ label: '次の局へ', cls: 'primary', primary: true, onClick: () => { $('result-dialog').close(); } }], 'kyoku');
  }
  function onResultClose() {
    if (dialogPurpose === 'kyoku') { dialogPurpose = null; live.blocked = false; pump(); }
    else dialogPurpose = null;
  }
  function showFinal() {
    renderSide();
    const fin = live.state.final || { scores: live.scores || live.state.scores, ranks: live.ranks || C.computeRanks(live.state.scores) };
    announce('対局終了。あなたは ' + fin.ranks[0] + '位です');
    openResultDialog('対局終了', (body) => buildFinal(body, fin), finalActions(), 'final');
  }
  function finalActions() {
    return [
      { label: '牌譜を保存', onClick: () => saveLiveFile() },
      { label: '牌譜を見る', onClick: () => { $('result-dialog').close(); viewLiveReplay(); } },
      { label: '全員の手牌を開示して見る', onClick: () => { $('result-dialog').close(); reveal(); } },
      { label: '新しい対局', cls: 'primary', primary: true, onClick: () => { $('result-dialog').close(); showScreen('top'); } },
      { label: '閉じる', cls: 'quiet', onClick: () => $('result-dialog').close() },
    ];
  }

  // ------------------------------------------------------------ records
  function liveRecord() {
    if (live.revealRecord) return live.revealRecord;
    return C.buildRecord({ events: knownEvents(live.events), done: live.done, mode: live.mode, created: live.created,
      ai: live.ai, scores: live.scores, ranks: live.ranks, reveal: 'seat0' });
  }
  let saveTimer = null;
  function saveHistorySoon(now) { clearTimeout(saveTimer); saveTimer = setTimeout(saveHistory, now ? 0 : 1200); }
  async function saveHistory() {
    clearTimeout(saveTimer);
    if (!store || !live.historyId || !live.events.length) return;
    const entry = { id: live.historyId, gameId: live.gameId, record: liveRecord(),
      status: live.done ? 'complete' : live.lost ? 'interrupted' : live.error ? 'error' : 'in-progress', lastScores: live.state.scores.slice() };
    try {
      const r = await store.save(entry);
      if (r.pruned) toast('履歴の上限(' + store.MAX_ENTRIES + '件)を超えたため、古い牌譜を ' + r.pruned + ' 件整理しました');
    } catch (e) { toast('ブラウザ内への牌譜の保存に失敗しました。必要なら「牌譜を保存」でファイルに書き出してください', 6000); }
    if (screen === 'top') renderHistory();
  }
  /** Strip internal fields for export. */
  function exportable(rec) {
    const out = { format: C.FORMAT_V2, app: 'mahjong-ai/browser_game', created: rec.created || new Date().toISOString(), saved: new Date().toISOString(),
      mode: rec.mode || 'east', rules: '4p-red', complete: !!rec.complete, perspective: 0, reveal: rec.reveal === 'all' ? 'all' : 'seat0',
      players: rec.players, ai: rec.ai || null, events: rec.events, final: rec.complete ? rec.final : null, event_count: rec.events.length };
    if (!out.complete) out.note = '途中までの牌譜(未完)';
    return out;
  }
  function download(rec) {
    const blob = new Blob([JSON.stringify(rec)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = el('a'); a.href = url; a.download = C.recordFileName(rec); a.hidden = true;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
    toast((rec.complete ? '牌譜を保存しました: ' : '途中まで(未完)の牌譜を保存しました: ') + a.download);
  }
  function saveLiveFile() {
    if (!live.events.length) { toast('まだ保存できる牌譜がありません'); return; }
    try { download(exportable(C.validateReplay(liveRecord()))); } catch (err) { toast('牌譜を書き出せません: ' + err.message); }
  }
  function viewLiveReplay() {
    if (!live.events.length) { toast('まだ牌譜がありません'); return; }
    let rec;
    try { rec = C.validateReplay(liveRecord()); } catch (err) { toast('牌譜を表示できません: ' + err.message, 6000); return; }
    openReplay(rec, 'live', live.done ? 'この対局の牌譜' : 'この対局のここまでの牌譜(進行中)', true);
  }
  async function reveal() {
    if (!live.gameId) return;
    if (live.revealRecord) { openReplay(C.validateReplay(live.revealRecord), 'reveal', '全員の手牌を開示した牌譜'); return; }
    try {
      const data = await api('/api/reveal', { game_id: live.gameId });
      if (!Array.isArray(data.events)) throw { message: '応答が不正です' };
      const raw = C.buildRecord({ events: knownEvents(data.events), done: true, mode: live.mode, created: live.created, ai: live.ai, scores: live.scores, ranks: live.ranks, reveal: 'all' });
      const rec = C.validateReplay(raw);
      live.revealRecord = raw;
      saveHistorySoon(true);
      openReplay(rec, 'reveal', '全員の手牌を開示した牌譜');
    } catch (err) {
      toast(err && err.code === 'not_done' ? '対局が終わるまで全開示はできません' : err && err.code === 'no_game' ? 'サーバー上にこの対局がもうないため、全開示できません' : '全開示に失敗しました: ' + (err && err.message), 6000);
    }
  }

  async function loadFile(file) {
    const errBox = $('load-error');
    errBox.hidden = true;
    if (!file) return;
    try {
      if (file.size > C.MAX_FILE_BYTES) throw new C.ReplayError('牌譜ファイルが大きすぎます(上限 5MB)');
      const text = await file.text();
      const rec = C.parseReplayText(text);
      const name = String(file.name || '').replace(/[\u0000-\u001f\u007f]/g, '').slice(0, 60);
      openReplay(rec, 'file', 'ファイル: ' + name);
    } catch (err) {
      errBox.textContent = '読み込めませんでした: ' + (err instanceof C.ReplayError ? err.message : 'ファイルを読み取れません');
      errBox.hidden = false;
      errBox.focus();
    }
  }

  // ------------------------------------------------------------ replay viewer
  function openReplay(rec, source, label, atEnd) {
    closeDialogs();
    stopReplayPlay();
    replay.record = rec; replay.source = source; replay.label = label;
    replay.kyokus = C.kyokuIndex(rec.events);
    const first = replay.kyokus.length ? replay.kyokus[0].index + 1 : 0;
    replay.pos = atEnd ? rec.events.length : first;
    replay.state = null;
    const sel = $('rp-kyoku'); clear(sel);
    replay.kyokus.forEach((k, i) => { const o = el('option', null, k.label); o.value = String(i); sel.appendChild(o); });
    const seek = $('rp-seek'); seek.max = String(rec.events.length); seek.value = String(replay.pos);
    showScreen('replay');
  }
  function foldWithLogs(events, n) {
    const s = C.createState(); const logs = [];
    for (let i = 0; i < n; i++) {
      try { const out = C.applyEvent(s, events[i]); if (out.log) pushLog(logs, out.log, out.announce); }
      catch (err) { s.warnings.push('畳み込みエラー'); }
    }
    return { s, logs };
  }
  function renderReplay() {
    if (screen !== 'replay' || !replay.record) return;
    const rec = replay.record; const ev = rec.events;
    const r = foldWithLogs(ev, replay.pos);
    replay.state = r.s;
    const s = r.s;
    U.renderTable($('table'), s, { revealAll: rec.reveal === 'all' });
    renderHand(s, false);
    clear($('actions'));
    $('turn-status').textContent = '牌譜再生(閲覧のみ)— 操作はできません';
    $('error-box').hidden = true;
    renderLogList(r.logs);
    // banner
    const b = $('mode-banner'); clear(b); b.hidden = false;
    b.className = 'mode-banner replay';
    b.appendChild(el('strong', null, '牌譜再生(閲覧のみ)'));
    b.appendChild(el('span', null, replay.label));
    b.appendChild(el('span', 'badge ' + (rec.complete ? 'b-done' : 'b-partial'), rec.complete ? '完了' : '途中まで(未完)'));
    if (rec.reveal === 'all') b.appendChild(el('span', 'badge b-reveal', '全員の手牌を表示'));
    if (replay.source === 'file' || replay.source === 'history') b.appendChild(el('span', 'note', '読み込んだ牌譜は閲覧専用です。対局の続きは打てません。'));
    if (!rec.complete) b.appendChild(el('span', 'note', 'この牌譜は途中までです。'));
    // bar
    $('rp-seek').max = String(ev.length); $('rp-seek').value = String(replay.pos);
    $('rp-seek').setAttribute('aria-valuetext', replay.pos + ' / ' + ev.length + ' 手目');
    $('rp-pos').textContent = replay.pos + ' / ' + ev.length;
    let ki = -1; replay.kyokus.forEach((k, i) => { if (k.index < replay.pos) ki = i; });
    $('rp-kyoku').value = String(Math.max(0, ki));
    $('rp-play').textContent = replay.playing ? '❚❚' : '▶';
    $('rp-play').setAttribute('aria-label', replay.playing ? '一時停止' : '再生');
    // inline result
    const box = $('replay-result'); clear(box);
    const lastE = ev[replay.pos - 1];
    if (lastE && ['hora', 'ryukyoku', 'end_kyoku'].includes(lastE.type) && s.results.length) {
      box.appendChild(el('h2', null, '局の結果'));
      buildResult(box, s.results, s);
      box.hidden = false;
    } else if (lastE && lastE.type === 'end_game' && s.final) {
      buildFinal(box, s.final); box.hidden = false;
    } else box.hidden = true;
    renderSide();
    updateTopbar();
  }
  function seek(n) {
    if (!replay.record) return;
    replay.pos = Math.max(0, Math.min(replay.record.events.length, n));
    renderReplay();
  }
  function replayDelay() { return Number($('rp-speed').value) || 500; }
  function stopReplayPlay() { replay.playing = false; clearTimeout(replay.timer); if ($('rp-play')) { $('rp-play').textContent = '▶'; $('rp-play').setAttribute('aria-label', '再生'); } }
  function togglePlay() {
    if (replay.playing) { stopReplayPlay(); return; }
    if (!replay.record) return;
    if (replay.pos >= replay.record.events.length) replay.pos = 0;
    replay.playing = true;
    const tick = () => {
      if (!replay.playing || screen !== 'replay') return;
      if (replay.pos >= replay.record.events.length) { stopReplayPlay(); renderReplay(); return; }
      let n = replay.pos + 1;
      // skip quiet events (tsumo etc.) so each tick shows a visible action
      while (n < replay.record.events.length && isQuiet(replay.record.events[n - 1])) n++;
      let snd = null;
      for (let j = replay.pos; j < n; j++) snd = sfxPick(snd, replay.record.events[j]);
      seek(n);
      sfxPlay(snd);
      const e = replay.record.events[replay.pos - 1];
      const pause = e && ['hora', 'ryukyoku'].includes(e.type) ? 2500 : replayDelay();
      replay.timer = setTimeout(tick, pause);
    };
    renderReplay();
    replay.timer = setTimeout(tick, 50);
  }
  function kyokuJump(dir) {
    const ks = replay.kyokus; if (!ks.length) return;
    let cur = -1; ks.forEach((k, i) => { if (k.index < replay.pos) cur = i; });
    let target;
    if (dir < 0) {
      // if we're in the middle of a kyoku go to its start, else previous
      if (cur >= 0 && replay.pos > ks[cur].index + 1) target = cur; else target = Math.max(0, cur - 1);
    } else target = Math.min(ks.length - 1, cur + 1);
    seek(ks[target].index + 1);
  }

  // ------------------------------------------------------------ side panel
  function renderSide() {
    const inReplay = screen === 'replay';
    const liveActive = !!live.gameId && !live.lost;
    $('side-mode').textContent = inReplay ? 'REPLAY' : 'LIVE';
    $('side-title').textContent = inReplay ? '牌譜を閲覧中' : live.done ? '対局終了' : '対局中';
    const desc = $('side-desc');
    if (inReplay) desc.textContent = replay.label + '。' + (liveActive && !live.done ? '進行中の対局はそのまま保持されています。' : '');
    else desc.textContent = C.modeName(live.mode) + ' · AI: ' + ((live.ai && live.ai.family) || 'Mortal V4') + ' (' + ((live.ai && live.ai.name) || 'mortal-582500') + ') ×3';
    $('btn-view-replay').hidden = inReplay || !live.events.length;
    $('btn-view-replay').textContent = live.done ? '牌譜を見る' : 'ここまでの牌譜を見る';
    $('btn-save-replay').textContent = inReplay ? 'この牌譜を保存' : (live.done ? '牌譜を保存' : '途中までの牌譜を保存');
    $('btn-back-live').hidden = !(inReplay && liveActive);
    $('btn-reveal').hidden = !(live.done && liveActive && (!inReplay || replay.source !== 'reveal'));
    $('btn-new2').hidden = !(live.done || inReplay || live.lost || (live.error && live.error.code !== 'stale'));
    $('btn-show-final').hidden = !(!inReplay && live.done && live.shown >= live.events.length);
    const w = $('side-warn');
    const warns = inReplay ? (replay.record.warnings || []).concat(replay.state ? replay.state.warnings : []) : live.state.warnings;
    if (warns.length) {
      clear(w);
      w.appendChild(el('strong', null, '注意: 牌譜に不整合があります(表示は続けます)'));
      const ul = el('ul');
      warns.slice(0, 5).forEach(x => ul.appendChild(el('li', null, x)));
      if (warns.length > 5) ul.appendChild(el('li', null, '…ほか ' + (warns.length - 5) + ' 件'));
      w.appendChild(ul);
      w.hidden = false;
    } else w.hidden = true;
    $('btn-menu').classList.toggle('has-warn', warns.length > 0);
  }

  // ------------------------------------------------------------ settings UI
  function openSettings() {
    const d = $('settings-dialog');
    d.querySelectorAll('input[name="speed"]').forEach(i => { i.checked = i.value === settings.speed; });
    d.querySelectorAll('input[name="tap"]').forEach(i => { i.checked = i.value === settings.tap; });
    d.querySelector('input[name="autoTsumogiri"]').checked = settings.autoTsumogiri;
    d.querySelector('input[name="sound"]').checked = settings.sound;
    closeDrawer(false);
    d.showModal();
  }
  function onSettingsChange(e) {
    const t = e.target;
    if (t.name === 'speed' && Object.prototype.hasOwnProperty.call(SPEEDS, t.value)) settings.speed = t.value;
    if (t.name === 'tap' && ['auto', 'double', 'single'].includes(t.value)) settings.tap = t.value;
    if (t.name === 'autoTsumogiri') settings.autoTsumogiri = t.checked;
    if (t.name === 'sound') { settings.sound = t.checked; if (window.MJSfx) { window.MJSfx.setEnabled(settings.sound); if (settings.sound) sfxPlay('clack'); } }
    saveSettings();
    if (screen === 'live') renderControls();
  }

  // ------------------------------------------------------------ intro decoration
  function introTiles() {
    const box = $('intro-tiles'); clear(box);
    ['1m', '2m', '3m', '5pr', '5p', '6p', '7s', '8s', '9s', 'E', 'E', 'C', 'C', 'P'].forEach(t => box.appendChild(U.tile(t)));
  }

  // ------------------------------------------------------------ wiring
  function wire() {
    document.addEventListener('pointerdown', (e) => { lastPointer = e.pointerType || 'mouse'; }, true);
    $('btn-menu').addEventListener('click', () => { if (drawerOpen()) closeDrawer(); else openDrawer(); });
    $('btn-drawer-close').addEventListener('click', () => closeDrawer());
    $('drawer-scrim').addEventListener('click', () => closeDrawer());
    $('btn-drawer-settings').addEventListener('click', openSettings);
    // any action button in the drawer closes it (the action itself may change the screen)
    $('side-buttons').addEventListener('click', (e) => { if (e.target.closest('button') && e.target.closest('button').id !== 'btn-drawer-settings') closeDrawer(false); });
    for (const k of Object.keys(AUTO_IDS)) $(AUTO_IDS[k]).addEventListener('click', () => toggleAuto(k));
    $('btn-new').addEventListener('click', newGame);
    $('btn-resume').addEventListener('click', resumeGame);
    $('btn-home').addEventListener('click', () => showScreen('top'));
    $('btn-settings').addEventListener('click', openSettings);
    $('settings-dialog').addEventListener('change', onSettingsChange);
    $('btn-load').addEventListener('click', () => $('file-input').click());
    $('file-input').addEventListener('change', (e) => { const f = e.target.files && e.target.files[0]; loadFile(f); e.target.value = ''; });
    const dz = $('drop-zone');
    ['dragenter', 'dragover'].forEach(t => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.add('over'); }));
    ['dragleave', 'drop'].forEach(t => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.remove('over'); }));
    dz.addEventListener('drop', (e) => { const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]; loadFile(f); });
    // prevent the browser from navigating to a dropped file elsewhere
    window.addEventListener('dragover', (e) => e.preventDefault());
    window.addEventListener('drop', (e) => e.preventDefault());

    $('btn-resync').addEventListener('click', () => { $('error-box').hidden = true; live.error = null; resync(false); });
    $('btn-error-top').addEventListener('click', () => showScreen('top'));
    $('btn-view-replay').addEventListener('click', viewLiveReplay);
    $('btn-save-replay').addEventListener('click', () => {
      if (screen === 'replay' && replay.record) { try { download(exportable(replay.record)); } catch (e) { toast('保存できません'); } }
      else saveLiveFile();
    });
    $('btn-back-live').addEventListener('click', () => { if (live.resumeView) resumeGame(); else showScreen('live'); });
    $('btn-reveal').addEventListener('click', reveal);
    $('btn-new2').addEventListener('click', () => showScreen('top'));
    $('btn-show-final').addEventListener('click', showFinal);
    $('result-dialog').addEventListener('close', onResultClose);

    $('rp-first').addEventListener('click', () => seek(0));
    $('rp-last').addEventListener('click', () => seek(Infinity));
    $('rp-prev').addEventListener('click', () => seek(replay.pos - 1));
    $('rp-next').addEventListener('click', () => seek(replay.pos + 1));
    $('rp-prev-k').addEventListener('click', () => kyokuJump(-1));
    $('rp-next-k').addEventListener('click', () => kyokuJump(1));
    $('rp-play').addEventListener('click', togglePlay);
    $('rp-seek').addEventListener('input', (e) => seek(Number(e.target.value)));
    $('rp-kyoku').addEventListener('change', (e) => { const k = replay.kyokus[Number(e.target.value)]; if (k) seek(k.index + 1); });

    document.addEventListener('keydown', (e) => {
      if (document.querySelector('dialog[open]')) return;
      const tg = e.target;
      const tag = tg && tg.tagName;
      if (drawerOpen()) {
        if (e.key === 'Escape') { e.preventDefault(); closeDrawer(); return; }
        const d = $('side-drawer');
        if (e.key === 'Tab') {
          // keep keyboard focus inside the open drawer
          const f = Array.from(d.querySelectorAll('button:not([hidden]):not([disabled]), [tabindex="0"]')).filter(x => x.offsetParent !== null);
          if (f.length) {
            const i = f.indexOf(tg);
            if (e.shiftKey && (i <= 0)) { e.preventDefault(); f[f.length - 1].focus(); }
            else if (!e.shiftKey && (i === f.length - 1 || i < 0)) { e.preventDefault(); f[0].focus(); }
          }
          return;
        }
        if (d.contains(tg)) return;
      }
      if (screen === 'replay') {
        if (tag === 'SELECT' || tag === 'TEXTAREA' || (tag === 'INPUT' && tg.type !== 'range')) return;
        if (tag === 'INPUT' && (e.key === 'ArrowLeft' || e.key === 'ArrowRight' || e.key === 'Home' || e.key === 'End')) return; // native slider
        let handled = true;
        switch (e.key) {
          case 'ArrowLeft': stopReplayPlay(); seek(replay.pos - 1); break;
          case 'ArrowRight': stopReplayPlay(); seek(replay.pos + 1); break;
          case 'Home': stopReplayPlay(); seek(0); break;
          case 'End': stopReplayPlay(); seek(Infinity); break;
          case 'PageUp': stopReplayPlay(); kyokuJump(-1); break;
          case 'PageDown': stopReplayPlay(); kyokuJump(1); break;
          case ' ': if (tag === 'BUTTON') { handled = false; break; } togglePlay(); break;
          default: handled = false;
        }
        if (handled) e.preventDefault();
      } else if (screen === 'live' && tg && tg.classList && tg.classList.contains('hand-tile') && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) {
        const btns = Array.from($('hand').querySelectorAll('button:not([disabled])'));
        const i = btns.indexOf(tg);
        const n = btns[i + (e.key === 'ArrowRight' ? 1 : -1)];
        if (n) { n.focus(); e.preventDefault(); }
      }
    });
  }

  async function boot() {
    loadSettings();
    if (window.MJSfx) window.MJSfx.setEnabled(settings.sound);
    wire();
    introTiles();
    const lb = el('p', 'notice notice-warn', ''); lb.id = 'load-error'; lb.hidden = true; lb.tabIndex = -1; lb.setAttribute('role', 'alert');
    $('drop-zone').appendChild(lb);
    showScreen('top');
    try {
      store = await S.openStore({ indexedDB: window.indexedDB, localStorage: safeLS() });
    } catch (e) {
      store = await S.openStore({});
    }
    renderHistory();
    await checkHealth();
    await checkActive();
  }

  // expose a tiny hook for automated UI tests (read-only info)
  window.MJApp = { get screen() { return screen; }, get live() { return { gameId: live.gameId, seq: live.seq, shown: live.shown, events: live.events.length, choices: live.choices.length, pending: live.pending, blocked: live.blocked, done: live.done }; } };

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();
}());
