/* DOM-independent core logic for the browser mahjong table.
 * Loaded as a classic <script> in the browser (exposes window.MJCore) and via
 * require() in Node tests (module.exports). No DOM access in this file. */
(function (root, factory) {
  'use strict';
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.MJCore = api;
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  // ---------------------------------------------------------------- tiles
  const TILE_RE = /^([1-9][mps]|5[mps]r|[ESWNPFC]|\?)$/;
  const HONORS = ['E', 'S', 'W', 'N', 'P', 'F', 'C'];
  const HONOR_FACE = { E: '東', S: '南', W: '西', N: '北', P: '白', F: '發', C: '中' };
  const SUIT_FACE = { m: '萬', p: '筒', s: '索' };
  const KANJI_NUM = ['', '一', '二', '三', '四', '五', '六', '七', '八', '九'];
  const WINDS = ['東', '南', '西', '北'];
  const SEAT_NAMES = ['あなた', 'AI 1', 'AI 2', 'AI 3'];
  const SEAT_POS = ['自家', '下家', '対面', '上家'];

  function isTile(t) { return typeof t === 'string' && TILE_RE.test(t); }
  function isKnownTile(t) { return isTile(t) && t !== '?'; }
  function isRed(t) { return typeof t === 'string' && t.length === 3 && t[2] === 'r'; }
  /** Tile kind ignoring red-ness: "5mr" -> "5m". */
  function tileKind(t) { return isRed(t) ? t.slice(0, 2) : t; }
  function tileSortKey(t) {
    if (!isKnownTile(t)) return 999;
    const h = HONORS.indexOf(t);
    if (h >= 0) return 300 + h * 2;
    const base = { m: 0, p: 100, s: 200 }[t[1]];
    // red five sorts just before the plain five
    return base + Number(t[0]) * 2 + (isRed(t) ? 0 : 1);
  }
  function sortTiles(list) { return list.slice().sort((a, b) => tileSortKey(a) - tileSortKey(b)); }
  /** Screen-reader name, e.g. "赤五萬", "東", "三索". */
  function tileName(t) {
    if (t === '?' || !isTile(t)) return '伏せ牌';
    if (HONOR_FACE[t]) return HONOR_FACE[t];
    return (isRed(t) ? '赤' : '') + KANJI_NUM[Number(t[0])] + SUIT_FACE[t[1]];
  }
  /** Short visual text, e.g. "赤5萬", "東". Used in logs/buttons. */
  function tileText(t) {
    if (t === '?' || !isTile(t)) return '■';
    if (HONOR_FACE[t]) return HONOR_FACE[t];
    return (isRed(t) ? '赤' : '') + t[0] + SUIT_FACE[t[1]];
  }
  /** Data for rendering a tile face. */
  function tileFace(t) {
    if (!isKnownTile(t)) return { back: true };
    if (HONOR_FACE[t]) return { honor: true, main: HONOR_FACE[t], suit: 'z', id: t, red: false };
    return { honor: false, main: t[0], sub: SUIT_FACE[t[1]], suit: t[1], id: tileKind(t), red: isRed(t) };
  }
  /** Dora indicated by an indicator tile (kind, non-red). */
  function doraFromMarker(t) {
    if (!isKnownTile(t)) return null;
    const k = tileKind(t);
    const h = HONORS.indexOf(k);
    if (h >= 0) return h < 4 ? HONORS[(h + 1) % 4] : HONORS[4 + ((h - 4 + 1) % 3)];
    const n = Number(k[0]);
    return (n === 9 ? 1 : n + 1) + k[1];
  }

  function seatWind(seat, oya) { return WINDS[((seat - oya) % 4 + 4) % 4]; }
  function roundName(bakaze, kyoku) {
    const b = HONOR_FACE[bakaze] || '東';
    const k = Number.isInteger(kyoku) && kyoku >= 1 && kyoku <= 4 ? kyoku : 1;
    return b + k + '局';
  }
  /** Relation of `from` as seen from `seat`: 1=shimocha(right), 2=toimen, 3=kamicha(left). */
  function relation(seat, from) { return ((from - seat) % 4 + 4) % 4; }
  function seatLabel(seat) { return SEAT_NAMES[seat] || '?'; }
  function fmtScore(n) { return Number.isFinite(n) ? n.toLocaleString('ja-JP') : '—'; }
  function fmtDelta(n) { return !Number.isFinite(n) ? '—' : n > 0 ? '+' + fmtScore(n) : n < 0 ? '−' + fmtScore(-n) : '±0'; }

  /** Ranks (1-based) from scores; ties broken by seat order. */
  function computeRanks(scores) {
    const order = [0, 1, 2, 3].sort((a, b) => (scores[b] - scores[a]) || (a - b));
    const ranks = [0, 0, 0, 0];
    order.forEach((seat, i) => { ranks[seat] = i + 1; });
    return ranks;
  }

  // ---------------------------------------------------------------- reducer
  function newPlayer() {
    return {
      known: false,     // concealed tiles are known (seat 0, or revealed replay)
      hand: [],         // concealed tiles excluding the drawn tile (only if known)
      count: 0,         // number of concealed tiles excluding the drawn tile
      drawn: null,      // drawn tile (string, '?' when hidden) or null
      river: [],        // {pai, tsumogiri, sideways, called, calledBy}
      melds: [],        // {type, tiles:[{pai, sideways?, down?}], from, added?}
      riichi: false,    // riichi accepted (stick placed)
      declaring: false, // reach declared, next discard is the declaration tile
      sidewaysPending: false, // declaration tile was called; next discard is sideways
      revealed: null,   // tiles shown at ryukyoku (tenpai)
    };
  }
  function createState() {
    return {
      started: false, inKyoku: false, kyokuNo: 0,
      bakaze: 'E', kyoku: 1, honba: 0, kyotaku: 0, oya: 0,
      doraMarkers: [], wall: 70, scores: [25000, 25000, 25000, 25000],
      players: [newPlayer(), newPlayer(), newPlayer(), newPlayer()],
      current: null, lastDiscard: null, lastCall: null,
      results: [], gameOver: false, final: null, applied: 0, warnings: [],
    };
  }
  function warn(s, msg) { if (s.warnings.length < 200) s.warnings.push('#' + s.applied + ': ' + msg); }
  function okSeat(x) { return Number.isInteger(x) && x >= 0 && x <= 3; }
  function okScores(a) { return Array.isArray(a) && a.length === 4 && a.every(Number.isFinite); }

  function removeTile(s, p, t, label) {
    const i = p.hand.indexOf(t);
    if (i >= 0) { p.hand.splice(i, 1); return true; }
    warn(s, label + ': 手牌に ' + tileText(t) + ' がありません');
    return false;
  }
  /** Merge drawn tile into the concealed hand (before ankan/kakan/discard from hand). */
  function absorbDrawn(p) {
    if (p.drawn !== null) {
      if (p.known) p.hand.push(p.drawn);
      p.count += 1;
      p.drawn = null;
    }
  }

  const CALL_TEXT = { chi: 'チー', pon: 'ポン', daiminkan: 'カン', ankan: 'カン', kakan: 'カン' };

  /** Apply one event. Never throws on inconsistent data; records warnings.
   * Returns {log:string|null, announce:boolean, call:{actor,text}|null}. */
  function applyEvent(s, e) {
    s.applied += 1;
    const out = { log: null, announce: false, call: null };
    if (!e || typeof e !== 'object') { warn(s, '不正なイベント'); return out; }
    const t = e.type;
    const a = e.actor;
    const P = okSeat(a) ? s.players[a] : null;
    const who = okSeat(a) ? seatLabel(a) : '?';
    switch (t) {
      case 'start_game':
        s.started = true; out.log = '対局開始'; break;
      case 'start_kyoku': {
        s.started = true; s.inKyoku = true; s.kyokuNo += 1;
        s.bakaze = ['E', 'S', 'W', 'N'].includes(e.bakaze) ? e.bakaze : 'E';
        s.kyoku = Number.isInteger(e.kyoku) ? e.kyoku : 1;
        s.honba = Number.isInteger(e.honba) ? e.honba : 0;
        s.kyotaku = Number.isInteger(e.kyotaku) ? e.kyotaku : 0;
        s.oya = okSeat(e.oya) ? e.oya : 0;
        if (okScores(e.scores)) s.scores = e.scores.slice();
        s.doraMarkers = isTile(e.dora_marker) ? [e.dora_marker] : [];
        s.wall = 70; s.current = null; s.lastDiscard = null; s.lastCall = null; s.results = [];
        s.players = [newPlayer(), newPlayer(), newPlayer(), newPlayer()];
        const tehais = Array.isArray(e.tehais) ? e.tehais : [];
        for (let i = 0; i < 4; i++) {
          const h = Array.isArray(tehais[i]) ? tehais[i].filter(isTile) : [];
          const p = s.players[i];
          p.count = h.length || 13;
          p.known = h.length > 0 && h.every(isKnownTile);
          p.hand = p.known ? sortTiles(h) : [];
        }
        out.log = roundName(s.bakaze, s.kyoku) + ' ' + s.honba + '本場 開始(親: ' + seatLabel(s.oya) + ')';
        out.announce = true;
        break;
      }
      case 'tsumo':
        if (!P) { warn(s, 'tsumo の actor が不正'); break; }
        if (P.drawn !== null) { warn(s, who + ' が打牌前に再度ツモ'); absorbDrawn(P); }
        s.wall = Math.max(0, s.wall - 1);
        P.drawn = isTile(e.pai) ? e.pai : '?';
        if (P.known && P.drawn === '?') { P.known = false; warn(s, who + ' のツモ牌が不明'); }
        s.current = a;
        break;
      case 'dahai': {
        if (!P) { warn(s, 'dahai の actor が不正'); break; }
        const pai = isTile(e.pai) ? e.pai : '?';
        const tg = e.tsumogiri === true;
        if (tg && P.drawn !== null) {
          if (P.known && P.drawn !== pai) warn(s, who + ' のツモ切り牌がツモ牌と一致しません');
          P.drawn = null;
        } else {
          if (tg) warn(s, who + ' のツモ切りですがツモ牌がありません');
          // Merge the drawn tile first, then remove the discarded tile from the concealed tiles.
          absorbDrawn(P);
          if (P.known) removeTile(s, P, pai, who + ' の打牌');
          P.count = Math.max(0, P.count - 1);
          if (P.known) P.hand = sortTiles(P.hand);
        }
        const sideways = P.declaring || P.sidewaysPending;
        if (P.declaring) P.declaring = false;
        P.sidewaysPending = false;
        P.river.push({ pai, tsumogiri: tg, sideways, called: false, calledBy: null });
        s.lastDiscard = { actor: a, index: P.river.length - 1 };
        s.current = a;
        out.log = who + ': ' + tileText(pai) + (tg ? '(ツモ切り)' : '');
        break;
      }
      case 'chi': case 'pon': case 'daiminkan': {
        if (!P || !okSeat(e.target) || e.target === a) { warn(s, t + ' の actor/target が不正'); break; }
        const consumed = Array.isArray(e.consumed) ? e.consumed.filter(isTile) : [];
        const pai = isTile(e.pai) ? e.pai : '?';
        if (P.known) for (const c of consumed) removeTile(s, P, c, who + ' の' + CALL_TEXT[t]);
        P.count = Math.max(0, P.count - consumed.length);
        const tp = s.players[e.target];
        const last = tp.river[tp.river.length - 1];
        if (last && tileKind(last.pai) === tileKind(pai) && !last.called) {
          last.called = true; last.calledBy = a;
          // Formal rule: if the (sideways) riichi declaration tile is called, the next discard is sideways.
          if (last.sideways) tp.sidewaysPending = true;
        } else warn(s, '鳴かれた牌が河の最後の牌と一致しません');
        const rel = relation(a, e.target);
        const tiles = sortTiles(consumed).map(x => ({ pai: x }));
        const called = { pai, sideways: true };
        if (t === 'chi' || rel === 3) tiles.unshift(called);
        else if (rel === 2) tiles.splice(1, 0, called);
        else tiles.push(called);
        P.melds.push({ type: t, tiles, from: e.target });
        P.drawn = null;
        s.current = a; s.lastDiscard = null;
        s.lastCall = { actor: a, text: CALL_TEXT[t] };
        out.call = s.lastCall;
        out.log = who + ' が' + seatLabel(e.target) + 'から' + CALL_TEXT[t] + '(' + [pai].concat(consumed).map(tileText).join('') + ')';
        out.announce = true;
        break;
      }
      case 'ankan': {
        if (!P) { warn(s, 'ankan の actor が不正'); break; }
        const consumed = Array.isArray(e.consumed) ? e.consumed.filter(isTile) : [];
        absorbDrawn(P);
        if (P.known) for (const c of consumed) removeTile(s, P, c, who + ' の暗槓');
        P.count = Math.max(0, P.count - 4);
        const ts = sortTiles(consumed).map(x => ({ pai: x }));
        if (ts.length === 4) { ts[0].down = true; ts[3].down = true; }
        P.melds.push({ type: 'ankan', tiles: ts, from: a });
        if (P.known) P.hand = sortTiles(P.hand);
        s.lastCall = { actor: a, text: 'カン' }; out.call = s.lastCall;
        out.log = who + ' が暗槓(' + (consumed[1] ? tileText(consumed[1]) : '') + ')'; out.announce = true;
        break;
      }
      case 'kakan': {
        if (!P) { warn(s, 'kakan の actor が不正'); break; }
        const pai = isTile(e.pai) ? e.pai : '?';
        absorbDrawn(P);
        if (P.known) removeTile(s, P, pai, who + ' の加槓');
        P.count = Math.max(0, P.count - 1);
        const meld = P.melds.find(m => m.type === 'pon' && m.tiles.some(x => tileKind(x.pai) === tileKind(pai)));
        if (meld) { meld.type = 'kakan'; meld.added = pai; }
        else { warn(s, '加槓の元になるポンが見つかりません'); P.melds.push({ type: 'kakan', tiles: [{ pai }, { pai }, { pai, sideways: true }], from: a, added: pai }); }
        if (P.known) P.hand = sortTiles(P.hand);
        s.lastCall = { actor: a, text: 'カン' }; out.call = s.lastCall;
        out.log = who + ' が加槓(' + tileText(pai) + ')'; out.announce = true;
        break;
      }
      case 'reach':
        if (!P) { warn(s, 'reach の actor が不正'); break; }
        P.declaring = true;
        s.lastCall = { actor: a, text: 'リーチ' }; out.call = s.lastCall;
        out.log = who + ' がリーチ'; out.announce = true;
        break;
      case 'reach_accepted':
        if (!P) { warn(s, 'reach_accepted の actor が不正'); break; }
        if (!P.riichi) { P.riichi = true; s.scores[a] -= 1000; s.kyotaku += 1; }
        break;
      case 'dora':
        if (isTile(e.dora_marker)) s.doraMarkers.push(e.dora_marker);
        out.log = '新ドラ表示牌: ' + tileText(e.dora_marker);
        break;
      case 'hora': {
        const res = { kind: 'hora', actor: okSeat(a) ? a : null, target: okSeat(e.target) ? e.target : null,
          deltas: okScores(e.deltas) ? e.deltas.slice() : null, uraMarkers: Array.isArray(e.ura_markers) ? e.ura_markers.slice() : [],
          detail: e.detail && typeof e.detail === 'object' ? e.detail : null, before: s.scores.slice(), after: null,
          doraMarkers: s.doraMarkers.slice(), kyotaku: s.kyotaku, honba: s.honba, round: roundName(s.bakaze, s.kyoku) };
        if (okScores(e.scores)) s.scores = e.scores.slice();
        else if (res.deltas) s.scores = s.scores.map((x, i) => x + res.deltas[i]);
        res.after = s.scores.slice();
        s.results.push(res);
        const tsumo = res.detail && typeof res.detail.tsumo === 'boolean' ? res.detail.tsumo : res.actor === res.target;
        res.tsumo = tsumo;
        s.lastCall = { actor: a, text: tsumo ? 'ツモ' : 'ロン' }; out.call = s.lastCall;
        out.log = who + (tsumo ? ' のツモ和了' : ' が' + seatLabel(res.target) + 'からロン和了');
        if (res.deltas && okSeat(a)) out.log += '(' + fmtDelta(res.deltas[a]) + ')';
        out.announce = true;
        break;
      }
      case 'ryukyoku': {
        const d = e.detail && typeof e.detail === 'object' ? e.detail : null;
        const res = { kind: 'ryukyoku', deltas: okScores(e.deltas) ? e.deltas.slice() : null, detail: d,
          reason: d && typeof d.reason_ja === 'string' ? d.reason_ja : (typeof e.reason === 'string' ? e.reason : null),
          before: s.scores.slice(), after: null, round: roundName(s.bakaze, s.kyoku), honba: s.honba, kyotaku: s.kyotaku };
        if (okScores(e.scores)) s.scores = e.scores.slice();
        else if (res.deltas) s.scores = s.scores.map((x, i) => x + res.deltas[i]);
        res.after = s.scores.slice();
        if (d && d.hands && typeof d.hands === 'object') {
          for (let i = 0; i < 4; i++) {
            const h = Object.prototype.hasOwnProperty.call(d.hands, String(i)) ? d.hands[String(i)] : null;
            if (Array.isArray(h)) s.players[i].revealed = sortTiles(h.filter(isKnownTile));
          }
        }
        s.results.push(res);
        out.log = '流局' + (res.reason ? '(' + res.reason + ')' : '');
        out.announce = true;
        s.lastCall = { actor: null, text: '流局' }; out.call = s.lastCall;
        break;
      }
      case 'end_kyoku':
        if (s.results.some(r => r.kind === 'hora')) s.kyotaku = 0;
        s.inKyoku = false; s.current = null;
        break;
      case 'end_game': {
        if (okScores(e.scores)) s.scores = e.scores.slice();
        const ranks = Array.isArray(e.ranks) && e.ranks.length === 4 && e.ranks.every(r => Number.isInteger(r) && r >= 1 && r <= 4)
          ? e.ranks.slice() : computeRanks(s.scores);
        s.gameOver = true; s.inKyoku = false; s.current = null;
        s.final = { scores: s.scores.slice(), ranks };
        out.log = '対局終了: ' + [0, 1, 2, 3].map(i => seatLabel(i) + ' ' + ranks[i] + '位').join(' / ');
        out.announce = true;
        break;
      }
      default:
        warn(s, '未知のイベント ' + String(t).slice(0, 20));
    }
    return out;
  }

  function foldEvents(events, n) {
    const s = createState();
    const end = Math.min(events.length, n === undefined ? events.length : n);
    for (let i = 0; i < end; i++) {
      try { applyEvent(s, events[i]); } catch (err) { warn(s, '畳み込みエラー: ' + String(err && err.message).slice(0, 80)); }
    }
    return s;
  }

  /** Kyoku boundaries for replay navigation: [{index (of start_kyoku), label}] */
  function kyokuIndex(events) {
    const list = [];
    for (let i = 0; i < events.length; i++) {
      const e = events[i];
      if (e && e.type === 'start_kyoku') list.push({ index: i, label: roundName(e.bakaze, e.kyoku) + ' ' + (Number.isInteger(e.honba) ? e.honba : 0) + '本場' });
    }
    return list;
  }

  // ---------------------------------------------------------------- choices
  const ACTION_LABEL = { DISCARD: '打牌', RIICHI: 'リーチ', RON: 'ロン', TSUMO: 'ツモ', PASS: 'スキップ', CHI: 'チー', PON: 'ポン',
    DAIMINKAN: 'カン(大明槓)', ANKAN: 'カン(暗槓)', KAKAN: 'カン(加槓)', KYUSHU_KYUHAI: '九種九牌(流局)' };
  const ACTION_ORDER = ['TSUMO', 'RON', 'RIICHI', 'ANKAN', 'KAKAN', 'DAIMINKAN', 'PON', 'CHI', 'KYUSHU_KYUHAI', 'PASS'];

  /** Find the DISCARD choice for a hand tile. `isDrawn` = the tile is the separately shown drawn tile. */
  function matchDiscard(choices, pai, isDrawn) {
    const ds = (choices || []).filter(c => c && c.type === 'DISCARD' && c.pai === pai);
    const exact = ds.find(c => c.tsumogiri === !!isDrawn);
    if (exact) return exact;
    // Server may omit the flag (null) — accept any with matching tile.
    return ds.find(c => c.tsumogiri !== true && c.tsumogiri !== false) || null;
  }
  /** For riichi declaration: is (pai, isDrawn) an allowed declaration discard? Returns the discard spec or null. */
  function matchRiichiDiscard(choice, pai, isDrawn) {
    if (!choice || !Array.isArray(choice.discards)) return null;
    const ds = choice.discards.filter(d => d && d.pai === pai);
    return ds.find(d => d.tsumogiri === !!isDrawn) || null;
  }
  /** Group non-discard choices into buttons: [{type, label, choices:[...]}] in display order. */
  function groupActions(choices) {
    const groups = new Map();
    for (const c of choices || []) {
      if (!c || c.type === 'DISCARD') continue;
      if (!groups.has(c.type)) groups.set(c.type, []);
      groups.get(c.type).push(c);
    }
    const types = Array.from(groups.keys()).sort((x, y) => {
      const ix = ACTION_ORDER.indexOf(x), iy = ACTION_ORDER.indexOf(y);
      return (ix < 0 ? 99 : ix) - (iy < 0 ? 99 : iy);
    });
    return types.map(type => ({ type, label: ACTION_LABEL[type] || type, choices: groups.get(type) }));
  }
  /** Tiles to show for a call option (consumed + called tile). */
  function choiceTiles(c) {
    const cons = Array.isArray(c.consumed) ? c.consumed.filter(isTile) : [];
    if (c.type === 'ANKAN') return sortTiles(cons.length ? cons : (isTile(c.pai) ? [c.pai] : []));
    const all = cons.slice();
    if (isTile(c.pai) && (c.type === 'CHI' || c.type === 'PON' || c.type === 'DAIMINKAN' || c.type === 'KAKAN')) all.push(c.pai);
    return sortTiles(all);
  }
  function describeChoice(c) {
    const base = ACTION_LABEL[c.type] || c.type;
    if (c.type === 'DISCARD') return '打 ' + tileText(c.pai) + (c.tsumogiri ? '(ツモ切り)' : '');
    const tiles = choiceTiles(c);
    return tiles.length ? base + ' ' + tiles.map(tileText).join('') : base;
  }
  /** Auto tsumogiri condition: riichi accepted and only one DISCARD (tsumogiri) choice. */
  function isAutoTsumogiri(choices, state) {
    if (!Array.isArray(choices) || choices.length !== 1) return false;
    const c = choices[0];
    return !!(c && c.type === 'DISCARD' && c.tsumogiri === true && state && state.players[0].riichi);
  }

  /** Merge a View's events into the local full event array.
   * Returns {events, ok}. ok=false means a gap -> caller should resync from 0. */
  function mergeEvents(existing, view) {
    const base = Number.isInteger(view.event_base) ? view.event_base : 0;
    const incoming = Array.isArray(view.events) ? view.events : [];
    if (base > existing.length) return { events: existing, ok: false };
    const merged = existing.slice(0, base).concat(incoming);
    if (Number.isInteger(view.event_count) && merged.length !== view.event_count) return { events: merged, ok: false };
    return { events: merged, ok: true };
  }

  // ---------------------------------------------------------------- replay records
  const FORMAT_V2 = 'riichi-table-replay-v2';
  const FORMAT_V1 = 'riichi-table-replay-v1';
  const MAX_FILE_BYTES = 5 * 1024 * 1024;
  const MAX_EVENTS = 20000;
  const EVENT_TYPES = ['start_game', 'start_kyoku', 'tsumo', 'dahai', 'chi', 'pon', 'daiminkan', 'ankan', 'kakan',
    'reach', 'reach_accepted', 'dora', 'hora', 'ryukyoku', 'end_kyoku', 'end_game'];
  const MELD_TYPES = ['chi', 'pon', 'daiminkan', 'ankan', 'kakan'];
  const DEFAULT_PLAYERS = ['あなた', 'AI 1 (mortal-582500)', 'AI 2 (mortal-582500)', 'AI 3 (mortal-582500)'];

  class ReplayError extends Error {}
  function own(o, k) { return o !== null && typeof o === 'object' && Object.prototype.hasOwnProperty.call(o, k); }
  function get(o, k) { return own(o, k) ? o[k] : undefined; }
  function isPlainObj(o) { return o !== null && typeof o === 'object' && !Array.isArray(o); }
  function intIn(v, lo, hi) { return Number.isInteger(v) && v >= lo && v <= hi; }
  function cleanStr(v, max) {
    if (typeof v !== 'string') return null;
    // strip control chars; cap length
    return v.replace(/[\u0000-\u001f\u007f\u2028\u2029]/g, '').slice(0, max);
  }
  function tileList(v, max, allowUnknown) {
    if (!Array.isArray(v) || v.length > max) return null;
    for (const t of v) if (!isTile(t) || (!allowUnknown && t === '?')) return null;
    return v.slice();
  }
  function scoreList(v) {
    if (!Array.isArray(v) || v.length !== 4) return null;
    for (const x of v) if (!intIn(x, -10000000, 10000000)) return null;
    return v.slice();
  }

  function sanitizeHoraDetail(d, warnings, i) {
    if (!isPlainObj(d)) return null;
    const out = {};
    const tsumo = get(d, 'tsumo'); out.tsumo = typeof tsumo === 'boolean' ? tsumo : null;
    out.hand = tileList(get(d, 'hand'), 14, false);
    const melds = get(d, 'melds');
    out.melds = [];
    if (Array.isArray(melds) && melds.length <= 4) {
      for (const m of melds) {
        if (!isPlainObj(m)) continue;
        const type = get(m, 'type'); const tiles = tileList(get(m, 'tiles'), 4, false);
        if (MELD_TYPES.includes(type) && tiles) out.melds.push({ type, tiles });
      }
    }
    const wt = get(d, 'win_tile'); out.win_tile = isKnownTile(wt) ? wt : null;
    const han = get(d, 'han'); out.han = intIn(han, 0, 200) ? han : null;
    const fu = get(d, 'fu'); out.fu = intIn(fu, 0, 200) ? fu : null;
    out.yaku = [];
    const yaku = get(d, 'yaku');
    if (Array.isArray(yaku)) {
      for (const y of yaku.slice(0, 40)) {
        if (!isPlainObj(y)) continue;
        const name = cleanStr(get(y, 'name'), 40); const yh = get(y, 'han');
        if (name) out.yaku.push({ name, han: intIn(yh, 0, 200) ? yh : null });
      }
    }
    out.yakuman = get(d, 'yakuman') === true;
    const pts = get(d, 'points'); out.points = intIn(pts, 0, 10000000) ? pts : null;
    out.dora_markers = tileList(get(d, 'dora_markers'), 10, false) || [];
    out.ura_markers = tileList(get(d, 'ura_markers'), 10, false) || [];
    if (!out.hand && own(d, 'hand') && get(d, 'hand') !== null) warnings.push('イベント' + i + ': 和了詳細の手牌が不正のため省略');
    return out;
  }
  function sanitizeRyukyokuDetail(d) {
    if (!isPlainObj(d)) return null;
    const out = { reason: cleanStr(get(d, 'reason'), 40), reason_ja: cleanStr(get(d, 'reason_ja'), 40), tenpai: null, hands: {} };
    const tp = get(d, 'tenpai');
    if (Array.isArray(tp) && tp.length === 4 && tp.every(x => typeof x === 'boolean')) out.tenpai = tp.slice();
    const hands = get(d, 'hands');
    if (isPlainObj(hands)) {
      for (let s = 0; s < 4; s++) {
        const h = tileList(get(hands, String(s)), 14, false);
        if (h) out.hands[String(s)] = h;
      }
    }
    return out;
  }

  /** Validate & rebuild one event from untrusted input. Throws ReplayError on structural problems. */
  function sanitizeEvent(e, i, warnings) {
    const bad = (why) => { throw new ReplayError('イベント ' + i + ' が不正です(' + why + ')'); };
    if (!isPlainObj(e)) bad('オブジェクトではありません');
    const type = get(e, 'type');
    if (typeof type !== 'string' || !EVENT_TYPES.includes(type)) bad('未対応の種類');
    const out = { type };
    const seat = (k, required) => {
      const v = get(e, k);
      if (v === undefined && !required) return;
      if (!intIn(v, 0, 3)) bad(k + ' が 0〜3 ではありません');
      out[k] = v;
    };
    const tile = (k, allowUnknown) => {
      const v = get(e, k);
      if (!isTile(v) || (!allowUnknown && v === '?')) bad(k + ' が牌ではありません');
      out[k] = v;
    };
    const tiles = (k, min, max) => {
      const v = tileList(get(e, k), max, false);
      if (!v || v.length < min) bad(k + ' が不正');
      out[k] = v;
    };
    switch (type) {
      case 'start_game': case 'end_kyoku': break;
      case 'start_kyoku': {
        const bk = get(e, 'bakaze'); if (!['E', 'S', 'W', 'N'].includes(bk)) bad('bakaze'); out.bakaze = bk;
        const ky = get(e, 'kyoku'); if (!intIn(ky, 1, 4)) bad('kyoku'); out.kyoku = ky;
        const hb = get(e, 'honba'); if (!intIn(hb, 0, 1000)) bad('honba'); out.honba = hb;
        const kt = get(e, 'kyotaku'); if (!intIn(kt, 0, 1000)) bad('kyotaku'); out.kyotaku = kt;
        seat('oya', true); tile('dora_marker', false);
        const sc = scoreList(get(e, 'scores')); if (!sc) bad('scores'); out.scores = sc;
        const th = get(e, 'tehais');
        if (!Array.isArray(th) || th.length !== 4) bad('tehais');
        out.tehais = th.map(h => { const l = tileList(h, 14, true); if (!l || l.length < 13) bad('tehais'); return l; });
        break;
      }
      case 'tsumo': seat('actor', true); tile('pai', true); break;
      case 'dahai': {
        seat('actor', true); tile('pai', false);
        const tg = get(e, 'tsumogiri'); out.tsumogiri = tg === true; break;
      }
      case 'chi': case 'pon': case 'daiminkan':
        seat('actor', true); seat('target', true); tile('pai', false);
        tiles('consumed', type === 'daiminkan' ? 3 : 2, type === 'daiminkan' ? 3 : 2); break;
      case 'ankan': seat('actor', true); tiles('consumed', 4, 4); break;
      case 'kakan': seat('actor', true); tile('pai', false); tiles('consumed', 3, 3); break;
      case 'reach': case 'reach_accepted': seat('actor', true); break;
      case 'dora': tile('dora_marker', false); break;
      case 'hora': {
        seat('actor', true); seat('target', true);
        const dl = get(e, 'deltas'); if (dl !== undefined) { const v = scoreList(dl); if (!v) bad('deltas'); out.deltas = v; }
        const um = get(e, 'ura_markers'); if (um !== undefined) { const v = tileList(um, 10, false); if (!v) bad('ura_markers'); out.ura_markers = v; }
        const sc = get(e, 'scores'); if (sc !== undefined && sc !== null) { const v = scoreList(sc); if (v) out.scores = v; else warnings.push('イベント' + i + ': scores が不正のため省略'); }
        const d = get(e, 'detail'); if (d !== undefined && d !== null) { out.detail = sanitizeHoraDetail(d, warnings, i); if (!out.detail) warnings.push('イベント' + i + ': 和了詳細が不正のため省略'); }
        break;
      }
      case 'ryukyoku': {
        const dl = get(e, 'deltas'); if (dl !== undefined) { const v = scoreList(dl); if (!v) bad('deltas'); out.deltas = v; }
        const r = cleanStr(get(e, 'reason'), 40); if (r) out.reason = r;
        const sc = get(e, 'scores'); if (sc !== undefined && sc !== null) { const v = scoreList(sc); if (v) out.scores = v; }
        const d = get(e, 'detail'); if (d !== undefined && d !== null) { out.detail = sanitizeRyukyokuDetail(d); }
        break;
      }
      case 'end_game': {
        const sc = get(e, 'scores'); if (sc !== undefined && sc !== null) { const v = scoreList(sc); if (v) out.scores = v; }
        const rk = get(e, 'ranks');
        if (Array.isArray(rk) && rk.length === 4 && rk.every(x => intIn(x, 1, 4))) out.ranks = rk.slice();
        break;
      }
    }
    return out;
  }

  /** Validate an untrusted parsed JSON value as a replay record.
   * Returns a sanitized new record {format, ..., events, complete, warnings}. Throws ReplayError. */
  function validateReplay(data) {
    if (!isPlainObj(data)) throw new ReplayError('牌譜ファイルの形式ではありません(オブジェクトではありません)');
    const format = get(data, 'format');
    if (format !== FORMAT_V2 && format !== FORMAT_V1) throw new ReplayError('このアプリの牌譜ファイルではありません(format が不一致)');
    const events = get(data, 'events');
    if (!Array.isArray(events)) throw new ReplayError('events が配列ではありません');
    if (events.length === 0) throw new ReplayError('イベントが空です');
    if (events.length > MAX_EVENTS) throw new ReplayError('イベント数が上限(' + MAX_EVENTS + ')を超えています');
    const warnings = [];
    const clean = events.map((e, i) => sanitizeEvent(e, i, warnings));
    const hasEnd = clean.some(e => e.type === 'end_game');
    const claimed = get(data, 'complete');
    if (claimed === true && !hasEnd) warnings.push('ファイルは「完了」と記載していますが終局イベントがないため、途中までの牌譜として扱います');
    const mode = get(data, 'mode');
    const reveal = format === FORMAT_V2 && get(data, 'reveal') === 'all' ? 'all' : 'seat0';
    const playersIn = get(data, 'players');
    const players = DEFAULT_PLAYERS.slice();
    if (Array.isArray(playersIn) && playersIn.length === 4) {
      playersIn.forEach((p, i) => { const s = cleanStr(p, 40); if (s) players[i] = s; });
    }
    let final = null;
    const f = get(data, 'final');
    if (isPlainObj(f)) {
      const sc = scoreList(get(f, 'scores')); const rk = get(f, 'ranks');
      if (sc && Array.isArray(rk) && rk.length === 4 && rk.every(x => intIn(x, 1, 4))) final = { scores: sc, ranks: rk.slice() };
    }
    if (!final && hasEnd) { const st = foldEvents(clean); final = st.final; }
    if (!hasEnd) final = null;
    const aiIn = get(data, 'ai');
    let ai = null;
    if (isPlainObj(aiIn)) ai = { name: cleanStr(get(aiIn, 'name'), 60), family: cleanStr(get(aiIn, 'family'), 60),
      steps: intIn(get(aiIn, 'steps'), 0, 1e12) ? get(aiIn, 'steps') : null, device: cleanStr(get(aiIn, 'device'), 20) };
    // Hidden-info sanity: a seat0-perspective record must not contain other seats' tiles; if it does, treat as reveal=all.
    let revealOut = reveal;
    if (reveal === 'seat0') {
      const leaks = clean.some(e => (e.type === 'tsumo' && e.actor !== 0 && e.pai !== '?') ||
        (e.type === 'start_kyoku' && e.tehais.slice(1).some(h => h.some(t => t !== '?'))));
      if (leaks) { revealOut = 'all'; warnings.push('他家の牌が含まれているため、全員の手牌を表示する牌譜として扱います'); }
    }
    return {
      format: FORMAT_V2, sourceFormat: format, app: 'mahjong-ai/browser_game',
      created: cleanStr(get(data, 'created'), 40), saved: cleanStr(get(data, 'saved'), 40),
      mode: mode === 'east' || mode === 'half' ? mode : null, rules: '4p-red',
      complete: hasEnd, perspective: 0, reveal: revealOut, players, ai, events: clean, final,
      event_count: clean.length, warnings,
    };
  }

  /** Parse file text with size check. Throws ReplayError with a Japanese message. */
  function parseReplayText(text) {
    if (typeof text !== 'string') throw new ReplayError('ファイルを読み込めませんでした');
    if (text.length > MAX_FILE_BYTES) throw new ReplayError('牌譜ファイルが大きすぎます(上限 5MB)');
    let data;
    try { data = JSON.parse(text); } catch (err) { throw new ReplayError('JSON として読み込めません(ファイルが壊れているか、牌譜ではありません)'); }
    return validateReplay(data);
  }

  /** Build an exportable v2 record from a live game. */
  function buildRecord(opts) {
    const events = opts.events || [];
    const complete = !!opts.done && events.some(e => e && e.type === 'end_game');
    let final = null;
    if (complete) {
      const st = foldEvents(events);
      const scores = okScores(opts.scores) ? opts.scores.slice() : (st.final ? st.final.scores : st.scores.slice());
      const ranks = Array.isArray(opts.ranks) && opts.ranks.length === 4 ? opts.ranks.slice() : computeRanks(scores);
      final = { scores, ranks };
    }
    const now = opts.now || new Date().toISOString();
    const rec = {
      format: FORMAT_V2, app: 'mahjong-ai/browser_game', created: opts.created || now, saved: now,
      mode: opts.mode === 'half' ? 'half' : 'east', rules: '4p-red', complete, perspective: 0,
      reveal: opts.reveal === 'all' ? 'all' : 'seat0', players: DEFAULT_PLAYERS.slice(),
      ai: opts.ai || null, events: events.slice(), final, event_count: events.length,
    };
    if (!complete) rec.note = '途中までの牌譜(未完)';
    return rec;
  }
  function recordFileName(rec, date) {
    const d = date || new Date();
    const p = (n) => String(n).padStart(2, '0');
    const stamp = d.getFullYear() + p(d.getMonth() + 1) + p(d.getDate()) + '-' + p(d.getHours()) + p(d.getMinutes());
    return 'mahjong-replay-' + stamp + (rec.reveal === 'all' ? '-reveal' : '') + (rec.complete ? '' : '-partial') + '.json';
  }
  function modeName(m) { return m === 'half' ? '半荘戦' : m === 'east' ? '東風戦' : '形式不明'; }

  return {
    TILE_RE, HONOR_FACE, WINDS, SEAT_NAMES, SEAT_POS, ACTION_LABEL, FORMAT_V1, FORMAT_V2, MAX_FILE_BYTES, MAX_EVENTS, EVENT_TYPES,
    isTile, isKnownTile, isRed, tileKind, tileSortKey, sortTiles, tileName, tileText, tileFace, doraFromMarker,
    seatWind, roundName, relation, seatLabel, fmtScore, fmtDelta, computeRanks,
    createState, applyEvent, foldEvents, kyokuIndex,
    matchDiscard, matchRiichiDiscard, groupActions, choiceTiles, describeChoice, isAutoTsumogiri, mergeEvents,
    ReplayError, validateReplay, parseReplayText, buildRecord, recordFileName, modeName,
  };
}));
