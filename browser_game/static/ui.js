/* DOM rendering helpers for the mahjong table (no network, no app state).
 * All untrusted strings go through textContent only. Exposes window.MJUI. */
(function () {
  'use strict';
  const C = window.MJCore;

  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = String(text);
    return e;
  }
  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }

  // Fixed whitelist of face ids -> class names. Tile strings may come from untrusted
  // replay files, so only names from these tables ever reach classList (never raw input).
  const FACE_IDS = [];
  for (const s of ['m', 'p', 's']) for (let n = 1; n <= 9; n++) FACE_IDS.push(n + s);
  FACE_IDS.push('5mr', '5pr', '5sr', 'E', 'S', 'W', 'N', 'P', 'F', 'C');
  const FACE_CLASS = Object.create(null);
  const KIND_OF = Object.create(null); // face class -> tile kind ("t-5mr" -> "5m")
  for (const id of FACE_IDS) { FACE_CLASS[id] = 't-' + id; KIND_OF['t-' + id] = id.slice(0, 2).replace(/r$/, ''); }
  const SUIT_CLASS = { m: 's-m', p: 's-p', s: 's-s', z: 's-z' };
  const HONOR_CLASS = { E: 'h-E', S: 'h-S', W: 'h-W', N: 'h-N', P: 'h-P', F: 'h-F', C: 'h-C' };
  const PAINT_CLASSES = ['back', 'red'].concat(Object.values(SUIT_CLASS), Object.values(HONOR_CLASS), Object.values(FACE_CLASS));

  /** Fill an element with a tile face (artwork = CSS background of span.face, see tiles.css).
   * Classes: tile + (back | s-<suit> [h-<id>] t-<faceId> [red]). Safe to call again on the same element. */
  function paintTile(e, pai) {
    for (const c of PAINT_CLASSES) e.classList.remove(c);
    for (const n of Array.prototype.slice.call(e.children)) if (n.classList.contains('face')) e.removeChild(n);
    const f = C.tileFace(pai);
    e.classList.add('tile');
    const faceCls = f.back ? null : FACE_CLASS[f.red ? f.id + 'r' : f.id];
    if (!faceCls) { e.classList.add('back'); e.removeAttribute('data-kind'); return e; }
    // kind without red-ness, taken from the whitelist (never raw input) — used for .same highlighting
    e.setAttribute('data-kind', KIND_OF[faceCls]);
    if (SUIT_CLASS[f.suit]) e.classList.add(SUIT_CLASS[f.suit]);
    if (f.honor && HONOR_CLASS[f.id]) e.classList.add(HONOR_CLASS[f.id]);
    e.classList.add(faceCls);
    if (f.red) e.classList.add('red');
    const face = el('span', 'face');
    face.setAttribute('aria-hidden', 'true');
    e.appendChild(face);
    return e;
  }

  /** Non-interactive tile. opts: {side, dim, tg, last, small, label} */
  function tile(pai, opts) {
    const o = opts || {};
    const e = paintTile(el('span'), pai);
    e.setAttribute('role', 'img');
    let label = o.label || C.tileName(pai);
    if (o.side) { e.classList.add('yoko'); }
    if (o.dim) { e.classList.add('dim'); label += '(鳴かれた牌)'; }
    if (o.tg) { e.classList.add('tg'); label += '(ツモ切り)'; }
    if (o.riichi) label += '(リーチ宣言牌)';
    if (o.last) { e.classList.add('last'); label += '(直前の打牌)'; }
    if (o.glow) e.classList.add('glow');
    e.setAttribute('aria-label', label);
    return e;
  }

  function tileRow(list, cls, opts) {
    const r = el('span', 'tile-row ' + (cls || ''));
    for (const t of list) r.appendChild(tile(t, opts));
    return r;
  }

  /** Render one meld. */
  function meld(m, opts) {
    const box = el('span', 'meld m-' + m.type);
    const names = [];
    let sideEl = null;
    for (const t of m.tiles) {
      const tt = tile(t.down ? '?' : t.pai, { side: !!t.sideways });
      if (t.down) tt.classList.add('down');
      if (t.sideways && !sideEl) sideEl = tt;
      box.appendChild(tt);
      names.push(t.down ? '伏せ' : C.tileName(t.pai));
    }
    if (m.added) {
      // kakan: the added tile lies sideways stacked on top of the called (sideways) tile.
      const at = tile(m.added, { side: true });
      at.classList.add('added');
      if (sideEl) {
        const stack = el('span', 'kstack');
        box.replaceChild(stack, sideEl);
        stack.appendChild(at);
        stack.appendChild(sideEl);
      } else box.appendChild(at);
      names.push(C.tileName(m.added));
    }
    const typeName = { chi: 'チー', pon: 'ポン', daiminkan: '大明槓', ankan: '暗槓', kakan: '加槓' }[m.type] || '副露';
    box.setAttribute('role', 'group');
    box.setAttribute('aria-label', typeName + ': ' + names.join('、') + (opts && opts.fromLabel ? '(' + opts.fromLabel + 'から)' : ''));
    return box;
  }

  const ROT = ['r0', 'r1', 'r2', 'r3'];
  // key of the discard that already played its "placed" animation (the table is re-rendered
  // from scratch on every event, so only a NEW lastDiscard animates).
  let placedKey = null;
  let diffTimer = null;

  /** Center console: click / Enter / Space toggles the "score difference vs you" view for a few seconds. */
  function bindCenter(table) {
    const center = table.querySelector('#center');
    if (!center || center.dataset.bound) return;
    center.dataset.bound = '1';
    const toggle = () => {
      const on = !table.classList.contains('show-diff');
      table.classList.toggle('show-diff', on);
      center.setAttribute('aria-pressed', on ? 'true' : 'false');
      if (diffTimer) clearTimeout(diffTimer);
      diffTimer = on ? setTimeout(() => { table.classList.remove('show-diff'); center.setAttribute('aria-pressed', 'false'); diffTimer = null; }, 4000) : null;
    };
    center.addEventListener('click', toggle);
    center.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); toggle(); }
    });
  }

  function stickIcon(cls) { const i = el('span', 'stick-ico ' + cls); i.setAttribute('aria-hidden', 'true'); return i; }

  /** Render the table seats + center from reducer state.
   * opts: {revealAll:boolean, highlightLast:boolean} */
  function renderTable(table, s, opts) {
    const o = opts || {};
    const host = table.querySelector('.tbl-plane') || table;
    bindCenter(table);
    let seats = host.querySelector('.seats');
    if (!seats) { seats = el('div', 'seats'); host.appendChild(seats); }
    clear(seats);
    const ld = s.lastDiscard;
    const ldKey = ld ? [s.kyokuNo, ld.actor, ld.index].join(':') : null;
    const animateLast = ldKey !== null && ldKey !== placedKey;
    placedKey = ldKey;
    for (let seat = 0; seat < 4; seat++) {
      const p = s.players[seat];
      const turn = s.current === seat && s.inKyoku;
      const inRiichi = !!(p.riichi || p.declaring);
      const wrap = el('div', 'seat ' + ROT[seat] + (turn ? ' active' : '') + (inRiichi ? ' in-riichi' : ''));
      wrap.setAttribute('role', 'group');
      wrap.setAttribute('aria-label', C.SEAT_POS[seat] + ' ' + C.seatLabel(seat));

      // score plate on this seat's edge of the center console
      const plate = el('div', 'plate' + (turn ? ' turn' : '') + (seat === 0 ? ' me' : ''));
      const wind = el('span', 'wind' + (seat === s.oya ? ' oya' : ''), C.seatWind(seat, s.oya));
      wind.setAttribute('title', seat === s.oya ? '親' : '子');
      plate.appendChild(wind);
      plate.appendChild(el('span', 'pname', C.seatLabel(seat)));
      if (seat === s.oya) plate.appendChild(el('span', 'oya-mark', '親'));
      plate.appendChild(el('span', 'pscore', C.fmtScore(s.scores[seat])));
      const d = s.scores[seat] - s.scores[0];
      const pd = el('span', 'pdiff' + (seat === 0 ? ' self' : d > 0 ? ' plus' : d < 0 ? ' minus' : ''), seat === 0 ? C.fmtScore(s.scores[0]) : C.fmtDelta(d));
      pd.setAttribute('aria-hidden', 'true');
      plate.appendChild(pd);
      plate.setAttribute('aria-label', C.seatLabel(seat) + '、' + C.seatWind(seat, s.oya) + '家' + (seat === s.oya ? '(親)' : '') +
        '、' + C.fmtScore(s.scores[seat]) + '点' + (p.riichi ? '、リーチ中' : '') + (turn ? '、手番' : ''));
      plate.setAttribute('role', 'note');
      wrap.appendChild(plate);
      if (turn) { const tl = el('div', 'turn-light'); tl.setAttribute('aria-hidden', 'true'); wrap.appendChild(tl); }
      if (inRiichi) {
        // 1000-point stick laid on the table in front of the player
        const st = el('div', 'rstick');
        st.setAttribute('aria-hidden', 'true');
        st.appendChild(el('span', 'dot'));
        wrap.appendChild(st);
      }

      // river: rows of 6, 3rd row unlimited
      const river = el('div', 'river');
      river.setAttribute('role', 'list');
      river.setAttribute('aria-label', C.seatLabel(seat) + 'の河(' + p.river.length + '枚)');
      const rows = [el('div', 'rrow'), el('div', 'rrow'), el('div', 'rrow')];
      p.river.forEach((dd, i) => {
        const isLast = o.highlightLast !== false && ld && ld.actor === seat && ld.index === i;
        const t = tile(dd.pai, { side: dd.sideways, dim: dd.called, tg: dd.tsumogiri, last: isLast, riichi: dd.sideways });
        if (isLast && animateLast) t.classList.add('placed');
        t.setAttribute('role', 'listitem');
        rows[Math.min(2, Math.floor(i / 6))].appendChild(t);
      });
      rows.forEach(r => river.appendChild(r));
      wrap.appendChild(river);

      // strip: concealed hand (opponents), melds
      if (seat !== 0) {
        const strip = el('div', 'strip');
        const handBox = el('span', 'ohand');
        const shown = p.revealed && p.revealed.length ? p.revealed : (p.known && (o.revealAll || seat === 0) ? p.hand : null);
        if (shown) {
          strip.classList.add('open');
          for (const t of shown) handBox.appendChild(tile(t));
          handBox.setAttribute('aria-label', C.seatLabel(seat) + 'の手牌(公開)');
        } else {
          for (let i = 0; i < p.count; i++) handBox.appendChild(paintTile(el('span'), '?'));
          handBox.setAttribute('aria-label', C.seatLabel(seat) + 'の手牌 ' + p.count + '枚(伏せ)');
        }
        handBox.setAttribute('role', 'img');
        if (p.drawn !== null) {
          const dr = shown && p.drawn !== '?' && !(p.revealed && p.revealed.length) ? tile(p.drawn) : paintTile(el('span'), '?');
          dr.classList.add('odrawn');
          dr.setAttribute('aria-hidden', 'true');
          handBox.appendChild(dr);
        }
        strip.appendChild(handBox);
        const mbox = el('span', 'omelds');
        for (const m of p.melds.slice().reverse()) mbox.appendChild(meld(m, { fromLabel: m.from !== seat ? C.seatLabel(m.from) : null }));
        strip.appendChild(mbox);
        wrap.appendChild(strip);
      }
      seats.appendChild(wrap);
    }

    // round panel + console
    const rname = s.started ? C.roundName(s.bakaze, s.kyoku) : '—';
    const round = table.querySelector('#c-round');
    if (round) round.textContent = rname;
    const r2 = table.querySelector('.c-round2'); if (r2) r2.textContent = rname;
    const hb = table.querySelector('#c-honba');
    if (hb) { clear(hb); hb.appendChild(stickIcon('s100')); hb.appendChild(document.createTextNode(s.honba + '本場')); }
    const kt = table.querySelector('#c-kyotaku');
    if (kt) {
      clear(kt);
      kt.appendChild(stickIcon('s1000'));
      kt.appendChild(document.createTextNode('供託 ' + s.kyotaku));
      kt.classList.toggle('has', s.kyotaku > 0);
    }
    const wall = table.querySelector('#c-wall');
    if (wall) {
      clear(wall);
      wall.appendChild(el('span', 'lbl', '残り '));
      wall.appendChild(el('b', 'num', s.wall));
      wall.classList.toggle('low', s.inKyoku && s.wall <= 10);
    }
    const center = table.querySelector('#center');
    if (center) center.setAttribute('aria-label', rname + '、残り' + s.wall + '枚。押すと自分との点差を表示');
    const dora = table.querySelector('#c-dora');
    if (dora) {
      clear(dora);
      const marks = s.doraMarkers.slice(0, 5);
      for (let i = 0; i < 5; i++) dora.appendChild(i < marks.length ? tile(marks[i], { label: 'ドラ表示牌 ' + C.tileName(marks[i]) }) : paintTile(el('span'), '?'));
      dora.setAttribute('aria-label', 'ドラ表示牌: ' + (marks.length ? marks.map(C.tileName).join('、') : 'なし'));
    }
  }

  // call text -> colour kind (whitelist; anything else falls back to "other")
  const CALL_KIND = { 'ポン': 'pon', 'チー': 'chi', 'カン': 'kan', 'リーチ': 'riichi', 'ロン': 'win', 'ツモ': 'win' };

  /** Big call text burst at a seat. opts (optional 5th arg): {kind} to force the colour kind. */
  function callout(layer, seat, text, reduced, opts) {
    if (!layer) return;
    const str = String(text);
    let kind = (opts && CALL_KIND_VALUES.indexOf(opts.kind) >= 0) ? opts.kind : null;
    if (!kind) for (const k of Object.keys(CALL_KIND)) if (str.indexOf(k) === 0) { kind = CALL_KIND[k]; break; }
    const c = el('div', 'callout c' + (Number.isInteger(seat) && seat >= 0 && seat <= 3 ? seat : 'x') + (reduced ? ' reduced' : ''));
    c.setAttribute('data-kind', kind || 'other');
    c.appendChild(el('span', 'co-flash'));
    c.appendChild(el('span', 'co-streak'));
    c.appendChild(el('span', 'co-text', str));
    layer.appendChild(c);
    setTimeout(() => { if (c.parentNode) c.parentNode.removeChild(c); }, reduced ? 900 : 1150);
  }
  const CALL_KIND_VALUES = ['pon', 'chi', 'kan', 'riichi', 'win', 'other'];

  window.MJUI = { el, clear, paintTile, tile, tileRow, meld, renderTable, callout };
}());
