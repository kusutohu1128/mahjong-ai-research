/* Replay history persistence: IndexedDB -> localStorage -> memory fallback.
 * Works in browser (window.MJStore) and Node tests (module.exports, inject backends). */
(function (root, factory) {
  'use strict';
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.MJStore = api;
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const MAX_ENTRIES = 50;
  const DB_NAME = 'mahjong-ai-browser';
  const DB_STORE = 'replays';
  const LS_KEY = 'mj.history.v2';

  function summarize(entry) {
    return {
      id: entry.id, gameId: entry.gameId || null, updated: entry.updated, created: entry.record.created,
      mode: entry.record.mode, complete: !!entry.record.complete, reveal: entry.record.reveal,
      final: entry.record.final || null, eventCount: entry.record.events.length, status: entry.status || null,
      lastScores: entry.lastScores || null,
    };
  }

  // ---- backends: all expose async getAll(), put(entry), del(id)
  function memoryBackend() {
    const map = new Map();
    return {
      kind: 'memory',
      async getAll() { return Array.from(map.values()); },
      async put(e) { map.set(e.id, e); },
      async del(id) { map.delete(id); },
    };
  }
  function localStorageBackend(ls) {
    const read = () => { try { const v = JSON.parse(ls.getItem(LS_KEY) || '[]'); return Array.isArray(v) ? v : []; } catch (e) { return []; } };
    return {
      kind: 'localStorage',
      async getAll() { return read(); },
      async put(e) { const all = read().filter(x => x && x.id !== e.id); all.push(e); ls.setItem(LS_KEY, JSON.stringify(all)); },
      async del(id) { ls.setItem(LS_KEY, JSON.stringify(read().filter(x => x && x.id !== id))); },
    };
  }
  function idbBackend(idb) {
    let dbp = null;
    const open = () => dbp || (dbp = new Promise((resolve, reject) => {
      const req = idb.open(DB_NAME, 1);
      req.onupgradeneeded = () => { req.result.createObjectStore(DB_STORE, { keyPath: 'id' }); };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
      req.onblocked = () => reject(new Error('blocked'));
    }));
    const tx = (mode, fn) => open().then(db => new Promise((resolve, reject) => {
      const t = db.transaction(DB_STORE, mode);
      const st = t.objectStore(DB_STORE);
      let result;
      const r = fn(st);
      if (r) r.onsuccess = () => { result = r.result; };
      t.oncomplete = () => resolve(result);
      t.onerror = () => reject(t.error);
      t.onabort = () => reject(t.error || new Error('aborted'));
    }));
    return {
      kind: 'indexedDB',
      async probe() { await open(); },
      getAll() { return tx('readonly', st => st.getAll()).then(v => v || []); },
      put(e) { return tx('readwrite', st => st.put(e)); },
      del(id) { return tx('readwrite', st => st.delete(id)); },
    };
  }

  function isQuota(err) {
    return !!err && (err.name === 'QuotaExceededError' || err.name === 'NS_ERROR_DOM_QUOTA_REACHED' || /quota/i.test(String(err.message)));
  }

  /** Create a history store. env: {indexedDB?, localStorage?} */
  async function openStore(env) {
    let backend = null;
    let note = null;
    if (env && env.indexedDB) {
      try { const b = idbBackend(env.indexedDB); await b.probe(); backend = b; } catch (e) { backend = null; }
    }
    if (!backend && env && env.localStorage) {
      try { env.localStorage.setItem('mj.probe', '1'); env.localStorage.removeItem('mj.probe'); backend = localStorageBackend(env.localStorage); } catch (e) { backend = null; }
    }
    if (!backend) { backend = memoryBackend(); note = 'このブラウザでは牌譜を保存できません(メモリのみ)。ページを閉じると履歴は消えます。必要なら「牌譜を保存」でファイルに書き出してください。'; }

    async function list() {
      const all = (await backend.getAll()).filter(e => e && typeof e.id === 'string' && e.record && Array.isArray(e.record.events));
      all.sort((a, b) => String(b.updated).localeCompare(String(a.updated)));
      return all;
    }
    /** Save entry; prunes oldest beyond MAX_ENTRIES (the active entry is never pruned).
     * Returns {pruned:number}. Throws {quota:true} style errors. */
    async function save(entry) {
      entry.updated = new Date().toISOString();
      let pruned = 0;
      try {
        await backend.put(entry);
      } catch (err) {
        if (!isQuota(err)) throw err;
        // Quota: drop the oldest completed entry (not this one) once and retry.
        const all = await list();
        const victim = all.reverse().find(e => e.id !== entry.id);
        if (!victim) throw err;
        await backend.del(victim.id); pruned += 1;
        await backend.put(entry);
      }
      const all = await list();
      if (all.length > MAX_ENTRIES) {
        for (const e of all.slice(MAX_ENTRIES)) { if (e.id !== entry.id) { await backend.del(e.id); pruned += 1; } }
      }
      return { pruned };
    }
    async function get(id) { return (await list()).find(e => e.id === id) || null; }
    async function remove(id) { await backend.del(id); }
    return { kind: backend.kind, note, list, save, get, remove, summarize, MAX_ENTRIES };
  }

  function newId() {
    const r = Math.random().toString(36).slice(2, 10);
    return 'g' + Date.now().toString(36) + r;
  }

  return { openStore, memoryBackend, localStorageBackend, summarize, newId, MAX_ENTRIES, LS_KEY };
}));
