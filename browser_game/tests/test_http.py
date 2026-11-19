"""End-to-end HTTP tests against a real server subprocess (CPU, 127.0.0.1:8771-8773).

Run: CUDA_VISIBLE_DEVICES="" .venv/bin/python -m unittest discover -s browser_game/tests -p 'test_http.py' -v
The server is started through browser_game/run.sh and stopped with kill <pid> in tearDownClass.
"""
import http.client
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from collections import Counter
from pathlib import Path

from test_common import AI, GAME_DIR, ROOT, Policy, Tracker, assert_no_secrets, check_reveal  # noqa: F401

import torch

torch.set_num_threads(2)
assert not torch.cuda.is_available(), 'tests must run with CUDA_VISIBLE_DEVICES=""'

PORT = 8771
BUSY_PORT_PROBE = 8772
STATS = Counter()
CSP = ("default-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data: blob:; "
       "object-src 'none'; base-uri 'none'; frame-ancestors 'none'")


def start_server(port, extra_env=None):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONUNBUFFERED='1')
    env.update(extra_env or {})
    proc = subprocess.Popen(['bash', str(GAME_DIR / 'run.sh'), '--port', str(port)], cwd='/tmp',
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True)
    lines = []

    def pump():
        for line in proc.stdout:
            lines.append(line)
    threading.Thread(target=pump, daemon=True).start()
    return proc, lines


class Client:
    def __init__(self, port):
        self.port = port

    def request(self, method, path, body=None, headers=None, raw=None):
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=120)
        h = {'Host': f'127.0.0.1:{self.port}'}
        data = None
        if raw is not None:
            data = raw
        elif body is not None:
            data = json.dumps(body).encode()
        if data is not None:
            h['Content-Type'] = 'application/json'
        h.update(headers or {})
        conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        for k, v in h.items():
            if v is not None:
                conn.putheader(k, v)
        if data is not None:
            conn.putheader('Content-Length', str(len(data)))
        conn.endheaders()
        if data is not None:
            conn.send(data)
        resp = conn.getresponse()
        payload = resp.read()
        conn.close()
        return resp.status, dict(resp.getheaders()), payload

    def post(self, path, body, **kw):
        status, headers, payload = self.request('POST', path, body, **kw)
        return status, json.loads(payload.decode())


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proc, cls.lines = start_server(PORT)
        deadline = time.time() + 90
        while time.time() < deadline:
            if any('AI: mortal-582500 (CPU)' in line for line in cls.lines):
                break
            if cls.proc.poll() is not None:
                raise RuntimeError('server exited: ' + ''.join(cls.lines))
            time.sleep(0.1)
        else:
            raise RuntimeError('server did not start: ' + ''.join(cls.lines))
        cls.c = Client(PORT)
        from teacher import Teacher
        cls.engine = Teacher('cpu').engine  # only for the test-side Mortal advisor policies

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()  # SIGTERM to our own PID only
        try:
            cls.proc.wait(10)
        except subprocess.TimeoutExpired:
            cls.proc.kill()
            cls.proc.wait(10)
        print('\n[server pid]', cls.proc.pid, 'exit', cls.proc.returncode, flush=True)
        print('[http stats]', json.dumps(dict(sorted(STATS.items())), ensure_ascii=False), flush=True)

    # ------------------------------------------------------------------ helpers
    def new(self, mode='east'):
        st, v = self.c.post('/api/new', {'mode': mode})
        self.assertEqual(st, 200, v)
        return v

    def play(self, mode, policy, use_since=False):
        tracker = Tracker(self)
        v = tracker.check(self.new(mode))
        gid = v['game_id']
        steps = 0
        while not v['done']:
            pick, discard = policy.choose(v['choices'], tracker.events)
            body = {'game_id': gid, 'seq': v['seq'], 'choice': pick['index']}
            if discard is not None:
                body['discard'] = discard
            if use_since:
                body['since'] = len(tracker.events)
            st, nv = self.c.post('/api/action', body)
            self.assertEqual(st, 200, nv)
            if use_since:
                self.assertEqual(nv['event_base'], len(tracker.events))
            v = tracker.check(nv, acted=True)
            if pick['type'] == 'RIICHI':
                self.assertTrue([e for e in tracker.events if e['type'] == 'reach' and e['actor'] == 0])
                if discard is None and not v['done']:
                    self.assertTrue(all(c['type'] == 'DISCARD' for c in v['choices']))
                    self.assertEqual({(c['pai'], c['tsumogiri']) for c in v['choices']},
                                     {(d['pai'], d['tsumogiri']) for d in pick['discards']})
                    STATS['riichi_two_step_view_ok'] += 1
                if discard is not None:
                    last = [e for e in tracker.events if e['type'] == 'dahai' and e['actor'] == 0][-1]
                    self.assertEqual((last['pai'], last['tsumogiri']), (discard['pai'], discard['tsumogiri']))
                    STATS['riichi_atomic_ok'] += 1
            steps += 1
            if steps % 25 == 0:  # occasional full re-sync must equal the incremental stream
                st, full = self.c.post('/api/state', {'game_id': gid})
                self.assertEqual(st, 200)
                tracker.check(full)
        # done: further actions are rejected, reveal works and matches the seat-0 stream
        st, err = self.c.post('/api/action', {'game_id': gid, 'seq': v['seq'], 'choice': 0})
        self.assertEqual((st, err['code']), (400, 'bad_request'))
        st, rv = self.c.post('/api/reveal', {'game_id': gid})
        self.assertEqual(st, 200)
        self.assertEqual(rv['reveal'], 'all')
        assert_no_secrets(self, rv)
        check_reveal(self, rv['events'], tracker.events)
        STATS.update(tracker.stats)
        STATS.update({'picked_' + k: n for k, n in policy.picked.items()})
        if policy.advisor:
            STATS['advisor_unmapped'] += policy.advisor.unmapped
        STATS['games_' + mode] += 1
        return tracker

    # ------------------------------------------------------------------ tests
    def test_01_health_and_static(self):
        st, h, body = self.c.request('GET', '/api/health')
        self.assertEqual(st, 200)
        data = json.loads(body)
        self.assertEqual(data['ok'], True)
        self.assertEqual(data['ai'], AI)
        self.assertEqual(data['modes'], ['east', 'half'])
        self.assertIsInstance(data['active_game'], bool)
        st, h, body = self.c.request('GET', '/')
        self.assertEqual(st, 200)
        self.assertTrue(h['Content-Type'].startswith('text/html'))
        self.assertEqual(h['Content-Security-Policy'], CSP)
        self.assertEqual(h['X-Content-Type-Options'], 'nosniff')
        self.assertEqual(h['Cache-Control'], 'no-store')
        self.assertEqual(body, (GAME_DIR / 'static' / 'index.html').read_bytes())
        for name in os.listdir(GAME_DIR / 'static'):
            if Path(name).suffix in ('.js', '.css', '.html') and (GAME_DIR / 'static' / name).is_file():
                st, h, _ = self.c.request('GET', '/' + name)
                self.assertEqual(st, 200, name)
        for bad in ('/../server.py', '/%2e%2e/server.py', '/server.py', '/..%2fserver.py', '/static/index.html',
                    '/tests/test_http.py', '//etc/passwd', '/.hidden.js', '/nope.js', '/api/nope'):
            st, h, body = self.c.request('GET', bad)
            self.assertEqual(st, 404, bad)
            self.assertNotIn(b'import', body)

    def test_02_host_origin_and_body_checks(self):
        for host in ('evil.com', 'evil.com:%d' % PORT, '127.0.0.1:1', 'localhost', None):
            st, _, body = self.c.request('GET', '/api/health', headers={'Host': host})
            self.assertEqual(st, 403, host)
            st, _, body = self.c.request('GET', '/', headers={'Host': host})
            self.assertEqual(st, 403, host)
            st, _, body = self.c.request('POST', '/api/new', {'mode': 'east'}, headers={'Host': host})
            self.assertEqual(st, 403, host)
        st, _, _ = self.c.request('GET', '/api/health', headers={'Host': f'localhost:{PORT}'})
        self.assertEqual(st, 200)
        for origin in ('http://evil.com', f'http://127.0.0.1:{PORT + 1}', 'null', f'https://127.0.0.1:{PORT}'):
            st, _, body = self.c.request('POST', '/api/new', {'mode': 'east'}, headers={'Origin': origin})
            self.assertEqual(st, 403, origin)
        st, v = self.c.post('/api/new', {'mode': 'east'}, headers={'Origin': f'http://127.0.0.1:{PORT}'})
        self.assertEqual(st, 200)
        # body limits / malformed
        st, _, body = self.c.request('POST', '/api/new', raw=b'{"mode":"east","x":"' + b'a' * 20000 + b'"}')
        self.assertEqual(st, 413)
        self.assertEqual(json.loads(body)['code'], 'bad_request')
        st, _, body = self.c.request('POST', '/api/new', raw=b'{not json')
        self.assertEqual((st, json.loads(body)['code']), (400, 'bad_request'))
        st, _, body = self.c.request('POST', '/api/new', raw=b'[1]')
        self.assertEqual(st, 400)
        st, _, body = self.c.request('POST', '/api/new', raw=b'{"mode":"east"}', headers={'Content-Type': 'text/plain'})
        self.assertEqual(st, 400)
        st, err = self.c.post('/api/new', {'mode': 'south'})
        self.assertEqual((st, err['code']), (400, 'bad_request'))

    def test_03_errors(self):
        v = self.new()
        gid = v['game_id']
        st, err = self.c.post('/api/state', {'game_id': 'nope'})
        self.assertEqual((st, err['code']), (404, 'no_game'))
        self.assertIsInstance(err['error'], str)
        st, err = self.c.post('/api/state', {'game_id': 5})
        self.assertEqual((st, err['code']), (400, 'bad_request'))
        st, err = self.c.post('/api/action', {'game_id': gid, 'seq': v['seq'] + 1, 'choice': 0})
        self.assertEqual((st, err['code']), (409, 'stale'))
        for bad in (True, False, -1, len(v['choices']), '0', 1.5, None, [0]):
            st, err = self.c.post('/api/action', {'game_id': gid, 'seq': v['seq'], 'choice': bad})
            self.assertEqual((st, err['code']), (400, 'bad_request'), bad)
        st, err = self.c.post('/api/action', {'game_id': gid, 'seq': True, 'choice': 0})
        self.assertEqual((st, err['code']), (400, 'bad_request'))
        st, err = self.c.post('/api/action', {'game_id': gid, 'choice': 0})
        self.assertEqual((st, err['code']), (400, 'bad_request'))
        nonriichi = next(c for c in v['choices'] if c['type'] != 'RIICHI')
        st, err = self.c.post('/api/action', {'game_id': gid, 'seq': v['seq'], 'choice': nonriichi['index'],
                                              'discard': {'pai': '1m', 'tsumogiri': False}})
        self.assertEqual((st, err['code']), (400, 'bad_request'))
        st, err = self.c.post('/api/action', {'game_id': gid, 'seq': v['seq'], 'choice': 0, 'discard': 'x'})
        self.assertEqual((st, err['code']), (400, 'bad_request'))
        st, err = self.c.post('/api/state', {'game_id': gid, 'since': 10 ** 6})
        self.assertEqual((st, err['code']), (400, 'bad_request'))
        st, err = self.c.post('/api/reveal', {'game_id': gid})
        self.assertEqual((st, err['code']), (409, 'not_done'))
        st, again = self.c.post('/api/state', {'game_id': gid})
        self.assertEqual(again, v, 'rejected requests must not change state')
        # stale after a successful action; replaying the same seq is rejected
        st, v2 = self.c.post('/api/action', {'game_id': gid, 'seq': v['seq'], 'choice': 0})
        self.assertEqual(st, 200)
        self.assertEqual(v2['seq'], v['seq'] + 1)
        st, err = self.c.post('/api/action', {'game_id': gid, 'seq': v['seq'], 'choice': 0})
        self.assertEqual((st, err['code']), (409, 'stale'))
        # since
        n = v2['event_count']
        st, v3 = self.c.post('/api/state', {'game_id': gid, 'since': n})
        self.assertEqual((v3['event_base'], v3['events']), (n, []))
        st, h, body = self.c.request('GET', '/api/health')
        self.assertTrue(json.loads(body)['active_game'])
        # new game replaces the old one
        v4 = self.new()
        st, err = self.c.post('/api/state', {'game_id': gid})
        self.assertEqual((st, err['code']), (404, 'no_game'))
        self.assertNotEqual(v4['game_id'], gid)

    def test_10_east_scripted(self):
        t0 = time.time()
        kinds = [('first', False), ('random', True), ('aggressive', False), ('mortal_riichi', True),
                 ('mortal_calls', False), ('mortal_kan', False), ('mortal_riichi', False)]
        for i, (kind, since) in enumerate(kinds):
            self.play('east', Policy(kind, rng_seed=100 + i, engine=self.engine), use_since=since)
        print(f'\n[east x{len(kinds)} over HTTP] {time.time() - t0:.1f}s', flush=True)

    def test_20_half(self):
        t0 = time.time()
        self.play('half', Policy('mortal_riichi', rng_seed=7, engine=self.engine), use_since=True)
        print(f'\n[half x1 over HTTP] {time.time() - t0:.1f}s', flush=True)


class StartupTests(unittest.TestCase):
    def test_port_in_use(self):
        import socket
        s = socket.socket()
        s.bind(('127.0.0.1', BUSY_PORT_PROBE))
        s.listen(1)
        try:
            proc, lines = start_server(BUSY_PORT_PROBE)
            rc = proc.wait(60)
            time.sleep(0.2)
            self.assertNotEqual(rc, 0)
            self.assertIn('既に使用中', ''.join(lines))
        finally:
            s.close()

    def test_checkpoint_mismatch_fails(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('bg_server', GAME_DIR / 'server.py')
        server = importlib.util.module_from_spec(spec)  # vendor/Mortal has its own server.py
        spec.loader.exec_module(server)
        meta = json.loads(server.ASSETS.read_text())
        meta['teacher']['sha256'] = '0' * 64
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / 'assets.json'
            bad.write_text(json.dumps(meta))
            orig = server.ASSETS
            server.ASSETS = bad
            try:
                with self.assertRaises(RuntimeError):
                    server.verify_checkpoint()
            finally:
                server.ASSETS = orig
        self.assertTrue(server.verify_checkpoint().is_file())


if __name__ == '__main__':
    unittest.main()
