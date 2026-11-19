#!/usr/bin/env python3
"""Single-user, localhost-only browser mahjong table: human (seat 0) vs three Mortal V4 582500 bots.

CPU only.  Binds 127.0.0.1 only.  See browser_game/engine_adapter.py for game logic.
"""
import os

# Must happen before torch is imported anywhere: the GPU is reserved for research jobs.
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import argparse  # noqa: E402
import errno  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import traceback  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402
from pathlib import Path  # noqa: E402
from urllib.parse import urlsplit  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATIC = HERE / 'static'
ASSETS = ROOT / 'training_v4' / 'teacher-assets.json'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'training_v4'))

MAX_BODY = 16384
CONTENT_TYPES = {
    '.html': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8',
    '.js': 'text/javascript; charset=utf-8', '.svg': 'image/svg+xml', '.png': 'image/png',
    '.ico': 'image/x-icon', '.json': 'application/json; charset=utf-8', '.woff2': 'font/woff2',
}
SEGMENT = re.compile(r'^[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}$')
CSP = ("default-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data: blob:; "
       "object-src 'none'; base-uri 'none'; frame-ancestors 'none'")

log = logging.getLogger('mahjong.server')
lock = threading.Lock()
state = {'game': None, 'teacher': None}


class HttpError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def verify_checkpoint():
    meta = json.loads(ASSETS.read_text())['teacher']
    path = Path(meta['path'])
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    if h.hexdigest() != meta['sha256']:
        raise RuntimeError(f'checkpoint SHA-256 mismatch: {path}')
    if meta['manifest'].get('checkpoint_steps') != 582500:
        raise RuntimeError('unexpected checkpoint steps')
    return path


def resolve_static(path):
    rel = path.lstrip('/') or 'index.html'
    parts = rel.split('/')
    if len(parts) != 1 or not all(SEGMENT.match(p) for p in parts):
        return None
    suffix = Path(parts[-1]).suffix.lower()
    if suffix not in CONTENT_TYPES:
        return None
    target = (STATIC / rel).resolve()
    try:
        target.relative_to(STATIC.resolve())
    except ValueError:
        return None
    if not target.is_file():
        return None
    return target, CONTENT_TYPES[suffix]


class Handler(BaseHTTPRequestHandler):
    server_version = 'mahjong-local'
    sys_version = ''

    def log_message(self, fmt, *args):
        sys.stderr.write('%s - %s\n' % (self.address_string(), fmt % args))

    def common_headers(self):
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('X-Frame-Options', 'DENY')
        self.send_header('Content-Security-Policy', CSP)

    def send_json(self, status, data):
        raw = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.common_headers()
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def send_error_json(self, status, code, message):
        self.close_connection = True  # the request body may not have been consumed
        self.send_json(status, {'error': message, 'code': code})

    def allowed_hosts(self):
        port = self.server.server_port
        return {f'127.0.0.1:{port}', f'localhost:{port}'}

    def check_host(self):
        # DNS-rebinding defence: only literal loopback names with our port.
        host = self.headers.get('Host')
        if host is None or host.lower() not in self.allowed_hosts():
            raise HttpError(403, 'forbidden', '不正なホストです')
        origin = self.headers.get('Origin')
        if origin is not None and origin.lower() not in {'http://' + h for h in self.allowed_hosts()}:
            raise HttpError(403, 'forbidden', '不正な接続元です')
        if self.headers.get('Sec-Fetch-Site') == 'cross-site':
            raise HttpError(403, 'forbidden', '不正な接続元です')

    def do_GET(self):
        try:
            self.check_host()
            path = urlsplit(self.path).path
            if path == '/api/health':
                with lock:
                    g = state['game']
                    active = bool(g is not None and not g.failed and not g.env.done())
                from engine_adapter import AI_INFO, MODES
                return self.send_json(200, {'ok': True, 'ai': dict(AI_INFO), 'modes': list(MODES),
                                            'active_game': active})
            if path.startswith('/api/'):
                raise HttpError(404, 'not_found', '見つかりません')
            found = resolve_static(path)
            if found is None:
                raise HttpError(404, 'not_found', '見つかりません')
            target, ctype = found
            data = target.read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', ctype)
            self.common_headers()
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except HttpError as exc:
            self.send_error_json(exc.status, exc.code, exc.message)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            self.send_error_json(500, 'internal', 'サーバー内部でエラーが発生しました')

    def read_json(self):
        ctype = (self.headers.get('Content-Type') or '').split(';')[0].strip().lower()
        if ctype != 'application/json':
            raise HttpError(400, 'bad_request', 'Content-Type は application/json にしてください')
        try:
            length = int(self.headers.get('Content-Length', ''))
        except ValueError:
            raise HttpError(400, 'bad_request', 'リクエストのサイズが不正です') from None
        if not 0 < length <= MAX_BODY:
            raise HttpError(413 if length > MAX_BODY else 400, 'bad_request', 'リクエストのサイズが不正です')
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
            raise HttpError(400, 'bad_request', 'JSON が不正です') from None
        if not isinstance(data, dict):
            raise HttpError(400, 'bad_request', 'JSON オブジェクトを送ってください')
        return data

    def do_POST(self):
        from engine_adapter import BadRequest, EngineFailure, GameSession, NotDone, Stale
        try:
            self.check_host()
            path = urlsplit(self.path).path
            if path not in ('/api/new', '/api/state', '/api/action', '/api/reveal'):
                raise HttpError(404, 'not_found', '見つかりません')
            data = self.read_json()
            with lock:
                try:
                    if path == '/api/new':
                        mode = data.get('mode')
                        if mode not in ('east', 'half'):
                            raise HttpError(400, 'bad_request', '対局形式が不正です')
                        # One table: a new game replaces the previous one.
                        state['game'] = None
                        game = GameSession(state['teacher'], mode)
                        state['game'] = game
                        result = game.view()
                    else:
                        game = self.find_game(data)
                        if path == '/api/state':
                            result = game.view(data.get('since'))
                        elif path == '/api/action':
                            discard = data.get('discard')
                            if 'discard' in data and discard is not None and not isinstance(discard, dict):
                                raise HttpError(400, 'bad_request', 'discard が不正です')
                            if 'seq' not in data or 'choice' not in data:
                                raise HttpError(400, 'bad_request', 'seq と choice が必要です')
                            result = game.act(data['seq'], data['choice'], discard, data.get('since'))
                        else:
                            result = game.reveal()
                except BadRequest as exc:
                    raise HttpError(400, 'bad_request', str(exc)) from None
                except Stale:
                    raise HttpError(409, 'stale', '画面の状態が古くなっています。最新の状態を取得してください') from None
                except NotDone:
                    raise HttpError(409, 'not_done', '対局が終わるまで全開示はできません') from None
                except EngineFailure as exc:
                    log.error('engine failure: %s', exc)
                    traceback.print_exc()
                    raise HttpError(500, 'engine', '対局エンジンでエラーが発生しました。新しい対局を開始してください') from None
            self.send_json(200, result)
        except HttpError as exc:
            self.send_error_json(exc.status, exc.code, exc.message)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            self.send_error_json(500, 'engine', '対局エンジンでエラーが発生しました。新しい対局を開始してください')

    def find_game(self, data):
        gid = data.get('game_id')
        if not isinstance(gid, str):
            raise HttpError(400, 'bad_request', 'game_id が不正です')
        game = state['game']
        if game is None or gid != game.id:
            raise HttpError(404, 'no_game', '対局が見つかりません。新しい対局を開始してください')
        return game

    def do_PUT(self):
        self.send_error_json(405, 'bad_request', '許可されていないメソッドです')

    do_DELETE = do_PATCH = do_PUT


def main():
    parser = argparse.ArgumentParser(description='Local browser mahjong vs Mortal V4 582500 (CPU)')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(levelname)s %(message)s')
    if not 1 <= args.port <= 65535:
        sys.exit('ポート番号が不正です')
    try:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            sys.exit(f'エラー: ポート {args.port} は既に使用中です。--port で別のポートを指定してください。')
        raise
    server.daemon_threads = True
    try:
        import torch
        if torch.cuda.is_available():
            sys.exit('エラー: CUDA が見えています。CPU 専用で起動してください (CUDA_VISIBLE_DEVICES="")')
        torch.set_num_threads(2)
        verify_checkpoint()
        from teacher import Teacher
        state['teacher'] = Teacher('cpu')
    except SystemExit:
        server.server_close()
        raise
    except Exception as exc:  # noqa: BLE001
        server.server_close()
        traceback.print_exc()
        sys.exit(f'エラー: AI チェックポイントを読み込めません: {exc}')
    print(f'麻雀卓: http://127.0.0.1:{args.port}/', flush=True)
    print('AI: mortal-582500 (CPU)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
