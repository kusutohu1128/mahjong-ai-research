"""Bounded REST client. No request, response or credential content is logged."""
import json
import os
import re
import stat
import time
import urllib.error
import urllib.request
from pathlib import Path


class DecisionError(Exception):
    pass


def _dotenv_key(path):
    """Read only the named field from a private, regular dotenv file."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise DecisionError('invalid credential file')
            with os.fdopen(fd, 'r', encoding='utf-8') as source:
                fd = -1
                found = False
                value = None
                for line in source:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    if line.startswith('export '):
                        line = line[7:].lstrip()
                    name, separator, raw = line.partition('=')
                    if not separator or name.strip() != 'TYPESAFE_API_KEY':
                        continue
                    if found:
                        raise DecisionError('invalid credential file')
                    found = True
                    raw = raw.strip()
                    if raw.startswith('#'):
                        value = None
                    elif raw.startswith(('"', "'")):
                        quote = raw[0]
                        end = raw.find(quote, 1)
                        if end < 0 or (raw[end + 1:].strip() and not raw[end + 1:].lstrip().startswith('#')):
                            raise DecisionError('invalid credential file')
                        value = raw[1:end]
                    else:
                        value = re.split(r'\s+#', raw, maxsplit=1)[0].strip()
                return value if value and value.strip() else None
        finally:
            if fd != -1:
                os.close(fd)
    except (OSError, UnicodeError, ValueError):
        raise DecisionError('invalid credential file') from None


class MockClient:
    def __init__(self):
        self.calls = 0
        self.errors = 0
        self.records = []

    def decide(self, body):
        self.calls += 1
        key = next(iter(body['questions']['action']['criteria']))
        self.records.append({'latency_ms': 0, 'model': 'mock-first-choice', 'usage': None, 'cost': None})
        return key


class LiveClient:
    def __init__(self, *, live=False, max_calls=5, timeout=15, retries=1):
        if not live:
            raise DecisionError('live client requires explicit --live')
        if not 1 <= max_calls <= 5 or not 0 < timeout <= 60 or not 0 <= retries <= 2:
            raise ValueError('invalid live limits')
        self.key = next((value for name in ('TYPESAFE_API_KEY', 'JEV_API_KEY')
                         if (value := os.environ.get(name)) and value.strip()), None)
        if not self.key:
            path = os.environ.get('JEV_ENV_FILE') or Path.home() / 'repos/decision-model-lab/.env.local'
            self.key = _dotenv_key(path)
        if not self.key:
            raise DecisionError('API credential is required')
        self.model = os.environ.get('JEV_MODEL') or 'jev-latest'
        if not re.fullmatch(r'[A-Za-z0-9._/-]{1,128}', self.model) or self.key in self.model:
            raise DecisionError('invalid model configuration')
        self.calls, self.errors, self.records = 0, 0, []
        self.max_calls, self.timeout, self.retries = max_calls, timeout, retries

    def decide(self, body):
        data = json.dumps({**body, 'model': self.model}).encode()
        deadline = time.monotonic() + self.timeout
        for attempt in range(self.retries + 1):
            if self.calls >= self.max_calls:
                raise DecisionError('live call budget exhausted')
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise DecisionError('decision time budget exhausted')
            self.calls += 1
            start = time.monotonic()
            try:
                req = urllib.request.Request('https://api.typesafe.ai/v1/systemone', data=data,
                    headers={'Authorization': 'Bearer ' + self.key, 'Content-Type': 'application/json'}, method='POST')
                with urllib.request.urlopen(req, timeout=remaining) as response:
                    raw = response.read(1024 * 1024 + 1)
                if len(raw) > 1024 * 1024:
                    raise DecisionError('response too large')
                result = json.loads(raw)
                answer = result['answers']['action']
                choice = answer['choice']
                if answer['type'] != 'choice' or not isinstance(choice, str) or choice not in body['questions']['action']['criteria']:
                    raise DecisionError('invalid or nonlegal choice')
                usage = result.get('usage')
                if not isinstance(usage, dict):
                    usage = None
                else:
                    usage = {k: usage[k] for k in ('input_tokens', 'output_tokens') if isinstance(usage.get(k), int) and not isinstance(usage[k], bool) and usage[k] >= 0}
                model = result.get('model')
                if (not isinstance(model, str) or not re.fullmatch(r'[A-Za-z0-9._/-]{1,128}', model)
                        or self.key in model):
                    model = None
                self.records.append({'latency_ms': round((time.monotonic()-start)*1000, 2), 'model': model, 'usage': usage, 'cost': None})
                return choice
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                self.errors += 1
                self.records.append({'latency_ms': round((time.monotonic()-start)*1000, 2), 'error': 'transport_or_http', 'cost': None})
                retryable = not isinstance(exc, urllib.error.HTTPError) or exc.code in (408, 429, 500, 502, 503, 504)
                delay = 0.25 * (2 ** attempt)
                if attempt < self.retries and retryable and self.calls < self.max_calls and time.monotonic() + delay < deadline:
                    time.sleep(delay)
                    continue
                raise DecisionError('Jev transport or HTTP failure') from None
            except (ValueError, KeyError, TypeError, DecisionError):
                self.errors += 1
                self.records.append({'latency_ms': round((time.monotonic()-start)*1000, 2), 'error': 'invalid_response', 'cost': None})
                raise DecisionError('invalid Jev response') from None
        raise DecisionError('Jev request failed')


def choose(obs, client):
    from .public import choices, request_body
    options = choices(obs)
    if len(options) == 1:
        return options[0][1]
    body = request_body(obs, options)
    selection = client.decide(body)
    mapping = {f'a{i}': action for i, (_, action) in enumerate(options)}
    if not isinstance(selection, str) or selection not in mapping:
        raise DecisionError('invalid or nonlegal choice')
    return mapping[selection]
