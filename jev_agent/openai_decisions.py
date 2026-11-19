"""Fail-closed Decisions API transport for the existing Jev public-state contract."""
import json
import math
import os
import re
import stat
import time
import urllib.request
import urllib.error
from decimal import Decimal
from pathlib import Path

from .client import DecisionError

MODEL = 'gpt-6-luna'
PRICE = Decimal('0.10') / Decimal(1_000_000)
URL = 'https://api.openai.com/v1/decisions'


def dotenv_key(path):
    """Read only OPENAI_API_KEY from a private, owned regular file, without following links."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise DecisionError('invalid credential file')
            with os.fdopen(fd, 'r', encoding='utf-8') as source:
                fd = -1
                value, found = None, False
                for line in source:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    if line.startswith('export '):
                        line = line[7:].lstrip()
                    name, sep, raw = line.partition('=')
                    if not sep or name.strip() != 'OPENAI_API_KEY':
                        continue
                    if found:
                        raise DecisionError('invalid credential file')
                    found = True
                    raw = raw.strip()
                    if raw.startswith('#'):
                        value = None
                    elif raw.startswith(('"', "'")):
                        end = raw.find(raw[0], 1)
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


def payload_for(body):
    """Translate the exact Jev body; preserve input, IDs, descriptions and instructions."""
    try:
        if body['model'] != MODEL or not isinstance(body['state'], str):
            raise ValueError
        question = body['questions']['action']
        criteria = question['criteria']
        if question['type'] != 'choice' or not isinstance(question['instructions'], str):
            raise ValueError
        if not isinstance(criteria, dict) or not 2 <= len(criteria) <= 255:
            raise ValueError
        if any(k != f'a{i}' or not isinstance(v, str) for i, (k, v) in enumerate(criteria.items())):
            raise ValueError
        return {'model': MODEL, 'input': body['state'], 'questions': [{
            'name': 'action', 'type': 'choice', 'instructions': question['instructions'],
            'choices': [{'value': k, 'description': v} for k, v in criteria.items()]}]}
    except (KeyError, TypeError, ValueError):
        raise DecisionError('invalid decision request') from None


class OpenAIDecisionsClient:
    model = MODEL
    mock = False

    def __init__(self, *, live=False, max_calls, max_input_tokens, max_cost_usd, timeout=3.0, retries=0):
        if (not live or not 1 <= max_calls <= 1200 or not 1 <= max_input_tokens <= 2_000_000
                or not isinstance(max_cost_usd, Decimal) or not max_cost_usd.is_finite()
                or not Decimal(0) < max_cost_usd <= Decimal('.25')
                or not math.isfinite(timeout) or not 0 < timeout <= 5.0 or retries != 0):
            raise ValueError('invalid live limits')
        key = os.environ.get('OPENAI_API_KEY')
        if not key or not key.strip():
            path = os.environ.get('OPENAI_ENV_FILE') or Path.home() / '.config/mahjong-ai/openai.env'
            key = dotenv_key(path)
        if not key or not key.strip() or any(ord(c) < 33 or ord(c) > 126 for c in key):
            raise DecisionError('API credential is required')
        self._key = key
        self.max_calls, self.max_input_tokens, self.max_cost = max_calls, max_input_tokens, max_cost_usd
        self.timeout = timeout
        self.calls = self.errors = self.input_tokens = self.cached_tokens = 0
        self.unknown_usage = self.stopped = False
        self.records = []

    def decide(self, body):
        payload = payload_for(body)
        data = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        # Tokenizer and server overhead are not specified. This is a cautious estimate,
        # not a provable upper bound; actual usage is checked and can exceed a cap.
        reserve = len(data) + 512
        if (self.stopped or self.calls >= self.max_calls or self.input_tokens + reserve > self.max_input_tokens
                or PRICE * (self.input_tokens + reserve) > self.max_cost):
            self.stopped = True
            raise DecisionError('budget exhausted or run stopped')
        self.calls += 1  # every HTTP attempt is counted, including failures
        started = time.monotonic()
        record = {'latency_ms': None, 'input_tokens': None, 'cached_tokens': None}
        try:
            req = urllib.request.Request(URL, data=data, headers={
                'Authorization': 'Bearer ' + self._key, 'Content-Type': 'application/json'}, method='POST')
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                raw = response.read(1_048_577)
            if len(raw) > 1_048_576:
                raise DecisionError('invalid response')
            result = json.loads(raw)
            usage = result['usage']
            tokens = usage['input_tokens']
            if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens < 0:
                raise DecisionError('invalid usage')
            details = usage.get('input_tokens_details')
            cached = details.get('cached_tokens') if isinstance(details, dict) else None
            if details is not None and not isinstance(details, dict):
                raise DecisionError('invalid usage')
            if cached is not None and (not isinstance(cached, int) or isinstance(cached, bool) or not 0 <= cached <= tokens):
                raise DecisionError('invalid usage')
            record.update(input_tokens=tokens, cached_tokens=cached)
            self.input_tokens += tokens
            if cached is not None:
                self.cached_tokens += cached
            if (tokens > reserve or self.input_tokens > self.max_input_tokens
                    or PRICE * self.input_tokens > self.max_cost):
                raise DecisionError('budget exceeded')
            if result.get('model') != MODEL or result.get('refusal'):
                raise DecisionError('invalid response')
            answers = result['answers']
            if not isinstance(answers, list) or len(answers) != 1 or not isinstance(answers[0], dict):
                raise DecisionError('invalid answer')
            answer = answers[0]
            choice = answer.get('choice')
            if (answer.get('name') != 'action' or answer.get('type') != 'choice' or answer.get('refusal')
                    or not isinstance(choice, str) or choice not in body['questions']['action']['criteria']):
                raise DecisionError('invalid answer')
            if time.monotonic() - started > self.timeout:
                raise DecisionError('decision time exceeded')
            return choice
        except Exception as exc:
            self.errors += 1
            self.stopped = True
            if record['input_tokens'] is None:
                self.unknown_usage = True
            # Log only a fixed, non-secret error category; never the response,
            # Authorization header, provider error text or credential.
            if isinstance(exc, urllib.error.HTTPError):
                category = 'http_' + str(exc.code)
            elif isinstance(exc, (TimeoutError, urllib.error.URLError)):
                category = 'transport_timeout'
            elif isinstance(exc, DecisionError):
                allowed = ('invalid response', 'invalid answer', 'invalid usage',
                           'budget exceeded', 'decision time exceeded')
                category = str(exc).replace(' ', '_') if str(exc) in allowed else 'validation_error'
            elif isinstance(exc, (KeyError, ValueError, TypeError, AttributeError)):
                category = 'malformed_response'
            else:
                category = 'unexpected_error'
            record['error'] = 'decision_failed'
            record['error_category'] = category
            raise DecisionError('hosted decision failed; run stopped') from None
        finally:
            record['latency_ms'] = round((time.monotonic() - started) * 1000, 2)
            record['over_1_5s'] = record['latency_ms'] > 1500
            self.records.append(record)


class MockDecisionsClient:
    """Exercise the same conversion without credentials or HTTP; choose the first legal action."""
    model = MODEL
    mock = True

    def __init__(self):
        self.calls = self.errors = self.input_tokens = self.cached_tokens = 0
        self.unknown_usage = False
        self.records = []

    def decide(self, body):
        payload = payload_for(body)
        self.calls += 1
        return payload['questions'][0]['choices'][0]['value']
