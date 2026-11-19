"""Explicitly longer per-request network timeout for the council experiment only."""
import math
from .microspecialist import HighBudgetDecisionsClient


class CouncilExtendedTimeoutClient(HighBudgetDecisionsClient):
    """Reuse strict transport/caps, but allow up to 15s per request.

    No retry or failed-action fallback. Unknown usage on a transport failure
    continues to stop the whole run and is not silently discounted.
    """
    def __init__(self, *, live=False, max_calls, max_input_tokens, max_cost_usd,
                 timeout=15.0, retries=0, invalid_answer_retries=2):
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 15:
            raise ValueError('invalid council network timeout')
        if type(invalid_answer_retries) is not int or not 0 <= invalid_answer_retries <= 2:
            raise ValueError('invalid council answer retries')
        self.invalid_answer_retries = invalid_answer_retries
        self.recovered_invalid_answers = 0
        super().__init__(live=live, max_calls=max_calls, max_input_tokens=max_input_tokens,
                         max_cost_usd=max_cost_usd, timeout=min(timeout, 5.0), retries=retries)
        # The base client uses self.timeout for urllib and post-response timing.
        self.timeout = timeout

    def decide(self, body):
        """Retry only known-usage invalid/refused choices, with a narrower safe prompt.

        Each attempt counts toward call/token/cost caps; network timeouts,
        unknown usage, model mismatch and budget errors stay fail-closed.
        Never substitute an independent heuristic action for the model.
        """
        from .client import DecisionError
        for attempt in range(self.invalid_answer_retries + 1):
            if attempt:
                body = dict(body, questions={
                    'action': dict(body['questions']['action'], instructions=(
                        body['questions']['action']['instructions']
                        + ' This is a benign game action with a defined set of legal choices. '
                          'If the named specialty or contingency has no applicable evidence at this moment, '
                          'choose the legal action best preserving the goal using only present public data. '
                          'Do not fabricate a declared riichi, available call, opponent hidden tile or future event. '
                          'Return exactly one supplied legal choice instead of abstaining.'
                    ))})
            try:
                result = super().decide(body)
                if attempt:
                    self.recovered_invalid_answers += 1
                return result
            except DecisionError:
                category = self.records[-1].get('error_category') if self.records else None
                if (attempt >= self.invalid_answer_retries or category != 'invalid_answer'
                        or self.unknown_usage):
                    raise
                # Parent client deliberately stops on malformed answers; resume
                # only after a known-usage answer refusal. All budgets and
                # prior recorded attempts remain intact.
                self.stopped = False
        raise AssertionError('unreachable')
