"""Shared aux_def deal-in risk decoding.

Single implementation used by the trainer (self-derived defensive opponents), the pure-JAX ladder
(`eval_ladder_mahjax.py`) and the external evaluator (`eval_vs_mortal_libriichi.py`), so the three
cannot drift apart. Every action / feature index is a named constant checked at import time.

History: until 2026-12-04 the trainer carried its own copy that penalised action 72 with the comment
"Action.TSUMOGIRI == 72". In Mahjax 0.3.3 TSUMOGIRI is 71 and 72 is RIICHI, so the tsumogiri discard of
a self-derived defensive opponent was never risk-penalised (see docs/ERRATA.md).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from mahjax.common.action import Action

from fast_mahjax import GC_CUR_SHANTEN

F32 = jnp.float32
A_TSUMOGIRI = int(Action.TSUMOGIRI)
A_RIICHI = int(Action.RIICHI)
N_TILE_TYPES = 34
A_RED_LO, A_RED_HI = 34, 37  # red-five discard actions (5m, 5p, 5s)
RED_ROWS = (4, 13, 22)  # tile-type rows of the red fives

# Layout this module (and the 87-way policy head) relies on. Fail loudly on a Mahjax layout change.
assert (A_TSUMOGIRI, A_RIICHI) == (71, 72), (A_TSUMOGIRI, A_RIICHI)
assert A_RED_HI <= A_TSUMOGIRI and A_TSUMOGIRI != A_RIICHI
assert GC_CUR_SHANTEN == 43, GC_CUR_SHANTEN


def cur_shanten_of(glob_feat: jnp.ndarray) -> jnp.ndarray:
    """(B, G) glob features -> (B,) integer-valued current shanten (0 = tenpai)."""
    return jnp.round(glob_feat[:, GC_CUR_SHANTEN] * 8.0)


def last_draw_tile34(last_draw: jnp.ndarray):
    """Mahjax last_draw id (0..33 plain, 34..36 red five, <0 none) -> (tile type 0..33, valid mask)."""
    ld = last_draw.astype(jnp.int32)
    ld34 = jnp.where(ld >= N_TILE_TYPES, (ld - N_TILE_TYPES) * 9 + 4, jnp.clip(ld, 0, N_TILE_TYPES - 1))
    return ld34, (ld >= 0).astype(F32)


def apply_deal_in_risk(logits, z_ten, z_deal, glob_feat, last_draw, *, alpha_sh2: float, alpha_sh1: float,
                       alpha_tenpai: float = 0.0, threat_thresh: float = 0.0, row_mask=None):
    """Subtract alpha * P(deal-in | tile) from every discard logit (plain, red five and TSUMOGIRI).

    alpha is chosen by own shanten: >= 2 -> alpha_sh2, 1 -> alpha_sh1, tenpai -> alpha_tenpai, and is zeroed
    when max_k P(opponent k tenpai) < threat_thresh or where row_mask (B,) is False.
    """
    p_ten = jax.nn.sigmoid(z_ten)  # (B, 3)
    p_deal = jax.nn.sigmoid(z_deal)  # (B, 34)
    active = (jnp.max(p_ten, axis=-1) >= threat_thresh).astype(F32)
    if row_mask is not None:
        active = active * row_mask.astype(F32)
    sh = cur_shanten_of(glob_feat)
    a_w = jnp.where(sh >= 2.0, F32(alpha_sh2), jnp.where(sh >= 1.0, F32(alpha_sh1), F32(alpha_tenpai))) * active
    logits = logits.at[:, 0:N_TILE_TYPES].add(-a_w[:, None] * p_deal)
    logits = logits.at[:, A_RED_LO:A_RED_HI].add(-a_w[:, None] * p_deal[:, jnp.array(RED_ROWS)])
    ld34, ld_valid = last_draw_tile34(last_draw)
    p_ld = p_deal[jnp.arange(p_deal.shape[0]), ld34] * ld_valid
    return logits.at[:, A_TSUMOGIRI].add(-a_w * p_ld)
