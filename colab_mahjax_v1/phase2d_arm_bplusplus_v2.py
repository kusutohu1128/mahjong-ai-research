"""Phase 2d: Arm B++ v2 = Arm B++ v1.2 (phase2c_arm_bplusplus.py) + 34x96 relation-biased river cross-attention
+ fixed call/aggressive anchor opponent mixing.

Everything not listed below is Arm B++ v1.2 verbatim (42-ch fast_observe_v3, PASS=+1.2 / RIICHI=+0.8 init bias,
per-decision-type bucketed advantage norm, EMA target-GRP potential reward, aux_def + aux_hand training-only heads,
target-KL 0.025, single-round contexts from a zero-base side pool, per-player GAE, privileged critic, fp16 trunk +
dynamic loss scaling, exact 18x symmetry augmentation, PFSP-lite snapshot pool, Duplicate eval + telemetry).

  1. River tokens (fast_mahjax.fast_observe_river_tokens): the last 96 PUBLIC discard / riichi / call events of the
     round, (96, 31) 18x-invariant features + (96,) tile ids (-1 = none) + (96,) valid flags. Zero hidden info.
  2. Actor v2 (actor_apply_v2): Q = tile_feat (34, 42) -> (34, H=4, d_k=16); K, V = tok_feat -> (96, 4, 16);
     logits = QK^T / sqrt(d_k) + rel_bias[head, REL_TABLE[q, tok_tile_id]] (S3xC3-invariant relation ids), padding
     masked with -1e9, output forced to exactly 0 when no token is valid (turn 0 -> never NaN). The (34, 64) output
     is concatenated onto tile_feat -> (34, 106) -> 1D-ResNet trunk (d_model 128, 6 blocks, hidden 256, fp16 matmuls,
     fp32 attention logits / heads). Unlike the v1 actor (flattened 34x8 tile projection + per-action pi rows), every
     path is EXACTLY 18x-equivariant: h pools tiles with mean/max (invariant), tile-action logits come only from
     per-tile heads + per-action-TYPE offsets from h, the red-five bias is shared across suits, and pi only produces
     the 16 group-invariant actions 71..86. The aux heads are equivariant too (deal-in / opp-hand per tile from the
     tile representation x, tenpai from h).
  3. Anchor mixing (--anchor-params, --anchor-frac 0.15): a frozen call-style checkpoint (obs version auto-detected
     from its input dims; v1..v4 inputs are prefixes of the v4 obs, so they are slices -- no extra observation
     pass) plays the 3 opponent seats of each PFSP-half env with probability --anchor-frac, resampled per episode.
     Anchor envs play anchor regardless of whether the PFSP pool returned a snapshot or self-play, are excluded from
     the PFSP win-rate statistics and reported separately (anchor_r_mean / anchor_eps).
  4. Arm B++ v3 (--obs-version v4, the new default): fast_mahjax.fast_observe_v4 = v3 tile features + 8 exactly
     18x-invariant open-yaku / hand-value glob dims (yakuhai pair / triplet, tanyao, terminal+honor frac, honitsu /
     chinitsu frac, pair-triplet score, own dora + red count) -> (34, 42) / (52,). v1/v2/v3 stay selectable and every
     older checkpoint (any size) still plays as an opponent / anchor via prefix slices. The trunk scales via
     --d-model/--n-blocks/--hidden/--attn-heads/--attn-dk (e.g. 192/8/384/6/16 ~ 2.2M actor params); the actor
     architecture is inferred from parameter shapes (infer_arch_v2), so no extra config travels with a checkpoint.

Usage (Colab; fast_mahjax.py, mahjax_ppo_v1.py, phase2_ab_trainer.py, phase2b_arm_bplus.py, phase2c_arm_bplusplus.py
next to this file):
    python phase2d_arm_bplusplus_v2.py --train-seconds 600 --eval-seeds 32 \
        --v2-params /content/v2_ppgae_params.pkl --arm-b-params /content/actor_params_B.pkl \
        --arm-bplus-params /content/actor_params_Bplusplus.pkl --anchor-params /content/actor_params_anchor.pkl \
        --out-dir /content/out
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import pickle
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), '/content'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fast_mahjax import (  # noqa: E402
    FAST_GLOB_DIM_V3,
    FAST_GLOB_DIM_V4,
    FAST_GLOB_DIM_V5,
    FAST_GLOB_DIM_V6,
    FAST_GLOB_DIM_V7,
    FAST_TILE_CHANNELS,
    FAST_TILE_CHANNELS_V2,
    FAST_TILE_CHANNELS_V3,
    FAST_TILE_CHANNELS_V4,
    FAST_TILE_CHANNELS_V5,
    FAST_TILE_CHANNELS_V6,
    FAST_TILE_CHANNELS_V7,
    FAST_GLOB_DIM,
    FAST_GLOB_DIM_V2,
    GC_BAD_WAIT,
    GC_CALL_CONFIRMS_YAKU,
    GC_HAS_NONRIICHI_YAKU,
    GC_OWN_DORA,
    NUM_REL_IDS,
    NUM_SYM18,
    NUM_TILE_TYPES,
    PC_OPP_CAN_WIN,
    PC_OPP_HAND,
    REL_PAD,
    REL_TABLE_NP,
    RIVER_TOK_DIM,
    TC_DORA,
    TC_TARGET,
    RIVER_TOKENS,
    apply_drop_greedy_ukeire,
    apply_sym18,
    apply_sym18_priv,
    fast_observe,
    fast_observe_privileged,
    fast_observe_river_tokens,
    fast_observe_v2,
    fast_observe_v3,
    fast_observe_v4,
    fast_observe_v5,
    fast_observe_v6,
    fast_observe_v6_with_cs,
    fast_observe_v7,
    fast_observe_v7_with_cs,
    init_single_with_context,
    load_shanten_cache_flat,
    rel_ids_for_tokens,
    step_single,
    step_skip_forced,
    sym18_tok_tile_id,
    pack_river_token_feats,
    unpack_river_tokens,
)
from risk_decode import RED_ROWS, apply_deal_in_risk  # noqa: E402
from oracle_omniscient import (FAST_GLOB_DIM_ORACLE, FAST_TILE_CHANNELS_ORACLE, ORACLE_CRITIC_GLOB_DIM,  # noqa: E402
                               ORACLE_CRITIC_TILE_CH, ORACLE_MARKER_KEY, ORACLE_OBS_VERSION, apply_sym18_oc_tf,
                               assert_not_oracle_params, fast_observe_oracle_critic_extra, fast_observe_oracle_v7,
                               fast_observe_oracle_v7_with_cs, is_oracle_actor_params)
from call_shanten import GUARD_MODES, call_guard_blocked, call_shanten_table, guard_blocked_from_table  # noqa: E402
from provenance_meta import (git_provenance, lineage_provenance, mahjax_provenance, module_sha256s,  # noqa: E402
                             sha256_file)
from phase2_ab_trainer import (  # noqa: E402
    CTX_DEALER,
    CTX_HONBA,
    CTX_KYOTAKU,
    CTX_ROUND,
    CTX_SCORE,
    F16,
    NP,
    F32,
    NUM_ACTIONS,
    _dense16,
    _dense_init,
    _gelu,
    _ln,
    _ln_init,
    _tile_conv,
    actor_apply,
)
from phase2b_arm_bplus import obs_dims_of  # noqa: E402

ARM_NAME = 'single_grp_priv_plusplus_v2_river_attn'
TAG = '[P2d-B++v2]'

ATTN_HEADS = 4
ATTN_DK = 16
NON_TILE_ACTION_START = 71  # actions 71..86 are invariant under the 18x group
N_NON_TILE_ACTIONS = NUM_ACTIONS - NON_TILE_ACTION_START  # 16
_RED_ROWS = jnp.array(RED_ROWS)
SELF_DEF_THREAT_THRESH = 0.25  # self-derived defensive opponent: min max_k P(opp k tenpai)
assert (TC_DORA, TC_TARGET) == (3, 17), (TC_DORA, TC_TARGET)

# obs versions: every version's (tile, glob) input is a PREFIX of the v4 observation (v4 tile == v3 tile,
# v4 glob = v3 glob + 8 open-yaku dims), so ONE fast_observe_v4 pass serves v1/v2/v3/v4 actors by slicing.
# v5 / v6 extend the glob prefix chain (60 / 68 dims); the bundle is v5 unless some actor needs v6 (obs_bundle).
OBS_VERSIONS = {
    'v1': ((lambda st, sc: fast_observe(st)), FAST_TILE_CHANNELS, FAST_GLOB_DIM),
    'v2': (fast_observe_v2, FAST_TILE_CHANNELS_V2, FAST_GLOB_DIM_V2),
    'v3': (fast_observe_v3, FAST_TILE_CHANNELS_V3, FAST_GLOB_DIM_V3),
    'v4': (fast_observe_v4, FAST_TILE_CHANNELS_V4, FAST_GLOB_DIM_V4),
    'v5': (fast_observe_v5, FAST_TILE_CHANNELS_V5, FAST_GLOB_DIM_V5),
    'v6': (fast_observe_v6, FAST_TILE_CHANNELS_V6, FAST_GLOB_DIM_V6),
    'v7': (fast_observe_v7, FAST_TILE_CHANNELS_V7, FAST_GLOB_DIM_V7),
    # OMNISCIENT cheat experiment (oracle_omniscient.py): v7 prefix + opponents' hands / wall order / ura-dora.
    # Opt-in only (--obs-version v7_oracle with --use-v7-actor / --use-v4-actor); checkpoints carry ORACLE_MARKER_KEY.
    ORACLE_OBS_VERSION: (fast_observe_oracle_v7, FAST_TILE_CHANNELS_ORACLE, FAST_GLOB_DIM_ORACLE),
}
GLOB_V5_PLUS_OBS = ('v5', 'v6', 'v7', ORACLE_OBS_VERSION)  # versions whose glob carries the v5 GC_* dims
OBS_DIMS = {k: (tc, gd) for k, (_, tc, gd) in OBS_VERSIONS.items()}
OBS_BY_DIMS = {v: k for k, v in OBS_DIMS.items()}
DEFAULT_OBS_VERSION = 'v4'
LATE_ROUND = 6  # half-game round index >= 6 = South-3, South-4 (All-Last), West sudden death
CKPT_FILES = ('actor_params_Bplusplus_v2.pkl', 'critic_params_Bplusplus_v2.pkl', 'grp_params_Bplusplus_v2.pkl',
              'grp_target_params_Bplusplus_v2.pkl')


# ======================================================================================
# Actor v2: relation-biased river cross-attention + exactly 18x-equivariant 1D-ResNet
# ======================================================================================
def is_attn_params(params) -> bool:
    return isinstance(params, dict) and 'river_attn' in params


def attn_obs_dims_of(params):
    """(tile_channels, glob_dim) of an attention / v7 transformer checkpoint."""
    if isinstance(params, dict) and 'v7_blocks' in params and 'target_proj' in params:
        return int(params['river_attn']['q']['w'].shape[0]), int(params['glob_in']['w'].shape[0])
    out = int(params['river_attn']['o']['w'].shape[1])
    return int(params['stem']['w'].shape[0]) // 3 - out, int(params['glob_in']['w'].shape[0])


def infer_arch_v2(params) -> dict:
    """Architecture of an attention (actor v2) checkpoint, read purely from its parameter shapes.

    actor_apply_v2 itself is shape-driven (heads from rel_bias, d_k from q, blocks from the list), so this is
    only needed for reporting / re-initialising -- any (d_model, n_blocks, hidden, heads, d_k) loads as-is.
    """
    ra = params['river_attn']
    heads = int(ra['rel_bias'].shape[0])
    n_tc, n_gd = attn_obs_dims_of(params)
    nb = len(params['blocks']) + (len(params['moe_experts']['blocks']) if 'moe_experts' in params else 0)
    arch = {'obs_version': OBS_BY_DIMS.get((n_tc, n_gd), '?'), 'tile_channels': n_tc, 'glob_dim': n_gd,
            'd_model': int(params['stem']['w'].shape[1]), 'n_blocks': nb,
            'hidden': int(params['fc']['w'].shape[1]), 'attn_heads': heads,
            'attn_dk': int(ra['q']['w'].shape[1]) // heads}
    if 'moe_experts' in params:
        arch['moe_experts'] = int(params['moe_experts']['pi']['b'].shape[0])
    return arch


def count_params(tree) -> int:
    return sum(int(np.prod(x.shape)) for x in jax.tree_util.tree_leaves(tree))


def init_river_attn(key, n_tc, heads=ATTN_HEADS, d_k=ATTN_DK):
    ks = jax.random.split(key, 4)
    hd = heads * d_k
    return {
        'q': _dense_init(ks[0], n_tc, hd),
        'k': _dense_init(ks[1], RIVER_TOK_DIM, hd),
        'v': _dense_init(ks[2], RIVER_TOK_DIM, hd),
        'o': _dense_init(ks[3], hd, hd),
        'rel_bias': jnp.zeros((heads, NUM_REL_IDS), F32),
    }


def init_actor_v2(key, n_tc, n_gd, d_model=128, n_blocks=6, hidden=256, heads=ATTN_HEADS, d_k=ATTN_DK):
    ks = jax.random.split(key, 10 + 2 * n_blocks)
    blocks = []
    for i in range(n_blocks):
        blocks.append({
            'ln1': _ln_init(d_model),
            'c1': _dense_init(ks[10 + 2 * i], 3 * d_model, d_model),
            'ln2': _ln_init(d_model),
            'c2': _dense_init(ks[11 + 2 * i], 3 * d_model, d_model, scale=0.1 * math.sqrt(2.0 / (3 * d_model))),
        })
    return {
        'river_attn': init_river_attn(ks[8], n_tc, heads, d_k),
        'stem': _dense_init(ks[0], 3 * (n_tc + heads * d_k), d_model),
        'glob_in': _dense_init(ks[1], n_gd, d_model),
        'blocks': blocks,
        'ln_out': _ln_init(d_model),
        'tile_head': _dense_init(ks[2], d_model, 3, scale=0.01),  # [discard, self-kan, red-discard delta] per tile
        'red_bias': jnp.zeros((1,), F32),  # shared by the 3 red fives (a per-suit bias would break the 18x group)
        'type_head': _dense_init(ks[9], hidden, 3, scale=0.01),  # h -> offset for [discard, red discard, self-kan]
        'glob_mlp': _dense_init(ks[4], n_gd, hidden),
        'fc': _dense_init(ks[5], 2 * d_model + hidden, hidden),
        'ln_h': _ln_init(hidden),
        'pi': _dense_init(ks[6], hidden, N_NON_TILE_ACTIONS, scale=0.01),  # actions 71..86
        'vpub': _dense_init(ks[7], hidden, 1, scale=0.01),
    }


def set_init_bias_v2(actor_p, pass_bias, riichi_bias):
    from mahjax.common.action import Action
    b = actor_p['pi']['b']
    b = b.at[int(Action.PASS) - NON_TILE_ACTION_START].set(jnp.float32(pass_bias))
    b = b.at[int(Action.RIICHI) - NON_TILE_ACTION_START].set(jnp.float32(riichi_bias))
    return {**actor_p, 'pi': {**actor_p['pi'], 'b': b}}


# Level-2 speedup #1: static factorisation of the river-attention relational bias.
# rel_ids_for_tokens(t)[q, n] == _REL_34x35[q, tid_idx(t_n)] with tid_idx = t (0..33) or 34 (t < 0 -> REL_PAD), so
# the per-sample (B, 34, N, 26) one-hot of the legacy path collapses to a static (34, 35, 26) one-hot (contracted with
# rel_bias ONCE per call -> (H, 34, 35)) and a per-sample (B, N, 35) one-hot of the token tile ids. Both contractions
# are matmuls, so the backward pass stays free of scatter / atomicAdd contention, exactly like the legacy path.
_REL_34x35_NP = np.concatenate(
    [REL_TABLE_NP.astype(np.int32), np.full((NUM_TILE_TYPES, 1), REL_PAD, np.int32)], axis=1)  # (34, 35)
_OH_REL_34x35_26 = np.eye(NUM_REL_IDS, dtype=np.float32)[_REL_34x35_NP]  # (34, 35, 26) f32, static
_REL_TOK_SLOTS = NUM_TILE_TYPES + 1  # 34 tile ids + 1 "no tile" slot


def _dense_dt(p, x, dt):
    """``x @ w + b`` with ``dt`` matmul operands and f32 accumulation / output (dt = F16 is exactly ``_dense16``)."""
    if dt == F16:
        return _dense16(p, x)
    return jnp.matmul(x.astype(dt), p['w'].astype(dt), preferred_element_type=F32) + p['b']


def river_attention(p, tile_feat, tok_feat, tok_tile_id, tok_valid, compute_dtype=F16):
    """(B,34,C), (B,N,31), (B,N), (B,N) -> (B,34,H*d_k) f32. Exactly 0 where no token is valid.

    ``compute_dtype`` (default F16 = the legacy behaviour) is the operand dtype of the q / k / v / o projections and
    of the two attention matmuls (always f32 accumulation): F16 (legacy), BF16 (range-safe half precision) or F32.
    The relational bias uses the static factorisation above whenever the tree has the standard 26 relation ids and the
    query axis is the 34 tile types (else the exact legacy (B, 34, N, 26) one-hot path). Its token one-hot matmul is
    kept in F32 for EVERY compute_dtype: each output element is exactly one rel_bias entry (the other 34 terms are
    exact zeros), so it is bit-identical to the legacy F32 einsum (max |diff| == 0.0, same TF32 semantics on GPU),
    whereas F16 / BF16 operands would round rel_bias (measured 1.1e-3 / 1.4e-2 on the attention output). The F32
    (B, N, 35) one-hot is 27.5 MB at B=2048, N=96 vs 695 MB for the legacy (B, 34, N, 26) one-hot."""
    cd = jnp.dtype(compute_dtype)
    assert cd in (jnp.dtype(F16), jnp.dtype(jnp.bfloat16), jnp.dtype(F32)), compute_dtype
    B, NT = tile_feat.shape[0], tile_feat.shape[1]
    N = tok_feat.shape[1]
    H, R = p['rel_bias'].shape
    HD = p['q']['w'].shape[1]
    dk = HD // H
    q = _dense_dt(p['q'], tile_feat, cd).reshape(B, NT, H, dk)
    k = _dense_dt(p['k'], tok_feat, cd).reshape(B, N, H, dk)
    v = _dense_dt(p['v'], tok_feat, cd).reshape(B, N, H, dk)
    s = jnp.einsum('bqhd,bkhd->bhqk', q.astype(cd), k.astype(cd), preferred_element_type=F32) / math.sqrt(dk)
    if R == NUM_REL_IDS and NT == NUM_TILE_TYPES:
        rel_bias_34x35 = jnp.einsum('qtr,hr->hqt', jnp.asarray(_OH_REL_34x35_26), p['rel_bias'].astype(F32))  # (H,34,35)
        t = jnp.asarray(tok_tile_id).astype(jnp.int32)
        tid_idx = jnp.where(t >= 0, jnp.clip(t, 0, NUM_TILE_TYPES - 1), NUM_TILE_TYPES).astype(jnp.int32)  # (B, N)
        oh_tok = jax.nn.one_hot(tid_idx, _REL_TOK_SLOTS, dtype=F32)  # (B, N, 35): 25x smaller than (B, 34, N, 26)
        s = s + jnp.einsum('bnt,hqt->bhqn', oh_tok, rel_bias_34x35, preferred_element_type=F32)  # exact gather
    else:  # exact legacy path (non-standard relation vocabulary or query axis)
        rel = rel_ids_for_tokens(tok_tile_id)  # (B, 34, N)
        # Matmul instead of jnp.take: avoids FP32 atomicAdd contention on 26 buckets in backward
        oh_rel = jax.nn.one_hot(rel, R, dtype=F32)  # (B, 34, N, R)
        s = s + jnp.einsum('bqnr,hr->bhqn', oh_rel, p['rel_bias'])  # fp32 (B, H, 34, N)
    valid = tok_valid > 0.5
    s = jnp.where(valid[:, None, None, :], s, -1e9)
    w = jax.nn.softmax(s, axis=-1) * valid[:, None, None, :]  # finite even if all masked; padding weight exactly 0
    o = jnp.einsum('bhqk,bkhd->bqhd', w.astype(cd), v.astype(cd), preferred_element_type=F32).reshape(B, NT, HD)
    o = _dense_dt(p['o'], o, cd)
    return jnp.where(valid.any(-1)[:, None, None], o, 0.0)


def actor_trunk_v2(p, tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid):
    """-> logits (B,87) f32, V_pub (B,) f32, h (B,H) f32 [18x-invariant], x (B,34,D) f32 [18x-equivariant]."""
    a = river_attention(p['river_attn'], tile_feat, tok_feat, tok_tile_id, tok_valid)
    xin = jnp.concatenate([tile_feat.astype(F32), a], axis=-1)
    x = _tile_conv(p['stem'], xin) + _dense16(p['glob_in'], glob_feat)[:, None, :]
    for blk in p['blocks']:
        y = _tile_conv(blk['c1'], _gelu(_ln(blk['ln1'], x)))
        y = _tile_conv(blk['c2'], _gelu(_ln(blk['ln2'], y)))
        x = x + y
    x = _ln(p['ln_out'], x)  # (B,34,D) f32
    g = _gelu(_dense16(p['glob_mlp'], glob_feat))
    h = _gelu(_ln(p['ln_h'], _dense16(p['fc'], jnp.concatenate([x.mean(1), x.max(1), g], axis=-1))))
    tl = x @ p['tile_head']['w'] + p['tile_head']['b']  # fp32 (B,34,3)
    th = h @ p['type_head']['w'] + p['type_head']['b']  # fp32 (B,3)
    rest = h @ p['pi']['w'] + p['pi']['b']  # fp32 (B,16)
    red = tl[:, _RED_ROWS, 0] + tl[:, _RED_ROWS, 2] + p['red_bias'][0] + th[:, 1:2]
    logits = jnp.concatenate([tl[..., 0] + th[:, 0:1], red, tl[..., 1] + th[:, 2:3], rest], axis=-1)
    v_pub = (h @ p['vpub']['w'] + p['vpub']['b'])[:, 0]
    return logits, v_pub, h, x


def actor_apply_v2(actor_params, tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid):
    """PUBLIC-ONLY actor v2. (B,34,C),(B,G),(B,96,31),(B,96),(B,96) -> logits (B,87), V_pub (B,), h (B,H).
    Accepts unbatched inputs too."""
    unbatched = tile_feat.ndim == 2
    if unbatched:
        tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid = (
            z[None] for z in (tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid))
    logits, v, h, _ = actor_trunk_v2(actor_params, tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid)
    if unbatched:
        return logits[0], v[0], h[0]
    return logits, v, h


# ---- training-only aux heads (stored in critic_params), equivariant versions ----
def init_aux_def_v2(key, hidden=256, d_model=128):
    k1, k2 = jax.random.split(key)
    return {'tenpai': _dense_init(k1, hidden, 3, scale=0.01), 'dealin': _dense_init(k2, d_model, 1, scale=0.01)}


def aux_def_apply_v2(p, h, x):
    """-> tenpai logits (B,3) from invariant h, deal-in logits (B,34) per tile from equivariant x."""
    return h.astype(F32) @ p['tenpai']['w'] + p['tenpai']['b'], (x @ p['dealin']['w'] + p['dealin']['b'])[..., 0]


def init_aux_hand_v2(key, d_model=128):
    return _dense_init(key, d_model, 3, scale=0.01)


def aux_hand_apply_v2(p, x):
    """x (B,34,D) -> (B,102) opp concealed counts / 4 in s_priv layout [right(34) | across(34) | left(34)]."""
    y = x @ p['w'] + p['b']  # (B,34,3)
    return jnp.swapaxes(y, 1, 2).reshape(x.shape[0], 3 * 34)


# ======================================================================================
# Observation bundle + policy adapters
# ======================================================================================
def bundle_glob_dim(*glob_dims) -> int:
    """Static glob width of the obs bundle serving actors with these glob dims: v5 (60) / v6 (68) / v7 (76) /
    v7_oracle (102, ONLY when an oracle actor is among them)."""
    m = max(glob_dims, default=0)
    if m > FAST_GLOB_DIM_V7:
        return FAST_GLOB_DIM_ORACLE
    if m > FAST_GLOB_DIM_V6:
        return FAST_GLOB_DIM_V7
    return FAST_GLOB_DIM_V6 if m > FAST_GLOB_DIM_V5 else FAST_GLOB_DIM_V5


def actor_glob_dim(params) -> int:
    """glob_feat width an actor checkpoint consumes (attention, v7 transformer, or MLP actor)."""
    return attn_obs_dims_of(params)[1] if is_attn_params(params) else obs_dims_of(params)[1]


def obs_bundle(state, sc, glob_dim: int = FAST_GLOB_DIM_V5):
    """(tf, gf, tok_feat, tok_tile_id, tok_valid) -- all public for v5..v7 widths; prefixes stay bit-identical across
    v1..v7. ``glob_dim == FAST_GLOB_DIM_ORACLE`` returns the HIDDEN-INFORMATION v7_oracle bundle (its v7 prefix is
    bit-identical, so fair actors sharing the bundle still see only public features through their prefix slice)."""
    assert glob_dim in (FAST_GLOB_DIM_V5, FAST_GLOB_DIM_V6, FAST_GLOB_DIM_V7, FAST_GLOB_DIM_ORACLE), glob_dim
    if glob_dim == FAST_GLOB_DIM_ORACLE:
        tf, gf = fast_observe_oracle_v7(state, sc)
    elif glob_dim == FAST_GLOB_DIM_V7:
        tf, gf = fast_observe_v7(state, sc)
    elif glob_dim == FAST_GLOB_DIM_V6:
        tf, gf = fast_observe_v6(state, sc)
    else:
        tf, gf = fast_observe_v5(state, sc)
    tok, tid, tv = fast_observe_river_tokens(state)
    return tf, gf, tok, tid, tv


def obs_bundle_with_cs(state, sc, glob_dim: int = FAST_GLOB_DIM_V5):
    """-> (obs_bundle(state, sc, glob_dim), cs). ``cs`` = the ``call_shanten.call_shanten_table`` output
    ``(cur_sh, after_sh, legal)`` the v6 / v7 / v7_oracle observation already computed for its call-shanten glob dims
    (bit-identical to calling ``call_shanten_table`` again; it reads only the own concealed hand, the public target
    and the legal mask), or ``None`` for the v5 bundle (which does not compute it). Lets the trainer's call-shanten
    guard / non-advancing-call telemetry reuse the table instead of recomputing it every step."""
    assert glob_dim in (FAST_GLOB_DIM_V5, FAST_GLOB_DIM_V6, FAST_GLOB_DIM_V7, FAST_GLOB_DIM_ORACLE), glob_dim
    if glob_dim == FAST_GLOB_DIM_V5:
        return obs_bundle(state, sc, glob_dim), None
    if glob_dim == FAST_GLOB_DIM_ORACLE:
        tf, gf, cs = fast_observe_oracle_v7_with_cs(state, sc)
    elif glob_dim == FAST_GLOB_DIM_V7:
        tf, gf, cs = fast_observe_v7_with_cs(state, sc)
    else:
        tf, gf, cs = fast_observe_v6_with_cs(state, sc)
    tok, tid, tv = fast_observe_river_tokens(state)
    return (tf, gf, tok, tid, tv), cs


def policy_fn_for(params, allow_oracle: bool = False):
    """-> (fn(params, o) -> (logits, v, h), description). o = obs_bundle output (batched).
    Non-attention checkpoints (v1/v2/v3) get PREFIX slices of the v4+ features (bit-identical to their own obs).
    Omniscient (v7_oracle) checkpoints raise OracleCheckpointError unless ``allow_oracle`` (oracle runs only)."""
    if not allow_oracle:
        assert_not_oracle_params(params, 'policy_fn_for')
    drop_uk = isinstance(params, dict) and ('drop_greedy_ukeire_marker' in params)
    _tf = apply_drop_greedy_ukeire if drop_uk else (lambda t: t)
    d_tag = '+dropuk' if drop_uk else ''
    if is_attn_params(params):
        n_tc, n_gd = attn_obs_dims_of(params)
        from phase4_v7_modules import actor_apply_v7, infer_arch_v7, is_v7_actor_params
        if is_v7_actor_params(params):
            fn = lambda p, o: actor_apply_v7(p, _tf(o[0][..., :n_tc]), o[1][..., :n_gd], o[2], o[3], o[4], compute_dtype=jnp.float32)  # noqa: E731
            arch = infer_arch_v7(params)
            o_tag = '-ORACLE' if is_oracle_actor_params(params) else ''
            return fn, (f'v7-{arch["obs_version"]}{d_tag}{o_tag} d{arch["d_model"]}x{arch["n_blocks"]} ffn{arch["ffn_dim"]} '
                        f'h{arch["hidden"]} H{arch["attn_heads"]}x{arch["attn_dk"]} {count_params(params):,}p')
        from phase3_v4_modules import actor_apply_v4, is_v4_actor_params
        if is_v4_actor_params(params):
            fn = lambda p, o: actor_apply_v4(p, _tf(o[0][..., :n_tc]), o[1][..., :n_gd], o[2], o[3], o[4])  # noqa: E731
            tag = 'attn-v6-moe' if 'moe_router' in params else 'attn-v4'
        else:
            fn = lambda p, o: actor_apply_v2(p, _tf(o[0][..., :n_tc]), o[1][..., :n_gd], o[2], o[3], o[4])  # noqa: E731
            tag = 'attn'
        arch = infer_arch_v2(params)
        return fn, (f'{tag}-{arch["obs_version"]}{d_tag} d{arch["d_model"]}x{arch["n_blocks"]} h{arch["hidden"]} '
                    f'H{arch["attn_heads"]}x{arch["attn_dk"]} {count_params(params):,}p')
    dims = obs_dims_of(params)
    assert dims in OBS_BY_DIMS, f'unexpected checkpoint obs dims {dims}'
    n_tc, n_gd = dims
    fn = lambda p, o: actor_apply(p, _tf(o[0][..., :n_tc]), o[1][..., :n_gd])  # noqa: E731
    return fn, OBS_BY_DIMS[dims] + d_tag


# ======================================================================================
# Trainer (phase2c build() with the obs bundle, actor v2, equivariant aux heads and anchor mixing)
# ======================================================================================
def build(args):
    import optax
    import mahjax
    from phase2_ab_trainer import (CTX_DIM, MAX_SLOTS, NP, RANK_REWARD, critic_apply, ctx_of, grp_features,
                                   grp_logits, grp_value, kyoku_changed, masked_logits, observe_as, phi_after,
                                   rank_soft_labels, tree_take, tree_where)
    from phase2c_arm_bplusplus import bucket_normalize, decision_bucket, grp_ema_update
    from phase3_v4_modules import (actor_apply_v4, actor_trunk_v4, bucket_normalize_safe,
                                   defensive_shanten_logits, tile_critic_apply)

    B, T = args.num_envs, args.rollout_len
    B_opp = 0 if args.disable_pfsp else int(round(B * args.pfsp_frac))
    B_self = B - B_opp
    use_sym = not args.disable_sym18
    use_bucket = not args.disable_bucket_adv_norm
    use_bucket_floor = bool(getattr(args, 'bucket_sd_floor_global', False))
    use_v4_actor = bool(getattr(args, 'use_v4_actor', False))
    use_v7_actor = bool(getattr(args, 'use_v7_actor', False))
    assert not (use_v4_actor and use_v7_actor), 'pick either --use-v4-actor or --use-v7-actor'
    drop_greedy_ukeire = bool(getattr(args, 'drop_greedy_ukeire', False))
    v7_dtype_str = str(getattr(args, 'v7_compute_dtype', 'bf16'))
    v7_dtype = {'bf16': jnp.bfloat16, 'f16': jnp.float16, 'f32': jnp.float32}[v7_dtype_str]
    # Level-2 #2 (opt-in): v4 actor activation dtype for the learner / snapshot forward + update (None = legacy F32).
    # build_eval / policy_fn_for / eval_vs_mortal / checkpoint export are untouched (deployed policy = F32 forward).
    v4_act_dtype = {'f32': None, 'bf16': jnp.bfloat16, 'f16': jnp.float16}[str(getattr(args, 'v4_act_dtype', 'f32'))]
    if v4_act_dtype is not None:
        assert use_v4_actor and not bool(getattr(args, 'use_v6_moe', False)), \
            '--v4-act-dtype bf16/f16 requires --use-v4-actor (not --use-v6-moe / --use-v7-actor)'
    z_loss_coef = float(getattr(args, 'z_loss_coef', 0.0))
    aux_outcome_coef = float(getattr(args, 'aux_outcome_coef', 0.0))
    use_aux_outcome = use_v7_actor and (aux_outcome_coef > 0.0)
    use_tile_critic = bool(getattr(args, 'use_tile_critic', False))
    # Omniscient ASYMMETRIC critic: the training-only critic also reads the v7_oracle extra channels (oc_tf (34, 23),
    # oc_gf (26,)) of the TRUE state; the actor input / params are untouched (public obs, no oracle marker).
    use_oc = bool(getattr(args, 'use_omniscient_critic', False))
    if use_oc:
        assert args.obs_version != ORACLE_OBS_VERSION, '--use-omniscient-critic is for fair (public) actors only'
    def_anchor_frac = float(getattr(args, 'def_anchor_frac', 0.0))
    use_def_anchor = B_opp > 0 and def_anchor_frac > 0.0
    self_def_frac = float(getattr(args, 'self_def_frac', 0.0))
    self_def_alpha = float(getattr(args, 'self_def_alpha', 80.0))
    use_self_def = (use_v4_actor or use_v7_actor) and B_opp > 0 and self_def_frac > 0.0
    use_anchor = args.anchor_fn is not None and B_opp > 0 and args.anchor_frac > 0.0
    self_sel_riichi_frac = float(getattr(args, 'self_sel_riichi_frac', 0.0))
    use_self_sel_riichi = (args.obs_version in GLOB_V5_PLUS_OBS) and B_opp > 0 and self_sel_riichi_frac > 0.0
    self_yaku_call_frac = float(getattr(args, 'self_yaku_call_frac', 0.0))
    self_yaku_call_boost = float(getattr(args, 'self_yaku_call_boost', 2.0))
    self_yaku_call_min_dora = float(getattr(args, 'self_yaku_call_min_dora', 0.0))
    use_self_yaku_call = (args.obs_version in GLOB_V5_PLUS_OBS) and B_opp > 0 and self_yaku_call_frac > 0.0
    use_any_anc_mode = use_anchor or use_def_anchor or use_self_def or use_self_sel_riichi or use_self_yaku_call
    # Level-2 #3 (opt-in --static-anchor-slice): the LAST B_anc envs of the PFSP half always play the call-style anchor
    # (code 1) and the first B_opp_non = B_opp - B_anc envs never do, so the snapshot trunk and anchor_fn each run only
    # on their own slice instead of on all B_opp envs. B_anc is a multiple of NP under --duplicate-train, so the
    # 4-env duplicate groups never straddle the boundary.
    use_static_anc = bool(getattr(args, 'static_anchor_slice', False)) and use_anchor
    if use_static_anc:
        _dup_on = bool(args.duplicate_train)
        if _dup_on:
            B_anc = int(round(B_opp * args.anchor_frac / NP)) * NP
        else:
            B_anc = int(round(B_opp * args.anchor_frac))
        B_anc = min(max(B_anc, 0), B_opp)
        if _dup_on:
            B_anc -= B_anc % NP
    else:
        B_anc = 0
    B_opp_non = B_opp - B_anc
    fix_boundary_ood = bool(getattr(args, 'fix_boundary_ood', False))
    force_yaku_call_frac = float(getattr(args, 'force_yaku_call_frac', 0.0))
    use_force_yaku_call = B_self > 0 and force_yaku_call_frac > 0.0
    if use_force_yaku_call:
        assert args.obs_version in GLOB_V5_PLUS_OBS, '--force-yaku-call-frac requires --obs-version v5/v6/v7 (GC_CALL_CONFIRMS_YAKU)'
    from mahjax.common.action import Action
    _call_mask_87 = jnp.zeros((NUM_ACTIONS,), dtype=bool).at[int(Action.PON):int(Action.CHI_R_RED) + 1].set(True)
    # anc 5 yaku-call boost: PON / CHI only (an open kan never confirms a new yaku and costs a tile of shape)
    _ponchi_acts = (int(Action.PON), int(Action.PON_RED), int(Action.CHI_L), int(Action.CHI_L_RED), int(Action.CHI_M),
                    int(Action.CHI_M_RED), int(Action.CHI_R), int(Action.CHI_R_RED))
    assert _ponchi_acts == (75, 76, 78, 79, 80, 81, 82, 83) and int(Action.OPEN_KAN) == 77, _ponchi_acts
    _ponchi_mask_87 = jnp.zeros((NUM_ACTIONS,), dtype=bool).at[jnp.asarray(_ponchi_acts)].set(True)
    _a_pass = int(Action.PASS)
    guard_mode = str(getattr(args, 'train_call_shanten_guard', 'off'))
    assert guard_mode in GUARD_MODES, guard_mode
    cs_table_v = jax.vmap(call_shanten_table, in_axes=(0, None))
    # Perf #3 (default ON, bit-identical): reuse the call_shanten_table the v6 / v7 / v7_oracle obs already computed
    dedup_cs = not bool(getattr(args, 'disable_cs_dedup', False))
    # Perf #2 (opt-in): play forced one-legal-action nodes as ordinary scan steps (GAE pass-through, w = 0)
    no_skip_forced = bool(getattr(args, 'no_skip_forced', False))
    # Perf #1 (opt-in): PPO minibatches gather only w > 0 (learner, GAE-kept) rows into a smaller static capacity
    use_compact = bool(getattr(args, 'compact_update', False))
    # Phase B #4 (opt-in): one jitted lax.scan over the n_mb minibatches of an epoch
    use_fused = bool(getattr(args, 'fused_update', False))
    # Phase B #5 (opt-in): traj stores the river tokens as a lossless (RIVER_TOKENS, 3) uint8 packing
    use_tok_p = bool(getattr(args, 'compact_river_tok', False))
    tok_keys = ('tok_p',) if use_tok_p else ('tok', 'tid', 'tv')

    def call_guard_masks(st, sc, cs=None):
        """-> (eff_mask (B, 87), nonadv (B, 87)). ``nonadv`` = legal calls that neither lower the normal-form
        shanten nor keep tenpai ('advance_or_tenpai' blocked set on the RAW mask, telemetry); ``eff_mask`` = the
        raw legal mask minus the active --train-call-shanten-guard set (== raw mask when 'off'). PASS is never
        removed, so a node never loses all legal actions. ``cs`` = an already computed batched call_shanten_table of
        ``st`` (obs_bundle_with_cs), else it is computed here."""
        m = st.legal_action_mask
        cur, after, legal = cs_table_v(st, sc) if cs is None else cs
        nonadv = guard_blocked_from_table(cur, after, legal, m, 'advance_or_tenpai')
        if guard_mode == 'off':
            return m, nonadv
        if guard_mode == 'advance_or_tenpai':
            blocked = nonadv
        elif guard_mode == 'advance_normal_or_yakuhai':
            blocked = jax.vmap(call_guard_blocked, in_axes=(0, None, None))(st, sc, guard_mode)
        else:
            blocked = guard_blocked_from_table(cur, after, legal, m, guard_mode)
        return m & ~blocked, nonadv

    def guarded_mask(st, sc, cs=None):
        if guard_mode == 'off':
            return st.legal_action_mask
        return call_guard_masks(st, sc, cs)[0]
    _a_riichi = int(Action.RIICHI)
    anchor_fn = args.anchor_fn
    n_tc, n_gd = OBS_DIMS[args.obs_version]
    gamma, lam = args.gamma_single, args.gae_lambda

    def _prep_learner_tf(tf):
        return apply_drop_greedy_ukeire(tf) if drop_greedy_ukeire else tf

    def our_apply(ap, o):
        tf_in = _prep_learner_tf(o[0][..., :n_tc])
        if use_v7_actor:
            from phase4_v7_modules import actor_apply_v7
            return actor_apply_v7(ap, tf_in, o[1][..., :n_gd], o[2], o[3], o[4], compute_dtype=v7_dtype)
        if use_v4_actor:
            return actor_apply_v4(ap, tf_in, o[1][..., :n_gd], o[2], o[3], o[4], act_dtype=v4_act_dtype)
        return actor_apply_v2(ap, tf_in, o[1][..., :n_gd], o[2], o[3], o[4])

    def our_trunk_full(ap, o):
        tf_in = _prep_learner_tf(o[0][..., :n_tc])
        if use_v7_actor:
            from phase4_v7_modules import actor_trunk_v7
            lg, vpub, h, x, zt, zd, _ = actor_trunk_v7(
                ap, tf_in, o[1][..., :n_gd], o[2], o[3], o[4], compute_dtype=v7_dtype)
            return lg, vpub, h, x, zt, zd
        if use_v4_actor:
            lg, vpub, h, x, zt, zd = actor_trunk_v4(ap, tf_in, o[1][..., :n_gd], o[2], o[3], o[4],
                                                    act_dtype=v4_act_dtype)
            return lg, vpub, h, x, zt, zd
        lg, vpub, h, x = actor_trunk_v2(ap, tf_in, o[1][..., :n_gd], o[2], o[3], o[4])
        return lg, vpub, h, x, None, None

    def eval_critic(cp, h, x, sp, oc_tf=None, oc_gf=None):
        # stop_gradient: the critic (and with --use-omniscient-critic its oracle inputs) never shapes the actor trunk
        h = jax.lax.stop_gradient(h)
        x = None if x is None else jax.lax.stop_gradient(x)
        if use_tile_critic:
            return tile_critic_apply(cp, h, x, sp, oc_tf, oc_gf)
        return critic_apply(cp, h, sp, oc_tf, oc_gf)

    def oc_obs(st, seat=None):
        """(oc_tf (B,34,23), oc_gf (B,26)) f32 of the TRUE batched state ``st`` from the perspective of ``seat``
        (static int; None = each env's current_player), or (None, None) when --use-omniscient-critic is off."""
        if not use_oc:
            return None, None
        return jax.vmap(lambda s_: fast_observe_oracle_critic_extra(s_, None, seat))(st)

    env_half = mahjax.make('red_4p', round_mode='half', order_points=[0, 0, 0, 0])
    env_single = mahjax.make('red_4p', round_mode='single', order_points=[0, 0, 0, 0])
    _step_fn = step_single if no_skip_forced else step_skip_forced
    step_train = jax.vmap(functools.partial(_step_fn, env_single))
    step_half = jax.vmap(functools.partial(_step_fn, env_half))
    _bundle_gd = getattr(args, 'bundle_glob_dim', None) or bundle_glob_dim(n_gd)
    obs_v = jax.vmap(functools.partial(obs_bundle, glob_dim=_bundle_gd), in_axes=(0, None))
    _obs_cs_v = jax.vmap(functools.partial(obs_bundle_with_cs, glob_dim=_bundle_gd), in_axes=(0, None))

    def obs_cs_v(st, sc):
        """-> (batched obs bundle, batched call_shanten_table or None); None when dedup is off or the bundle is v5."""
        if dedup_cs:
            return _obs_cs_v(st, sc)
        return obs_v(st, sc), None

    def forced_node(st):
        """(B,) bool: --no-skip-forced pass-through node = live node with exactly one RAW legal action (the guard never
        changes such a node: it only removes calls where PASS is also legal). All False in the legacy mode."""
        if not no_skip_forced:
            return jnp.zeros(st.terminated.shape, bool)
        return (~st.terminated) & (st.legal_action_mask.sum(-1) == 1)
    priv_v = jax.vmap(fast_observe_privileged)
    ctx_v = jax.vmap(ctx_of)
    grp_value_v = jax.vmap(grp_value, in_axes=(None, 0))
    phi_after_v = jax.vmap(phi_after, in_axes=(None, 0))
    pool_mult = args.reset_pool_mult
    opp_env = jnp.arange(B) >= B_self
    late_frac = float(args.late_game_frac)
    use_dup = bool(args.duplicate_train) and B_opp > 0
    if use_dup:
        assert B_opp % NP == 0, (f'--duplicate-train needs B_opp (= round(num_envs * pfsp_frac) = {B_opp}) divisible '
                                 f'by {NP}; adjust --num-envs/--pfsp-frac or pass --disable-duplicate-train')
    _arB = jnp.arange(B)
    # duplicate: every env of a PFSP-half 4-group (4g..4g+3) copies the deal key / context / anchor flag of its
    # group leader and permanently sits the learner in seat 0/1/2/3 -> exact paired-deck rollouts, zero bias.
    dup_src_B = jnp.where(opp_env, B_self + NP * ((_arB - B_self) // NP), _arB) if use_dup else _arB
    dup_seat = (_arB - B_self) % NP

    def dup_map(n):
        i = jnp.arange(n)
        return (i // B) * B + dup_src_B[i % B]  # pool layout: index m * B + b

    def init_single_ctx(key, scores_rel, rnd, honba, kyo):
        d = env_single.init(key).round_state.dealer.astype(jnp.int32)
        j = (jnp.arange(NP) - d) % NP
        st = init_single_with_context(env_single, key, scores_rel[j], rnd, honba, kyo)
        iw = ((rnd + j) % NP).astype(jnp.int8)
        return st.replace(round_state=st.round_state.replace(init_wind=iw))

    init_single_ctx_v = jax.vmap(init_single_ctx)

    def sample_contexts(side, key, n):
        G = side['buf_nslot'].shape[0]
        nb = jnp.minimum(side['count'], G)
        kg, ks = jax.random.split(key)
        g = jax.random.randint(kg, (n,), 0, jnp.maximum(nb, 1))
        u = jax.random.uniform(ks, (n,))
        s = jnp.clip(jnp.floor(u * side['buf_nslot'][g]).astype(jnp.int32), 0, MAX_SLOTS - 1)
        ctx = side['buf_ctx'][g, s]
        if late_frac > 0.0:
            # South-3 / All-Last / West weighting: with prob late_frac draw uniformly among the stored VALID contexts
            # with round >= LATE_ROUND (static shapes: inverse-CDF over the flattened (G*MAX_SLOTS) late mask);
            # falls back to the uniform draw above when no late context exists yet.
            kl1, kl2 = jax.random.split(jax.random.fold_in(key, 1))
            valid = (jnp.arange(G)[:, None] < nb) & (jnp.arange(MAX_SLOTS)[None, :] < side['buf_nslot'][:, None])
            late = (valid & (side['buf_ctx'][..., CTX_ROUND] >= LATE_ROUND)).reshape(-1)
            cdf = jnp.cumsum(late.astype(jnp.int32))
            n_late = cdf[-1]
            r = jax.random.randint(kl1, (n,), 0, jnp.maximum(n_late, 1))
            li = jnp.clip(jnp.searchsorted(cdf, r, side='right'), 0, G * MAX_SLOTS - 1)
            use_late = (jax.random.uniform(kl2, (n,)) < late_frac) & (n_late > 0)
            ctx = jnp.where(use_late[:, None], side['buf_ctx'].reshape(G * MAX_SLOTS, CTX_DIM)[li], ctx)
        default = jnp.array([250, 250, 250, 250, 0, 0, 0, 0, 0, 1, 2, 3], F32)
        ctx = jnp.where(nb > 0, ctx, default[None])
        dealer = ctx[:, CTX_DEALER].astype(jnp.int32)
        idx = (dealer[:, None] + jnp.arange(NP)[None]) % NP
        scores_rel = jnp.take_along_axis(ctx[:, CTX_SCORE:CTX_SCORE + NP], idx, axis=1).astype(jnp.int32)
        return (scores_rel, ctx[:, CTX_ROUND].astype(jnp.int32), ctx[:, CTX_HONBA].astype(jnp.int32),
                ctx[:, CTX_KYOTAKU].astype(jnp.int32))

    def init_side(key):
        Bs, G = args.side_envs, args.grp_buffer_games
        st = jax.vmap(env_half.init)(jax.random.split(key, Bs))
        slots = jnp.zeros((Bs, MAX_SLOTS, CTX_DIM), F32).at[:, 0].set(ctx_v(st))
        return {
            'st': st, 'slots': slots, 'nslot': jnp.ones((Bs,), jnp.int32),
            'buf_ctx': jnp.zeros((G, MAX_SLOTS, CTX_DIM), F32), 'buf_nslot': jnp.ones((G,), jnp.int32),
            'buf_lab': jnp.zeros((G, NP, NP), F32), 'count': jnp.zeros((), jnp.int32),
        }

    def side_run(actor_p, side, env_key, pol_key, sc):
        Bs, G = args.side_envs, args.grp_buffer_games
        ar = jnp.arange(Bs)

        def body(c, _):
            sd, ek, pk = c
            st = sd['st']
            ek, k_step, k_rst = jax.random.split(ek, 3)
            pk, k_act = jax.random.split(pk)
            o_s, cs_s = obs_cs_v(st, sc) if guard_mode != 'off' else (obs_v(st, sc), None)
            lg, _, _ = our_apply(actor_p, o_s)
            a = jax.random.categorical(k_act, masked_logits(lg, guarded_mask(st, sc, cs_s)))
            st_n, _ = step_half(st, a, jax.random.split(k_step, Bs))
            done = st_n.terminated
            newk = kyoku_changed(st, st_n) & (sd['nslot'] < MAX_SLOTS)
            si = jnp.clip(sd['nslot'], 0, MAX_SLOTS - 1)
            slots = sd['slots'].at[ar, si].set(jnp.where(newk[:, None], ctx_v(st_n), sd['slots'][ar, si]))
            nslot = sd['nslot'] + newk.astype(jnp.int32)
            labels = jax.vmap(rank_soft_labels)(st_n.round_state.score)
            wi = (sd['count'] + jnp.cumsum(done.astype(jnp.int32)) - 1) % G
            wi = jnp.where(done, wi, G)
            fresh = jax.vmap(env_half.init)(jax.random.split(k_rst, Bs))
            fresh_slots = jnp.zeros_like(slots).at[:, 0].set(ctx_v(fresh))
            sd = {
                'st': tree_where(done, fresh, st_n),
                'slots': jnp.where(done[:, None, None], fresh_slots, slots),
                'nslot': jnp.where(done, 1, nslot),
                'buf_ctx': sd['buf_ctx'].at[wi].set(slots, mode='drop'),
                'buf_nslot': sd['buf_nslot'].at[wi].set(nslot, mode='drop'),
                'buf_lab': sd['buf_lab'].at[wi].set(labels, mode='drop'),
                'count': sd['count'] + done.sum().astype(jnp.int32),
            }
            return (sd, ek, pk), None

        (side, env_key, pol_key), _ = jax.lax.scan(body, (side, env_key, pol_key), None, length=args.side_steps)
        return side, env_key, pol_key

    grp_opt = optax.adam(args.grp_lr)

    def _grp_sample(side, key, n, val):
        G = side['buf_nslot'].shape[0]
        nb = jnp.minimum(side['count'], G)
        kg, ks, kp = jax.random.split(key, 3)
        if val:
            g = 8 * jax.random.randint(kg, (n,), 0, jnp.maximum((nb + 7) // 8, 1))
            w = (g < nb).astype(F32)
        else:
            g = jax.random.randint(kg, (n,), 0, jnp.maximum(nb, 1))
            w = ((g % 8 != 0) & (g < nb)).astype(F32)
        g = jnp.clip(g, 0, G - 1)
        s = jnp.clip(jnp.floor(jax.random.uniform(ks, (n,)) * side['buf_nslot'][g]).astype(jnp.int32), 0, MAX_SLOTS - 1)
        p = jax.random.randint(kp, (n,), 0, NP)
        return jax.vmap(grp_features)(side['buf_ctx'][g, s], p), side['buf_lab'][g, p], w

    def grp_train(gp, gos, side, key):
        def one(c, k):
            gp, gos = c
            x, y, w = _grp_sample(side, k, args.grp_batch, val=False)

            def lf(q):
                ce = -(y * jax.nn.log_softmax(grp_logits(q, x), -1)).sum(-1)
                return (ce * w).sum() / jnp.maximum(w.sum(), 1.0)

            loss, gr = jax.value_and_grad(lf)(gp)
            up, gos = grp_opt.update(gr, gos, gp)
            return (optax.apply_updates(gp, up), gos), loss

        (gp, gos), losses = jax.lax.scan(one, (gp, gos), jax.random.split(key, args.grp_steps))
        return gp, gos, losses.mean()

    def grp_val_r2(gp, side, key):
        x, y, w = _grp_sample(side, key, 8192, val=True)
        rr = jnp.asarray(RANK_REWARD)
        r_true = y @ rr
        r_pred = jax.nn.softmax(grp_logits(gp, x), -1) @ rr
        ws = jnp.maximum(w.sum(), 1.0)
        mu = (w * r_true).sum() / ws
        sse = (w * jnp.square(r_pred - r_true)).sum()
        sst = (w * jnp.square(r_true - mu)).sum()
        return 1.0 - sse / jnp.maximum(sst, 1e-8), w.sum()

    def oc_all_seats(st):
        """[(oc_tf, oc_gf) of seat p for p in 0..3] for the bootstrap values. Computed on the TRUE state with an
        explicit perspective seat, NOT on observe_as(st, p): observe_as swaps legal_action_mask, which would move the
        oracle next-drawer / draw-order channels (they read the acting seat's mask)."""
        return [oc_obs(st, p) for p in range(NP)]

    def values_all_seats(ap, cp, st, sc):
        if fix_boundary_ood:
            p_end = st.current_player.astype(jnp.int32)
            _, _, h, x, _, _ = our_trunk_full(ap, obs_v(st, sc))
            v_end = eval_critic(cp, h, x, priv_v(st), *oc_obs(st))
            return jax.nn.one_hot(p_end, NP, dtype=F32) * v_end[:, None]
        vs = []
        oc_seats = oc_all_seats(st)
        for p in range(NP):
            stp = jax.vmap(observe_as, in_axes=(0, None))(st, p)
            _, _, h, x, _, _ = our_trunk_full(ap, obs_v(stp, sc))
            vs.append(eval_critic(cp, h, x, priv_v(stp), *oc_seats[p]))
        return jnp.stack(vs, axis=1)

    def _anc_codes(u, mask_opp):
        # 0 = PFSP, 1 = call-style anchor, 2 = rule-based defensive anchor, 3 = self-derived aux_def risk opponent,
        # 4 = selective-riichi (dama on bad-wait yaku), 5 = yaku-confirmed call boost opponent
        f1 = args.anchor_frac if use_anchor else 0.0
        f2 = def_anchor_frac if use_def_anchor else 0.0
        f3 = self_def_frac if use_self_def else 0.0
        f4 = self_sel_riichi_frac if use_self_sel_riichi else 0.0
        f5 = self_yaku_call_frac if use_self_yaku_call else 0.0
        c1, c2, c3, c4, c5 = f1, f1 + f2, f1 + f2 + f3, f1 + f2 + f3 + f4, f1 + f2 + f3 + f4 + f5
        code = jnp.where(
            u < c1, 1,
            jnp.where(u < c2, 2, jnp.where(u < c3, 3, jnp.where(u < c4, 4, jnp.where(u < c5, 5, 0))))
        ).astype(jnp.int32)
        return jnp.where(mask_opp, code, 0)

    def _codes_for_envs(u, env_idx):
        """Opponent codes for envs ``env_idx`` (in 0..B-1) from uniforms ``u``. Legacy: ``_anc_codes(u, opp)``.
        --static-anchor-slice: the anchor slice [B - B_anc, B) is always code 1; the rest of the PFSP half draws
        from the non-anchor codes (0, 2..5) with probabilities rescaled by 1 / (1 - anchor_frac) via
        u' = anchor_frac + (1 - anchor_frac) * u (u' >= anchor_frac, so code 1 is impossible there)."""
        is_opp = env_idx >= B_self
        if not use_static_anc:
            return _anc_codes(u, is_opp)
        f1 = float(args.anchor_frac)
        code = _anc_codes(f1 + (1.0 - f1) * u, is_opp)
        return jnp.where(env_idx >= B - B_anc, 1, code).astype(jnp.int32)

    def make_pool(side, env_key):
        n = B * pool_mult
        env_key, kp, kc = jax.random.split(env_key, 3)
        sc_, rnd, hb, ky = sample_contexts(side, kc, n)
        keys = jax.random.split(kp, n)
        pool_anc = jnp.zeros((n,), jnp.int32)
        if use_dup:
            m = dup_map(n)
            keys, sc_, rnd, hb, ky = keys[m], sc_[m], rnd[m], hb[m], ky[m]
            if use_any_anc_mode:
                ka = jax.random.fold_in(kp, 1)
                if use_static_anc:
                    pool_anc = _codes_for_envs(jax.random.uniform(ka, (n,))[m], jnp.arange(n) % B)
                else:
                    pool_anc = _anc_codes(jax.random.uniform(ka, (n,))[m], jnp.tile(opp_env, pool_mult))
        pool = init_single_ctx_v(keys, sc_, rnd, hb, ky)
        return pool, ctx_v(pool), pool_anc, env_key

    def sample_anchor(key):
        if not use_any_anc_mode:
            return jnp.zeros((B,), jnp.int32)
        u = jax.random.uniform(key, (B,))
        if use_dup:
            u = u[dup_src_B]  # one anchor code per 4-env duplicate group
        if use_static_anc:
            return _codes_for_envs(u, _arB)
        return _anc_codes(u, opp_env)

    def opp_decode_variants(lg_o, zt_o, zd_o, o_opp, anc_o, mask_opp_cur, st, lo, hi):
        """Codes 3 / 4 / 5 logit edits for the opponent envs [lo, hi) (absolute env indices) -- the same arithmetic as
        the legacy inline block of collect, used by the --static-anchor-slice path on the non-anchor slice."""
        if use_self_def and zd_o is not None:
            lg_o = apply_deal_in_risk(
                lg_o, zt_o, zd_o, o_opp[1], st.round_state.last_draw[lo:hi],
                alpha_sh2=self_def_alpha, alpha_sh1=self_def_alpha, alpha_tenpai=0.0,
                threat_thresh=SELF_DEF_THREAT_THRESH, row_mask=(anc_o == 3))
        if use_self_sel_riichi:
            suppress_r = (anc_o == 4) & (o_opp[1][:, GC_BAD_WAIT] > 0.5) & (o_opp[1][:, GC_HAS_NONRIICHI_YAKU] > 0.5)
            has_non_r = mask_opp_cur.at[:, _a_riichi].set(False).any(-1)
            lg_o = lg_o.at[:, _a_riichi].set(jnp.where(suppress_r & has_non_r, -1e9, lg_o[:, _a_riichi]))
        if use_self_yaku_call:
            tgt_raw = st.round_state.target[lo:hi].astype(jnp.int32)
            post_dora = (jnp.round(o_opp[1][:, GC_OWN_DORA] * 8.0)
                         + (o_opp[0][:, :, TC_TARGET] * o_opp[0][:, :, TC_DORA]).sum(-1)
                         + (tgt_raw >= 34).astype(F32))
            dora_ok = post_dora >= jnp.float32(self_yaku_call_min_dora - 0.01)
            boost_c = ((anc_o == 5) & (o_opp[1][:, GC_CALL_CONFIRMS_YAKU] > 0.5) & dora_ok).astype(F32) * self_yaku_call_boost
            lg_o = lg_o + boost_c[:, None] * _ponchi_mask_87.astype(F32)[None, :]
        return lg_o

    def static_slice_opp_actions(opp_p, anc_p, o, mask, st, anc, k_opp, k_an):
        """--static-anchor-slice: (B_opp,) opponent actions. The snapshot trunk (+ codes 2..5 variants) runs ONLY on
        the non-anchor slice [B_self, B_self + B_opp_non) and anchor_fn ONLY on the anchor slice [B - B_anc, B)."""
        parts = []
        lo, mid = B_self, B_self + B_opp_non
        if B_opp_non > 0:
            o_n = jax.tree_util.tree_map(lambda z: z[lo:mid], o)
            mask_n = mask[lo:mid]
            anc_n = anc[lo:mid]
            lg_o, _, _, _, zt_o, zd_o = our_trunk_full(opp_p, o_n)
            lg_o = opp_decode_variants(lg_o, zt_o, zd_o, o_n, anc_n, mask_n, st, lo, mid)
            a_n = jax.random.categorical(k_opp, masked_logits(lg_o, mask_n))
            if use_def_anchor:
                lg_d = defensive_shanten_logits(o_n[0], o_n[1], mask_n)
                a_d = jnp.argmax(masked_logits(lg_d, mask_n), axis=-1)
                a_n = jnp.where(anc_n == 2, a_d, a_n)
            parts.append(a_n)
        if B_anc > 0:
            o_a = jax.tree_util.tree_map(lambda z: z[mid:], o)
            lg_a, _, _ = anchor_fn(anc_p, o_a)
            parts.append(jax.random.categorical(k_an, masked_logits(lg_a, mask[mid:])))
        return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)

    def collect(ap, cp, gtp, side, opp_p, opp_live, anc_p, sc, carry):
        st, ctxb, lseat, anc, env_key, pol_key = carry
        pool, pool_ctx, pool_anc, env_key = make_pool(side, env_key)
        pool_late = pool_ctx[:, CTX_ROUND] >= LATE_ROUND
        uses = jnp.zeros((B,), jnp.int32)
        ar = jnp.arange(B)
        is_self_env = ar < B_self

        def body(c, _):
            st, ctxb, lseat, anc, uses, ek, pk = c
            ek, k_step, k_seat, k_anc = jax.random.split(ek, 4)
            pk, k_act, k_opp, k_an = jax.random.split(pk, 4)
            o, cs_o = obs_cs_v(st, sc)
            # every seat (learner, PFSP snapshot, anchors) acts on the guarded mask; it is also what traj stores, so
            # PPO's log-softmax / entropy are taken over exactly the action set the behaviour policy sampled from
            mask, nonadv_m = call_guard_masks(st, sc, cs_o)
            skip = forced_node(st)
            guard_cut = (mask != st.legal_action_mask).any(-1)
            cpl = st.current_player.astype(jnp.int32)
            lg, _, h, x, _, _ = our_trunk_full(ap, o)
            ml = masked_logits(lg, mask)
            a = jax.random.categorical(k_act, ml)
            # Telemetry & optional forced yaku-call exploration (in B_self only, GAE-cut at step t0)
            call_m = mask & _call_mask_87[None, :]
            can_call = (~st.terminated) & mask[:, _a_pass] & call_m.any(-1)
            yaku_ok = can_call & (o[1][:, GC_CALL_CONFIRMS_YAKU] > 0.5) if args.obs_version in GLOB_V5_PLUS_OBS else jnp.zeros((B,), bool)
            vol_yaku_call = yaku_ok & (a != _a_pass)
            forced = jnp.zeros((B,), bool)
            if use_force_yaku_call:
                k_fc_u, k_fc_a = jax.random.split(jax.random.fold_in(k_act, 77))
                do_force = is_self_env & yaku_ok & (jax.random.uniform(k_fc_u, (B,)) < force_yaku_call_frac)
                fcall_mask = jnp.where(call_m.any(-1, keepdims=True), call_m, mask)
                a_fcall = jax.random.categorical(k_fc_a, masked_logits(lg, fcall_mask))
                a = jnp.where(do_force, a_fcall, a)
                forced = do_force
            learner = jnp.ones((B,), bool)
            if B_opp > 0 and use_static_anc:
                a_o = static_slice_opp_actions(opp_p, anc_p, o, mask, st, anc, k_opp, k_an)
                anc_o = anc[B_self:]
                is_seat = cpl[B_self:] == lseat[B_self:]
                is_l = jnp.where(anc_o > 0, is_seat, opp_live | is_seat)  # == legacy (use_any_anc_mode is True)
                a = a.at[B_self:].set(jnp.where(is_l, a[B_self:], a_o))
                learner = learner.at[B_self:].set(is_l)
            elif B_opp > 0:
                o_opp = jax.tree_util.tree_map(lambda z: z[B_self:], o)
                lg_o, _, _, _, zt_o, zd_o = our_trunk_full(opp_p, o_opp)
                anc_o = anc[B_self:]
                mask_opp_cur = mask[B_self:]
                if use_self_def and zd_o is not None:
                    # Self-derived defensive opponent (Opus #4): PFSP snapshot + aux_def risk penalty on non-tenpai
                    lg_o = apply_deal_in_risk(
                        lg_o, zt_o, zd_o, o_opp[1], st.round_state.last_draw[B_self:],
                        alpha_sh2=self_def_alpha, alpha_sh1=self_def_alpha, alpha_tenpai=0.0,
                        threat_thresh=SELF_DEF_THREAT_THRESH, row_mask=(anc_o == 3))
                if use_self_sel_riichi:
                    # Zero-base selective-riichi decode variant: dama on bad-wait yaku tenpai
                    suppress_r = (anc_o == 4) & (o_opp[1][:, GC_BAD_WAIT] > 0.5) & (o_opp[1][:, GC_HAS_NONRIICHI_YAKU] > 0.5)
                    has_non_r = mask_opp_cur.at[:, _a_riichi].set(False).any(-1)
                    lg_o = lg_o.at[:, _a_riichi].set(jnp.where(suppress_r & has_non_r, -1e9, lg_o[:, _a_riichi]))
                if use_self_yaku_call:
                    # Zero-base yaku-confirmed (+ optional dora>=min_dora) call boost decode variant
                    tgt_raw = st.round_state.target[B_self:].astype(jnp.int32)
                    post_dora = (jnp.round(o_opp[1][:, GC_OWN_DORA] * 8.0)
                                 + (o_opp[0][:, :, TC_TARGET] * o_opp[0][:, :, TC_DORA]).sum(-1)
                                 + (tgt_raw >= 34).astype(F32))
                    dora_ok = post_dora >= jnp.float32(self_yaku_call_min_dora - 0.01)
                    boost_c = ((anc_o == 5) & (o_opp[1][:, GC_CALL_CONFIRMS_YAKU] > 0.5) & dora_ok).astype(F32) * self_yaku_call_boost
                    lg_o = lg_o + boost_c[:, None] * _ponchi_mask_87.astype(F32)[None, :]
                a_o = jax.random.categorical(k_opp, masked_logits(lg_o, mask_opp_cur))
                is_seat = cpl[B_self:] == lseat[B_self:]
                is_l = opp_live | is_seat
                if use_anchor:
                    lg_a, _, _ = anchor_fn(anc_p, o_opp)
                    a_a = jax.random.categorical(k_an, masked_logits(lg_a, mask_opp_cur))
                    a_o = jnp.where(anc_o == 1, a_a, a_o)
                if use_def_anchor:
                    lg_d = defensive_shanten_logits(o_opp[0], o_opp[1], mask_opp_cur)
                    a_d = jnp.argmax(masked_logits(lg_d, mask_opp_cur), axis=-1)
                    a_o = jnp.where(anc_o == 2, a_d, a_o)
                if use_any_anc_mode:
                    is_l = jnp.where(anc_o > 0, is_seat, is_l)
                a = a.at[B_self:].set(jnp.where(is_l, a[B_self:], a_o))
                learner = learner.at[B_self:].set(is_l)
            logp = jnp.take_along_axis(jax.nn.log_softmax(ml, -1), a[:, None], 1)[:, 0]
            # learner DECISIONS: forced (--no-skip-forced) pass-through nodes are no decisions (w = 0, no telemetry);
            # ``learner`` itself keeps meaning "learner's seat" (anc-5 seat telemetry below)
            lrn_dec = learner & ~skip
            # call telemetry on the RAW legal mask: chosen chi / pon / open kan, and whether it was non-advancing
            is_call_a = (~st.terminated) & (a >= int(Action.PON)) & (a <= int(Action.CHI_R_RED))
            nonadv_a = is_call_a & jnp.take_along_axis(nonadv_m, a[:, None], 1)[:, 0]
            anc5_seat = (anc == 5) & ~learner
            sp = priv_v(st)
            oc_tf, oc_gf = oc_obs(st)  # (None, None) unless --use-omniscient-critic
            if use_tok_p:  # lossless (B, RIVER_TOKENS, 3) uint8 (unpacked bit-exactly in _mb_grads)
                tr = {'tf': o[0].astype(F16), 'gf': o[1], 'tok_p': pack_river_token_feats(o[2], o[3], o[4]),
                      'mask': mask, 'a': a, 'logp': logp, 'cp': cpl, 'sp': sp.astype(F16),
                      'val': eval_critic(cp, h, x, sp, oc_tf, oc_gf), 'lrn': lrn_dec, 'forced': forced}
            else:
                tr = {'tf': o[0].astype(F16), 'gf': o[1], 'tok': o[2].astype(F16), 'tid': o[3].astype(jnp.int8),
                      'tv': o[4] > 0.5, 'mask': mask, 'a': a, 'logp': logp, 'cp': cpl, 'sp': sp.astype(F16),
                      'val': eval_critic(cp, h, x, sp, oc_tf, oc_gf), 'lrn': lrn_dec, 'forced': forced}
            if use_oc:  # same storage as tf (f16; every oc_tf value is a short dyadic -> exact) / gf (f32)
                tr['oc_tf'], tr['oc_gf'] = oc_tf.astype(F16), oc_gf.astype(F32)
            if no_skip_forced:
                tr['skip'] = skip
            st_n, _ = step_train(st, a, jax.random.split(k_step, B))
            done = st_n.terminated
            r4 = phi_after_v(gtp, st_n) - grp_value_v(gtp, ctxb)
            tr['r4'] = jnp.where(done[:, None], r4, 0.0).astype(F32)
            tr['done'] = done
            if use_aux_outcome:
                dscore4 = st_n.round_state.score.astype(F32) - ctxb[:, :4].astype(F32)
                has_won4 = st_n.players.has_won.astype(bool)
                settlement4 = dscore4 + 10.0 * st_n.players.riichi.astype(F32)
                any_safe_nonw = jnp.any((settlement4 >= 0.0) & (~has_won4), axis=-1, keepdims=True)
                dealin4 = has_won4.any(-1, keepdims=True) & (~has_won4) & (settlement4 < 0.0) & any_safe_nonw
                out4 = jnp.stack([
                    has_won4.astype(F32),
                    dealin4.astype(F32),
                    jnp.clip(dscore4 / 80.0, -4.0, 4.0),
                ], axis=-1)
                tr['out4'] = jnp.where(done[:, None, None], out4, 0.0)
            is_any_anc = anc > 0
            pv = done & opp_env & ~opp_live & ~is_any_anc
            tr['opp_r'] = jnp.where(pv, r4[ar, lseat], 0.0).astype(F32)
            tr['opp_done'] = pv
            av = done & is_any_anc
            tr['anc_r'] = jnp.where(av, r4[ar, lseat], 0.0).astype(F32)
            tr['anc_done'] = av
            tr['anc_dec'] = is_any_anc & lrn_dec
            tr['yaku_opps'] = yaku_ok & lrn_dec
            tr['yaku_vol_calls'] = vol_yaku_call & lrn_dec
            tr['lrn_call'], tr['lrn_nonadv'] = is_call_a & lrn_dec, nonadv_a & lrn_dec
            tr['anc5_call'], tr['anc5_nonadv'] = is_call_a & anc5_seat, nonadv_a & anc5_seat
            tr['guard_cut'] = guard_cut & ~st.terminated
            tr['guard_empty'] = st.legal_action_mask.any(-1) & ~mask.any(-1)
            pidx = ar + B * (uses % pool_mult)
            st_o = tree_where(done, tree_take(pool, pidx), st_n)
            ctxb = jnp.where(done[:, None], pool_ctx[pidx], ctxb)
            tr['late_rst'] = done & pool_late[pidx]
            new_seat = jax.random.randint(k_seat, (B,), 0, NP)
            if use_dup:
                new_seat = jnp.where(opp_env, dup_seat, new_seat)
                new_anc = pool_anc[pidx]  # k-th reset of every env in a 4-group shares deal, context AND anchor flag
            else:
                new_anc = sample_anchor(k_anc)
            lseat = jnp.where(done, new_seat, lseat)
            anc = jnp.where(done, new_anc, anc)
            return (st_o, ctxb, lseat, anc, uses + done.astype(jnp.int32), ek, pk), tr

        c, traj = jax.lax.scan(body, (st, ctxb, lseat, anc, uses, env_key, pol_key), None, length=T)
        st, ctxb, lseat, anc, _, env_key, pol_key = c
        v4_last = values_all_seats(ap, cp, st, sc)
        traj['end_cp'] = st.current_player.astype(jnp.int32)
        yop = traj['yaku_opps'].astype(F32).sum()
        n_lc, n_ln = traj['lrn_call'].astype(F32).sum(), traj['lrn_nonadv'].astype(F32).sum()
        n_ac, n_an = traj['anc5_call'].astype(F32).sum(), traj['anc5_nonadv'].astype(F32).sum()
        stats = {'episodes': traj['done'].sum(), 'learner_frac': traj['lrn'].astype(F32).mean(),
                 'forced_calls': traj['forced'].astype(F32).sum(),
                 'yaku_call_opps': yop,
                 'yaku_call_vol_rate': traj['yaku_vol_calls'].astype(F32).sum() / jnp.maximum(yop, 1.0),
                 'late_ctx_frac': pool_late.astype(F32).mean(), 'late_resets': traj['late_rst'].sum(),
                 'opp_r_sum': traj['opp_r'].sum(), 'opp_eps': traj['opp_done'].sum(),
                 'anchor_r_sum': traj['anc_r'].sum(), 'anchor_eps': traj['anc_done'].sum(),
                 'anchor_learner_frac': traj['anc_dec'].astype(F32).sum() / jnp.maximum(traj['lrn'].sum(), 1),
                 'lrn_calls': n_lc, 'lrn_nonadv_calls': n_ln, 'lrn_nonadv_call_rate': n_ln / jnp.maximum(n_lc, 1.0),
                 'anc5_calls': n_ac, 'anc5_nonadv_calls': n_an, 'anc5_nonadv_call_rate': n_an / jnp.maximum(n_ac, 1.0),
                 'guard_cut_nodes': traj['guard_cut'].astype(F32).sum(),
                 'guard_empty_rows': traj['guard_empty'].astype(F32).sum()}
        if no_skip_forced:
            stats['skip_frac'] = traj['skip'].astype(F32).mean()
        for k in ('opp_r', 'opp_done', 'anc_r', 'anc_done', 'anc_dec', 'late_rst', 'yaku_opps', 'yaku_vol_calls',
                  'lrn_call', 'lrn_nonadv', 'anc5_call', 'anc5_nonadv', 'guard_cut', 'guard_empty'):
            del traj[k]
        return (st, ctxb, lseat, anc, env_key, pol_key), traj, v4_last, stats

    def per_player_gae(traj, v4_last):
        forced_t = traj['forced'] if 'forced' in traj else jnp.zeros_like(traj['done'])
        # --no-skip-forced pass-through nodes: the step's reward / done still flow into the carry (exactly as when
        # step_skip_forced folded the node into the previous transition), but the acting seat's carry is untouched
        # (no extra discount, no bootstrap from the forced node's value) and the row gets keep = False (w = 0).
        skip_t = traj['skip'] if 'skip' in traj else jnp.zeros_like(traj['done'])
        if fix_boundary_ood and 'end_cp' in traj:
            vnext_init = jax.nn.one_hot(traj['end_cp'], NP, dtype=jnp.bool_)
        else:
            vnext_init = jnp.ones((B, NP), dtype=jnp.bool_)

        def body(c, inp):
            nv4, ar4, g4, vnext = c
            r4, v, d, p, frc, skp = inp
            nt = (1.0 - d.astype(F32))[:, None]
            nv4, g4 = nv4 * nt, g4 * nt
            ar4 = ar4 * nt + r4
            vnext = jnp.where(d[:, None], True, vnext)
            oh = jax.nn.one_hot(p, NP, dtype=F32)
            has_valid = jnp.any(vnext & (oh > 0.5), axis=-1)
            sel = (oh > 0.5) & (~skp)[:, None]
            keep = has_valid & (~frc) & (~skp)
            delta = (ar4 * oh).sum(-1) + gamma * (nv4 * oh).sum(-1) - v
            ng_raw = delta + gamma * lam * (g4 * oh).sum(-1)
            ng = jnp.where(keep, ng_raw, jnp.zeros_like(ng_raw))
            return (jnp.where(sel, v[:, None], nv4), jnp.where(sel, 0.0, ar4),
                    jnp.where(sel, ng[:, None], g4), vnext | sel), (ng, keep)

        init = (v4_last.astype(F32), jnp.zeros((B, NP), F32), jnp.zeros((B, NP), F32), vnext_init)
        _, (adv, keep_mask) = jax.lax.scan(
            body, init, (traj['r4'], traj['val'].astype(F32), traj['done'], traj['cp'], forced_t, skip_t), reverse=True)
        return adv, adv + traj['val'].astype(F32), keep_mask

    use_adaptive_kl = float(getattr(args, 'adaptive_kl_target', 0.0)) > 0.0
    if use_adaptive_kl:
        opt_a = optax.chain(
            optax.clip_by_global_norm(args.max_grad_norm),
            optax.adamw(args.lr, weight_decay=1e-4),
        )
    else:
        sched_a = optax.linear_schedule(args.lr, args.lr * 0.3, args.lr_decay_steps)
        opt_a = optax.chain(optax.clip_by_global_norm(args.max_grad_norm), optax.adamw(sched_a, weight_decay=1e-4))
    opt_c = optax.chain(optax.clip_by_global_norm(args.max_grad_norm), optax.adam(args.critic_lr))
    sym_v = jax.vmap(apply_sym18)
    sym_priv_v = jax.vmap(apply_sym18_priv)
    sym_tid_v = jax.vmap(sym18_tok_tile_id)
    sym_oc_v = jax.vmap(apply_sym18_oc_tf)
    use_aux_def = args.aux_def_coef > 0.0
    use_aux_hand = args.aux_hand_coef > 0.0

    Ntot = T * B
    mbs = args.minibatch_size
    n_mb = Ntot // mbs
    # --compact-update: static minibatch capacity for the compacted (w > 0 only) rows; an update whose active rows do
    # not fit (ceil(n_active / n_mb) > mbs_c) falls back to capacity mbs (always fits) -> at most 2 compilations.
    mbs_c = min(mbs, max(8, int(math.ceil(mbs * float(getattr(args, 'compact_mb_frac', 0.75)) / 8.0)) * 8))

    @jax.jit
    def _prep_update(traj, v4_last, key):
        adv, ret, keep_mask = per_player_gae(traj, v4_last)
        keep = ('tf', 'gf') + tok_keys + ('mask', 'a', 'logp', 'sp') + (('oc_tf', 'oc_gf') if use_oc else ())
        flat = {k: traj[k].reshape((Ntot,) + traj[k].shape[2:]) for k in keep}
        if use_aux_outcome and 'out4' in traj:
            def _out_body(carry, inp):
                fut_out4, fut_ok = carry
                out4_t, done_t, cp_t = inp
                fut_out4 = jnp.where(done_t[:, None, None], out4_t, fut_out4)
                fut_ok = done_t | fut_ok
                oh = jax.nn.one_hot(cp_t, NP, dtype=F32)
                step_out = jnp.einsum('bp,bpk->bk', oh, fut_out4)
                return (fut_out4, fut_ok), (step_out, fut_ok)

            init_o = (jnp.zeros((B, NP, 3), F32), jnp.zeros((B,), bool))
            _, (out_t, out_ok) = jax.lax.scan(_out_body, init_o, (traj['out4'], traj['done'], traj['cp']), reverse=True)
            flat['out_tgt'] = out_t.reshape((Ntot, 3))
            flat['out_ok'] = out_ok.reshape((Ntot,)).astype(F32)
        w_f = (traj['lrn'] & keep_mask).reshape(Ntot).astype(F32)
        adv_f = adv.reshape(Ntot)
        if use_bucket:
            if use_bucket_floor:
                adv_f, nstats = bucket_normalize_safe(
                    adv_f, w_f, decision_bucket(flat['mask']), float(args.bucket_min_samples), sd_floor_global=True)
            else:
                adv_f, nstats = bucket_normalize(adv_f, w_f, decision_bucket(flat['mask']), float(args.bucket_min_samples))
        else:
            wsum = jnp.maximum(w_f.sum(), 1.0)
            mu = (w_f * adv_f).sum() / wsum
            sd = jnp.sqrt((w_f * jnp.square(adv_f - mu)).sum() / wsum)
            adv_f = (adv_f - mu) / (sd + 1e-8)
            nstats = {'adv_raw_std': sd}
        nstats['valid_step_frac'] = keep_mask.astype(F32).mean()
        ret_f = ret.reshape(Ntot)
        ekeys = jax.random.split(key, args.ppo_epochs)
        mkeys = jax.vmap(lambda k_: jax.random.split(jax.random.fold_in(k_, 1), n_mb))(ekeys)
        if use_compact:
            # per epoch: the same random permutation as the legacy path, stably partitioned so the w > 0 rows come
            # first (still in random order); minibatch m takes active rows [m*n/n_mb, (m+1)*n/n_mb) (update()).
            active = w_f > 0.0

            def _order(k_):
                pf = jax.random.permutation(k_, Ntot)
                return pf[jnp.argsort(~active[pf], stable=True)].astype(jnp.int32)

            orders = jax.vmap(_order)(ekeys)
            nstats['n_active'] = active.astype(jnp.int32).sum()
            return flat, adv_f, ret_f, w_f, orders, mkeys, nstats
        perms = jax.vmap(lambda k_: jax.random.permutation(k_, Ntot)[: n_mb * mbs].reshape(n_mb, mbs))(ekeys)
        return flat, adv_f, ret_f, w_f, perms, mkeys, nstats

    def _gather_mb(flat, adv_f, ret_f, w_f, idx):
        mb = {k: v[idx] for k, v in flat.items()}
        mb['adv'], mb['ret'], mb['w'] = adv_f[idx], ret_f[idx], w_f[idx]
        return mb

    def _gather_mb_compact(flat, adv_f, ret_f, w_f, order, start, count, cap):
        j = jnp.arange(cap, dtype=jnp.int32)
        idx = order[jnp.clip(start + j, 0, Ntot - 1)]
        mb = {k: v[idx] for k, v in flat.items()}
        mb['adv'], mb['ret'] = adv_f[idx], ret_f[idx]
        mb['w'] = jnp.where(j < count, w_f[idx], 0.0)
        return mb

    @functools.partial(jax.jit, donate_argnums=(0, 1, 2, 3))
    def _mb_step_jit(ap_, cp_, aos_, cos_, ls_, flat, adv_f, ret_f, w_f, idx, kmb, ent_c, call_ent_c, lr_scale):
        mb = _gather_mb(flat, adv_f, ret_f, w_f, idx)
        return _mb_step_core(ap_, cp_, aos_, cos_, ls_, mb, kmb, ent_c, call_ent_c, lr_scale)

    @functools.partial(jax.jit, donate_argnums=(0, 1, 2, 3), static_argnames=('cap',))
    def _mb_step_compact_jit(ap_, cp_, aos_, cos_, ls_, flat, adv_f, ret_f, w_f, order, start, count, kmb, ent_c,
                             call_ent_c, lr_scale, cap):
        """--compact-update minibatch: rows order[start : start + count] (all w > 0) padded to the STATIC capacity
        ``cap`` with w = 0 (start / count are traced -> no recompilation across active counts). Every loss term is a
        w-weighted mean normalised by the minibatch's own w-sum, so the padding contributes exactly nothing."""
        mb = _gather_mb_compact(flat, adv_f, ret_f, w_f, order, start, count, cap)
        return _mb_step_core(ap_, cp_, aos_, cos_, ls_, mb, kmb, ent_c, call_ent_c, lr_scale)

    # ---- --fused-update: one executable per epoch (lax.scan over the n_mb minibatches) ----
    # The scan body is exactly _mb_step_core on the same gathered minibatch, the same key mkeys[ep, m] and the same
    # (start, count) / perms[ep, m] in the same order, with (ap, cp, aos, cos, ls) as carry. Per-minibatch aux scalars
    # come back STACKED (n_mb,) so update() reduces them with the identical eager jnp.mean as the legacy loop.
    @functools.partial(jax.jit, donate_argnums=(0, 1, 2, 3))
    def _epoch_scan_jit(ap_, cp_, aos_, cos_, ls_, flat, adv_f, ret_f, w_f, perms_ep, mkeys_ep, ent_c, call_ent_c,
                        lr_scale):
        def body(c, xs):
            idx, kmb = xs
            mb = _gather_mb(flat, adv_f, ret_f, w_f, idx)
            *c_n, aux = _mb_step_core(*c, mb, kmb, ent_c, call_ent_c, lr_scale)
            return tuple(c_n), aux

        c, auxs = jax.lax.scan(body, (ap_, cp_, aos_, cos_, ls_), (perms_ep, mkeys_ep))
        return (*c, auxs)

    @functools.partial(jax.jit, donate_argnums=(0, 1, 2, 3), static_argnames=('cap',))
    def _epoch_compact_scan_jit(ap_, cp_, aos_, cos_, ls_, flat, adv_f, ret_f, w_f, order, starts, counts, mkeys_ep,
                                ent_c, call_ent_c, lr_scale, cap):
        """--fused-update + --compact-update: minibatch m = rows order[starts[m] : starts[m] + counts[m]] at capacity
        ``cap`` (as _mb_step_compact_jit); starts / counts are (n_mb,) int32 device arrays."""
        def body(c, xs):
            start, count, kmb = xs
            mb = _gather_mb_compact(flat, adv_f, ret_f, w_f, order, start, count, cap)
            *c_n, aux = _mb_step_core(*c, mb, kmb, ent_c, call_ent_c, lr_scale)
            return tuple(c_n), aux

        c, auxs = jax.lax.scan(body, (ap_, cp_, aos_, cos_, ls_), (starts, counts, mkeys_ep))
        return (*c, auxs)

    def _mb_step_core(ap_, cp_, aos_, cos_, ls_, mb, kmb, ent_c, call_ent_c, lr_scale):
        aux, ga, gc = _mb_grads(ap_, cp_, ls_['scale'], mb, kmb, ent_c, call_ent_c)
        finite = jnp.all(jnp.array([jnp.all(jnp.isfinite(g)) for g in jax.tree_util.tree_leaves((ga, gc))]))
        ua, aos_n = opt_a.update(ga, aos_, ap_)
        if use_adaptive_kl:
            ua = jax.tree_util.tree_map(lambda u: u * lr_scale, ua)
        ap_n = optax.apply_updates(ap_, ua)
        uc, cos_n = opt_c.update(gc, cos_, cp_)
        cp_n = optax.apply_updates(cp_, uc)
        sel = lambda n, o: jax.tree_util.tree_map(lambda x, y: jnp.where(finite, x, y), n, o)  # noqa: E731
        good = jnp.where(finite, ls_['good'] + 1, 0)
        grow = good >= args.loss_scale_window
        scale = jnp.where(finite, jnp.where(grow, ls_['scale'] * 2.0, ls_['scale']), ls_['scale'] * 0.5)
        ls_n = {'scale': jnp.clip(scale, 1.0, 2.0 ** 16), 'good': jnp.where(grow, 0, good)}
        aux['finite'] = finite.astype(F32)
        return sel(ap_n, ap_), sel(cp_n, cp_), sel(aos_n, aos_), sel(cos_n, cos_), ls_n, aux

    @jax.jit
    def _mb_grads_at(ap_, cp_, scale, flat, adv_f, ret_f, w_f, idx, valid, kmb, ent_c, call_ent_c):
        """(aux, actor grads, critic grads) of the minibatch rows ``idx`` with w zeroed where ``~valid`` (tests)."""
        mb = {k: v[idx] for k, v in flat.items()}
        mb['adv'], mb['ret'], mb['w'] = adv_f[idx], ret_f[idx], jnp.where(valid, w_f[idx], 0.0)
        return _mb_grads(ap_, cp_, scale, mb, kmb, ent_c, call_ent_c)

    def _mb_grads(ap_, cp_, loss_scale, mb, kmb, ent_c, call_ent_c):
        """-> (aux, ga, gc): loss-scaled value_and_grad of the PPO minibatch loss, gradients un-scaled."""
        if 'tok_p' in mb:  # --compact-river-tok: bit-exact unpack into the legacy traj storage dtypes (f16 / int8 / bool)
            tok_f, tok_t, tok_v = unpack_river_tokens(mb.pop('tok_p'))
            mb['tok'], mb['tid'], mb['tv'] = tok_f.astype(F16), tok_t.astype(jnp.int8), tok_v > 0.5
        if use_sym:  # tok_feat / tok_valid are 18x-invariant; only tile ids relabel
            sym = jax.random.randint(kmb, (mb['a'].shape[0],), 0, NUM_SYM18)
            mb['tf'], mb['a'], mb['mask'] = sym_v(mb['tf'], mb['a'], mb['mask'], sym)
            mb['sp'] = sym_priv_v(mb['sp'], sym)
            mb['tid'] = sym_tid_v(mb['tid'].astype(jnp.int32), sym)
            if use_oc:  # oracle tile channels relabel with the SAME group element (oc_gf is invariant)
                mb['oc_tf'] = sym_oc_v(mb['oc_tf'], sym)

        def loss_fn(params, scale):
            ap__, cp__ = params
            w = mb['w']
            wn = jnp.maximum(w.sum(), 1.0)
            wmean = lambda x: (w * x).sum() / wn  # noqa: E731
            moe_bal_loss = jnp.zeros((), F32)
            aux_out_v7 = None
            if 'moe_router' in ap__:
                from phase3_moe_modules import actor_trunk_v6_moe, moe_load_balance_loss
                lg, vpub, h, x, z_ten_v4, z_deal_v4, gate_w = actor_trunk_v6_moe(
                    ap__, _prep_learner_tf(mb['tf'].astype(F32)[..., :n_tc]), mb['gf'][..., :n_gd],
                    mb['tok'].astype(F32), mb['tid'].astype(jnp.int32), mb['tv'].astype(F32))
                if getattr(args, 'moe_bal_coef', 0.0) > 0.0:
                    moe_bal_loss = moe_load_balance_loss(gate_w)
            elif use_v7_actor:
                from phase4_v7_modules import actor_trunk_v7
                lg, vpub, h, x, z_ten_v4, z_deal_v4, aux_out_v7 = actor_trunk_v7(
                    ap__, _prep_learner_tf(mb['tf'].astype(F32)[..., :n_tc]), mb['gf'][..., :n_gd],
                    mb['tok'].astype(F32), mb['tid'].astype(jnp.int32), mb['tv'].astype(F32),
                    compute_dtype=v7_dtype)
            else:
                lg, vpub, h, x, z_ten_v4, z_deal_v4 = our_trunk_full(
                    ap__, (mb['tf'].astype(F32), mb['gf'], mb['tok'].astype(F32), mb['tid'].astype(jnp.int32), mb['tv'].astype(F32)))
            ml_mb = masked_logits(lg, mb['mask'])
            lpa = jax.nn.log_softmax(ml_mb, -1)
            nlp = jnp.take_along_axis(lpa, mb['a'][:, None], 1)[:, 0]
            probs_mb = jnp.where(mb['mask'], jnp.exp(lpa), 0.0)
            ent_per = -jnp.where(mb['mask'], probs_mb * lpa, 0.0).sum(-1)
            ent = wmean(ent_per)
            bkt = decision_bucket(mb['mask'])
            cw = w * (bkt == 1).astype(F32)
            call_ent = (cw * ent_per).sum() / jnp.maximum(cw.sum(), 1.0)
            dw = w * (bkt == 0).astype(F32)
            disc_sat_frac = (dw * (probs_mb.max(-1) > 0.99).astype(F32)).sum() / jnp.maximum(dw.sum(), 1.0)
            z_loss = jnp.zeros((), F32)
            if z_loss_coef > 0.0:
                lse = jax.scipy.special.logsumexp(ml_mb, axis=-1)
                z_loss = wmean(jnp.square(lse))
            lr_ = nlp - mb['logp']
            ratio = jnp.exp(lr_)
            pg = -wmean(jnp.minimum(ratio * mb['adv'], jnp.clip(ratio, 1 - args.clip_eps, 1 + args.clip_eps) * mb['adv']))
            vpub_loss = 0.5 * wmean(jnp.square(vpub - mb['ret']))
            sp = mb['sp'].astype(F32)
            oc_mb = (mb['oc_tf'].astype(F32), mb['oc_gf'].astype(F32)) if use_oc else (None, None)
            vpriv = eval_critic(cp__, jax.lax.stop_gradient(h), jax.lax.stop_gradient(x), sp, *oc_mb)
            vpriv_loss = 0.5 * wmean(jnp.square(vpriv - mb['ret']))
            total = (pg - ent_c * ent - call_ent_c * call_ent + args.vf_coef * vpriv_loss
                     + args.vpub_aux_coef * vpub_loss + float(getattr(args, 'moe_bal_coef', 0.0)) * moe_bal_loss
                     + z_loss_coef * z_loss)
            aux_def_loss = jnp.zeros((), F32)
            aux_hand_loss = jnp.zeros((), F32)
            aux_outcome_loss = jnp.zeros((), F32)
            if use_aux_def:  # s_priv used ONLY as a label
                if use_v4_actor or use_v7_actor:
                    z_ten, z_deal = z_ten_v4, z_deal_v4
                else:
                    z_ten, z_deal = aux_def_apply_v2(cp__['aux_def'], h, x)
                opp_can_win = sp[:, PC_OPP_CAN_WIN:PC_OPP_CAN_WIN + 3 * 34].reshape(-1, 3, 34) > 0.5
                bce = lambda z, y: optax.sigmoid_binary_cross_entropy(z, y).mean(-1)  # noqa: E731
                aux_def_loss = wmean(bce(z_ten, opp_can_win.any(-1).astype(F32))
                                     + bce(z_deal, opp_can_win.any(1).astype(F32)))
                total = total + args.aux_def_coef * aux_def_loss
            if use_aux_hand:
                ph = aux_hand_apply_v2(cp__['aux_hand'], x)
                aux_hand_loss = wmean(jnp.square(ph - sp[:, PC_OPP_HAND:PC_OPP_HAND + 3 * 34]).mean(-1))
                total = total + args.aux_hand_coef * aux_hand_loss
            if use_aux_outcome and aux_out_v7 is not None and 'out_tgt' in mb:
                wo = w * mb['out_ok']
                won = jnp.maximum(wo.sum(), 1.0)
                bce1 = lambda z, y: optax.sigmoid_binary_cross_entropy(z, y)  # noqa: E731
                per_o = (bce1(aux_out_v7[:, 0], mb['out_tgt'][:, 0])
                         + bce1(aux_out_v7[:, 1], mb['out_tgt'][:, 1])
                         + optax.huber_loss(aux_out_v7[:, 2], mb['out_tgt'][:, 2], delta=1.0))
                aux_outcome_loss = (wo * per_o).sum() / won
                total = total + aux_outcome_coef * aux_outcome_loss
            aux = {'pg': pg, 'ent': ent, 'call_ent': call_ent, 'disc_sat_frac': disc_sat_frac,
                   'z_loss': z_loss, 'vpub_loss': vpub_loss, 'vpriv_loss': vpriv_loss,
                   'aux_def_loss': aux_def_loss, 'aux_hand_loss': aux_hand_loss, 'aux_outcome_loss': aux_outcome_loss,
                   'approx_kl': wmean((ratio - 1.0) - lr_),
                   'clipfrac': wmean((jnp.abs(ratio - 1.0) > args.clip_eps).astype(F32))}
            return total * scale, aux

        (_, aux), (ga, gc) = jax.value_and_grad(loss_fn, has_aux=True)((ap_, cp_), loss_scale)
        inv = 1.0 / loss_scale
        ga = jax.tree_util.tree_map(lambda g: g * inv, ga)
        gc = jax.tree_util.tree_map(lambda g: g * inv, gc)
        return aux, ga, gc

    def update(ap, cp, aos, cos, ls, traj, v4_last, key, ent_c, call_ent_c, lr_scale=jnp.float32(1.0)):
        flat, adv_f, ret_f, w_f, perms, mkeys, nstats = _prep_update(traj, v4_last, key)
        if use_compact:
            if isinstance(ap, dict) and 'moe_router' in ap:
                raise ValueError('--compact-update does not support Soft-MoE actors (unweighted load-balance loss)')
            # exactly n_mb optimizer steps per epoch (== legacy step count / LR schedule); the n_active w > 0 rows are
            # split evenly over them (legacy: ~Binomial(mbs, active_frac) per minibatch), each used once per epoch.
            n_act = int(nstats['n_active'])  # one host sync per update (update() already syncs on approx_kl)
            cap = mbs_c if -(-n_act // n_mb) <= mbs_c else mbs
            bounds = [(m * n_act) // n_mb for m in range(n_mb + 1)]
            nstats['upd_active_frac'] = jnp.float32(n_act / Ntot)
            nstats['upd_mb_cap'] = jnp.float32(cap)
            if use_fused:  # the same (start, count) per minibatch as the legacy loop, as one small device transfer
                starts = jnp.asarray(np.asarray(bounds[:-1], np.int32))
                counts = jnp.asarray(np.diff(np.asarray(bounds, np.int64)).astype(np.int32))
        ep_auxs = []
        halted = False
        for ep in range(args.ppo_epochs):
            if use_fused:  # one executable per epoch; aux stacked (n_mb,) -> same eager mean as the legacy loop
                if use_compact:
                    ap, cp, aos, cos, ls, auxs = _epoch_compact_scan_jit(
                        ap, cp, aos, cos, ls, flat, adv_f, ret_f, w_f, perms[ep], starts, counts, mkeys[ep], ent_c,
                        call_ent_c, lr_scale, cap=cap)
                else:
                    ap, cp, aos, cos, ls, auxs = _epoch_scan_jit(
                        ap, cp, aos, cos, ls, flat, adv_f, ret_f, w_f, perms[ep], mkeys[ep], ent_c, call_ent_c,
                        lr_scale)
                ep_aux = {k: jnp.mean(v) for k, v in auxs.items()}
                ep_auxs.append(ep_aux)
                if args.target_kl > 0 and float(ep_aux['approx_kl']) > args.target_kl:
                    halted = True
                    break
                continue
            mb_auxs = []
            for m in range(n_mb):
                if use_compact:
                    ap, cp, aos, cos, ls, aux = _mb_step_compact_jit(
                        ap, cp, aos, cos, ls, flat, adv_f, ret_f, w_f, perms[ep], jnp.int32(bounds[m]),
                        jnp.int32(bounds[m + 1] - bounds[m]), mkeys[ep, m], ent_c, call_ent_c, lr_scale, cap=cap)
                else:
                    ap, cp, aos, cos, ls, aux = _mb_step_jit(
                        ap, cp, aos, cos, ls, flat, adv_f, ret_f, w_f, perms[ep, m], mkeys[ep, m],
                        ent_c, call_ent_c, lr_scale)
                mb_auxs.append(aux)
            ep_aux = {k: jnp.mean(jnp.stack([a[k] for a in mb_auxs])) for k in mb_auxs[0]}
            ep_auxs.append(ep_aux)
            if args.target_kl > 0 and float(ep_aux['approx_kl']) > args.target_kl:
                halted = True
                break
        stats = {k: jnp.mean(jnp.stack([a[k] for a in ep_auxs])) for k in ep_auxs[0]}
        stats['epochs_run'] = jnp.float32(len(ep_auxs))
        stats['kl_halted'] = jnp.float32(1.0 if halted else 0.0)
        stats.update(nstats)
        stats['loss_scale'] = ls['scale']
        return ap, cp, aos, cos, ls, stats

    def init_carry(k):
        k1, k2, k3 = jax.random.split(k, 3)
        keys = jax.random.split(k1, B)
        lseat = jax.random.randint(k2, (B,), 0, NP)
        if use_dup:
            keys = keys[dup_src_B]
            lseat = jnp.where(opp_env, dup_seat, lseat)
        st = init_single_ctx_v(
            keys, jnp.full((B, NP), 250, jnp.int32), jnp.zeros((B,), jnp.int32),
            jnp.zeros((B,), jnp.int32), jnp.zeros((B,), jnp.int32))
        return st, ctx_v(st), lseat, sample_anchor(k3)

    return {
        'collect': jax.jit(collect, donate_argnums=(8,)),
        'update': update,
        'side_run': jax.jit(side_run, donate_argnums=(1,)),
        'grp_train': jax.jit(grp_train),
        'grp_val_r2': jax.jit(grp_val_r2),
        'grp_ema': jax.jit(grp_ema_update),
        'init_side': jax.jit(init_side),
        'init_carry': jax.jit(init_carry),
        'sample_contexts': jax.jit(sample_contexts, static_argnums=(2,)),  # diagnostics / tests
        'make_pool': jax.jit(make_pool),
        'per_player_gae': per_player_gae,
        'values_all_seats': values_all_seats, 'oc_all_seats': oc_all_seats, 'eval_critic': eval_critic,
        'use_omniscient_critic': use_oc,
        'opt_a': opt_a, 'opt_c': opt_c, 'grp_opt': grp_opt, 'env': env_single,
        'B_opp': B_opp, 'B_self': B_self, 'use_anchor': use_anchor, 'use_dup': use_dup,
        'use_static_anchor_slice': use_static_anc, 'B_anc': B_anc, 'B_opp_non': B_opp_non,
        'v4_act_dtype': v4_act_dtype, 'codes_for_envs': _codes_for_envs, 'sample_anchor': jax.jit(sample_anchor),
        'ponchi_mask': _ponchi_mask_87, 'call_guard_masks': call_guard_masks, 'guard_mode': guard_mode,
        # perf-optimisation internals (test_perf_optimizations.py)
        'obs_cs_v': obs_cs_v, 'prep_update': _prep_update, 'mb_step': _mb_step_jit,
        'mb_step_compact': _mb_step_compact_jit, 'mb_grads_at': _mb_grads_at, 'mbs_c': mbs_c, 'n_mb': n_mb,
        # Phase B internals (test_phase_b_optimizations.py)
        'epoch_scan': _epoch_scan_jit, 'epoch_compact_scan': _epoch_compact_scan_jit,
        'use_fused_update': use_fused, 'use_compact_river_tok': use_tok_p,
    }


# ======================================================================================
# Duplicate evaluation (phase2c protocol + telemetry) with the obs bundle
# ======================================================================================
def build_eval(args):
    import mahjax
    from mahjax.common.action import Action
    from mahjax_ppo_v1 import encode_obs, forward_network, shanten_greedy_action
    from phase2_ab_trainer import NP, kyoku_changed, masked_logits
    from phase2c_arm_bplusplus import TELEMETRY_KEYS

    env_eval = mahjax.make('red_4p', round_mode='half', order_points=[0, 0, 0, 0])
    n_tc, n_gd = OBS_DIMS[args.obs_version]
    guard_mode = str(getattr(args, 'train_call_shanten_guard', 'off'))
    assert guard_mode in GUARD_MODES, guard_mode
    cs_table_v = jax.vmap(call_shanten_table, in_axes=(0, None))

    def our_mask(st, sc, cs=None):
        """OUR seat's legal mask under --train-call-shanten-guard (the evaluated policy = trained policy + guard);
        the reference opponents always play their raw legal mask. ``cs`` = precomputed batched call_shanten_table."""
        m = st.legal_action_mask
        if guard_mode == 'off':
            return m
        if guard_mode == 'advance_normal_or_yakuhai':
            return m & ~jax.vmap(call_guard_blocked, in_axes=(0, None, None))(st, sc, guard_mode)
        cur, after, legal = cs_table_v(st, sc) if cs is None else cs
        return m & ~guard_blocked_from_table(cur, after, legal, m, guard_mode)
    drop_greedy_ukeire = bool(getattr(args, 'drop_greedy_ukeire', False))
    v7_dtype = {'bf16': jnp.bfloat16, 'f16': jnp.float16, 'f32': jnp.float32}[
        str(getattr(args, 'v7_compute_dtype', 'bf16'))]
    _bundle_gd = getattr(args, 'bundle_glob_dim', None) or bundle_glob_dim(n_gd)
    obs_v = jax.vmap(functools.partial(obs_bundle, glob_dim=_bundle_gd), in_axes=(0, None))
    _obs_cs_v = jax.vmap(functools.partial(obs_bundle_with_cs, glob_dim=_bundle_gd), in_axes=(0, None))
    dedup_cs = not bool(getattr(args, 'disable_cs_dedup', False))

    def obs_cs_v(st, sc):
        if dedup_cs and guard_mode != 'off':
            return _obs_cs_v(st, sc)
        return obs_v(st, sc), None

    def our_apply(ap, o):
        tf_in = apply_drop_greedy_ukeire(o[0][..., :n_tc]) if drop_greedy_ukeire else o[0][..., :n_tc]
        if getattr(args, 'use_v7_actor', False):
            from phase4_v7_modules import actor_apply_v7
            return actor_apply_v7(ap, tf_in, o[1][..., :n_gd], o[2], o[3], o[4], compute_dtype=v7_dtype)
        if getattr(args, 'use_v4_actor', False):
            from phase3_v4_modules import actor_apply_v4
            return actor_apply_v4(ap, tf_in, o[1][..., :n_gd], o[2], o[3], o[4])
        return actor_apply_v2(ap, tf_in, o[1][..., :n_gd], o[2], o[3], o[4])

    def make(opp, opp_fn=None):
        def run(actor_p, opp_p, seed_keys, sc):
            S = seed_keys.shape[0]
            Bn = S * NP
            rep = jnp.repeat(jnp.arange(S), NP)
            seat = jnp.tile(jnp.arange(NP), S)
            skeys = seed_keys[rep]
            st0 = jax.vmap(env_eval.init)(jax.vmap(jax.random.fold_in)(skeys, jnp.zeros((Bn,), jnp.int32)))

            def cond(c):
                st, _, i, _, _ = c
                return (i < args.eval_max_steps) & (~jnp.all(st.terminated))

            def body(c):
                st, kc, i, cnt, flag = c
                mask = st.legal_action_mask
                o, cs_o = obs_cs_v(st, sc)
                lg, _, _ = our_apply(actor_p, o)
                ours = jnp.argmax(masked_logits(lg, our_mask(st, sc, cs_o)), -1)
                if opp == 'shanten':
                    theirs = jax.vmap(shanten_greedy_action)(jax.vmap(env_eval.observe)(st), mask)
                elif opp == 'v2':
                    t2, g2 = jax.vmap(encode_obs)(jax.vmap(env_eval.observe)(st))
                    l2, _ = forward_network(opp_p, t2, g2, mask)
                    theirs = jnp.argmax(l2, -1)
                else:
                    l1, _, _ = opp_fn(opp_p, o)
                    theirs = jnp.argmax(masked_logits(l1, mask), -1)
                cpl = st.current_player.astype(jnp.int32)
                is_me = cpl == seat
                a = jnp.where(is_me, ours, theirs).astype(jnp.int32)
                lp = st.round_state.last_player.astype(jnp.int32)
                ev = jnp.stack([
                    is_me & ((a == Action.TSUMO) | (a == Action.RON)),
                    (~is_me) & (a == Action.RON) & (lp == seat),
                    is_me & (a == Action.RIICHI),
                    is_me & (a >= Action.PON) & (a <= Action.CHI_R_RED),
                ], axis=-1) & (~st.terminated)[:, None]
                cnt = cnt + (ev & ~flag).astype(jnp.int32)
                flag = flag | ev
                keys = jax.vmap(jax.random.fold_in)(skeys, kc + 1)
                st_n = jax.vmap(env_eval.step)(st, a, keys)
                kch = kyoku_changed(st, st_n)
                flag = flag & ~kch[:, None]
                kc = kc + kch.astype(jnp.int32)
                return st_n, kc, i + 1, cnt, flag

            init = (st0, jnp.zeros((Bn,), jnp.int32), jnp.int32(0),
                    jnp.zeros((Bn, len(TELEMETRY_KEYS)), jnp.int32), jnp.zeros((Bn, len(TELEMETRY_KEYS)), bool))
            st, kc, n_steps, cnt, _ = jax.lax.while_loop(cond, body, init)
            return st.round_state.score, st.terminated, seat, n_steps, kc + 1, cnt

        return jax.jit(run)

    return make


# ======================================================================================
# Main
# ======================================================================================
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--train-seconds', type=float, default=600.0)
    ap.add_argument('--eval-seeds', type=int, default=32)
    ap.add_argument('--eval-every-sec', type=float, default=200.0)
    ap.add_argument('--eval-max-steps', type=int, default=3000)
    ap.add_argument('--eval-seed-base', type=int, default=90_000_000)
    ap.add_argument('--v2-params', type=str, default='/content/v2_ppgae_params.pkl')
    ap.add_argument('--arm-b-params', type=str, default='', help='Phase 2 Arm B actor pickle (head-to-head)')
    ap.add_argument('--arm-bplus-params', type=str, default='',
                    help='previous champion actor pickle (B+ / B++ v1.x / B++ v2; obs + arch auto-detected)')
    ap.add_argument('--anchor-params', type=str, default='',
                    help='frozen call-style anchor actor pickle (v1..v4 or attention, any size; auto-detected)')
    ap.add_argument('--anchor-frac', type=float, default=0.15,
                    help='probability that a PFSP-half env plays the anchor in its 3 opponent seats (per episode)')
    ap.add_argument('--out-dir', type=str, default='/content/out')
    ap.add_argument('--seed', type=int, default=20261203)
    ap.add_argument('--prng-impl', choices=['rbg', 'threefry2x32', 'unsafe_rbg'], default='rbg')
    ap.add_argument('--obs-version', choices=sorted(OBS_VERSIONS), default=DEFAULT_OBS_VERSION,
                    help='tile/glob prefix of the v4 obs fed to OUR actor (river tokens always on); '
                         'v4 = v3 + 8 open-yaku / dora glob dims; v6 = v5 + 8 call-shanten glob dims '
                         '(a v5 --resume-dir parent is zero-row upgraded, exact warm start)')
    ap.add_argument('--disable-sym18', action='store_true')
    ap.add_argument('--disable-pfsp', action='store_true')
    ap.add_argument('--disable-bucket-adv-norm', action='store_true')
    ap.add_argument('--bucket-min-samples', type=int, default=16)
    ap.add_argument('--pool-size', type=int, default=6)
    ap.add_argument('--snap-every', type=int, default=15)
    ap.add_argument('--pfsp-frac', type=float, default=0.5)
    ap.add_argument('--pfsp-temp', type=float, default=0.1)
    ap.add_argument('--pfsp-ema', type=float, default=0.2)
    ap.add_argument('--d-model', type=int, default=128)
    ap.add_argument('--n-blocks', type=int, default=6)
    ap.add_argument('--hidden', type=int, default=256)
    ap.add_argument('--attn-heads', type=int, default=ATTN_HEADS)
    ap.add_argument('--attn-dk', type=int, default=ATTN_DK)
    ap.add_argument('--num-envs', type=int, default=512)
    ap.add_argument('--rollout-len', type=int, default=64)
    ap.add_argument('--ppo-epochs', type=int, default=2)
    ap.add_argument('--minibatch-size', type=int, default=2048)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--lr-decay-steps', type=int, default=20000)
    ap.add_argument('--critic-lr', type=float, default=3e-4)
    ap.add_argument('--max-grad-norm', type=float, default=0.5)
    ap.add_argument('--ent-coef', type=float, default=0.01)
    ap.add_argument('--call-ent-coef', type=float, default=0.03,
                    help='Extra entropy bonus on call-bucket nodes to prevent call->0%% collapse')
    ap.add_argument('--vf-coef', type=float, default=0.5)
    ap.add_argument('--vpub-aux-coef', type=float, default=0.25)
    ap.add_argument('--clip-eps', type=float, default=0.2)
    ap.add_argument('--aux-def-coef', type=float, default=0.2)
    ap.add_argument('--aux-hand-coef', type=float, default=0.1)
    ap.add_argument('--target-kl', type=float, default=0.025)
    ap.add_argument('--gamma-single', type=float, default=1.0)
    ap.add_argument('--gae-lambda', type=float, default=0.95)
    ap.add_argument('--loss-scale-init', type=float, default=2.0 ** 12)
    ap.add_argument('--loss-scale-window', type=int, default=500)
    ap.add_argument('--reset-pool-mult', type=int, default=3)
    ap.add_argument('--side-envs', type=int, default=256)
    ap.add_argument('--side-steps', type=int, default=64)
    ap.add_argument('--grp-buffer-games', type=int, default=4096)
    ap.add_argument('--grp-warmup-games', type=int, default=256)
    ap.add_argument('--grp-steps', type=int, default=16)
    ap.add_argument('--grp-batch', type=int, default=2048)
    ap.add_argument('--grp-lr', type=float, default=1e-3)
    ap.add_argument('--grp-ema', type=float, default=0.99)
    ap.add_argument('--pass-init-bias', type=float, default=1.2, help='v1.2 value')
    ap.add_argument('--riichi-init-bias', type=float, default=0.8, help='v1.2 value')
    ap.add_argument('--log-every', type=int, default=5)
    # ---- Phase 3 continuation / variance reduction ----
    ap.add_argument('--resume-dir', type=str, default='',
                    help='dir with actor/critic/grp[/grp_target]_params_Bplusplus_v2.pkl to continue from (init biases '
                         'are NOT re-applied; optimizers restart with a fresh schedule, e.g. --lr 1.5e-4)')
    ap.add_argument('--save-every-sec', type=float, default=900.0,
                    help='periodically overwrite the 4 latest checkpoint pickles in --out-dir (0 = only at the end)')
    ap.add_argument('--late-game-frac', type=float, default=0.35,
                    help=f'prob. a reset context is drawn from stored contexts with round >= {LATE_ROUND} '
                         '(South-3 / All-Last / West); 0 = original uniform sampling')
    ap.add_argument('--duplicate-train', dest='duplicate_train', action='store_true', default=True,
                    help='4-seat-rotated paired-deal rollouts in the PFSP half (default ON; B_opp %% 4 == 0)')
    ap.add_argument('--disable-duplicate-train', dest='duplicate_train', action='store_false')
    # ---- Phase 3 v4 (P0 training hygiene + P1 structural upgrades, all opt-in) ----
    ap.add_argument('--use-v4-actor', action='store_true',
                    help='integrate public-only aux_def (tenpai+dealin) into actor_params with stop_grad residual gates')
    ap.add_argument('--use-tile-critic', action='store_true',
                    help='exact 18x-invariant tile-structured privileged critic aligning actor x with sp_tile')
    ap.add_argument('--use-omniscient-critic', action='store_true',
                    help='Omniscient ASYMMETRIC critic: the training-only critic (MLP or --use-tile-critic) also reads '
                         f'the v7_oracle extra channels ({ORACLE_CRITIC_TILE_CH} tile + {ORACLE_CRITIC_GLOB_DIM} glob: '
                         'opponent hands / waits, live-wall draw order, ura / kan dora) of the true state; the actor '
                         'stays 100%% public (no oracle marker). Not with --obs-version v7_oracle')
    ap.add_argument('--def-anchor-frac', type=float, default=0.0,
                    help='prob. a PFSP-half env plays the pure-JAX zero-base betaori defensive anchor')
    ap.add_argument('--self-def-frac', type=float, default=0.0,
                    help='prob. a PFSP-half env plays PFSP snapshot + aux_def risk decoding (Opus #4, zero-base)')
    ap.add_argument('--self-def-alpha', type=float, default=80.0,
                    help='risk penalty alpha for --self-def-frac self-derived defensive opponents')
    ap.add_argument('--bucket-sd-floor-global', action='store_true',
                    help='floor per-bucket advantage std by global std (prevents rare call/riichi noise amplification)')
    ap.add_argument('--ent-coef-end', type=float, default=-1.0,
                    help='linearly anneal ent_coef to this value by train_seconds (<0 = constant)')
    ap.add_argument('--call-ent-coef-end', type=float, default=-1.0,
                    help='linearly anneal call_ent_coef to this value by train_seconds (<0 = constant)')
    ap.add_argument('--adaptive-kl-target', type=float, default=0.0,
                    help='if >0, dynamically adjust actor LR to keep approx_kl near this target (e.g. 0.01)')
    # ---- Step 2: Training-Time CRN Branching Auxiliary Loss (opt-in, pure zero-base) ----
    ap.add_argument('--crn-every', type=int, default=0,
                    help='if >0, run CRN branching auxiliary update every N PPO iterations (0=OFF)')
    ap.add_argument('--crn-n', type=int, default=16, help='number of states per CRN branch type (Riichi, Call)')
    ap.add_argument('--crn-k', type=int, default=16, help='number of CRN unseen-wall rollouts per state')
    ap.add_argument('--crn-tau', type=float, default=0.05, help='temperature for sigmoid(A_crn / tau) soft BCE target')
    ap.add_argument('--crn-coef', type=float, default=0.5, help='weight for Riichi vs Dama CRN BCE loss')
    ap.add_argument('--crn-dama-mode', choices=('sustained', 'one_turn'), default='sustained',
                    help='dama branch forbids RIICHI for the rest of the round (sustained; all runs up to 2026-12-04; '
                         'biased, see crn_branch_module docstring) or only at the branching decision (one_turn)')
    ap.add_argument('--crn-call-coef', type=float, default=0.5, help='weight for Call vs Pass CRN BCE loss')
    # ---- Phase 3 v6: Situation-Routed Soft-MoE (Option 1, opt-in) ----
    ap.add_argument('--use-v6-moe', action='store_true',
                    help='enable 4-expert Situation-Routed Soft-MoE top blocks + policy heads (auto-upgrades v4/v5 ckpt)')
    ap.add_argument('--moe-bal-coef', type=float, default=0.02,
                    help='Switch-style load balancing loss weight for MoE router')
    # ---- Phase 3 v5.1 Foundation Fixes & Exploration (opt-in, backward-compatible defaults) ----
    ap.add_argument('--fix-boundary-ood', action='store_true',
                    help='eliminate off-turn OOD Critic bootstrap at rollout window end via per-seat GAE cut')
    ap.add_argument('--force-yaku-call-frac', type=float, default=0.0,
                    help='in B_self, prob of forcing a policy-sampled call on GC_CALL_CONFIRMS_YAKU nodes (GAE-cut)')
    ap.add_argument('--side-every', type=int, default=1,
                    help='run side_run + grp_train + grp_ema every N PPO iterations (1 = every iter)')
    ap.add_argument('--keep-periodic-ckpts', action='store_true',
                    help='save distinct ckpt_it<N>_<S>s subdirectories on periodic checkpoint saves')
    ap.add_argument('--profile-sections', action='store_true',
                    help='record exact per-section wall times (side/collect/update) via block_until_ready')
    ap.add_argument('--self-sel-riichi-frac', type=float, default=0.0,
                    help='prob. a PFSP-half env plays snapshot + dama on bad-wait yaku tenpai (zero-base)')
    ap.add_argument('--self-yaku-call-frac', type=float, default=0.0,
                    help='prob. a PFSP-half env plays snapshot + yaku-confirmed call boost (zero-base)')
    ap.add_argument('--self-yaku-call-boost', type=float, default=2.0,
                    help='logit boost added to legal calls on GC_CALL_CONFIRMS_YAKU for --self-yaku-call-frac')
    ap.add_argument('--self-yaku-call-min-dora', type=float, default=0.0,
                    help='min post-call dora+red count required for --self-yaku-call-frac boost (0 = any yaku call)')
    ap.add_argument('--train-call-shanten-guard', choices=GUARD_MODES, default='off',
                    help='remove non-advancing chi / pon / open kan (call_shanten.call_guard_blocked) from the legal '
                         'mask of EVERY seat in collect / side_run and of our seat in the periodic evaluation; the '
                         'guarded mask is stored in traj, so PPO logp / entropy use the same action set. off = legacy')
    ap.add_argument('--adaptive-kl-max-lr', type=float, default=6e-4,
                    help='upper bound on cur_lr when --adaptive-kl-target > 0 (default 6e-4; set e.g. 2e-4 on resume)')
    # ---- Phase 4 (HakuZero-v7): Tile-Transformer + v7 features + saturation / outcome aux ----
    ap.add_argument('--use-v7-actor', action='store_true',
                    help='use 18x-equivariant Suit-Conv + 35x35 Relational Tile-Transformer actor (phase4_v7_modules)')
    ap.add_argument('--v7-n-blocks', type=int, default=5)
    ap.add_argument('--v7-ffn-dim', type=int, default=288)
    ap.add_argument('--v7-compute-dtype', choices=('bf16', 'f16', 'f32'), default='bf16')
    ap.add_argument('--drop-greedy-ukeire', action='store_true',
                    help='zero TC_UKEIRE (40) & TC_MAX_UKEIRE_MIN_SHANTEN (41) in training/eval bundle')
    ap.add_argument('--z-loss-coef', type=float, default=0.0,
                    help='logit z-loss coefficient on legal logsumexp^2 to prevent softmax saturation')
    ap.add_argument('--aux-outcome-coef', type=float, default=0.0,
                    help='dense kyoku-outcome aux weight (win/dealin BCE + score/8000 Huber) from public h in v7')
    # ---- compute-efficiency optimisations (2026-12-07; test_perf_optimizations.py) ----
    ap.add_argument('--compact-update', action='store_true',
                    help='PPO update: gather only w > 0 rows (learner decisions kept by GAE) into minibatches of static '
                         'capacity ceil8(minibatch_size * --compact-mb-frac) (fallback: minibatch_size when they do not '
                         'fit); same n_mb optimizer steps / epoch, every active row once per epoch. Off = legacy')
    ap.add_argument('--compact-mb-frac', type=float, default=0.75,
                    help='--compact-update static minibatch capacity as a fraction of --minibatch-size (0 < f <= 1)')
    ap.add_argument('--no-skip-forced', action='store_true',
                    help='collect / side_run: env.step once per scan step instead of step_skip_forced (vmap(while_loop)); '
                         'forced one-legal-action nodes become ordinary steps that are GAE pass-through (w = 0) and are '
                         'excluded from learner decision counts / telemetry. Changes how many decisions a '
                         '--rollout-len window holds (D-24 confound). Off = legacy')
    # ---- Phase B systems optimisations (2026-12-13; test_phase_b_optimizations.py) ----
    ap.add_argument('--fused-update', action='store_true',
                    help='PPO update: one jitted jax.lax.scan over all n_mb minibatches per epoch (params / optimizer '
                         'states donated) instead of n_mb separate dispatches; same minibatch order / keys / '
                         'optimizer steps, one host sync per epoch (--target-kl check). Works with and without '
                         '--compact-update. Off = legacy per-minibatch loop')
    ap.add_argument('--compact-river-tok', action='store_true',
                    help='collect stores the river tokens as a lossless (96, 3) uint8 packing (traj["tok_p"], '
                         'fast_mahjax.pack_river_token_feats) instead of (96, 31) f16 feat + int8 tile id + bool valid '
                         '(6144 -> 288 B / row); the PPO minibatch unpacks it (bit-exact) right before the actor trunk. '
                         'Off = legacy')
    ap.add_argument('--disable-cs-dedup', action='store_true',
                    help='recompute call_shanten_table for the guard / non-advancing-call telemetry instead of reusing '
                         'the v6 / v7 / v7_oracle observation\'s table (outputs are bit-identical either way)')
    ap.add_argument('--warm-start-v6-to-v7', action='store_true', default=False,
                    help='EXPLICIT opt-in: resume a v4 actor (v6net) trained on obs v6 (42 tile ch / 68 glob dims) under '
                         '--obs-version v7 (63 / 76) by zero-extending ONLY its input projections (stem per k=3 tap, '
                         'river_attn.q, glob_in, glob_mlp; phase3_v4_modules.upgrade_v4_actor_v6_to_v7): step-0 outputs '
                         'equal the parent\'s. Requires --resume-dir, --obs-version v7 and --use-v4-actor. Without it a '
                         'v6 parent under obs v7 fails fast')
    ap.add_argument('--v4-act-dtype', choices=('f32', 'bf16', 'f16'), default='f32',
                    help='Level-2 opt-in (--use-v4-actor only): activation dtype of the v4 actor river attention + stem '
                         '+ ResNet residual stream during collect / update (LayerNorm stats, h, heads, logits, V_pub and '
                         'the PPO loss stay f32; no parameter changes). f32 = legacy, bit-identical. Eval / export '
                         'always run the legacy f32 forward')
    ap.add_argument('--static-anchor-slice', action='store_true', default=False,
                    help='Level-2 opt-in: statically reserve the last B_anc = round(B_opp * anchor_frac) envs of the '
                         'PFSP half (a multiple of 4 under --duplicate-train) for the call-style anchor and draw the other '
                         'opponent codes on the remaining envs with probabilities / (1 - anchor_frac), so the snapshot '
                         'trunk and the anchor each run only on their own slice. Needs --anchor-params')
    ap.add_argument('--max-iters', type=int, default=0,
                    help='stop the PPO loop after this many iterations even if --train-seconds is not used up '
                         '(0 = no limit; smoke tests)')
    args = ap.parse_args(argv)
    if args.max_iters < 0:
        raise ValueError(f'--max-iters must be >= 0 (got {args.max_iters})')
    if args.v4_act_dtype != 'f32' and (not args.use_v4_actor or args.use_v7_actor or args.use_v6_moe):
        raise ValueError('--v4-act-dtype bf16/f16 requires --use-v4-actor and is incompatible with --use-v7-actor / '
                         '--use-v6-moe')
    if args.static_anchor_slice and not (0.0 < args.anchor_frac <= 1.0):
        raise ValueError(f'--static-anchor-slice requires 0 < --anchor-frac <= 1 (got {args.anchor_frac})')
    if args.warm_start_v6_to_v7:
        if not args.resume_dir:
            raise ValueError('--warm-start-v6-to-v7 requires --resume-dir (the v6 parent checkpoint directory)')
        if args.obs_version != 'v7':
            raise ValueError(f'--warm-start-v6-to-v7 requires --obs-version v7 (got {args.obs_version})')
        if not args.use_v4_actor or args.use_v7_actor or args.use_v6_moe:
            raise ValueError('--warm-start-v6-to-v7 requires --use-v4-actor and is incompatible with --use-v7-actor / '
                             '--use-v6-moe')
    if not (0.0 < args.compact_mb_frac <= 1.0):
        raise ValueError(f'--compact-mb-frac must be in (0, 1] (got {args.compact_mb_frac})')
    if args.compact_update and args.use_v6_moe:
        raise ValueError('--compact-update is not supported with --use-v6-moe (the MoE load-balance loss is an '
                         'unweighted mean over ALL minibatch rows, so padding / dropped w = 0 rows would change it)')
    if args.crn_every > 0 and (args.use_v7_actor or args.drop_greedy_ukeire):
        raise ValueError('--crn-every > 0 is not compatible with --use-v7-actor or --drop-greedy-ukeire')
    if args.drop_greedy_ukeire and args.obs_version in ('v1', 'v2'):
        raise ValueError(f'--drop-greedy-ukeire requires obs_version >= v3 (got {args.obs_version})')
    if args.obs_version == ORACLE_OBS_VERSION:
        if not (args.use_v7_actor or args.use_v4_actor):
            raise ValueError(f'--obs-version {ORACLE_OBS_VERSION} (OMNISCIENT cheat experiment) requires --use-v7-actor or '
                             f'--use-v4-actor')
        if args.crn_every > 0:
            raise ValueError(f'--crn-every > 0 is not supported with --obs-version {ORACLE_OBS_VERSION}')
    if args.use_omniscient_critic and args.obs_version == ORACLE_OBS_VERSION:
        raise ValueError(f'--use-omniscient-critic is for fair (public-actor) runs; with --obs-version '
                         f'{ORACLE_OBS_VERSION} the actor itself already sees every oracle channel')
    if args.use_v7_actor:
        assert args.d_model == args.attn_heads * args.attn_dk, (
            f'--use-v7-actor requires --d-model ({args.d_model}) == --attn-heads * --attn-dk '
            f'({args.attn_heads}*{args.attn_dk}={args.attn_heads * args.attn_dk}); e.g. pass --d-model 192 --attn-heads 6 --attn-dk 32')
    assert 0.0 <= args.late_game_frac <= 1.0 and args.save_every_sec >= 0.0
    assert (args.num_envs * args.rollout_len) % args.minibatch_size == 0
    assert 0.0 <= args.pfsp_frac < 1.0 and args.pool_size >= 1 and args.snap_every >= 1
    assert args.side_every >= 1 and 0.0 <= args.force_yaku_call_frac <= 1.0
    tot_anc = (args.anchor_frac + args.def_anchor_frac + args.self_def_frac
               + args.self_sel_riichi_frac + args.self_yaku_call_frac)
    assert 0.0 <= args.grp_ema < 1.0 and 0.0 <= tot_anc <= 1.0
    args.anchor_fn = None  # set by main() once the anchor checkpoint is loaded
    return args


def load_actor_checkpoint(path, label, allow_oracle: bool = False):
    """-> (params, policy_fn, description) or (None, None, None). Oracle checkpoints raise unless ``allow_oracle``."""
    from phase2b_arm_bplus import _load_pickle_tree
    if not path:
        return None, None, None
    if not Path(path).exists():
        print(f'{TAG} WARNING: {label} params {path} not found -> skipped', flush=True)
        return None, None, None
    p = _load_pickle_tree(path)
    fn, desc = policy_fn_for(p, allow_oracle=allow_oracle)
    print(f'{TAG} {label} params loaded ({desc})', flush=True)
    return p, fn, desc


def upgrade_actor_glob_dim(raw_actor, target_n_gd: int):
    """Zero-row-extend ``glob_in.w`` / ``glob_mlp.w`` of an actor from its glob dim to ``target_n_gd`` (e.g. v5 60 -> v6 68).

    These two dense layers are the ONLY consumers of glob_feat in actor v2 / v4 (``aux_def``, defensive gates, heads
    read the trunk), and every obs version's glob is a prefix of the next, so the appended inputs meet exactly-zero
    weights: logits, V_pub, h, z_ten, z_deal equal the parent's at step 0 (verified bit-exact in check_call_shanten.py).
    Critic / GRP shapes do not depend on glob_dim. v6 Soft-MoE actors are refused: their router LayerNorm spans
    [glob | pooled], so extra inputs would change its statistics."""
    n_old = int(np.shape(raw_actor['glob_in']['w'])[0])
    if n_old == target_n_gd:
        return raw_actor
    if n_old > target_n_gd:
        raise ValueError(f'actor glob dim {n_old} > target {target_n_gd}: cannot shrink')
    if 'moe_router' in raw_actor:
        raise ValueError('glob-dim upgrade of a v6 Soft-MoE actor is not zero-loss (router LayerNorm over glob dims)')
    out = dict(raw_actor)
    for k in ('glob_in', 'glob_mlp'):
        w = np.asarray(raw_actor[k]['w'])
        assert w.shape[0] == n_old, (k, w.shape, n_old)
        out[k] = {**raw_actor[k], 'w': np.concatenate([w, np.zeros((target_n_gd - n_old, w.shape[1]), w.dtype)])}
    return out


def prepare_resume_actor_obs(raw_actor, ref_actor, obs_version: str, warm_start_v6_to_v7: bool, label='actor'):
    """Reconcile the parent actor's observation width with the run's ``obs_version`` BEFORE match_resume_tree.

    -> (raw_actor', warm_started: bool).
      * ``warm_start_v6_to_v7``: the parent must be a v4 actor on obs v6 and the run a v4 actor on obs v7; its input
        projections are zero-extended (phase3_v4_modules.upgrade_v4_actor_v6_to_v7, exact step-0 forward).
      * otherwise a parent whose TILE channel count differs from ``obs_version``'s fails fast (ValueError) -- it is
        never padded silently. A glob-only difference (e.g. v5 60 -> v6 68, same tile channels) is left to the
        pre-existing ``upgrade_actor_glob_dim`` path in main()."""
    n_tc, _ = OBS_DIMS[obs_version]
    if warm_start_v6_to_v7:
        from phase3_v4_modules import upgrade_v4_actor_v6_to_v7
        return upgrade_v4_actor_v6_to_v7(raw_actor, ref_actor), True
    if is_attn_params(raw_actor):
        p_tc, p_gd = attn_obs_dims_of(raw_actor)
        if p_tc != n_tc:
            hint = (' -- to resume a v6 v4-actor under obs v7 pass --warm-start-v6-to-v7 (explicit zero-extension)'
                    if (OBS_BY_DIMS.get((p_tc, p_gd)), obs_version) == ('v6', 'v7') else '')
            raise ValueError(f'{label}: parent obs dims ({p_tc} tile ch, {p_gd} glob) '
                             f'[{OBS_BY_DIMS.get((p_tc, p_gd), "?")}] do not match --obs-version {obs_version} '
                             f'({n_tc} tile ch){hint}')
    return raw_actor, False


def match_resume_tree(raw, ref, label):
    """Match a param tree EXACTLY (structure + shapes) to the freshly initialised `ref`, casting every leaf to the
    reference dtype."""
    ref_def, got_def = jax.tree_util.tree_structure(ref), jax.tree_util.tree_structure(raw)
    assert ref_def == got_def, f'{label}: tree structure mismatch\n  expected {ref_def}\n  got      {got_def}'
    ref_l, got_l = jax.tree_util.tree_leaves(ref), jax.tree_util.tree_leaves(raw)
    for i, (r, g) in enumerate(zip(ref_l, got_l)):
        assert tuple(np.shape(g)) == tuple(r.shape), f'{label}: leaf {i} shape {np.shape(g)} != expected {r.shape}'
    leaves = [jnp.asarray(np.asarray(g), dtype=r.dtype) for r, g in zip(ref_l, got_l)]
    return jax.tree_util.tree_unflatten(ref_def, leaves)


def load_resume_tree(path, ref, label):
    """Load a pickled param tree and match it EXACTLY to `ref` (see match_resume_tree)."""
    with open(path, 'rb') as f:
        raw = pickle.load(f)
    return match_resume_tree(raw, ref, label)


def upgrade_critic_for_oc(raw_critic, ref_critic):
    """Warm-start a parent critic WITHOUT oracle critic inputs into an --use-omniscient-critic tree ``ref_critic``.

    Zero rows are appended to the input weights the oracle inputs meet (all of them are appended LAST in their
    concatenation): MLP ``priv1.w`` (+2*23+26 rows: exact, step-0 values identical to the parent), tile critic
    ``t1.w`` (+23 rows: exact) and ``fc1.w`` (+26 rows) with ``ln_c`` extended by gain 1 / bias 0 (NOT exact: ln_c
    normalises over the widened vector, so its statistics move). Returns (tree, upgraded: bool); a tree that already
    matches (or is unrelated) is returned unchanged and is then checked by match_resume_tree."""
    if not (isinstance(raw_critic, dict) and isinstance(ref_critic, dict)):
        return raw_critic, False

    def rows(t, k):
        return int(np.shape(t[k]['w'])[0]) if (k in t and isinstance(t[k], dict) and 'w' in t[k]) else None

    def pad_rows(w, n):
        w = np.asarray(w)
        return np.concatenate([w, np.zeros((n, w.shape[1]), w.dtype)])

    out = dict(raw_critic)
    n_mlp = 2 * ORACLE_CRITIC_TILE_CH + ORACLE_CRITIC_GLOB_DIM
    if 'priv1' in ref_critic and rows(ref_critic, 'priv1') is not None and rows(raw_critic, 'priv1') is not None:
        if rows(ref_critic, 'priv1') - rows(raw_critic, 'priv1') != n_mlp:
            return raw_critic, False
        out['priv1'] = {**raw_critic['priv1'], 'w': pad_rows(raw_critic['priv1']['w'], n_mlp)}
        return out, True
    if 't1' in ref_critic and all(rows(t, k) is not None for t in (ref_critic, raw_critic) for k in ('t1', 'fc1')):
        if (rows(ref_critic, 't1') - rows(raw_critic, 't1'), rows(ref_critic, 'fc1') - rows(raw_critic, 'fc1')) != (
                ORACLE_CRITIC_TILE_CH, ORACLE_CRITIC_GLOB_DIM):
            return raw_critic, False
        out['t1'] = {**raw_critic['t1'], 'w': pad_rows(raw_critic['t1']['w'], ORACLE_CRITIC_TILE_CH)}
        out['fc1'] = {**raw_critic['fc1'], 'w': pad_rows(raw_critic['fc1']['w'], ORACLE_CRITIC_GLOB_DIM)}
        g, b = np.asarray(raw_critic['ln_c']['g']), np.asarray(raw_critic['ln_c']['b'])
        out['ln_c'] = {**raw_critic['ln_c'],
                       'g': np.concatenate([g, np.ones((ORACLE_CRITIC_GLOB_DIM,), g.dtype)]),
                       'b': np.concatenate([b, np.zeros((ORACLE_CRITIC_GLOB_DIM,), b.dtype)])}
        return out, True
    return raw_critic, False


def save_checkpoint(out_dir, actor_p, critic_p, grp_p, grp_t, subdir: str = ''):
    """Atomically (tmp + rename) write the 4 checkpoint pickles (plus optional distinct subdir)."""
    import os
    from phase2_ab_trainer import _np_tree
    targets = [out_dir]
    if subdir:
        sd = out_dir / subdir
        sd.mkdir(parents=True, exist_ok=True)
        targets.append(sd)
    np_trees = [_np_tree(tree) for tree in (actor_p, critic_p, grp_p, grp_t)]
    for tgt in targets:
        for name, npt in zip(CKPT_FILES, np_trees):
            tmp = tgt / (name + '.tmp')
            with tmp.open('wb') as f:
                pickle.dump(npt, f)
            os.replace(tmp, tgt / name)


def main():
    import mahjax
    from phase2_ab_trainer import _copy_tree, _f, _np_tree, init_critic, init_grp, summarize_duplicate
    from phase2b_arm_bplus import SnapshotPool, _load_pickle_tree
    from phase2c_arm_bplusplus import BUCKET_NAMES, TELEMETRY_KEYS, summarize_telemetry

    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Captured before training: the code / parent checkpoint actually used, even if files change mid-run.
    provenance = {'git': git_provenance(_HERE), 'script_sha256': sha256_file(__file__),
                  'risk_decode_sha256': sha256_file(_HERE / 'risk_decode.py'),
                  'module_sha256s': module_sha256s(_HERE),
                  'mahjax': mahjax_provenance('red_4p', ['half', 'single']),
                  'lineage': lineage_provenance(args.resume_dir, 0.0)}
    print(f'{TAG} devices={jax.devices()} jax={jax.__version__} mahjax={getattr(mahjax, "__version__", "?")}', flush=True)

    n_tc, n_gd = OBS_DIMS[args.obs_version]
    is_oracle_run = args.obs_version == ORACLE_OBS_VERSION
    if is_oracle_run:
        print(f'{TAG} !!! OMNISCIENT ORACLE CHEAT RUN (--obs-version {ORACLE_OBS_VERSION}): the actor sees opponents\' '
              f'hands, waits, the live-wall draw order and ura/kan dora. Checkpoints are tagged {ORACLE_MARKER_KEY!r} '
              f'and are refused by eval_vs_mortal_libriichi / riichilab_bot / eval_ladder_mahjax. !!!', flush=True)
    if args.use_omniscient_critic:
        print(f'{TAG} OMNISCIENT ASYMMETRIC CRITIC enabled (training-only critic sees v7_oracle extra '
              f'{ORACLE_CRITIC_TILE_CH} tile + {ORACLE_CRITIC_GLOB_DIM} glob ch; actor remains 100% public)', flush=True)
    sc = load_shanten_cache_flat()  # the v4 bundle is always computed (other versions are its prefixes)
    armb_p, armb_fn, armb_desc = load_actor_checkpoint(args.arm_b_params, 'Arm B', allow_oracle=is_oracle_run)
    champ_p, champ_fn, champ_desc = load_actor_checkpoint(args.arm_bplus_params, 'previous champion',
                                                          allow_oracle=is_oracle_run)
    anc_p, anc_fn, anc_desc = load_actor_checkpoint(args.anchor_params, 'anchor', allow_oracle=is_oracle_run)
    args.anchor_fn = anc_fn
    args.bundle_glob_dim = bundle_glob_dim(n_gd, *(actor_glob_dim(p) for p in (armb_p, champ_p, anc_p) if p is not None))
    print(f'{TAG} args={json.dumps({k: v for k, v in vars(args).items() if k != "anchor_fn"})}', flush=True)

    fns = build(args)
    make_eval = build_eval(args)
    slice_desc = (f', static slice B_anc={fns["B_anc"]}/{fns["B_opp"]}' if fns['use_static_anchor_slice'] else '')
    print(f'{TAG} rollout split: {fns["B_self"]} latest-vs-latest + {fns["B_opp"]} learner-vs-snapshot envs; '
          f'anchor={"ON" if fns["use_anchor"] else "OFF"} ({anc_desc}, frac={args.anchor_frac}{slice_desc}); '
          f'duplicate_train={"ON (" + str(fns["B_opp"] // 4) + " paired 4-seat groups)" if fns["use_dup"] else "OFF"} '
          f'late_game_frac={args.late_game_frac} save_every_sec={args.save_every_sec}', flush=True)
    anc_arg = anc_p if fns['use_anchor'] else jnp.zeros((), F32)

    from phase3_v4_modules import init_actor_v4, init_tile_critic
    from phase4_v7_modules import (
        has_v7_stability_keys, infer_arch_v7, init_actor_v7, is_v7_actor_params, set_init_bias_v7, strip_v7_stability_keys)
    env_key = jax.random.PRNGKey(args.seed)
    pol_key = jax.random.key(args.seed + 1, impl=args.prng_impl)
    env_key, k_a, k_c, k_g, k_side, k_car = jax.random.split(env_key, 6)
    if args.use_v7_actor:
        actor_p = init_actor_v7(
            k_a, n_tc, n_gd, args.d_model, args.v7_n_blocks, args.v7_ffn_dim,
            args.hidden, args.attn_heads, args.attn_dk)
    elif args.use_v4_actor:
        actor_p = init_actor_v4(k_a, n_tc, n_gd, args.d_model, args.n_blocks, args.hidden, args.attn_heads, args.attn_dk)
    else:
        actor_p = init_actor_v2(k_a, n_tc, n_gd, args.d_model, args.n_blocks, args.hidden, args.attn_heads, args.attn_dk)
    if args.drop_greedy_ukeire:
        actor_p['drop_greedy_ukeire_marker'] = jnp.zeros((0,), F32)
    if is_oracle_run:
        actor_p[ORACLE_MARKER_KEY] = jnp.zeros((0,), F32)
    oc_dims = ({'oc_tile_ch': ORACLE_CRITIC_TILE_CH, 'oc_glob_dim': ORACLE_CRITIC_GLOB_DIM}
               if args.use_omniscient_critic else {})
    if args.use_tile_critic:
        critic_p = init_tile_critic(k_c, args.hidden, args.d_model, **oc_dims)
    else:
        critic_p = init_critic(k_c, args.hidden, **oc_dims)
    if args.aux_def_coef > 0.0 and not (args.use_v4_actor or args.use_v7_actor):
        critic_p['aux_def'] = init_aux_def_v2(jax.random.fold_in(k_c, 1), args.hidden, args.d_model)
    if args.aux_hand_coef > 0.0:
        critic_p['aux_hand'] = init_aux_hand_v2(jax.random.fold_in(k_c, 2), args.d_model)
    grp_p = init_grp(k_g)
    grp_t_resume = None
    resume_info = None
    if args.resume_dir:
        rd = Path(args.resume_dir)
        raw_actor = _load_pickle_tree(rd / CKPT_FILES[0])
        parent_is_oracle = is_oracle_actor_params(raw_actor)
        if parent_is_oracle and not is_oracle_run:
            raise ValueError(f'--resume-dir {rd} holds an OMNISCIENT {ORACLE_OBS_VERSION} checkpoint; it can only be resumed '
                             f'with --obs-version {ORACLE_OBS_VERSION} (got {args.obs_version})')
        if is_oracle_run and not parent_is_oracle:
            raise ValueError(f'--resume-dir {rd} holds a fair (non-oracle) checkpoint; --obs-version {ORACLE_OBS_VERSION} '
                             f'runs must start fresh or resume an oracle checkpoint')
        if is_oracle_run and ORACLE_MARKER_KEY not in raw_actor:
            raise ValueError(f'--resume-dir {rd}: oracle-width actor without {ORACLE_MARKER_KEY!r} (tampered checkpoint)')
        has_drop_ckpt = isinstance(raw_actor, dict) and ('drop_greedy_ukeire_marker' in raw_actor)
        if has_drop_ckpt and not args.drop_greedy_ukeire:
            raise ValueError(f'--resume-dir {rd} was trained with --drop-greedy-ukeire; pass --drop-greedy-ukeire to resume')
        if args.drop_greedy_ukeire and not has_drop_ckpt:
            raw_actor = dict(raw_actor)
            raw_actor['drop_greedy_ukeire_marker'] = jnp.zeros((0,), F32)
        parent_dims = attn_obs_dims_of(raw_actor) if is_attn_params(raw_actor) else None
        raw_actor, warm_v6_v7 = prepare_resume_actor_obs(raw_actor, actor_p, args.obs_version, args.warm_start_v6_to_v7)
        if warm_v6_v7:
            raw_actor = match_resume_tree(raw_actor, actor_p, 'actor (v6->v7 warm start)')  # exact structure + shapes
            print(f'{TAG} WARM-START v6->v7: parent v4 actor obs {parent_dims} -> {(n_tc, n_gd)} by zero-extension of '
                  f'stem.w (21 zero rows inside each of the 3 k=3 taps), river_attn.q.w, glob_in.w, glob_mlp.w; every '
                  f'other leaf copied unchanged (step-0 outputs equal the parent on the v6 prefix)', flush=True)
        n_gd_parent = int(np.shape(raw_actor['glob_in']['w'])[0])
        if n_gd_parent != n_gd:
            raw_actor = upgrade_actor_glob_dim(raw_actor, n_gd)
            print(f'{TAG} UPGRADED parent actor glob dim {n_gd_parent} -> {n_gd} (zero rows in glob_in / glob_mlp: '
                  f'step-0 outputs identical to the parent)', flush=True)
        if args.use_v6_moe:
            from phase3_moe_modules import is_v6_moe_params, upgrade_v4_to_v6_moe
            if is_v6_moe_params(raw_actor):
                actor_p = raw_actor
                print(f'{TAG} RESUMED existing v6-MoE actor from {rd}', flush=True)
            else:
                v4_loaded = match_resume_tree(raw_actor, actor_p, 'actor')
                actor_p = upgrade_v4_to_v6_moe(
                    v4_loaded, jax.random.fold_in(k_a, 99), n_experts=4, n_expert_blocks=2, perturb_std=1e-3)
                print(f'{TAG} UPGRADED v4/v5 actor from {rd} -> v6 Soft-MoE (4 experts, zero-loss warm-start)', flush=True)
        else:
            if is_v7_actor_params(actor_p) and is_v7_actor_params(raw_actor) and not has_v7_stability_keys(raw_actor):
                # Legacy (pre stem-LN / LayerScale / QK-Norm) v7 parent: resume it in its own layout (exact legacy forward)
                actor_p = strip_v7_stability_keys(actor_p)
                print(f'{TAG} RESUMING legacy v7 actor layout (no ln_stem / LayerScale / QK-Norm keys)', flush=True)
            actor_p = match_resume_tree(raw_actor, actor_p, 'actor')  # NO init-bias override on resume
        with open(rd / CKPT_FILES[1], 'rb') as f:
            raw_critic = pickle.load(f)
        if args.use_omniscient_critic:
            raw_critic, oc_up = upgrade_critic_for_oc(raw_critic, critic_p)
            if oc_up:
                print(f'{TAG} UPGRADED parent critic -> omniscient critic inputs (zero rows for the oracle channels; '
                      f'{"tile critic: ln_c widened, not bit-exact" if args.use_tile_critic else "exact"})', flush=True)
        else:
            _, would_shrink = upgrade_critic_for_oc(critic_p, raw_critic)
            if would_shrink:
                raise ValueError(f'--resume-dir {rd} holds an omniscient-critic critic; pass --use-omniscient-critic '
                                 f'to resume it (or start a fresh critic)')
        critic_p = match_resume_tree(raw_critic, critic_p, 'critic')
        grp_p = load_resume_tree(rd / CKPT_FILES[2], grp_p, 'grp')
        has_t = (rd / CKPT_FILES[3]).exists()
        grp_t_resume = load_resume_tree(rd / CKPT_FILES[3], grp_p, 'grp_target') if has_t else _copy_tree(grp_p)
        from mahjax.common.action import Action
        pb = np.asarray(actor_p['moe_experts']['pi']['b'][0] if 'moe_experts' in actor_p else actor_p['pi']['b'])
        resume_info = {'dir': str(rd), 'grp_target_file': has_t,
                       'warm_start_v6_to_v7': bool(warm_v6_v7),
                       'parent_obs_dims': None if parent_dims is None else list(parent_dims),
                       'pi_b_pass': float(pb[int(Action.PASS) - NON_TILE_ACTION_START]),
                       'pi_b_riichi': float(pb[int(Action.RIICHI) - NON_TILE_ACTION_START])}
        print(f'{TAG} RESUMED from {rd}: actor/critic/grp loaded, grp_target '
              f'{"loaded" if has_t else "MISSING -> copy of grp"}; init biases NOT applied '
              f'(pi.b PASS={resume_info["pi_b_pass"]:+.4f} RIICHI={resume_info["pi_b_riichi"]:+.4f}); '
              f'fresh optimizers (lr={args.lr})', flush=True)
    else:
        if args.use_v7_actor:
            actor_p = set_init_bias_v7(actor_p, args.pass_init_bias, args.riichi_init_bias)
        else:
            actor_p = set_init_bias_v2(actor_p, args.pass_init_bias, args.riichi_init_bias)
            if args.use_v6_moe:
                from phase3_moe_modules import upgrade_v4_to_v6_moe
                actor_p = upgrade_v4_to_v6_moe(
                    actor_p, jax.random.fold_in(k_a, 99), n_experts=4, n_expert_blocks=2, perturb_std=1e-2)
    aos = fns['opt_a'].init(actor_p)
    cos = fns['opt_c'].init(critic_p)
    gos = fns['grp_opt'].init(grp_p)
    ls = {'scale': jnp.asarray(args.loss_scale_init, jnp.float32), 'good': jnp.zeros((), jnp.int32)}
    n_actor = count_params(actor_p)
    n_critic = count_params(critic_p)
    arch_desc = infer_arch_v7(actor_p) if is_v7_actor_params(actor_p) else infer_arch_v2(actor_p)
    print(f'{TAG} actor(obs {args.obs_version}) arch={arch_desc} params={n_actor:,} '
          f'critic(priv)+aux params={n_critic:,}', flush=True)

    side = fns['init_side'](k_side)
    carry = (*fns['init_carry'](k_car), env_key, pol_key)

    v2_p = _load_pickle_tree(args.v2_params) if Path(args.v2_params).exists() else None
    if v2_p is None:
        print(f'{TAG} WARNING: {args.v2_params} not found -> v2_ppgae duplicate eval skipped', flush=True)
    eval_keys = jax.vmap(jax.random.PRNGKey)(jnp.arange(args.eval_seeds) + args.eval_seed_base)
    pool = SnapshotPool(args.pool_size, args.pfsp_temp, args.pfsp_ema, np.random.default_rng(args.seed + 6))
    if args.resume_dir and not args.disable_pfsp:
        pool.add(actor_p, 0)  # PFSP opponent diversity active from iteration 1 of a continuation run
    live_true, live_false = jnp.asarray(True), jnp.asarray(False)
    ema = float(args.grp_ema)

    t_c = time.perf_counter()
    wk = jax.random.PRNGKey(7)
    wpk = jax.random.key(8, impl=args.prng_impl)
    s_tmp, _, _ = fns['side_run'](actor_p, _copy_tree(side), wk, wpk, sc)
    jax.block_until_ready(fns['grp_train'](grp_p, gos, s_tmp, wk))
    jax.block_until_ready(fns['grp_val_r2'](grp_p, s_tmp, wk))
    jax.block_until_ready(fns['grp_ema'](grp_p, grp_p, jnp.float32(ema)))
    del s_tmp
    carry_w = (*fns['init_carry'](wk), jax.random.PRNGKey(9), jax.random.key(10, impl=args.prng_impl))
    c_tmp, traj, v4, _ = fns['collect'](actor_p, critic_p, grp_p, side, actor_p, live_false, anc_arg, sc, carry_w)
    out_tmp = fns['update'](_copy_tree(actor_p), _copy_tree(critic_p), _copy_tree(aos), _copy_tree(cos),
                            _copy_tree(ls), traj, v4, wk, jnp.float32(args.ent_coef), jnp.float32(args.call_ent_coef),
                            jnp.float32(1.0))
    jax.block_until_ready(out_tmp)
    crn_step_fn = None
    if args.crn_every > 0:
        from crn_branch_module import make_crn_aux_step
        crn_step_fn = make_crn_aux_step(
            fns['env'], fns['opt_a'], n_crn=args.crn_n, K=args.crn_k,
            crn_tau=args.crn_tau, crn_coef=args.crn_coef, crn_call_coef=args.crn_call_coef,
            dama_mode=args.crn_dama_mode, guard_mode=args.train_call_shanten_guard)
        crn_tmp = crn_step_fn(_copy_tree(actor_p), _copy_tree(aos), grp_p, sc, c_tmp[0], wk, jnp.float32(1.0))
        jax.block_until_ready(crn_tmp)
        del crn_tmp
        print(f'{TAG} CRN aux enabled: every={args.crn_every} n={args.crn_n} K={args.crn_k} '
              f'tau={args.crn_tau} coef_r={args.crn_coef} coef_c={args.crn_call_coef}', flush=True)
    del c_tmp, traj, v4, out_tmp
    compile_sec = time.perf_counter() - t_c
    print(f'{TAG} JIT warm-up (excluded from budget): {compile_sec:.1f}s', flush=True)

    opps = [('shanten', {}, make_eval('shanten'))]
    if v2_p is not None:
        opps.append(('v2', v2_p, make_eval('v2')))
    if armb_p is not None:
        opps.append(('armb', armb_p, make_eval('actor', armb_fn)))
    if champ_p is not None:
        opps.append(('bplus', champ_p, make_eval('actor', champ_fn)))
    if anc_p is not None:
        opps.append(('anchor', anc_p, make_eval('actor', anc_fn)))

    def run_eval(label, train_sec, grp_p, grp_t):
        t_e = time.perf_counter()
        res = {'label': label, 'train_sec': round(train_sec, 1)}
        for name, op, fn in opps:
            scs, tm, seat, nst, kyoku, cnt = fn(actor_p, op, eval_keys, sc)
            res[f'vs_{name}'] = summarize_duplicate(scs, tm, seat, args.eval_seeds)
            res[f'vs_{name}']['max_steps_used'] = int(nst)
            res[f'vs_{name}']['telemetry'] = summarize_telemetry(kyoku, cnt)
        r2, nval = fns['grp_val_r2'](grp_p, side, jax.random.PRNGKey(12345))
        r2t, _ = fns['grp_val_r2'](grp_t, side, jax.random.PRNGKey(12345))
        res['grp_val_r2'], res['grp_target_val_r2'], res['grp_val_samples'] = _f(r2), _f(r2t), int(nval)
        res['eval_sec'] = round(time.perf_counter() - t_e, 1)
        msg = ' | '.join(
            f"vs_{o}: rank {res[f'vs_{o}']['mean_rank']['mean']:.3f} "
            f"[{res[f'vs_{o}']['mean_rank']['ci95_low']:.3f},{res[f'vs_{o}']['mean_rank']['ci95_high']:.3f}] "
            f"pt {res[f'vs_{o}']['tenhou_pt']['mean']:+.1f} "
            f"win {res[f'vs_{o}']['telemetry']['win_rate']:.3f} dealin {res[f'vs_{o}']['telemetry']['deal_in_rate']:.3f} "
            f"riichi {res[f'vs_{o}']['telemetry']['riichi_rate']:.3f} call {res[f'vs_{o}']['telemetry']['call_rate']:.3f}"
            for o, _, _ in opps)
        print(f'{TAG} >>> EVAL[{label}] t_train={train_sec:.0f}s {msg} grp_r2={res["grp_val_r2"]:.3f} '
              f'grp_t_r2={res["grp_target_val_r2"]:.3f} ({res["eval_sec"]}s)', flush=True)
        return res

    history, evals_log = [], []
    train_sec, it = 0.0, 0
    tot = {'decisions': 0, 'learner_decisions': 0, 'episodes': 0, 'side_hanchans': 0, 'snapshots': 0,
           'anchor_eps': 0, 'anchor_r_sum': 0.0, 'late_resets': 0, 'late_ctx_frac_sum': 0.0, 'ckpt_saves': 0,
           'lrn_calls_cum': 0, 'lrn_nonadv_calls_cum': 0, 'anc5_calls_cum': 0, 'anc5_nonadv_calls_cum': 0}
    last_save = time.perf_counter()
    next_eval = args.eval_every_sec
    side_env_key = jax.random.PRNGKey(args.seed + 2)
    side_pol_key = jax.random.key(args.seed + 3, impl=args.prng_impl)
    g_key = jax.random.PRNGKey(args.seed + 4)
    u_key = jax.random.PRNGKey(args.seed + 5)

    t0 = time.perf_counter()
    while int(side['count']) < args.grp_warmup_games and train_sec + (time.perf_counter() - t0) < args.train_seconds:
        side, side_env_key, side_pol_key = fns['side_run'](actor_p, side, side_env_key, side_pol_key, sc)
        if not (args.resume_dir and args.side_every > 1):
            g_key, gk = jax.random.split(g_key)
            grp_p, gos, _ = fns['grp_train'](grp_p, gos, side, gk)
            jax.block_until_ready(grp_p)
        else:
            jax.block_until_ready(side['count'])
    train_sec += time.perf_counter() - t0
    grp_t = _copy_tree(grp_p) if grp_t_resume is None else grp_t_resume
    r2w, _ = fns['grp_val_r2'](grp_p, side, jax.random.PRNGKey(12345))
    print(f'{TAG} GRP warm-up: {int(side["count"])} hanchans in {train_sec:.1f}s (budgeted) val_r2={float(r2w):.3f}',
          flush=True)

    cur_lr = float(args.lr)
    gl = jnp.float32(float('nan'))
    while train_sec < args.train_seconds and (args.max_iters <= 0 or it < args.max_iters):
        t0 = time.perf_counter()
        prog = min(1.0, max(0.0, train_sec / max(args.train_seconds, 1.0)))
        ent_c = args.ent_coef if args.ent_coef_end < 0 else (args.ent_coef + prog * (args.ent_coef_end - args.ent_coef))
        call_ent_c = args.call_ent_coef if args.call_ent_coef_end < 0 else (
            args.call_ent_coef + prog * (args.call_ent_coef_end - args.call_ent_coef))
        lr_scale = jnp.float32(cur_lr / max(args.lr, 1e-12)) if args.adaptive_kl_target > 0.0 else jnp.float32(1.0)
        t_s0 = time.perf_counter()
        if it % args.side_every == 0:
            side, side_env_key, side_pol_key = fns['side_run'](actor_p, side, side_env_key, side_pol_key, sc)
            g_key, gk = jax.random.split(g_key)
            grp_p, gos, gl = fns['grp_train'](grp_p, gos, side, gk)
            grp_t = fns['grp_ema'](grp_t, grp_p, jnp.float32(ema)) if ema > 0.0 else grp_p
            if args.profile_sections:
                jax.block_until_ready(grp_t)
        sec_side = time.perf_counter() - t_s0
        oi = None if args.disable_pfsp else pool.sample()
        opp_p, live = (actor_p, live_true) if oi is None else (pool.items[oi]['params'], live_false)
        t_c0 = time.perf_counter()
        carry, traj, v4, cstats = fns['collect'](actor_p, critic_p, grp_t, side, opp_p, live, anc_arg, sc, carry)
        if args.profile_sections:
            jax.block_until_ready(v4)
        sec_collect = time.perf_counter() - t_c0
        t_u0 = time.perf_counter()
        u_key, uk = jax.random.split(u_key)
        actor_p, critic_p, aos, cos, ls, ustats = fns['update'](
            actor_p, critic_p, aos, cos, ls, traj, v4, uk, jnp.float32(ent_c), jnp.float32(call_ent_c), lr_scale)
        jax.block_until_ready(actor_p)
        del traj, v4
        sec_update = time.perf_counter() - t_u0
        if args.adaptive_kl_target > 0.0:
            kl_val = float(ustats['approx_kl'])
            if kl_val > 1.5 * args.adaptive_kl_target:
                cur_lr = max(5e-5, cur_lr / 1.15)
            elif kl_val < 0.5 * args.adaptive_kl_target:
                cur_lr = min(float(args.adaptive_kl_max_lr), cur_lr * 1.15)
        pool.record(oi, float(cstats['opp_r_sum']), int(cstats['opp_eps']))
        it += 1
        if crn_step_fn is not None and (it % args.crn_every == 0):
            u_key, ck = jax.random.split(u_key)
            actor_p, aos, crn_st = crn_step_fn(actor_p, aos, grp_t, sc, carry[0], ck, lr_scale)
            jax.block_until_ready(actor_p)
            if it % args.log_every == 0 or it == args.crn_every:
                print(f'{TAG} [CRN] it={it} loss_r={float(crn_st["crn_loss_r"]):.4f} '
                      f'loss_c={float(crn_st["crn_loss_c"]):.4f} '
                      f'n_r={int(crn_st["crn_n_r"])} n_c={int(crn_st["crn_n_c"])} '
                      f'dama_tgt={float(crn_st["crn_dama_tgt"]):.2f} call_tgt={float(crn_st["crn_call_tgt"]):.2f} '
                      f'p_riichi={float(crn_st["crn_p_riichi"]):.2f} p_call={float(crn_st["crn_p_call"]):.2f} '
                      f'fin={int(crn_st["crn_finite"])}', flush=True)
        if not args.disable_pfsp and it % args.snap_every == 0:
            pool.add(actor_p, it)
            tot['snapshots'] += 1
        train_sec += time.perf_counter() - t0
        tot['decisions'] += args.num_envs * args.rollout_len
        tot['learner_decisions'] += int(round(float(cstats['learner_frac']) * args.num_envs * args.rollout_len))
        tot['episodes'] += int(cstats['episodes'])
        tot['side_hanchans'] = int(side['count'])
        tot['anchor_eps'] += int(cstats['anchor_eps'])
        tot['anchor_r_sum'] += float(cstats['anchor_r_sum'])
        tot['late_resets'] += int(cstats['late_resets'])
        tot['late_ctx_frac_sum'] += float(cstats['late_ctx_frac'])
        for k in ('lrn_calls', 'lrn_nonadv_calls', 'anc5_calls', 'anc5_nonadv_calls'):
            tot[f'{k}_cum'] += int(round(float(cstats[k])))
        assert float(cstats['guard_empty_rows']) == 0.0, 'call-shanten guard removed every legal action of a node'
        if it % args.log_every == 0 or it == 1:
            row = {'iter': it, 'train_sec': round(train_sec, 1), **tot,
                   **{k: _f(v) for k, v in ustats.items()}, **{k: _f(v) for k, v in cstats.items()},
                   'cur_lr': round(cur_lr, 8),
                   'sec_side': round(sec_side, 4), 'sec_collect': round(sec_collect, 4), 'sec_update': round(sec_update, 4),
                   'anchor_r_mean': round(tot['anchor_r_sum'] / max(tot['anchor_eps'], 1), 5),
                   'late_reset_frac_cum': round(tot['late_resets'] / max(tot['episodes'], 1), 4),
                   'lrn_nonadv_call_rate_cum': round(tot['lrn_nonadv_calls_cum'] / max(tot['lrn_calls_cum'], 1), 5),
                   'anc5_nonadv_call_rate_cum': round(tot['anc5_nonadv_calls_cum'] / max(tot['anc5_calls_cum'], 1), 5),
                   'grp_ce': _f(gl), 'opp_snapshot_it': None if oi is None else pool.items[oi]['it']}
            history.append(row)
            bk = ' '.join(f'{nm[:4]}={row.get(f"bkt_{nm}_frac", float("nan")):.2f}' for nm in BUCKET_NAMES)
            print(f'{TAG} it={it} t={train_sec:.0f}s dec={tot["decisions"]:,} ({tot["decisions"] / train_sec:,.0f}/s) '
                  f'ep={tot["episodes"]:,} side_h={tot["side_hanchans"]:,} pg={row["pg"]:+.4f} ent={row["ent"]:.3f} '
                  f'kl={row["approx_kl"]:.4f} ep_run={row["epochs_run"]:.0f} aux_def={row["aux_def_loss"]:.4f} '
                  f'aux_hand={row["aux_hand_loss"]:.4f} aux_out={row.get("aux_outcome_loss", 0.0):.4f} '
                  f'sat={row.get("disc_sat_frac", 0.0):.3f} vpub={row["vpub_loss"]:.4f} vpriv={row["vpriv_loss"]:.4f} '
                  f'grp_ce={row["grp_ce"]:.4f} bkt[{bk}] lrn={row["learner_frac"]:.2f} '
                  f'anc_lrn={row["anchor_learner_frac"]:.2f} anc_eps={tot["anchor_eps"]} anc_r={row["anchor_r_mean"]:+.3f} '
                  f'opp={row["opp_snapshot_it"]} pool={len(pool.items)} ls={row["loss_scale"]:.0f} '
                  f'late_pool={row["late_ctx_frac"]:.2f} late_rst={row["late_reset_frac_cum"]:.2f} '
                  f'nonadv_call={row["lrn_nonadv_call_rate"]:.3f} (cum {row["lrn_nonadv_call_rate_cum"]:.3f}) '
                  f'anc5_nonadv={row["anc5_nonadv_call_rate"]:.3f} guard_cut={row["guard_cut_nodes"]:.0f}', flush=True)
        if train_sec >= next_eval and train_sec < args.train_seconds:
            evals_log.append(run_eval(f'it{it}', train_sec, grp_p, grp_t))
            next_eval += args.eval_every_sec
        if args.save_every_sec > 0 and time.perf_counter() - last_save >= args.save_every_sec:
            sub = f'ckpt_it{it}_{int(round(train_sec))}s' if args.keep_periodic_ckpts else ''
            save_checkpoint(out_dir, actor_p, critic_p, grp_p, grp_t, subdir=sub)
            last_save = time.perf_counter()
            tot['ckpt_saves'] += 1
            print(f'{TAG} [CKPT] it={it} t_train={train_sec:.0f}s checkpoint saved -> {out_dir}'
                  f'{" (+" + sub + ")" if sub else ""}', flush=True)

    save_checkpoint(out_dir, actor_p, critic_p, grp_p, grp_t)
    final = run_eval('final', train_sec, grp_p, grp_t)
    evals_log.append(final)
    late_summary = {'late_round_min': LATE_ROUND, 'late_game_frac': args.late_game_frac,
                    'late_ctx_frac_pool_mean': round(tot['late_ctx_frac_sum'] / max(it, 1), 4),
                    'late_reset_frac': round(tot['late_resets'] / max(tot['episodes'], 1), 4)}
    print(f'{TAG} late-game contexts: {late_summary}', flush=True)
    lineage = provenance['lineage']
    lineage['cumulative_lineage_train_sec'] = round(lineage['parent_cumulative_train_sec'] + train_sec, 1)
    _actor_is_v7 = is_v7_actor_params(actor_p)
    _actor_is_moe = isinstance(actor_p, dict) and 'moe_router' in actor_p
    _actor_owns_aux = isinstance(actor_p, dict) and 'aux_def' in actor_p
    _arm = 'B++v7' if _actor_is_v7 else ('B++v6-moe' if _actor_is_moe else ('B++v4/v5' if _actor_owns_aux else 'B++v2'))
    if is_oracle_run:
        _arm = 'B++v7-ORACLE' if _actor_is_v7 else 'B++v6-ORACLE'
    report = {
        'arm': _arm,
        'arm_name': ARM_NAME, 'trainer_script': 'phase2d_arm_bplusplus_v2.py', 'args': {k: v for k, v in vars(args).items() if k != 'anchor_fn'},
        'features': {
            'obs_version': args.obs_version, 'tile_channels': n_tc, 'glob_dim': n_gd,
            'actor_arch': arch_desc,
            'river_attn': {'tokens': RIVER_TOKENS, 'tok_dim': RIVER_TOK_DIM,
                           'heads': arch_desc.get('river_heads', args.attn_heads),
                           'd_k': arch_desc.get('river_dk', args.attn_dk),
                           'rel_ids': NUM_REL_IDS, 'equivariant_actor': True},
            'traj_tile_storage': 'float16',
            'traj_tok_storage': ('uint8 (96, 3) lossless packing (--compact-river-tok)' if args.compact_river_tok
                                 else 'float16 feat / int8 tile id / bool valid'),
            'sym18': not args.disable_sym18, 'pfsp': not args.disable_pfsp,
            'anchor': {'enabled': bool(fns['use_anchor']), 'path': args.anchor_params, 'kind': anc_desc,
                       'frac': args.anchor_frac, 'episodes': tot['anchor_eps'],
                       'learner_r_mean': round(tot['anchor_r_sum'] / max(tot['anchor_eps'], 1), 5),
                       'static_slice': bool(fns['use_static_anchor_slice']), 'B_anc': int(fns['B_anc'])},
            'v4_act_dtype': args.v4_act_dtype,
            'bucket_adv_norm': not args.disable_bucket_adv_norm, 'bucket_min_samples': args.bucket_min_samples,
            'grp_ema': ema, 'grp_reward_source': 'ema_target' if ema > 0.0 else 'online',
            'aux_def_coef': float(args.aux_def_coef), 'aux_hand_coef': float(args.aux_hand_coef),
            'aux_heads_in_actor_params': _actor_owns_aux,  # v4+ actors carry aux_def in actor params
            'init_bias': {'pass': args.pass_init_bias, 'riichi': args.riichi_init_bias},
            'eval_opponents': [o for o, _, _ in opps], 'arm_b_obs': armb_desc, 'champion_obs': champ_desc,
            'telemetry': list(TELEMETRY_KEYS) + ['per kyoku, learner seat, max 1 count / kyoku / type'],
            'B_self': fns['B_self'], 'B_opp': fns['B_opp'],
            'duplicate_train': {'enabled': bool(fns['use_dup']), 'groups': fns['B_opp'] // 4 if fns['use_dup'] else 0},
            'late_game': late_summary,
            'train_call_shanten_guard': {'mode': args.train_call_shanten_guard,
                                         'applies_to': 'collect (all seats), side_run, periodic eval (our seat)',
                                         'telemetry_basis': 'advance_or_tenpai on the raw legal mask'},
            'resume': resume_info, 'save_every_sec': args.save_every_sec,
            'warm_start_v6_to_v7': bool(resume_info and resume_info.get('warm_start_v6_to_v7')),
            'omniscient_critic': bool(args.use_omniscient_critic),
            'omniscient_critic_inputs': ({'oc_tile_ch': ORACLE_CRITIC_TILE_CH, 'oc_glob_dim': ORACLE_CRITIC_GLOB_DIM,
                                          'critic': 'tile' if args.use_tile_critic else 'mlp_pooled',
                                          'actor_public': True} if args.use_omniscient_critic else None),
        },
        'jax_version': jax.__version__,
        'jax_devices': [str(d) for d in jax.devices()],
        'jax_device_kinds': [getattr(d, 'device_kind', str(d)) for d in jax.devices()],
        'actor_params': n_actor, 'critic_priv_aux_params': n_critic,
        'compile_sec_excluded': round(compile_sec, 1), 'train_sec_used': round(train_sec, 1),
        'cumulative_lineage_train_sec': lineage['cumulative_lineage_train_sec'],
        'iterations': it, 'totals': tot, 'snapshot_pool': pool.summary(),
        'final': final, 'eval_checkpoints': evals_log, 'history': history,
        'provenance': provenance,
    }
    if is_oracle_run:
        report = {'IS_ORACLE_CHEAT_MODEL': True,
                  'ORACLE_WARNING': 'OMNISCIENT v7_oracle actor (opponent hands, waits, wall draw order, ura/kan dora). '
                                    'Not a fair model: never compare with fair results or deploy.',
                  'oracle_marker_key': ORACLE_MARKER_KEY, **report}
    (out_dir / 'phase2d_arm_bplusplus_v2_report.json').write_text(json.dumps(report, indent=2))
    print(f'{TAG} DONE -> {out_dir}/phase2d_arm_bplusplus_v2_report.json', flush=True)


if __name__ == '__main__':
    main()
