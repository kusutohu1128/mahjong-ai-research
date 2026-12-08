"""Phase 4 (HakuZero-v7): 18x-Equivariant Suit-Conv + 35x35 Relational Tile-Transformer.

Directly addresses the architectural blindness identified in Phase 0 forensics and incorporates
all adversarial design-review fixes (Opus A1..A8):
  - Compute precision: bfloat16 matmuls/convs with FP32 parameters, LayerNorm, attention biases,
    softmax, output logits, and auxiliary heads (no Ampere loss-scaling needed).
  - Suit-Aware k=3 Conv (Opus A1): suited tiles (B, 3, 9, D) get zero-padded 1D k=3 conv shared
    across the 3 suits; honors (B, 7, D) get pointwise k=1 linear (zero cross-suit or honor bleed).
  - 35x35 Relational Cross-Tile + Global Self-Attention (Opus A4): 34 tile tokens + 1 global
    token with 28 exact 18x-invariant relation buckets (25 tile-tile + tile->glob, glob->tile,
    glob->glob) via static one-hot GEMM (zero Ampere atomicAdd contention).
  - Global-Conditioned Tile Head: discards see both per-tile representations x[:, t, :] AND
    global pooled state h (so Turn-0 E/W/P/1m/9m interact globally and condition on round/rank).
  - Masked Directed Target Pool (Opus A2): on call nodes, pools x[target] and within-suit
    neighbors (target-2, target-1, target+1, target+2 via static suit-bounded matrices; 0 on
    cross-suit boundaries & honors), gated by `has_target` (strictly 0 on discard nodes).
  - Training-Only Outcome Aux Heads (Opus A8): predicts kyoku `did_win`, `did_dealin`, and
    normalized score delta from `h` ONLY (privileged critic V_priv never shares actor trunk).
"""
from __future__ import annotations

import math
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

from mahjax.common.action import Action
from fast_mahjax import (
    FAST_GLOB_DIM_V7,
    FAST_TILE_CHANNELS_V7,
    NUM_TILE_TYPES,
    REL_TABLE_NP,
    TC_TARGET,
)
from oracle_omniscient import FAST_GLOB_DIM_ORACLE, FAST_TILE_CHANNELS_ORACLE
from phase2d_arm_bplusplus_v2 import (
    F32,
    NON_TILE_ACTION_START,
    NUM_ACTIONS,
    _dense_init,
    _ln,
    _ln_init,
    aux_def_apply_v2,
    init_aux_def_v2,
    init_river_attn,
    river_attention,
)
A_PASS = int(Action.PASS)
A_RIICHI = int(Action.RIICHI)

BF16 = jnp.bfloat16

# Static 35x35 relational bucket matrix (0..24 = REL_TABLE_NP tile-tile, 25 = tile->glob, 26 = glob->tile, 27 = glob->glob)
N_REL_35 = 28
_REL_35_NP = np.full((35, 35), 27, np.int32)
_REL_35_NP[:34, :34] = REL_TABLE_NP
_REL_35_NP[:34, 34] = 25
_REL_35_NP[34, :34] = 26
_REL_35_OH_NP = np.eye(N_REL_35, dtype=np.float32)[_REL_35_NP]  # (35, 35, 28)

# Static within-suit directed neighbor incidence matrices (34, 34): M[t, u] = 1 iff u = t + delta in same suit.
# Strictly 0 at suit boundaries and on honors 27..33 -> exact S3 x C3 invariance, zero cross-suit leak.
def _suit_shift_mat(delta: int) -> np.ndarray:
    m = np.zeros((NUM_TILE_TYPES, NUM_TILE_TYPES), np.float32)
    for s in range(3):
        for n in range(9):
            u = n + delta
            if 0 <= u < 9:
                m[s * 9 + n, s * 9 + u] = 1.0
    return m


_MAT_M2_NP = _suit_shift_mat(-2)
_MAT_M1_NP = _suit_shift_mat(-1)
_MAT_P1_NP = _suit_shift_mat(+1)
_MAT_P2_NP = _suit_shift_mat(+2)


def _dense_compute(p, x, compute_dtype=BF16) -> jnp.ndarray:
    """Linear layer using ``compute_dtype`` matmul with FP32 accumulation & bias."""
    if compute_dtype == F32:
        return (x.astype(F32) @ p['w'].astype(F32)) + p['b'].astype(F32)
    y = jnp.einsum('...i,io->...o', x.astype(compute_dtype), p['w'].astype(compute_dtype), preferred_element_type=F32)
    return y + p['b'].astype(F32)


def _dense_fp32(p, x) -> jnp.ndarray:
    return (x.astype(F32) @ p['w'].astype(F32)) + p['b'].astype(F32)


def _suit_conv_init(key, cin: int, cout: int, scale: float = 1.0) -> dict:
    """``scale`` multiplies the fan-in std (1/sqrt(3*cin) suited, 1/sqrt(cin) honors); 1.0 = legacy init."""
    k1, k2 = jax.random.split(key)
    sc = float(scale) / math.sqrt(3.0 * cin)
    w_suit = jax.random.normal(k1, (3, cin, cout), F32) * sc
    w_hon = jax.random.normal(k2, (cin, cout), F32) * (float(scale) / math.sqrt(cin))
    return {'w_suit': w_suit, 'w_hon': w_hon, 'b': jnp.zeros((cout,), F32)}


def _suit_conv_apply(p: dict, x: jnp.ndarray, compute_dtype=BF16) -> jnp.ndarray:
    """Exact 18x-equivariant conv: k=3 zero-padded 1D conv per suit on 0..26, pointwise k=1 on honors 27..33.

    Input/output: ``(B, 34, C)`` -> ``(B, 34, D)`` float32.
    """
    B = x.shape[0]
    xs = x[:, :27, :].reshape(B, 3, 9, -1).astype(compute_dtype)  # (B, 3, 9, C)
    xh = x[:, 27:, :].astype(compute_dtype)  # (B, 7, C)
    ws = p['w_suit'].astype(compute_dtype)  # (3, C, D)
    wh = p['w_hon'].astype(compute_dtype)  # (C, D)

    # Zero-padded shifts along axis=2 (rank 1..9 within each suit; 9m never touches 1p)
    zeros = jnp.zeros((B, 3, 1, xs.shape[-1]), compute_dtype)
    xs_l = jnp.concatenate([zeros, xs[:, :, :-1, :]], axis=2)
    xs_r = jnp.concatenate([xs[:, :, 1:, :], zeros], axis=2)

    ys = (
        jnp.einsum('bsnc,co->bsno', xs_l, ws[0], preferred_element_type=F32)
        + jnp.einsum('bsnc,co->bsno', xs, ws[1], preferred_element_type=F32)
        + jnp.einsum('bsnc,co->bsno', xs_r, ws[2], preferred_element_type=F32)
    ).reshape(B, 27, -1)
    yh = jnp.einsum('bhc,co->bho', xh, wh, preferred_element_type=F32)
    return jnp.concatenate([ys, yh], axis=1) + p['b'].astype(F32)


def is_v7_actor_params(p) -> bool:
    return isinstance(p, dict) and ('v7_blocks' in p) and ('target_proj' in p)


def v7_obs_dims_of(p) -> Tuple[int, int]:
    return int(p['river_attn']['q']['w'].shape[0]), int(p['glob_in']['w'].shape[0])


def infer_arch_v7(p) -> dict:
    n_tc, n_gd = v7_obs_dims_of(p)
    d_model = int(p['ln_out']['g'].shape[0])
    n_blocks = len(p['v7_blocks'])
    ffn_dim = int(p['v7_blocks'][0]['w_gate']['w'].shape[1])
    hidden = int(p['fc']['b'].shape[0])
    attn_heads = int(p['v7_blocks'][0]['rel_bias'].shape[0])
    attn_dk = d_model // attn_heads
    river_heads = int(p['river_attn']['rel_bias'].shape[0])
    river_dk = int(p['river_attn']['q']['w'].shape[1]) // river_heads
    if (n_tc, n_gd) == (FAST_TILE_CHANNELS_V7, FAST_GLOB_DIM_V7):
        obs_v = 'v7'
    elif (n_tc, n_gd) == (FAST_TILE_CHANNELS_ORACLE, FAST_GLOB_DIM_ORACLE):
        obs_v = 'v7_oracle'  # OMNISCIENT cheat experiment (oracle_omniscient.py)
    else:
        obs_v = f'custom({n_tc},{n_gd})'
    return {
        'arch': 'v7_transformer',
        'obs_version': obs_v,
        'tile_channels': n_tc,
        'glob_dim': n_gd,
        'd_model': d_model,
        'n_blocks': n_blocks,
        'ffn_dim': ffn_dim,
        'hidden': hidden,
        'attn_heads': attn_heads,
        'attn_dk': attn_dk,
        'river_heads': river_heads,
        'river_dk': river_dk,
    }


# LayerScale init for each residual branch (conv / attn / ffn). Training-stability fix (Step 3 root cause):
# legacy v7 blocks amplified the stem output 24x in blk[0] (rms 0.13 -> 3.0 -> 7.1 at blk[4]), giving
# ~400x larger 1-step KL than v6net at lr=5e-5. Stem LN + LayerScale + QK-Norm + depth-scaled residual
# output init bound the residual stream. All new keys are optional: legacy checkpoints lacking them
# take the exact legacy forward path.
V7_LAYERSCALE_INIT = 0.1


def _v7_block_init(key, d_model: int, ffn_dim: int, attn_heads: int, attn_dk: int, n_blocks: int = 1) -> dict:
    ks = jax.random.split(key, 9)
    hd = attn_heads * attn_dk
    assert hd == d_model, f'd_model ({d_model}) must equal attn_heads * attn_dk ({attn_heads} * {attn_dk})'
    # Depth-scaled residual output init (3 residual branches per block). _dense_init's ``scale`` is the
    # weight std itself, so multiply the existing fan-in std by res_scale (no double-/under-scaling).
    res_scale = 1.0 / math.sqrt(max(3 * n_blocks, 1))
    return {
        'ln_conv': _ln_init(d_model),
        'conv': _suit_conv_init(ks[0], d_model, d_model, scale=res_scale),
        'ln_attn': _ln_init(d_model),
        'q': _dense_init(ks[1], d_model, hd),
        'k': _dense_init(ks[2], d_model, hd),
        'v': _dense_init(ks[3], d_model, hd),
        'o': _dense_init(ks[4], hd, d_model, scale=res_scale / math.sqrt(max(hd, 1))),
        'rel_bias': jnp.zeros((attn_heads, N_REL_35), F32),
        'ln_q': _ln_init(attn_dk),
        'ln_k': _ln_init(attn_dk),
        'ln_ffn': _ln_init(d_model),
        'w_gate': _dense_init(ks[5], d_model, ffn_dim),
        'w_up': _dense_init(ks[6], d_model, ffn_dim),
        'w_down': _dense_init(ks[7], ffn_dim, d_model, scale=res_scale / math.sqrt(max(ffn_dim, 1))),
        'ls_conv': jnp.full((d_model,), V7_LAYERSCALE_INIT, F32),
        'ls_attn': jnp.full((d_model,), V7_LAYERSCALE_INIT, F32),
        'ls_ffn': jnp.full((d_model,), V7_LAYERSCALE_INIT, F32),
    }


def init_actor_v7(
    key,
    n_tc: int = FAST_TILE_CHANNELS_V7,
    n_gd: int = FAST_GLOB_DIM_V7,
    d_model: int = 192,
    n_blocks: int = 5,
    ffn_dim: int = 288,
    hidden: int = 384,
    attn_heads: int = 6,
    attn_dk: int = 32,
    river_heads: int = 4,
    river_dk: int = 16,
    tgt_dim: int = 64,
) -> dict:
    """Initialize Tile-Transformer v7 actor parameters."""
    ks = jax.random.split(key, 12)
    r_dim = river_heads * river_dk
    stem_in = n_tc + r_dim
    blocks = [_v7_block_init(jax.random.fold_in(ks[2], i), d_model, ffn_dim, attn_heads, attn_dk, n_blocks=n_blocks)
              for i in range(n_blocks)]
    return {
        'river_attn': init_river_attn(ks[0], n_tc, heads=river_heads, d_k=river_dk),
        'stem': _suit_conv_init(ks[1], stem_in, d_model),
        'glob_in': _dense_init(ks[3], n_gd, d_model),
        'ln_stem': _ln_init(d_model),
        'v7_blocks': blocks,
        'ln_out': _ln_init(d_model),
        'fc': _dense_init(ks[4], 3 * d_model, hidden),
        'ln_h': _ln_init(hidden),
        'tile_head': _dense_init(ks[5], d_model + hidden, 3, scale=0.01),
        'target_proj': _dense_init(ks[6], 5 * d_model, tgt_dim),
        'pi': _dense_init(ks[7], hidden + tgt_dim, NUM_ACTIONS - NON_TILE_ACTION_START, scale=0.01),
        'vpub': _dense_init(ks[8], hidden, 1, scale=0.1),
        'aux_def': init_aux_def_v2(ks[9], hidden, d_model),
        'def_tile_gate': {'w': jnp.zeros((3, 3), F32), 'b': jnp.zeros((3,), F32)},
        # Dense outcome aux heads (training-only, read public h only): [win_logit, dealin_logit, delta_score/8000]
        'aux_outcome_h': _dense_init(ks[10], hidden, 64),
        'aux_outcome_out': _dense_init(ks[11], 64, 3, scale=0.05),
    }


V7_STABILITY_TOP_KEYS = ('ln_stem',)
V7_STABILITY_BLOCK_KEYS = ('ls_conv', 'ls_attn', 'ls_ffn', 'ln_q', 'ln_k')


def has_v7_stability_keys(p) -> bool:
    """True iff a v7 actor tree carries the stem-LN / LayerScale / QK-Norm parameters (False = legacy layout)."""
    return is_v7_actor_params(p) and ('ln_stem' in p)


def strip_v7_stability_keys(p: dict) -> dict:
    """Return ``p`` without the stability keys -> legacy v7 layout (exact legacy forward). Used to build the
    ``--resume-dir`` reference tree when the parent checkpoint predates the stability fix."""
    out = {k: v for k, v in p.items() if k not in V7_STABILITY_TOP_KEYS}
    out['v7_blocks'] = [{k: v for k, v in b.items() if k not in V7_STABILITY_BLOCK_KEYS} for b in p['v7_blocks']]
    return out


def set_init_bias_v7(p: dict, pass_bias: float = 1.5, riichi_bias: float = 0.8) -> dict:
    p = dict(p)
    b = p['pi']['b'].at[A_PASS - NON_TILE_ACTION_START].set(float(pass_bias))
    b = b.at[A_RIICHI - NON_TILE_ACTION_START].set(float(riichi_bias))
    p['pi'] = {**p['pi'], 'b': b}
    return p


def _v7_block_apply(blk: dict, z: jnp.ndarray, compute_dtype=BF16) -> jnp.ndarray:
    """One Pre-LN Suit-Conv + 35x35 Relational Self-Attn + SwiGLU FFN block on ``z (B, 35, D)``."""
    B, N35, D = z.shape  # N35 == 35

    # 1) Suit-Aware k=3 Conv residual on the 34 tile tokens (global token untouched)
    xc = jax.nn.silu(_suit_conv_apply(blk['conv'], _ln(blk['ln_conv'], z)[:, :34, :], compute_dtype))
    if 'ls_conv' in blk:
        xc = xc * blk['ls_conv'].astype(F32)
    z = z.at[:, :34, :].add(xc)

    # 2) 35x35 Relational Self-Attention (compute_dtype QKV matmuls, FP32 bias & softmax)
    ua = _ln(blk['ln_attn'], z)
    H = blk['rel_bias'].shape[0]
    dk = D // H
    q = _dense_compute(blk['q'], ua, compute_dtype).reshape(B, N35, H, dk)
    k = _dense_compute(blk['k'], ua, compute_dtype).reshape(B, N35, H, dk)
    v = _dense_compute(blk['v'], ua, compute_dtype).reshape(B, N35, H, dk)
    if 'ln_q' in blk:  # QK-Norm (per head, along dk; FP32 LN)
        q = _ln(blk['ln_q'], q)
        k = _ln(blk['ln_k'], k)

    logits = jnp.einsum('bnhd,bmhd->bhnm', q.astype(compute_dtype), k.astype(compute_dtype), preferred_element_type=F32) / math.sqrt(dk)
    rel_bias = jnp.einsum('nmr,hr->hnm', jnp.asarray(_REL_35_OH_NP), blk['rel_bias'].astype(F32))
    w = jax.nn.softmax(logits + rel_bias[None], axis=-1)  # FP32
    attn_out = jnp.einsum('bhnm,bmhd->bnhd', w.astype(compute_dtype), v.astype(compute_dtype), preferred_element_type=F32).reshape(B, N35, D)
    ao = _dense_compute(blk['o'], attn_out, compute_dtype)
    if 'ls_attn' in blk:
        ao = ao * blk['ls_attn'].astype(F32)
    z = z + ao

    # 3) SwiGLU FFN
    uf = _ln(blk['ln_ffn'], z)
    ff = _dense_compute(
        blk['w_down'],
        jax.nn.silu(_dense_compute(blk['w_gate'], uf, compute_dtype)) * _dense_compute(blk['w_up'], uf, compute_dtype),
        compute_dtype,
    )
    if 'ls_ffn' in blk:
        ff = ff * blk['ls_ffn'].astype(F32)
    return z + ff


def actor_trunk_v7(p: dict, tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid, compute_dtype=BF16):
    """Full v7 forward pass returning ``(logits, v_pub, h, x, z_ten, z_deal, aux_out)`` (all FP32)."""
    tf = tile_feat.astype(F32)
    gf = glob_feat.astype(F32)
    B = tf.shape[0]

    r_out = river_attention(p['river_attn'], tf, tok_feat, tok_tile_id, tok_valid)
    x_in = jnp.concatenate([tf, r_out], axis=-1)
    x = jax.nn.silu(_suit_conv_apply(p['stem'], x_in, compute_dtype))  # (B, 34, D)
    g_tok = jax.nn.silu(_dense_compute(p['glob_in'], gf, compute_dtype))[:, None, :]  # (B, 1, D)
    z = jnp.concatenate([x, g_tok], axis=1)  # (B, 35, D)
    if 'ln_stem' in p:  # stem LN -> residual stream enters v7_blocks at rms ~1 (absent in legacy ckpts)
        z = _ln(p['ln_stem'], z)

    for blk in p['v7_blocks']:
        z = _v7_block_apply(blk, z, compute_dtype)

    zn = _ln(p['ln_out'], z)
    x = zn[:, :34, :]  # (B, 34, D)
    g_out = zn[:, 34, :]  # (B, D)

    h = jnp.tanh(_dense_compute(p['fc'], jnp.concatenate([x.mean(1), x.max(1), g_out], axis=-1), compute_dtype))
    h = _ln(p['ln_h'], h)  # (B, hidden)

    z_ten, z_deal = aux_def_apply_v2(p['aux_def'], h, x)
    p_ten = jax.lax.stop_gradient(jax.nn.sigmoid(z_ten))  # (B, 3)
    p_deal = jax.lax.stop_gradient(jax.nn.sigmoid(z_deal))  # (B, 34)
    max_ten = jnp.max(p_ten, axis=-1, keepdims=True)  # (B, 1)
    deal_centered = p_deal - jnp.mean(p_deal, axis=-1, keepdims=True)  # (B, 34)
    tile_def_feat = jnp.stack([p_deal, p_deal * max_ten, deal_centered], axis=-1)  # (B, 34, 3)

    # Global-conditioned per-tile heads (0..33 discard, 34..36 red5, 37..70 ankan/kakan)
    h_rep = jnp.broadcast_to(h[:, None, :], (B, NUM_TILE_TYPES, h.shape[-1]))
    th = _dense_fp32(p['tile_head'], jnp.concatenate([x, h_rep], axis=-1)) + _dense_fp32(p['def_tile_gate'], tile_def_feat)
    disc_l = th[:, :, 0]
    red_l = disc_l[:, jnp.array([4, 13, 22])] + th[:, jnp.array([4, 13, 22]), 1]
    kan_l = th[:, :, 2]

    # Masked directed within-suit target_pool (Opus A2)
    tgt_oh = tf[:, :, TC_TARGET]  # (B, 34)
    has_tgt = (tgt_oh.sum(axis=1, keepdims=True) > 0.5).astype(F32)  # (B, 1)
    x_tgt = jnp.einsum('bt,btd->bd', tgt_oh, x)
    x_m2 = jnp.einsum('bt,tu,bud->bd', tgt_oh, jnp.asarray(_MAT_M2_NP), x)
    x_m1 = jnp.einsum('bt,tu,bud->bd', tgt_oh, jnp.asarray(_MAT_M1_NP), x)
    x_p1 = jnp.einsum('bt,tu,bud->bd', tgt_oh, jnp.asarray(_MAT_P1_NP), x)
    x_p2 = jnp.einsum('bt,tu,bud->bd', tgt_oh, jnp.asarray(_MAT_P2_NP), x)
    tgt_raw = jnp.concatenate([x_tgt, x_m2, x_m1, x_p1, x_p2], axis=-1)
    tgt_feat = jax.nn.silu(_dense_fp32(p['target_proj'], tgt_raw)) * has_tgt

    non_tile = _dense_fp32(p['pi'], jnp.concatenate([h, tgt_feat], axis=-1))
    logits = jnp.concatenate([disc_l, red_l, kan_l, non_tile], axis=-1)
    v_pub = _dense_fp32(p['vpub'], h)[:, 0]
    aux_out = _dense_fp32(p['aux_outcome_out'], jax.nn.silu(_dense_fp32(p['aux_outcome_h'], h)))
    return logits, v_pub, h, x, z_ten, z_deal, aux_out


def actor_apply_v7(p: dict, tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid, compute_dtype=BF16):
    logits, v_pub, h, _, _, _, _ = actor_trunk_v7(
        p, tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid, compute_dtype=compute_dtype
    )
    return logits, v_pub, h
