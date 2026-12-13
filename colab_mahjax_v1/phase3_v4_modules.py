"""Phase 3 (Arm B++ v4) building blocks:
  1. Actor v4 (aux_def integrated into actor_params with stop_gradient residual policy gates)
     - 100% public-only (zero test-time leakage), mathematically 18x-equivariant (max|diff| == 0.0).
  2. Tile-Structured 18x-Invariant Privileged Critic (tile_critic_apply)
     - Aligns per-tile actor representation stop_gradient(x) (34, D) with per-tile privileged state
       [opp_hand(3), opp_can_win(3), live_wall(1)] -> 2-layer tile MLP -> mean/max pool -> concat(h, sp_glob) -> V_priv.
  3. Pure-JAX zero-base Rule-Based Defensive Anchor (defensive_shanten_logits)
     - Reads only public obs (tf, gf, mask): betaori (genbutsu -> suji -> kabe -> honors) vs opponent riichi when
       non-tenpai; clean shanten/ukeire offense otherwise. Zero human logs, zero external models.
  4. Safe Bucketed Advantage Normalization (bucket_normalize_safe)
     - Floors per-bucket std by global std so rare call/riichi buckets never amplify noise to SD=1.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from mahjax.common.action import Action

from fast_mahjax import (
    FAST_GLOB_DIM,
    FAST_TILE_CHANNELS,
    GC_RIICHI,
    PC_DECK,
    PC_OPP_CAN_WIN,
    PC_OPP_FAN,
    PC_OPP_HAND,
    TC_DORA,
    TC_GENBUTSU,
    TC_NO_CHANCE,
    TC_ONE_CHANCE,
    TC_PASSED_AFTER_RIICHI,
    TC_SEEN,
    TC_SUJI_SAFE,
    TC_UKEIRE,
)

from fast_mahjax import GC_CUR_SHANTEN, TC_MIN_SHANTEN_DISCARD  # noqa: E402

TC_MIN_SHANTEN = TC_MIN_SHANTEN_DISCARD  # named in fast_mahjax (was FAST_TILE_CHANNELS + 1)
GC_SHANTEN = GC_CUR_SHANTEN  # named in fast_mahjax (was FAST_GLOB_DIM, equal only by coincidence of layout)
assert (TC_MIN_SHANTEN, GC_SHANTEN) == (19, 43), (TC_MIN_SHANTEN, GC_SHANTEN)
from phase2_ab_trainer import (
    F16,
    F32,
    _dense16,
    _dense_init,
    _gelu,
    _ln,
    _ln_init,
)
from phase2d_arm_bplusplus_v2 import (
    ATTN_DK,
    ATTN_HEADS,
    N_NON_TILE_ACTIONS,
    _RED_ROWS,
    aux_def_apply_v2,
    init_actor_v2,
    init_aux_def_v2,
    river_attention,
)
from phase2_ab_trainer import _LEFT_OK, _RIGHT_OK, _tile_conv


def is_v4_actor_params(p) -> bool:
    return isinstance(p, dict) and 'river_attn' in p and 'aux_def' in p and 'def_tile_gate' in p


def init_actor_v4(key, n_tc=42, n_gd=52, d_model=192, n_blocks=8, hidden=384,
                  heads=ATTN_HEADS, d_k=ATTN_DK):
    """Actor v2 + public-only aux_def head + stop_gradient residual policy gates (18x-equivariant)."""
    k_base, k_aux, k_tg, k_pg, k_yg = jax.random.split(key, 5)
    p = init_actor_v2(k_base, n_tc=n_tc, n_gd=n_gd, d_model=d_model, n_blocks=n_blocks,
                      hidden=hidden, heads=heads, d_k=d_k)
    p['aux_def'] = init_aux_def_v2(k_aux, hidden=hidden, d_model=d_model)
    # Zero/tiny-init residual gates so initial policy starts clean and smoothly incorporates calibrated danger
    # Per-tile danger features (3): [p_deal, p_deal * max_ten, p_deal - mean(p_deal)] -> 3 (discard, self-kan, red-delta)
    p['def_tile_gate'] = _dense_init(k_tg, 3, 3, scale=0.01)
    # Global tenpai features (4): [p_ten_r, p_ten_a, p_ten_l, max(p_ten)] -> 16 non-tile actions (calls/riichi/pass)
    p['def_pi_gate'] = _dense_init(k_pg, 4, N_NON_TILE_ACTIONS, scale=0.01)
    # Global tenpai features (4) -> 3 action-type offsets [discard, red-discard, self-kan]
    p['def_type_gate'] = _dense_init(k_yg, 4, 3, scale=0.01)
    return p


_HALF_ACT_DTYPES = (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))


def resolve_act_dtype(act_dtype):
    """None / f32 / 'f32' -> None (legacy F32 activations); bf16 / f16 (dtype or 'bf16' / 'f16') -> that dtype."""
    if act_dtype is None:
        return None
    if isinstance(act_dtype, str):
        act_dtype = {'f32': None, 'bf16': jnp.bfloat16, 'f16': jnp.float16}[act_dtype]
        if act_dtype is None:
            return None
    dt = jnp.dtype(act_dtype)
    if dt == jnp.dtype(jnp.float32):
        return None
    if dt not in _HALF_ACT_DTYPES:
        raise ValueError(f'act_dtype must be None, float32, bfloat16 or float16 (got {act_dtype})')
    return dt


def _dense_act(p, x, dt):
    """``x @ w + b``: ``dt`` matmul operands, f32 accumulation, f32 bias add -> f32."""
    return jnp.matmul(x.astype(dt), p['w'].astype(dt), preferred_element_type=F32) + p['b']


def _tile_conv_act(p, x, dt):
    """``_tile_conv`` with ``dt`` operands (same suit-aware k=3 neighbourhood and tap order) -> f32."""
    x = x.astype(dt)
    lo = jnp.asarray(_LEFT_OK, dt)[None, :, None]
    ro = jnp.asarray(_RIGHT_OK, dt)[None, :, None]
    xl = jnp.pad(x[:, :-1], ((0, 0), (1, 0), (0, 0))) * lo  # x[i-1]
    xr = jnp.pad(x[:, 1:], ((0, 0), (0, 1), (0, 0))) * ro  # x[i+1]
    return _dense_act(p, jnp.concatenate([xl, x, xr], axis=-1), dt)


def actor_trunk_v4(p, tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid, act_dtype=None):
    """-> logits (B,87), V_pub (B,), h (B,H), x (B,34,D), z_ten (B,3), z_deal (B,34).
    100% public-only and strictly 18x-equivariant. Auto-dispatches v6 Soft-MoE.

    ``act_dtype`` (Level-2 speedup #2): None / float32 = the legacy F32 residual stream (bit-identical to before).
    bfloat16 / float16: river attention computes in that dtype, and the stem + ResNet residual stream is kept in it
    (LayerNorm statistics in f32, matmuls with f32 accumulation + f32 bias, block outputs cast back to act_dtype).
    ``x`` is returned to f32 by ``ln_out``, so h, aux_def, the defensive policy gates, logits and V_pub stay f32.
    No parameter changes: every v4 / v6net / v7-obs checkpoint loads unchanged."""
    dt = resolve_act_dtype(act_dtype)
    if 'moe_router' in p:
        if dt is not None:
            raise ValueError('actor_trunk_v4: act_dtype is not supported for v6 Soft-MoE actors')
        from phase3_moe_modules import actor_trunk_v6_moe
        return actor_trunk_v6_moe(p, tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid)[:6]
    if dt is None:  # legacy F32 activations (unchanged code path)
        a = river_attention(p['river_attn'], tile_feat, tok_feat, tok_tile_id, tok_valid)
        xin = jnp.concatenate([tile_feat.astype(F32), a], axis=-1)
        x = _tile_conv(p['stem'], xin) + _dense16(p['glob_in'], glob_feat)[:, None, :]
        for blk in p['blocks']:
            y = _tile_conv(blk['c1'], _gelu(_ln(blk['ln1'], x)))
            y = _tile_conv(blk['c2'], _gelu(_ln(blk['ln2'], y)))
            x = x + y
    else:
        a = river_attention(p['river_attn'], tile_feat, tok_feat, tok_tile_id, tok_valid, compute_dtype=dt)
        xin = jnp.concatenate([tile_feat.astype(F32), a], axis=-1)
        x = (_tile_conv_act(p['stem'], xin, dt) + _dense_act(p['glob_in'], glob_feat, dt)[:, None, :]).astype(dt)
        for blk in p['blocks']:
            y = _tile_conv_act(blk['c1'], _gelu(_ln(blk['ln1'], x).astype(dt)), dt).astype(dt)
            y = _tile_conv_act(blk['c2'], _gelu(_ln(blk['ln2'], y).astype(dt)), dt).astype(dt)
            x = x + y
    x = _ln(p['ln_out'], x)  # (B,34,D) f32 (_ln computes in f32)
    g = _gelu(_dense16(p['glob_mlp'], glob_feat))
    h = _gelu(_ln(p['ln_h'], _dense16(p['fc'], jnp.concatenate([x.mean(1), x.max(1), g], axis=-1))))

    # Public-only defense predictions (trained via aux_def BCE; fed to policy with stop_gradient)
    z_ten, z_deal = aux_def_apply_v2(p['aux_def'], h, x)  # (B,3), (B,34)
    p_ten = jax.lax.stop_gradient(jax.nn.sigmoid(z_ten))  # (B,3) 18x-invariant
    p_deal = jax.lax.stop_gradient(jax.nn.sigmoid(z_deal))  # (B,34) 18x-equivariant
    max_ten = jnp.max(p_ten, axis=-1, keepdims=True)  # (B,1) 18x-invariant
    ten_feat = jnp.concatenate([p_ten, max_ten], axis=-1)  # (B,4) 18x-invariant
    deal_centered = p_deal - jnp.mean(p_deal, axis=-1, keepdims=True)  # (B,34) 18x-equivariant
    tile_def_feat = jnp.stack([p_deal, p_deal * max_ten, deal_centered], axis=-1)  # (B,34,3) 18x-equivariant

    tl = (x @ p['tile_head']['w'] + p['tile_head']['b']) + (
        tile_def_feat @ p['def_tile_gate']['w'] + p['def_tile_gate']['b'])  # (B,34,3)
    th = (h @ p['type_head']['w'] + p['type_head']['b']) + (
        ten_feat @ p['def_type_gate']['w'] + p['def_type_gate']['b'])  # (B,3)
    rest = (h @ p['pi']['w'] + p['pi']['b']) + (
        ten_feat @ p['def_pi_gate']['w'] + p['def_pi_gate']['b'])  # (B,16)

    red = tl[:, _RED_ROWS, 0] + tl[:, _RED_ROWS, 2] + p['red_bias'][0] + th[:, 1:2]
    logits = jnp.concatenate([tl[..., 0] + th[:, 0:1], red, tl[..., 1] + th[:, 2:3], rest], axis=-1)
    v_pub = (h @ p['vpub']['w'] + p['vpub']['b'])[:, 0]
    return logits, v_pub, h, x, z_ten, z_deal


# ======================================================================================
# 1b. Exact zero-extension warm start: v4 actor (v6net) trained on obs v6 -> obs v7
# ======================================================================================
V6_OBS_DIMS = (42, 68)  # (FAST_TILE_CHANNELS_V6, FAST_GLOB_DIM_V6)
V7_OBS_DIMS = (63, 76)  # (FAST_TILE_CHANNELS_V7, FAST_GLOB_DIM_V7)


def upgrade_v4_actor_v6_to_v7(raw_actor, ref_actor):
    """Zero-extend a v4 actor (``v6net``) trained on obs v6 (42 tile ch / 68 glob dims) to obs v7 (63 / 76).

    obs v7 is a strict PREFIX extension of obs v6 (``tile_v7[..., :42] == tile_v6`` and ``glob_v7[:68] == glob_v6``
    bit-identically, check_fast_observe_v7.py), so appending exactly-zero weights for the 21 new tile channels and
    the 8 new glob dims reproduces the parent's forward pass. ``actor_trunk_v4`` reads the observation ONLY through:

      * ``river_attn.q.w``  (n_tc, H*dk):            query of the river cross-attention on tile_feat
                                                      -> rows [42:63] are zero.
      * ``stem.w``          (3*(n_tc + H*dk), D):    suit-aware k=3 ``_tile_conv`` over
                                                      ``xin = concat([tile_feat (n_tc), river_attn_out (H*dk)])``;
                                                      ``_tile_conv`` concatenates the taps ``[left, center, right]``,
                                                      so the rows are 3 blocks of ``[tile (n_tc) | attn (H*dk)]``.
                                                      The zero rows go INSIDE each tap, between its 42 old tile rows
                                                      and its H*dk attention rows (NOT appended at the end).
      * ``glob_in.w``       (n_gd, D)  and ``glob_mlp.w`` (n_gd, hidden): rows [68:76] are zero.

    Every other leaf (blocks, heads, aux_def, defensive gates, biases, LayerNorms, k / v / o / rel_bias) has no
    n_tc / n_gd dependence and is copied unchanged; this is verified leaf by leaf against ``ref_actor`` (a freshly
    initialised v4 actor for obs v7 with the same d_model / blocks / hidden / heads / d_k), so any unexpected shape
    difference raises instead of being padded. Returns a new tree of numpy arrays (parent dtype) whose structure and
    shapes equal ``ref_actor``'s (callers still pass it through ``match_resume_tree``).

    Raises ``ValueError`` for non-v4 actors (actor v2 without aux_def, v6 Soft-MoE, v7 Tile-Transformer, oracle
    checkpoints) or when the source / target obs dims are not exactly v6 (42, 68) -> v7 (63, 76).
    """
    import numpy as np
    from fast_mahjax import FAST_GLOB_DIM_V6, FAST_GLOB_DIM_V7, FAST_TILE_CHANNELS_V6, FAST_TILE_CHANNELS_V7
    from phase2d_arm_bplusplus_v2 import attn_obs_dims_of

    assert (FAST_TILE_CHANNELS_V6, FAST_GLOB_DIM_V6) == V6_OBS_DIMS, (FAST_TILE_CHANNELS_V6, FAST_GLOB_DIM_V6)
    assert (FAST_TILE_CHANNELS_V7, FAST_GLOB_DIM_V7) == V7_OBS_DIMS, (FAST_TILE_CHANNELS_V7, FAST_GLOB_DIM_V7)
    for name, p in (('source', raw_actor), ('target', ref_actor)):
        if not is_v4_actor_params(p):
            raise ValueError(f'upgrade_v4_actor_v6_to_v7: {name} actor is not a v4 actor (needs river_attn + aux_def + '
                             f'def_tile_gate)')
        if 'moe_router' in p or 'moe_experts' in p:
            raise ValueError(f'upgrade_v4_actor_v6_to_v7: {name} actor is a v6 Soft-MoE actor (router LayerNorm spans '
                             f'the glob dims, zero extension would not be exact)')
        if 'v7_blocks' in p or 'target_proj' in p:
            raise ValueError(f'upgrade_v4_actor_v6_to_v7: {name} actor is a v7 Tile-Transformer, not a v4 actor')
        if any('oracle' in str(k).lower() for k in p):
            raise ValueError(f'upgrade_v4_actor_v6_to_v7: {name} actor is an OMNISCIENT oracle checkpoint')
    src_dims, dst_dims = attn_obs_dims_of(raw_actor), attn_obs_dims_of(ref_actor)
    if src_dims != V6_OBS_DIMS:
        raise ValueError(f'upgrade_v4_actor_v6_to_v7: source actor obs dims {src_dims} != v6 {V6_OBS_DIMS}')
    if dst_dims != V7_OBS_DIMS:
        raise ValueError(f'upgrade_v4_actor_v6_to_v7: target actor obs dims {dst_dims} != v7 {V7_OBS_DIMS}')
    (tc0, gd0), (tc1, gd1) = src_dims, dst_dims
    hd = int(np.shape(raw_actor['river_attn']['o']['w'])[1])  # river attention width H*dk (stem input per tap)
    if int(np.shape(ref_actor['river_attn']['o']['w'])[1]) != hd:
        raise ValueError(f'upgrade_v4_actor_v6_to_v7: river attention width differs (source {hd}, target '
                         f'{int(np.shape(ref_actor["river_attn"]["o"]["w"])[1])}); pass the parent arch flags')

    def zero_rows(w, at, n):
        w = np.asarray(w)
        return np.concatenate([w[:at], np.zeros((n,) + w.shape[1:], w.dtype), w[at:]], axis=0)

    def stem_w(w):
        w = np.asarray(w)
        c0, c1 = tc0 + hd, tc1 + hd
        if w.shape[0] != 3 * c0:
            raise ValueError(f'upgrade_v4_actor_v6_to_v7: stem.w has {w.shape[0]} rows, expected 3*({tc0}+{hd})')
        # tap t (0 = left, 1 = centre, 2 = right): [tile tc0 | ZERO tc1-tc0 | attn hd]
        out = np.concatenate([zero_rows(w[t * c0:(t + 1) * c0], tc0, tc1 - tc0) for t in range(3)], axis=0)
        assert out.shape[0] == 3 * c1, out.shape
        return out

    rules = {
        ('stem', 'w'): stem_w,
        ('river_attn', 'q', 'w'): lambda w: zero_rows(w, tc0, tc1 - tc0),
        ('glob_in', 'w'): lambda w: zero_rows(w, gd0, gd1 - gd0),
        ('glob_mlp', 'w'): lambda w: zero_rows(w, gd0, gd1 - gd0),
    }

    def key_tuple(path):
        return tuple(getattr(k, 'key', getattr(k, 'idx', k)) for k in path)

    src_flat, src_def = jax.tree_util.tree_flatten_with_path(raw_actor)
    ref_flat, ref_def = jax.tree_util.tree_flatten_with_path(ref_actor)
    if src_def != ref_def:
        raise ValueError(f'upgrade_v4_actor_v6_to_v7: tree structure mismatch (pass the parent arch flags)\n'
                         f'  source {src_def}\n  target {ref_def}')
    leaves, touched = [], []
    for (path, g), (_, r) in zip(src_flat, ref_flat):
        kt = key_tuple(path)
        g = np.asarray(g)
        if kt in rules:
            g = rules[kt](g)
            touched.append(kt)
        if tuple(g.shape) != tuple(np.shape(r)):
            raise ValueError(f'upgrade_v4_actor_v6_to_v7: leaf {jax.tree_util.keystr(path)} shape {g.shape} != target '
                             f'{tuple(np.shape(r))} (only stem / river_attn.q / glob_in / glob_mlp may change)')
        leaves.append(g)
    if sorted(touched) != sorted(rules):
        raise ValueError(f'upgrade_v4_actor_v6_to_v7: expected to extend {sorted(rules)}, found {sorted(touched)}')
    return jax.tree_util.tree_unflatten(src_def, leaves)


def actor_apply_v4(actor_params, tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid, act_dtype=None):
    """PUBLIC-ONLY actor v4. Same signature as actor_apply_v2 -> (logits, V_pub, h). ``act_dtype``: see
    ``actor_trunk_v4`` (None = legacy F32)."""
    unbatched = tile_feat.ndim == 2
    if unbatched:
        tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid = (
            z[None] for z in (tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid))
    logits, v, h, _, _, _ = actor_trunk_v4(actor_params, tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid,
                                           act_dtype=act_dtype)
    if unbatched:
        return logits[0], v[0], h[0]
    return logits, v, h


# ======================================================================================
# 2. Tile-Structured 18x-Invariant Privileged Critic (training-only)
# ======================================================================================
PRIV_TILE_CH = 7  # opp_hand(3) + opp_can_win(3) + live_wall(1)
PRIV_GLOB_DIM = 6  # opp_fan(3, 2)


def split_priv_tile_glob(s_priv):
    """s_priv (B, 244) -> sp_tile (B, 34, 7) [18x-equivariant], sp_glob (B, 6) [18x-invariant]."""
    B = s_priv.shape[0]
    opp_hand = jnp.swapaxes(s_priv[:, PC_OPP_HAND:PC_OPP_HAND + 3 * 34].reshape(B, 3, 34), 1, 2)  # (B,34,3)
    opp_win = jnp.swapaxes(s_priv[:, PC_OPP_CAN_WIN:PC_OPP_CAN_WIN + 3 * 34].reshape(B, 3, 34), 1, 2)  # (B,34,3)
    deck = s_priv[:, PC_DECK:PC_DECK + 34, None]  # (B,34,1)
    sp_tile = jnp.concatenate([opp_hand, opp_win, deck], axis=-1)  # (B,34,7)
    sp_glob = s_priv[:, PC_OPP_FAN:PC_OPP_FAN + 6]  # (B,6)
    return sp_tile, sp_glob


def init_tile_critic(key, hidden=384, d_model=192, tile_w=128, width=256, oc_tile_ch=0, oc_glob_dim=0):
    """Exact 18x-invariant Privileged Critic aligning actor tile repr x (34,D) with sp_tile (34,7).

    ``oc_tile_ch`` / ``oc_glob_dim`` > 0 (--use-omniscient-critic): the per-tile input also takes the oracle tile
    channels ``oc_tf`` (34, oc_tile_ch) and the global input the oracle glob dims ``oc_gf`` (oc_glob_dim,). The
    default 0 / 0 tree is the pre-existing one (same keys, shapes and PRNG draws)."""
    ks = jax.random.split(key, 6)
    n_glob = hidden + 2 * tile_w + PRIV_GLOB_DIM + int(oc_glob_dim)
    return {
        't1': _dense_init(ks[0], d_model + PRIV_TILE_CH + int(oc_tile_ch), tile_w),
        't2': _dense_init(ks[1], tile_w, tile_w),
        'ln_t': _ln_init(tile_w),
        'ln_c': _ln_init(n_glob),
        'fc1': _dense_init(ks[2], n_glob, width),
        'fc2': _dense_init(ks[3], width, width),
        'out': _dense_init(ks[4], width, 1, scale=0.01),
    }


def is_tile_critic_params(cp) -> bool:
    return isinstance(cp, dict) and 't1' in cp and 't2' in cp and 'fc1' in cp


def tile_critic_oc_dims(cp, d_model, hidden):
    """(oc_tile_ch, oc_glob_dim) a tile-critic tree was built for (read from its shapes; 0 / 0 = legacy)."""
    tile_w = int(cp['t2']['w'].shape[0])
    return (int(cp['t1']['w'].shape[0]) - int(d_model) - PRIV_TILE_CH,
            int(cp['fc1']['w'].shape[0]) - int(hidden) - 2 * tile_w - PRIV_GLOB_DIM)


def tile_critic_apply(cp, h, x, s_priv, oc_tf=None, oc_gf=None):
    """V_priv(stop_grad(h), stop_grad(x), s_priv[, oc_tf, oc_gf]) -> (B,) f32. Strictly 18x-invariant.

    h / x are stop_gradient-ed HERE as well (idempotent with the trainer's own stop_gradient), so no critic loss
    -- in particular nothing coming from the training-only oracle inputs ``oc_tf`` (B,34,C_oc) [18x-equivariant] /
    ``oc_gf`` (B,G_oc) [18x-invariant] -- can ever reach the actor parameters. ``oc_*`` must be given iff the tree
    was built with oc_tile_ch / oc_glob_dim > 0 (shape-checked)."""
    h, x = jax.lax.stop_gradient(h), jax.lax.stop_gradient(x)
    n_oc_t, n_oc_g = tile_critic_oc_dims(cp, x.shape[-1], h.shape[-1])
    got_t = 0 if oc_tf is None else int(oc_tf.shape[-1])
    got_g = 0 if oc_gf is None else int(oc_gf.shape[-1])
    assert (got_t, got_g) == (n_oc_t, n_oc_g), (
        f'tile critic built for oracle critic inputs ({n_oc_t}, {n_oc_g}) but got ({got_t}, {got_g})')
    sp_tile, sp_glob = split_priv_tile_glob(s_priv)
    t_parts = [x.astype(F32), sp_tile.astype(F32)]
    if n_oc_t > 0:
        t_parts.append(oc_tf.astype(F32))
    tx = jnp.concatenate(t_parts, axis=-1)  # (B,34,D+7[+C_oc])
    tz = _gelu(_dense16(cp['t1'], tx))
    tz = _ln(cp['ln_t'], _gelu(_dense16(cp['t2'], tz)))  # (B,34,tile_w)
    pooled = jnp.concatenate([tz.mean(1), tz.max(1)], axis=-1)  # (B, 2*tile_w) 18x-invariant
    g_parts = [h.astype(F32), pooled, sp_glob.astype(F32)]
    if n_oc_g > 0:
        g_parts.append(oc_gf.astype(F32))
    inp = _ln(cp['ln_c'], jnp.concatenate(g_parts, axis=-1))
    c = _gelu(_dense16(cp['fc1'], inp))
    c = _gelu(_dense16(cp['fc2'], c))
    return (c @ cp['out']['w'] + cp['out']['b'])[:, 0]


# ======================================================================================
# 3. Pure-JAX Rule-Based Defensive Anchor Bot (100% Zero-Base, Zero Human Logs)
# ======================================================================================
_CENTRAL_MASK = jnp.array(
    [0, 0, 0, 1, 1, 1, 0, 0, 0] * 3 + [0] * 7, dtype=F32
)  # 4, 5, 6 in each suit
_HONOR_MASK = jnp.array([0] * 27 + [1] * 7, dtype=F32)
_TERM_MASK = jnp.array([1, 0, 0, 0, 0, 0, 0, 0, 1] * 3 + [0] * 7, dtype=F32)
_RED_TYPE_IDX = jnp.array([4, 13, 22], dtype=jnp.int32)


def defensive_shanten_logits(tf, gf, mask):
    """Pure-JAX zero-base defensive shanten anchor.
    Inputs: tf (B, 34, 42), gf (B, 52), mask (B, 87).
    Returns: logits (B, 87) f32 (caller applies masked_logits / argmax or categorical).

    Behavior:
      - Always takes RON / TSUMO if legal.
      - If >=1 opponent is in riichi AND own shanten >= 1 (not tenpai):
          BETAORI (full fold): always PASS calls, discard genbutsu against all riichi opps >
          suji against all riichi opps > no-chance > seen>=3 honors/terminals > one-chance > avoid dora/central.
      - Otherwise (no opp riichi OR own tenpai):
          Clean closed-hand offense: declare RIICHI when legal, PASS calls, discard min-shanten + max-ukeire
          (preserving dora and red fives).
    """
    B = tf.shape[0]
    opp_r = gf[:, GC_RIICHI + 1:GC_RIICHI + 4] > 0.5  # (B, 3)
    any_opp_r = opp_r.any(-1)  # (B,)
    cur_shanten = jnp.round(gf[:, GC_SHANTEN] * 8.0)  # (B,)
    should_fold = any_opp_r & (cur_shanten >= 1.0)  # (B,)

    # ---- Defense tile scores (B, 34) ----
    gen_or_pass = (tf[:, :, TC_GENBUTSU:TC_GENBUTSU + 3] > 0.5) | (
        tf[:, :, TC_PASSED_AFTER_RIICHI:TC_PASSED_AFTER_RIICHI + 3] > 0.5)  # (B, 34, 3)
    # Safe against EVERY riichi opponent (non-riichi opponents treated as True)
    safe_all_r = jnp.where(opp_r[:, None, :], gen_or_pass, True).all(-1).astype(F32)  # (B, 34)
    suji_all_r = jnp.where(opp_r[:, None, :], tf[:, :, TC_SUJI_SAFE:TC_SUJI_SAFE + 3] > 0.5, True).all(-1).astype(F32)
    no_ch = tf[:, :, TC_NO_CHANCE]
    one_ch = tf[:, :, TC_ONE_CHANCE]
    seen_ge3 = (tf[:, :, TC_SEEN] >= 0.74).astype(F32)
    dora = tf[:, :, TC_DORA]

    def_score = (
        100.0 * safe_all_r
        + 22.0 * suji_all_r
        + 14.0 * no_ch
        + 6.0 * one_ch
        + 9.0 * seen_ge3 * (_HONOR_MASK[None, :] + 0.6 * _TERM_MASK[None, :])
        + 4.0 * _HONOR_MASK[None, :]
        - 8.0 * dora
        - 3.0 * _CENTRAL_MASK[None, :]
    )  # (B, 34)

    # ---- Offense tile scores (B, 34) ----
    min_sh = tf[:, :, TC_MIN_SHANTEN]
    ukeire = tf[:, :, TC_UKEIRE]
    off_score = (
        25.0 * min_sh
        + 15.0 * ukeire
        - 2.5 * dora
        - 1.0 * _CENTRAL_MASK[None, :] * (1.0 - min_sh)
    )  # (B, 34)

    tile_score = jnp.where(should_fold[:, None], def_score, off_score)  # (B, 34)
    # Red-5 discard (actions 34..36): slightly lower than normal 5 so we keep red 5 when both held
    red_score = tile_score[:, _RED_TYPE_IDX] - 2.0  # (B, 3)

    logits = jnp.full((B, 87), -20.0, dtype=F32)
    logits = logits.at[:, 0:34].set(tile_score)
    logits = logits.at[:, 34:37].set(red_score)
    # TSUMOGIRI (action 72): give neutral score slightly below best discard unless forced
    logits = logits.at[:, int(Action.TSUMOGIRI)].set(-5.0)
    # PASS (action 79): high score on call nodes (never reckless calls)
    logits = logits.at[:, int(Action.PASS)].set(10.0)
    # RIICHI (action 73): declare when not folding (and we are tenpai)
    logits = logits.at[:, int(Action.RIICHI)].set(jnp.where(should_fold, -10.0, 60.0))
    # RON / TSUMO: always highest priority
    logits = logits.at[:, int(Action.RON)].set(200.0)
    logits = logits.at[:, int(Action.TSUMO)].set(200.0)
    return logits


# ======================================================================================
# 4. Safe Bucketed Advantage Normalization (Global SD Floor)
# ======================================================================================
def bucket_normalize_safe(adv, w, bucket, min_samples=16.0, sd_floor_global=True):
    """Per-bucket advantage normalization with optional global SD floor.
    Prevents rare call/riichi buckets with small true signal from amplifying noise to SD=1.
    """
    wsum = jnp.maximum(w.sum(), 1.0)
    g_mu = (w * adv).sum() / wsum
    g_sd = jnp.sqrt((w * jnp.square(adv - g_mu)).sum() / wsum)
    out = jnp.zeros_like(adv)
    stats = {'adv_raw_std': g_sd}
    names = ('discard', 'call', 'win_riichi')
    for b_id, name in enumerate(names):
        wb = w * (bucket == b_id).astype(F32)
        cnt = wb.sum()
        use_own = cnt >= min_samples
        cnt_safe = jnp.maximum(cnt, 1.0)
        b_mu = (wb * adv).sum() / cnt_safe
        b_sd = jnp.sqrt((wb * jnp.square(adv - b_mu)).sum() / cnt_safe)
        mu = jnp.where(use_own, b_mu, g_mu)
        sd_raw = jnp.where(use_own, b_sd, g_sd)
        sd = jnp.maximum(sd_raw, g_sd) if sd_floor_global else sd_raw
        out = jnp.where(bucket == b_id, (adv - mu) / (sd + 1e-8), out)
        stats[f'bkt_{name}_frac'] = cnt / wsum
        stats[f'bkt_{name}_std'] = b_sd
        stats[f'bkt_{name}_own'] = use_own.astype(F32)
    return out, stats
