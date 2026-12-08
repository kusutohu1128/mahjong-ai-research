"""Phase 2: equal-GPU-time A/B/C trainer + seed-clustered Duplicate evaluator (pure JAX).

Arms (same network, same optimiser, same wall-clock budget; JIT compile + eval time excluded):
  A  half_ppo_pub         round_mode='half', Tenhou rank reward [1, .5, 0, -1.5] at hanchan end,
                          per-player GAE (gamma=0.999, lam=0.95), public critic V_pub(h).
  B  single_grp_priv      round_mode='single' + init_single_with_context (contexts sampled from a
                          zero-base self-play hanchan buffer), zero-base GRP (trained online on the
                          same buffer), potential reward GRP(after) - GRP(before) on absolute
                          st.round_state.score, per-player GAE with privileged critic V_priv(h, s_priv).
  C  single_grp_priv_crn  B + truncated Gumbel-Top-k CRN branching (K actions x N decisions, shared
                          deck + (seat, seat_decision_count)-folded policy RNG, V_priv bootstrap) and
                          the Gumbel policy-improvement loss KL(softmax(logits + sigma(Q_hat)) || pi).

Leakage guarantee: ``actor_apply(actor_params, tile_feat, glob_feat)`` never sees s_priv. The
privileged critic lives in a separate parameter tree / optimiser and receives
``stop_gradient(h)``, so no actor gradient ever depends on s_priv.

Mixed precision (T4, no bf16): trunk matmuls in float16 with float32 accumulation
(``preferred_element_type``) + dynamic loss scaling; LayerNorm, logits, log_softmax, PPO ratio/KL,
GAE, GRP and CRN Q-differences are float32.

Usage (Colab, fast_mahjax.py + mahjax_ppo_v1.py next to this file or in /content):
    python phase2_ab_trainer.py --arm C --train-seconds 600 --eval-seeds 64 \
        --v2-params /content/v2_ppgae_params.pkl --out-dir /content/out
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
import optax
import mahjax
from mahjax.common import logic as mj_logic

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), '/content'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fast_mahjax import (  # noqa: E402
    FAST_GLOB_DIM,
    FAST_TILE_CHANNELS,
    PRIV_DIM,
    fast_observe,
    fast_observe_privileged,
    init_single_with_context,
    step_skip_forced,
)
# NOTE: mahjax_ppo_v1 names these encode_obs / forward_network (= "extract_features" / "forward").
from mahjax_ppo_v1 import encode_obs, forward_network, shanten_greedy_action  # noqa: E402

F32, F16 = jnp.float32, jnp.float16
NUM_ACTIONS = 87
NP = 4
RANK_REWARD = np.array([1.0, 0.5, 0.0, -1.5], np.float32)  # training reward (Tenhou-shaped)
TENHOU_PT = np.array([90.0, 45.0, 0.0, -135.0], np.float32)  # evaluation points
CTX_DIM = 12  # [score x4 (abs), round, honba, kyotaku, dealer, init_wind x4 (abs)]
CTX_SCORE, CTX_ROUND, CTX_HONBA, CTX_KYOTAKU, CTX_DEALER, CTX_INIT_WIND = 0, 4, 5, 6, 7, 8  # offsets written by ctx_of
GRP_IN = 4 + 4 + 4 + 12 + 2  # rotated scores, dealer-rel, own init_wind, round one-hot, honba, kyotaku
MAX_SLOTS = 16  # kyoku-start contexts remembered per side-pool hanchan
ARM_NAMES = {'A': 'half_ppo_pub', 'B': 'single_grp_priv', 'C': 'single_grp_priv_crn'}


# ======================================================================================
# Generic helpers
# ======================================================================================
def tree_where(c, a, b):
    return jax.tree_util.tree_map(
        lambda x, y: jnp.where(c.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), a, b)


def tree_take(t, idx):
    return jax.tree_util.tree_map(lambda x: x[idx], t)


def rank_soft_labels(scores):
    """(..., 4) scores -> (..., 4 players, 4 ranks) float32, ties share their ranks uniformly."""
    s = scores.astype(F32)
    better = (s[..., None, :] > s[..., :, None]).sum(-1)  # [p] = #q with s_q > s_p
    tied = (s[..., None, :] == s[..., :, None]).sum(-1)  # incl. self
    r = jnp.arange(NP)
    m = (r >= better[..., None]) & (r < (better + tied)[..., None])
    return m.astype(F32) / tied[..., None].astype(F32)


def rank_reward(scores):
    return rank_soft_labels(scores) @ jnp.asarray(RANK_REWARD)


def masked_logits(logits, mask):
    return jnp.where(mask, logits.astype(F32), -1e9)


def observe_as(state, p):
    """The same state viewed from seat ``p`` (public obs / priv obs read current_player + mask)."""
    p = jnp.asarray(p, jnp.int32)
    return state.replace(
        current_player=p.astype(state.current_player.dtype),
        legal_action_mask=state.players.legal_action_mask[p],
    )


def kyoku_changed(st, st_n):
    rs, rn = st.round_state, st_n.round_state
    return (~st_n.terminated) & ((rn.round != rs.round) | (rn.honba != rs.honba))


def t_crit_975(df):
    try:
        from scipy.stats import t as _t
        return float(_t.ppf(0.975, df))
    except Exception:  # Cornish-Fisher expansion of Student-t around z
        z = 1.959963985
        return (z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)
                + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3))


# ======================================================================================
# Network: 1D-ResNet actor (public only) + privileged critic (separate params)
# ======================================================================================
_LEFT_OK = np.array([(i < 27) and (i % 9 != 0) for i in range(34)], np.float32)
_RIGHT_OK = np.array([(i < 27) and (i % 9 != 8) for i in range(34)], np.float32)


def _dense_init(key, din, dout, scale=None):
    scale = math.sqrt(2.0 / din) if scale is None else scale
    return {'w': jax.random.normal(key, (din, dout), F32) * scale, 'b': jnp.zeros((dout,), F32)}


def _ln_init(d):
    return {'g': jnp.ones((d,), F32), 'b': jnp.zeros((d,), F32)}


def _ln(p, x, eps=1e-5):
    x = x.astype(F32)
    mu = x.mean(-1, keepdims=True)
    var = jnp.square(x - mu).mean(-1, keepdims=True)
    return (x - mu) * jax.lax.rsqrt(var + eps) * p['g'] + p['b']


def _mm16(x, w):
    """fp16 Tensor-Core matmul with fp32 accumulation/output."""
    return jnp.matmul(x.astype(F16), w.astype(F16), preferred_element_type=F32)


def _dense16(p, x):
    return _mm16(x, p['w']) + p['b']


def _tile_conv(p, x):
    """Suit-aware k=3 conv over the 34 tile rows as one matmul: neighbours only inside a suit."""
    x = x.astype(F16)
    lo = jnp.asarray(_LEFT_OK, F16)[None, :, None]
    ro = jnp.asarray(_RIGHT_OK, F16)[None, :, None]
    xl = jnp.pad(x[:, :-1], ((0, 0), (1, 0), (0, 0))) * lo  # x[i-1]
    xr = jnp.pad(x[:, 1:], ((0, 0), (0, 1), (0, 0))) * ro  # x[i+1]
    return _dense16(p, jnp.concatenate([xl, x, xr], axis=-1))


_gelu = functools.partial(jax.nn.gelu, approximate=True)


def init_actor(key, d_model=128, n_blocks=6, hidden=256):
    ks = jax.random.split(key, 8 + 2 * n_blocks)
    blocks = []
    for i in range(n_blocks):
        blocks.append({
            'ln1': _ln_init(d_model),
            'c1': _dense_init(ks[8 + 2 * i], 3 * d_model, d_model),
            'ln2': _ln_init(d_model),
            'c2': _dense_init(ks[9 + 2 * i], 3 * d_model, d_model, scale=0.1 * math.sqrt(2.0 / (3 * d_model))),
        })
    return {
        'stem': _dense_init(ks[0], 3 * FAST_TILE_CHANNELS, d_model),
        'glob_in': _dense_init(ks[1], FAST_GLOB_DIM, d_model),
        'blocks': blocks,
        'ln_out': _ln_init(d_model),
        'tile_head': _dense_init(ks[2], d_model, 2, scale=0.01),  # [discard, self-kan] per tile
        'red_bias': jnp.zeros((3,), F32),
        'tile_proj': _dense_init(ks[3], d_model, 8),
        'glob_mlp': _dense_init(ks[4], FAST_GLOB_DIM, hidden),
        'fc': _dense_init(ks[5], 34 * 8 + d_model + hidden, hidden),
        'ln_h': _ln_init(hidden),
        'pi': _dense_init(ks[6], hidden, NUM_ACTIONS, scale=0.01),
        'vpub': _dense_init(ks[7], hidden, 1, scale=0.01),
    }


def actor_apply(actor_params, tile_feat, glob_feat):
    """PUBLIC-ONLY actor. (B,34,18),(B,43) -> logits (B,87) f32, V_pub (B,) f32, h (B,H) f32.

    Deliberately has no s_priv argument. Accepts unbatched inputs too.
    """
    p = actor_params
    unbatched = tile_feat.ndim == 2
    if unbatched:
        tile_feat, glob_feat = tile_feat[None], glob_feat[None]
    x = _tile_conv(p['stem'], tile_feat) + _dense16(p['glob_in'], glob_feat)[:, None, :]
    for blk in p['blocks']:
        y = _tile_conv(blk['c1'], _gelu(_ln(blk['ln1'], x)))
        y = _tile_conv(blk['c2'], _gelu(_ln(blk['ln2'], y)))
        x = x + y
    x = _ln(p['ln_out'], x)  # (B,34,D) f32
    tl = x @ p['tile_head']['w'] + p['tile_head']['b']  # fp32 head
    t8 = _gelu(_dense16(p['tile_proj'], x)).reshape((x.shape[0], -1))
    g = _gelu(_dense16(p['glob_mlp'], glob_feat))
    h = _gelu(_ln(p['ln_h'], _dense16(p['fc'], jnp.concatenate([t8, x.mean(1), g], axis=-1))))
    logits = h @ p['pi']['w'] + p['pi']['b']  # fp32
    logits = logits.at[:, 0:34].add(tl[..., 0])
    logits = logits.at[:, 34:37].add(tl[:, jnp.array([4, 13, 22]), 0] + p['red_bias'])
    logits = logits.at[:, 37:71].add(tl[..., 1])
    v_pub = (h @ p['vpub']['w'] + p['vpub']['b'])[:, 0]
    if unbatched:
        return logits[0], v_pub[0], h[0]
    return logits, v_pub, h


def init_critic(key, hidden=256, width=256, oc_tile_ch=0, oc_glob_dim=0):
    """``oc_tile_ch`` / ``oc_glob_dim`` > 0 (phase2d --use-omniscient-critic): priv1 also reads the 18x-invariant
    pooled oracle critic inputs [mean_tiles(oc_tf), max_tiles(oc_tf), oc_gf] (2*oc_tile_ch + oc_glob_dim dims).
    Default 0 / 0 = the pre-existing tree (same keys, shapes and PRNG draws)."""
    ks = jax.random.split(key, 4)
    return {
        'priv1': _dense_init(ks[0], PRIV_DIM + 2 * int(oc_tile_ch) + int(oc_glob_dim), width),
        'priv2': _dense_init(ks[1], width, width),
        'ln_c': _ln_init(hidden + width),
        'fc': _dense_init(ks[2], hidden + width, width),
        'out': _dense_init(ks[3], width, 1, scale=0.01),
    }


def critic_oc_pooled(oc_tf, oc_gf):
    """(B,34,C_oc), (B,G_oc) -> (B, 2*C_oc + G_oc) = [mean_tiles, max_tiles, oc_gf]: exactly 18x-invariant pooling."""
    oc_tf = oc_tf.astype(F32)
    return jnp.concatenate([oc_tf.mean(1), oc_tf.max(1), oc_gf.astype(F32)], axis=-1)


def critic_apply(critic_params, h, s_priv, oc_tf=None, oc_gf=None):
    """V_priv(h, s_priv). Callers pass stop_gradient(h) during training.

    Optional training-only oracle inputs (``oc_tf`` (B,34,C_oc), ``oc_gf`` (B,G_oc)) are pooled with
    ``critic_oc_pooled`` and appended to s_priv; they must be given iff priv1 was built for them (shape-checked).
    ``None`` / ``None`` is bit-identical to the pre-existing critic."""
    p = critic_params
    n_extra = int(p['priv1']['w'].shape[0]) - int(s_priv.shape[-1])
    if oc_tf is None and oc_gf is None:
        assert n_extra == 0, f'critic built for {n_extra} oracle critic input dims but oc_tf / oc_gf were not given'
    else:
        ext = critic_oc_pooled(oc_tf, oc_gf)
        assert int(ext.shape[-1]) == n_extra, (int(ext.shape[-1]), n_extra)
        s_priv = jnp.concatenate([s_priv.astype(F32), ext], axis=-1)
    z = _gelu(_dense16(p['priv1'], s_priv))
    z = _gelu(_dense16(p['priv2'], z))
    c = _gelu(_dense16(p['fc'], _ln(p['ln_c'], jnp.concatenate([h, z], axis=-1))))
    return (c @ p['out']['w'] + p['out']['b'])[:, 0]  # fp32


# ======================================================================================
# Zero-base GRP (game-result predictor) on absolute round_state contexts
# ======================================================================================
def ctx_of(st):
    rs = st.round_state
    return jnp.concatenate([
        rs.score.astype(F32), rs.round.astype(F32)[None], rs.honba.astype(F32)[None],
        rs.kyotaku.astype(F32)[None], rs.dealer.astype(F32)[None], rs.init_wind.astype(F32),
    ])


def grp_features(ctx, p):
    sc = ctx[CTX_SCORE:CTX_SCORE + NP]
    rnd = ctx[CTX_ROUND].astype(jnp.int32)
    dealer = ctx[CTX_DEALER].astype(jnp.int32)
    iw = ctx[CTX_INIT_WIND:CTX_INIT_WIND + NP].astype(jnp.int32)
    order = (jnp.arange(NP) + p) % NP
    return jnp.concatenate([
        (sc[order] - 250.0) / 100.0,
        jax.nn.one_hot((dealer - p) % NP, NP, dtype=F32),
        jax.nn.one_hot(iw[p], NP, dtype=F32),
        jax.nn.one_hot(jnp.clip(rnd, 0, 11), 12, dtype=F32),
        ctx[CTX_HONBA:CTX_HONBA + 1] / 5.0, ctx[CTX_KYOTAKU:CTX_KYOTAKU + 1] / 4.0,
    ])


def init_grp(key, width=128):
    ks = jax.random.split(key, 3)
    return {'l1': _dense_init(ks[0], GRP_IN, width), 'l2': _dense_init(ks[1], width, width),
            'l3': _dense_init(ks[2], width, NP, scale=0.01)}


def grp_logits(gp, x):  # fp32 throughout
    h = _gelu(x @ gp['l1']['w'] + gp['l1']['b'])
    h = _gelu(h @ gp['l2']['w'] + gp['l2']['b'])
    return h @ gp['l3']['w'] + gp['l3']['b']


def grp_value(gp, ctx):
    """ctx (12,) -> (4,) expected rank reward per ABSOLUTE seat."""
    x = jax.vmap(lambda p: grp_features(ctx, p))(jnp.arange(NP))
    return jax.nn.softmax(grp_logits(gp, x), axis=-1) @ jnp.asarray(RANK_REWARD)


def phi_after(gp, st):
    """Potential after a single-mode kyoku ended: exact rank reward if the hanchan would end,
    else GRP of the exact carried-over next context (mahjax's own carry-over rules)."""
    wc = mj_logic._will_dealer_continue(st)
    game_end = mj_logic._is_game_end(st, wc)
    v_end = rank_reward(mj_logic._final_score(st))
    v_cont = grp_value(gp, ctx_of(mj_logic._carry_over(st, wc)))
    return jnp.where(game_end, v_end, v_cont)


# ======================================================================================
# Trainer
# ======================================================================================
def build(args):
    arm = args.arm
    single = arm in ('B', 'C')
    use_crn = arm == 'C'
    B, T = args.num_envs, args.rollout_len
    gamma = args.gamma_single if single else args.gamma_half
    lam = args.gae_lambda

    env_half = mahjax.make('red_4p', round_mode='half', order_points=[0, 0, 0, 0])
    env_single = mahjax.make('red_4p', round_mode='single', order_points=[0, 0, 0, 0])
    env_train = env_single if single else env_half
    step_train = jax.vmap(functools.partial(step_skip_forced, env_train))
    step_half = jax.vmap(functools.partial(step_skip_forced, env_half))
    obs_v = jax.vmap(fast_observe)
    priv_v = jax.vmap(fast_observe_privileged)
    ctx_v = jax.vmap(ctx_of)
    grp_value_v = jax.vmap(grp_value, in_axes=(None, 0))
    phi_after_v = jax.vmap(phi_after, in_axes=(None, 0))
    pool_mult = args.reset_pool_mult if single else 1

    # ---------------- single-mode contextual init ----------------
    def init_single_ctx(key, scores_rel, rnd, honba, kyo):
        d = env_single.init(key).round_state.dealer.astype(jnp.int32)  # same key -> same dealer (CSE'd)
        j = (jnp.arange(NP) - d) % NP  # dealer-relative index of each absolute seat
        st = init_single_with_context(env_single, key, scores_rel[j], rnd, honba, kyo)
        iw = ((rnd + j) % NP).astype(jnp.int8)  # dealer of round r started the game with wind r%4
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
        default = jnp.array([250, 250, 250, 250, 0, 0, 0, 0, 0, 1, 2, 3], F32)
        ctx = jnp.where(nb > 0, ctx, default[None])
        dealer = ctx[:, 7].astype(jnp.int32)
        idx = (dealer[:, None] + jnp.arange(NP)[None]) % NP
        scores_rel = jnp.take_along_axis(ctx[:, 0:4], idx, axis=1).astype(jnp.int32)
        return scores_rel, ctx[:, 4].astype(jnp.int32), ctx[:, 5].astype(jnp.int32), ctx[:, 6].astype(jnp.int32)

    # ---------------- side pool: zero-base half-game self-play for GRP + contexts ----------------
    def init_side(key):
        Bs, G = args.side_envs, args.grp_buffer_games
        st = jax.vmap(env_half.init)(jax.random.split(key, Bs))
        slots = jnp.zeros((Bs, MAX_SLOTS, CTX_DIM), F32).at[:, 0].set(ctx_v(st))
        return {
            'st': st, 'slots': slots, 'nslot': jnp.ones((Bs,), jnp.int32),
            'buf_ctx': jnp.zeros((G, MAX_SLOTS, CTX_DIM), F32), 'buf_nslot': jnp.ones((G,), jnp.int32),
            'buf_lab': jnp.zeros((G, NP, NP), F32), 'count': jnp.zeros((), jnp.int32),
        }

    def side_run(actor_p, side, env_key, pol_key):
        Bs, G = args.side_envs, args.grp_buffer_games
        ar = jnp.arange(Bs)

        def body(c, _):
            sd, ek, pk = c
            st = sd['st']
            ek, k_step, k_rst = jax.random.split(ek, 3)
            pk, k_act = jax.random.split(pk)
            tf, gf = obs_v(st)
            lg, _, _ = actor_apply(actor_p, tf, gf)
            a = jax.random.categorical(k_act, masked_logits(lg, st.legal_action_mask))
            st_n, _ = step_half(st, a, jax.random.split(k_step, Bs))
            done = st_n.terminated
            newk = kyoku_changed(st, st_n) & (sd['nslot'] < MAX_SLOTS)
            si = jnp.clip(sd['nslot'], 0, MAX_SLOTS - 1)
            slots = sd['slots'].at[ar, si].set(jnp.where(newk[:, None], ctx_v(st_n), sd['slots'][ar, si]))
            nslot = sd['nslot'] + newk.astype(jnp.int32)
            labels = jax.vmap(rank_soft_labels)(st_n.round_state.score)  # absolute final score
            wi = (sd['count'] + jnp.cumsum(done.astype(jnp.int32)) - 1) % G
            wi = jnp.where(done, wi, G)  # out of range -> dropped
            buf_ctx = sd['buf_ctx'].at[wi].set(slots, mode='drop')
            buf_nslot = sd['buf_nslot'].at[wi].set(nslot, mode='drop')
            buf_lab = sd['buf_lab'].at[wi].set(labels, mode='drop')
            fresh = jax.vmap(env_half.init)(jax.random.split(k_rst, Bs))
            fresh_slots = jnp.zeros_like(slots).at[:, 0].set(ctx_v(fresh))
            sd = {
                'st': tree_where(done, fresh, st_n),
                'slots': jnp.where(done[:, None, None], fresh_slots, slots),
                'nslot': jnp.where(done, 1, nslot),
                'buf_ctx': buf_ctx, 'buf_nslot': buf_nslot, 'buf_lab': buf_lab,
                'count': sd['count'] + done.sum().astype(jnp.int32),
            }
            return (sd, ek, pk), None

        (side, env_key, pol_key), _ = jax.lax.scan(body, (side, env_key, pol_key), None, length=args.side_steps)
        return side, env_key, pol_key

    # ---------------- GRP training / validation ----------------
    grp_opt = optax.adam(args.grp_lr)

    def _grp_sample(side, key, n, val):
        G = side['buf_nslot'].shape[0]
        nb = jnp.minimum(side['count'], G)
        kg, ks, kp = jax.random.split(key, 3)
        if val:  # games with index % 8 == 0
            g = 8 * jax.random.randint(kg, (n,), 0, jnp.maximum((nb + 7) // 8, 1))
            w = (g < nb).astype(F32)
        else:
            g = jax.random.randint(kg, (n,), 0, jnp.maximum(nb, 1))
            w = ((g % 8 != 0) & (g < nb)).astype(F32)
        g = jnp.clip(g, 0, G - 1)
        s = jnp.clip(jnp.floor(jax.random.uniform(ks, (n,)) * side['buf_nslot'][g]).astype(jnp.int32), 0, MAX_SLOTS - 1)
        p = jax.random.randint(kp, (n,), 0, NP)
        x = jax.vmap(grp_features)(side['buf_ctx'][g, s], p)
        y = side['buf_lab'][g, p]
        return x, y, w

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

    # ---------------- actor / critic forward helpers ----------------
    def values_all_seats(ap, cp, st):
        """(B,4) bootstrap values for every seat from its own viewpoint."""
        vs = []
        for p in range(NP):
            stp = jax.vmap(observe_as, in_axes=(0, None))(st, p)
            tf, gf = obs_v(stp)
            _, vpub, h = actor_apply(ap, tf, gf)
            vs.append(critic_apply(cp, h, priv_v(stp)) if single else vpub)
        return jnp.stack(vs, axis=1)

    # ---------------- Arm C: truncated Gumbel-Top-k CRN branching ----------------
    def crn_branch(ap, cp, gp, st, ctxb, env_key, pol_key):
        M, K, N = args.crn_states, args.crn_k, args.crn_n
        MK = M * K
        tf, gf = obs_v(st)
        mask = st.legal_action_mask
        lg, _, _ = actor_apply(ap, tf, gf)
        ml = masked_logits(lg, mask)
        lp = jax.nn.log_softmax(ml, -1)
        ent = -jnp.where(mask, jnp.exp(lp) * lp, 0.0).sum(-1)
        contested = (mask.sum(-1) >= 2) & (~st.terminated)
        _, idx = jax.lax.top_k(jnp.where(contested, ent, -1.0), M)
        sub = tree_take(st, idx)
        s_ml, s_mask, s_ctxb = ml[idx], mask[idx], ctxb[idx]
        s_tf, s_gf = tf[idx], gf[idx]

        pol_key, kg, kroot = jax.random.split(pol_key, 3)
        env_key, ke = jax.random.split(env_key)
        gs = jnp.where(s_mask, s_ml + jax.random.gumbel(kg, (M, NUM_ACTIONS), F32), -jnp.inf)
        topv, topa = jax.lax.top_k(gs, K)  # Gumbel-Top-k without replacement
        valid = jnp.isfinite(topv)
        rep = jnp.repeat(jnp.arange(M), K)
        st_b = tree_take(sub, rep)
        p0 = st_b.current_player.astype(jnp.int32)
        env_root = jax.random.split(ke, M)[rep]  # shared deck / deal key across the K branches
        pol_root = jax.random.split(kroot, M)[rep]  # shared policy RNG across the K branches
        ar = jnp.arange(MK)
        a0 = jnp.where(valid, topa, jnp.argmax(s_mask, -1)[:, None]).reshape(-1)
        st_b, _ = step_train(st_b, a0, jax.vmap(jax.random.fold_in)(env_root, jnp.zeros((MK,), jnp.int32)))
        cnt = jnp.zeros((MK, NP), jnp.int32).at[ar, p0].add(1)

        def body(c, i):
            s, cnt = c
            cpl = s.current_player.astype(jnp.int32)
            t2, g2 = obs_v(s)
            l2, _, _ = actor_apply(ap, t2, g2)
            l2 = masked_logits(l2, s.legal_action_mask)
            ka = jax.vmap(lambda k, seat, n: jax.random.fold_in(jax.random.fold_in(k, seat), n))(
                pol_root, cpl, cnt[ar, cpl])
            a = jax.vmap(jax.random.categorical)(ka, l2)
            ks = jax.vmap(jax.random.fold_in)(env_root, jnp.full((MK,), i + 1, jnp.int32))
            s_n, _ = step_train(s, a, ks)
            cnt = cnt.at[ar, cpl].add(jnp.where(s.terminated, 0, 1))
            return (s_n, cnt), None

        (st_e, _), _ = jax.lax.scan(body, (st_b, cnt), jnp.arange(N))
        done = st_e.terminated
        q_term = (phi_after_v(gp, st_e) - grp_value_v(gp, s_ctxb[rep]))[ar, p0]
        st_p0 = jax.vmap(observe_as)(st_e, p0)
        t3, g3 = obs_v(st_p0)
        _, _, h3 = actor_apply(ap, t3, g3)
        q_boot = critic_apply(cp, h3, priv_v(st_p0))
        q = jnp.where(done, q_term, q_boot).astype(F32).reshape(M, K)
        q = jnp.where(valid, q, 0.0)

        # completed-Q (Danihelka et al. 2022) + sigma transform, all fp32
        pi = jax.nn.softmax(s_ml, -1)
        pi_k = jnp.take_along_axis(pi, topa, axis=1) * valid
        v_mix = (pi_k * q).sum(-1) / jnp.maximum(pi_k.sum(-1), 1e-8)
        q_all = jnp.broadcast_to(v_mix[:, None], (M, NUM_ACTIONS))
        q_all = q_all.at[jnp.arange(M)[:, None], jnp.where(valid, topa, NUM_ACTIONS)].set(q, mode='drop')
        qmax = jnp.maximum(jnp.where(valid, q, -jnp.inf).max(-1), v_mix)
        qmin = jnp.minimum(jnp.where(valid, q, jnp.inf).min(-1), v_mix)
        qn = (q_all - qmin[:, None]) / jnp.maximum(qmax - qmin, 1e-6)[:, None]
        sigma = (args.crn_c_visit + 1.0) * args.crn_c_scale * qn
        target = jax.nn.softmax(jnp.where(s_mask, s_ml + sigma, -1e9), -1)
        nval = jnp.maximum(valid.sum(-1), 1)
        adv = jnp.where(valid, q - (q.sum(-1) / nval)[:, None], 0.0)
        batch = {'tf': jnp.round(s_tf * 4.0).astype(jnp.int8), 'gf': s_gf, 'mask': s_mask, 'target': target}
        stats = {'crn_adv_std': jnp.sqrt((adv ** 2).sum() / jnp.maximum(valid.sum(), 1)),
                 'crn_done_frac': done.mean(), 'crn_root_entropy': ent[idx].mean()}
        return batch, stats, env_key, pol_key

    # ---------------- rollout collection ----------------
    def make_pool(gp, side, env_key):
        n = B * pool_mult
        env_key, kp, kc = jax.random.split(env_key, 3)
        keys = jax.random.split(kp, n)
        if single:
            sc, rnd, hb, ky = sample_contexts(side, kc, n)
            pool = init_single_ctx_v(keys, sc, rnd, hb, ky)
        else:
            pool = jax.vmap(env_half.init)(keys)
        return pool, ctx_v(pool), env_key

    def collect(ap, cp, gp, side, carry):
        st, ctxb, env_key, pol_key = carry
        pool, pool_ctx, env_key = make_pool(gp, side, env_key)
        uses = jnp.zeros((B,), jnp.int32)
        n_seg = args.crn_points if use_crn else 1
        seg_len = T // n_seg
        trajs, crn_batches, crn_stats = [], [], []

        def body(c, _):
            st, ctxb, uses, ek, pk = c
            ek, k_step = jax.random.split(ek)
            pk, k_act = jax.random.split(pk)
            tf, gf = obs_v(st)
            mask = st.legal_action_mask
            lg, vpub, h = actor_apply(ap, tf, gf)
            ml = masked_logits(lg, mask)
            a = jax.random.categorical(k_act, ml)
            logp = jnp.take_along_axis(jax.nn.log_softmax(ml, -1), a[:, None], 1)[:, 0]
            tr = {'tf': jnp.round(tf * 4.0).astype(jnp.int8), 'gf': gf, 'mask': mask, 'a': a,
                  'logp': logp, 'cp': st.current_player.astype(jnp.int32)}
            if single:
                sp = priv_v(st)
                tr['sp'] = sp.astype(F16)
                tr['val'] = critic_apply(cp, h, sp)
            else:
                tr['val'] = vpub
            st_n, _ = step_train(st, a, jax.random.split(k_step, B))
            done = st_n.terminated
            if single:  # potential-based kyoku reward on ABSOLUTE scores
                r4 = phi_after_v(gp, st_n) - grp_value_v(gp, ctxb)
            else:  # end-of-hanchan Tenhou-shaped rank reward, tie-averaged
                r4 = jax.vmap(rank_reward)(st_n.round_state.score)
            tr['r4'] = jnp.where(done[:, None], r4, 0.0).astype(F32)
            tr['done'] = done
            pidx = jnp.arange(B) + B * (uses % pool_mult)
            st_o = tree_where(done, tree_take(pool, pidx), st_n)
            ctxb = jnp.where(done[:, None], pool_ctx[pidx], ctxb)
            return (st_o, ctxb, uses + done.astype(jnp.int32), ek, pk), tr

        c = (st, ctxb, uses, env_key, pol_key)
        for _seg in range(n_seg):
            if use_crn:
                cb, cs, ek2, pk2 = crn_branch(ap, cp, gp, c[0], c[1], c[3], c[4])
                c = (c[0], c[1], c[2], ek2, pk2)
                crn_batches.append(cb)
                crn_stats.append(cs)
            c, tr = jax.lax.scan(body, c, None, length=seg_len)
            trajs.append(tr)
        st, ctxb, _, env_key, pol_key = c
        traj = jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, 0), *trajs)
        v4_last = values_all_seats(ap, cp, st)
        crn = (jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, 0), *crn_batches) if use_crn else {})
        stats = {'episodes': traj['done'].sum()}
        if use_crn:
            stats.update({k: jnp.mean(jnp.stack([s[k] for s in crn_stats])) for k in crn_stats[0]})
        return (st, ctxb, env_key, pol_key), traj, v4_last, crn, stats

    # ---------------- per-player GAE (fp32) ----------------
    def per_player_gae(traj, v4_last):
        def body(c, inp):
            nv4, ar4, g4 = c
            r4, v, d, p = inp
            nt = (1.0 - d.astype(F32))[:, None]
            nv4, g4 = nv4 * nt, g4 * nt
            ar4 = ar4 * nt + r4
            oh = jax.nn.one_hot(p, NP, dtype=F32)
            delta = (ar4 * oh).sum(-1) + gamma * (nv4 * oh).sum(-1) - v
            ng = delta + gamma * lam * (g4 * oh).sum(-1)
            sel = oh > 0.5
            return (jnp.where(sel, v[:, None], nv4), jnp.where(sel, 0.0, ar4),
                    jnp.where(sel, ng[:, None], g4)), ng

        init = (v4_last.astype(F32), jnp.zeros((B, NP), F32), jnp.zeros((B, NP), F32))
        _, adv = jax.lax.scan(body, init, (traj['r4'], traj['val'].astype(F32), traj['done'], traj['cp']), reverse=True)
        return adv, adv + traj['val'].astype(F32)

    # ---------------- PPO (+ privileged critic, + CRN KL) update ----------------
    sched_a = optax.linear_schedule(args.lr, args.lr * 0.3, args.lr_decay_steps)
    opt_a = optax.chain(optax.clip_by_global_norm(args.max_grad_norm), optax.adamw(sched_a, weight_decay=1e-4))
    opt_c = optax.chain(optax.clip_by_global_norm(args.max_grad_norm), optax.adam(args.critic_lr))

    def update(ap, cp, aos, cos, ls, traj, v4_last, crn, key):
        adv, ret = per_player_gae(traj, v4_last)
        Ntot = T * B
        keep = ('tf', 'gf', 'mask', 'a', 'logp') + (('sp',) if single else ())
        flat = {k: traj[k].reshape((Ntot,) + traj[k].shape[2:]) for k in keep}
        adv_f = adv.reshape(Ntot)
        adv_f = (adv_f - adv_f.mean()) / (adv_f.std() + 1e-8)
        ret_f = ret.reshape(Ntot)
        mbs = args.minibatch_size
        n_mb = Ntot // mbs

        def loss_fn(params, mb, scale):
            ap_, cp_ = params
            tf = mb['tf'].astype(F32) / 4.0
            lg, vpub, h = actor_apply(ap_, tf, mb['gf'])
            lpa = jax.nn.log_softmax(masked_logits(lg, mb['mask']), -1)
            nlp = jnp.take_along_axis(lpa, mb['a'][:, None], 1)[:, 0]
            ent = -jnp.where(mb['mask'], jnp.exp(lpa) * lpa, 0.0).sum(-1).mean()
            lr_ = nlp - mb['logp']
            ratio = jnp.exp(lr_)
            pg = -jnp.minimum(ratio * mb['adv'], jnp.clip(ratio, 1 - args.clip_eps, 1 + args.clip_eps) * mb['adv']).mean()
            vpub_loss = 0.5 * jnp.square(vpub - mb['ret']).mean()
            total = pg - args.ent_coef * ent
            aux = {'pg': pg, 'ent': ent, 'vpub_loss': vpub_loss,
                   'approx_kl': ((ratio - 1.0) - lr_).mean(),
                   'clipfrac': (jnp.abs(ratio - 1.0) > args.clip_eps).astype(F32).mean()}
            if single:
                vpriv = critic_apply(cp_, jax.lax.stop_gradient(h), mb['sp'].astype(F32))
                vpriv_loss = 0.5 * jnp.square(vpriv - mb['ret']).mean()
                total = total + args.vf_coef * vpriv_loss + args.vpub_aux_coef * vpub_loss
                aux['vpriv_loss'] = vpriv_loss
            else:
                total = total + args.vf_coef * vpub_loss
            if use_crn:
                lgc, _, _ = actor_apply(ap_, crn['tf'].astype(F32) / 4.0, crn['gf'])
                lpc = jax.nn.log_softmax(masked_logits(lgc, crn['mask']), -1)
                tgt = crn['target']
                kl = jnp.where(crn['mask'], tgt * (jnp.log(jnp.maximum(tgt, 1e-12)) - lpc), 0.0).sum(-1).mean()
                total = total + args.crn_coef * kl
                aux['crn_kl'] = kl
            return total * scale, aux

        def mb_step(c, idx):
            ap_, cp_, aos_, cos_, ls_ = c
            mb = {k: v[idx] for k, v in flat.items()}
            mb['adv'], mb['ret'] = adv_f[idx], ret_f[idx]
            (_, aux), (ga, gc) = jax.value_and_grad(loss_fn, has_aux=True)(
                (ap_, cp_), mb, ls_['scale'])
            inv = 1.0 / ls_['scale']
            ga = jax.tree_util.tree_map(lambda g: g * inv, ga)
            gc = jax.tree_util.tree_map(lambda g: g * inv, gc)
            finite = jnp.all(jnp.array([jnp.all(jnp.isfinite(g)) for g in jax.tree_util.tree_leaves((ga, gc))]))
            ua, aos_n = opt_a.update(ga, aos_, ap_)
            ap_n = optax.apply_updates(ap_, ua)
            if single:
                uc, cos_n = opt_c.update(gc, cos_, cp_)
                cp_n = optax.apply_updates(cp_, uc)
            else:
                cos_n, cp_n = cos_, cp_
            sel = lambda n, o: jax.tree_util.tree_map(lambda x, y: jnp.where(finite, x, y), n, o)  # noqa: E731
            good = jnp.where(finite, ls_['good'] + 1, 0)
            grow = good >= args.loss_scale_window
            scale = jnp.where(finite, jnp.where(grow, ls_['scale'] * 2.0, ls_['scale']), ls_['scale'] * 0.5)
            ls_n = {'scale': jnp.clip(scale, 1.0, 2.0 ** 16), 'good': jnp.where(grow, 0, good)}
            aux['finite'] = finite.astype(F32)
            return (sel(ap_n, ap_), sel(cp_n, cp_), sel(aos_n, aos_), sel(cos_n, cos_), ls_n), aux

        def epoch(c, k):
            perm = jax.random.permutation(k, Ntot)[: n_mb * mbs].reshape(n_mb, mbs)
            return jax.lax.scan(mb_step, c, perm)

        (ap, cp, aos, cos, ls), auxs = jax.lax.scan(
            epoch, (ap, cp, aos, cos, ls), jax.random.split(key, args.ppo_epochs))
        stats = jax.tree_util.tree_map(jnp.mean, auxs)
        stats['adv_raw_std'] = adv.std()
        stats['loss_scale'] = ls['scale']
        return ap, cp, aos, cos, ls, stats

    fns = {
        'collect': jax.jit(collect, donate_argnums=(4,)),
        'update': jax.jit(update, donate_argnums=(0, 1, 2, 3)),
        'side_run': jax.jit(side_run, donate_argnums=(1,)),
        'grp_train': jax.jit(grp_train),
        'grp_val_r2': jax.jit(grp_val_r2),
        'init_side': jax.jit(init_side),
        'init_carry_half': jax.jit(lambda k: jax.vmap(env_half.init)(jax.random.split(k, B))),
        'init_carry_single': jax.jit(lambda k: init_single_ctx_v(
            jax.random.split(k, B), jnp.full((B, NP), 250, jnp.int32), jnp.zeros((B,), jnp.int32),
            jnp.zeros((B,), jnp.int32), jnp.zeros((B,), jnp.int32))),
        'ctx_v': jax.jit(ctx_v),
        'opt_a': opt_a, 'opt_c': opt_c, 'grp_opt': grp_opt,
    }
    return fns


# ======================================================================================
# Seed-clustered Duplicate evaluation (1 learner vs 3 opponents, 4 seat rotations / deck seed)
# ======================================================================================
def build_eval(args):
    env_eval = mahjax.make('red_4p', round_mode='half', order_points=[0, 0, 0, 0])
    obs_v = jax.vmap(fast_observe)

    def make(opp):
        def run(actor_p, v2_p, seed_keys):
            S = seed_keys.shape[0]
            Bn = S * NP
            rep = jnp.repeat(jnp.arange(S), NP)
            seat = jnp.tile(jnp.arange(NP), S)
            skeys = seed_keys[rep]
            st0 = jax.vmap(env_eval.init)(jax.vmap(jax.random.fold_in)(skeys, jnp.zeros((Bn,), jnp.int32)))

            def cond(c):
                st, _, i = c
                return (i < args.eval_max_steps) & (~jnp.all(st.terminated))

            def body(c):
                st, kc, i = c
                mask = st.legal_action_mask
                tf, gf = obs_v(st)
                lg, _, _ = actor_apply(actor_p, tf, gf)
                ours = jnp.argmax(masked_logits(lg, mask), -1)
                obs = jax.vmap(env_eval.observe)(st)
                if opp == 'shanten':
                    theirs = jax.vmap(shanten_greedy_action)(obs, mask)
                else:
                    t2, g2 = jax.vmap(encode_obs)(obs)
                    l2, _ = forward_network(v2_p, t2, g2, mask)
                    theirs = jnp.argmax(l2, -1)
                a = jnp.where(st.current_player.astype(jnp.int32) == seat, ours, theirs).astype(jnp.int32)
                # deal key depends only on (deck seed, kyoku index) -> identical walls across rotations
                keys = jax.vmap(jax.random.fold_in)(skeys, kc + 1)
                st_n = jax.vmap(env_eval.step)(st, a, keys)
                kc = kc + kyoku_changed(st, st_n).astype(jnp.int32)
                return st_n, kc, i + 1

            st, _, n_steps = jax.lax.while_loop(cond, body, (st0, jnp.zeros((Bn,), jnp.int32), jnp.int32(0)))
            return st.round_state.score, st.terminated, seat, n_steps

        return jax.jit(run)

    return {'shanten': make('shanten'), 'v2': make('v2')}


def summarize_duplicate(scores, term, seat, n_seeds):
    scores, term, seat = np.asarray(scores, np.float64), np.asarray(term, bool), np.asarray(seat)
    s = scores
    better = (s[:, None, :] > s[:, :, None]).sum(-1)
    tied = (s[:, None, :] == s[:, :, None]).sum(-1)
    r = np.arange(NP)
    lab = ((r >= better[..., None]) & (r < (better + tied)[..., None])) / tied[..., None]
    my = lab[np.arange(len(seat)), seat]  # (B,4) rank distribution of the learner
    exp_rank = my @ np.arange(1, 5)
    pt = my @ TENHOU_PT.astype(np.float64)
    term2 = term.reshape(n_seeds, NP)
    out = {'n_games': int(term.size), 'n_completed': int(term.sum())}
    for name, vals in (('mean_rank', exp_rank), ('tenhou_pt', pt)):
        v = vals.reshape(n_seeds, NP)
        cnt = term2.sum(1)
        keep = cnt > 0
        seed_mean = (np.where(term2, v, 0.0).sum(1)[keep] / cnt[keep])
        n = int(keep.sum())
        mu = float(seed_mean.mean()) if n else float('nan')
        sd = float(seed_mean.std(ddof=1)) if n > 1 else float('nan')
        half = t_crit_975(n - 1) * sd / math.sqrt(n) if n > 1 else float('nan')
        out[name] = {'mean': round(mu, 4), 'std_seed': round(sd, 4), 'ci95_low': round(mu - half, 4),
                     'ci95_high': round(mu + half, 4), 'n_seed_clusters': n}
    rates = my[term].mean(0) if term.any() else np.full(NP, np.nan)
    out['rank_rates'] = {f'{i + 1}': round(float(rates[i]), 4) for i in range(NP)}
    by_seat = {}
    for sidx in range(NP):
        m = term & (seat == sidx)
        by_seat[str(sidx)] = round(float(exp_rank[m].mean()), 4) if m.any() else None
    out['mean_rank_by_seat'] = by_seat
    return out


# ======================================================================================
# Main
# ======================================================================================
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arm', choices=['A', 'B', 'C'], required=True)
    ap.add_argument('--train-seconds', type=float, default=600.0)
    ap.add_argument('--eval-seeds', type=int, default=64)
    ap.add_argument('--eval-every-sec', type=float, default=200.0)
    ap.add_argument('--eval-max-steps', type=int, default=3000)
    ap.add_argument('--eval-seed-base', type=int, default=90_000_000)
    ap.add_argument('--v2-params', type=str, default='/content/v2_ppgae_params.pkl')
    ap.add_argument('--out-dir', type=str, default='/content/out')
    ap.add_argument('--seed', type=int, default=20261202)
    ap.add_argument('--prng-impl', choices=['rbg', 'threefry2x32', 'unsafe_rbg'], default='rbg',
                    help='impl of the policy/Gumbel key stream; env/deal keys stay legacy PRNGKey (threefry)')
    # model
    ap.add_argument('--d-model', type=int, default=128)
    ap.add_argument('--n-blocks', type=int, default=6)
    ap.add_argument('--hidden', type=int, default=256)
    # PPO
    ap.add_argument('--num-envs', type=int, default=512)
    ap.add_argument('--rollout-len', type=int, default=64)
    ap.add_argument('--ppo-epochs', type=int, default=2)
    ap.add_argument('--minibatch-size', type=int, default=2048)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--lr-decay-steps', type=int, default=20000)
    ap.add_argument('--critic-lr', type=float, default=3e-4)
    ap.add_argument('--max-grad-norm', type=float, default=0.5)
    ap.add_argument('--ent-coef', type=float, default=0.01)
    ap.add_argument('--vf-coef', type=float, default=0.5)
    ap.add_argument('--vpub-aux-coef', type=float, default=0.25)
    ap.add_argument('--clip-eps', type=float, default=0.2)
    ap.add_argument('--gamma-half', type=float, default=0.999)
    ap.add_argument('--gamma-single', type=float, default=1.0)
    ap.add_argument('--gae-lambda', type=float, default=0.95)
    ap.add_argument('--loss-scale-init', type=float, default=2.0 ** 12)
    ap.add_argument('--loss-scale-window', type=int, default=500)
    ap.add_argument('--reset-pool-mult', type=int, default=3)
    # GRP / side self-play (B, C)
    ap.add_argument('--side-envs', type=int, default=128)
    ap.add_argument('--side-steps', type=int, default=32)
    ap.add_argument('--grp-buffer-games', type=int, default=4096)
    ap.add_argument('--grp-warmup-games', type=int, default=128)
    ap.add_argument('--grp-steps', type=int, default=8)
    ap.add_argument('--grp-batch', type=int, default=2048)
    ap.add_argument('--grp-lr', type=float, default=1e-3)
    # CRN (C)
    ap.add_argument('--crn-states', type=int, default=128)
    ap.add_argument('--crn-k', type=int, default=4)
    ap.add_argument('--crn-n', type=int, default=12)
    ap.add_argument('--crn-points', type=int, default=2)
    ap.add_argument('--crn-coef', type=float, default=1.0)
    ap.add_argument('--crn-c-visit', type=float, default=50.0)
    ap.add_argument('--crn-c-scale', type=float, default=0.1)
    ap.add_argument('--log-every', type=int, default=5)
    args = ap.parse_args()
    assert (args.num_envs * args.rollout_len) % args.minibatch_size == 0
    if args.arm == 'C':
        assert args.rollout_len % args.crn_points == 0 and args.crn_states <= args.num_envs
    return args


def _np_tree(t):
    return jax.tree_util.tree_map(lambda x: np.asarray(x), t)


def _copy_tree(t):
    """Deep-copy a pytree of plain (non-key) arrays so donated warm-up calls leave originals intact."""
    return jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), t)


def _f(x):
    return round(float(x), 5)


def main():
    args = parse_args()
    arm, single = args.arm, args.arm in ('B', 'C')
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f'[P2-{arm}:{ARM_NAMES[arm]}]'
    print(f'{tag} devices={jax.devices()} jax={jax.__version__} mahjax={getattr(mahjax, "__version__", "?")}', flush=True)
    print(f'{tag} args={json.dumps(vars(args))}', flush=True)

    fns = build(args)
    evals = build_eval(args)

    # ---- keys: legacy PRNGKey for env/deal (mahjax-proven), typed key for policy sampling ----
    env_key = jax.random.PRNGKey(args.seed)
    pol_key = jax.random.key(args.seed + 1, impl=args.prng_impl)
    env_key, k_a, k_c, k_g, k_side, k_car = jax.random.split(env_key, 6)

    actor_p = init_actor(k_a, args.d_model, args.n_blocks, args.hidden)
    critic_p = init_critic(k_c, args.hidden) if single else {}
    grp_p = init_grp(k_g)
    aos = fns['opt_a'].init(actor_p)
    cos = fns['opt_c'].init(critic_p)
    gos = fns['grp_opt'].init(grp_p)
    ls = {'scale': jnp.asarray(args.loss_scale_init, jnp.float32), 'good': jnp.zeros((), jnp.int32)}
    n_actor = sum(int(x.size) for x in jax.tree_util.tree_leaves(actor_p))
    n_critic = sum(int(x.size) for x in jax.tree_util.tree_leaves(critic_p))
    print(f'{tag} actor params={n_actor:,} critic(priv) params={n_critic:,}', flush=True)

    side = fns['init_side'](k_side)  # tiny placeholder for arm A (unused by its collect)
    st0 = fns['init_carry_single'](k_car) if single else fns['init_carry_half'](k_car)
    carry = (st0, fns['ctx_v'](st0), env_key, pol_key)

    v2_p = None
    if Path(args.v2_params).exists():
        with open(args.v2_params, 'rb') as f:
            v2_p = jax.tree_util.tree_map(jnp.asarray, pickle.load(f))
    else:
        print(f'{tag} WARNING: {args.v2_params} not found -> v2_ppgae duplicate eval skipped', flush=True)
    eval_keys = jax.vmap(jax.random.PRNGKey)(jnp.arange(args.eval_seeds) + args.eval_seed_base)

    # ---- JIT warm-up on throwaway copies (excluded from the training clock, no state kept) ----
    t_c = time.perf_counter()
    wk = jax.random.PRNGKey(7)
    wpk = jax.random.key(8, impl=args.prng_impl)
    if single:
        s_tmp, _, _ = fns['side_run'](actor_p, _copy_tree(side), wk, wpk)
        jax.block_until_ready(fns['grp_train'](grp_p, gos, s_tmp, wk))
        jax.block_until_ready(fns['grp_val_r2'](grp_p, s_tmp, wk))
        del s_tmp
    st_w = fns['init_carry_single'](wk) if single else fns['init_carry_half'](wk)
    carry_w = (st_w, fns['ctx_v'](st_w), jax.random.PRNGKey(9), jax.random.key(10, impl=args.prng_impl))
    c_tmp, traj, v4, crn, _ = fns['collect'](actor_p, critic_p, grp_p, side, carry_w)
    out_tmp = fns['update'](_copy_tree(actor_p), _copy_tree(critic_p), _copy_tree(aos), _copy_tree(cos),
                            _copy_tree(ls), traj, v4, crn, wk)
    jax.block_until_ready(out_tmp)
    del c_tmp, traj, v4, crn, out_tmp
    compile_sec = time.perf_counter() - t_c
    print(f'{tag} JIT warm-up (excluded from budget): {compile_sec:.1f}s', flush=True)

    def run_eval(label, train_sec):
        t_e = time.perf_counter()
        res = {'label': label, 'train_sec': round(train_sec, 1)}
        for opp in ('shanten', 'v2'):
            if opp == 'v2' and v2_p is None:
                continue
            vp = v2_p if v2_p is not None else {}
            sc, tm, seat, nst = evals[opp](actor_p, vp, eval_keys)
            res[f'vs_{opp}'] = summarize_duplicate(sc, tm, seat, args.eval_seeds)
            res[f'vs_{opp}']['max_steps_used'] = int(nst)
        if single:
            r2, nval = fns['grp_val_r2'](grp_p, side, jax.random.PRNGKey(12345))
            res['grp_val_r2'] = _f(r2)
            res['grp_val_samples'] = int(nval)
        res['eval_sec'] = round(time.perf_counter() - t_e, 1)
        msg = ' | '.join(
            f"vs_{o}: rank {res[f'vs_{o}']['mean_rank']['mean']:.3f} "
            f"[{res[f'vs_{o}']['mean_rank']['ci95_low']:.3f},{res[f'vs_{o}']['mean_rank']['ci95_high']:.3f}] "
            f"pt {res[f'vs_{o}']['tenhou_pt']['mean']:+.1f}"
            for o in ('shanten', 'v2') if f'vs_{o}' in res)
        print(f'{tag} >>> EVAL[{label}] t_train={train_sec:.0f}s {msg} ({res["eval_sec"]}s)', flush=True)
        return res

    # ---- training under an equal wall-clock budget ----
    history, evals_log = [], []
    train_sec, it = 0.0, 0
    tot = {'decisions': 0, 'episodes': 0, 'side_hanchans': 0}
    next_eval = args.eval_every_sec
    side_env_key = jax.random.PRNGKey(args.seed + 2)
    side_pol_key = jax.random.key(args.seed + 3, impl=args.prng_impl)
    g_key = jax.random.PRNGKey(args.seed + 4)
    u_key = jax.random.PRNGKey(args.seed + 5)

    if single:  # zero-base GRP warm-up: counted INSIDE the training budget
        t0 = time.perf_counter()
        while int(side['count']) < args.grp_warmup_games and train_sec + (time.perf_counter() - t0) < args.train_seconds:
            side, side_env_key, side_pol_key = fns['side_run'](actor_p, side, side_env_key, side_pol_key)
            g_key, gk = jax.random.split(g_key)
            grp_p, gos, _ = fns['grp_train'](grp_p, gos, side, gk)
            jax.block_until_ready(grp_p)
        train_sec += time.perf_counter() - t0
        print(f'{tag} GRP warm-up: {int(side["count"])} hanchans in {train_sec:.1f}s (budgeted)', flush=True)

    while train_sec < args.train_seconds:
        t0 = time.perf_counter()
        gl = jnp.zeros(())
        if single:
            side, side_env_key, side_pol_key = fns['side_run'](actor_p, side, side_env_key, side_pol_key)
            g_key, gk = jax.random.split(g_key)
            grp_p, gos, gl = fns['grp_train'](grp_p, gos, side, gk)
        carry, traj, v4, crn, cstats = fns['collect'](actor_p, critic_p, grp_p, side, carry)
        u_key, uk = jax.random.split(u_key)
        actor_p, critic_p, aos, cos, ls, ustats = fns['update'](actor_p, critic_p, aos, cos, ls, traj, v4, crn, uk)
        jax.block_until_ready(actor_p)
        train_sec += time.perf_counter() - t0
        it += 1
        tot['decisions'] += args.num_envs * args.rollout_len
        tot['episodes'] += int(cstats['episodes'])
        tot['side_hanchans'] = int(side['count']) if single else 0
        if it % args.log_every == 0 or it == 1:
            row = {'iter': it, 'train_sec': round(train_sec, 1), **tot,
                   **{k: _f(v) for k, v in ustats.items()}, **{k: _f(v) for k, v in cstats.items()}}
            if single:
                row['grp_ce'] = _f(gl)
            history.append(row)
            print(f'{tag} it={it} t={train_sec:.0f}s dec={tot["decisions"]:,} ({tot["decisions"] / train_sec:,.0f}/s) '
                  f'ep={tot["episodes"]:,} side_h={tot["side_hanchans"]:,} pg={row["pg"]:+.4f} ent={row["ent"]:.3f} '
                  f'kl={row["approx_kl"]:.4f} vpub={row["vpub_loss"]:.4f}'
                  + (f' vpriv={row["vpriv_loss"]:.4f} grp_ce={row["grp_ce"]:.4f}' if single else '')
                  + (f' crn_kl={row["crn_kl"]:.4f} crn_adv_std={row["crn_adv_std"]:.4f}' if arm == 'C' else '')
                  + f' ls={row["loss_scale"]:.0f}', flush=True)
        if train_sec >= next_eval and train_sec < args.train_seconds:
            evals_log.append(run_eval(f'it{it}', train_sec))  # eval time NOT on the training clock
            next_eval += args.eval_every_sec

    final = run_eval('final', train_sec)
    evals_log.append(final)

    with (out_dir / f'actor_params_{arm}.pkl').open('wb') as f:
        pickle.dump(_np_tree(actor_p), f)
    if single:
        with (out_dir / f'grp_params_{arm}.pkl').open('wb') as f:
            pickle.dump(_np_tree(grp_p), f)
    report = {
        'arm': arm, 'arm_name': ARM_NAMES[arm], 'args': vars(args),
        'jax_devices': [str(d) for d in jax.devices()],
        'actor_params': n_actor, 'critic_priv_params': n_critic,
        'compile_sec_excluded': round(compile_sec, 1), 'train_sec_used': round(train_sec, 1),
        'iterations': it, 'totals': tot,
        'final': final, 'eval_checkpoints': evals_log, 'history': history,
    }
    (out_dir / f'phase2_arm_{arm}_report.json').write_text(json.dumps(report, indent=2))
    print(f'{tag} DONE -> {out_dir}/phase2_arm_{arm}_report.json', flush=True)


if __name__ == '__main__':
    main()
