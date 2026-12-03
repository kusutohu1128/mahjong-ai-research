"""Phase 2c: Arm B++ = Arm B+ (phase2b_arm_bplus.py) + defense/ukeire obs + per-type adv norm + EMA target-GRP
+ extended training-only auxiliary heads + mahjong diagnostic telemetry in Duplicate eval.

Everything not listed below is Arm B+ verbatim (single-round contexts from a zero-base self-play buffer, potential
reward GRP(after) - GRP(before), per-player GAE, privileged critic V_priv(stop_grad(h), s_priv), fp16 trunk + dynamic
loss scaling, exact 18x symmetry augmentation, PFSP-lite snapshot pool, target-KL halting).

  1. obs = fast_observe_v3(state, shanten_cache): 42 tile channels / 44 glob (v2 20/44 + genbutsu, passed-after-riichi,
     riichi tile, first/last discard ordinal, suji, no/one-chance kabe, exact ukeire, max-ukeire-among-min-shanten).
     The shanten cache is device_put ONCE and passed to every jitted function as an ARGUMENT.
     --obs-version v2 / v1 for ablations. Trajectory tile features are stored as fp16 (v3 channels are not
     multiples of 1/4, so the B+ int8 x4 storage would be lossy).
  2. Per-decision-type advantage normalisation (--disable-bucket-adv-norm reverts to global): buckets from the
     legal mask -- win/riichi (TSUMO|RON|RIICHI legal), call (PASS or any PON/CHI/OPEN_KAN legal), discard (rest).
     Each bucket uses its own learner-weighted mean/std; a bucket with < --bucket-min-samples (16) learner samples
     falls back to the global statistics.
  3. EMA target-GRP (--grp-ema 0.99): grp_target = ema * grp_target + (1 - ema) * grp after every GRP update;
     the potential reward GRP(after) - GRP(before) uses grp_target (initialised to the GRP at the end of warm-up).
     --grp-ema 0 -> online GRP as in B+.
  4. Training-only auxiliary heads on the actor trunk h (no stop_gradient; stored in critic_params, never used by
     actor_apply): opp_tenpai (3) + deal_in_tile (34) BCE (--aux-def-coef 0.2) and opp_hand_counts (3,34) MSE vs
     s_priv[PC_OPP_HAND:PC_OPP_HAND+102] (--aux-hand-coef 0.1). s_priv is a LABEL only, never an actor input.
  5. Duplicate evaluation telemetry for the learner seat: win_rate (tsumo+ron), deal_in_rate, riichi_rate,
     call_rate -- each per kyoku (one count per kyoku max) -- vs Shanten-Greedy, frozen v2_ppgae, Arm B
     (--arm-b-params) and Arm B+ (--arm-bplus-params) for a direct B++ vs B+ head-to-head.

Usage (Colab; fast_mahjax.py, mahjax_ppo_v1.py, phase2_ab_trainer.py, phase2b_arm_bplus.py next to this file):
    python phase2c_arm_bplusplus.py --train-seconds 600 --eval-seeds 32 \
        --v2-params /content/v2_ppgae_params.pkl --arm-b-params /content/actor_params_B.pkl \
        --arm-bplus-params /content/actor_params_Bplus.pkl --out-dir /content/out
"""
from __future__ import annotations

import argparse
import functools
import json
import pickle
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import mahjax
from mahjax.common.action import Action

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), '/content'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fast_mahjax import (  # noqa: E402
    FAST_GLOB_DIM,
    FAST_GLOB_DIM_V2,
    FAST_GLOB_DIM_V3,
    FAST_TILE_CHANNELS,
    FAST_TILE_CHANNELS_V2,
    FAST_TILE_CHANNELS_V3,
    NUM_SYM18,
    PC_OPP_CAN_WIN,
    PC_OPP_HAND,
    apply_sym18,
    apply_sym18_priv,
    fast_observe,
    fast_observe_privileged,
    fast_observe_v2,
    fast_observe_v3,
    init_single_with_context,
    load_shanten_cache_flat,
    step_skip_forced,
)
from mahjax_ppo_v1 import encode_obs, forward_network, shanten_greedy_action  # noqa: E402
from phase2_ab_trainer import (  # noqa: E402  (Arm B building blocks, verbatim)
    CTX_DIM,
    F32,
    F16,
    MAX_SLOTS,
    NP,
    RANK_REWARD,
    _copy_tree,
    _dense_init,
    _f,
    _np_tree,
    actor_apply,
    critic_apply,
    ctx_of,
    grp_features,
    grp_logits,
    grp_value,
    init_critic,
    init_grp,
    kyoku_changed,
    masked_logits,
    observe_as,
    phi_after,
    rank_soft_labels,
    summarize_duplicate,
    tree_take,
    tree_where,
)
from phase2b_arm_bplus import (  # noqa: E402  (Arm B+ building blocks, verbatim)
    SnapshotPool,
    _load_pickle_tree,
    aux_def_apply,
    init_actor,
    init_aux_def,
    obs_dims_of,
)

ARM_NAME = 'single_grp_priv_plusplus'
TAG = '[P2c-B++]'

# ======================================================================================
# Observation versions (selected for our actor by --obs-version, for loaded checkpoints by input dims)
# ======================================================================================
OBS_VERSIONS = {
    'v1': ((lambda st, sc: fast_observe(st)), FAST_TILE_CHANNELS, FAST_GLOB_DIM),
    'v2': (fast_observe_v2, FAST_TILE_CHANNELS_V2, FAST_GLOB_DIM_V2),
    'v3': (fast_observe_v3, FAST_TILE_CHANNELS_V3, FAST_GLOB_DIM_V3),
}
OBS_BY_DIMS = {(tc, gd): name for name, (_, tc, gd) in OBS_VERSIONS.items()}

# decision buckets for per-type advantage normalisation
BUCKET_DISCARD, BUCKET_CALL, BUCKET_WIN_RIICHI = 0, 1, 2
N_BUCKETS = 3
BUCKET_NAMES = ('discard', 'call', 'win_riichi')


def decision_bucket(mask):
    """(..., 87) legal mask -> (...,) int32: 2 if TSUMO/RON/RIICHI legal, 1 if PASS or PON/CHI/OPEN_KAN legal, else 0."""
    win = mask[..., Action.TSUMO] | mask[..., Action.RON] | mask[..., Action.RIICHI]
    call = mask[..., Action.PASS] | mask[..., Action.PON:Action.CHI_R_RED + 1].any(-1)
    return jnp.where(win, BUCKET_WIN_RIICHI, jnp.where(call, BUCKET_CALL, BUCKET_DISCARD)).astype(jnp.int32)


def bucket_normalize(adv, w, bucket, min_samples):
    """Learner-weighted per-bucket standardisation; buckets with < min_samples fall back to global stats.
    Returns (normalised adv, stats dict)."""
    wsum = jnp.maximum(w.sum(), 1.0)
    mu = (w * adv).sum() / wsum
    sd = jnp.sqrt((w * jnp.square(adv - mu)).sum() / wsum)
    oh = jax.nn.one_hot(bucket, N_BUCKETS, dtype=F32) * w[:, None]  # (N, 3)
    n_b = oh.sum(0)
    nb1 = jnp.maximum(n_b, 1.0)
    mu_b = (oh * adv[:, None]).sum(0) / nb1
    sd_b = jnp.sqrt((oh * jnp.square(adv[:, None] - mu_b[None])).sum(0) / nb1)
    ok = n_b >= min_samples
    mu_b = jnp.where(ok, mu_b, mu)
    sd_b = jnp.where(ok, sd_b, sd)
    out = (adv - mu_b[bucket]) / (sd_b[bucket] + 1e-8)
    stats = {'adv_raw_std': sd}
    for i, nm in enumerate(BUCKET_NAMES):
        stats[f'bkt_{nm}_frac'] = n_b[i] / wsum
        stats[f'bkt_{nm}_std'] = sd_b[i]
        stats[f'bkt_{nm}_own'] = ok[i].astype(F32)
    return out, stats


# ======================================================================================
# Training-only auxiliary opponent-hand head (stored in critic_params['aux_hand'])
# ======================================================================================
AUX_HAND_OUT = 3 * 34


def init_aux_hand(key, hidden=256):
    return _dense_init(key, hidden, AUX_HAND_OUT, scale=0.01)


def aux_hand_apply(p, h):
    """h -> (B, 102) predicted opponent concealed counts / 4 (same scale as s_priv[PC_OPP_HAND:+102])."""
    return h.astype(F32) @ p['w'] + p['b']


def grp_ema_update(target, online, ema):
    return jax.tree_util.tree_map(lambda t, o: ema * t + (1.0 - ema) * o, target, online)


# ======================================================================================
# Trainer
# ======================================================================================
def build(args, obs1):
    B, T = args.num_envs, args.rollout_len
    B_opp = 0 if args.disable_pfsp else int(round(B * args.pfsp_frac))
    B_self = B - B_opp
    use_sym = not args.disable_sym18
    use_bucket = not args.disable_bucket_adv_norm
    gamma, lam = args.gamma_single, args.gae_lambda

    env_half = mahjax.make('red_4p', round_mode='half', order_points=[0, 0, 0, 0])
    env_single = mahjax.make('red_4p', round_mode='single', order_points=[0, 0, 0, 0])
    step_train = jax.vmap(functools.partial(step_skip_forced, env_single))
    step_half = jax.vmap(functools.partial(step_skip_forced, env_half))
    obs_v = jax.vmap(obs1, in_axes=(0, None))  # cache is broadcast, never captured
    priv_v = jax.vmap(fast_observe_privileged)
    ctx_v = jax.vmap(ctx_of)
    grp_value_v = jax.vmap(grp_value, in_axes=(None, 0))
    phi_after_v = jax.vmap(phi_after, in_axes=(None, 0))
    pool_mult = args.reset_pool_mult
    opp_env = jnp.arange(B) >= B_self  # static split: [latest-vs-latest | learner-vs-snapshot]

    # ---------------- single-mode contextual init (as Arm B / B+) ----------------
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
        default = jnp.array([250, 250, 250, 250, 0, 0, 0, 0, 0, 1, 2, 3], F32)
        ctx = jnp.where(nb > 0, ctx, default[None])
        dealer = ctx[:, 7].astype(jnp.int32)
        idx = (dealer[:, None] + jnp.arange(NP)[None]) % NP
        scores_rel = jnp.take_along_axis(ctx[:, 0:4], idx, axis=1).astype(jnp.int32)
        return scores_rel, ctx[:, 4].astype(jnp.int32), ctx[:, 5].astype(jnp.int32), ctx[:, 6].astype(jnp.int32)

    # ---------------- side pool: zero-base half-game self-play (GRP labels + contexts) ----------------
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
            tf, gf = obs_v(st, sc)
            lg, _, _ = actor_apply(actor_p, tf, gf)
            a = jax.random.categorical(k_act, masked_logits(lg, st.legal_action_mask))
            st_n, _ = step_half(st, a, jax.random.split(k_step, Bs))
            done = st_n.terminated
            newk = kyoku_changed(st, st_n) & (sd['nslot'] < MAX_SLOTS)
            si = jnp.clip(sd['nslot'], 0, MAX_SLOTS - 1)
            slots = sd['slots'].at[ar, si].set(jnp.where(newk[:, None], ctx_v(st_n), sd['slots'][ar, si]))
            nslot = sd['nslot'] + newk.astype(jnp.int32)
            labels = jax.vmap(rank_soft_labels)(st_n.round_state.score)
            wi = (sd['count'] + jnp.cumsum(done.astype(jnp.int32)) - 1) % G
            wi = jnp.where(done, wi, G)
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

    # ---------------- GRP training / validation (as Arm B) + EMA target ----------------
    grp_opt = optax.adam(args.grp_lr)

    def _grp_sample(side, key, n, val):
        G = side['buf_nslot'].shape[0]
        nb = jnp.minimum(side['count'], G)
        kg, ks, kp = jax.random.split(key, 3)
        if val:  # games with buffer index % 8 == 0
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

    def values_all_seats(ap, cp, st, sc):
        """(B,4) privileged bootstrap values for every seat from its own viewpoint."""
        vs = []
        for p in range(NP):
            stp = jax.vmap(observe_as, in_axes=(0, None))(st, p)
            tf, gf = obs_v(stp, sc)
            _, _, h = actor_apply(ap, tf, gf)
            vs.append(critic_apply(cp, h, priv_v(stp)))
        return jnp.stack(vs, axis=1)

    # ---------------- rollout: [B_self latest x4] + [B_opp learner x1 vs snapshot x3] ----------------
    def make_pool(side, env_key):
        n = B * pool_mult
        env_key, kp, kc = jax.random.split(env_key, 3)
        sc_, rnd, hb, ky = sample_contexts(side, kc, n)
        pool = init_single_ctx_v(jax.random.split(kp, n), sc_, rnd, hb, ky)
        return pool, ctx_v(pool), env_key

    def collect(ap, cp, gtp, side, opp_p, opp_live, sc, carry):
        """gtp = EMA target-GRP params (potential reward). opp_live=True -> opponent envs are self-play too."""
        st, ctxb, lseat, env_key, pol_key = carry
        pool, pool_ctx, env_key = make_pool(side, env_key)
        uses = jnp.zeros((B,), jnp.int32)
        ar = jnp.arange(B)

        def body(c, _):
            st, ctxb, lseat, uses, ek, pk = c
            ek, k_step, k_seat = jax.random.split(ek, 3)
            pk, k_act, k_opp = jax.random.split(pk, 3)
            tf, gf = obs_v(st, sc)
            mask = st.legal_action_mask
            cpl = st.current_player.astype(jnp.int32)
            lg, _, h = actor_apply(ap, tf, gf)
            ml = masked_logits(lg, mask)
            a = jax.random.categorical(k_act, ml)
            learner = jnp.ones((B,), bool)
            if B_opp > 0:
                lg_o, _, _ = actor_apply(opp_p, tf[B_self:], gf[B_self:])
                a_o = jax.random.categorical(k_opp, masked_logits(lg_o, mask[B_self:]))
                is_l = opp_live | (cpl[B_self:] == lseat[B_self:])
                a = a.at[B_self:].set(jnp.where(is_l, a[B_self:], a_o))
                learner = learner.at[B_self:].set(is_l)
            logp = jnp.take_along_axis(jax.nn.log_softmax(ml, -1), a[:, None], 1)[:, 0]
            sp = priv_v(st)
            # fp16 tile storage: v3 channels (ordinals / 24, ukeire / 32) are not multiples of 1/4
            tr = {'tf': tf.astype(F16), 'gf': gf, 'mask': mask, 'a': a,
                  'logp': logp, 'cp': cpl, 'sp': sp.astype(F16), 'val': critic_apply(cp, h, sp),
                  'lrn': learner}
            st_n, _ = step_train(st, a, jax.random.split(k_step, B))
            done = st_n.terminated
            r4 = phi_after_v(gtp, st_n) - grp_value_v(gtp, ctxb)  # potential reward with the EMA target GRP
            tr['r4'] = jnp.where(done[:, None], r4, 0.0).astype(F32)
            tr['done'] = done
            pv = done & opp_env & ~opp_live
            tr['opp_r'] = jnp.where(pv, r4[ar, lseat], 0.0).astype(F32)
            tr['opp_done'] = pv
            pidx = ar + B * (uses % pool_mult)
            st_o = tree_where(done, tree_take(pool, pidx), st_n)
            ctxb = jnp.where(done[:, None], pool_ctx[pidx], ctxb)
            lseat = jnp.where(done, jax.random.randint(k_seat, (B,), 0, NP), lseat)
            return (st_o, ctxb, lseat, uses + done.astype(jnp.int32), ek, pk), tr

        c, traj = jax.lax.scan(body, (st, ctxb, lseat, uses, env_key, pol_key), None, length=T)
        st, ctxb, lseat, _, env_key, pol_key = c
        v4_last = values_all_seats(ap, cp, st, sc)
        stats = {'episodes': traj['done'].sum(), 'learner_frac': traj['lrn'].astype(F32).mean(),
                 'opp_r_sum': traj['opp_r'].sum(), 'opp_eps': traj['opp_done'].sum()}
        return (st, ctxb, lseat, env_key, pol_key), traj, v4_last, stats

    # ---------------- per-player GAE (fp32, unchanged from Arm B) ----------------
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

    # ---------------- PPO + privileged critic + aux heads, learner-masked, 18x sym-augmented ----------------
    sched_a = optax.linear_schedule(args.lr, args.lr * 0.3, args.lr_decay_steps)
    opt_a = optax.chain(optax.clip_by_global_norm(args.max_grad_norm), optax.adamw(sched_a, weight_decay=1e-4))
    opt_c = optax.chain(optax.clip_by_global_norm(args.max_grad_norm), optax.adam(args.critic_lr))
    sym_v = jax.vmap(apply_sym18)
    sym_priv_v = jax.vmap(apply_sym18_priv)
    use_aux_def = args.aux_def_coef > 0.0
    use_aux_hand = args.aux_hand_coef > 0.0

    def update(ap, cp, aos, cos, ls, traj, v4_last, key):
        adv, ret = per_player_gae(traj, v4_last)
        Ntot = T * B
        keep = ('tf', 'gf', 'mask', 'a', 'logp', 'sp')
        flat = {k: traj[k].reshape((Ntot,) + traj[k].shape[2:]) for k in keep}
        w_f = traj['lrn'].reshape(Ntot).astype(F32)  # 0 on opponent-snapshot turns
        adv_f = adv.reshape(Ntot)
        if use_bucket:
            adv_f, nstats = bucket_normalize(adv_f, w_f, decision_bucket(flat['mask']), float(args.bucket_min_samples))
        else:
            wsum = jnp.maximum(w_f.sum(), 1.0)
            mu = (w_f * adv_f).sum() / wsum
            sd = jnp.sqrt((w_f * jnp.square(adv_f - mu)).sum() / wsum)
            adv_f = (adv_f - mu) / (sd + 1e-8)
            nstats = {'adv_raw_std': sd}
        ret_f = ret.reshape(Ntot)
        mbs = args.minibatch_size
        n_mb = Ntot // mbs

        def loss_fn(params, mb, scale):
            ap_, cp_ = params
            w = mb['w']
            wn = jnp.maximum(w.sum(), 1.0)
            wmean = lambda x: (w * x).sum() / wn  # noqa: E731
            tf = mb['tf'].astype(F32)
            lg, vpub, h = actor_apply(ap_, tf, mb['gf'])
            lpa = jax.nn.log_softmax(masked_logits(lg, mb['mask']), -1)
            nlp = jnp.take_along_axis(lpa, mb['a'][:, None], 1)[:, 0]
            ent = wmean(-jnp.where(mb['mask'], jnp.exp(lpa) * lpa, 0.0).sum(-1))
            lr_ = nlp - mb['logp']
            ratio = jnp.exp(lr_)
            pg = -wmean(jnp.minimum(ratio * mb['adv'], jnp.clip(ratio, 1 - args.clip_eps, 1 + args.clip_eps) * mb['adv']))
            vpub_loss = 0.5 * wmean(jnp.square(vpub - mb['ret']))
            sp = mb['sp'].astype(F32)
            vpriv = critic_apply(cp_, jax.lax.stop_gradient(h), sp)
            vpriv_loss = 0.5 * wmean(jnp.square(vpriv - mb['ret']))
            total = pg - args.ent_coef * ent + args.vf_coef * vpriv_loss + args.vpub_aux_coef * vpub_loss
            # Training-only auxiliary heads: NO stop_gradient(h) -> supervision shapes the public actor trunk.
            # s_priv is used ONLY as a label here, never as an input to the actor.
            aux_def_loss = jnp.zeros((), F32)
            aux_hand_loss = jnp.zeros((), F32)
            if use_aux_def:
                d = aux_def_apply(cp_['aux_def'], h)  # (mb, 37) fp32
                opp_can_win = sp[:, PC_OPP_CAN_WIN:PC_OPP_CAN_WIN + 3 * 34].reshape(-1, 3, 34) > 0.5
                t_tenpai = opp_can_win.any(axis=-1).astype(F32)  # (mb, 3)
                t_dealin = opp_can_win.any(axis=1).astype(F32)  # (mb, 34)
                bce = lambda z, y: optax.sigmoid_binary_cross_entropy(z, y).mean(-1)  # noqa: E731
                aux_def_loss = wmean(bce(d[:, :3], t_tenpai) + bce(d[:, 3:], t_dealin))
                total = total + args.aux_def_coef * aux_def_loss
            if use_aux_hand:
                ph = aux_hand_apply(cp_['aux_hand'], h)  # (mb, 102) counts / 4
                t_hand = sp[:, PC_OPP_HAND:PC_OPP_HAND + AUX_HAND_OUT]
                aux_hand_loss = wmean(jnp.square(ph - t_hand).mean(-1))
                total = total + args.aux_hand_coef * aux_hand_loss
            aux = {'pg': pg, 'ent': ent, 'vpub_loss': vpub_loss, 'vpriv_loss': vpriv_loss,
                   'aux_def_loss': aux_def_loss, 'aux_hand_loss': aux_hand_loss,
                   'approx_kl': wmean((ratio - 1.0) - lr_),
                   'clipfrac': wmean((jnp.abs(ratio - 1.0) > args.clip_eps).astype(F32))}
            return total * scale, aux

        def mb_step(c, inp):
            idx, kmb = inp
            ap_, cp_, aos_, cos_, ls_, halt = c
            mb = {k: v[idx] for k, v in flat.items()}
            mb['adv'], mb['ret'], mb['w'] = adv_f[idx], ret_f[idx], w_f[idx]
            if use_sym:  # per-sample group element; identity included (index 0)
                sym = jax.random.randint(kmb, (mbs,), 0, NUM_SYM18)
                mb['tf'], mb['a'], mb['mask'] = sym_v(mb['tf'], mb['a'], mb['mask'], sym)
                mb['sp'] = sym_priv_v(mb['sp'], sym)
            (_, aux), (ga, gc) = jax.value_and_grad(loss_fn, has_aux=True)((ap_, cp_), mb, ls_['scale'])
            inv = 1.0 / ls_['scale']
            ga = jax.tree_util.tree_map(lambda g: g * inv, ga)
            gc = jax.tree_util.tree_map(lambda g: g * inv, gc)
            finite = jnp.all(jnp.array([jnp.all(jnp.isfinite(g)) for g in jax.tree_util.tree_leaves((ga, gc))]))
            ua, aos_n = opt_a.update(ga, aos_, ap_)
            ap_n = optax.apply_updates(ap_, ua)
            uc, cos_n = opt_c.update(gc, cos_, cp_)
            cp_n = optax.apply_updates(cp_, uc)
            apply_ = finite & ~halt  # target-KL halt: params / opt state / loss scale frozen (no recompile)
            sel = lambda n, o: jax.tree_util.tree_map(lambda x, y: jnp.where(apply_, x, y), n, o)  # noqa: E731
            good = jnp.where(finite, ls_['good'] + 1, 0)
            grow = good >= args.loss_scale_window
            scale = jnp.where(finite, jnp.where(grow, ls_['scale'] * 2.0, ls_['scale']), ls_['scale'] * 0.5)
            ls_n = {'scale': jnp.clip(scale, 1.0, 2.0 ** 16), 'good': jnp.where(grow, 0, good)}
            ls_n = jax.tree_util.tree_map(lambda x, y: jnp.where(halt, y, x), ls_n, ls_)
            aux['finite'] = finite.astype(F32)
            return (sel(ap_n, ap_), sel(cp_n, cp_), sel(aos_n, aos_), sel(cos_n, cos_), ls_n, halt), aux

        def epoch(c, k):
            kp, km = jax.random.split(k)
            perm = jax.random.permutation(kp, Ntot)[: n_mb * mbs].reshape(n_mb, mbs)
            ran = ~c[-1]
            c, aux = jax.lax.scan(mb_step, c, (perm, jax.random.split(km, n_mb)))
            aux = jax.tree_util.tree_map(jnp.mean, aux)
            halt = c[-1] | ((args.target_kl > 0) & (aux['approx_kl'] > args.target_kl))
            return c[:-1] + (halt,), (aux, ran.astype(F32))

        (ap, cp, aos, cos, ls, halted), (auxs, ran) = jax.lax.scan(
            epoch, (ap, cp, aos, cos, ls, jnp.asarray(False)), jax.random.split(key, args.ppo_epochs))
        stats = jax.tree_util.tree_map(lambda x: (x * ran).sum() / ran.sum(), auxs)
        stats['epochs_run'] = ran.sum()
        stats['kl_halted'] = halted.astype(F32)
        stats.update(nstats)
        stats['loss_scale'] = ls['scale']
        return ap, cp, aos, cos, ls, stats

    def init_carry(k):
        k1, k2 = jax.random.split(k)
        st = init_single_ctx_v(
            jax.random.split(k1, B), jnp.full((B, NP), 250, jnp.int32), jnp.zeros((B,), jnp.int32),
            jnp.zeros((B,), jnp.int32), jnp.zeros((B,), jnp.int32))
        return st, ctx_v(st), jax.random.randint(k2, (B,), 0, NP)

    return {
        'collect': jax.jit(collect, donate_argnums=(7,)),
        'update': jax.jit(update, donate_argnums=(0, 1, 2, 3)),
        'side_run': jax.jit(side_run, donate_argnums=(1,)),
        'grp_train': jax.jit(grp_train),
        'grp_val_r2': jax.jit(grp_val_r2),
        'grp_ema': jax.jit(grp_ema_update),
        'init_side': jax.jit(init_side),
        'init_carry': jax.jit(init_carry),
        'opt_a': opt_a, 'opt_c': opt_c, 'grp_opt': grp_opt,
        'B_opp': B_opp, 'B_self': B_self,
    }


# ======================================================================================
# Seed-clustered Duplicate evaluation (1 learner vs 3 opponents, 4 seat rotations / deck seed) + telemetry
# ======================================================================================
TELEMETRY_KEYS = ('win', 'deal_in', 'riichi', 'call')


def build_eval(args, obs1):
    """Returns make_eval(opp_kind, opp_obs=None) -> jitted run(actor_p, opp_p, seed_keys, sc).

    opp_kind: 'shanten' | 'v2' (v2_ppgae encode_obs network) | 'actor' (phase2-family actor_apply with opp_obs).
    run returns (scores, terminated, seat, n_steps, kyoku_started (Bn,), events (Bn, 4)) where events are per-kyoku
    0/1 counts for the learner seat: [win (tsumo|ron), deal_in (an opponent's RON on our discard / chankan),
    riichi, call (pon / chi / open kan)].
    """
    env_eval = mahjax.make('red_4p', round_mode='half', order_points=[0, 0, 0, 0])
    obs_ours = jax.vmap(obs1, in_axes=(0, None))

    def make(opp, opp_obs=None):
        opp_obs_v = None if opp_obs is None else jax.vmap(opp_obs, in_axes=(0, None))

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
                tf, gf = obs_ours(st, sc)
                lg, _, _ = actor_apply(actor_p, tf, gf)
                ours = jnp.argmax(masked_logits(lg, mask), -1)
                if opp == 'shanten':
                    theirs = jax.vmap(shanten_greedy_action)(jax.vmap(env_eval.observe)(st), mask)
                elif opp == 'v2':
                    t2, g2 = jax.vmap(encode_obs)(jax.vmap(env_eval.observe)(st))
                    l2, _ = forward_network(opp_p, t2, g2, mask)
                    theirs = jnp.argmax(l2, -1)
                else:
                    t1, g1 = opp_obs_v(st, sc)
                    l1, _, _ = actor_apply(opp_p, t1, g1)
                    theirs = jnp.argmax(masked_logits(l1, mask), -1)
                cpl = st.current_player.astype(jnp.int32)
                is_me = cpl == seat
                a = jnp.where(is_me, ours, theirs).astype(jnp.int32)
                # ---- telemetry (learner seat), at most one count per kyoku per event type ----
                lp = st.round_state.last_player.astype(jnp.int32)
                ev = jnp.stack([
                    is_me & ((a == Action.TSUMO) | (a == Action.RON)),
                    (~is_me) & (a == Action.RON) & (lp == seat),
                    is_me & (a == Action.RIICHI),
                    is_me & (a >= Action.PON) & (a <= Action.CHI_R_RED),
                ], axis=-1) & (~st.terminated)[:, None]
                cnt = cnt + (ev & ~flag).astype(jnp.int32)
                flag = flag | ev
                keys = jax.vmap(jax.random.fold_in)(skeys, kc + 1)  # identical walls across rotations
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


def summarize_telemetry(kyoku, cnt):
    kyoku, cnt = np.asarray(kyoku, np.float64), np.asarray(cnt, np.float64)
    nk = max(float(kyoku.sum()), 1.0)
    out = {'kyoku': int(kyoku.sum())}
    for j, k in enumerate(TELEMETRY_KEYS):
        out[f'{k}_rate'] = round(float(cnt[:, j].sum()) / nk, 4)
    return out


# ======================================================================================
# Main
# ======================================================================================
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--train-seconds', type=float, default=600.0)
    ap.add_argument('--eval-seeds', type=int, default=32)
    ap.add_argument('--eval-every-sec', type=float, default=200.0)
    ap.add_argument('--eval-max-steps', type=int, default=3000)
    ap.add_argument('--eval-seed-base', type=int, default=90_000_000)
    ap.add_argument('--v2-params', type=str, default='/content/v2_ppgae_params.pkl')
    ap.add_argument('--arm-b-params', type=str, default='', help='Phase 2 Arm B actor pickle (head-to-head)')
    ap.add_argument('--arm-bplus-params', type=str, default='', help='Phase 2b Arm B+ actor pickle (B++ vs B+)')
    ap.add_argument('--out-dir', type=str, default='/content/out')
    ap.add_argument('--seed', type=int, default=20261202)
    ap.add_argument('--prng-impl', choices=['rbg', 'threefry2x32', 'unsafe_rbg'], default='rbg')
    # observation / ablations
    ap.add_argument('--obs-version', choices=['v1', 'v2', 'v3'], default='v3')
    ap.add_argument('--disable-sym18', action='store_true')
    ap.add_argument('--disable-pfsp', action='store_true')
    ap.add_argument('--disable-bucket-adv-norm', action='store_true', help='global advantage normalisation (as B+)')
    ap.add_argument('--bucket-min-samples', type=int, default=16)
    # PFSP-lite
    ap.add_argument('--pool-size', type=int, default=6)
    ap.add_argument('--snap-every', type=int, default=15)
    ap.add_argument('--pfsp-frac', type=float, default=0.5, help='fraction of num_envs playing 1 learner vs 3 snapshot')
    ap.add_argument('--pfsp-temp', type=float, default=0.1)
    ap.add_argument('--pfsp-ema', type=float, default=0.2)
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
    ap.add_argument('--aux-def-coef', type=float, default=0.2,
                    help='training-only BCE on actor trunk h (opp tenpai + deal-in tiles); 0 disables')
    ap.add_argument('--aux-hand-coef', type=float, default=0.1,
                    help='training-only MSE on actor trunk h (opp concealed counts (3,34)/4); 0 disables')
    ap.add_argument('--target-kl', type=float, default=0.025,
                    help='freeze remaining PPO epochs once an epoch mean approx_kl exceeds this; <=0 disables')
    ap.add_argument('--gamma-single', type=float, default=1.0)
    ap.add_argument('--gae-lambda', type=float, default=0.95)
    ap.add_argument('--loss-scale-init', type=float, default=2.0 ** 12)
    ap.add_argument('--loss-scale-window', type=int, default=500)
    ap.add_argument('--reset-pool-mult', type=int, default=3)
    # GRP / side self-play
    ap.add_argument('--side-envs', type=int, default=256)
    ap.add_argument('--side-steps', type=int, default=64)
    ap.add_argument('--grp-buffer-games', type=int, default=4096)
    ap.add_argument('--grp-warmup-games', type=int, default=256)
    ap.add_argument('--grp-steps', type=int, default=16)
    ap.add_argument('--grp-batch', type=int, default=2048)
    ap.add_argument('--grp-lr', type=float, default=1e-3)
    ap.add_argument('--grp-ema', type=float, default=0.99,
                    help='EMA of the GRP params used for the potential reward; <=0 -> online GRP (B+)')
    ap.add_argument('--pass-init-bias', type=float, default=2.5,
                    help='Initial policy logit bias on Action.PASS to prevent 95%% call collapse at iter 0')
    ap.add_argument('--riichi-init-bias', type=float, default=1.0,
                    help='Initial policy logit bias on Action.RIICHI so concealed tenpai explores riichi fairly')
    ap.add_argument('--log-every', type=int, default=5)
    args = ap.parse_args()
    assert (args.num_envs * args.rollout_len) % args.minibatch_size == 0
    assert 0.0 <= args.pfsp_frac < 1.0 and args.pool_size >= 1 and args.snap_every >= 1
    assert 0.0 <= args.grp_ema < 1.0
    return args


def _load_opponent_actor(path, label):
    """-> (params, obs_name) or (None, None). The obs version is inferred from the checkpoint's input dims."""
    if not path:
        return None, None
    if not Path(path).exists():
        print(f'{TAG} WARNING: {label} params {path} not found -> head-to-head skipped', flush=True)
        return None, None
    p = _load_pickle_tree(path)
    dims = obs_dims_of(p)
    assert dims in OBS_BY_DIMS, f'unexpected {label} obs dims {dims}'
    name = OBS_BY_DIMS[dims]
    print(f'{TAG} {label} params loaded (obs={name} {dims})', flush=True)
    return p, name


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'{TAG} devices={jax.devices()} jax={jax.__version__} mahjax={getattr(mahjax, "__version__", "?")}', flush=True)
    print(f'{TAG} args={json.dumps(vars(args))}', flush=True)

    obs1, n_tc, n_gd = OBS_VERSIONS[args.obs_version]
    # shanten cache: device_put ONCE, passed as a jit ARGUMENT everywhere (dummy when unused)
    sc = jnp.zeros((9,), jnp.uint32) if args.obs_version == 'v1' else load_shanten_cache_flat()
    print(f'{TAG} obs={args.obs_version} ({n_tc} tile ch, {n_gd} glob) shanten_cache={sc.shape} {sc.dtype}', flush=True)
    armb_p, armb_obs = _load_opponent_actor(args.arm_b_params, 'Arm B')
    bplus_p, bplus_obs = _load_opponent_actor(args.arm_bplus_params, 'Arm B+')
    if (armb_obs not in (None, 'v1') or bplus_obs not in (None, 'v1')) and args.obs_version == 'v1':
        sc = load_shanten_cache_flat()  # an opponent needs the real cache

    fns = build(args, obs1)
    make_eval = build_eval(args, obs1)
    print(f'{TAG} rollout split: {fns["B_self"]} latest-vs-latest + {fns["B_opp"]} learner-vs-snapshot envs', flush=True)

    env_key = jax.random.PRNGKey(args.seed)
    pol_key = jax.random.key(args.seed + 1, impl=args.prng_impl)
    env_key, k_a, k_c, k_g, k_side, k_car = jax.random.split(env_key, 6)
    actor_p = init_actor(k_a, n_tc, n_gd, args.d_model, args.n_blocks, args.hidden)
    if args.pass_init_bias != 0.0 or args.riichi_init_bias != 0.0:
        b = actor_p['pi']['b']
        b = b.at[int(Action.PASS)].set(jnp.float32(args.pass_init_bias))
        b = b.at[int(Action.RIICHI)].set(jnp.float32(args.riichi_init_bias))
        actor_p = {**actor_p, 'pi': {**actor_p['pi'], 'b': b}}
        print(f'{TAG} init policy bias: PASS={args.pass_init_bias:+.2f}, RIICHI={args.riichi_init_bias:+.2f}', flush=True)
    critic_p = init_critic(k_c, args.hidden)
    if args.aux_def_coef > 0.0:  # extra keys are ignored by critic_apply; trained by opt_c
        critic_p['aux_def'] = init_aux_def(jax.random.fold_in(k_c, 1), args.hidden)
    if args.aux_hand_coef > 0.0:
        critic_p['aux_hand'] = init_aux_hand(jax.random.fold_in(k_c, 2), args.hidden)
    grp_p = init_grp(k_g)
    aos = fns['opt_a'].init(actor_p)
    cos = fns['opt_c'].init(critic_p)
    gos = fns['grp_opt'].init(grp_p)
    ls = {'scale': jnp.asarray(args.loss_scale_init, jnp.float32), 'good': jnp.zeros((), jnp.int32)}
    n_actor = sum(int(x.size) for x in jax.tree_util.tree_leaves(actor_p))
    n_critic = sum(int(x.size) for x in jax.tree_util.tree_leaves(critic_p))
    print(f'{TAG} actor params={n_actor:,} critic(priv)+aux params={n_critic:,}', flush=True)

    side = fns['init_side'](k_side)
    st0, ctx0, lseat0 = fns['init_carry'](k_car)
    carry = (st0, ctx0, lseat0, env_key, pol_key)

    v2_p = _load_pickle_tree(args.v2_params) if Path(args.v2_params).exists() else None
    if v2_p is None:
        print(f'{TAG} WARNING: {args.v2_params} not found -> v2_ppgae duplicate eval skipped', flush=True)
    eval_keys = jax.vmap(jax.random.PRNGKey)(jnp.arange(args.eval_seeds) + args.eval_seed_base)
    pool = SnapshotPool(args.pool_size, args.pfsp_temp, args.pfsp_ema, np.random.default_rng(args.seed + 6))
    live_true, live_false = jnp.asarray(True), jnp.asarray(False)
    ema = float(args.grp_ema)

    # ---- JIT warm-up on throwaway copies (excluded from the training clock) ----
    t_c = time.perf_counter()
    wk = jax.random.PRNGKey(7)
    wpk = jax.random.key(8, impl=args.prng_impl)
    s_tmp, _, _ = fns['side_run'](actor_p, _copy_tree(side), wk, wpk, sc)
    jax.block_until_ready(fns['grp_train'](grp_p, gos, s_tmp, wk))
    jax.block_until_ready(fns['grp_val_r2'](grp_p, s_tmp, wk))
    jax.block_until_ready(fns['grp_ema'](grp_p, grp_p, jnp.float32(ema)))
    del s_tmp
    st_w, ctx_w, ls_w = fns['init_carry'](wk)
    carry_w = (st_w, ctx_w, ls_w, jax.random.PRNGKey(9), jax.random.key(10, impl=args.prng_impl))
    c_tmp, traj, v4, _ = fns['collect'](actor_p, critic_p, grp_p, side, actor_p, live_false, sc, carry_w)
    out_tmp = fns['update'](_copy_tree(actor_p), _copy_tree(critic_p), _copy_tree(aos), _copy_tree(cos),
                            _copy_tree(ls), traj, v4, wk)
    jax.block_until_ready(out_tmp)
    del c_tmp, traj, v4, out_tmp
    compile_sec = time.perf_counter() - t_c
    print(f'{TAG} JIT warm-up (excluded from budget): {compile_sec:.1f}s', flush=True)

    # (name, opponent params, jitted eval fn); evals compile lazily at the first eval (eval time is off the clock)
    opps = [('shanten', {}, make_eval('shanten'))]
    if v2_p is not None:
        opps.append(('v2', v2_p, make_eval('v2')))
    if armb_p is not None:
        opps.append(('armb', armb_p, make_eval('actor', OBS_VERSIONS[armb_obs][0])))
    if bplus_p is not None:
        opps.append(('bplus', bplus_p, make_eval('actor', OBS_VERSIONS[bplus_obs][0])))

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
    tot = {'decisions': 0, 'learner_decisions': 0, 'episodes': 0, 'side_hanchans': 0, 'snapshots': 0}
    next_eval = args.eval_every_sec
    side_env_key = jax.random.PRNGKey(args.seed + 2)
    side_pol_key = jax.random.key(args.seed + 3, impl=args.prng_impl)
    g_key = jax.random.PRNGKey(args.seed + 4)
    u_key = jax.random.PRNGKey(args.seed + 5)

    # zero-base GRP warm-up: counted INSIDE the training budget
    t0 = time.perf_counter()
    while int(side['count']) < args.grp_warmup_games and train_sec + (time.perf_counter() - t0) < args.train_seconds:
        side, side_env_key, side_pol_key = fns['side_run'](actor_p, side, side_env_key, side_pol_key, sc)
        g_key, gk = jax.random.split(g_key)
        grp_p, gos, _ = fns['grp_train'](grp_p, gos, side, gk)
        jax.block_until_ready(grp_p)
    train_sec += time.perf_counter() - t0
    grp_t = _copy_tree(grp_p)  # EMA target starts at the warmed-up GRP
    r2w, _ = fns['grp_val_r2'](grp_p, side, jax.random.PRNGKey(12345))
    print(f'{TAG} GRP warm-up: {int(side["count"])} hanchans in {train_sec:.1f}s (budgeted) val_r2={float(r2w):.3f}',
          flush=True)

    while train_sec < args.train_seconds:
        t0 = time.perf_counter()
        side, side_env_key, side_pol_key = fns['side_run'](actor_p, side, side_env_key, side_pol_key, sc)
        g_key, gk = jax.random.split(g_key)
        grp_p, gos, gl = fns['grp_train'](grp_p, gos, side, gk)
        grp_t = fns['grp_ema'](grp_t, grp_p, jnp.float32(ema)) if ema > 0.0 else grp_p
        oi = None if args.disable_pfsp else pool.sample()
        opp_p, live = (actor_p, live_true) if oi is None else (pool.items[oi]['params'], live_false)
        carry, traj, v4, cstats = fns['collect'](actor_p, critic_p, grp_t, side, opp_p, live, sc, carry)
        u_key, uk = jax.random.split(u_key)
        actor_p, critic_p, aos, cos, ls, ustats = fns['update'](actor_p, critic_p, aos, cos, ls, traj, v4, uk)
        jax.block_until_ready(actor_p)
        pool.record(oi, float(cstats['opp_r_sum']), int(cstats['opp_eps']))
        it += 1
        if not args.disable_pfsp and it % args.snap_every == 0:
            pool.add(actor_p, it)
            tot['snapshots'] += 1
        train_sec += time.perf_counter() - t0
        tot['decisions'] += args.num_envs * args.rollout_len
        tot['learner_decisions'] += int(round(float(cstats['learner_frac']) * args.num_envs * args.rollout_len))
        tot['episodes'] += int(cstats['episodes'])
        tot['side_hanchans'] = int(side['count'])
        if it % args.log_every == 0 or it == 1:
            row = {'iter': it, 'train_sec': round(train_sec, 1), **tot,
                   **{k: _f(v) for k, v in ustats.items()}, **{k: _f(v) for k, v in cstats.items()},
                   'grp_ce': _f(gl), 'opp_snapshot_it': None if oi is None else pool.items[oi]['it']}
            history.append(row)
            bk = ' '.join(f'{nm[:4]}={row.get(f"bkt_{nm}_frac", float("nan")):.2f}' for nm in BUCKET_NAMES)
            print(f'{TAG} it={it} t={train_sec:.0f}s dec={tot["decisions"]:,} ({tot["decisions"] / train_sec:,.0f}/s) '
                  f'ep={tot["episodes"]:,} side_h={tot["side_hanchans"]:,} pg={row["pg"]:+.4f} ent={row["ent"]:.3f} '
                  f'kl={row["approx_kl"]:.4f} ep_run={row["epochs_run"]:.0f} aux_def={row["aux_def_loss"]:.4f} '
                  f'aux_hand={row["aux_hand_loss"]:.4f} vpub={row["vpub_loss"]:.4f} vpriv={row["vpriv_loss"]:.4f} '
                  f'grp_ce={row["grp_ce"]:.4f} bkt[{bk}] lrn={row["learner_frac"]:.2f} opp={row["opp_snapshot_it"]} '
                  f'pool={len(pool.items)} ls={row["loss_scale"]:.0f}', flush=True)
        if train_sec >= next_eval and train_sec < args.train_seconds:
            evals_log.append(run_eval(f'it{it}', train_sec, grp_p, grp_t))  # eval time NOT on the training clock
            next_eval += args.eval_every_sec

    final = run_eval('final', train_sec, grp_p, grp_t)
    evals_log.append(final)

    with (out_dir / 'actor_params_Bplusplus.pkl').open('wb') as f:
        pickle.dump(_np_tree(actor_p), f)
    with (out_dir / 'critic_params_Bplusplus.pkl').open('wb') as f:
        pickle.dump(_np_tree(critic_p), f)
    with (out_dir / 'grp_params_Bplusplus.pkl').open('wb') as f:  # online GRP, same format as B / B+
        pickle.dump(_np_tree(grp_p), f)
    with (out_dir / 'grp_target_params_Bplusplus.pkl').open('wb') as f:  # EMA target used for the reward
        pickle.dump(_np_tree(grp_t), f)
    report = {
        'arm': 'B++', 'arm_name': ARM_NAME, 'args': vars(args),
        'features': {
            'obs_version': args.obs_version, 'tile_channels': n_tc, 'glob_dim': n_gd,
            'shanten_obs': args.obs_version in ('v2', 'v3'), 'defense_ukeire_obs': args.obs_version == 'v3',
            'traj_tile_storage': 'float16',
            'sym18': not args.disable_sym18, 'pfsp': not args.disable_pfsp,
            'bucket_adv_norm': not args.disable_bucket_adv_norm, 'bucket_min_samples': args.bucket_min_samples,
            'bucket_rule': 'win_riichi: TSUMO|RON|RIICHI legal; call: PASS|PON..CHI_R_RED legal; discard: rest',
            'grp_ema': ema, 'grp_reward_source': 'ema_target' if ema > 0.0 else 'online',
            'aux_def_coef': float(args.aux_def_coef), 'aux_hand_coef': float(args.aux_hand_coef),
            'aux_heads_in_actor_params': False,
            'eval_opponents': [o for o, _, _ in opps], 'arm_b_obs': armb_obs, 'arm_bplus_obs': bplus_obs,
            'telemetry': list(TELEMETRY_KEYS) + ['per kyoku, learner seat, max 1 count / kyoku / type'],
            'B_self': fns['B_self'], 'B_opp': fns['B_opp'],
        },
        'jax_version': jax.__version__,
        'jax_devices': [str(d) for d in jax.devices()],
        'jax_device_kinds': [getattr(d, 'device_kind', str(d)) for d in jax.devices()],
        'actor_params': n_actor, 'critic_priv_aux_params': n_critic,
        'compile_sec_excluded': round(compile_sec, 1), 'train_sec_used': round(train_sec, 1),
        'iterations': it, 'totals': tot, 'snapshot_pool': pool.summary(),
        'final': final, 'eval_checkpoints': evals_log, 'history': history,
    }
    (out_dir / 'phase2c_arm_bplusplus_report.json').write_text(json.dumps(report, indent=2))
    print(f'{TAG} DONE -> {out_dir}/phase2c_arm_bplusplus_report.json', flush=True)


if __name__ == '__main__':
    main()
