"""Training-Time CRN (Common Random Numbers) Branching Advantage for Riichi Mahjong (Opus Step 1).

Uses Mahjax's JAX pytree states to branch critical low-S/N decisions (Riichi vs Dama, and Call vs Pass)
across K shared unseen-wall permutations w_1..w_K, so that both branches see the same future draws.

Known limitations (this is a variance-reduction heuristic, NOT an unbiased advantage estimator):
  1. Opponent hands are NOT resampled. `permute_unseen_wall` shuffles only the live wall; the true concealed
     hands of the three opponents (and the dead wall) stay fixed in every world. The K worlds are therefore
     draws from p(future wall | true full state), not from the acting player's posterior p(state | observation),
     and the resulting target conditions on hidden information the policy cannot see.
  2. Rollouts are greedy (argmax) under the current policy for all four seats, not samples of the stochastic
     training policy.
  3. `dama_mode='sustained'` (default, used by every run published up to 2026-12-04) forbids RIICHI for the
     branching seat for the REST of the round, so it estimates Q(riichi) - Q(never riichi this round), which is
     not Q(riichi) - Q(dama now) under the current policy. `dama_mode='one_turn'` forbids RIICHI only at the
     branching decision and lets the policy riichi later.
  4. Harvesting takes the first valid rows in environment order (low-index = self-play environments) and, per
     environment, only the LAST riichi-/call-legal state seen in the harvest window.
  5. The confidence weight |A| / se uses se = std(ddof=0) / sqrt(K) with K = 16, and tau = 0.05 sharpens the
     sigmoid target, so a noisy estimate can still produce a strong target.
  6. The auxiliary update reuses the PPO actor optimizer state (shared Adam moments).
No controlled ablation isolates the effect of this auxiliary loss from continued training.

Functions:
  - permute_unseen_wall(state, key): exact JIT/vmap-safe permutation of live wall [last_deck_ix..next_deck_ix]
  - crn_riichi_vs_dama(env, st0, actor_p, grp_t, sc, key, K=16, max_steps=120):
      returns (A_crn, se, r_R_mean, r_D_mean, deltas)
  - crn_call_vs_pass(env, st0, actor_p, grp_t, sc, key, K=16, max_steps=120):
      returns (A_crn, se, r_C_mean, r_P_mean, deltas)
"""
from __future__ import annotations

import functools
import jax
import jax.numpy as jnp
from mahjax.common.action import Action

from fast_mahjax import (
    fast_observe_river_tokens,
    FAST_GLOB_DIM_V5,
    FAST_GLOB_DIM_V6,
    fast_observe_v5,
    fast_observe_v6,
    fast_observe_v7,
    step_skip_forced,
)
from phase2_ab_trainer import F32, masked_logits, phi_after
from phase2d_arm_bplusplus_v2 import actor_apply_v2, attn_obs_dims_of
from phase3_v4_modules import actor_apply_v4, is_v4_actor_params

_IDX136 = jnp.arange(136, dtype=jnp.int32)
_A_RIICHI = int(Action.RIICHI)
_A_PASS = int(Action.PASS)
_CALL_MASK = jnp.zeros((87,), dtype=bool).at[int(Action.PON):int(Action.CHI_R_RED) + 1].set(True)


def permute_unseen_wall(state, key):
    """Permute ONLY the unseen live wall deck[last_deck_ix .. next_deck_ix] (inclusive).
    Dead wall [0..last_deck_ix-1] and already-drawn [next_deck_ix+1..135] are untouched.
    100% JIT/vmap-safe with no dynamic slicing."""
    rs = state.round_state
    lo = rs.last_deck_ix.astype(jnp.int32)
    hi = rs.next_deck_ix.astype(jnp.int32)
    in_wall = (_IDX136 >= lo) & (_IDX136 <= hi)
    u = jax.random.uniform(key, (136,), dtype=F32)
    sort_key = jnp.where(
        in_wall,
        u,
        jnp.where(_IDX136 < lo, _IDX136.astype(F32) - 1000.0, _IDX136.astype(F32) + 1000.0),
    )
    perm = jnp.argsort(sort_key)
    new_deck = rs.deck[perm]
    return state.replace(round_state=rs.replace(deck=new_deck))


def _policy_logits(ap, st, sc):
    n_tc, n_gd = attn_obs_dims_of(ap)
    if n_gd > FAST_GLOB_DIM_V6:
        tf, gf = fast_observe_v7(st, sc)
    elif n_gd > FAST_GLOB_DIM_V5:
        tf, gf = fast_observe_v6(st, sc)
    else:
        tf, gf = fast_observe_v5(st, sc)
    tok, tid, tv = fast_observe_river_tokens(st)
    if is_v4_actor_params(ap):
        lg, _, _ = actor_apply_v4(ap, tf[..., :n_tc], gf[..., :n_gd], tok, tid, tv)
    else:
        lg, _, _ = actor_apply_v2(ap, tf[..., :n_tc], gf[..., :n_gd], tok, tid, tv)
    return lg


from call_shanten import GUARD_MODES, call_guard_blocked


def _eff_mask(st, sc, guard_mode: str):
    mask = st.legal_action_mask
    if guard_mode == 'off':
        return mask
    return mask & ~call_guard_blocked(st, sc, guard_mode)


def _rollout_one(env, st_init, ap, grp_t, sc, seat, key, forbid_riichi_seat=-1, max_steps=120,
                 guard_mode: str = 'off'):
    """Deterministic (greedy) rollout to kyoku termination under actor policy ap.
    Uses shared `key` for env step RNG (CRN across branches)."""
    step_fn = functools.partial(step_skip_forced, env)

    def cond(c):
        st, i, _ = c
        return (~st.terminated) & (i < max_steps)

    def body(c):
        st, i, k = c
        k, ks = jax.random.split(k)
        lg = _policy_logits(ap, st, sc)
        raw_mask = st.legal_action_mask
        if guard_mode == 'off':
            mask = raw_mask
        else:
            is_actor = st.current_player.astype(jnp.int32) == jnp.asarray(seat, dtype=jnp.int32)
            mask = jnp.where(is_actor, raw_mask & ~call_guard_blocked(st, sc, guard_mode), raw_mask)
        is_forbid = (jnp.asarray(forbid_riichi_seat, dtype=jnp.int32) >= 0) & (
            st.current_player.astype(jnp.int32) == jnp.asarray(forbid_riichi_seat, dtype=jnp.int32)
        )
        # Only mask RIICHI if another action is legal
        other_legal = mask.at[_A_RIICHI].set(False).any()
        mask = jnp.where(is_forbid & other_legal, mask.at[_A_RIICHI].set(False), mask)
        a = jnp.argmax(masked_logits(lg, mask)).astype(jnp.int32)
        st_n, _ = step_fn(st, a, ks)
        return st_n, i + 1, k

    st_end, _, _ = jax.lax.while_loop(cond, body, (st_init, jnp.int32(0), key))
    r4 = phi_after(grp_t, st_end)
    return r4[seat]


def crn_riichi_vs_dama(env, st0, ap, grp_t, sc, key, K: int = 16, max_steps: int = 120,
                       dama_mode: str = 'sustained', guard_mode: str = 'off'):
    """Evaluate Q_CRN(RIICHI) - Q_CRN(DAMA) from a single state `st0` where RIICHI is legal.
    dama_mode: 'sustained' = RIICHI forbidden for this seat until the round ends; 'one_turn' = only now.
    Returns (A_crn, se, r_R_mean, r_D_mean, deltas(K,))."""
    step_fn = functools.partial(step_skip_forced, env)
    assert dama_mode in ('sustained', 'one_turn'), dama_mode
    assert guard_mode in GUARD_MODES, guard_mode
    seat = st0.current_player.astype(jnp.int32)
    forbid_seat = seat if dama_mode == 'sustained' else jnp.int32(-1)
    mask0 = st0.legal_action_mask
    lg0 = _policy_logits(ap, st0, sc)

    # Action R: RIICHI
    a_R = jnp.int32(_A_RIICHI)
    # Action D: best legal non-RIICHI action (discard)
    mask_D = mask0.at[_A_RIICHI].set(False)
    a_D = jnp.argmax(masked_logits(lg0, mask_D)).astype(jnp.int32)

    keys = jax.random.split(key, K)

    def one_world(k_w):
        k_perm, k_step, k_roll = jax.random.split(k_w, 3)
        st_w = permute_unseen_wall(st0, k_perm)
        st_R, _ = step_fn(st_w, a_R, k_step)
        st_D, _ = step_fn(st_w, a_D, k_step)
        r_R = _rollout_one(env, st_R, ap, grp_t, sc, seat, k_roll, forbid_riichi_seat=-1,
                           max_steps=max_steps, guard_mode=guard_mode)
        r_D = _rollout_one(env, st_D, ap, grp_t, sc, seat, k_roll, forbid_riichi_seat=forbid_seat,
                           max_steps=max_steps, guard_mode=guard_mode)
        return r_R, r_D

    r_Rs, r_Ds = jax.vmap(one_world)(keys)
    deltas = r_Rs - r_Ds
    a_crn = jnp.mean(deltas)
    se = jnp.std(deltas) / jnp.sqrt(jnp.float32(K))
    return a_crn, se, jnp.mean(r_Rs), jnp.mean(r_Ds), deltas


def crn_call_vs_pass(env, st0, ap, grp_t, sc, key, K: int = 16, max_steps: int = 120,
                     guard_mode: str = 'off'):
    """Evaluate Q_CRN(Best Call) - Q_CRN(PASS) from a single state `st0` where a call + PASS are legal.
    Returns (A_crn, se, r_C_mean, r_P_mean, deltas(K,))."""
    step_fn = functools.partial(step_skip_forced, env)
    assert guard_mode in GUARD_MODES, guard_mode
    seat = st0.current_player.astype(jnp.int32)
    mask0 = _eff_mask(st0, sc, guard_mode)
    lg0 = _policy_logits(ap, st0, sc)

    mask_C = mask0 & _CALL_MASK
    a_C = jnp.argmax(masked_logits(lg0, mask_C)).astype(jnp.int32)
    a_P = jnp.int32(_A_PASS)

    keys = jax.random.split(key, K)

    def one_world(k_w):
        k_perm, k_step, k_roll = jax.random.split(k_w, 3)
        st_w = permute_unseen_wall(st0, k_perm)
        st_C, _ = step_fn(st_w, a_C, k_step)
        st_P, _ = step_fn(st_w, a_P, k_step)
        r_C = _rollout_one(env, st_C, ap, grp_t, sc, seat, k_roll, forbid_riichi_seat=-1,
                           max_steps=max_steps, guard_mode=guard_mode)
        r_P = _rollout_one(env, st_P, ap, grp_t, sc, seat, k_roll, forbid_riichi_seat=-1,
                           max_steps=max_steps, guard_mode=guard_mode)
        return r_C, r_P

    r_Cs, r_Ps = jax.vmap(one_world)(keys)
    deltas = r_Cs - r_Ps
    a_crn = jnp.mean(deltas)
    se = jnp.std(deltas) / jnp.sqrt(jnp.float32(K))
    return a_crn, se, jnp.mean(r_Cs), jnp.mean(r_Ps), deltas


def make_crn_aux_step(env, opt_a, n_crn: int = 16, K: int = 16, crn_tau: float = 0.05,
                      crn_coef: float = 0.5, crn_call_coef: float = 0.5,
                      harvest_steps: int = 24, max_steps: int = 100, dama_mode: str = 'sustained',
                      guard_mode: str = 'off'):
    """Build a JIT-compiled training-time CRN branching auxiliary update step.
    Harvests up to `n_crn` Riichi-legal and `n_crn` Call-legal states from a live
    env-state batch, evaluates K-world CRN advantages (stop_gradient), and applies
    one confidence-weighted soft-target BCE update to actor_params via opt_a."""
    import optax
    assert guard_mode in GUARD_MODES, guard_mode

    step_fn = functools.partial(step_skip_forced, env)
    v_step = jax.vmap(step_fn, in_axes=(0, 0, 0))
    v_logits = jax.vmap(_policy_logits, in_axes=(None, 0, None))

    def _select_top_k(st_buf, has_buf, k_sel):
        # Stable selection of up to k_sel valid states (True sorts before False via ~has_buf)
        order = jnp.argsort(~has_buf)[:k_sel]
        st_sel = jax.tree_util.tree_map(lambda x: x[order], st_buf)
        valid_sel = has_buf[order]
        return st_sel, valid_sel

    def _eval_riichi_one(st0, ap, grp_t, sc, key):
        mask0 = st0.legal_action_mask
        lg0 = _policy_logits(ap, st0, sc)
        mask_D = mask0.at[_A_RIICHI].set(False)
        a_D = jnp.argmax(masked_logits(lg0, mask_D)).astype(jnp.int32)
        a_crn, se, _, _, _ = crn_riichi_vs_dama(env, st0, ap, grp_t, sc, key, K=K, max_steps=max_steps,
                                                  dama_mode=dama_mode, guard_mode=guard_mode)
        return a_crn, se, a_D

    def _eval_call_one(st0, ap, grp_t, sc, key):
        mask0 = _eff_mask(st0, sc, guard_mode)
        lg0 = _policy_logits(ap, st0, sc)
        mask_C = mask0 & _CALL_MASK
        a_C = jnp.argmax(masked_logits(lg0, mask_C)).astype(jnp.int32)
        a_crn, se, _, _, _ = crn_call_vs_pass(env, st0, ap, grp_t, sc, key, K=K, max_steps=max_steps,
                                              guard_mode=guard_mode)
        return a_crn, se, a_C

    v_eval_r = jax.vmap(_eval_riichi_one, in_axes=(0, None, None, None, 0))
    v_eval_c = jax.vmap(_eval_call_one, in_axes=(0, None, None, None, 0))

    @jax.jit
    def crn_aux_step(ap, aos, grp_t, sc, st_batch, key, lr_scale=jnp.float32(1.0)):
        B = st_batch.current_player.shape[0]
        k_harv, k_r, k_c = jax.random.split(key, 3)

        # 1) Harvest on-policy Riichi-legal and Call-legal states from st_batch
        has_r0 = jnp.zeros((B,), dtype=jnp.bool_)
        has_c0 = jnp.zeros((B,), dtype=jnp.bool_)

        def _harvest_body(carry, _):
            st, st_r, has_r, st_c, has_c, k = carry
            k, ks, ka = jax.random.split(k, 3)
            m = st.legal_action_mask if guard_mode == 'off' else jax.vmap(
                lambda st_: _eff_mask(st_, sc, guard_mode))(st)
            is_r = (~st.terminated) & m[:, _A_RIICHI] & m.at[:, _A_RIICHI].set(False).any(axis=-1)
            is_c = (~st.terminated) & m[:, _A_PASS] & (m & _CALL_MASK[None, :]).any(axis=-1)

            def _upd_buf(buf, cur, cond):
                return jax.tree_util.tree_map(
                    lambda b, x: jnp.where(cond.reshape((B,) + (1,) * (x.ndim - 1)), x, b),
                    buf, cur,
                )

            st_r = _upd_buf(st_r, st, is_r)
            has_r = has_r | is_r
            st_c = _upd_buf(st_c, st, is_c)
            has_c = has_c | is_c

            lg = v_logits(ap, st, sc)
            ml = masked_logits(lg, m)
            a = jax.random.categorical(ka, ml, axis=-1).astype(jnp.int32)
            st_n, _ = v_step(st, a, jax.random.split(ks, B))
            return (st_n, st_r, has_r, st_c, has_c, k), None

        (_, st_r_buf, has_r_buf, st_c_buf, has_c_buf, _), _ = jax.lax.scan(
            _harvest_body,
            (st_batch, st_batch, has_r0, st_batch, has_c0, k_harv),
            None,
            length=harvest_steps,
        )

        st_r_sel, val_r = _select_top_k(st_r_buf, has_r_buf, n_crn)
        st_c_sel, val_c = _select_top_k(st_c_buf, has_c_buf, n_crn)

        # 2) Compute CRN advantages (strictly stop_gradient)
        A_r, se_r, a_D = jax.lax.stop_gradient(v_eval_r(st_r_sel, ap, grp_t, sc, jax.random.split(k_r, n_crn)))
        A_c, se_c, a_C = jax.lax.stop_gradient(v_eval_c(st_c_sel, ap, grp_t, sc, jax.random.split(k_c, n_crn)))

        p_tgt_r = jax.nn.sigmoid(A_r / jnp.float32(crn_tau))
        p_tgt_c = jax.nn.sigmoid(A_c / jnp.float32(crn_tau))
        w_r = jnp.clip(jnp.abs(A_r) / (se_r + jnp.float32(1e-4)), 0.0, 2.0) * val_r.astype(jnp.float32)
        w_c = jnp.clip(jnp.abs(A_c) / (se_c + jnp.float32(1e-4)), 0.0, 2.0) * val_c.astype(jnp.float32)
        idx = jnp.arange(n_crn)

        # 3) Confidence-weighted calibrated BCE loss on (RIICHI vs a_D) and (a_C vs PASS)
        def _loss_fn(p):
            lg_r = v_logits(p, st_r_sel, sc)
            ld_r = lg_r[:, _A_RIICHI] - lg_r[idx, a_D]
            bce_r = optax.sigmoid_binary_cross_entropy(ld_r, p_tgt_r)
            loss_r = jnp.sum(w_r * bce_r) / (jnp.sum(w_r) + jnp.float32(1e-6))

            lg_c = v_logits(p, st_c_sel, sc)
            ld_c = lg_c[idx, a_C] - lg_c[:, _A_PASS]
            bce_c = optax.sigmoid_binary_cross_entropy(ld_c, p_tgt_c)
            loss_c = jnp.sum(w_c * bce_c) / (jnp.sum(w_c) + jnp.float32(1e-6))

            total = jnp.float32(crn_coef) * loss_r + jnp.float32(crn_call_coef) * loss_c
            return total, (loss_r, loss_c, jax.nn.sigmoid(ld_r), jax.nn.sigmoid(ld_c))

        (loss, (loss_r, loss_c, pr_r, pr_c)), grads = jax.value_and_grad(_loss_fn, has_aux=True)(ap)
        # Guard against NaN/Inf gradients
        g_fin = jax.tree_util.tree_reduce(lambda a, b: a & jnp.all(jnp.isfinite(b)), grads, jnp.asarray(True))
        updates, aos_n = opt_a.update(grads, aos, ap)
        updates = jax.tree_util.tree_map(lambda u: u * lr_scale, updates)
        ap_n = optax.apply_updates(ap, updates)
        ap_out = jax.tree_util.tree_map(lambda n, o: jnp.where(g_fin, n, o), ap_n, ap)
        aos_out = jax.tree_util.tree_map(lambda n, o: jnp.where(g_fin, n, o), aos_n, aos)

        vr_f = val_r.astype(jnp.float32)
        vc_f = val_c.astype(jnp.float32)
        stats = {
            'crn_loss_r': loss_r,
            'crn_loss_c': loss_c,
            'crn_n_r': jnp.sum(vr_f),
            'crn_n_c': jnp.sum(vc_f),
            'crn_dama_tgt': jnp.sum(((A_r < 0.0).astype(jnp.float32)) * vr_f) / (jnp.sum(vr_f) + 1e-6),
            'crn_call_tgt': jnp.sum(((A_c > 0.0).astype(jnp.float32)) * vc_f) / (jnp.sum(vc_f) + 1e-6),
            'crn_p_riichi': jnp.sum(pr_r * vr_f) / (jnp.sum(vr_f) + 1e-6),
            'crn_p_call': jnp.sum(pr_c * vc_f) / (jnp.sum(vc_f) + 1e-6),
            'crn_finite': g_fin.astype(jnp.float32),
        }
        return ap_out, aos_out, stats

    return crn_aux_step
