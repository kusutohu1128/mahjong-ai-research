"""Phase 1: Mahjax State/Rules Audit + Zero-Base GRP + 5-Estimator Advantage SNR/GPU-sec Go/No-Go Benchmark.

Runs on Colab GPU using frozen `v2_ppgae` policy (zero Mortal weights, zero external logs).
"""
from __future__ import annotations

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

sys.path.insert(0, '/content')
from mahjax_ppo_v1 import encode_obs, forward_network  # noqa: E402


def inspect_state_pytree(st) -> dict:
    leaves_with_path, _ = jax.tree_util.tree_flatten_with_path(st)
    fields = {}
    for path, leaf in leaves_with_path:
        key_str = ''.join(str(p) for p in path)
        if hasattr(leaf, 'shape'):
            fields[key_str] = {'shape': list(leaf.shape), 'dtype': str(leaf.dtype)}
        else:
            fields[key_str] = {'type': type(leaf).__name__, 'val': str(leaf)[:80]}
    return fields


def main():
    out_dir = Path('/content/out')
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'[PHASE1] JAX devices: {jax.devices()} | mahjax: {mahjax.__version__}', flush=True)

    # Load frozen v2_ppgae policy
    with open('/content/v2_ppgae_params.pkl', 'rb') as f:
        params_np = pickle.load(f)
    params = jax.tree_util.tree_map(jnp.asarray, params_np)

    env_half = mahjax.make('red_4p', round_mode='half', order_points=[30, 10, -10, -30])
    env_single = mahjax.make('red_4p', round_mode='single', order_points=[30, 10, -10, -30])

    # ------------------------------------------------------------------
    # 1. State & Rules Audit
    # ------------------------------------------------------------------
    st0_half = env_half.init(jax.random.PRNGKey(0))
    st0_single = env_single.init(jax.random.PRNGKey(0))
    obs0 = env_half.observe(st0_half)

    state_tree = inspect_state_pytree(st0_half)
    print('[AUDIT 1] State pytree fields count:', len(state_tree), flush=True)
    for k, v in state_tree.items():
        print(f'  {k}: {v}', flush=True)

    # Check GameConfig & rule attributes
    cfg = getattr(env_half, 'game_config', None) or getattr(env_half, '_config', None) or getattr(env_half, 'config', None)
    cfg_dict = {}
    if cfg is not None:
        for attr in dir(cfg):
            if not attr.startswith('_'):
                val = getattr(cfg, attr)
                if not callable(val):
                    cfg_dict[attr] = str(val)
    print('[AUDIT 1] GameConfig:', json.dumps(cfg_dict), flush=True)

    # Check action_history / tedashi-tsumogiri presence
    ah_info = {
        'action_history_shape': list(obs0['action_history'].shape),
        'action_history_dtype': str(obs0['action_history'].dtype),
        'num_actions': int(env_half.num_actions),
        'action_enum': {a: str(getattr(mahjax.Action, a)) for a in dir(mahjax.Action) if not a.startswith('_')} if hasattr(mahjax, 'Action') else {},
    }
    print('[AUDIT 1] Action / history info:', json.dumps(ah_info), flush=True)

    # Check if single-kyoku state can be mutated via st.replace(round_state=st.round_state.replace(score=...))
    can_replace_scores = False
    try:
        st_mod = st0_single.replace(
            round_state=st0_single.round_state.replace(
                score=jnp.array([350, 250, 200, 200], dtype=jnp.int32),
                round=jnp.int8(5),
            )
        )
        can_replace_scores = (int(st_mod.round_state.score[0]) == 350 and int(st_mod.round_state.round) == 5)
    except Exception as e:
        print('[AUDIT 1] score replace note:', e, flush=True)
    print('[AUDIT 1] can_replace_scores:', can_replace_scores, flush=True)

    # ------------------------------------------------------------------
    # 2. Fast Zero-Base GRP from v2_ppgae Self-Play (1,024 hanchans!)
    # ------------------------------------------------------------------
    print('[PHASE1] Collecting 1,024 v2_ppgae hanchans for zero-base GRP...', flush=True)
    init_v = jax.vmap(env_half.init)
    step_v = jax.vmap(env_half.step)
    obs_v = jax.vmap(env_half.observe)
    enc_v = jax.vmap(encode_obs)

    B_GRP = 512
    @jax.jit
    def rollout_for_grp(rng_key):
        k_init, k_loop = jax.random.split(rng_key)
        st0 = init_v(jax.random.split(k_init, B_GRP))

        def body(carry, _):
            st, k = carry
            k, ka, ks = jax.random.split(k, 3)
            raw_obs = obs_v(st)
            tf, gf = enc_v(raw_obs)
            logits, val = forward_network(params, tf, gf, st.legal_action_mask)
            acts = jax.random.categorical(ka, logits)
            st_next = step_v(st, acts, jax.random.split(ks, B_GRP))
            # Record ABSOLUTE player-order scores (st.round_state.score) so GRP aligns with player IDs 0..3!
            rec = (
                st.round_state.score.astype(jnp.float32),
                st.round_state.round.astype(jnp.float32),
                st.round_state.honba.astype(jnp.float32),
                st.round_state.kyotaku.astype(jnp.float32),
                st_next.terminated,
                st_next.rewards.astype(jnp.float32),
                st.current_player.astype(jnp.int32),
                val,
            )
            return (st_next, k), rec

        (st_fin, _), recs = jax.lax.scan(body, (st0, k_loop), None, length=1200)
        return recs

    t_grp = time.perf_counter()
    recs = rollout_for_grp(jax.random.PRNGKey(101))
    jax.block_until_ready(recs[4])
    grp_col_sec = time.perf_counter() - t_grp

    scores_tr, round_tr, honba_tr, kyo_tr, term_tr, rew_tr, curp_tr, val_tr = [np.asarray(x) for x in recs]
    # Build GRP training pairs: for each completed game b, final rank payoff is at first terminated step
    X_grp, Y_grp = [], []
    completed_games = 0
    for b in range(B_GRP):
        t_ends = np.flatnonzero(term_tr[:, b])
        if len(t_ends) == 0:
            continue
        t_end = int(t_ends[0])
        completed_games += 1
        # Final rank points (normalized /30.0)
        fin_s = scores_tr[t_end, b]
        # Compute rank points [1.0, 0.333, -0.333, -1.0] for each player 0..3
        order = np.argsort(-fin_s, kind='stable')
        pts = np.zeros(4, dtype=np.float32)
        pt_tbl = np.array([1.0, 1.0 / 3.0, -1.0 / 3.0, -1.0], dtype=np.float32)
        for rk, pid in enumerate(order):
            pts[pid] = pt_tbl[rk]
        # Sample kyoku start steps (where round changes) + t=0
        r_b = round_tr[:t_end, b]
        change_idx = np.concatenate([[0], np.flatnonzero(r_b[1:] != r_b[:-1]) + 1])
        for ti in change_idx:
            s_vec = (scores_tr[ti, b] - 250.0) / 100.0
            feat = np.concatenate([s_vec, [r_b[ti] / 8.0, honba_tr[ti, b] / 4.0, kyo_tr[ti, b] / 4.0]])
            X_grp.append(feat)
            Y_grp.append(pts)

    X_grp = np.asarray(X_grp, dtype=np.float32)
    Y_grp = np.asarray(Y_grp, dtype=np.float32)
    print(f'[GRP] Collected {completed_games} completed hanchans ({len(X_grp):,} kyoku states) in {grp_col_sec:.1f}s', flush=True)

    # Train lightweight JAX MLP GRP (7 -> 64 -> 64 -> 4)
    k_g = jax.random.PRNGKey(202)
    kg1, kg2, kg3 = jax.random.split(k_g, 3)
    grp_params = {
        'w1': jax.random.normal(kg1, (7, 64)) * np.sqrt(2 / 7), 'b1': jnp.zeros((64,)),
        'w2': jax.random.normal(kg2, (64, 64)) * np.sqrt(2 / 64), 'b2': jnp.zeros((64,)),
        'w3': jax.random.normal(kg3, (64, 4)) * np.sqrt(2 / 64), 'b3': jnp.zeros((4,)),
    }

    def grp_apply(gp, x):
        h = jax.nn.silu(x @ gp['w1'] + gp['b1'])
        h = jax.nn.silu(h @ gp['w2'] + gp['b2'])
        return h @ gp['w3'] + gp['b3']  # (..., 4)

    n_tr = int(0.8 * len(X_grp))
    X_tr, Y_tr = jnp.asarray(X_grp[:n_tr]), jnp.asarray(Y_grp[:n_tr])
    X_va, Y_va = jnp.asarray(X_grp[n_tr:]), jnp.asarray(Y_grp[n_tr:])
    g_opt = optax.adamw(3e-3, weight_decay=1e-4)
    g_os = g_opt.init(grp_params)

    @jax.jit
    def grp_step(gp, gos, xb, yb):
        def lf(p):
            pred = grp_apply(p, xb)
            return jnp.mean((pred - yb) ** 2)
        loss, grads = jax.value_and_grad(lf)(gp)
        upd, gos = g_opt.update(grads, gos, gp)
        return optax.apply_updates(gp, upd), gos, loss

    for ep in range(300):
        grp_params, g_os, _ = grp_step(grp_params, g_os, X_tr, Y_tr)

    pred_va = grp_apply(grp_params, X_va)
    grp_mse = float(jnp.mean((pred_va - Y_va) ** 2))
    grp_r2 = float(1.0 - grp_mse / (jnp.var(Y_va) + 1e-8))
    print(f'[GRP] Zero-base GRP val R^2 = {grp_r2:.4f} (MSE={grp_mse:.4f})', flush=True)

    # ------------------------------------------------------------------
    # 3. Advantage SNR / GPU-sec Benchmark (THE GO/NO-GO GATE!)
    # ------------------------------------------------------------------
    # Collect N_STATES=128 real contested decision states from v2_ppgae self-play
    N_STATES = 128
    K_CANDS = 4
    M_ORACLE = 32  # 32 CRN-paired rollouts per candidate to estimate high-precision ground-truth Q*(s, a_k) - mean Q*
    print(f'[SNR_BENCH] Sampling {N_STATES} contested states (K={K_CANDS} candidates, M={M_ORACLE} oracle reps)...', flush=True)

    # Advance 128 envs by 20..80 random steps to reach mid-kyoku contested discard states
    @jax.jit
    def collect_contested_states(rng_key):
        k_init, k_loop = jax.random.split(rng_key)
        st = init_v(jax.random.split(k_init, N_STATES))
        def body(carry, _):
            s, k = carry
            k, ka, ks = jax.random.split(k, 3)
            raw_obs = obs_v(s)
            tf, gf = enc_v(raw_obs)
            logits, _ = forward_network(params, tf, gf, s.legal_action_mask)
            acts = jax.random.categorical(ka, logits)
            s_next = step_v(s, acts, jax.random.split(ks, N_STATES))
            return (s_next, k), None
        (st_mid, _), _ = jax.lax.scan(body, (st, k_loop), None, length=45)
        return st_mid

    st_mid = collect_contested_states(jax.random.PRNGKey(303))
    obs_mid = obs_v(st_mid)
    tf_mid, gf_mid = enc_v(obs_mid)
    logits_mid, val_mid = forward_network(params, tf_mid, gf_mid, st_mid.legal_action_mask)
    # Top-K legal candidates per state: shape (N_STATES, K_CANDS)
    top_k_acts = jnp.argsort(-logits_mid, axis=-1)[:, :K_CANDS]
    acting_p = st_mid.current_player.astype(jnp.int32)  # (N_STATES,)
    init_round = obs_mid['round']  # (N_STATES,)

    def grp_from_state(st_b):
        feat = jnp.concatenate([
            (st_b.round_state.score.astype(jnp.float32) - 250.0) / 100.0,
            st_b.round_state.round.astype(jnp.float32)[:, None] / 8.0,
            st_b.round_state.honba.astype(jnp.float32)[:, None] / 4.0,
            st_b.round_state.kyotaku.astype(jnp.float32)[:, None] / 4.0,
        ], axis=-1)
        return grp_apply(grp_params, feat)  # (B, 4)

    grp_before = grp_from_state(st_mid)  # (N_STATES, 4)
    grp_before_p = jnp.take_along_axis(grp_before, acting_p[:, None], axis=-1).squeeze(-1)  # (N_STATES,)

    # Vectorized rollout of (N_STATES * K_CANDS) branches to end-of-kyoku OR end-of-hanchan
    def make_branch_rollout(max_steps: int, stop_at_kyoku: bool, shared_crn: bool):
        NK = N_STATES * K_CANDS
        @jax.jit
        def run_branches(st_base, acts_k, rng_key):
            st_rep = jax.tree_util.tree_map(
                lambda a: jnp.repeat(a, K_CANDS, axis=0),
                st_base,
            )
            act0 = acts_k.reshape((NK,))
            p0 = jnp.repeat(acting_p, K_CANDS, axis=0)
            r0 = jnp.repeat(st_base.round_state.round, K_CANDS, axis=0)
            s0_scores = jnp.repeat(st_base.round_state.score.astype(jnp.float32), K_CANDS, axis=0)

            k_first, k_loop = jax.random.split(rng_key)
            if shared_crn:
                k_per_state = jax.random.split(k_first, N_STATES)
                k_step0 = jnp.repeat(k_per_state, K_CANDS, axis=0)
            else:
                k_step0 = jax.random.split(k_first, NK)

            st1 = step_v(st_rep, act0, k_step0)
            done_init = st1.terminated
            if stop_at_kyoku:
                done_init = done_init | (st1.round_state.round != r0)
            fin_grp = grp_from_state(st1)
            fin_scores = st1.round_state.score.astype(jnp.float32)

            def body(carry, _):
                st, done_ever, f_grp, f_sc, k = carry
                k, ka, ks = jax.random.split(k, 3)
                ro = obs_v(st)
                tf, gf = enc_v(ro)
                lg, _ = forward_network(params, tf, gf, st.legal_action_mask)
                if shared_crn:
                    ka_s = jnp.repeat(jax.random.split(ka, N_STATES), K_CANDS, axis=0)
                    ks_s = jnp.repeat(jax.random.split(ks, N_STATES), K_CANDS, axis=0)
                    ac = jax.vmap(jax.random.categorical)(ka_s, lg)
                else:
                    ac = jax.random.categorical(ka, lg)
                    ks_s = jax.random.split(ks, NK)
                st_n = step_v(st, ac, ks_s)
                is_done = st_n.terminated
                if stop_at_kyoku:
                    is_done = is_done | (st_n.round_state.round != r0)
                just_done = is_done & (~done_ever)
                g_n = grp_from_state(st_n)
                sc_n = st_n.round_state.score.astype(jnp.float32)
                f_grp = jnp.where(just_done[:, None], g_n, f_grp)
                f_sc = jnp.where(just_done[:, None], sc_n, f_sc)
                done_ever = done_ever | is_done
                return (st_n, done_ever, f_grp, f_sc, k), None

            (_, done_ever, f_grp, f_sc, _), _ = jax.lax.scan(
                body, (st1, done_init, fin_grp, fin_scores, k_loop), None, length=max_steps,
            )
            # For terminal hanchan, exact rank points from f_sc; else GRP value
            # Compute acting player's GRP value and score delta
            grp_p = jnp.take_along_axis(f_grp, p0[:, None], axis=-1).squeeze(-1)
            sc_delta_p = (jnp.take_along_axis(f_sc, p0[:, None], axis=-1).squeeze(-1) -
                          jnp.take_along_axis(s0_scores, p0[:, None], axis=-1).squeeze(-1)) / 100.0
            # Terminal rank pts from f_sc (for full hanchan MC)
            s_me = jnp.take_along_axis(f_sc, p0[:, None], axis=-1)
            better = jnp.sum(f_sc > s_me, axis=-1).astype(jnp.float32)
            tied = jnp.sum(f_sc == s_me, axis=-1).astype(jnp.float32) - 1.0
            rank_me = better + 0.5 * tied  # 0..3
            hanchan_pt = 1.0 - (2.0 / 3.0) * rank_me  # maps 0..3 -> +1, +1/3, -1/3, -1
            return (
                grp_p.reshape((N_STATES, K_CANDS)),
                sc_delta_p.reshape((N_STATES, K_CANDS)),
                hanchan_pt.reshape((N_STATES, K_CANDS)),
                done_ever.mean(),
            )
        return run_branches

    # Build 3 compiled evaluators:
    # (1) Kyoku CRN (shared key across K=4, max 120 steps)
    run_kyoku_crn = make_branch_rollout(max_steps=120, stop_at_kyoku=True, shared_crn=True)
    # (2) Kyoku Indep (independent key across K=4, max 120 steps)
    run_kyoku_ind = make_branch_rollout(max_steps=120, stop_at_kyoku=True, shared_crn=False)
    # (3) Full Hanchan Indep (max 1000 steps)
    run_hanchan_ind = make_branch_rollout(max_steps=1000, stop_at_kyoku=False, shared_crn=False)

    # Warmup compile all 3
    print('[SNR_BENCH] Compiling branch evaluators...', flush=True)
    _ = run_kyoku_crn(st_mid, top_k_acts, jax.random.PRNGKey(1))
    _ = run_kyoku_ind(st_mid, top_k_acts, jax.random.PRNGKey(2))
    _ = run_hanchan_ind(st_mid, top_k_acts, jax.random.PRNGKey(3))
    jax.block_until_ready(_[0])
    print('[SNR_BENCH] Compiled! Measuring oracle target & estimator SNR/GPU-sec...', flush=True)

    # 1. Measure Kyoku CRN across M_ORACLE=32 independent keys (gives both ground-truth A* AND single-draw CRN variance!)
    crn_grp_list = []
    crn_sc_list = []
    t0 = time.perf_counter()
    for m in range(M_ORACLE):
        g_m, sc_m, _, _ = run_kyoku_crn(st_mid, top_k_acts, jax.random.PRNGKey(1000 + m))
        jax.block_until_ready(g_m)
        crn_grp_list.append(np.asarray(g_m))
        crn_sc_list.append(np.asarray(sc_m))
    t_crn_per_call = (time.perf_counter() - t0) / M_ORACLE
    crn_grp_arr = np.stack(crn_grp_list, axis=0)  # (M, N, K)
    crn_sc_arr = np.stack(crn_sc_list, axis=0)    # (M, N, K)

    # Ground-truth advantage A*(s, a_k) = E[Q_grp(s, a_k) - mean_k Q_grp(s, a_k)]
    crn_adv_draws = crn_grp_arr - crn_grp_arr.mean(axis=-1, keepdims=True)  # (M, N, K)
    A_star = crn_adv_draws.mean(axis=0)  # (N, K)
    # Signal power (variance of true advantage across state-actions)
    signal_var = float(np.var(A_star))

    # Measure Indep Kyoku across M_IND=16 keys
    M_IND = 16
    ind_grp_list = []
    ind_sc_list = []
    t0 = time.perf_counter()
    for m in range(M_IND):
        g_m, sc_m, _, _ = run_kyoku_ind(st_mid, top_k_acts, jax.random.PRNGKey(2000 + m))
        jax.block_until_ready(g_m)
        ind_grp_list.append(np.asarray(g_m))
        ind_sc_list.append(np.asarray(sc_m))
    t_ind_kyoku_per_call = (time.perf_counter() - t0) / M_IND
    ind_grp_arr = np.stack(ind_grp_list, axis=0)
    ind_sc_arr = np.stack(ind_sc_list, axis=0)

    # Measure Full Hanchan MC across M_HAN=8 keys
    M_HAN = 8
    han_pt_list = []
    t0 = time.perf_counter()
    for m in range(M_HAN):
        _, _, h_m, _ = run_hanchan_ind(st_mid, top_k_acts, jax.random.PRNGKey(3000 + m))
        jax.block_until_ready(h_m)
        han_pt_list.append(np.asarray(h_m))
    t_han_per_call = (time.perf_counter() - t0) / M_HAN
    han_pt_arr = np.stack(han_pt_list, axis=0)  # (M_HAN, N, K)

    # Compute noise variance & SNR/GPU-sec for each estimator (normalized to cost per single action-advantage sample!)
    # Note:
    # - Single-branch estimators (① Hanchan MC, ③ Kyoku Score, ④ Kyoku GRP): cost = 1 branch rollout (t_call / K)
    #   Advantage estimate for action k: est_k = R_k - baseline(s) (baseline = grp_before_p or V(o) or 0)
    # - CRN-branching estimator (⑤ Kyoku GRP + CRN): cost = K branches (t_crn_per_call), yields K advantages simultaneously -> cost per action = t_crn_per_call / K!
    #   Wait: in training, CRN branches K actions at ONE state, giving K correlated action gradients (or 1 state update with K branches).
    #   So we report BOTH "per-draw noise variance", "SNR = signal_var / noise_var", AND "SNR per GPU-sec (accounting for exact rollout cost)"!

    gb_p = np.asarray(grp_before_p)[:, None]  # (N, 1)
    v_pub = np.asarray(val_mid)[:, None]      # (N, 1)

    # Noise variance = E_m[ Var/MSE of estimator_m around its own mean across m ]
    def eval_est(name: str, draws: np.ndarray, cost_sec_per_nk: float):
        # draws: (M, N, K)
        mean_est = draws.mean(axis=0)
        noise_var = float(np.mean(np.var(draws, axis=0, ddof=1)))
        # Cosine similarity with A_star
        corr = float(np.corrcoef(mean_est.ravel(), A_star.ravel())[0, 1])
        snr = signal_var / (noise_var + 1e-12)
        snr_per_sec = snr / max(cost_sec_per_nk, 1e-6)
        return {
            'name': name,
            'noise_var': round(noise_var, 6),
            'signal_var': round(signal_var, 6),
            'snr': round(snr, 4),
            'cost_sec_for_NK': round(cost_sec_per_nk, 4),
            'snr_per_gpu_sec': round(snr_per_sec, 4),
            'corr_with_A_star': round(corr, 4),
        }

    # ① Hanchan MC (single trajectory return - mean baseline)
    e1 = eval_est('1_hanchan_mc', han_pt_arr - han_pt_arr.mean(axis=(1, 2), keepdims=True), t_han_per_call)
    # ② Hanchan MC - Public V(o) baseline
    e2 = eval_est('2_hanchan_pub_v', han_pt_arr - v_pub[None, :, :], t_han_per_call)
    # ③ Kyoku Score Delta (single trajectory)
    e3 = eval_est('3_kyoku_score_delta', ind_sc_arr, t_ind_kyoku_per_call)
    # ④ Kyoku GRP Potential (GRP_after - GRP_before, independent trajectories)
    e4 = eval_est('4_kyoku_grp_indep', ind_grp_arr - gb_p[None, :, :], t_ind_kyoku_per_call)
    # ⑤ Kyoku GRP + CRN Branching (Q_crn - mean_k Q_crn)
    e5 = eval_est('5_kyoku_grp_crn', crn_adv_draws, t_crn_per_call)
    # ⑤b Kyoku Score + CRN Branching (for comparison)
    crn_sc_adv = crn_sc_arr - crn_sc_arr.mean(axis=-1, keepdims=True)
    e5b = eval_est('5b_kyoku_score_crn', crn_sc_adv, t_crn_per_call)

    estimators = [e1, e2, e3, e4, e5, e5b]
    ratio_5_over_1 = e5['snr_per_gpu_sec'] / max(e1['snr_per_gpu_sec'], 1e-12)
    ratio_4_over_1 = e4['snr_per_gpu_sec'] / max(e1['snr_per_gpu_sec'], 1e-12)
    crn_var_red_vs_indep = e4['noise_var'] / max(e5['noise_var'], 1e-12)

    print('\n=== PHASE 1 ADVANTAGE SNR / GPU-SEC BENCHMARK ===', flush=True)
    for e in estimators:
        print(
            f"  {e['name']:22s} | noise_var={e['noise_var']:.5f} | SNR={e['snr']:.4f} | "
            f"cost={e['cost_sec_for_NK']:.3f}s | SNR/s={e['snr_per_gpu_sec']:.4f} | corr(A*)={e['corr_with_A_star']:.3f}",
            flush=True,
        )
    print(f'>>> Ratio 4_kyoku_grp / 1_hanchan_mc (SNR/GPU-s): {ratio_4_over_1:.2f}x', flush=True)
    print(f'>>> Ratio 5_kyoku_crn / 1_hanchan_mc (SNR/GPU-s): {ratio_5_over_1:.2f}x  [GATE >= 10.0x: {"GO" if ratio_5_over_1 >= 10.0 else "NO-GO"}]', flush=True)
    print(f'>>> CRN variance reduction vs indep kyoku GRP:    {crn_var_red_vs_indep:.2f}x', flush=True)

    report = {
        'jax_devices': [str(d) for d in jax.devices()],
        'mahjax_version': mahjax.__version__,
        'state_tree_fields': state_tree,
        'game_config': cfg_dict,
        'action_history_info': ah_info,
        'can_replace_scores': can_replace_scores,
        'zero_base_grp': {'games': completed_games, 'kyoku_states': int(len(X_grp)), 'val_r2': round(grp_r2, 4), 'val_mse': round(grp_mse, 5)},
        'snr_benchmark': {
            'n_states': N_STATES,
            'k_cands': K_CANDS,
            'm_oracle': M_ORACLE,
            'signal_var': round(signal_var, 6),
            'estimators': estimators,
            'ratio_4_over_1_snr_per_sec': round(ratio_4_over_1, 2),
            'ratio_5_over_1_snr_per_sec': round(ratio_5_over_1, 2),
            'crn_var_red_vs_indep': round(crn_var_red_vs_indep, 2),
            'go_nogo_gate_10x': 'GO' if ratio_5_over_1 >= 10.0 else 'NO-GO',
        },
    }
    (out_dir / 'phase1_report.json').write_text(json.dumps(report, indent=2))
    print('[PHASE1] DONE', flush=True)


if __name__ == '__main__':
    main()
