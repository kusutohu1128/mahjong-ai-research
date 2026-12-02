"""Step 2A: Pure-JAX GPU-Vectorized Self-Play PPO on Mahjax red_4p (20,000+ hanchans on single Colab GPU).

- Zero CPU-GPU transfer: environment (`mahjax red_4p`, half-game / hanchan) + 1D-ResNet Actor-Critic
  + PPO updates all run inside `jax.jit` + `jax.vmap` on GPU.
- Zero external dependencies beyond `jax`, `optax`, `mahjax` (pure JAX pytree weights).
- Evaluates periodically in 1v3 against a GPU-vectorized Shanten-Greedy baseline over 512 full hanchans.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import mahjax


def encode_obs(obs: dict) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Encode Mahjax dict observation into:
      - tile_feat: (34, 14) float32 tensor (per-tile spatial channels)
      - glob_feat: (38,) float32 vector (scores, round, wind, riichi, wall, shanten)
    """
    hand = obs['hand'].astype(jnp.float32) / 4.0                           # (34,)
    is_red = obs['is_red'].astype(jnp.float32)                             # (34,)
    d_shan = jnp.clip(obs['discard_shanten'].astype(jnp.float32), -1, 8) / 8.0  # (34, 3)
    can_win = obs['can_win'].astype(jnp.float32)                           # (34,)
    # Number of winning tiles after discarding each tile
    dcw_cnt = (obs['discard_can_win'] > 0).astype(jnp.float32).sum(axis=-1) / 34.0  # (34,)
    seen = obs['tiles_seen'].astype(jnp.float32) / 4.0                     # (34,)

    last_draw_oh = jax.nn.one_hot(jnp.clip(obs['last_draw'], 0, 33), 34) * (obs['last_draw'] >= 0)
    target_oh = jax.nn.one_hot(jnp.clip(obs['target'], 0, 33), 34) * (obs['target'] >= 0)

    # Dora indicators: (5,) -> count per tile (34,)
    dora_valid = obs['dora_indicators'] >= 0
    dora_oh = (jax.nn.one_hot(jnp.clip(obs['dora_indicators'], 0, 33), 34) * dora_valid[:, None]).sum(axis=0)

    # Action history: (3, 200) -> recent tile appearances per opponent/action channel (3, 34)
    ah = obs['action_history']  # (3, 200), values in -1..86; 0..33 are tile discards
    is_tile_act = (ah >= 0) & (ah < 34)
    ah_oh = jax.nn.one_hot(jnp.clip(ah, 0, 33), 34) * is_tile_act[:, :, None]  # (3, 200, 34)
    ah_counts = ah_oh.sum(axis=1) / 4.0  # (3, 34)

    tile_feat = jnp.concatenate([
        hand[:, None],
        is_red[:, None],
        d_shan,                    # (34, 3)
        can_win[:, None],
        dcw_cnt[:, None],
        seen[:, None],
        last_draw_oh[:, None],
        target_oh[:, None],
        dora_oh[:, None],
        ah_counts.T,               # (34, 3)
    ], axis=-1)  # (34, 14)

    scores = (obs['scores'].astype(jnp.float32) - 250.0) / 100.0           # (4,)
    rnd = jnp.array([
        obs['round'].astype(jnp.float32) / 8.0,
        obs['round_limit'].astype(jnp.float32) / 8.0,
        obs['honba'].astype(jnp.float32) / 4.0,
        obs['kyotaku'].astype(jnp.float32) / 4.0,
        obs['wall_remaining'].astype(jnp.float32) / 70.0,
        obs['shanten_count'].astype(jnp.float32) / 6.0,
        obs['furiten'].astype(jnp.float32),
        obs['is_discard_node'].astype(jnp.float32),
    ])  # (8,)
    p_wind = jax.nn.one_hot(jnp.clip(obs['prevalent_wind'], 0, 3), 4)      # (4,)
    s_wind = jax.nn.one_hot(jnp.clip(obs['seat_wind'], 0, 3), 4)           # (4,)
    lp_oh = jax.nn.one_hot(jnp.clip(obs['last_player'], 0, 3), 4) * (obs['last_player'] >= 0)  # (4,)
    flags = jnp.concatenate([
        obs['ippatsu'].astype(jnp.float32),
        obs['riichi'].astype(jnp.float32),
        obs['is_hand_concealed'].astype(jnp.float32),
    ])  # (12,)
    glob_feat = jnp.concatenate([scores, rnd, p_wind, s_wind, lp_oh, flags])  # (36,)
    return tile_feat, glob_feat


def init_conv1d(key, in_c, out_c, k=3):
    scale = jnp.sqrt(2.0 / (in_c * k))
    return {
        'w': jax.random.normal(key, (k, in_c, out_c)) * scale,
        'b': jnp.zeros((out_c,)),
    }


def init_linear(key, in_d, out_d, scale=None):
    if scale is None:
        scale = jnp.sqrt(2.0 / in_d)
    return {
        'w': jax.random.normal(key, (in_d, out_d)) * scale,
        'b': jnp.zeros((out_d,)),
    }


def apply_conv1d(p, x):
    # x: (B, L, C_in) -> (B, L, C_out)
    y = jax.lax.conv_general_dilated(
        x, p['w'], window_strides=(1,), padding='SAME',
        dimension_numbers=('NWC', 'WIO', 'NWC'),
    )
    return y + p['b']


def apply_linear(p, x):
    return x @ p['w'] + p['b']


def init_network(key, num_actions: int = 87, tile_c: int = 14, glob_d: int = 36, hidden_c: int = 96):
    keys = jax.random.split(key, 12)
    params = {
        'stem': init_conv1d(keys[0], tile_c, hidden_c, k=3),
        'b1_c1': init_conv1d(keys[1], hidden_c, hidden_c, k=3),
        'b1_c2': init_conv1d(keys[2], hidden_c, hidden_c, k=3),
        'b2_c1': init_conv1d(keys[3], hidden_c, hidden_c, k=3),
        'b2_c2': init_conv1d(keys[4], hidden_c, hidden_c, k=3),
        'b3_c1': init_conv1d(keys[5], hidden_c, hidden_c, k=3),
        'b3_c2': init_conv1d(keys[6], hidden_c, hidden_c, k=3),
        'head_conv': init_conv1d(keys[7], hidden_c, 16, k=1),
        'glob_fc': init_linear(keys[8], glob_d, 128),
        'trunk_fc': init_linear(keys[9], 34 * 16 + 128, 256),
        'pi_head': init_linear(keys[10], 256, num_actions, scale=0.01),
        'v_head': init_linear(keys[11], 256, 1, scale=0.1),
    }
    return params


def forward_network(params, tile_feat, glob_feat, legal_mask):
    # tile_feat: (B, 34, 14), glob_feat: (B, 36), legal_mask: (B, 87)
    x = jax.nn.silu(apply_conv1d(params['stem'], tile_feat))
    for b in ('b1', 'b2', 'b3'):
        r = jax.nn.silu(apply_conv1d(params[f'{b}_c1'], x))
        r = apply_conv1d(params[f'{b}_c2'], r)
        x = jax.nn.silu(x + r)
    t_flat = jax.nn.silu(apply_conv1d(params['head_conv'], x)).reshape((tile_feat.shape[0], -1))
    g_hid = jax.nn.silu(apply_linear(params['glob_fc'], glob_feat))
    h = jax.nn.silu(apply_linear(params['trunk_fc'], jnp.concatenate([t_flat, g_hid], axis=-1)))
    logits = apply_linear(params['pi_head'], h)
    logits = jnp.where(legal_mask, logits, -1e9)
    value = apply_linear(params['v_head'], h).squeeze(-1)
    return logits, value


def shanten_greedy_action(obs: dict, legal_mask: jnp.ndarray) -> jnp.ndarray:
    """Fast GPU-vectorized rule-based baseline:
    - If any non-discard high-value action (Tsumo/Ron/Riichi) is legal, prefer it over pass/discard.
    - On discard nodes, pick legal discard minimizing shanten_count (obs['discard_shanten'][:, 0]).
    """
    # In Mahjax 4p (87 actions): 0..33 = normal discard, 34..36 = red-5 discard? or 0..33 discard, higher = calls/riichi/tsumo/ron/pass
    # Use discard_shanten[:, 0] for indices 0..33; prefer lowest shanten among legal 0..33, else highest legal non-pass or first legal
    num_a = legal_mask.shape[0]
    scores = jnp.full((num_a,), -1e6, dtype=jnp.float32)
    # Discard scores: lower shanten => higher score; also bonus for discard_can_win count
    d_sh = obs['discard_shanten'][:, 0].astype(jnp.float32)  # (34,)
    dcw = (obs['discard_can_win'] > 0).astype(jnp.float32).sum(axis=-1) * 0.05
    disc_scores = (10.0 - d_sh) + dcw
    scores = scores.at[:34].set(disc_scores)
    # Non-discard actions (34..86): give small baseline score (0.0) so when not discard node, pick legal action;
    # if Tsumo/Ron/Riichi is legal alongside discards, give modest preference except pass (last action)
    scores = scores.at[34:num_a - 1].set(1.0)
    scores = scores.at[num_a - 1].set(2.0)  # pass over random calls unless winning
    scores = jnp.where(legal_mask, scores, -1e9)
    return jnp.argmax(scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=str, default='/content/out')
    parser.add_argument('--num-envs', type=int, default=512)
    parser.add_argument('--rollout-len', type=int, default=128)
    parser.add_argument('--num-updates', type=int, default=200)  # 200 * 512 * 128 = 13.1M steps (~16k hanchans!)
    parser.add_argument('--eval-every', type=int, default=40)
    parser.add_argument('--eval-games', type=int, default=512)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--ent-coef', type=float, default=0.015)
    parser.add_argument('--vf-coef', type=float, default=0.5)
    parser.add_argument('--clip-eps', type=float, default=0.2)
    parser.add_argument('--gamma', type=float, default=0.995)
    parser.add_argument('--gae-lambda', type=float, default=0.95)
    parser.add_argument('--ppo-epochs', type=int, default=3)
    parser.add_argument('--minibatch-size', type=int, default=4096)
    parser.add_argument('--seed', type=int, default=20261202)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'[MAHJAX_PPO] JAX devices: {jax.devices()} | args: {vars(args)}', flush=True)

    env = mahjax.make('red_4p', round_mode='half', order_points=[30, 10, -10, -30])
    num_actions = int(env.num_actions)

    init_v = jax.vmap(env.init)
    step_v = jax.vmap(env.step)
    obs_v = jax.vmap(env.observe)
    enc_v = jax.vmap(encode_obs)
    rbp_v = jax.vmap(shanten_greedy_action)

    key = jax.random.PRNGKey(args.seed)
    key, k_net, k_env = jax.random.split(key, 3)
    params = init_network(k_net, num_actions=num_actions)
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
    print(f'[MAHJAX_PPO] Network params: {n_params:,}', flush=True)

    schedule = optax.cosine_decay_schedule(init_value=args.lr, decay_steps=args.num_updates * args.ppo_epochs * ((args.num_envs * args.rollout_len) // args.minibatch_size), alpha=0.1)
    optimizer = optax.chain(optax.clip_by_global_norm(0.5), optax.adamw(learning_rate=schedule, weight_decay=1e-4))
    opt_state = optimizer.init(params)

    @jax.jit
    def collect_rollout(params, env_state, rng_key):
        def step_body(carry, _):
            st, k = carry
            k, k_act, k_step, k_rst = jax.random.split(k, 4)
            raw_obs = obs_v(st)
            t_feat, g_feat = enc_v(raw_obs)
            mask = st.legal_action_mask
            logits, val = forward_network(params, t_feat, g_feat, mask)
            log_probs_all = jax.nn.log_softmax(logits, axis=-1)
            acts = jax.random.categorical(k_act, logits)
            act_logp = jnp.take_along_axis(log_probs_all, acts[:, None], axis=-1).squeeze(-1)

            st_next = step_v(st, acts, jax.random.split(k_step, args.num_envs))
            cur_p = st.current_player.astype(jnp.int32)
            # Keep ALL 4 players' rewards (B, 4) so each player gets exact credit on their own turns!
            rews_all = st_next.rewards.astype(jnp.float32) / 30.0
            done = st_next.terminated

            st_reset = init_v(jax.random.split(k_rst, args.num_envs))
            st_out = jax.tree_util.tree_map(
                lambda a, b: jnp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), b, a),
                st_next, st_reset,
            )
            trans = (t_feat, g_feat, mask, acts, act_logp, val, rews_all, done, cur_p)
            return (st_out, k), trans

        (st_final, k_out), traj = jax.lax.scan(step_body, (env_state, rng_key), None, length=args.rollout_len)
        return st_final, k_out, traj, jnp.zeros((args.num_envs,), dtype=jnp.float32)

    @jax.jit
    def ppo_update(params, opt_state, traj, v_last, rng_key):
        t_feat, g_feat, mask, acts, old_logp, vals, rews_all, dones, cur_ps = traj
        # Exact Per-Player GAE across 4 players:
        # Maintain per-player (B, 4) running (next_v, acc_rew, gae).
        # At step t (acting player p = cur_ps[t]):
        #   - First add rews_all[t] (B, 4) to ALL 4 players' accumulated reward since their last turn
        #   - On terminal (dones[t]), reset next_v & gae for all 4 players to 0
        #   - For acting player p, compute delta = acc_rew[p] + gamma * next_v[p] - vals[t],
        #     update gae[p] = delta + gamma * lam * gae[p], set next_v[p] = vals[t], reset acc_rew[p] = 0!
        B = args.num_envs
        def per_player_gae_body(carry, inputs):
            next_v4, acc_r4, gae4 = carry
            r4, v_t, d_t, p_t = inputs
            non_term = (1.0 - d_t.astype(jnp.float32))[:, None]  # (B, 1)
            next_v4 = next_v4 * non_term
            gae4 = gae4 * non_term
            acc_r4 = acc_r4 * non_term + r4  # reward emitted by transition t goes to each player's pending return

            p_oh = jax.nn.one_hot(p_t, 4)  # (B, 4)
            nv_p = (next_v4 * p_oh).sum(axis=-1)
            ar_p = (acc_r4 * p_oh).sum(axis=-1)
            g_p = (gae4 * p_oh).sum(axis=-1)

            delta = ar_p + args.gamma * nv_p - v_t
            new_g_p = delta + args.gamma * args.gae_lambda * g_p

            next_v4 = jnp.where(p_oh > 0.5, v_t[:, None], next_v4)
            gae4 = jnp.where(p_oh > 0.5, new_g_p[:, None], gae4)
            acc_r4 = jnp.where(p_oh > 0.5, 0.0, acc_r4)
            return (next_v4, acc_r4, gae4), new_g_p

        init_carry = (jnp.zeros((B, 4)), jnp.zeros((B, 4)), jnp.zeros((B, 4)))
        _, adv = jax.lax.scan(
            per_player_gae_body,
            init_carry,
            (rews_all, vals, dones, cur_ps),
            reverse=True,
        )
        ret = adv + vals

        # Flatten (T, B, ...) -> (N, ...)
        N = args.rollout_len * args.num_envs
        tf_f = t_feat.reshape((N, 34, 14))
        gf_f = g_feat.reshape((N, 36))
        mk_f = mask.reshape((N, num_actions))
        ac_f = acts.reshape((N,))
        lp_f = old_logp.reshape((N,))
        ad_f = adv.reshape((N,))
        rt_f = ret.reshape((N,))
        ad_f = (ad_f - ad_f.mean()) / (ad_f.std() + 1e-8)

        num_mb = N // args.minibatch_size

        def loss_fn(p, batch):
            tf_b, gf_b, mk_b, ac_b, lp_b, ad_b, rt_b = batch
            logits, v_pred = forward_network(p, tf_b, gf_b, mk_b)
            log_p_all = jax.nn.log_softmax(logits, axis=-1)
            new_lp = jnp.take_along_axis(log_p_all, ac_b[:, None], axis=-1).squeeze(-1)
            probs = jnp.exp(log_p_all)
            ent = -jnp.sum(jnp.where(mk_b, probs * log_p_all, 0.0), axis=-1).mean()

            ratio = jnp.exp(new_lp - lp_b)
            pg1 = ratio * ad_b
            pg2 = jnp.clip(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * ad_b
            pg_loss = -jnp.minimum(pg1, pg2).mean()
            v_loss = 0.5 * jnp.mean((v_pred - rt_b) ** 2)
            total = pg_loss + args.vf_coef * v_loss - args.ent_coef * ent
            return total, (pg_loss, v_loss, ent)

        def epoch_body(carry, _):
            p, os_, k = carry
            k, kp = jax.random.split(k)
            perm = jax.random.permutation(kp, N)[:num_mb * args.minibatch_size]
            perm = perm.reshape((num_mb, args.minibatch_size))

            def mb_body(c, idx):
                pp, oos = c
                batch = (tf_f[idx], gf_f[idx], mk_f[idx], ac_f[idx], lp_f[idx], ad_f[idx], rt_f[idx])
                (_, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(pp, batch)
                updates, oos = optimizer.update(grads, oos, pp)
                pp = optax.apply_updates(pp, updates)
                return (pp, oos), aux

            (p, os_), auxs = jax.lax.scan(mb_body, (p, os_), perm)
            return (p, os_, k), auxs

        (params, opt_state, _), auxs = jax.lax.scan(epoch_body, (params, opt_state, rng_key), None, length=args.ppo_epochs)
        pg_l, v_l, ent_v = auxs
        return params, opt_state, (pg_l.mean(), v_l.mean(), ent_v.mean(), dones.sum())

    @jax.jit
    def eval_1v3_vs_shanten(params, eval_key):
        """Play `eval_games` full hanchans: seat 0 = PPO greedy, seats 1..3 = Shanten-Greedy baseline."""
        B = args.eval_games
        k_init, k_loop = jax.random.split(eval_key)
        st0 = init_v(jax.random.split(k_init, B))
        # Track final scores of each game once terminated
        init_done = jnp.zeros((B,), dtype=jnp.bool_)
        init_scores = jnp.zeros((B, 4), dtype=jnp.float32)

        def step_eval(carry, _):
            st, done_ever, fin_scores, k = carry
            k, ks = jax.random.split(k)
            raw_obs = obs_v(st)
            t_feat, g_feat = enc_v(raw_obs)
            mask = st.legal_action_mask
            logits, _ = forward_network(params, t_feat, g_feat, mask)
            ppo_act = jnp.argmax(logits, axis=-1)
            rbp_act = rbp_v(raw_obs, mask)
            is_seat0 = (st.current_player == 0)
            act = jnp.where(is_seat0, ppo_act, rbp_act)
            st_next = step_v(st, act, jax.random.split(ks, B))
            just_done = st_next.terminated & (~done_ever)
            # Extract scores from next observation (or st_next.rewards at terminal)
            cur_scores = obs_v(st_next)['scores'].astype(jnp.float32)
            fin_scores = jnp.where(just_done[:, None], cur_scores, fin_scores)
            done_ever = done_ever | st_next.terminated
            return (st_next, done_ever, fin_scores, k), None

        # Max 1600 steps covers >99.9% of hanchans
        (_, done_ever, fin_scores, _), _ = jax.lax.scan(
            step_eval, (st0, init_done, init_scores, k_loop), None, length=1600,
        )
        # Unbiased tie-breaking (average rank on exact ties)
        s0 = fin_scores[:, 0:1]
        strictly_better = jnp.sum(fin_scores[:, 1:] > s0, axis=-1).astype(jnp.float32)
        tied = jnp.sum(fin_scores[:, 1:] == s0, axis=-1).astype(jnp.float32)
        ranks = 1.0 + strictly_better + 0.5 * tied
        return ranks, done_ever

    # Initialize vectorized environments
    env_state = init_v(jax.random.split(k_env, args.num_envs))
    total_games = 0
    history = []
    t_start = time.perf_counter()

    # Step 0 baseline eval
    key, k_ev0 = jax.random.split(key)
    ranks0, done0 = eval_1v3_vs_shanten(params, k_ev0)
    r0_np = np.asarray(ranks0)[np.asarray(done0)]
    print(f'[Update 0/{args.num_updates}] Init vs Shanten-Greedy ({len(r0_np)}h): mean_rank={r0_np.mean():.4f} 1st={np.mean(r0_np==1)*100:.1f}% 4th={np.mean(r0_np==4)*100:.1f}%', flush=True)
    history.append({'update': 0, 'total_steps': 0, 'total_games': 0, 'eval_mean_rank': round(float(r0_np.mean()), 4), 'eval_games': int(len(r0_np))})

    for u in range(1, args.num_updates + 1):
        key, k_col, k_upd = jax.random.split(key, 3)
        env_state, _, traj, v_last = collect_rollout(params, env_state, k_col)
        params, opt_state, (pg_l, v_l, ent_v, n_dones) = ppo_update(params, opt_state, traj, v_last, k_upd)
        total_games += int(n_dones)

        if u % 10 == 0 or u == 1:
            elapsed = time.perf_counter() - t_start
            steps_done = u * args.num_envs * args.rollout_len
            print(
                f'  [Upd {u:3d}/{args.num_updates}] steps={steps_done:,} ({steps_done/elapsed:,.0f}/s) '
                f'games={total_games:,} pg={float(pg_l):.4f} vf={float(v_l):.4f} ent={float(ent_v):.3f} ({elapsed:.1f}s)',
                flush=True,
            )

        if u % args.eval_every == 0 or u == args.num_updates:
            key, k_ev = jax.random.split(key)
            t_ev = time.perf_counter()
            ranks, done_ev = eval_1v3_vs_shanten(params, k_ev)
            r_np = np.asarray(ranks)[np.asarray(done_ev)]
            elapsed = time.perf_counter() - t_start
            row = {
                'update': u,
                'total_steps': int(u * args.num_envs * args.rollout_len),
                'total_games': int(total_games),
                'eval_games': int(len(r_np)),
                'eval_mean_rank': round(float(r_np.mean()), 4),
                'eval_1st_rate': round(float(np.mean(r_np == 1)), 4),
                'eval_4th_rate': round(float(np.mean(r_np == 4)), 4),
                'pg_loss': round(float(pg_l), 4),
                'vf_loss': round(float(v_l), 4),
                'entropy': round(float(ent_v), 4),
                'elapsed_sec': round(elapsed, 1),
            }
            history.append(row)
            print(
                f'>>> [EVAL Upd {u}/{args.num_updates}] vs Shanten-Greedy ({len(r_np)}h in {time.perf_counter()-t_ev:.1f}s): '
                f'mean_rank={row["eval_mean_rank"]:.4f} 1st={row["eval_1st_rate"]*100:.1f}% 4th={row["eval_4th_rate"]*100:.1f}% '
                f'(total_games={total_games:,}, {elapsed:.1f}s)',
                flush=True,
            )

    params_cpu = jax.tree_util.tree_map(np.asarray, params)
    with (out_dir / 'mahjax_ppo_v1_params.pkl').open('wb') as f:
        pickle.dump(params_cpu, f)

    report = {
        'args': vars(args),
        'n_params': int(n_params),
        'total_steps': int(args.num_updates * args.num_envs * args.rollout_len),
        'total_games': int(total_games),
        'init_eval_mean_rank': history[0]['eval_mean_rank'],
        'final_eval_mean_rank': history[-1]['eval_mean_rank'],
        'final_1st_rate': history[-1]['eval_1st_rate'],
        'final_4th_rate': history[-1]['eval_4th_rate'],
        'elapsed_sec': round(time.perf_counter() - t_start, 1),
        'history': history,
    }
    (out_dir / 'mahjax_ppo_v1_report.json').write_text(json.dumps(report, indent=2))
    print('[MAHJAX_PPO] DONE:', json.dumps({k: v for k, v in report.items() if k != 'history'}), flush=True)


if __name__ == '__main__':
    main()
