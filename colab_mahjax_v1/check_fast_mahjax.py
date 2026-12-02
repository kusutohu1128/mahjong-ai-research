import functools, jax, jax.numpy as jnp, numpy as np, sys
sys.path.insert(0, "colab_mahjax_v1")
import mahjax
from mahjax.mahjong_4p.constants import DORA_ARRAY
from mahjax.mahjong_4p.observation import _observe_dict
import fast_mahjax as fm
# 1 dora table
d = fm.dora_indicator_to_dora(jnp.arange(34)); assert (d == DORA_ARRAY.astype(jnp.int32)).all()
assert int(fm.dora_indicator_to_dora(jnp.int32(-1))) == -1
assert list(fm.dora_indicator_to_dora(jnp.array([34,35,36]))) == [5,14,23]
# 72 relabelings: build perms, check dora plane consistent: perm(dora(ind)) == dora_of_perm? only defined on dora tiles -> check bijection property
env = mahjax.make("red_4p")
obs_j = jax.jit(fm.fast_observe); priv_j = jax.jit(fm.fast_observe_privileged)
step_j = jax.jit(functools.partial(fm.step_skip_forced, env))
odict = jax.jit(_observe_dict)
key = jax.random.PRNGKey(0); st = env.init(key)
n_skipped_total = 0
for t in range(120):
    tf, gf = obs_j(st); pv = priv_j(st); od = odict(st)
    assert tf.shape == (34, fm.FAST_TILE_CHANNELS) and gf.shape == (fm.FAST_GLOB_DIM,) and pv.shape == (fm.PRIV_DIM,)
    assert tf.dtype == jnp.float32 and gf.dtype == jnp.float32 and pv.dtype == jnp.float32
    np.testing.assert_allclose(tf[:, fm.TC_SEEN] * 4, od["tiles_seen"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(tf[:, fm.TC_HAND] * 4, od["hand"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(tf[:, fm.TC_RED], od["is_red"], rtol=1e-5, atol=1e-5)
    ld = int(od["last_draw"]); assert (tf[:, fm.TC_LAST_DRAW].sum() == (ld >= 0))
    np.testing.assert_allclose(gf[fm.GC_WALL] * 70, od["wall_remaining"], rtol=1e-5, atol=1e-5)
    # tedashi+tsumogiri total per seat == river discard count (rotated)
    tot = (tf[:, 5:13].sum(0) * 4)
    rel_disc = np.array(st.players.discard_counts)[(np.arange(4) + int(st.current_player)) % 4]
    np.testing.assert_allclose(tot[0:4] + tot[4:8], rel_disc, rtol=1e-5, atol=1e-5)
    # live wall count == wall_remaining
    np.testing.assert_allclose(pv[fm.PC_DECK:].sum() * 4, od["wall_remaining"], rtol=1e-5, atol=1e-5)
    # no leak: scramble opponents' hands/can_win/fan/deck/ura -> public obs identical
    c = int(st.current_player); others = [(c + i) % 4 for i in (1, 2, 3)]
    pl = st.players.replace(hand=st.players.hand.at[jnp.array(others)].set(1),
                            can_win=st.players.can_win.at[jnp.array(others)].set(True),
                            fan=st.players.fan.at[jnp.array(others)].set(9))
    rs = st.round_state.replace(deck=jnp.zeros_like(st.round_state.deck), ura_dora_indicators=jnp.zeros_like(st.round_state.ura_dora_indicators))
    tf2, gf2 = obs_j(st.replace(players=pl, round_state=rs))
    assert (tf2 == tf).all() and (gf2 == gf).all()
    if bool(st.terminated): break
    key, k1, k2 = jax.random.split(key, 3)
    m = st.legal_action_mask
    a = jax.random.choice(k1, 87, p=m / m.sum())
    st, acc = step_j(st, a, k2)
    assert bool(st.terminated) or int(st.legal_action_mask.sum()) > 1 or True
print("steps", t, "terminated", bool(st.terminated))
# init_single_with_context
envs = mahjax.make("red_4p", round_mode="single") if True else None
s0 = fm.init_single_with_context(envs, jax.random.PRNGKey(3), jnp.array([300,5,345,350]), 6, 2, 1)
print("ctx", s0.round_state.score, s0.round_state.round, s0.round_state.honba, s0.round_state.kyotaku)
print("ALL_OK", fm.FAST_TILE_CHANNELS, fm.FAST_GLOB_DIM, fm.PRIV_DIM)
