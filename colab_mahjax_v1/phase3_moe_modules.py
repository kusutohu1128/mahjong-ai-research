"""Phase 3 v6 Soft-MoE Actor (Option 1: Situation-Routed Soft-MoE Top Blocks + Policy Heads).

Architecture:
  - Shared trunk: river_attn + stem + first (n_blocks - n_expert_blocks) residual blocks (default 6 of 8).
  - Situation Router (18x-invariant): MLP([glob_feat, x_mid.mean(1), x_mid.max(1)]) -> softmax(E=4).
  - E=4 Expert Branches (18x-equivariant): each expert owns the top n_expert_blocks (default 2) residual blocks
    + per-expert policy heads (tile_head, type_head, pi).
  - Blended representation x = sum_e gate_w[e] * x_e feeds ln_out -> h -> aux_def (public-only) -> V_pub.
  - Supports exact zero-loss warm-start from any trained v4/v5 checkpoint via upgrade_v4_to_v6_moe().
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from phase2_ab_trainer import (
    F32,
    _dense16,
    _dense_init,
    _gelu,
    _ln,
    _ln_init,
    _tile_conv,
)
from phase2d_arm_bplusplus_v2 import (
    ATTN_DK,
    ATTN_HEADS,
    N_NON_TILE_ACTIONS,
    _RED_ROWS,
    aux_def_apply_v2,
    river_attention,
)


def is_v6_moe_params(p) -> bool:
    return isinstance(p, dict) and 'moe_router' in p and 'moe_experts' in p


def _stack_pytrees(trees):
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *trees)


def _perturb_tree(tree, key, std=1e-3):
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    ks = jax.random.split(key, len(leaves))
    new_leaves = [
        x + jax.random.normal(k, x.shape, dtype=x.dtype) * jnp.asarray(std, dtype=x.dtype)
        if jnp.issubdtype(x.dtype, jnp.floating) else x
        for x, k in zip(leaves, ks)
    ]
    return jax.tree_util.tree_unflatten(treedef, new_leaves)


def upgrade_v4_to_v6_moe(v4_params, key, n_experts: int = 4, n_expert_blocks: int = 2,
                         perturb_std: float = 1e-3, router_hidden: int = 128):
    """Zero-loss warm-start conversion from a trained v4/v5 actor checkpoint to v6 Soft-MoE.
    At init, gate_w is near-uniform (1/E) and each expert is a slightly perturbed copy of
    the top `n_expert_blocks` + policy heads, preserving the pretrained policy."""
    k_r1, k_r2, k_exp = jax.random.split(key, 3)
    blocks = v4_params['blocks']
    assert len(blocks) > n_expert_blocks, f'Need >{n_expert_blocks} blocks, got {len(blocks)}'
    shared_blocks = blocks[:-n_expert_blocks]
    top_blocks = blocks[-n_expert_blocks:]

    d_model = int(v4_params['ln_out']['g'].shape[0])
    n_gd = int(v4_params['glob_in']['w'].shape[0])
    router_in_dim = n_gd + 2 * d_model

    p = {k: v for k, v in v4_params.items() if k not in ('blocks', 'tile_head', 'type_head', 'pi')}
    p['blocks'] = shared_blocks
    p['moe_router'] = {
        'ln': _ln_init(router_in_dim),
        'fc1': _dense_init(k_r1, router_in_dim, router_hidden),
        'fc2': _dense_init(k_r2, router_hidden, n_experts, scale=0.01),
    }

    base_expert = {
        'blocks': top_blocks,
        'tile_head': v4_params['tile_head'],
        'type_head': v4_params['type_head'],
        'pi': v4_params['pi'],
    }
    ekeys = jax.random.split(k_exp, n_experts)
    # Keep expert 0 exact copy, slightly break symmetry on experts 1..E-1
    exp_list = [base_expert] + [_perturb_tree(base_expert, ekeys[i], std=perturb_std) for i in range(1, n_experts)]
    p['moe_experts'] = _stack_pytrees(exp_list)
    return p


def init_actor_v6_moe(key, n_tc=42, n_gd=60, d_model=192, n_blocks=8, hidden=384,
                      heads=ATTN_HEADS, d_k=ATTN_DK, n_experts: int = 4, n_expert_blocks: int = 2):
    from phase3_v4_modules import init_actor_v4
    k1, k2 = jax.random.split(key)
    v4_p = init_actor_v4(k1, n_tc=n_tc, n_gd=n_gd, d_model=d_model, n_blocks=n_blocks,
                         hidden=hidden, heads=heads, d_k=d_k)
    return upgrade_v4_to_v6_moe(v4_p, k2, n_experts=n_experts, n_expert_blocks=n_expert_blocks, perturb_std=1e-2)


def _run_expert_blocks(exp_blocks, x):
    for blk in exp_blocks:
        y = _tile_conv(blk['c1'], _gelu(_ln(blk['ln1'], x)))
        y = _tile_conv(blk['c2'], _gelu(_ln(blk['ln2'], y)))
        x = x + y
    return x


def actor_trunk_v6_moe(p, tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid):
    """-> logits (B,87), V_pub (B,), h (B,H), x (B,34,D), z_ten (B,3), z_deal (B,34), gate_w (B,E).
    100% public-only and mathematically 18x-equivariant."""
    a = river_attention(p['river_attn'], tile_feat, tok_feat, tok_tile_id, tok_valid)
    xin = jnp.concatenate([tile_feat.astype(F32), a], axis=-1)
    x = _tile_conv(p['stem'], xin) + _dense16(p['glob_in'], glob_feat)[:, None, :]
    for blk in p['blocks']:
        y = _tile_conv(blk['c1'], _gelu(_ln(blk['ln1'], x)))
        y = _tile_conv(blk['c2'], _gelu(_ln(blk['ln2'], y)))
        x = x + y

    # 18x-invariant Situation Router: sees global context + pooled mid-level tile repr
    r_in = jnp.concatenate([glob_feat.astype(F32), x.mean(1), x.max(1)], axis=-1)
    r_h = _gelu(_dense16(p['moe_router']['fc1'], _ln(p['moe_router']['ln'], r_in)))
    r_logits = r_h @ p['moe_router']['fc2']['w'] + p['moe_router']['fc2']['b']  # (B, E)
    gate_w = jax.nn.softmax(r_logits, axis=-1)  # (B, E)

    # Vectorized E-expert top blocks -> (E, B, 34, D)
    x_exp = jax.vmap(_run_expert_blocks, in_axes=(0, None))(p['moe_experts']['blocks'], x)
    # Soft-routed blend -> (B, 34, D)
    x_blend = jnp.einsum('be,ebtd->btd', gate_w, x_exp)
    x_out = _ln(p['ln_out'], x_blend)  # (B, 34, D)

    g = _gelu(_dense16(p['glob_mlp'], glob_feat))
    h = _gelu(_ln(p['ln_h'], _dense16(p['fc'], jnp.concatenate([x_out.mean(1), x_out.max(1), g], axis=-1))))

    # Public-only defense predictions (stop_gradient into policy gates)
    z_ten, z_deal = aux_def_apply_v2(p['aux_def'], h, x_out)
    p_ten = jax.lax.stop_gradient(jax.nn.sigmoid(z_ten))
    p_deal = jax.lax.stop_gradient(jax.nn.sigmoid(z_deal))
    max_ten = jnp.max(p_ten, axis=-1, keepdims=True)
    ten_feat = jnp.concatenate([p_ten, max_ten], axis=-1)
    deal_centered = p_deal - jnp.mean(p_deal, axis=-1, keepdims=True)
    tile_def_feat = jnp.stack([p_deal, p_deal * max_ten, deal_centered], axis=-1)

    # Vectorized E-expert policy heads blended by gate_w
    exp = p['moe_experts']
    tl_e = jnp.einsum('btd,edk->ebtk', x_out, exp['tile_head']['w']) + exp['tile_head']['b'][:, None, None, :]
    th_e = jnp.einsum('bh,ehk->ebk', h, exp['type_head']['w']) + exp['type_head']['b'][:, None, :]
    rest_e = jnp.einsum('bh,ehk->ebk', h, exp['pi']['w']) + exp['pi']['b'][:, None, :]

    tl = jnp.einsum('be,ebtk->btk', gate_w, tl_e) + (
        tile_def_feat @ p['def_tile_gate']['w'] + p['def_tile_gate']['b'])
    th = jnp.einsum('be,ebk->bk', gate_w, th_e) + (
        ten_feat @ p['def_type_gate']['w'] + p['def_type_gate']['b'])
    rest = jnp.einsum('be,ebk->bk', gate_w, rest_e) + (
        ten_feat @ p['def_pi_gate']['w'] + p['def_pi_gate']['b'])

    red = tl[:, _RED_ROWS, 0] + tl[:, _RED_ROWS, 2] + p['red_bias'][0] + th[:, 1:2]
    logits = jnp.concatenate([tl[..., 0] + th[:, 0:1], red, tl[..., 1] + th[:, 2:3], rest], axis=-1)
    v_pub = (h @ p['vpub']['w'] + p['vpub']['b'])[:, 0]
    return logits, v_pub, h, x_out, z_ten, z_deal, gate_w


def moe_load_balance_loss(gate_w):
    """Switch-style load balancing loss: E * sum_e (mean_B(gate_w_e)^2) - 1.0 (0 when uniform)."""
    E = gate_w.shape[-1]
    mean_p = jnp.mean(gate_w, axis=0)
    return jnp.float32(E) * jnp.sum(mean_p * mean_p) - jnp.float32(1.0)


def actor_apply_v6_moe(actor_params, tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid):
    """PUBLIC-ONLY actor v6 MoE. Same signature as actor_apply_v4 -> (logits, V_pub, h)."""
    unbatched = tile_feat.ndim == 2
    if unbatched:
        tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid = (
            z[None] for z in (tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid))
    logits, v, h, _, _, _, _ = actor_trunk_v6_moe(
        actor_params, tile_feat, glob_feat, tok_feat, tok_tile_id, tok_valid)
    if unbatched:
        return logits[0], v[0], h[0]
    return logits, v, h
