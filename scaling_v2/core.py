"""Event-recurrent riichi Transformer. No language model or hidden-state inputs."""
from dataclasses import asdict, dataclass
import copy
import json
import time
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

SCHEMA = 'riichi-event-memory-scale-v2'
EVENTS = {name: i + 1 for i, name in enumerate([
    'start_game', 'start_kyoku', 'tsumo', 'dahai', 'chi', 'pon',
    'daiminkan', 'ankan', 'kakan', 'reach', 'reach_accepted', 'dora',
    'hora', 'ryukyoku', 'end_kyoku', 'end_game', 'unknown'])}


def tile_id(pai):
    if pai is None or pai == '?':
        return 0
    p = pai.replace('r', '')
    if len(p) == 2 and p[0].isdigit():
        return 1 + 'mps'.index(p[1]) * 9 + int(p[0]) - 1
    return 28 + 'ESWNPFC'.index(p)


def public_event(event, seat):
    """Whitelist before use; never copy raw omniscient simulator logs into inputs."""
    e = {k: copy.deepcopy(event[k]) for k in (
        'type', 'actor', 'target', 'pai', 'consumed', 'tsumogiri',
        'dora_marker') if k in event}
    if e.get('type') == 'tsumo' and e.get('actor') != seat:
        e['pai'] = '?'
    # start_kyoku's tehais, ura markers and hidden simulator metadata are excluded.
    return e


def event_token(event, seat):
    e = public_event(event, seat)
    role = lambda k: (int(e[k]) - seat) % 4 + 1 if k in e else 0
    pai = e.get('pai', e.get('dora_marker'))
    consumed = (e.get('consumed', []) + ['?', '?', '?'])[:3]
    return [EVENTS.get(e['type'], EVENTS['unknown']), role('actor'), tile_id(pai),
            role('target'), 0 if 'tsumogiri' not in e else 1 + int(e['tsumogiri']),
            *[tile_id(p) for p in consumed],
            0 if pai is None or pai == '?' else 1 + int('r' in pai)]


def observation_arrays(obs):
    seat = obs.player_id
    if any(hand for p, hand in enumerate(obs.hands) if p != seat):
        raise ValueError('Opponent private hand present in observation')
    x = np.frombuffer(obs.encode(), np.float32).reshape(74, 34).copy()
    mask = np.zeros(82, np.bool_)
    for a in obs.legal_actions():
        mask[a.encode()] = True
    # Physical IDs deduplicate called discards shared by river and meld views.
    visible = set(obs.hand) | set(obs.dora_indicators)
    for river in obs.discards:
        visible.update(river)
    for melds in obs.melds:
        for meld in melds:
            visible.update(meld.tiles)
    known = np.bincount([t // 4 for t in visible], minlength=34)
    if np.any(known > 4):
        raise ValueError('Inconsistent visible tile counts')
    unseen = (4 - known).astype(np.float32) / 4
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite input')
    return x, mask, unseen


@dataclass
class Config:
    width: int = 192
    heads: int = 6
    event_layers: int = 2
    board_layers: int = 4
    memory_slots: int = 8


PRESETS = {
    'tiny': Config(),
    'medium': Config(width=512, heads=8, event_layers=2, board_layers=8),
    'large': Config(width=1024, heads=16, event_layers=4, board_layers=12),
}

class MemoryTransformer(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or Config()
        self.gradient_checkpointing = False
        c = self.config
        self.event_emb = nn.ModuleList(nn.Embedding(n, c.width, padding_idx=0)
                                      for n in [18, 5, 35, 5, 3, 35, 35, 35, 3])
        self.initial_memory = nn.Parameter(torch.randn(c.memory_slots, c.width) * .02)
        def encoder(layers):
            layer = nn.TransformerEncoderLayer(c.width, c.heads, c.width * 4,
                dropout=0., batch_first=True, norm_first=True)
            enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            # TransformerEncoder clones layers: explicitly initialize them independently.
            for p in enc.parameters():
                if p.ndim > 1:
                    nn.init.xavier_uniform_(p)
            return enc
        self.event_encoder = encoder(c.event_layers)
        self.memory_norm = nn.LayerNorm(c.width)
        self.tile_proj = nn.Linear(74, c.width)
        self.tile_pos = nn.Embedding(34, c.width)
        self.query = nn.Parameter(torch.randn(1, c.width) * .02)
        self.board_encoder = encoder(c.board_layers)
        self.out_norm = nn.LayerNorm(c.width)
        self.action = nn.Linear(c.width, 82)
        self.tenpai = nn.Linear(c.width, 3)
        self.waits = nn.Linear(c.width, 3 * 34)
        self.hand_counts = nn.Linear(c.width, 3 * 34)

    def encode(self, encoder, x):
        if self.training and self.gradient_checkpointing:
            return checkpoint(encoder, x, use_reentrant=False)
        return encoder(x)

    def empty_memory(self, batch=1):
        return self.initial_memory.unsqueeze(0).expand(batch, -1, -1)

    def update(self, memory, tokens):
        """One event per lane. Padding (type=0) leaves a lane unchanged."""
        reset = tokens[:, 0].eq(EVENTS['start_kyoku'])
        old = torch.where(reset[:, None, None], self.empty_memory(len(tokens)), memory)
        event = sum(emb(tokens[:, i]) for i, emb in enumerate(self.event_emb))
        z = self.encode(self.event_encoder, torch.cat([old, event[:, None]], dim=1))
        updated = self.memory_norm(.5 * old + .5 * z[:, :self.config.memory_slots])
        return torch.where(tokens[:, :1, None].ne(0), updated, memory)

    def decide(self, memory, board, mask, unseen):
        tiles = self.tile_proj(board.transpose(1, 2))
        tiles = tiles + self.tile_pos(torch.arange(34, device=board.device))
        query = self.query.unsqueeze(0).expand(len(board), -1, -1)
        z = self.encode(self.board_encoder, torch.cat([query, memory, tiles], dim=1))
        state = self.out_norm(z[:, 0])
        return dict(logits=self.action(state).float().masked_fill(~mask, -1e9),
            tenpai_logits=self.tenpai(state),
            wait_logits=self.waits(state).reshape(-1, 3, 34),
            hand_counts=torch.sigmoid(self.hand_counts(state).reshape(-1, 3, 34)) * unseen[:, None])


class EventAgent:
    """Persistent per-seat state. Caller delivers every event exactly once in order."""
    def __init__(self, model, seat, device='cpu', deadline_ms=1500):
        self.model = model.eval()
        self.seat, self.device, self.deadline_ms = seat, device, deadline_ms
        self.memory = model.empty_memory().detach().clone()
        self.event_id = -1
        self.previous_predictions = None

    @torch.inference_mode()
    def on_event(self, event, event_id):
        if event_id != self.event_id + 1:
            raise ValueError('Missing, duplicate or out-of-order event')
        if event['type'] == 'start_kyoku':
            self.previous_predictions = None
        token = torch.tensor([event_token(event, self.seat)], device=self.device)
        self.memory = self.model.update(self.memory, token)
        self.event_id = event_id

    @torch.inference_mode()
    def act(self, obs, expected_event_id):
        start = time.perf_counter()
        if expected_event_id != self.event_id:
            raise ValueError('Stale memory')
        if obs.player_id != self.seat:
            raise ValueError('Wrong player observation')
        legal = obs.legal_actions()
        if not legal:
            raise ValueError('No action required')
        x, mask, unseen = observation_arrays(obs)
        output = self.model.decide(self.memory,
            torch.tensor(x[None], device=self.device),
            torch.tensor(mask[None], device=self.device),
            torch.tensor(unseen[None], device=self.device))
        probabilities = output['logits'].softmax(-1)[0].cpu().numpy()
        tenpai = output['tenpai_logits'].sigmoid()[0].cpu().numpy()
        waits = output['wait_logits'].sigmoid()[0].cpu().numpy()
        counts = output['hand_counts'][0].cpu().numpy()
        selected = int(probabilities.argmax())
        action = next(a for a in legal if a.encode() == selected)
        # This is a measured soft deadline, not a preemptive hard-time scheduler.
        ms = (time.perf_counter() - start) * 1000
        overrun = ms > self.deadline_ms
        if overrun:
            # Already late: choose a current legal fallback, and RECORD the miss.
            action = next((a for a in legal if str(a.action_type).endswith(('.RON', '.TSUMO'))), legal[0])
        top = np.argsort(probabilities)[::-1]
        candidates = [dict(action_id=int(i), probability=float(probabilities[i]))
                      for i in top if mask[i]][:5]
        memo = []
        for q in range(3):
            delta = None if self.previous_predictions is None else float(tenpai[q] - self.previous_predictions[q])
            memo.append(dict(seat=(self.seat + q + 1) % 4,
                tenpai_probability=float(tenpai[q]), tenpai_change=delta,
                structural_wait_candidates=[dict(tile_type=int(i), probability=float(waits[q, i]))
                    for i in np.argsort(waits[q])[::-1][:5]],
                expected_hand_counts=(counts[q] * 4).tolist()))
        self.previous_predictions = tenpai.copy()
        trace = dict(event_id=self.event_id, seat=self.seat, selected_action=action.to_mjai(),
            candidates=candidates, opponents=memo, decision_ms=ms,
            deadline_missed=overrun, fallback=overrun,
            explanation='候補確率と相手予測の記録。判断の因果的説明や校正済み確率ではない。')
        return action, trace

    def snapshot(self):
        return dict(memory=self.memory.detach().cpu().clone(), event_id=self.event_id,
            seat=self.seat, previous_predictions=copy.deepcopy(self.previous_predictions))

    def restore(self, state):
        if state['seat'] != self.seat:
            raise ValueError('Snapshot belongs to a different seat')
        self.memory = state['memory'].to(self.device).clone()
        self.event_id = state['event_id']
        self.previous_predictions = copy.deepcopy(state['previous_predictions'])


def load_model(path, device='cpu'):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['schema'] != SCHEMA:
        raise ValueError('Schema mismatch')
    model = MemoryTransformer(Config(**state['config'])).to(device)
    model.load_state_dict(state['model'])
    return model.eval(), state
