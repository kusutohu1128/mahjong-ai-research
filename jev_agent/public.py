"""Strictly project a single player's observation into public decision data."""
import json

RED = {16: '5mr', 52: '5pr', 88: '5sr'}
HONORS = 'ESWNPFC'


def tile(t):
    if t is None:
        return None
    t = int(t)
    if not 0 <= t < 136:
        raise ValueError('invalid tile id')
    if t in RED:
        return RED[t]
    k = t // 4
    return f'{k % 9 + 1}{"mps"[k // 9]}' if k < 27 else HONORS[k - 27]


def kind(action):
    return str(action.action_type).split('.')[-1]


def choices(obs):
    """Collapse only visually identical physical copies, retaining the engine object."""
    result = []
    seen = set()
    drawn = obs.drawn_tile
    for a in obs.legal_actions():
        typ = kind(a)
        pai = tile(a.tile) if a.tile is not None and typ not in ('PASS', 'RIICHI', 'KYUSHU_KYUHAI') else None
        consumed = sorted(tile(t) for t in a.consume_tiles)
        desc = {'type': typ, 'tile': pai, 'consume': consumed}
        if typ == 'DISCARD':
            desc['tsumogiri'] = drawn is not None and a.tile == drawn
        key = json.dumps(desc, sort_keys=True)
        if key not in seen:
            seen.add(key)
            result.append((desc, a))
    if not result:
        raise ValueError('empty legal actions')
    if len(result) > 255:
        raise ValueError('too many choices for API')
    return result


def public_state(obs):
    """Use only explicit fields; never copy observation internals or opponent hands."""
    seat = int(obs.player_id)
    history = []
    for ev in obs.events:
        t = ev.get('type')
        if t == 'start_kyoku':
            history = []
        elif t in ('dahai', 'chi', 'pon', 'daiminkan', 'kakan', 'ankan', 'reach', 'reach_accepted', 'dora'):
            item = {'type': t}
            for field in ('actor', 'target', 'pai', 'tsumogiri', 'dora_marker'):
                if field in ev:
                    item[field] = ev[field]
            if 'consumed' in ev:
                # A concealed kan's red composition is not publicly observable.
                item['consumed'] = [str(x).removesuffix('r') for x in ev['consumed']] if t == 'ankan' else list(ev['consumed'])
            if t == 'ankan' and isinstance(item.get('pai'), str):
                item['pai'] = item['pai'].removesuffix('r')
            history.append(item)
    return {'seat': seat, 'seat_wind': (seat - int(obs.oya)) % 4,
            'round_wind': int(obs.round_wind), 'kyoku_index': int(obs.kyoku_index),
            'dealer': int(obs.oya), 'honba': int(obs.honba), 'riichi_sticks': int(obs.riichi_sticks),
            'scores': list(obs.scores), 'hand': [tile(t) for t in obs.hand],
            'drawn_tile': tile(obs.drawn_tile), 'dora_indicators': [tile(t) for t in obs.dora_indicators],
            'riichi_declared': [bool(x) for x in obs.riichi_declared], 'public_events_this_hand': history}


def request_body(obs, options):
    criteria = {f'a{i}': json.dumps(desc, ensure_ascii=False, sort_keys=True) for i, (desc, _) in enumerate(options)}
    state = public_state(obs)
    state['legal_actions'] = {key: json.loads(value) for key, value in criteria.items()}
    return {'model': 'jev-latest', 'state': json.dumps(state, ensure_ascii=False),
            'questions': {'action': {'type': 'choice', 'instructions': 'Choose the strongest legal action for this riichi mahjong position. Tile suffix r means red five. After RIICHI choose a discard at the next decision. Pick one option.', 'criteria': criteria}}}
