"""Deterministic facts from one player's public projection; never inspect hidden tiles."""
from collections import Counter
from mahjong.shanten import Shanten

VERSION = 'evidence-v1-own-hand-public-upper-bound'
KINDS = tuple(f'{n}{s}' for s in 'mps' for n in range(1, 10)) + tuple('ESWNPFC')
INDEX = {tile: i for i, tile in enumerate(KINDS)}


class EvidenceError(ValueError):
    """The input is inconsistent or cannot support exact evidence."""


def normalize(tile):
    if not isinstance(tile, str):
        raise EvidenceError('invalid tile')
    if tile in ('5mr', '5pr', '5sr'):
        tile = tile[:-1]
    if tile not in INDEX:
        raise EvidenceError('invalid tile')
    return tile


def counts(tiles):
    result = [0] * 34
    for tile in tiles:
        result[INDEX[normalize(tile)]] += 1
    if max(result, default=0) > 4:
        raise EvidenceError('more than four own copies')
    return result


def dora_next(tile):
    tile = normalize(tile)
    if len(tile) == 2:
        return f'{int(tile[0]) % 9 + 1}{tile[1]}'
    cycle = 'ESWN' if tile in 'ESWN' else 'PFC'
    return cycle[(cycle.index(tile) + 1) % len(cycle)]


def _seat(value):
    if type(value) is not int or value not in range(4):
        raise EvidenceError('invalid seat')
    return value


def extract(state, entries):
    """Return exact own-hand shanten and visible-only upper bounds, or raise EvidenceError.

    entries are (original action id, action dict) pairs. Only hand, public events,
    dora indicators and winds are read; caller must separately project its model input.
    """
    try:
        seat = _seat(state['seat'])
        seat_wind = _seat(state['seat_wind'])
        round_wind = _seat(state['round_wind'])
        hand = state['hand']
        events = state['public_events_this_hand']
        indicators = state['dora_indicators']
        if not all(isinstance(x, list) for x in (hand, events, indicators)):
            raise EvidenceError('invalid public state')
        own = counts(hand)
        visible = [0] * 34
        discarded = {str(s): set() for s in range(4) if s != seat}
        melds = [0] * 4
        pon_kinds = [Counter() for _ in range(4)]
        last_discard = None
        dora_events = Counter()
        def seen(tile):
            visible[INDEX[normalize(tile)]] += 1
        for event in events:
            if not isinstance(event, dict):
                raise EvidenceError('invalid event')
            typ = event.get('type')
            if typ == 'dora':
                dora_events[normalize(event['dora_marker'])] += 1
            if typ in ('dahai', 'chi', 'pon', 'daiminkan', 'ankan', 'kakan'):
                actor = _seat(event.get('actor'))
                if typ == 'dahai':
                    seen(event['pai'])
                    last_discard = (actor, normalize(event['pai']))
                    if actor != seat:
                        discarded[str(actor)].add(normalize(event['pai']))
                elif typ in ('chi', 'pon', 'daiminkan', 'ankan'):
                    consumed = event['consumed']
                    expected = {'chi': 2, 'pon': 2, 'daiminkan': 3, 'ankan': 4}[typ]
                    if not isinstance(consumed, list) or len(consumed) != expected:
                        raise EvidenceError('invalid meld consumed')
                    kinds = [normalize(tile) for tile in consumed]
                    if typ != 'ankan':
                        called = normalize(event['pai'])
                        target = _seat(event.get('target'))
                        if target == actor or last_discard != (target, called):
                            raise EvidenceError('call without matching public discard')
                        kinds.append(called)
                        last_discard = None
                    if typ == 'chi':
                        positions = sorted(INDEX[t] for t in kinds)
                        if positions[0] >= 27 or positions[0] // 9 != positions[-1] // 9 or positions != list(range(positions[0], positions[0] + 3)):
                            raise EvidenceError('invalid chi')
                    elif len(set(kinds)) != 1:
                        raise EvidenceError('invalid meld tiles')
                    for tile in consumed:
                        seen(tile)
                    melds[actor] += 1
                    if typ == 'pon':
                        pon_kinds[actor][normalize(event['pai'])] += 1
                else:
                    tile = normalize(event['pai'])
                    if pon_kinds[actor][tile] < 1:
                        raise EvidenceError('kakan without public pon')
                    pon_kinds[actor][tile] -= 1
                    seen(tile)
        for indicator in indicators:
            seen(indicator)
        indicator_counts = Counter(normalize(tile) for tile in indicators)
        if any(n > indicator_counts[k] for k, n in dora_events.items()):
            raise EvidenceError('dora event absent from indicator list')
        used = [a + b for a, b in zip(own, visible)]
        if any(n > 4 for n in used) or any(n > 4 for n in melds):
            raise EvidenceError('inconsistent public tile or meld counts')
        if len(hand) not in (1, 2, 4, 5, 7, 8, 10, 11, 13, 14):
            raise EvidenceError('unsupported concealed hand length')
        if (14 - len(hand)) // 3 != melds[seat]:
            raise EvidenceError('concealed hand length does not match own melds')
        discards = [(key, action) for key, action in entries if action.get('type') == 'DISCARD']
        if discards and len(hand) not in (2, 5, 8, 11, 14):
            raise EvidenceError('discard requires drawn hand length')
        shanten = Shanten()
        dora = [dora_next(x) for x in indicators]
        candidates = {}
        for key, action in discards:
            physical = action.get('tile')
            if physical not in hand:
                raise EvidenceError('discard tile not in own hand')
            after = list(hand)
            after.remove(physical)
            c = counts(after)
            base = shanten.calculate_shanten(c)
            effective = {}
            for i, kind in enumerate(KINDS):
                if c[i] >= 4:
                    continue
                c[i] += 1
                improved = shanten.calculate_shanten(c) < base
                c[i] -= 1
                if improved:
                    effective[kind] = 4 - used[i]
            values = set('PFC') | {'ESWN'[seat_wind], 'ESWN'[round_wind]}
            normalized = [normalize(t) for t in after]
            candidates[key] = {
                'discard_kind': normalize(physical), 'shanten_after_discard': base,
                'effective_draw_kinds': list(effective), 'available_upper_copies_by_kind': effective,
                'upper_bound_ukeire_copies': sum(effective.values()),
                'red_fives_after': sum(t in ('5mr', '5pr', '5sr') for t in after),
                'dora_kind_counts_after': {k: normalized.count(k) for k in dict.fromkeys(dora)},
                'non_simple_count_after': sum(len(t) == 1 or t[0] in '19' for t in normalized),
                'yakuhai_counts_after': {k: normalized.count(k) for k in KINDS if k in values},
                'suit_honor_counts_after': {s: sum(t.endswith(s) for t in normalized if len(t) == 2) for s in 'mps'} | {'honors': sum(len(t) == 1 for t in normalized)},
                'ron_safety_by_opponent': {s: ('GENBUTSU_PERMANENT_FURITEN' if normalize(physical) in kinds else 'NOT_CONFIRMED') for s, kinds in discarded.items()},
            }
        return {'version': VERSION, 'shanten_source': 'mahjong.shanten.Shanten.calculate_shanten',
                'assumptions': 'Own hand and public events only. Unseen copies are upper bounds, not wall availability. Genbutsu applies to ron by the named opponent; no deal-in probability or future tsumo safety is implied. Shanten does not guarantee yaku.',
                'own_hand_kind_counts': {k: own[i] for i, k in enumerate(KINDS) if own[i]},
                'public_seen_kind_counts': {k: visible[i] for i, k in enumerate(KINDS) if visible[i]},
                'own_meld_count': melds[seat], 'dora_kinds': dora,
                'candidates': candidates}
    except EvidenceError:
        raise
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise EvidenceError('invalid or unsupported public state') from exc
