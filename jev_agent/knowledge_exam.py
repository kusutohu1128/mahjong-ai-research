"""Reproducible, offline-scored riichi rule examination (not a playing-strength test)."""
from collections import Counter
from functools import lru_cache
import random
from mahjong.shanten import Shanten
from .evidence import KINDS, INDEX, counts, dora_next, normalize

DOMAINS = ('tile_dora', 'yaku_legality', 'shanten_efficiency', 'public_safety', 'multi_constraint')
TIERS = ('fact', 'board_reading', 'integration')
NOTATION = ('Four-player riichi Mahjong. Tiles 1m-9m, 1p-9p and 1s-9s are suits; '
            'E/S/W/N are east/south/west/north, P/F/C are white/green/red dragons. '
            'Suffix r denotes a physical red five, e.g. 5mr. Choose one supplied option.')
PRIMERS = {
 'tile_dora': 'Dora indicators advance within each suit, wrapping 9 to 1; winds cycle E S W N E and dragons P F C P. A red five is also its ordinary five kind, and adds one dora han. Dora is not a yaku. A kind has four physical copies.',
 'yaku_legality': 'A dragon triplet or a triplet of seat wind or round wind is yakuhai; a pair alone is not. Riichi and seven pairs require a closed hand. Dora alone is not a yaku. Tanyao excludes terminals and honors.',
 'shanten_efficiency': 'Shanten measures distance from a complete hand: tenpai is 0. Compare the 13 tiles after each discard. Ukeire counts copies of draws that reduce shanten; the stated visible-only count is an upper bound, not a wall count.',
 'public_safety': 'A tile kind in an opponent’s own discards is genbutsu against that opponent for ron, including discards before riichi. Red and ordinary fives are the same kind. Safety against one opponent does not establish safety against another.',
 'multi_constraint': 'Apply stated priorities in order. A kind in each named opponent’s discards is genbutsu against both for ron. Red and ordinary fives share a kind. Indicators advance in their suit wrapping 9 to 1, winds E S W N E, and dragons P F C P. A red five adds one dora han.'}

@lru_cache(maxsize=50000)
def shanten(c):
    return Shanten().calculate_shanten(c)

def discard_metrics(hand, tile):
    original = counts(hand)
    c = original.copy(); c[INDEX[tile]] -= 1
    s = shanten(tuple(c)); ukeire = 0
    for i in range(34):
        # Original 14 tiles remain known: the discard is now visible.
        available = 4 - original[i]
        if available:
            c[i] += 1
            if shanten(tuple(c)) < s: ukeire += available
            c[i] -= 1
    return s, ukeire

def make(qid, domain, tier, prompt, options, answer, oracle, facts):
    assert len(options) in (3, 4) and len(set(options)) == len(options) and options.count(answer) == 1
    # Exact positional balance per domain, independent of generation order.
    target = int(qid.split('-')[-1]) % len(options)
    opts = list(options); opts.remove(answer); opts.insert(target, answer)
    return dict(id=qid, domain=domain, tier=tier, prompt=prompt, choices=opts,
                answer_index=target, oracle_description=oracle, oracle_facts=facts)

def tile_questions(form):
    out=[]; offset=0 if form == 'A' else 20
    for j in range(20):
        n=j+offset; kind=KINDS[(n*7)%34]
        if n<34:
            ans=dora_next(kind); pool=([f'{v}{kind[1]}' for v in range(1,10)] if len(kind)==2 else list('ESWN' if kind in 'ESWN' else 'PFC'))
            choices=[ans,kind]+[x for x in pool if x not in (ans,kind)][:2]
            if len(choices)<4: choices += [next(x for x in KINDS if x not in choices)]
            prompt=f'The single dora indicator is {kind}. Which tile kind is dora because of this indicator?'
            facts={'indicator':kind,'case':'successor'}
        elif n<31:
            kind=('5m','E','C')[n-28]; ans='4'; choices=['1','2','3','4']
            prompt=f'In a standard four-player tile set, what is the maximum number of physical tiles of kind {kind}?'
            facts={'kind':kind,'case':'copies'}
        elif n<34:
            suit='mps'[n-31]; kind=f'5{suit}r'; ans=f'5{suit}'
            choices=[ans,f'4{suit}',f'6{suit}',f'9{suit}']
            prompt=f'For tile-kind counting, which ordinary tile has the same kind as {kind}?'
            facts={'kind':kind,'case':'red_kind'}
        else:
            suit='mps'[(n-34)%3]; amount=2+(n-34)//3
            hand=[f'5{suit}r']+[f'5{suit}']*(amount-1); kind=f'4{suit}'; ans=str(amount+1)
            choices=[str(x) for x in range(1,5)]
            prompt=f'The single dora indicator is {kind}. A winning hand contains {", ".join(hand)} and no other dora. How many total dora han do these tiles add?'
            facts={'indicator':kind,'case':'red_count','hand':hand}
        out.append(make(f'{form}-tile_dora-{j}', 'tile_dora', 'fact' if n<34 else 'integration', prompt, choices, ans, 'jev_agent.evidence.dora_next and physical red-five bonus', facts))
    return out

def yaku_questions(form):
    out=[]
    winds='ESWN'; dragons='PFC'; kinds=list(KINDS[:27])
    for j in range(20):
        n=j+(0 if form=='A' else 20); typ=n%5
        if typ==0:
            seat=winds[(n//5)%4]; rnd=winds[((n//5)+1+n//20)%4]; guest=next(w for w in winds if w not in (seat,rnd)); dragon=dragons[(n//5)%3]
            prompt=f'Seat wind {seat}, round wind {rnd}. Which single triplet is neither a seat-wind, round-wind, nor dragon yakuhai triplet?'
            options=[seat,rnd,guest,dragon]; answer=guest; facts={'case':'guest','seat':seat,'round':rnd,'guest':guest,'dragon':dragon}
        elif typ==1:
            seat=winds[(n//5)%4]; rnd=winds[((n//5)+1+n//20)%4]; guest=next(w for w in winds if w not in (seat,rnd)); dragon=dragons[(n//5)%3]
            prompt=f'Seat wind {seat}, round wind {rnd}. Which group alone is a dragon yakuhai?'
            options=[f'triplet {dragon}',f'pair {dragon}',f'triplet {guest}',f'pair {seat}']; answer=f'triplet {dragon}'; facts={'case':'dragon','dragon':dragon}
        elif typ==2:
            x=2+(n//5)%6
            prompt=f'An open hand has the called sequence {x}m {x+1}m {x+2}m, {(n//5)%4+1} dora han, and no yaku. Which statement is correct?'
            options=['It cannot win on dora alone','Dora alone is a yaku','An open hand may declare riichi','Seven pairs is legal while open']; answer=options[0]; facts={'case':'open_no_yaku'}
        elif typ==3:
            tile=[x for x in kinds if x[0] not in '19'][(n*3+n//20)%21]; terminal=('1m','9p','E','N')[(n//5)%4]
            prompt=f'For tanyao, which tile among these would disqualify a hand? The other tiles shown are {tile} and other simples.'
            simples=['2m','4p','6s']
            options=[terminal]+simples; answer=terminal; facts={'case':'tanyao','terminal':terminal}
        else:
            seat=winds[(n//5)%4]; rnd=winds[((n//5)+1)%4]; target='Riichi' if n<20 else 'Seven pairs'
            prompt=f'Seat wind {seat}, round wind {rnd}. Which of the listed patterns requires a closed hand: {target} or the listed yakuhai?'
            options=[target,'Dragon triplet yakuhai','Seat-wind triplet yakuhai','Round-wind triplet yakuhai']; answer=target; facts={'case':'closed_required','target':target}
        out.append(make(f'{form}-yaku_legality-{j}', 'yaku_legality', TIERS[1 if typ in (0,1,3) else 0], prompt, options, answer, 'Explicit standard riichi yaku eligibility', facts))
    return out

def safety_questions(form):
    out=[]; rng=random.Random(251+(form=='B'))
    for j in range(20):
        tiles=rng.sample(list(KINDS), 9)
        if j==0: tiles=['5m']+rng.sample([x for x in KINDS if x!='5m'],8)
        safe=tiles[0]; others=tiles[1:4]
        red=(safe in ('5m','5p','5s'))
        river=[safe+'r' if red and (j%2 or j==0) else safe]+tiles[4:6]
        other=tiles[6:9]
        prompt=f'Opponent A discarded {", ".join(river)} before declaring riichi; opponent B discarded {", ".join(other)}. Which option is confirmed genbutsu for ron against A?'
        out.append(make(f'{form}-public_safety-{j}','public_safety','board_reading',prompt,[safe]+others,safe,'Normalize red five; membership in target opponent discard kinds',{'target_discards':river,'other_discards':other}))
    return out

def multi_questions(form):
    out=[]; rng=random.Random(321+(form=='B'))
    for j in range(20):
        if j%3==2:
            suit='mps'[(j//3+(form=='B'))%3]; indicator='4'+suit; a='5'+suit
            b,c,e,f=rng.sample([x for x in KINDS if x not in (a,indicator)],4)
            ra=[a,b,e]; rb=[a,c,f]; answer=a+'r'; choices=[a+'r',a,b,c]
            prompt=(f'Your four candidate physical tiles are {", ".join(choices)}. Opponent A discarded {", ".join(ra)}; '
                    f'opponent B discarded {", ".join(rb)}. The single dora indicator is {indicator}. '
                    'First restrict to tiles confirmed genbutsu for ron against BOTH opponents; among those choose the physical tile with the largest total dora han.')
            facts={'a_discards':ra,'b_discards':rb,'indicator':indicator,'case':'safe_max_dora'}
        else:
            indicator=rng.choice(list(KINDS)); a=dora_next(indicator)
            b,c,d,e,f=rng.sample([x for x in KINDS if x not in (a,indicator)], 5)
            ra=[a,b,c,e]; rb=[a,b,d,f]; choices=[a,b,c,d]
            require_dora=(j%3==1); answer=a if require_dora else b
            requirement='is indicator dora' if require_dora else 'is not indicator dora'
            prompt=(f'Opponent A discarded {", ".join(ra)}; opponent B discarded {", ".join(rb)}. '
                    f'The single dora indicator is {indicator}. All listed tiles are ordinary, not red. '
                    f'Choose a tile that is confirmed genbutsu for ron against BOTH A and B and {requirement}.')
            facts={'a_discards':ra,'b_discards':rb,'indicator':indicator,'case':'safe_dora' if require_dora else 'safe_not_dora'}
        out.append(make(f'{form}-multi_constraint-{j}','multi_constraint','integration',prompt,choices,answer,'Intersect both normalized discard sets and apply indicator/red dora condition',facts))
    return out

def hand_random(rng):
    c=[0]*34
    # Generate plausible partially structured concealed hands, with occasional honors.
    for _ in range(4):
        if rng.randrange(3):
            base=rng.randrange(3)*9+rng.randrange(7); group=[base,base+1,base+2]
        else:
            k=rng.randrange(34); group=[k]*3
        for k in group:
            if c[k]<4: c[k]+=1
    while sum(c)<14:
        k=rng.randrange(34)
        if c[k]<4: c[k]+=1
    for _ in range(rng.randint(1,3)):
        x=rng.choice([i for i,v in enumerate(c) if v]); c[x]-=1
        y=rng.choice([i for i,v in enumerate(c) if v<4]); c[y]+=1
    return [KINDS[i] for i,v in enumerate(c) for _ in range(v)]

def shanten_questions(form):
    out=[]; rng=random.Random(701+(form=='B')); seen=set(); tries=0
    while len(out)<20 and tries<3000:
        tries+=1; hand=hand_random(rng); sig=tuple(hand)
        if sig in seen: continue
        seen.add(sig); kinds=sorted(set(hand),key=INDEX.get)
        if len(kinds)<4: continue
        candidates=rng.sample(kinds,4); j=len(out); mode=j%3
        metrics={k:discard_metrics(hand,k) for k in candidates}
        if mode==0:
            tile=candidates[0]; value=metrics[tile][0]; opts=[str(value+x) for x in (0,1,2,3)]
            prompt=f'Concealed 14 tiles: {" ".join(hand)}. After discarding {tile}, what is the shanten number of the 13 tiles? Use -1 for complete and 0 for tenpai.'
            answer=str(value); tier='board_reading'
        elif mode==1:
            best=min(v[0] for v in metrics.values()); winners=[k for k,v in metrics.items() if v[0]==best]
            if len(winners)!=1: continue
            opts=candidates; answer=winners[0]; tier='integration'
            prompt=f'Concealed 14 tiles: {" ".join(hand)}. Among the four listed legal discards, which uniquely minimizes the shanten of the remaining 13 tiles?'
        else:
            best=min(v[0] for v in metrics.values()); eligible=[k for k,v in metrics.items() if v[0]==best]
            if len(eligible)<2: continue
            most=max(metrics[k][1] for k in eligible); winners=[k for k in eligible if metrics[k][1]==most]
            if len(winners)!=1: continue
            opts=candidates; answer=winners[0]; tier='integration'
            prompt=(f'Concealed 14 tiles: {" ".join(hand)}. No other tiles are known. Among the four listed legal discards, first minimize 13-tile shanten, then maximize the sum of remaining possible copies of draws that reduce it. '
                    'Count the discarded tile as visible; this is an upper bound, not a wall count. Which discard uniquely wins?')
        out.append(make(f'{form}-shanten_efficiency-{j}','shanten_efficiency',tier,prompt,opts,answer,'mahjong.shanten.Shanten on each discard and each possible draw; four minus original own copies',{'hand':hand,'candidates':candidates,'metrics':metrics,'mode':mode}))
    if len(out)!=20: raise RuntimeError('could not construct shanten questions')
    return out

@lru_cache(maxsize=2)
def generate_form(form):
    if form not in ('A','B'): raise ValueError('form must be A or B')
    result=tile_questions(form)+yaku_questions(form)+shanten_questions(form)+safety_questions(form)+multi_questions(form)
    assert len(result)==100 and len({q['prompt'] for q in result})==100
    return result
