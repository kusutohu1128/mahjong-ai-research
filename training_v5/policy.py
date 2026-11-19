"""Resolve the existing 82-way policy into legal physical actions consistently."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'scaling_v2'))
from core import EventAgent
RED={16,52,88}
def resolve(obs,action_id):
    choices=[a for a in obs.legal_actions() if a.encode()==action_id]
    if not choices:raise ValueError('No legal action for policy ID')
    if len(choices)==1:return choices[0]
    if str(choices[0].action_type).endswith('.DISCARD'):
        normal=[a for a in choices if a.tile not in RED]
        pool=normal or choices
        drawn=obs.drawn_tile
        return next((a for a in pool if a.tile==drawn),min(pool,key=lambda a:a.tile))
    return min(choices,key=lambda a:(-sum(t in RED for t in a.consume_tiles),
        tuple(sorted(a.consume_tiles)),a.tile if a.tile is not None else -1))
class CanonicalAgent(EventAgent):
    def act(self,obs,expected_event_id):
        original,trace=super().act(obs,expected_event_id)
        selected=resolve(obs,original.encode())
        trace['canonical_changed']=selected.to_mjai()!=original.to_mjai() or selected.tile!=original.tile
        trace['red_preserved']=str(original.action_type).endswith('.DISCARD') and original.tile in RED and selected.tile not in RED
        trace['selected_action']=selected.to_mjai()
        trace['decoder']='normal-five first; drawn-tile tie break; include available red tiles in calls'
        return selected,trace
