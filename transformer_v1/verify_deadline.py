"""Exercise the outer timeout, including deliberately slow inference."""
import json
from pathlib import Path
import time
from riichienv import RiichiEnv
from deadline import DeadlineAgent


def main():
    checkpoint=Path('checkpoints/transformer-v1.pt').resolve()
    result=[]
    for delay,limit in [(0,1500),(500,100)]:
        e=RiichiEnv(seed=10);obs=e.reset(seed=10)[0]
        with DeadlineAgent(checkpoint,0,deadline_ms=limit,
                reserve_ms=20,inference_delay_ms=delay) as agent:
            for eid,event in enumerate(e.mjai_log):agent.on_event(event,eid)
            start=time.perf_counter();action,trace=agent.act(obs,len(e.mjai_log)-1)
            elapsed=(time.perf_counter()-start)*1000
            assert action.encode() in {a.encode() for a in obs.legal_actions()}
            assert trace['fallback']==bool(delay)
            assert elapsed<limit+50,elapsed
            result.append(dict(injected_delay_ms=delay,deadline_ms=limit,
                measured_ms=elapsed,fallback=trace['fallback']))
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
