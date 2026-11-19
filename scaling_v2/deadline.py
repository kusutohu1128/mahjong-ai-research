"""Deadline boundary: run inference in a disposable process, return legal fallback on timeout."""
import multiprocessing as mp
import queue
import time
import torch
from riichienv import Observation
from core import EventAgent, load_model


def _worker(checkpoint, seat, device, incoming, outgoing, delay_ms):
    try:
        torch.set_num_threads(2)
        model, _ = load_model(checkpoint,device)
        agent = EventAgent(model,seat,device)
        outgoing.put(('ready',None,None))
        while True:
            message = incoming.get()
            if message is None:return
            kind,payload = message
            if kind=='event':
                event,eid=payload;agent.on_event(event,eid)
            elif kind=='act':
                request_id,encoded,eid=payload
                if delay_ms:time.sleep(delay_ms/1000)
                action,trace=agent.act(Observation.deserialize_from_base64(encoded),eid)
                outgoing.put(('result',request_id,(action.encode(),trace)))
    except Exception as error:
        outgoing.put(('error',None,repr(error)))


class DeadlineAgent:
    """Prewarm before play. Background events are FIFO; replies are request-ID checked.

    The parent's wait is bounded; OS scheduling/IPC still prevent a hard real-time guarantee.
    A timed-out worker may finish its old request, but stale results are never used.
    """
    def __init__(self,checkpoint,seat,device='cpu',deadline_ms=1500,reserve_ms=50,
                 inference_delay_ms=0):
        if deadline_ms<=reserve_ms or reserve_ms<0:raise ValueError('Invalid deadline')
        self.seat=seat;self.event_id=-1;self.request_id=0
        self.deadline_ms=deadline_ms;self.reserve_ms=reserve_ms;self.degraded=False
        context=mp.get_context('spawn')
        self.incoming=context.Queue(maxsize=2048);self.outgoing=context.Queue()
        self.process=context.Process(target=_worker,args=(str(checkpoint),seat,device,
            self.incoming,self.outgoing,inference_delay_ms),daemon=True)
        self.process.start()
        try:kind,_,info=self.outgoing.get(timeout=30)
        except queue.Empty:
            self.close();raise RuntimeError('Inference worker failed to start')
        if kind!='ready':
            self.close();raise RuntimeError(info)

    def on_event(self,event,event_id):
        if event_id!=self.event_id+1:raise ValueError('Event order mismatch')
        # Send only the public view, never the omniscient simulator event.
        from core import public_event
        try:self.incoming.put_nowait(('event',(public_event(event,self.seat),event_id)))
        except queue.Full:self.degraded=True
        self.event_id=event_id

    def act(self,obs,expected_event_id):
        start=time.perf_counter()
        if expected_event_id!=self.event_id:raise ValueError('Stale event version')
        if obs.player_id!=self.seat:raise ValueError('Wrong seat')
        legal=obs.legal_actions()
        if not legal:raise ValueError('No legal action')
        fallback=next((a for a in legal if str(a.action_type).endswith(('.RON','.TSUMO'))),
            next((a for a in legal if str(a.action_type).endswith('.PASS')),legal[0]))
        reason='worker_unavailable'
        if not self.degraded and self.process.is_alive():
            self.request_id+=1;request_id=self.request_id
            try:self.incoming.put_nowait(('act',(request_id,obs.serialize_to_base64(),self.event_id)))
            except queue.Full:self.degraded=True
            stop=start+(self.deadline_ms-self.reserve_ms)/1000
            while not self.degraded:
                remaining=stop-time.perf_counter()
                if remaining<=0:
                    reason='deadline';break
                try:kind,rid,result=self.outgoing.get(timeout=remaining)
                except queue.Empty:
                    reason='deadline';break
                if kind=='error':
                    self.degraded=True;reason='worker_error';break
                if kind!='result' or rid!=request_id:continue
                aid,trace=result
                if trace['event_id']!=self.event_id:continue
                action=next((a for a in legal if a.encode()==aid),None)
                if action is None:reason='invalid_response';break
                trace['worker_decision_ms']=trace['decision_ms']
                trace['decision_ms']=(time.perf_counter()-start)*1000
                trace['deadline_missed']=trace['decision_ms']>self.deadline_ms
                trace['fallback']=False;trace['deadline_wrapper']=True
                return action,trace
        trace=dict(event_id=self.event_id,seat=self.seat,selected_action=fallback.to_mjai(),
            fallback=True,fallback_reason=reason,deadline_wrapper=True,
            decision_ms=(time.perf_counter()-start)*1000)
        trace['deadline_missed']=trace['decision_ms']>self.deadline_ms
        return fallback,trace

    def close(self):
        if not hasattr(self,'process'):return
        try:self.incoming.put_nowait(None)
        except queue.Full:pass
        self.process.join(timeout=.2)
        if self.process.is_alive():self.process.terminate();self.process.join(timeout=1)
        self.incoming.close();self.outgoing.close()

    def __enter__(self):return self
    def __exit__(self,*_):self.close()
