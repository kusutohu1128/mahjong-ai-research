"""Sequential GPU experiments; persistent status and per-run logs."""
import argparse,json,subprocess,sys,time
from pathlib import Path
from pipeline import write_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=2);a=p.parse_args()
    status=dict(started_at=time.time(),epochs=a.epochs,completed=[],running=None)
    def run(label,cmd):
        status['running']=label;write_json('runs/scaling-v2-status.json',status)
        print('START '+label,flush=True)
        log=Path('runs/scaling-v2-'+label+'.log');log.parent.mkdir(exist_ok=True)
        started=time.perf_counter()
        with log.open('w') as f:
            result=subprocess.run([sys.executable,*cmd],stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:
            status['error']=dict(label=label,exit_code=result.returncode,log=str(log))
            write_json('runs/scaling-v2-status.json',status)
            print(log.read_text()[-5000:],flush=True)
            raise SystemExit(result.returncode)
        status['completed'].append(dict(label=label,seconds=time.perf_counter()-started))
        write_json('runs/scaling-v2-status.json',status)
        print('DONE '+label+' '+str(status['completed'][-1]['seconds']),flush=True)
    for size in ['tiny','medium','large']:
        run('probe-'+size,['scaling_v2/probe.py','--size',size])
    for size in ['tiny','medium','large']:
        cmd=['scaling_v2/pipeline.py','train','--size',size,'--data','data/scaling-v2.pt',
            '--checkpoint','checkpoints/scaling-v2-'+size+'.pt','--epochs',str(a.epochs),
            '--device','cuda','--batch','8','--unroll','2','--amp','--grad-checkpoint',
            '--lr','0.0001','--report','runs/scaling-v2-training-'+size+'.json']
        if Path('checkpoints/scaling-v2-'+size+'.pt').exists():cmd.append('--resume')
        run('train-'+size,cmd)
        run('test-'+size,['scaling_v2/heldout.py','--size',size])
        run('eval-'+size,['scaling_v2/pipeline.py','eval',
            '--checkpoint','checkpoints/scaling-v2-'+size+'.pt','--games','4',
            '--device','cuda','--report','runs/scaling-v2-eval-'+size+'.json',
            '--trace','runs/scaling-v2-trace-'+size+'.jsonl'])
    status['running']=None;status['finished_at']=time.time()
    write_json('runs/scaling-v2-status.json',status)
    print('ALL COMPLETED',flush=True)
if __name__=='__main__':main()
