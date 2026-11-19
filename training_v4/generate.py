import json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
status=dict(started=time.time(),phase='data-generation',splits={})
def save(): (ROOT/'runs/training-v4-status.json').write_text(json.dumps(status,indent=2))
save()
for split,games,seed in [('train',256,740000),('validation',64,750000),('test',64,760000)]:
    target=ROOT/'data'/('mortal-v4-'+split+'.pt')
    status['current_split']=split;save()
    if not target.exists():
        log=ROOT/'runs'/('mortal-v4-collect-'+split+'.log')
        with log.open('w') as f:
            p=subprocess.run([sys.executable,str(ROOT/'training_v4/collect.py'),'--games',str(games),
                '--seed',str(seed),'--output',str(target)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        if p.returncode:
            status['error']=dict(split=split,code=p.returncode,log=str(log));save()
            raise SystemExit(p.returncode)
    status['splits'][split]=json.loads(Path(str(target)+'.json').read_text());save()
    print('DONE',split,status['splits'][split]['decisions'],flush=True)
status['phase']='data-ready';status['finished_data']=time.time();save()
