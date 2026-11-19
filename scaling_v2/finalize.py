"""Wait for this comparison, then run paired latency and write final report."""
import json,subprocess,sys,time
from pathlib import Path

def main():
    deadline=time.monotonic()+240
    while True:
        status=json.loads(Path('runs/scaling-v2-status.json').read_text())
        if status.get('error'):raise RuntimeError(status['error'])
        if 'finished_at' in status:break
        if time.monotonic()>deadline:raise TimeoutError('Training still running; rerun finalize after completion')
        time.sleep(1)
    for size in ['tiny','medium','large']:
        subprocess.run([sys.executable,'scaling_v2/benchmark_fixed.py','--size',size],check=True)
    subprocess.run([sys.executable,'scaling_v2/summarize.py'],check=True)
if __name__=='__main__':main()
