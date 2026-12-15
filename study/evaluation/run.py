"""Evaluate the original frozen policies with the real ViZDoom engine.
python -B run.py --workers 6.  See Protocol.md. Each finished shard is atomic.
"""
from pathlib import Path
import os,sys,time,json,csv,hashlib,contextlib,itertools,argparse
for var in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[var]='1'
import numpy as np
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing.util import Finalize

OUT=Path(__file__).resolve().parent
BASE=OUT.parent
REPO=Path(os.environ.get('RL_REPO',BASE/'RL_defense_results_20261202')).resolve()
VENDOR=Path(os.environ.get('RL_VENDOR',BASE/'demo/vendor')).resolve()
sys.path.insert(0,str(REPO))
K=REPO/'results/final'
L=REPO/'validation/study_l4_20261202'
RAW=OUT/'data'
START=9100000
METHODS=['per','grouped']
COND=['clean','burst25_L8','burst25_L4','indep10','indep25','indep40','indep50','early2','early4','early8','early12','early16']
IDS=range(6)
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def checkpoint(seed,m):
    return (K/'checkpoints' if seed<3 else L/'policies')/f'ddqn_{m}_burst25_L4_seed{seed}.pt'
def source(seed):
    return K/'heldout/eval_heldout.csv' if seed<3 else L/'heldout_all_conditions.csv'
def plan():
    for start in range(0,1000,25):
        for seed in IDS:
            yield seed,start
def dest(seed,start):
    return RAW/f's{seed}_{start:04d}.npz'
def inventory():
    models={}
    sources={}
    for seed in IDS:
        f=source(seed)
        md=json.loads(Path(str(f)+'.manifest.json').read_text(encoding='utf-8'))
        assert md['status']=='complete' and sha(f)==md['csv_sha256']
        sources[f.name]=sha(f)
        for key in ['env/doom_env.py','env/outage.py','networks.py']:
            digest=hashlib.sha256((REPO/key).read_text(encoding='utf-8').encode()).hexdigest()
            assert digest==md['provenance']['code_sha256'][key]
            sources[key]=digest
        for m in METHODS:
            info=md['policies'][json.dumps([m,'burst25_L4',seed],separators=(',',':'))]
            path=checkpoint(seed,m)
            assert sha(path)==info['checkpoint_sha256'] and info['verified_training_manifest']
            models[path.name]=sha(path)
    return dict(models=models,sources=sources,protocol=sha(OUT/'Protocol.md'),run=sha(OUT/'run.py'),
                ids=[START,START+999],conditions=COND,methods=METHODS)
def init():
    global torch,engine,models,stack,version
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from tools.vizdoom_runtime import engine_runtime
    stack=contextlib.ExitStack()
    Finalize(None,stack.close,exitpriority=1)
    if os.name=='nt':
        import ctypes
        timer=ctypes.WinDLL('winmm')
        if timer.timeBeginPeriod(1)==0: stack.callback(timer.timeEndPeriod,1)
    viz=stack.enter_context(engine_runtime(VENDOR if VENDOR.is_dir() else None))
    version=[str(viz.__version__),str(torch.__version__),str(np.__version__)]
    assert version[0]=='1.3.3'
    for seed in (0,3):
        md=json.loads(Path(str(source(seed))+'.manifest.json').read_text())
        for name,value in md['provenance']['assets_sha256'].items():
            f=Path(viz.scenarios_path)/name if name.startswith('predict') else Path(viz.__file__).parent/name
            if name.endswith('.cfg'):
                data=f.read_bytes().replace(b'\r\n',b'\n')
                assert value in [hashlib.sha256(z).hexdigest() for z in [data,data.replace(b'\n',b'\r\n')]]
            else:
                assert value==sha(f)
    from env.doom_env import PredictPositionEnv
    engine=PredictPositionEnv()
    stack.callback(engine.close)
    from networks import mlp
    models={}
    for seed in IDS:
        for m in METHODS:
            net=mlp(49,4).cpu()
            net.load_state_dict(torch.load(checkpoint(seed,m),map_location='cpu',weights_only=True))
            models[seed,m]=net.eval()
    stack.enter_context(torch.inference_mode())

def delivered(cond,eid):
    from env.outage import IndependentOutage,make_outage
    if cond.startswith('early'):
        duration=int(cond[5:])
        return [not (3<=i<3+duration) for i in range(75)]
    if cond=='clean': return [True]*75
    c=IndependentOutage(int(cond[5:])/100) if cond.startswith('indep') else make_outage(cond)
    return [c.reset(np.random.default_rng([eid,0]))]+[c.step() for _ in range(74)]

# Store full Q vectors, rewards, delivery, detection and argmax for every decision.
DT=np.dtype([('action','u1'),('deliv','u1'),('detect','u1'),('age','u1'),
             ('reward','f4'),('q','f4',4),('oracle_q','f4',4)])
def episode(seed,m,cond,eid):
    net=models[seed,m]
    mask=delivered(cond,eid)
    # Always ask the native wrapper for the clean history on the visited path.
    # Mask the policy's copy, forward-filling only delivered detections.
    clean=engine.reset(eid)
    obs=clean.copy()
    trace=np.empty(75,dtype=DT)
    age=0
    rew=0.
    for t in range(75):
        if t:
            obs[:36]=obs[12:48].copy()
            obs[36:]=clean[36:]
            if not mask[t] or not clean[43]:
                obs[42]=mask[t]
                obs[43]=0
                obs[44:46]=obs[32:34]
                obs[47]=obs[35]
                if obs[47]: age+=1
                obs[46]=min(age,20)/20
            else:
                age=0
        q=net(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
        a=int(q.argmax())
        cq=q if np.array_equal(obs,clean) else net(torch.from_numpy(clean).unsqueeze(0))[0].numpy()
        clean,r,done,info=engine.step(a)
        trace[t]=(a,mask[t],obs[43],age,r,q,cq)
        rew+=r
        if done:
            return trace[:t+1],int(info['hit']),int(info['timeout']),rew
    raise RuntimeError('episode exceeded 75 decisions')

def audit(seed):
    expected={}
    with source(seed).open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            if row['method'] in METHODS and row['train_regime']=='burst25_L4' and int(row['train_seed'])==seed:
                expected[row['method'],row['condition'],int(row['eval_seed'])]=row
    n=0
    for m,c,eid in itertools.product(METHODS,['clean','burst25_L4','burst25_L8','indep25'],range(9000000,9000003)):
        tr,h,to,r=episode(seed,m,c,eid)
        ref=expected[m,c,eid]
        real=(h,to,len(tr),round(r,6),round(1-tr['deliv'].mean(),6),int((tr['action']==3).sum()))
        want=(int(ref['hit']),int(ref['outcome']=='timeout'),int(ref['length']),float(ref['return']),
              float(ref['missing_fraction']),int(ref['fire_actions']))
        assert real==want,(seed,m,c,eid,real,want)
        n+=1
    return seed,n,version

def simulate(job):
    seed,start=job
    path=dest(seed,start)
    records=[]; arrays=[]
    for eid in range(START+start,START+start+25):
        for mi,m in enumerate(METHODS):
            for ci,cond in enumerate(COND if start<200 else COND[:2]):
                tr,hit,to,r=episode(seed,m,cond,eid)
                records.append((eid,mi,ci,hit,to,len(tr)))
                arrays.append(tr)
    with path.with_suffix('.partial').open('wb') as f:
        np.savez_compressed(f,index=np.array(records,dtype='i4'),trace=np.concatenate(arrays))
    path.with_suffix('.partial').replace(path)
    return path.name,len(records)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--audit-only',action='store_true')
    args=parser.parse_args()
    RAW.mkdir(exist_ok=True)
    spec=inventory()
    manifest=OUT/'manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())==spec,'Different inputs. Use a fresh directory.'
    else:manifest.write_text(json.dumps(spec,indent=2))
    t=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init) as pool:
        reports=list(pool.map(audit,IDS))
        assert sum(x[1] for x in reports)==144
        print('Audit passed',reports,'seconds',time.monotonic()-t,flush=True)
        (OUT/'audit.json').write_text(json.dumps(reports,indent=2))
        if args.audit_only:return
        jobs=[job for job in plan() if not dest(*job).exists()]
        jobs.sort(key=lambda job:(job[1]%200,job[1],job[0]))
        fs=[pool.submit(simulate,job) for job in jobs]
        total=0
        for i,future in enumerate(as_completed(fs),1):
            name,n=future.result()
            total+=n
            print(f'{i}/{len(fs)} {name} +{n} new {total} elapsed {time.monotonic()-t:.1f}',flush=True)
    assert all(dest(*job).exists() for job in plan())
if __name__=='__main__': main()
