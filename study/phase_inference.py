"""Recompute the recovery contrast and its paired scenario bootstrap.
Requires numpy and pandas. Input is the follow-up archive or the saved per-ID sums.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np, pandas as pd, json, hashlib, sys
here=Path(__file__).resolve().parent
data=here/'data'
data.mkdir(exist_ok=True)
path=data/'phase_sums.csv.gz'
def extract(folder):
    expected=json.loads((folder/'shards.json').read_text())
    rows=[]
    for name,digest in sorted(expected.items()):
        f=folder/'data'/name
        assert hashlib.sha256(f.read_bytes()).hexdigest()==digest
        seed=int(name[1])
        with np.load(f,allow_pickle=False) as z:
            ix=z['index']; t=z['trace']
        start=0
        for eid,mi,ci,h,to,n in ix.tolist():
            a=t[start:start+n]; start+=n
            if ci not in (1,2,9): continue
            ch={1:'burst25_L8',2:'burst25_L4',9:'early8'}[ci]
            r=a['reward'][:-1].astype(float)
            q=a['q'].astype(float); full=a['oracle_q'].astype(float)
            actual=np.abs(r+.99*q[1:].max(1)-q[:-1].max(1))
            same=np.abs(r+.99*full[1:].max(1)-full[np.arange(n-1),a['action'][:-1]])
            available=a['deliv'].astype(bool)
            eligible=(~available[:-1])&(r<=0)
            v=[ch,seed,['per','grouped'][mi],eid]
            for mask in [eligible&available[1:],eligible&~available[1:]]:
                v.extend([mask.sum(),actual[mask].sum(),same[mask].sum()])
            rows.append(v)
        assert start==len(t)
    frame=pd.DataFrame(rows,columns='channel seed method id nr sr fr no so fo'.split())
    assert len(frame)==16800
    frame.to_csv(path,index=False,compression={'method':'gzip','mtime':0})

if len(sys.argv)>1:extract(Path(sys.argv[1]))
sums=pd.read_csv(path)
out=[]
for (chan,meth,series),g in sums.groupby(['channel','method',sums.seed.ge(3)]):
    z=g.sort_values(['seed','id'])
    assert not z.duplicated(['seed','id']).any()
    assert z.id.nunique()==len(z)//3
    x=z[['nr','sr','fr','no','so','fo']].to_numpy().reshape(3,-1,6)
    n=x.shape[1]
    def calc(y):
        d=y[:,:,1]/y[:,:,0]-y[:,:,4]/y[:,:,3]
        f=y[:,:,2]/y[:,:,0]-y[:,:,5]/y[:,:,3]
        return np.stack([d,f,d-f],axis=-1).mean(axis=1)
    estimate=calc(x.sum(1)[None])[0]
    rng=np.random.default_rng(20261215)
    sim=[]
    for _ in range(100):
        weights=rng.multinomial(n,np.full(n,1/n),size=100)
        sim.append(calc((weights@x.transpose(1,0,2).reshape(n,-1)).reshape(100,3,6)))
    sim=np.concatenate(sim)
    assert np.isfinite(sim).all()
    lo,hi=np.quantile(sim,[.025,.975],axis=0)
    for k,item in enumerate(['observed','restored','difference']):
        out.append(['Laptop' if series else 'Kaggle',meth,chan,item,n,estimate[k],lo[k],hi[k]])
frame=pd.DataFrame(out,columns='series method condition metric ids gap lower upper'.split())
frame.to_csv(data/'phase_bootstrap.csv',index=False)
print(frame.round(5).to_string(index=False))
