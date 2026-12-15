"""Validate and summarize frozen evaluation traces with one row per episode.
Use --check to validate available shards without creating analysis results.
"""
from pathlib import Path
import numpy as np
import csv, json, sys, hashlib, argparse
from collections import defaultdict
from run import OUT, RAW, START, COND, METHODS, IDS, plan, dest, inventory, sha, DT
from functools import lru_cache

@lru_cache(maxsize=16000)
def delivered(c,eid):
    # Independent mask check. No engine needed when summarizing archived traces.
    times=np.arange(75)
    if c=='clean': return np.ones(75,bool)
    if c.startswith('early'):
        return (times<3)|(times>=3+int(c[5:]))
    u=np.random.default_rng([eid,0]).random(74)
    if c.startswith('indep'): return np.r_[True,u>=int(c[5:])/100.]
    out=[True]
    length=int(c.split('_L')[1])
    for x in u:
        out.append(x>=1/(3*length) if out[-1] else x<1/length)
    return np.array(out)

def save(rows,name):
    with (OUT/name).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def boot(d, seed=1701, B=10000):
    # Same column draw for all policies, all selected rows and both conditions.
    assert d.shape[0]==3
    rng=np.random.default_rng(seed)
    n=d.shape[1]
    fixed=[]; crossed=[]
    av=d.mean(axis=0)
    for i in range(0,B,100):
        j=rng.integers(n,size=(100,n))
        ks=rng.integers(3,size=(100,3,1))
        fixed.extend(av[j].mean(axis=1))
        crossed.extend(d[ks,j[:,None,:]].mean(axis=(1,2)))
    return np.round(100*np.quantile(fixed,[.025,.975]),4).tolist()+np.round(100*np.quantile(crossed,[.025,.975]),4).tolist()

def evaluate(check=False):
    expected_hashes=None
    if '--archived' in sys.argv:
        expected_hashes=json.loads((OUT/'shards.json').read_text())
        manifest=json.loads((OUT/'manifest.json').read_text())
        assert manifest['run']==sha(OUT/'run.py') and manifest['protocol']==sha(OUT/'Protocol.md')
    else:
        assert json.loads((OUT/'manifest.json').read_text())==inventory()
    assert sum(x[1] for x in json.loads((OUT/'audit.json').read_text()))==144
    import pandas as pd
    results=[]; steps=defaultdict(list); hashes={}
    for seed,block in plan():
        f=dest(seed,block)
        if check and not f.exists(): continue
        hashes[f.name]=sha(f)
        if expected_hashes is not None: assert hashes[f.name]==expected_hashes[f.name]
        with np.load(f,allow_pickle=False) as data:
            arr=data['trace']; ix=data['index']
        assert arr.dtype==DT and len(arr)==ix[:,5].sum()
        assert len(ix)==(600 if block<200 else 100)
        assert np.all(np.isfinite(arr['q'])) and np.all(np.isfinite(arr['oracle_q']))
        assert np.all(arr['action']==arr['q'].argmax(1))
        off=0
        series='Kaggle' if seed<3 else 'Laptop'
        for eid,mi,ci,h,to,n in ix.tolist():
            assert START+block<=eid<START+block+25 and 1<=n<=75
            assert ci<(len(COND) if block<200 else 2) and mi in [0,1]
            m=METHODS[mi]; c=COND[ci]
            t=arr[off:off+n]; off+=n
            dl=t['deliv'].astype(bool); det=t['detect'].astype(bool)
            assert not (det&~dl).any() and dl[0]
            assert np.array_equal(dl,delivered(c,eid)[:n])
            a=t['action']; q=t['q']; full=t['oracle_q']
            r=t['reward'].astype(float)
            assert h==int((r>.5).any()) and not (h and to)
            if ci==0:
                baseid=(eid,mi)
                ref=a
                refhit=h
                assert np.array_equal(q,full)
            assert baseid==(eid,mi)
            shared=min(len(ref),n)
            changed=np.flatnonzero(a[:shared]!=ref[:shared])
            disagree=a!=full.argmax(1)
            divergence=np.flatnonzero(disagree)
            if len(changed):
                assert len(divergence)>0 and divergence[0]==changed[0]
            else:
                assert n==len(ref) and h==refhit and not disagree.any()
            qmax=q.max(1).astype(float); fmax=full.max(1).astype(float)
            gap=qmax-np.partition(q,2,axis=1)[:,2]
            fgap=fmax-np.partition(full,2,axis=1)[:,2]
            residual=np.abs(r+.99*np.r_[qmax[1:],0]-qmax)
            # Keep the action, reward and realized trajectory fixed, restore only
            # observations, and evaluate the value of the *same* chosen action.
            ref_residual=np.abs(r+.99*np.r_[fmax[1:],0]-full[np.arange(n),a])
            if ci==0: np.testing.assert_array_equal(residual,ref_residual)
            td_mass=(residual+1e-6)**.6
            next_dl=np.r_[dl[1:],True]
            phase=np.where(dl,np.where(next_dl,0,1),np.where(next_dl,3,2))
            phase[-1]=4 if dl[-1] else 5
            next_det=np.r_[det[1:],False]
            tagged=np.isin(phase,[1,2,3,5])
            # With known episode boundaries, identify the last tagged
            # transition of each within-episode run without joining episodes.
            last=tagged & ~np.r_[tagged[1:],False]
            assert np.isin(phase[last],[3,5]).all()
            # Each index corresponds to exactly one actual environment transition.
            mat=np.column_stack([phase,dl,det,next_det,r,residual,td_mass,qmax,fmax,gap,fgap,
                                 disagree,np.abs(qmax-fmax),t['age'],np.arange(n),ref_residual,last])
            steps[(series,seed,m,c)].append(mat)
            results.append([series,seed,m,c,eid,h,refhit,to,n,r.sum(),float((~dl).mean()),int((~dl).sum()),
                            int(bool(len(changed))),int(changed[0]) if len(changed) else -1,
                            float(disagree.mean()),int(disagree.sum()),int((disagree&~dl).sum()),
                            qmax.mean(),fmax.mean(),gap.mean(),fgap.mean(),float(np.abs(qmax-fmax).mean()),
                            residual.mean(),int((phase==3).sum())])
    ep=pd.DataFrame(results,columns='series seed method condition id hit clean_hit timeout length total_return missing_fraction missing_steps any_change first_divergence shadow_change_rate shadow_changes missing_changes max_q full_max_q margin full_margin abs_q_shift abs_td recoveries'.split())
    assert not ep.duplicated(['seed','method','condition','id']).any()
    print('Validated',len(hashes),'shards,',len(ep),'episodes,',ep.length.sum(),'steps',flush=True)
    if check: return
    assert len(ep)==48000 and len(hashes)==240
    assert all(len(group)==(1000 if c in COND[:2] else 200) for (_,_,c),group in ep.groupby(['seed','method','condition']))
    ep.to_csv(OUT/'episodes.csv.gz',index=False,float_format='%.8g',compression={'method':'gzip','mtime':0})
    (OUT/'shards.json').write_text(json.dumps(hashes,indent=2))
    phase_rows=[]; margins=[]
    for (series,seed,m,c),parts in sorted(steps.items()):
        z=np.concatenate(parts)
        phase,dl,det,nd,r,td,mass,q,fq,g,fg,dis,shift,age,index,ref_td,last=z.T
        clean=(phase==0)
        base=dict(series=series,seed=seed,method=m,condition=c)
        for group,mask in [('delivered',dl==1),('missing',dl==0),('first_missing',(dl==0)&(np.roll(dl,1)==1)),
                          ('age1_2',(dl==0)&(age>=1)&(age<=2)),('age3_4',(dl==0)&(age>=3)&(age<=4)),
                          ('age5_8',(dl==0)&(age>=5)&(age<=8)),('age9plus',(dl==0)&(age>=9))]:
            if not mask.any(): continue
            margins.append(dict(**base,group=group,steps=int(mask.sum()),max_q=q[mask].mean(),
                 full_max_q=fq[mask].mean(),abs_q_shift=shift[mask].mean(),margin=g[mask].mean(),
                 full_margin=fg[mask].mean(),margin_change=(g-fg)[mask].mean(),
                 disagree_pct=100*dis[mask].mean()))
        phases=[('available',phase==0),('onset',phase==1),('ongoing',phase==2),('recovery',phase==3),
                ('terminal_available',phase==4),('terminal_missing',phase==5),
                ('last',last==1),('last_recovery',(last==1)&(phase==3)),
                ('last_recovery_detected',(last==1)&(phase==3)&(nd==1)),
                ('last_recovery_undetected',(last==1)&(phase==3)&(nd==0)),
                ('recovery_detected',(phase==3)&(nd==1)),('recovery_undetected',(phase==3)&(nd==0)),
                ('tagged',np.isin(phase,[1,2,3,5]))]
        for group,mask in phases:
            for scope,sel in [('all',np.ones(len(z),bool)),('nonterminal_no_positive',(phase<4)&(r<=0))]:
                use=sel&mask
                if not use.any(): continue
                count=int(use.sum())
                prob=mass[use].sum()/mass[sel].sum()
                frac=count/sel.sum()
                phase_rows.append(dict(**base,scope=scope,phase=group,count=count,steps=int(sel.sum()),
                    mean_abs_td=td[use].mean(),median_abs_td=np.median(td[use]),
                    full_input_same_action_abs_td=ref_td[use].mean(),
                    delta_abs_td=(td-ref_td)[use].mean(),
                    p90_abs_td=np.quantile(td[use],.9),mean_mass=mass[use].mean(),
                    occurrence_pct=100*frac,fresh_draw_pct=100*prob,excess_pp=100*(prob-frac),
                    ratio=prob/frac,positive_rewards=int((r[use]>.5).sum())))
    save(phase_rows,'td_by_seed.csv'); save(margins,'values_by_seed.csv')
    for records,keys,name in [(phase_rows,['series','method','condition','scope','phase'],'td.csv'),
                              (margins,['series','method','condition','group'],'values.csv')]:
        ff=pd.DataFrame(records)
        totals=['count','steps','positive_rewards'] if name=='td.csv' else ['steps']
        g=ff.groupby(keys)
        means=g.mean(numeric_only=True).drop(columns=['seed'])
        means[totals]=g[totals].sum()
        means['n_seeds']=g.size()
        means.reset_index().to_csv(OUT/name,index=False,float_format='%.9g')
    # Compute sweep values against the same first 200 clean outcomes.
    summary=[]; contrasts=[]
    for s,segment in ep.groupby('series'):
        for panel,conditions,limit in [('extension',COND[:2],1000),('sweep',COND,200)]:
            center=segment[(segment.id<START+limit)&segment.condition.isin(conditions)]
            for c in conditions:
                v=center[center.condition==c]
                for (m,seed),df in v.groupby(['method','seed']):
                    assert len(df)==limit
                    summary.append(dict(series=s,panel=panel,method=m,seed=seed,condition=c,n=limit,
                        hits=df.hit.sum(),hit_pct=100*df.hit.mean(),baseline_pct=100*df.clean_hit.mean(),
                        drop_pp=100*(df.clean_hit-df.hit).mean(),mean_return=df.total_return.mean(),
                        timeout_pct=100*df.timeout.mean(),mean_steps=df.length.mean(),
                        lost=int((df.clean_hit>df.hit).sum()),gained=int((df.hit>df.clean_hit).sum()),
                        changed_outcome_pct=100*(df.clean_hit!=df.hit).mean(),
                        mean_missing_pct=100*df.missing_fraction.mean(),exposed_pct=100*(df.missing_steps>0).mean(),
                        action_change_pct=100*df.any_change.mean(),shadow_step_pct=100*df.shadow_changes.sum()/df.length.sum(),
                        mean_q=df.max_q.mean(),mean_margin=df.margin.mean(),abs_q_shift=df.abs_q_shift.mean()))
                def mat(name,m):
                    a=v[v.method==m].pivot(index='seed',columns='id',values=name)
                    assert np.array_equal(a.columns,np.arange(START,START+limit))
                    return a.to_numpy(float)
                d=mat('hit','grouped')-mat('hit','per')
                d0=mat('clean_hit','grouped')-mat('clean_hit','per')
                for metric,y in [('gap',d),('relative_robustness',d-d0)]:
                    a,b,u,w=boot(y)
                    contrasts.append(dict(series=s,panel=panel,condition=c,metric=metric,ids=limit,
                        point_pp=100*y.mean(),fixed_lo=a,fixed_hi=b,cross_lo=u,cross_hi=w,
                        seed_diffs_pp='/'.join(f'{num*100:+.2f}' for num in y.mean(1))))
    save(contrasts,'contrasts.csv'); save(summary,'performance_by_seed.csv')
    g=pd.DataFrame(summary).groupby(['series','panel','condition','method'])
    overall=g.mean(numeric_only=True).drop(columns=['seed'])
    fields=['hits','n','lost','gained']
    overall[fields]=g[fields].sum()
    overall.reset_index().to_csv(OUT/'performance.csv',index=False,float_format='%.9g')
    print(pd.DataFrame(contrasts).query("panel=='extension' or condition=='early8'").round(3).to_string(index=False))
if __name__=='__main__':
    evaluate('--check' in sys.argv)
