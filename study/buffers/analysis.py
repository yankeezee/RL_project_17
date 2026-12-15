"""Post-hoc analyses of archived data. No model or engine required.
python analysis.py [path-to-defense-results]
Requires numpy, pandas and matplotlib. All outputs live beside this file.
"""
from pathlib import Path
import gzip, hashlib, io, json, sys
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv)>1 else OUT.parent / 'RL_defense_results_20261202'
L = ROOT/'validation/study_l4_20261202'
K = ROOT/'results/final'
L4, L8 = 'burst25_L4', 'burst25_L8'
rows, checks, sweep, flips, paired, windows = [], [], [], [], [], []

def read_snapshot(path):
    meta = json.loads((path.parent/'frozen.metadata.json').read_text(encoding='utf-8'))
    raw = gzip.decompress(path.read_bytes())
    assert hashlib.sha256(raw).hexdigest()==meta['sha256']
    assert meta['alpha']==.6 and meta['synthetic'] is False
    df = pd.read_csv(io.BytesIO(raw)).sort_values('transition_id')
    assert np.array_equal(df.transition_id, np.arange(250000,300000))
    assert np.array_equal(df.td_abs.isna(), df.replay_count.eq(0))
    return df, meta['metadata']['collector_method'], meta['metadata']['training_seed']

def split(t):
    # A tag run can span episodes. Do not join the two snapshot edges.
    starts = np.flatnonzero(t & ~np.r_[False,t[:-1]])
    ends = np.flatnonzero(t & ~np.r_[t[1:],False])
    good = (starts>0) & (ends<len(t)-1)
    phases = np.where(t,'interior','untagged').astype('<U12')
    for a,b in zip(starts[~good],ends[~good]):
        phases[a:b+1]='censored'
    assert np.all(ends[good]>starts[good])
    phases[starts[good]]='first'
    phases[ends[good]]='last'
    return phases, starts[good], ends[good]

for path in sorted((L/'frozen').glob('ddqn_*_burst25_L4_seed*/frozen.csv.gz')):
    df, collector, seed = read_snapshot(path)
    label = dict(collector=collector,seed=seed)
    t = df.tag.to_numpy(bool)
    n = len(t)
    phase, first, last = split(t)
    priority = df.raw_priority.to_numpy()
    counts = df.replay_count.to_numpy()
    assert np.all(priority>0)
    q = t.mean()
    per = priority**.6
    per /= per.sum()
    p = per[t].sum()
    grouped = per*np.where(t, q/p, (1-q)/(1-p))
    assert np.isclose(grouped.sum(),1) and np.isclose(grouped[t].sum(),q)
    probs = {'PER':per, 'Grouped':grouped, 'Mixture':.5*per+.5/n, 'Uniform':np.ones(n)/n}
    assert np.isclose(.5*np.abs(per-grouped).sum(),abs(p-q))
    # Uniformly random replay within age strata as the per-record count reference.
    # Reference pool = untagged records in the same 1000 consecutive insertions.
    bins = np.arange(n)//1000
    ref = np.bincount(bins[~t],weights=counts[~t])/np.bincount(bins[~t])
    for name in ['untagged','first','interior','last','censored','tagged']:
        ix = t if name=='tagged' else phase==name
        for algo,v in probs.items():
            rows.append(dict(**label,phase=name,rule=algo,n=ix.sum(),buffer_pct=100*ix.mean(),
                 draw_pct=100*v[ix].sum(),excess_pp=100*(v[ix].sum()-ix.mean()),
                 ratio=v[ix].sum()/ix.mean() if ix.any() else np.nan,
                 mean_replays=counts[ix].mean() if ix.any() else np.nan,
                 age_matched_ratio=counts[ix].sum()/ref[bins[ix]].sum() if ix.any() else np.nan))
    for alpha in [0,.2,.4,.6,.8,1.]:
        mass = priority**alpha
        for subset,sel in [('all',np.ones(n,bool)),('refreshed',counts>0),('older_half',np.arange(n)<25000)]:
            v = mass[sel]/mass[sel].sum()
            g = t[sel]
            e = phase[sel]=='last'
            sweep.append(dict(**label,alpha=alpha,subset=subset,all_tagged_pp=100*(v[g].sum()-g.mean()),
                          last_pp=100*(v[e].sum()-e.mean()),other_tagged_pp=100*(v[g&~e].sum()-(g&~e).mean())))
    # Placebo: shift the indicator of last tags within 5k insertion blocks.
    # Every circular offset is used, including zero. Descriptive only.
    v = per.reshape(-1,5000)
    b = (phase=='last').reshape(-1,5000)
    offsets = np.fft.irfft(np.fft.rfft(v)*np.conj(np.fft.rfft(b)),n=5000).sum(axis=0)
    assert np.isclose(offsets[0],per[last].sum())
    placebo = 100*(offsets[1:]-b.mean())
    diff = counts[last]-counts[first]
    checks.append(dict(**label,complete_runs=len(first),n_censored=(phase=='censored').sum(),
        last_minus_first_replays=diff.mean(),last_more_pct=100*(diff>0).mean(),equal_pct=100*(diff==0).mean(),
        last_less_pct=100*(diff<0).mean(),last_pp=100*(offsets[0]-b.mean()),
        shifted_p025=np.quantile(placebo,.025),shifted_p975=np.quantile(placebo,.975),
        per_to_grouped_tv_pct=50*np.abs(per-grouped).sum(),
        per_to_mixture_tv_pct=50*np.abs(per-probs['Mixture']).sum(),
        per_support=1/(per**2).sum(),grouped_support=1/(grouped**2).sum(),
        mixture_support=1/(probs['Mixture']**2).sum()))
    for low,high in [(2,2),(3,4),(5,8),(9,50000)]:
        use = (last-first+1>=low)&(last-first+1<=high)
        windows.append(dict(**label,length=f'{low}-{high}' if high<50000 else '9+',n=use.sum(),
                     mean_first=counts[first[use]].mean(),mean_last=counts[last[use]].mean(),
                     delta_replays=diff[use].mean(),priority_mass_ratio=per[last[use]].sum()/per[first[use]].sum()))

assert len(checks)==12
for series,path in [('Kaggle',K/'heldout/eval_heldout.csv'), ('Laptop',L/'heldout_all_conditions.csv')]:
    df = pd.read_csv(path)
    key = ['train_seed','eval_seed']
    assert not df.duplicated(key+['train_regime','condition','method']).any()
    for (train,method,seed),part in df[df.method!='random'].groupby(['train_regime','method','train_seed']):
        hits = part.pivot(index='eval_seed',columns='condition',values='hit').sort_index()
        assert np.array_equal(hits.index,np.arange(9000000,9000100)) and hits.notna().all().all()
        for test in ['indep25',L4,L8]:
            y = hits[test]-hits.clean
            lost, gained = (y<0).sum(), (y>0).sum()
            flips.append(dict(series=series,train=train,method=method,seed=seed,test=test,n=len(y),
                  clean_hits=hits.clean.sum(),test_hits=hits[test].sum(),lost=lost,gained=gained,
                  changed_pct=100*y.abs().mean(),net_pp=100*y.mean()))
    l4 = df[df.train_regime==L4].pivot(index=key,columns=['method','condition'],values='hit')
    for test in ['indep25',L4,L8]:
        for seed,part in l4.groupby(level=0):
            g,p = part['grouped'],part['per']
            both = (g.clean==1)&(p.clean==1)
            paired.append(dict(series=series,seed=seed,test=test,clean_both_won=both.sum(),
              grouped_retained=g.loc[both,test].sum(),per_retained=p.loc[both,test].sum(),
              gap_clean_pp=100*(g.clean-p.clean).mean(),gap_test_pp=100*(g[test]-p[test]).mean(),
              interaction_pp=100*((g[test]-p[test])-(g.clean-p.clean)).mean()))

def write(data, name):
    frame = pd.DataFrame(data)
    frame.to_csv(OUT/(name+'.csv'), index=False, float_format='%.8f')
    return frame

ph = write(rows,'phase_by_seed')
ck = write(checks,'checks_by_seed')
sw = write(sweep,'alpha_by_seed')
fl = write(flips,'paired_outcomes')
ct = write(paired,'robustness_by_seed')
wl = write(windows,'run_length_by_seed')
def show(df,by,cols):
    print(df.groupby(by)[cols].mean().round(4).to_string())
print('Three PER-collected buffers. Means over seeds')
show(ph[(ph.collector=='per') & ph.rule.isin(['Grouped','PER'])],['rule','phase'],
     ['n','buffer_pct','draw_pct','excess_pp','ratio','mean_replays','age_matched_ratio'])
show(ph[(ph.phase=='last')& (ph.rule=='PER')],['collector'],['excess_pp','ratio','age_matched_ratio'])
print(ck.round(3).to_string(index=False))
show(sw[(sw.collector=='per')],['subset','alpha'],['all_tagged_pp','last_pp','other_tagged_pp'])
show(wl[wl.collector=='per'],['length'],['n','delta_replays','priority_mass_ratio'])
show(fl[fl.train==L4],['series','method','test'],['changed_pct','net_pp'])
print(ct.groupby(['series','test'])[['clean_both_won','grouped_retained','per_retained']].sum())

# Measure what changes when switching samplers. A matched-distance mixture
# is a diagnostic on these snapshots only, not a trained policy.
comparisons = []
for path in sorted((L/'frozen').glob('ddqn_*_burst25_L4_seed*/frozen.csv.gz')):
    df, collector, seed = read_snapshot(path)
    t = df.tag.to_numpy(bool)
    per = df.raw_priority.to_numpy()**.6
    per /= per.sum()
    p, q = per[t].sum(), t.mean()
    grouped = per*np.where(t, q/p, (1-q)/(1-p))
    tv = lambda v: np.abs(v-per).sum()/2
    uniform = np.full(len(t),1/len(t))
    fraction = tv(grouped)/tv(uniform)
    assert 0<=fraction<=1
    for name,v,frac in [('PER',per,np.nan),('Grouped',grouped,np.nan),
                        ('Mixture',.5*per+.5*uniform,.5),
                        ('Matched Mixture',(1-fraction)*per+fraction*uniform,fraction)]:
        kl = np.sum(v*np.log(v/per))
        x = v[t].sum()
        binary_kl = x*np.log(x/p)+(1-x)*np.log((1-x)/(1-p))
        assert kl+1e-12 >= binary_kl
        if name=='Grouped':
            assert np.isclose(kl,binary_kl)
        if name=='Matched Mixture':
            assert np.isclose(tv(v),tv(grouped))
        comparisons.append(dict(collector=collector,seed=seed,rule=name,uniform_fraction=frac,
              tv_pct=100*tv(v),excess_pp=100*(x-q),kl_nats=kl,within_kl_nats=kl-binary_kl,
              support=1/np.sum(v*v)))
cm = write(comparisons,'matched_mixture')
show(cm[cm.collector=='per'],['rule'],['uniform_fraction','tv_pct','excess_pp','kl_nats','within_kl_nats','support'])

# Both series archive effective probability support in each snapshot's summary.
eff = []
for series, folder in [('Kaggle',K/'runs'),('Laptop',L/'frozen')]:
    for f in sorted(folder.glob('ddqn_*_burst25_L4_seed*/summary.json')):
        meta = json.loads(f.read_text(encoding='utf-8'))
        assert meta['synthetic'] is False
        methods = meta['methods']
        e = {m:methods[m]['effective_probability_support'] for m in ['uniform','per','grouped','mixture']}
        assert np.isclose(e['uniform'],50000)
        eff.append(dict(series=series,collector=f.parent.name.split('_')[1],run=f.parent.name,**e,
                 grouped_change_pct=100*(e['grouped']/e['per']-1),
                 mixture_change_pct=100*(e['mixture']/e['per']-1)))
assert len(eff)==24
ef = write(eff,'effective_support')
show(ef,['series','collector'],['per','grouped','mixture','grouped_change_pct','mixture_change_pct'])
print('Across all 24',ef[['grouped_change_pct','mixture_change_pct']].agg(['min','max']))
