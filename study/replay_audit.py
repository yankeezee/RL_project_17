"""Post-hoc audit of the published defense-results branch (8a5eaa5).
Usage: python replay_audit.py [path-to-defense-results]. Needs numpy and pandas.
Reads CSV only. No training, changes to inputs or selection of checkpoints.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "RL_defense_results_20261202"
k = root / "results/final"
l = root / "validation/study_l4_20261202"
L4, L8 = "burst25_L4", "burst25_L8"
ids = np.arange(9000000, 9000100)
# As in env/doom_env.py and env/outage.py. The reset frame is observed.
u = np.array([np.random.default_rng([int(i), 0]).random(74) for i in ids])
mask = np.zeros((100, 75), dtype=bool)
for j in range(1, 75):
    mask[:, j] = np.where(mask[:, j-1], u[:, j-1] >= 1/8, u[:, j-1] < 1/24)
cum = mask.cumsum(axis=1)

def ci(delta, crossed):
    """Same paired difference for both methods. Fixed shared ID draw if crossed."""
    rng = np.random.default_rng(0)
    out = []
    for _ in range(10):
        rows = rng.integers(3, size=(1000, 3, 1))
        cols = rng.integers(100, size=(1000, 1 if crossed else 3, 100))
        out.extend(delta[rows, cols].mean(axis=(1, 2)))
    return np.round(100*np.quantile(out, [.025, .975]), 2)

def run(label, path, logs, expected):
    df = pd.read_csv(path)
    key = ["train_seed", "eval_seed"]
    assert len(df) == expected and not df.duplicated(key + ["method","train_regime","condition"]).any()
    print("\n", label, len(df), "unique rows")
    print("L8 hits by training regime and method")
    print(df[df.condition == L8].groupby(["train_regime","method"]).hit.sum())
    x = df[(df.train_regime == L4) & df.method.isin(["per","grouped"])]
    y = x.pivot(index=key, columns=["method", "condition"], values="hit").sort_index()
    assert y.shape == (300, 8) and y.notna().all().all()
    assert np.array_equal(y.index.get_level_values("eval_seed"), np.tile(ids,3))
    gap = y.grouped - y.per
    print("Grouped minus PER by training seed (pp)\n", gap.groupby(level=0).sum())
    a = gap[L8].to_numpy().reshape(3,100)
    interaction = a - gap.clean.to_numpy().reshape(3,100)
    for name, val in [("primary", a), ("L8 minus clean gap", interaction),
                      ("indep25 gap", gap.indep25.to_numpy().reshape(3,100))]:
        print(name, "pp", round(100*val.mean(),2), "nested", ci(val, False), "crossed", ci(val, True))
    test = x[x.condition == L8]
    predicted = cum[test.eval_seed.to_numpy()-ids[0], test.length.to_numpy()-1]/test.length.to_numpy()
    np.testing.assert_allclose(predicted, test.missing_fraction, atol=0.00000051, rtol=0)
    print("Mean episode missing share and fraction with no missing observation")
    print(x.groupby(["condition","method"]).missing_fraction.agg(["mean",lambda v:(v==0).mean()]).round(4))
    both = (test.pivot(index=key, columns="method", values="missing_fraction").loc[y.index] == 0).all(axis=1)
    print("Both zero by training seed", both.groupby(level=0).sum().to_dict())
    for name, choose in [("both zero",both), ("other",~both)]:
        sub = y[choose]
        print(name, len(sub), "grouped and PER hits", int(sub.grouped[L8].sum()), int(sub.per[L8].sum()))
    print("First eight post-reset observations, assigned mask regardless of stopping")
    early = cum[:,8] > 0
    for use in (early, ~early):
        print(int(use.sum()),"IDs | total net L8 hits",a[:,use].sum(),"| net clean hits",
              (a-interaction)[:,use].sum(),"| interaction pp",round(100*interaction[:,use].mean(),2))
    print("Paired L8 and clean hit flips")
    for m in ["grouped","per"]:
        print(m, pd.crosstab(y[m].clean, y[m][L8]).to_numpy().tolist())
    # Log records at 5000 and then every 1000 decisions cover 1, 250, ... updates.
    stats = []
    for f in sorted(logs.glob("ddqn_*_burst25_L4_seed*_logs.csv")):
        data = pd.read_csv(f)
        w = np.diff(data.optimizer_steps.to_numpy(), prepend=0)
        assert w.sum()==73751 and list(w[w>0]) == [1]+[250]*295
        means = data.loc[w>0].select_dtypes("number").mul(w[w>0],axis=0).sum()/w.sum()
        s = means.outage_weighted_loss/(means.outage_weighted_loss+means.clean_weighted_loss)
        assert np.isclose(means.outage_weighted_loss+means.clean_weighted_loss, means.loss, rtol=1e-5,atol=1e-10)
        stats.append([data.sampler.iloc[0],data.seed.iloc[0],means.buffer_outage_fraction,
                      means.sample_outage_fraction,s,means.sample_outage_fraction-means.buffer_outage_fraction])
    assert len(stats) == 12
    t = pd.DataFrame(stats,columns=["method","seed","buffer","draw","weighted_loss_share","excess"])
    print("Run-level proportions averaged across seeds (%)")
    print((t.drop(columns="seed").groupby("method").mean()*100).round(3))
    print("PER excess by seed (pp)",(100*t[t.method=="per"].excess).round(3).tolist())

run("Kaggle", k/"heldout/eval_heldout.csv", k/"runs", 10000)
run("Laptop", l/"heldout_all_conditions.csv", l/"policies", 4800)

snapshots = pd.read_csv(k/"replay_allocation.csv")
snapshots = snapshots[snapshots.train_regime == L4]
print("Kaggle PER allocation ratio on frozen data by collector")
print(snapshots.groupby("sampler").frozen_allocation_ratio_per.agg(["min","max"]).round(4))

# On the same three laptop PER snapshots, vary beta only.
# Shares are normalized coefficients before multiplying by per-example gradients.
rows = []
for f in sorted((l/"frozen").glob("ddqn_per_burst25_L4_seed*/frozen.csv.gz")):
    z = pd.read_csv(f)
    tag = z.tag.to_numpy().astype(bool)
    mass = z.raw_priority.to_numpy() ** .6
    q = tag.mean()
    per = mass/mass.sum()
    grouped = np.where(tag, per*q/per[tag].sum(), per*(1-q)/per[~tag].sum())
    assert np.isclose(grouped.sum(), 1) and np.isclose(grouped[tag].sum(), q)
    for name,p in [("per",per),("grouped",grouped)]:
        for beta in [0,.4,.7,1]:
            coeff = p * (p.min()/p)**beta
            rows.append([name,beta,100*coeff[tag].sum()/coeff.sum()])
assert len(rows) == 24
print("Laptop PER collectors, mean normalized coefficient share (%) by beta")
print(pd.DataFrame(rows,columns=["method","beta","share"]).pivot_table(index="method",columns="beta",values="share").round(3))
