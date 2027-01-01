"""Check paired sample integrity and estimate group-bootstrap intervals for budget 100."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def run(folder, repeats=2000):
    metrics = pd.read_csv(folder/'metrics.csv')
    data = pd.read_csv(folder/'predictions.csv')
    split = pd.read_csv(folder/'split_manifest.csv')
    labels = pd.read_csv(folder/'labels_used.csv')
    assert len(metrics)==98 and not metrics.duplicated(['method','budget','seed']).any()
    assert not set(split[split.split=='dev'].group) & set(split[split.split=='test'].group)
    assert set(labels.row) <= set(split.query("type=='red' and split=='dev'").row)
    red = set(split.query("type=='red' and split=='test'").row)
    white = set(split.query("type=='white' and split=='test'").row)
    for (name,budget,seed), part in data.groupby(['method','budget','seed']):
        expected = white if name.startswith('E0_') else red
        assert set(part.row)==expected and len(part)==len(expected)
        assert np.isfinite(part.risk).all()
        if seed:
            actual = len(labels[(labels.budget==budget)&(labels.seed==seed)])
            assert actual==part.actual.iloc[0] and actual<=budget
    target = data[(data.budget==100)&data.method.isin(['E3','E4','E5'])]
    wide = target.pivot(index=['row','group','y'],columns=['method','seed'],values='risk')
    assert wide.shape==(len(red),15) and not wide.isna().any().any()
    group = pd.factorize(wide.index.get_level_values('group'))[0]
    low = (wide.index.get_level_values('y')==0).astype(int)
    order = np.argsort(-wide.to_numpy(),axis=0,kind='stable')
    rng = np.random.default_rng(2026)
    draws = []
    for _ in range(repeats):
        n = group.max()+1
        weight = np.bincount(rng.integers(n,size=n),minlength=n)[group]
        k = int(np.ceil(weight.sum()*.30))
        if not weight@low:
            continue
        ranked = weight[order]
        taken = np.clip(k-np.cumsum(ranked,axis=0)+ranked,0,ranked)
        r = pd.Series((taken*low[order]).sum(axis=0)/(weight@low),index=wide.columns)
        avg = r.groupby(level=0).mean()
        draws.append([100*(avg.E5-avg.E3),100*(avg.E5-avg.E4)])
    ci = pd.DataFrame(draws,columns=['E5_minus_E3_pp','E5_minus_E4_pp']).quantile([.025,.975])
    ci.to_csv(folder/'bootstrap_100.csv')
    print('Checks passed:',len(metrics),'rows,',len(draws),'paired draws')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    run(parser.parse_args().folder)
