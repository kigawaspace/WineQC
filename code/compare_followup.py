"""Compare all methods to E6 on shared test groups. Intervals are exploratory."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

def compare(folder):
    raw=pd.read_csv(folder/'predictions.csv')
    w=raw.pivot(index=['row','group','y'],columns=['method','seed'],values='risk').sort_index(axis=1)
    assert w.shape==(272,30) and not w.isna().any().any()
    g=pd.factorize(w.index.get_level_values('group'))[0]
    low=(w.index.get_level_values('y')==0).astype(int)
    order=np.argsort(-w.to_numpy(),axis=0,kind='stable')
    names=w.columns.get_level_values('method').unique()
    rng=np.random.default_rng(2026)
    n=g.max()+1
    draws=[]
    for j in range(2001):
        count=np.ones(len(g),dtype=int) if j==0 else np.bincount(rng.integers(n,size=n),minlength=n)[g]
        weight=count[order]
        selected=np.clip(np.ceil(.3*count.sum())-np.cumsum(weight,axis=0)+weight,0,weight)
        per_seed=(selected*low[order]).sum(axis=0)/(count@low)
        avg=per_seed.reshape(len(names),5).mean(axis=1)
        draws.append(100*(avg-avg[names.get_loc('E6')]))
    delta=pd.DataFrame(draws,columns=names)
    report=delta.iloc[1:].quantile([.025,.975]).T
    report['gain_pp']=delta.iloc[0]
    counts=low[order].cumsum(0)
    for percent in [50,60,70,80,90]:
        need=(counts>=np.ceil(low.sum()*percent/100)).argmax(0)+1
        report[f'needed_{percent}']=need.reshape(len(names),5).mean(1)
    report.to_csv(folder/'paired.csv')
    print(report.round(3).to_string())

if __name__=='__main__':
    compare(Path(sys.argv[1]))
