"""Local follow-up: nested comparisons, 100 training labels per seed."""
from experiment import SEEDS, ROOT, load, sample, features, boost, baseline
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score, f1_score, accuracy_score
import numpy as np
import pandas as pd
import json
import os
from pathlib import Path
from datetime import datetime
from math import ceil

OLD = Path(os.environ.get('WINEQC_BASELINE',str(ROOT/'outputs/test/20261230_214909_468926'))).resolve()
OUT = ROOT/'outputs/optimization'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
GRID = {'E4':['1'], 'E6':['3-20'], 'E8':[f'{d}-{n}' for d in [1,2,3] for n in [10,20,50,100]],
        'E9':['1','4','16','32'], 'E10':['0.25','0.50','0.75'], 'LR':['0']}
KEYS = ['R30','macro_F1','AP','accuracy','hits','low','review']


def data():
    raw,digest = load()
    assert digest==json.loads((OLD/'audit.json').read_text())['sha256']
    manifest=pd.read_csv(OLD/'split_manifest.csv').set_index('row')
    frame=raw.loc[manifest.index].copy()
    assert frame.type.equals(manifest.type)
    frame['group']=manifest.group
    frame['row']=frame.index
    frame['y']=(frame.quality>=6).astype(int)
    return [frame[(frame.type==t)&(manifest.split==s)] for t,s in
            [('white','dev'),('red','dev'),('red','test')]]


def fit_all(a,src,train,evalset,grid):
    x=features(train,True)
    v=features(evalset,True)
    lr=baseline().fit(features(train),train.y)
    p=lr.predict_proba(features(evalset))[:,0]
    joint=pd.concat([a,train])
    cache={}
    for family in GRID:
        values=grid[family]
        for value in values:
            if family in ('E6','E8'):
                if value not in cache:
                    depth,n=map(int,value.split('-'))
                    model=XGBClassifier(n_estimators=n,max_depth=depth,learning_rate=.05,
                        subsample=.9,colsample_bytree=.9,reg_lambda=1,n_jobs=2,random_state=42)
                    model.fit(x,train.y,xgb_model=src)
                    assert model.get_booster().num_boosted_rounds()==100+n
                    cache[value]=model.predict_proba(v)[:,0]
                risk=cache[value]
            elif family in ('E4','E9'):
                model=XGBClassifier(n_estimators=120,max_depth=3,learning_rate=.05,
                    subsample=.9,colsample_bytree=.9,reg_lambda=1,n_jobs=2,random_state=42)
                model.fit(features(joint),joint.y,sample_weight=np.where(joint.type=='red',float(value),1.))
                risk=model.predict_proba(features(evalset))[:,0]
            elif family=='E10':
                risk=float(value)*cache['3-20']+(1-float(value))*p
            else:
                risk=p
            yield family,value,risk


def score(d,risk):
    k=ceil(.3*len(d))
    low=d.y.values==0
    hits=low[np.lexsort((d.row.values,-risk))[:k]].sum()
    return dict(zip(KEYS,[hits/low.sum(),f1_score(d.y,risk<.5,average='macro'),
        average_precision_score(low,risk),accuracy_score(d.y,risk<.5),hits,low.sum(),k]))


def select(frame):
    avg=frame.groupby(['method','param'])[KEYS].mean().reset_index()
    top=avg.sort_values(['R30','macro_F1','method'],ascending=[False,False,True])
    return {m:[g.param.iloc[0]] for m,g in top.groupby('method')}


def main():
    OUT.mkdir(parents=True)
    print(OUT,flush=True)
    a,b,test=data()
    old=pd.read_csv(OLD/'predictions.csv')
    ref=pd.read_csv(OLD/'labels_used.csv')
    review=pd.read_csv(OLD/'review_seed11.csv')
    review['quality']=test.loc[review.row,'quality'].values
    review.groupby(['quality','review']).size().unstack(fill_value=0).to_csv(OUT/'errors.csv')
    src=boost(a,False,True,rounds=100)
    validation,outer,results,rows=[],[],[],[]
    selections={}
    for seed in SEEDS:
        train=sample(b,100,seed)
        hold=b[~b.group.isin(train.group)]
        assert len(hold)==987 and set(train.row)==set(ref.query('budget==100 and seed==@seed').row)
        assert not set(train.group)&set(test.group)
        folds=StratifiedGroupKFold(3,shuffle=True,random_state=seed)
        for fold,(i,j) in enumerate(folds.split(train,train.y,train.group)):
            tr,va=train.iloc[i],train.iloc[j]
            for m,param,r in fit_all(a,src,tr,va,GRID):
                validation.append(dict(seed=seed,fold=fold,method=m,param=param,**score(va,r)))
        grid=select(pd.DataFrame(validation).query('seed==@seed'))
        selections[seed]=grid
        for m,param,r in fit_all(a,src,train,hold,grid):
            outer.append(dict(seed=seed,method=m,param=param,**score(hold,r)))
        print('Finished nested validation:',seed,grid,flush=True)
    pd.DataFrame(validation).to_csv(OUT/'inner.csv',index=False)
    dev=pd.DataFrame(outer)
    dev.to_csv(OUT/'outer.csv',index=False)
    rank=dev.groupby('method')[KEYS].mean().sort_values(['R30','macro_F1'],ascending=False)
    winner=rank.index[0]
    (OUT/'frozen.json').write_text(json.dumps(dict(chosen=winner,params=selections),indent=2))
    print(rank,flush=True)
    for seed in SEEDS:
        train=sample(b,100,seed)
        for m,param,r in fit_all(a,src,train,test,selections[seed]):
            if m in ['E4','E6']:
                previous=old[(old.seed==seed)&(old.budget==100)&
                    (old.method==('E6_transfer' if m=='E6' else 'E4'))].set_index('row')
                np.testing.assert_allclose(previous.loc[test.row,'risk'],r,atol=1e-6)
            rows.append(pd.DataFrame(dict(row=test.row,y=test.y,group=test.group,
                                         method=m,param=param,seed=seed,risk=r)))
            results.append(dict(seed=seed,method=m,param=param,**score(test,r)))
    df=pd.DataFrame(results)
    df.to_csv(OUT/'exploratory.csv',index=False)
    pd.concat(rows).to_csv(OUT/'predictions.csv',index=False)
    summary=pd.concat([rank.add_prefix('dev_'),df.groupby('method')[KEYS].mean().add_prefix('test_')],axis=1)
    summary.to_csv(OUT/'summary.csv')
    print(summary.round(5).to_string())
    assert len(df)==30 and len(validation)==330 and len(outer)==30
    print('PASS',winner)

if __name__=='__main__':
    main()
