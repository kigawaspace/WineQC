"""Run from any working directory. The synthetic path never writes formal results."""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from copy import deepcopy
from math import ceil
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, false_discovery_control
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, average_precision_score)
from wine_data import ROOT, COLS, load, prepare, synthetic, features, sample

SEEDS = [11, 22, 33, 44, 55]
BUDGETS = [50, 100, 200, 400]
sys.path.insert(0, str(Path(__file__).parent / '_deps'))


def baseline(svc=False):
    return make_pipeline(StandardScaler(), SVC() if svc else LogisticRegression(max_iter=1000))


def drift(a, b, out):
    table = []
    for c in COLS:
        k, p = ks_2samp(a[c], b[c], method='asymp')
        table.append([c, a[c].median(), b[c].median(), k, p])
    frame = pd.DataFrame(table, columns=['feature','white_median','red_median','KS','p'])
    frame['BH'] = false_discovery_control(frame.p)
    frame.sort_values('KS', ascending=False).to_csv(out/'drift.csv', index=False)
    x = pd.concat([a,b])
    scores = cross_val_score(baseline(), features(x), x.type.eq('red'), groups=x.group,
                             cv=StratifiedGroupKFold(5, shuffle=True, random_state=42), scoring='roc_auc')
    return scores.tolist()


def coral(source, target):
    # CORAL in shared source-standardized coordinates, followed by sklearn LR.
    scale = StandardScaler().fit(features(source))
    a, b = scale.transform(features(source)), scale.transform(features(target))
    def power(x, exponent):
        values, vectors = np.linalg.eigh(np.cov(x.T) + 1e-3 * np.eye(x.shape[1]))
        return (vectors * values**exponent) @ vectors.T
    aligned = (a-a.mean(0)) @ power(a,-0.5) @ power(b,0.5) + b.mean(0)
    return make_pipeline(scale, LogisticRegression(max_iter=1000).fit(aligned, source.y))


def boost(d, smoke, extra=False, src=None, rounds=120):
    x = features(d, extra)
    if smoke:
        from sklearn.ensemble import GradientBoostingClassifier
        m = deepcopy(src) if src is not None else GradientBoostingClassifier(
            random_state=42, warm_start=True, learning_rate=.05)
        m.set_params(n_estimators=rounds + (src.n_estimators if src is not None else 0))
        return m.fit(x,d.y)
    from xgboost import XGBClassifier
    m = XGBClassifier(n_estimators=rounds, max_depth=3, learning_rate=.05, subsample=.9,
                      colsample_bytree=.9, reg_lambda=1, objective='binary:logistic',
                      n_jobs=2, random_state=42)
    m.fit(x, d.y, xgb_model=src)
    assert m.get_booster().num_boosted_rounds() == rounds + (100 if src is not None else 0)
    return m


def evaluate(model, d, extra=False):
    x = features(d,extra)
    risk = model.predict_proba(x)[:,0] if hasattr(model,'predict_proba') else -model.decision_function(x)
    pred = model.predict(x)
    order = np.lexsort((d.row.to_numpy(),-risk))
    low = d.y.to_numpy()==0
    scores = dict(accuracy=accuracy_score(d.y,pred), balanced=balanced_accuracy_score(d.y,pred),
                  macro_f1=f1_score(d.y,pred,average='macro'), low_AP=average_precision_score(low,risk),
                  precision=precision_score(low,pred==0,zero_division=0),
                  recall=recall_score(low,pred==0), n=len(d), low=int(low.sum()))
    for pct in [10,20,30,40,50]:
        k = ceil(len(d)*pct/100)
        hits = int(low[order[:k]].sum())
        scores[f'R{pct}'] = hits/low.sum()
        if pct==30:
            scores.update(review=k,hits=hits,missed=int(low.sum()-hits),review_precision=hits/k)
    return scores, pd.DataFrame(dict(row=d.row,group=d.group,y=d.y,pred=pred,risk=risk))


def candidates(a, small, base, extended, smoke, extra):
    yield 'E3', boost(small,smoke)
    yield 'E3_short', boost(small,smoke,rounds=20)
    yield 'E4', boost(pd.concat([a,small]),smoke)
    yield 'E5', boost(small,smoke,src=base,rounds=20)
    if extra:
        yield 'E6_scratch', boost(small,smoke,True)
        yield 'E6_transfer', boost(small,smoke,True,extended,20)


def run(mode):
    smoke = mode=='smoke'
    out = ROOT/'outputs'/mode/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    raw, hashes = (synthetic(), {}) if smoke else load()
    (a, white, b, red), audit = prepare(raw,out,smoke)
    audit.update(mode=mode,sha256=hashes,domain_auc=drift(a,b,out),seeds=SEEDS,budgets=BUDGETS)
    (out/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(out, flush=True)
    if mode=='audit':
        return
    base = boost(a,smoke,rounds=100)
    extended = boost(a,smoke,True,rounds=100)
    if not smoke:
        base.save_model(str(out/'white.json'))
    models = {'LR':baseline().fit(features(a),a.y),'SVM':baseline(True).fit(features(a),a.y),
              'GBDT_demo' if smoke else 'XGB':base}
    adapted = coral(a,b)
    metrics, predictions, assignments, validation = [],[],[],[]
    for seed in SEEDS:
        small = sample(b,100,seed)
        folds = StratifiedGroupKFold(3,shuffle=True,random_state=seed)
        for fold,(i,j) in enumerate(folds.split(small,small.y,small.group)):
            train, val = small.iloc[i],small.iloc[j]
            if min(train.y.nunique(),val.y.nunique()) < 2:
                raise ValueError(f'Insufficient classes: {seed} fold {fold}')
            options = list(candidates(a,train,base,extended,smoke,True))
            options += [('E1_'+name,m) for name,m in models.items()] + [('E2',adapted)]
            for name,m in options:
                result,_ = evaluate(m,val,name.startswith('E6'))
                validation.append(dict(seed=seed,fold=fold,method=name,**result))
    cv = pd.DataFrame(validation)
    cv.to_csv(out/'validation.csv',index=False)
    best = cv.groupby('method')[['R30','macro_f1']].mean().sort_values(
        ['R30','macro_f1'],ascending=False).index[0]
    (out/'selection.json').write_text(json.dumps(dict(method=best,budget=100,seed=11)),encoding='utf-8')
    if mode=='dev':
        return
    def record(name,m,test=red,budget=0,seed=0,actual=0):
        result, detail = evaluate(m,test,name.startswith('E6'))
        key = dict(method=name,budget=budget,seed=seed,actual=actual)
        metrics.append(dict(**key,**result))
        predictions.append(detail.assign(**key))
    for name,m in models.items():
        record('E0_'+name,m,white)
        record('E1_'+name,m)
    record('E2',adapted)
    for seed in SEEDS:
        previous = set()
        for budget in BUDGETS:
            small = sample(b,budget,seed)
            assert previous <= set(small.row)
            previous = set(small.row)
            assignments.append(small[['row','group']].assign(seed=seed,budget=budget))
            if small.y.nunique()<2:
                raise ValueError(f'Only one class: {budget}/{seed}')
            for name,m in candidates(a,small,base,extended,smoke,budget==100):
                record(name,m,red,budget,seed,len(small))
                if not smoke and seed==11 and budget==100:
                    m.save_model(str(out/f'{name}.json'))
    record('E7',boost(b,smoke),red,len(b),0,len(b))
    scores = pd.DataFrame(metrics)
    scores.to_csv(out/'metrics.csv',index=False)
    pd.concat(predictions).to_csv(out/'predictions.csv',index=False)
    pd.concat(assignments).to_csv(out/'labels_used.csv',index=False)
    scores.groupby(['method','budget'])[['R30','macro_f1','low_AP','accuracy']].agg(
        ['mean','std']).to_csv(out/'summary.csv')
    pair = scores[scores.method.isin(['E3','E4','E5'])].pivot(
        index=['budget','seed'],columns='method',values='R30')
    pair['gain_vs_E3_pp'] = 100*(pair.E5-pair.E3)
    pair['gain_vs_E4_pp'] = 100*(pair.E5-pair.E4)
    pair.to_csv(out/'gains.csv')
    assert len(scores)==98 and len(pair)==20
    print(mode, 'completed:', len(scores), 'evaluations')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['smoke','audit','dev','test'])
    run(p.parse_args().mode)
