"""Validate saved weights, pair runs, and visualize only real test results."""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd
from wine_data import load, features, ROOT
sys.path.insert(0, str(ROOT/'code'/'_deps'))
from xgboost import XGBClassifier

def analyze(run):
    d = ROOT/'outputs'/'dev'
    dev = max(d.iterdir())
    for name in ['selection.json','split_manifest.csv','validation.csv']:
        assert (dev/name).read_bytes()==(run/name).read_bytes(),name
    meta = json.loads((run/'audit.json').read_text())
    raw, hashes = load()
    assert meta['mode']=='test' and hashes==meta['sha256']
    pred = pd.read_csv(run/'predictions.csv')
    df = pd.read_csv(run/'metrics.csv')
    main = df[(df.budget==100)|(df.budget==0)|(df.method=='E7')]
    table = main.groupby('method')[['R30','hits','missed','review_precision','low_AP','macro_f1','accuracy','precision','recall']].mean()
    table['R30_sd'] = main.groupby('method').R30.std()
    table.to_csv(run/'main.csv')
    print(table.round(4).to_string())
    print(pd.read_csv(run/'gains.csv').groupby('budget').mean().round(4))
    chosen = json.loads((run/'selection.json').read_text())['method']
    part = pred[(pred.seed==11)&(pred.method==chosen)&(pred.budget==100)].copy()
    model = XGBClassifier()
    model.load_model(str(run/(chosen+'.json')))
    xx = features(raw.loc[part.row],chosen.startswith('E6'))
    scores = model.predict_proba(xx)[:,0]
    np.testing.assert_allclose(scores,part.risk,atol=1e-6)
    np.testing.assert_allclose(scores[:1],model.predict_proba(xx.iloc[:1])[:,0],atol=1e-6)
    part = part.sort_values(['risk','row'],ascending=[False,True])
    part['review'] = np.arange(len(part))<int(np.ceil(.30*len(part)))
    part.to_csv(run/'review_seed11.csv',index=False)
    print('Verified model:', chosen, 'actual low:',(part.y==0).sum(),'hits:',((part.y==0)&part.review).sum())
    print('Random expected:',part.review.mean()*(part.y==0).sum())
    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        plt.rcParams['font.family']=FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    fig,ax=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    for name,label,color in [('E3','独立训练','#63758f'),('E4','合并训练','#b56119'),('E5','迁移续训','#057b72')]:
        group=df[df.method==name].groupby('budget').R30
        ax[0].errorbar(group.mean().index,group.mean()*100,yerr=group.std()*100,fmt='o-',capsize=3,label=name+' '+label,color=color)
    ax[0].set(title='不同标注预算下的低分召回率（均值 ± 标准差）',xlabel='红葡萄酒标注数',ylabel='复核30%时的召回率（%）',xticks=[50,100,200,400])
    for name,color in [('E3','#63758f'),('E4','#b56119'),('E5','#057b72'),('E6_transfer','#963b63')]:
        vals=main[main.method==name][['R10','R20','R30','R40','R50']].mean()
        ax[1].plot([10,20,30,40,50],vals*100,'o-',color=color,label=name)
    ax[1].plot([10,50],[10,50],'--',color='#999999',label='随机抽查期望（近似）')
    ax[1].set(title='100条标注下的复核收益',xlabel='复核比例（%）',ylabel='低分召回率（%）',xticks=[10,20,30,40,50])
    for a in ax:
        a.grid(axis='y',alpha=.2)
        a.legend(frameon=False,fontsize=9)
    fig.savefig(run/'comparison.png',dpi=175)
    plt.close(fig)

if __name__=='__main__':
    analyze(Path(sys.argv[1]))
