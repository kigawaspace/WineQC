"""Build a portable, zero-network scoring tool from the frozen E6/E10 artifacts."""
import json
import os
from pathlib import Path
import pandas as pd
from wine_data import ROOT, load, COLS
HERE=Path(__file__).resolve().parent
RUN=Path(os.environ.get('WINEQC_OPTIMIZATION',str(ROOT/'outputs/optimization/20261230_220220'))).resolve()
OLD=Path(os.environ.get('WINEQC_BASELINE',str(ROOT/'outputs/test/20261230_214909_468926'))).resolve()
OUT=ROOT/'outputs/app'
OUT.mkdir(exist_ok=True,parents=True)
raw,hashes=load()
assert hashes==json.loads((OLD/'audit.json').read_text())['sha256']
manifest=pd.read_csv(OLD/'split_manifest.csv')
def part(t,s):
    rows=manifest[(manifest.type==t)&(manifest.split==s)].row
    return raw.loc[rows,COLS+['quality']]
test=part('red','test')
ref=part('red','dev')
model=RUN/'E10_seed11'
cfg=json.loads((model/'fusion.json').read_text())
learner=json.loads((model/'E6_transfer.json').read_text())['learner']
assert cfg['columns']==COLS and learner['feature_names']==COLS+['bound_so2','free_ratio','acid_ratio']
trees=learner['gradient_booster']['model']['trees']
assert len(trees)==120 and all(not any(t['split_type']) for t in trees)
cfg.update(base=float(learner['learner_model_param']['base_score']),
           trees=[[t[k] for k in ('left_children','right_children','split_indices','split_conditions')] for t in trees],
           reference=[sorted(ref[c].tolist()) for c in COLS],demo=test.values.tolist())
test.to_csv(OUT/'red_demo.csv',index=False,encoding='utf-8-sig')
test[COLS].iloc[:1].to_csv(OUT/'template.csv',index=False,encoding='utf-8-sig')
p=pd.read_csv(RUN/'predictions.csv').query("seed==11 and method in ['E6','E10']")
expected=p.pivot(index='row',columns='method',values='risk').loc[test.index,['E6','E10']]
check={'scores':expected.values.tolist(),'shift':part('white','test')[COLS].head(272).values.tolist()}
(OUT/'expected.json').write_text(json.dumps(check))
html=(HERE/'interface.html').read_text(encoding='utf8')
html=html.replace('/*PAYLOAD*/',json.dumps(cfg,separators=(',',':'))).replace('/*ENGINE*/',(HERE/'engine.js').read_text(encoding='utf8'))
(OUT/'WineQC.html').write_text(html,encoding='utf8')
print('Built WineQC',len(html),len(test),len(ref))
