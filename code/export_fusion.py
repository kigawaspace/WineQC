"""Export and verify a portable E10 seed-11 scoring package."""
from optimize import OLD, data, baseline, sample, features, XGBClassifier
from wine_data import COLS
import numpy as np
import pandas as pd
import json
from pathlib import Path
import sys
from shutil import copyfile
from scipy.special import expit


def predict(folder, frame):
    cfg=json.loads((folder/'fusion.json').read_text())
    model=XGBClassifier()
    model.load_model(str(folder/'E6_transfer.json'))
    source=model.predict_proba(features(frame,True))[:,0]
    x=(frame[cfg['columns']].to_numpy()-cfg['mean'])/cfg['scale']
    lr=expit(-(x@cfg['coef']+cfg['intercept']))
    return cfg['alpha']*source+(1-cfg['alpha'])*lr


def export(run):
    cfg=json.loads((run/'frozen.json').read_text())
    _,dev,test=data()
    train=sample(dev,100,11)
    scaler,model=baseline().fit(features(train),train.y).steps
    scaler,model=scaler[1],model[1]
    folder=run/'E10_seed11'
    folder.mkdir(exist_ok=True)
    copyfile(OLD/'E6_transfer.json',folder/'E6_transfer.json')
    params=dict(columns=COLS,alpha=float(cfg['params']['11']['E10'][0]),mean=scaler.mean_.tolist(),
                scale=scaler.scale_.tolist(),coef=model.coef_[0].tolist(),intercept=float(model.intercept_[0]))
    (folder/'fusion.json').write_text(json.dumps(params,indent=2))
    recorded=pd.read_csv(run/'predictions.csv').query("method=='E10' and seed==11").set_index('row')
    got=predict(folder,test)
    np.testing.assert_allclose(got,recorded.loc[test.row,'risk'],rtol=0,atol=1e-6)
    print('Verified E10:',len(got),'rows. Maximum error:',np.max(np.abs(got-recorded.loc[test.row,'risk'].values)))

if __name__=='__main__':
    export(Path(sys.argv[1]))
