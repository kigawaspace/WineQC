"""Data ingestion, immutable group assignments and audit."""
from pathlib import Path
from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
URL = 'https://archive.ics.uci.edu/static/public/186/wine+quality.zip'
COLS = 'fixed acidity;volatile acidity;citric acid;residual sugar;chlorides;free sulfur dioxide;total sulfur dioxide;density;ph;sulphates;alcohol'.split(';')
TYPES = ('white', 'red')


def read_csv(source):
    df = pd.read_csv(source, sep=None, engine='python', encoding='utf-8-sig')
    df.columns = [s.strip().lower().replace('_', ' ').replace('.', ' ') for s in df.columns]
    return df


def load():
    RAW.mkdir(exist_ok=True, parents=True)
    merged = RAW / 'winequality.csv'
    archive = RAW / 'wine+quality.zip'
    files = [RAW / f'winequality-{t}.csv' for t in TYPES]
    if merged.exists():
        data = read_csv(merged)
        files = [merged]
    elif all(p.exists() for p in files):
        data = pd.concat([read_csv(p).assign(type=t) for t, p in zip(TYPES, files)])
    else:
        if not archive.exists():
            with urlopen(URL, timeout=25) as response:
                content = response.read()
            with ZipFile(BytesIO(content)) as z:
                for p in files:
                    z.getinfo(p.name)
            archive.write_bytes(content)
        with ZipFile(archive) as z:
            data = pd.concat([read_csv(BytesIO(z.read(p.name))).assign(type=t)
                              for t, p in zip(TYPES, files)])
        files = [archive]
    digest = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    return data.reset_index(drop=True), digest


def synthetic():
    rng = np.random.default_rng(42)
    d = pd.DataFrame(rng.lognormal(size=(1600, len(COLS))), columns=COLS)
    d['type'] = np.repeat(TYPES, 800)
    d.loc[800:, 'density'] += 1.5
    d['quality'] = 5 + (d.alcohol + rng.normal(size=len(d)) > 1.2).astype(int)
    return pd.concat([d, d.iloc[:3]], ignore_index=True)


def prepare(d, out, smoke=False):
    d = d[COLS + ['type', 'quality']].copy()
    d['type'] = d.type.str.strip().str.lower()
    counts = d.type.value_counts().to_dict()
    if not smoke and (counts != {'white': 4898, 'red': 1599} or len(d) != 6497):
        raise ValueError(f'Expected UCI data with white/red types, got {counts}')
    for c in COLS + ['quality']:
        d[c] = pd.to_numeric(d[c], errors='raise')
    if not np.isfinite(d[COLS + ['quality']]).all().all() or not d.quality.isin(range(11)).all():
        raise ValueError('Non-finite measurement or invalid quality. Check raw file.')
    d[COLS].describe().T.to_csv(out / 'raw_stats.csv')
    n = len(d)
    d = d.drop_duplicates().copy()
    d['row'] = d.index
    d['y'] = (d.quality >= 6).astype(int)
    d['group'] = d.groupby(COLS, sort=False).ngroup()
    overlap = set(d[d.type == 'white'].group) & set(d[d.type == 'red'].group)
    audit = dict(raw=counts, duplicates=n-len(d), shared_groups=len(overlap),
                 conflict_groups=int((d.groupby(['type','group']).quality.nunique()>1).sum()),
                 invalid_so2=int((d['total sulfur dioxide'] < d['free sulfur dioxide']).sum()))
    d['split'] = 'dev'
    d.loc[(d.type == 'white') & d.group.isin(overlap), 'split'] = 'excluded'
    for t in TYPES:
        part = d[(d.type == t) & (d.split == 'dev')]
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)
        _, test = next(cv.split(part, part.y, part.group))
        d.loc[part.index[test], 'split'] = 'test'
    assert not set(d[d.split=='dev'].group) & set(d[d.split=='test'].group)
    d[['row','type','group','split']].to_csv(out / 'split_manifest.csv', index=False)
    d.groupby(['type','split']).size().to_csv(out / 'sizes.csv')
    return tuple(d[(d.type==t) & (d.split==s)] for t in TYPES for s in ('dev','test')), audit


def sample(d, budget, seed):
    order = np.random.default_rng(seed).permutation(d.group.unique())
    sizes = d.groupby('group').size().loc[order].cumsum()
    return d[d.group.isin(sizes[sizes <= budget].index)]


def features(d, extra=False):
    x = d[COLS].copy()
    if extra:
        total, free = x['total sulfur dioxide'], x['free sulfur dioxide']
        x['bound_so2'] = total - free
        x['free_ratio'] = free / total.replace(0, np.nan)
        x['acid_ratio'] = x['volatile acidity'] / x['fixed acidity'].replace(0, np.nan)
    return x
