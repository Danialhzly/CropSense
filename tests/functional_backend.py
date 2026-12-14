"""Functional tests (Chapter 4) that call the same back-end code the CropSense pages call:
the 22 end-to-end recommendation cases, the SHAP sense check, the confidence messages,
the Check Crop rules and the advice rules for the traceability check.

Run from the project root:  python tests/functional_backend.py
Output: results/functional_backend.json
(The in-app tests are in tests/ui_functional.js; run them with the app open on port 8599.)"""
import json, sys, types
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
OUT = ROOT / 'results' / 'functional_backend.json'

import streamlit as st
st.cache_data = st.cache_resource = lambda *a, **k: (lambda f: f) if not (a and callable(a[0])) else a[0]
from utils.explainer import load_recommender
from utils.preprocessing import build_raw_input
from utils.styles import FEATURE_INPUTS
from pages_impl import check_crop as cc
from pages_impl import single_prediction as sp

rec = load_recommender()
F = [k for k, *_ in FEATURE_INPUTS]
LIM = {k: (lo, hi, step) for k, _, lo, hi, _, step, _, _ in FEATURE_INPUTS}
df = pd.read_csv(ROOT / 'data/Crop_recommendation.csv').drop_duplicates().dropna().reset_index(drop=True)
train, test = train_test_split(df, test_size=0.2, stratify=df['label'], random_state=42)
crops = sorted(df['label'].unique())
res = {}


def snap(v, k):
    lo, hi, step = LIM[k]
    v = min(max(v, lo), hi)
    return round(round(v / step) * step, 1 if step < 1 else 0)


def case(vals):
    return {k: snap(vals[k], k) for k in F}


def run(vals):
    return rec.predict_and_explain(build_raw_input(**vals))


# ---------------------------------------------------------------- B. 22 end-to-end recommendation cases
med = train.groupby('label')[F].median()
B = []
for c in crops:
    v = case(med.loc[c].to_dict())
    r = run(v)
    top = [x for x, _ in r['top_crops']]
    B.append({'crop': c, 'inputs': v, 'predicted': r['crop'], 'confidence': r['confidence'],
              'rank': top.index(c) + 1 if c in top else None, 'top1': r['crop'] == c, 'top3': c in top[:3],
              'shap': r['shap_factors']})
res['B_recommendation'] = {'cases': [{k: v for k, v in b.items() if k != 'shap'} for b in B],
                           'top1': sum(b['top1'] for b in B), 'top3': sum(b['top3'] for b in B), 'n': len(B),
                           'pass_rule': 'expected crop in top 3 for at least 20 of 22'}

# ---------------------------------------------------------------- C. SHAP sense check
mu, sd = train[F].mean(), train[F].std()
NAMES = {'N': 'nitrogen', 'P': 'phosphorus', 'K': 'potassium', 'temperature': 'temperature', 'humidity': 'humidity',
         'ph': 'pH', 'rainfall': 'rainfall'}


def grouped(shap_factors):
    g = {}
    for f, v in shap_factors:
        if f.startswith('PCA_'):
            key = 'PCA pattern'
        elif f.startswith(('MI_', 'RFE_')):
            key = f.split('_', 1)[1]
        else:
            key = f
        g[key] = g.get(key, 0.0) + v
    return sorted(((k, v) for k, v in g.items() if v > 0), key=lambda kv: -kv[1])


C = []
for b in B:
    z = ((med.loc[b['crop']] - mu) / sd).abs().sort_values(ascending=False)
    distinct = list(z.index[:2])
    top3 = [k for k, _ in grouped(b['shap'])[:3]]
    C.append({'crop': b['crop'], 'distinctive': [NAMES[k] for k in distinct],
              'shap_top3': [NAMES.get(k, k) for k in top3], 'pass': any(k in top3 for k in distinct)})
rice = next(c for c in C if c['crop'] == 'rice'); apple = next(c for c in C if c['crop'] == 'apple')
res['C_shap'] = {'cases': C, 'passed': sum(c['pass'] for c in C), 'n': len(C),
                 'rule': 'at least one of the crop’s two most distinctive features (largest distance from the average '
                         'of all crops, in standard deviations) is among the top 3 positive SHAP contributors',
                 'rice_check': {'top3': rice['shap_top3'], 'rainfall_and_humidity_in_top3': {'rainfall', 'humidity'} <= set(rice['shap_top3'])},
                 'apple_check': {'top3': apple['shap_top3'], 'temperature_and_humidity_in_top3': {'temperature', 'humidity'} <= set(apple['shap_top3'])}}

# ---------------------------------------------------------------- D. confidence messages (search for inputs in each band)
calls = []
stub = types.SimpleNamespace(success=lambda *a, **k: calls.append('success'), info=lambda *a, **k: calls.append('info'),
                             warning=lambda *a, **k: calls.append('warning'))
sp_st = sp.st
sp.st = stub
bands = {'high': [], 'moderate': [], 'low': []}
rng = np.random.default_rng(7)
pairs = [(a, b) for i, a in enumerate(crops) for b in crops[i + 1:]]
rng.shuffle(pairs)
for a, b in pairs:
    for w in (0.5, 0.4, 0.6, 0.3, 0.7):
        v = case((w * med.loc[a] + (1 - w) * med.loc[b]).to_dict())
        conf = run(v)['confidence']
        band = 'high' if conf >= 0.9 else 'moderate' if conf >= 0.6 else 'low'
        if len(bands[band]) < 3 and not any(x['pair'] == (a, b) for x in bands[band]):
            bands[band].append({'pair': (a, b), 'weight': w, 'inputs': v, 'confidence': conf})
    if all(len(x) == 3 for x in bands.values()):
        break
expected = {'high': 'success', 'moderate': 'info', 'low': 'warning'}
D = []
for band, items in bands.items():
    for it in items:
        calls.clear(); sp._confidence_message(it['confidence'])
        D.append({**it, 'pair': list(it['pair']), 'band': band, 'message': calls[0], 'expected': expected[band],
                  'pass': calls == [expected[band]]})
# boundaries
for c, exp in ((0.9, 'success'), (0.8999, 'info'), (0.6, 'info'), (0.5999, 'warning')):
    calls.clear(); sp._confidence_message(c)
    D.append({'band': 'boundary', 'confidence': c, 'message': calls[0], 'expected': exp, 'pass': calls == [exp]})
sp.st = sp_st
res['D_confidence'] = {'cases': D, 'passed': sum(x['pass'] for x in D), 'n': len(D)}

# ---------------------------------------------------------------- E. Check Crop rules
base = case(med.loc['rice'].to_dict())
rng_rice = cc.crop_ranges().loc['rice']
lohi = {k: (rng_rice[(k, cc.LOW_Q)], rng_rice[(k, cc.HIGH_Q)]) for k in F}
E_cases = [
    ('Rice, all values typical', {}, 'low', []),
    ('Rice, soil too acidic (pH 4.6)', {'ph': 4.6}, 'medium', [('ph', 'low')]),
    ('Rice, soil too alkaline (pH 8.5)', {'ph': 8.5}, 'medium', [('ph', 'high')]),
    ('Rice, too much nitrogen (N 140)', {'N': 140}, 'medium', [('N', 'high')]),
    ('Rice, too little potassium (K 10)', {'K': 10}, 'medium', [('K', 'low')]),
    ('Rice, one climate value out (rainfall 120 mm)', {'rainfall': 120}, 'medium', [('rainfall', 'low')]),
    ('Rice, two climate values out (temperature 35 °C, rainfall 120 mm)', {'temperature': 35.0, 'rainfall': 120}, 'high',
     [('temperature', 'high'), ('rainfall', 'low')]),
]
E = []
for name, change, exp_risk, exp_flags in E_cases:
    v = dict(base); v.update(change)
    r = cc._check('rice', v)
    flags = [(x['key'], x['status']) for x in r['rows'] if x['status'] != 'ok']
    advice = [cc.SOIL_ADVICE[f] for f in flags if f[0] in cc.SOIL]
    E.append({'case': name, 'inputs': v, 'risk': r['risk'], 'expected_risk': exp_risk, 'flags': flags,
              'expected_flags': exp_flags, 'now': r['now'], 'after': r['after'], 'advice': advice,
              'pass': r['risk'] == exp_risk and sorted(flags) == sorted(exp_flags) and r['after'] >= r['now'] - 1e-9})
res['E_check_crop'] = {'rice_ranges': {k: [float(a), float(b)] for k, (a, b) in lohi.items()}, 'cases': E,
                       'passed': sum(e['pass'] for e in E), 'n': len(E)}

# ---------------------------------------------------------------- F. advice traceability (code vs Table 3.12)
res['F_traceability'] = {f'{k}:{d}': txt for (k, d), txt in cc.SOIL_ADVICE.items()}
json.dump(res, open(OUT, 'w'), indent=1, default=str)
print('B top1/top3:', res['B_recommendation']['top1'], res['B_recommendation']['top3'], '/22')
print('C shap pass:', res['C_shap']['passed'], '/22', '| rice', res['C_shap']['rice_check'], '| apple', res['C_shap']['apple_check'])
print('D conf pass:', res['D_confidence']['passed'], '/', res['D_confidence']['n'], {b: len(x) for b, x in bands.items()})
print('E check crop pass:', res['E_check_crop']['passed'], '/', len(E))
for e in E:
    if not e['pass']: print('  FAIL', e['case'], e['risk'], e['flags'])
for c in C:
    if not c['pass']: print('  SHAP miss', c)
for b in res['B_recommendation']['cases']:
    if not b['top1']: print('  B miss', b['crop'], b['predicted'], b['rank'])
