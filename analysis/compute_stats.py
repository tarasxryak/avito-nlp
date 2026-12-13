"""Считает все цифры для графиков и README из данных соревнования и сохраняет их в analysis/stats.json.

Нужны файлы в data/: train.csv, val.csv, test.csv и val_spans_pilot.csv (выход ноутбука 01, файл val_spans.csv).
В stats.json попадают только агрегаты, без текстов диалогов.

Запуск из корня репозитория:  python analysis/compute_stats.py
"""
import collections
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from candidates import gen  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
read = lambda n: pd.read_csv(os.path.join(DATA, n), dtype=str, keep_default_na=False)
VERTS = ['Goods', 'Transport', 'Realty', 'Services']
digits = lambda s: re.sub(r'\D', '', s)

tr, va, te = read('train.csv'), read('val.csv'), read('test.csv')
for d in (tr, va, te):
    d['msgs'] = d.payload.apply(json.loads)
S = {}

# 1. размеры и доля NONE по вертикалям
S['sizes'] = {n: len(d) for n, d in [('train', tr), ('val', va), ('test', te)]}
S['vertical_counts'] = {n: d.vertical.value_counts().reindex(VERTS).fillna(0).astype(int).to_dict()
                        for n, d in [('train', tr), ('val', va), ('test', te)]}
S['none_share'] = {n: d.groupby('vertical').target.apply(lambda s: round(float((s == 'NONE').mean()), 4)).reindex(VERTS).to_dict()
                   for n, d in [('train', tr), ('val', va)]}
S['none_share_total'] = {n: round(float((d.target == 'NONE').mean()), 4) for n, d in [('train', tr), ('val', va)]}

# 2. где в диалоге встречается эталонная цена
loc = collections.Counter()
for r in tr[tr.target != 'NONE'].itertuples():
    sides = {m['side'] for m in r.msgs if r.target in m['text']}
    loc['buyer_only' if sides == {False} else 'seller_only' if sides == {True} else 'both' if sides else 'not_found'] += 1
S['target_location_train'] = dict(loc)

# 3. длины диалогов
lens = tr.msgs.apply(lambda m: sum(len(x['text']) for x in m))
nmsg = tr.msgs.apply(len)
S['dialog_chars'] = {q: int(lens.quantile(q / 100)) for q in (50, 95, 99)} | {'max': int(lens.max())}
S['dialog_messages'] = {q: int(nmsg.quantile(q / 100)) for q in (50, 95)}

# 4. какое из предложений покупателя выбирает разметка, если чисел несколько
both = pd.concat([tr, va])
offer, forms = collections.Counter(), collections.Counter()
for r in both[both.target != 'NONE'].itertuples():
    cs = gen(r.msgs)
    best = {}
    for i, a, b, s in cs:
        if (i, a) not in best or len(s) > len(best[(i, a)][3]):
            best[(i, a)] = (i, a, b, s)
    seq = [best[k] for k in sorted(best)]
    if not any(r.target == x[3] for x in cs):
        continue
    gd = digits(r.target)
    vals = list(dict.fromkeys(digits(s) for *_, s in seq if digits(s)))
    if len(vals) >= 2 and gd in vals:
        offer['first' if vals[0] == gd else 'last' if vals[-1] == gd else 'middle'] += 1
    same = list(dict.fromkeys(s for *_, s in seq if gd and digits(s) == gd))
    if len(same) >= 2:
        forms['longest' if len(r.target) >= max(map(len, same)) else 'shorter'] += 1
S['which_offer_train_val'] = dict(offer)
S['same_number_forms_train_val'] = dict(forms)

# 5. ошибки пилотной модели на val и распределение margin
v = read('val_spans_pilot.csv')
raw = va.set_index('chat_id').msgs
v['margin'] = v.margin.astype(float)
where = lambda ms, s: [i for i, m in enumerate(ms) if not m['side'] and s in m['text']]
err, groups = collections.Counter(), collections.defaultdict(list)
for r in v.itertuples():
    t, p, m = r.target, r.pred, r.margin
    if t == p:
        groups['верная цена' if t != 'NONE' else 'верный NONE'].append(m)
        continue
    if t == 'NONE':
        k = 'лишняя цена (FP)'
    elif p == 'NONE':
        k = 'пропуск цены (FN)'
    elif digits(t) and digits(t) == digits(p):
        k = 'то же число, другая запись'
    elif t in p or p in t:
        k = 'граница спана'
    else:
        ms = raw[r.chat_id]; gi, pi = where(ms, t), where(ms, p)
        k = 'другое предложение покупателя' if gi and pi else 'другое'
    err[k] += 1
    groups['ошибка' if k != 'пропуск цены (FN)' else 'пропуск'].append(m)
S['val_errors_pilot'] = dict(err)
S['val_margins_pilot'] = {k: [round(x, 2) for x in vals] for k, vals in groups.items()}

out = os.path.join(os.path.dirname(__file__), 'stats.json')
json.dump(S, open(out, 'w'), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in S.items() if k != 'val_margins_pilot'}, ensure_ascii=False, indent=1))
print({k: len(x) for k, x in S['val_margins_pilot'].items()})
