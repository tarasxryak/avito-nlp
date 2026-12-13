"""CPU-бейзлайн: regex-кандидаты в сообщениях покупателя + логистическая регрессия.

Признаки кандидата: символьные n-граммы контекста ±50 символов, предыдущего сообщения и формы числа,
плюс позиционные признаки. В каждом диалоге берётся лучший кандидат; если его вероятность ниже порога — NONE.
Ожидаемый результат: макро-F1 ≈ 0.742 на val при пороге 0.5.

Запуск из корня репозитория:  python analysis/baseline_ranker.py   (около минуты на CPU)
"""
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(__file__))
from candidates import gen  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
read = lambda n: pd.read_csv(os.path.join(DATA, n), dtype=str, keep_default_na=False)
VERTS = ['Goods', 'Transport', 'Realty', 'Services']


def build(df):
    rows = []
    for di, r in enumerate(df.itertuples()):
        ms = json.loads(r.payload)
        cs = gen(ms)
        n = len(cs)
        for k, (i, a, b, s) in enumerate(cs):
            t = ms[i]['text']
            prev_seller_num = any(ms[j]['side'] and re.search(r'\d', ms[j]['text']) for j in range(i))
            v = re.sub(r'\D', '', s)
            rows.append(dict(
                d=di, cand=s,
                ctx=f"{r.vertical} || {t[max(0, a - 50):a]} [C] {t[b:b + 50]} || shape:{re.sub(r'[0-9]', '9', s)}",
                prev=ms[i - 1]['text'][-60:] if i > 0 else '',
                f=[k == n - 1, k == 0, math.log1p(n), math.log1p(len(ms) - i), math.log1p(int(v)) if v else 0,
                   prev_seller_num, math.log1p(len(t)), i == len(ms) - 1],
                y=int(getattr(r, 'target', 'NONE') == s)))
    return pd.DataFrame(rows)


def macro_f1(df, pred):
    res = {}
    for v in VERTS:
        g = df.assign(p=pred)[df.vertical == v]
        P, T = (g.p != 'NONE').sum(), (g.target != 'NONE').sum()
        C = ((g.p == g.target) & (g.target != 'NONE')).sum()
        res[v] = round(float(2 * C / (P + T)), 4) if P + T else 0.0
    return round(float(np.mean(list(res.values()))), 4), res


def decode(df, C, thr):
    best = C.loc[C.groupby('d').p.idxmax()].set_index('d')
    return np.array([best.at[i, 'cand'] if i in best.index and best.at[i, 'p'] >= thr else 'NONE' for i in range(len(df))],
                    dtype=object)


if __name__ == '__main__':
    tr, va = read('train.csv'), read('val.csv')
    Ctr, Cva = build(tr), build(va)
    v1 = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=300000)
    v2 = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4), min_df=3, sublinear_tf=True, max_features=100000)
    X = lambda C, fit: hstack([v1.fit_transform(C.ctx) if fit else v1.transform(C.ctx),
                               v2.fit_transform(C.prev) if fit else v2.transform(C.prev),
                               csr_matrix(np.array(C.f.tolist(), dtype=float))]).tocsr()
    Xtr, Xva = X(Ctr, True), X(Cva, False)
    model = LogisticRegression(C=4, max_iter=3000).fit(Xtr, Ctr.y)
    Cva['p'] = model.predict_proba(Xva)[:, 1]
    print('кандидатов на диалог (val):', round(len(Cva) / len(va), 2))
    print('val, порог 0.5:', macro_f1(va, decode(va, Cva, 0.5)))
