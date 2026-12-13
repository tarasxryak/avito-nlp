"""Рисует графики для README из analysis/stats.json и analysis/results.json.

Запуск из корня репозитория:  python analysis/make_figures.py
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(os.path.dirname(HERE), 'figures')
os.makedirs(FIG, exist_ok=True)
S = json.load(open(os.path.join(HERE, 'stats.json')))
R = json.load(open(os.path.join(HERE, 'results.json')))

# палитра: категориальные слоты в фиксированном порядке + текстовые цвета
INK, INK2, GRID, MUTED = '#191919', '#666666', '#e6e6e6', '#b3b3b3'
VCOL = {'Goods': '#257de0', 'Transport': '#f47230', 'Realty': '#00b894', 'Services': '#f2a600'}
VRU = {'Goods': 'Товары', 'Transport': 'Транспорт', 'Realty': 'Недвижимость', 'Services': 'Услуги'}
ACCENT = '#257de0'

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10.5, 'text.color': INK, 'axes.labelcolor': INK2,
    'axes.edgecolor': MUTED, 'axes.linewidth': 0.8, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
    'grid.linewidth': 0.8, 'axes.axisbelow': True, 'axes.titlesize': 11.5, 'axes.titleweight': 'bold',
    'axes.titlelocation': 'left', 'figure.facecolor': 'white', 'axes.facecolor': 'white',
})


def save(fig, name, title):
    fig.suptitle(title, x=0.01, ha='left', fontsize=13.5, fontweight='bold', color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(FIG, name), dpi=160)
    plt.close(fig)
    print('saved', name)


def hbar(ax, labels, values, colors, fmt, xmax=None):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, height=0.62, color=colors, edgecolor='white', linewidth=2)
    ax.set_yticks(y, labels)
    ax.grid(axis='y', visible=False)
    ax.tick_params(axis='y', length=0)
    xmax = xmax or max(values) * 1.18
    ax.set_xlim(0, xmax)
    for yi, v in zip(y, values):
        ax.text(v + xmax * 0.012, yi, fmt(v), va='center', ha='left', color=INK, fontsize=10)


# 1. прогресс по экспериментам
def fig_progress():
    b, ex = R['baselines_val'], R['experiments']
    labels = ['Последнее число покупателя\n(regex, val)', 'Regex-кандидаты + логрег\n(CPU, val)'] + \
             [f'{e["id"]}. {e["name"]}' for e in ex]
    vals = [b['regex_last_buyer_number'], b['regex_candidates_logreg_ranker']['macro']] + [e['lb']['macro'] for e in ex]
    best = int(np.argmax(vals))
    cols = [MUTED, MUTED] + ['#9dc8f7'] * len(ex)
    cols[best] = ACCENT
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={'width_ratios': [1.25, 1]})
    hbar(a1, labels, vals, cols, lambda v: f'{v:.3f}', xmax=1.08)
    a1.set_xlabel('макро-F1')
    a1.set_title('Макро-F1: базовые решения (val) и посылки (тест)')

    x = np.arange(len(ex))
    ends = []
    for v in ['Goods', 'Transport', 'Realty', 'Services']:
        ys = [e['lb'][v] for e in ex]
        a2.plot(x, ys, color=VCOL[v], lw=2, marker='o', ms=7, mec='white', mew=1.5, label=VRU[v])
        ends.append([ys[-1], VRU[v], 'normal'])
    a2.plot(x, [e['lb']['macro'] for e in ex], color=INK, lw=2.2, ls='--', marker='o', ms=7, mec='white', mew=1.5, label='Макро-F1')
    ends.append([ex[-1]['lb']['macro'], 'Макро', 'bold'])
    ends.sort(key=lambda t: t[0])                       # раздвигаем подписи, чтобы не налезали
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.0075)
    for yv, name, wt in ends:
        a2.text(x[-1] + 0.15, yv, name, va='center', color=INK, fontsize=10, fontweight=wt)
    a2.set_xticks(x, [e['short'] for e in ex])
    a2.set_xlim(-0.25, len(ex) - 1 + 1.05)
    a2.set_ylim(0.77, 0.955)
    a2.set_ylabel('F1 на тесте')
    a2.set_title('F1 по вертикалям на тесте')
    save(fig, 'fig1_progress.png', 'Основной прирост дала вторая модель (XLM-R), сиды и LLM в пределах шума')


# 2. EDA
def fig_eda():
    loc = S['target_location_train']
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw={'width_ratios': [1, 1.15]})
    labels = ['Только в сообщениях\nпокупателя', 'И у покупателя,\nи у продавца', 'Только у продавца', 'Не найдена в тексте']
    vals = [loc['buyer_only'], loc['both'], loc['seller_only'], loc['not_found']]
    tot = sum(vals)
    hbar(a1, labels, vals, [ACCENT, '#9dc8f7', MUTED, MUTED], lambda v: f'{v:,}'.replace(',', '\u2009') + f'  ({v / tot:.1%})', xmax=8200)
    a1.set_xlabel('диалогов с ценой (train)')
    a1.set_title('Где в диалоге встречается эталонная цена')

    verts = ['Goods', 'Transport', 'Realty', 'Services']
    x = np.arange(len(verts)); w = 0.36
    for k, (split, col) in enumerate([('train', '#257de0'), ('val', '#f47230')]):
        ys = [S['none_share'][split][v] for v in verts]
        a2.bar(x + (k - 0.5) * w, ys, width=w, color=col, edgecolor='white', linewidth=2, label=split)
        for xi, yv in zip(x + (k - 0.5) * w, ys):
            a2.text(xi, yv + 0.015, f'{yv:.0%}', ha='center', va='bottom', fontsize=9.5, color=INK)
    a2.set_xticks(x, [VRU[v] for v in verts])
    a2.set_ylim(0, 1.05)
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a2.set_ylabel('доля диалогов без цены (NONE)')
    a2.grid(axis='x', visible=False)
    a2.legend(frameon=False, loc='upper left')
    a2.set_title('Доля NONE по вертикалям: в «Услугах» цен почти нет')
    save(fig, 'fig2_eda.png', 'Эталонная цена почти всегда стоит в сообщениях покупателя')


# 3. кривая обучения пилота
def fig_learning():
    p = R['pilot_epochs']
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    a1.plot(p['epoch'], p['train_loss'], color=ACCENT, lw=2, marker='o', ms=7, mec='white', mew=1.5)
    for e, v in zip(p['epoch'], p['train_loss']):
        a1.text(e, v + 0.015, f'{v:.3f}', ha='center', va='bottom', fontsize=9.5)
    a1.set_xticks(p['epoch']); a1.set_xlabel('эпоха'); a1.set_ylabel('loss')
    a1.set_ylim(0, 0.37); a1.set_xlim(0.7, 3.3); a1.set_title('Train loss')
    a2.plot(p['epoch'], p['val_macro_f1_thr0'], color=ACCENT, lw=2, marker='o', ms=7, mec='white', mew=1.5)
    for e, v in zip(p['epoch'], p['val_macro_f1_thr0']):
        a2.text(e, v + 0.002, f'{v:.4f}', ha='center', va='bottom', fontsize=9.5)
    a2.axhline(R['baselines_val']['regex_candidates_logreg_ranker']['macro'], color=MUTED, lw=1.5, ls='--')
    a2.text(0.75, 0.745, 'CPU-бейзлайн 0.742', color=INK2, fontsize=9.5, va='bottom')
    a2.set_xticks(p['epoch']); a2.set_xlabel('эпоха'); a2.set_ylabel('макро-F1 на val')
    a2.set_ylim(0.72, 0.9); a2.set_xlim(0.7, 3.3); a2.set_title('Макро-F1 на val (порог 0)')
    save(fig, 'fig3_learning_curve.png', 'Пилот ruRoBERTa-large: 3 эпохи по ~13 минут на 2×T4, рост к концу замедляется')


# 4. анализ ошибок
def fig_errors():
    e = S['val_errors_pilot']
    order = ['лишняя цена (FP)', 'пропуск цены (FN)', 'другое предложение покупателя', 'то же число, другая запись',
             'граница спана', 'другое']
    labels = ['Лишняя цена\n(эталон NONE)', 'Пропуск цены\n(предсказан NONE)', 'Выбрано другое\nпредложение покупателя',
              'То же число,\nдругая запись', 'Граница спана', 'Прочее']
    vals = [e.get(k, 0) for k in order]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={'width_ratios': [1.2, 1]})
    hbar(a1, labels, vals, [ACCENT] * 3 + ['#9dc8f7'] * 3, lambda v: str(v), xmax=58)
    a1.set_xlabel(f'ошибок на val (всего {sum(vals)} из {S["sizes"]["val"]:,} диалогов)'.replace(',', '\u2009'))
    a1.set_title('Типы ошибок пилотной модели на val')

    w = S['which_offer_train_val']
    keys, names = ['first', 'middle', 'last'], ['Первое', 'Среднее', 'Последнее']
    tot = sum(w[k] for k in keys)
    ys = [w[k] / tot for k in keys]
    a2.bar(names, ys, width=0.55, color=[MUTED, MUTED, ACCENT], edgecolor='white', linewidth=2)
    for n, yv, k in zip(names, ys, keys):
        a2.text(n, yv + 0.012, f'{yv:.0%}  ({w[k]:,})'.replace(',', '\u2009'), ha='center', va='bottom', fontsize=10)
    a2.set_ylim(0, 0.68)
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a2.grid(axis='x', visible=False)
    a2.set_ylabel(f'доля диалогов (n = {tot:,})'.replace(',', '\u2009'))
    a2.set_title('Какое из чисел покупателя выбирает разметка')
    save(fig, 'fig4_errors.png', 'Основные ошибки смысловые: «предлагает ли покупатель цену» и «какую»')


# 5. уверенность модели и пороги
def fig_margins():
    m = S['val_margins_pilot']
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw={'width_ratios': [1.5, 1]})
    rng = np.random.default_rng(0)
    groups = [('верная цена', ACCENT, 'Верная цена'), ('ошибка', '#f47230', 'Лишняя или\nне та цена'), ('пропуск', '#00b894', 'Пропуск цены')]
    for k, (key, col, lab) in enumerate(groups):
        vals = np.array(m[key]); yk = len(groups) - 1 - k
        a1.scatter(vals, yk + rng.uniform(-0.28, 0.28, len(vals)), s=9, color=col, alpha=0.45, linewidths=0)
        near = np.mean(np.abs(vals) < 3)
        a1.text(41, yk, f'n = {len(vals):,}'.replace(',', '\u2009') + f'\n|margin| < 3: {near:.0%}', va='center', fontsize=9.5, color=INK)
    a1.axvline(0, color=INK, lw=1.2, ls='--')
    a1.text(0.6, 2.47, 'порог 0', fontsize=9.5, color=INK)
    a1.set_yticks(range(len(groups)), [g[2] for g in groups][::-1])
    a1.tick_params(axis='y', length=0)
    a1.grid(axis='y', visible=False)
    a1.set_xlim(-35, 55); a1.set_ylim(-0.6, 2.6)
    a1.set_xlabel('margin = скор лучшего спана − скор «нет ответа» (логиты)')
    a1.set_title('Модель ошибается уверенно: почти все ошибки далеко от порога')

    t = R['pilot_thresholds_honest']
    names = list(t)
    ys = [t[k][0] for k in names]; es = [t[k][1] for k in names]
    x = np.arange(len(names))
    a2.errorbar(x, ys, yerr=es, fmt='o', color=ACCENT, ms=8, mec='white', mew=1.5, ecolor=MUTED, elinewidth=2, capsize=5)
    for xi, yv in zip(x, ys):
        a2.text(xi + 0.08, yv, f'{yv:.4f}', va='center', fontsize=10)
    a2.set_xticks(x, ['порог 0', 'общий\nподобранный', 'свой для\nкаждой вертикали'])
    a2.set_xlim(-0.5, len(names) - 0.4)
    a2.set_ylim(0.85, 0.91)
    a2.set_ylabel('макро-F1 (честная оценка ± std)')
    a2.grid(axis='x', visible=False)
    a2.set_title('Подбор порога не помогает')
    save(fig, 'fig5_margins_thresholds.png', 'Пороги «цена / NONE» почти не влияют на результат')


if __name__ == '__main__':
    fig_progress(); fig_eda(); fig_learning(); fig_errors(); fig_margins()
