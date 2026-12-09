"""Збирає notebooks/01_data_loading_and_dropout.ipynb (запускати з кореня репо)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md(r"""
# Пункт 1. Генерація даних, завантаження UA-DETRAC та протокол дропауту

**Мета.** Підготувати дані, на яких далі порівнюватимемо методи реконструкції траєкторії
bounding box: щільний розв'язок (Dense reference), **блочний Холецький** (пункт 2) та **KF/RTS** (пункт 3).

**Постановка.** На кожному кадрі $t = 0,\dots,T-1$ об'єкт описується вектором
$$z_t = [c_x,\ c_y,\ w,\ h]^\top \in \mathbb{R}^4 ,$$
а вся траєкторія — стекованим вектором $x = [z_0; z_1; \dots; z_{T-1}] \in \mathbb{R}^{4T}$.

Детектор повертає зашумлені вимірювання лише на частині кадрів:
$$y_{\text{obs}} = H x + e,\qquad e \sim \mathcal N(0, R),\quad R = \operatorname{diag}(\sigma_x^2,\sigma_y^2,\sigma_w^2,\sigma_h^2),$$
де $H$ — вибірка рядків одиничної матриці $I_{4T}$ для спостережених кадрів.

**Що робимо в цьому ноутбуці:**
1. Синтетичний генератор траєкторій (модель постійної швидкості).
2. Дві моделі пропусків з **однаковим відсотком**, але різною структурою: *random* та *bursty*.
3. Шум детекцій по $x, y, w, h$.
4. Протокол: GT → епізод (маска + зашумлені спостереження), відтворюваний за seed.
5. Інтерфейс $x \leftrightarrow (T,4)$ та оператор $H$ для пунктів 2–3.
6. Завантажувач UA-DETRAC.
7. Збір benchmark-датасету і **дашборд** для його аналізу.
""")

code(r"""
import os, sys, json
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath('..'))   # корінь репозиторію
import bboxrecon as br
from bboxrecon import detrac
from bboxrecon.dashboard import plot_overview, build_html_dashboard, summary_table

plt.rcParams.update({'figure.dpi': 110, 'axes.grid': True, 'grid.alpha': .3})
DATA = os.path.abspath('../data'); os.makedirs(DATA, exist_ok=True)
print('bboxrecon', br.__version__)
""")

md(r"""
## 1. Синтетичний генератор траєкторій

Кожна координата $k \in \{c_x, c_y, w, h\}$ еволюціонує незалежно за моделлю **постійної швидкості (CV)**
з білим шумом прискорення:
$$
s_{t+1} = F s_t + q_t,\quad s_t = \begin{bmatrix} p_t \\ v_t \end{bmatrix},\quad
F = \begin{bmatrix} 1 & \Delta t \\ 0 & 1 \end{bmatrix},\quad
Q = \sigma_a^2 \begin{bmatrix} \Delta t^3/3 & \Delta t^2/2 \\ \Delta t^2/2 & \Delta t \end{bmatrix}.
$$

Чому саме так: ця ж модель задає апріор у KF/RTS, а в задачі найменших квадратів дає
**блочно-тридіагональну** матрицю точності — саме її ми й факторизуємо блочним Холецьким у пункті 2.
Тож синтетика дає «ідеальний» випадок, коли модель точно відповідає даним.

Розміри $w, h$ обрізаються знизу (`min_size`), щоб bbox не мав від'ємного розміру.
""")

code(r"""
cfg = br.SyntheticConfig(T=200, seed=42)
print(cfg)
gt, vel = br.generate_track(cfg)
print('gt shape:', gt.shape)

fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
ax[0].plot(gt[:, 0], gt[:, 1]); ax[0].invert_yaxis(); ax[0].set(title='Траєкторія центру', xlabel='cx', ylabel='cy')
ax[1].plot(gt[:, 2], label='w'); ax[1].plot(gt[:, 3], label='h'); ax[1].set(title='Розмір bbox', xlabel='t'); ax[1].legend()
ax[2].plot(vel); ax[2].set(title='Швидкості', xlabel='t'); ax[2].legend(['vx','vy','vw','vh'])
plt.tight_layout()
""")

md(r"""
Згенеруємо кілька треків, щоб побачити різноманіття (усе відтворюється від `seed`):
""")

code(r"""
tracks = br.generate_tracks(br.SyntheticConfig(T=200, seed=0), n=8)
fig, ax = plt.subplots(figsize=(8, 4.5))
for g in tracks:
    ax.plot(g[:, 0], g[:, 1]); ax.plot(*g[0, :2], 'ko', ms=3)
ax.invert_yaxis(); ax.set(title='8 синтетичних траєкторій (• — старт)', xlabel='cx', ylabel='cy', xlim=(0, 960), ylim=(540, 0))
""")

md(r"""
## 2. Моделі пропусків (dropout)

Маска $m \in \{0,1\}^T$: $m_t = 1$ — кадр спостерігається, $m_t = 0$ — детекція пропущена.
Параметр **`missing_rate` $p$** — очікувана частка пропущених кадрів.

### 2.1 Random (i.i.d. Бернуллі)
$$P(m_t = 0) = p \quad\text{незалежно для кожного } t.$$
Пропуски короткі, розкидані рівномірно; середня довжина серії $= 1/(1-p)$.

### 2.2 Bursty (ланцюг Гілберта–Елліотта)
Двостанова марковська модель: GOOD (детекція є) ↔ BAD (пропуск).
$$P(\text{GOOD}\to\text{BAD}) = a,\qquad P(\text{BAD}\to\text{GOOD}) = b = \frac{1}{L},$$
де $L$ — **середня довжина серії пропусків** (`mean_burst`). Стаціонарна частка пропусків
$$\pi_{\text{BAD}} = \frac{a}{a+b} = p \;\Rightarrow\; a = \frac{p\,b}{1-p}.$$
Отже ми підбираємо $a$ так, щоб **відсоток пропусків був той самий, що й у random**, а відрізнялась лише структура —
довгі «дірки» (оклюзія, вихід за кадр, збій детектора). Це чесне порівняння: складність задає не кількість, а розташування пропусків.

`keep_endpoints=True` — перший і останній кадри завжди спостерігаються (якір для інтерполяції, без екстраполяції).
""")

code(r"""
rng = np.random.default_rng(0)
T, p = 200, 0.3
m_rand  = br.random_dropout(T, p, rng)
m_burst = br.bursty_dropout(T, p, mean_burst=8, rng=rng)

fig, ax = plt.subplots(2, 1, figsize=(14, 2.4), sharex=True)
for a, m, name in zip(ax, [m_rand, m_burst], ['random', 'bursty (L=8)']):
    a.imshow(m[None, :], aspect='auto', cmap='RdYlGn', vmin=0, vmax=1, interpolation='nearest')
    a.set_yticks([]); a.set_ylabel(name, rotation=0, ha='right', va='center'); a.grid(False)
ax[-1].set_xlabel('кадр t  (червоне — пропуск)')
plt.tight_layout()
print('random:', br.mask_stats(m_rand)); print('bursty:', br.mask_stats(m_burst))
""")

md(r"""
### 2.3 Емпірична перевірка

Перевіримо на довгих масках, що фактичний % пропусків збігається з цільовим, а середня довжина серії в bursty $\approx L$.
""")

code(r"""
rng = np.random.default_rng(1)
rows = []
for p in [0.1, 0.2, 0.3, 0.4, 0.5]:
    r = br.mask_stats(br.random_dropout(100_000, p, rng, keep_endpoints=False))
    b = br.mask_stats(br.bursty_dropout(100_000, p, 8, rng, keep_endpoints=False))
    rows.append((p, r['missing_rate'], r['mean_burst'], 1/(1-p), b['missing_rate'], b['mean_burst']))
print(f"{'p':>4} | {'random %':>9} {'серія':>6} {'теор.':>6} | {'bursty %':>9} {'серія':>6} (теор. 8)")
for p, rr, rb, rt, br_, bb in rows:
    print(f"{p:>4} | {rr:>9.3f} {rb:>6.2f} {rt:>6.2f} | {br_:>9.3f} {bb:>6.2f}")
""")

code(r"""
rng = np.random.default_rng(2)
bl_r = br.burst_lengths(br.random_dropout(100_000, .3, rng, False))
bl_b = br.burst_lengths(br.bursty_dropout(100_000, .3, 8, rng, False))
bins = np.arange(1, 50) - .5
plt.figure(figsize=(8, 3.5))
plt.hist(bl_r, bins, density=True, alpha=.6, label=f'random (сер. {bl_r.mean():.2f})')
plt.hist(bl_b, bins, density=True, alpha=.6, label=f'bursty L=8 (сер. {bl_b.mean():.2f})')
plt.yscale('log'); plt.xlabel('довжина серії пропусків'); plt.title('Обидва режими: 30% пропусків'); plt.legend();
""")

md(r"""
## 3. Шум детекцій

До спостережених кадрів додаємо гаусівський шум
$$y_t = z_t + e_t,\quad e_t \sim \mathcal N\big(0,\ \operatorname{diag}(\sigma_x^2, \sigma_y^2, \sigma_w^2, \sigma_h^2)\big).$$

* **Абсолютний** режим: $\sigma$ у пікселях (за замовчуванням `(2, 2, 3, 3)` — розмір детектор зазвичай оцінює гірше, ніж центр).
* **Відносний** (`relative_wh=True`): $\sigma_x, \sigma_w$ — частки від $w$, $\sigma_y, \sigma_h$ — від $h$
  (реалістичніше для DETRAC, де розміри авто відрізняються в рази).

Ця ж $R$ потім входить у KF та у вагову матрицю задачі найменших квадратів.
""")

code(r"""
rng = np.random.default_rng(3)
y_abs = br.add_measurement_noise(gt, (2, 2, 3, 3), rng)
y_rel = br.add_measurement_noise(gt, (0.03, 0.03, 0.05, 0.05), rng, relative_wh=True)
print('емпіричне σ (абс.):', (y_abs - gt).std(0).round(2))
print('емпіричне σ (відн.):', (y_rel - gt).std(0).round(2), ' ← залежить від розміру bbox')
""")

md(r"""
## 4. Протокол: GT → епізод

`apply_protocol(gt, DropoutConfig, seed)` повертає `Episode`:

| поле | форма | зміст |
|---|---|---|
| `gt` | $(T,4)$ | істина |
| `y` | $(T,4)$ | спостереження, **NaN** на пропущених кадрах |
| `mask` | $(T,)$ | True = спостерігається |
| `config`, `seed`, `stats` | | параметри та фактична статистика |

Детермінізм за `seed` гарантує, що Dense, Block Cholesky і KF/RTS отримають **ідентичні** входи.
""")

code(r"""
dcfg = br.DropoutConfig(mode='bursty', missing_rate=0.3, mean_burst=8, sigma=(2, 2, 3, 3))
ep = br.apply_protocol(gt, dcfg, seed=7)
print(ep.config); print(ep.stats)

t = np.arange(len(gt))
fig, axs = plt.subplots(2, 2, figsize=(14, 5.5), sharex=True)
for k, a in enumerate(axs.flat):
    a.plot(t, ep.gt[:, k], 'k-', lw=1, label='GT')
    a.plot(t, ep.y[:, k], '.', ms=3, label='y')
    for s in np.flatnonzero(~ep.mask): a.axvspan(s-.5, s+.5, color='r', alpha=.12, lw=0)
    a.set_title(['cx', 'cy', 'w', 'h'][k])
axs[0, 0].legend(); plt.tight_layout()
""")

md(r"""
## 5. Інтерфейс для пунктів 2–3: вектор $x \in \mathbb R^{4T}$ та оператор $H$

Порядок стекування: координата $k$ кадру $t$ має індекс $4t + k$.
$H \in \{0,1\}^{4 n_{\text{obs}} \times 4T}$ — рядки $I_{4T}$ для спостережених кадрів, тож
$$H^\top R^{-1} H = \operatorname{blkdiag}\big(m_t R^{-1}\big)_{t=0}^{T-1}$$
— **блочно-діагональна**, і після додавання апріору CV (блочно-тридіагонального) нормальна матриця
$$A = H^\top R^{-1} H + D^\top Q^{-1} D$$
лишається блочно-тридіагональною з блоками $4\times4$ (або $8\times8$ з урахуванням швидкостей).
Звідси вибір між dense-розв'язком $O(T^3)$ / пам'ять $O(T^2)$ та блочним Холецьким $O(T)$.
""")

code(r"""
x = br.stack(ep.gt)
H = br.selection_matrix(ep.mask)               # scipy.sparse
y_obs = br.stack(ep.y[ep.mask])
print('x:', x.shape, ' H:', H.shape, ' nnz(H) =', H.nnz)
print('‖H x − y_obs‖ / √m =', np.linalg.norm(H @ x - y_obs) / np.sqrt(len(y_obs)), '(≈ σ шуму)')

small = br.apply_protocol(gt[:20], dcfg, seed=1)
Hs = br.selection_matrix(small.mask, sparse=False)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.4))
ax[0].spy(Hs, markersize=2); ax[0].set_title(f'H для T=20 ({Hs.shape[0]}×{Hs.shape[1]})')
ax[1].spy(Hs.T @ Hs, markersize=2); ax[1].set_title('HᵀH — блочно-діагональна (нулі = пропуски)')
for a in ax: a.grid(False)
plt.tight_layout()

for T_ in [200, 1000, 5000]:
    n = 4 * T_
    print(f'T={T_:>5}: dense 4T×4T = {n*n*8/2**20:>8.1f} MiB  |  блочно-тридіаг. = {T_*3*16*8/2**10:>7.1f} KiB')
""")

md(r"""
## 6. Завантажувач UA-DETRAC

Датасет: [kaggle.com/datasets/bratjay/ua-detrac-orig](https://www.kaggle.com/datasets/bratjay/ua-detrac-orig).
Анотації — XML на кожну послідовність (`MVI_xxxxx.xml`), у кожному кадрі список цілей з
`<box left top width height>` та атрибутами (`vehicle_type`, `truncation_ratio`, ...).

Кроки завантажувача (`bboxrecon/detrac.py`):
1. `download()` — через `kagglehub` (потрібен `~/.kaggle/kaggle.json`), або вкажіть локальну теку в `DETRAC_ROOT`.
2. `parse_sequence(xml)` — збирає треки за `target id`, переводить top-left → **центр**: $c_x = \text{left} + w/2$.
3. Треки DETRAC мають **власні** пропуски (оклюзія). Щоб GT був повним, беремо `longest_contiguous()` —
   найдовший відрізок без природних пропусків, і вже на ньому застосовуємо **наш** протокол.
4. Фільтр за довжиною `min_len`.

Якщо датасет недоступний, клітинки нижче використають маленьку тестову фікстуру з `tests/fixtures`, щоб ноутбук виконувався повністю.
""")

code(r"""
DETRAC_ROOT = os.environ.get('DETRAC_ROOT')
if DETRAC_ROOT is None:
    try:
        DETRAC_ROOT = detrac.download()
    except Exception as exc:
        print('kagglehub недоступний:', type(exc).__name__, '— використовую тестову фікстуру')
        DETRAC_ROOT = os.path.abspath('../tests/fixtures')
USING_FIXTURE = DETRAC_ROOT.endswith('fixtures')
print('DETRAC_ROOT =', DETRAC_ROOT)
xmls = detrac.find_annotation_files(DETRAC_ROOT)
print(len(xmls), 'XML-файлів, напр.:', [os.path.basename(f) for f in xmls[:5]])
""")

code(r"""
seq = detrac.parse_sequence(xmls[0])
tid, tr = next(iter(seq.items()))
print(f'{tr.sequence}: {len(seq)} цілей; трек {tid}: тип={tr.vehicle_type}, кадрів={tr.frames.size}, span={tr.span}')
gt_dense, native = tr.to_dense()
print('природні пропуски в треку:', int((~native).sum()), '| найдовший суцільний відрізок:', tr.longest_contiguous().frames.size)
""")

code(r"""
MIN_LEN = 3 if USING_FIXTURE else 100
det_tracks = detrac.load_tracks(DETRAC_ROOT, min_len=MIN_LEN, max_tracks=50)
print(json.dumps(detrac.dataset_summary(det_tracks), ensure_ascii=False, indent=1))
""")

md(r"""
## 7. Збір benchmark-датасету

Сітка: **режим** × **% пропусків** × **seed** для кожного треку. Усе зберігається в один `.npz`
(епізоди різної довжини конкатенуються, межі — в `offsets`, параметри — JSON у `meta`).
Той самий результат дає CLI:
```bash
python scripts/make_dataset.py synthetic --n-tracks 20 --T 200 --out data/synthetic.npz
python scripts/make_dataset.py detrac --root <XML_DIR> --min-len 100 --max-tracks 50 --out data/detrac.npz
```
""")

code(r"""
GRID = dict(modes=('random', 'bursty'), rates=(0.1, 0.3, 0.5), sigmas=[(2, 2, 3, 3)], mean_burst=8, n_seeds=3)

syn_tracks = br.generate_tracks(br.SyntheticConfig(T=200, seed=0), n=20)
episodes = br.build_benchmark(syn_tracks, source='synthetic',
                              track_ids=[f'syn{i:03d}' for i in range(20)], **GRID)
if det_tracks:
    episodes += br.build_benchmark([t.boxes for t in det_tracks], source='detrac',
                                   track_ids=[f'{t.sequence}:{t.track_id}' for t in det_tracks],
                                   base_seed=10_000, **GRID)
path = os.path.join(DATA, 'benchmark.npz')
br.save_benchmark(episodes, path)
back = br.load_benchmark(path)
assert len(back) == len(episodes) and all(np.array_equal(a.mask, b.mask) for a, b in zip(episodes, back))
print(f'{len(episodes)} епізодів збережено → {path} ({os.path.getsize(path)/1024:.0f} KiB), round-trip OK')
""")

md(r"""
## 8. Дашборд для аналізу згенерованого датасету

**Що показує:**
* **Цільовий vs фактичний % пропусків** — чи протокол відтворює заданий $p$ (розкид bursty більший: серії довгі, тож при $T=200$ дисперсія частки вища).
* **Розподіл довжин серій** — головна відмінність режимів: random ≈ геометричний з середнім $1/(1-p)$, bursty — важкий хвіст до десятків кадрів.
* **Шум $y - \text{gt}$** — перевірка, що емпіричні $\sigma$ збігаються з заданими.
* **Найдовша дірка vs %** — фактор, який найбільше вплине на похибку реконструкції в пунктах 2–3.
* **Перегляд епізоду** — траєкторія, маска і часові ряди.

Статична версія (matplotlib):
""")

code(r"""
fig = plot_overview(episodes, episode_idx=next(i for i, e in enumerate(episodes) if e.config.mode == 'bursty' and e.config.missing_rate == 0.3))
""")

code(r"""
import pandas as pd
pd.DataFrame(summary_table(episodes)).round(3)
""")

md(r"""
Інтерактивна версія — самодостатній HTML (фільтри за джерелом/режимом/%, підказки при наведенні, вибір епізоду).
Відкрийте `data/benchmark_dashboard.html` у браузері або перегляньте нижче:
""")

code(r"""
from IPython.display import IFrame
html_path = build_html_dashboard(episodes, os.path.join(DATA, 'benchmark_dashboard.html'))
print(html_path)
IFrame(os.path.relpath(html_path), width='100%', height=900)
""")

md(r"""
## 9. Підсумок і що передаємо далі

* `data/benchmark.npz` — епізоди `(gt, y, mask, config, seed)` для синтетики та UA-DETRAC.
* `bboxrecon.stack / unstack / selection_matrix` — перехід до вектора $x\in\mathbb R^{4T}$ та оператора $H$.
* Синтетика генерується тією ж CV-моделлю, що й апріор KF ⇒ на ній можна **верифікувати** (S1), що Block Cholesky і KF/RTS дають однаковий результат (з точністю до машинного epsilon).
* Bursty-пропуски з тим самим % — стрес-тест: очікуємо, що похибка зростає з довжиною найдовшої дірки, а не лише з $p$.

**Метрики для пунктів 2–3** (пропозиція): RMSE по $c_x,c_y,w,h$ окремо на спостережених та пропущених кадрах, IoU реконструйованого bbox з GT, час і пам'ять.
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "notebooks/01_data_loading_and_dropout.ipynb")
print("ok")
