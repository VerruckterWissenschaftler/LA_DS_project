# Лабораторна з лінійної алгебри: реконструкція траєкторій bounding box

Порівняння методів відновлення траєкторії bbox $x \in \mathbb{R}^{4T}$ з пропущених і зашумлених детекцій:
**Dense reference**, **Block Cholesky** та **Kalman filter / RTS smoother**.

| Етап | Зміст | Статус |
|---|---|---|
| 1 | Синтетичний генератор, random/bursty dropout, завантажувач UA-DETRAC, протокол дропауту, дашборд | ✅ |
| 2 | Block Cholesky solver + dense reference | ⏳ |
| 3 | KF/RTS, верифікація S1, перші результати S2 на синтетиці | ⏳ |

## Структура

```
bboxrecon/
  synthetic.py     # CV-модель (constant velocity) для [cx, cy, w, h]
  dropout.py       # random (Бернуллі) та bursty (Гілберт–Елліотт) пропуски, шум
  protocol.py      # DropoutConfig, Episode, побудова/збереження benchmark (.npz)
  detrac.py        # парсер XML-анотацій UA-DETRAC, kagglehub-завантаження
  linalg_utils.py  # stack/unstack (T,4) <-> 4T, оператор спостереження H
  dashboard.py     # matplotlib-огляд + інтерактивний HTML-дашборд
scripts/
  make_dataset.py  # CLI: генерація датасету + дашборд
  build_notebook.py
notebooks/
  01_data_loading_and_dropout.ipynb   # покрокове пояснення етапу 1
tests/             # pytest + фікстура DETRAC XML
```

## Швидкий старт

```bash
pip install -r requirements.txt
pytest -q

# синтетичний датасет + дашборд
python scripts/make_dataset.py synthetic --n-tracks 20 --T 200 --out data/synthetic.npz

# UA-DETRAC (https://www.kaggle.com/datasets/bratjay/ua-detrac-orig)
#   варіант А: kaggle.json у ~/.kaggle  ->  --download
#   варіант Б: локальна тека з XML      ->  --root
python scripts/make_dataset.py detrac --download --min-len 100 --max-tracks 50 --out data/detrac.npz
```

Після запуску поруч із `.npz` з'являється `*_dashboard.html` — відкрийте у браузері.

## Параметри протоколу

| Параметр | CLI | Зміст |
|---|---|---|
| `mode` | `--modes random bursty` | структура пропусків |
| `missing_rate` | `--rates 0.1 0.3 0.5` | частка пропущених кадрів |
| `mean_burst` | `--mean-burst 8` | середня довжина серії пропусків (bursty) |
| `sigma` | `--sigma 2 2 3 3` | std шуму по cx, cy, w, h (пікс.) |
| `relative_wh` | `--relative-wh` | sigma як частка від w/h |
| `n_seeds` | `--n-seeds 3` | повторів на кожну конфігурацію |

Bursty-модель: $P(\text{GOOD}\to\text{BAD}) = a$, $P(\text{BAD}\to\text{GOOD}) = b = 1/L$, де $a = pb/(1-p)$.
Тож відсоток пропусків той самий, що й у random, а відрізняється лише структура.

## Формат датасету (`.npz`)

`gt`, `y` (NaN = пропуск), `mask` — конкатенація всіх епізодів; `offsets` — межі епізодів;
`meta` — JSON (config, seed, stats). Читання: `bboxrecon.load_benchmark(path)`.

```python
import bboxrecon as br
eps = br.load_benchmark("data/synthetic.npz")
e = eps[0]
x_true = br.stack(e.gt)                 # (4T,)
H = br.selection_matrix(e.mask)         # sparse, (4·n_obs, 4T)
y_obs = br.stack(e.y[e.mask])
```
