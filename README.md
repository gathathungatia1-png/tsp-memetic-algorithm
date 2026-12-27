# Memetic algorithm for the Travelling Salesperson Problem

Find the shortest round trip that visits every city once. This repository starts from an open-source genetic algorithm, measures where it loses time and quality, and builds a faster version that combines a genetic algorithm with local search (a *memetic* algorithm).

![Routes found by the original and the memetic algorithm](figures/tsp_routes_comparison.png)

## Results

| Instance | Original: length | Original: time | Memetic: mean length | Memetic: mean time | Speed-up |
|---|---|---|---|---|---|
| 25 random cities | 955.4 | 7.65 s | 955.4 | 0.84 s | 9× |
| 50 random cities | 1223.9 | 31.2 s | 1180.0 | 1.50 s | 21× |
| berlin52 (optimum 7542) | 8618 | 32.7 s | **7542** | 1.48 s | 22× |
| 100 random cities | 1658.2 | 379 s | 1546.7 | 2.68 s | 141× |

The memetic figures are means over 5 seeds. The original was run once per instance, with its plotting removed so that only the search is timed. Everything ran on one laptop (Intel Core i5-1135G7, Python 3.13), so expect different times elsewhere.

On five 11-city instances, both algorithms matched the exact optimum from Held-Karp dynamic programming.

## What changed

- Distances come from a precomputed NumPy matrix.
- Order crossover (OX1), tournament selection and elitism drive the genetic search.
- 2-opt and Or-opt local search improve the tours. The ablation shows this is what drives quality: on berlin52, every variant with 2-opt reached the optimum, while the variants without it ended 31–45 % above it.
- Some starting tours are seeded with the nearest-neighbour heuristic.
- The search stops early when it no longer improves.

## Run it

On Google Colab: **File → Upload notebook**, pick a notebook, then **Runtime → Run all**. The second notebook takes about 8 minutes because it re-runs the slow original for comparison; set `QUICK_MODE = True` to shorten it.

Locally:

```
pip install -r requirements.txt
python memetic_tsp.py
```

In your own code:

```python
from memetic_tsp import distance_matrix, memetic_ga

D = distance_matrix(coordinates)          # (n, 2) array of x, y
tour, length, history, seconds = memetic_ga(D, seed=0)
```

## Files

| Path | Contents |
|---|---|
| `01_original_genetic_algorithm.ipynb` | The original code, run and profiled |
| `02_memetic_algorithm.ipynb` | The memetic algorithm, benchmarks, exact check and ablation |
| `memetic_tsp.py` | The memetic algorithm as a module |
| `original/` | The original script and its licence |
| `figures/` | Plots and result tables (CSV) |

## Credits

The original genetic algorithm is [almayor/genetic-tsp](https://github.com/almayor/genetic-tsp), Copyright (c) 2020 Alexander Mayorov, MIT licence (see `original/LICENSE`). It is reproduced in `original/` and in the notebooks. The berlin52 instance comes from [TSPLIB](http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/).
