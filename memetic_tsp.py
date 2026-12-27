"""
Improved TSP solver: a memetic (GA + local search) algorithm.

Improvements over almayor/genetic-tsp (MIT, (c) 2020 Alexander Mayorov):
  1. Integer-permutation representation + pre-computed NumPy distance matrix
     (no Python City objects, no repeated sqrt calls).
  2. Vectorised tour-length evaluation for the whole population at once.
  3. Proper Order Crossover (OX1) with an O(n) boolean mask instead of the
     O(n^2) `city not in child_cities` list scan.
  4. Mutation operators (inversion + double-bridge) -- the original has NONE,
     so it cannot introduce new edges once the population converges.
  5. Tournament selection instead of uniform sampling from the top 30%.
  6. Greedy nearest-neighbour seeding of part of the initial population.
  7. Vectorised 2-opt local search applied to every child (memetic GA).
  8. Or-opt segment moves for final polishing.
  9. Duplicate-tour removal, early stopping and a fixed random seed.
"""
import time
import numpy as np


# ----------------------------------------------------------------------------
# Distances and tour length
# ----------------------------------------------------------------------------
def distance_matrix(xy, rounding=False):
    """Full pairwise Euclidean distance matrix (vectorised)."""
    xy = np.asarray(xy, dtype=float)
    diff = xy[:, None, :] - xy[None, :, :]
    D = np.sqrt((diff ** 2).sum(-1))
    if rounding:                      # TSPLIB EUC_2D convention (nint)
        D = np.floor(D + 0.5)
    return D


def tour_length(tour, D):
    return float(D[tour, np.roll(tour, -1)].sum())


def population_lengths(pop, D):
    """Tour length of every row of a (P, n) permutation matrix in one call."""
    return D[pop, np.roll(pop, -1, axis=1)].sum(axis=1)


# ----------------------------------------------------------------------------
# Construction heuristic
# ----------------------------------------------------------------------------
def nearest_neighbour(D, start=0):
    n = len(D)
    visited = np.zeros(n, dtype=bool)
    tour = np.empty(n, dtype=int)
    tour[0] = start
    visited[start] = True
    for k in range(1, n):
        d = np.where(visited, np.inf, D[tour[k - 1]])
        tour[k] = int(np.argmin(d))
        visited[tour[k]] = True
    return tour


# ----------------------------------------------------------------------------
# Local search
# ----------------------------------------------------------------------------
def two_opt(tour, D, max_iter=10_000):
    """Best-improvement 2-opt, every candidate move evaluated with NumPy.

    Reversing tour[i+1 .. j] replaces edges (a_i, a_i+1) and (a_j, a_j+1)
    with (a_i, a_j) and (a_i+1, a_j+1).  All O(n^2) deltas are computed in
    one matrix operation and the best one is applied.
    """
    tour = np.array(tour, dtype=int)
    n = len(tour)
    if n < 4:
        return tour
    for _ in range(max_iter):
        a = tour
        b = np.roll(tour, -1)
        dab = D[a, b]
        delta = (D[a[:, None], a[None, :]] + D[b[:, None], b[None, :]]
                 - dab[:, None] - dab[None, :])
        delta = np.triu(delta, 2)
        delta[0, n - 1] = 0.0             # these two edges are adjacent
        k = int(np.argmin(delta))
        i, j = divmod(k, n)
        if delta[i, j] >= -1e-10:
            break
        tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1]
    return tour


def or_opt(tour, D):
    """Move segments of 1-3 consecutive cities to a better position."""
    tour = list(tour)
    n = len(tour)
    improved = True
    while improved:
        improved = False
        for seg_len in (1, 2, 3):
            for i in range(n):
                if i + seg_len > n:
                    break
                seg = tour[i:i + seg_len]
                prev_c = tour[i - 1]
                next_c = tour[(i + seg_len) % n]
                remove_gain = (D[prev_c, seg[0]] + D[seg[-1], next_c]
                               - D[prev_c, next_c])
                rest = tour[:i] + tour[i + seg_len:]
                m = len(rest)
                r = np.array(rest)
                r_next = np.roll(r, -1)
                # insert forwards or reversed between rest[k] and rest[k+1]
                ins_f = D[r, seg[0]] + D[seg[-1], r_next] - D[r, r_next]
                ins_r = D[r, seg[-1]] + D[seg[0], r_next] - D[r, r_next]
                kf, kr = int(np.argmin(ins_f)), int(np.argmin(ins_r))
                best_k, rev, cost = (kf, False, ins_f[kf]) if ins_f[kf] <= ins_r[kr] \
                    else (kr, True, ins_r[kr])
                if cost < remove_gain - 1e-10:
                    s = seg[::-1] if rev else seg
                    tour = rest[:best_k + 1] + s + rest[best_k + 1:]
                    improved = True
                    break
            if improved:
                break
    return np.array(tour, dtype=int)


# ----------------------------------------------------------------------------
# Genetic operators
# ----------------------------------------------------------------------------
def order_crossover(p1, p2, rng):
    """OX1: copy a slice from parent 1, fill the rest in parent-2 order."""
    n = len(p1)
    i, j = sorted(rng.choice(n, 2, replace=False))
    child = np.full(n, -1, dtype=int)
    child[i:j + 1] = p1[i:j + 1]
    used = np.zeros(n, dtype=bool)
    used[p1[i:j + 1]] = True                  # O(1) membership test
    fill = p2[~used[p2]]
    child[np.r_[j + 1:n, 0:i]] = fill
    return child


def inversion_mutation(t, rng):
    i, j = sorted(rng.choice(len(t), 2, replace=False))
    t = t.copy()
    t[i:j + 1] = t[i:j + 1][::-1]
    return t


def double_bridge(t, rng):
    """Classic 4-opt 'kick' that 2-opt cannot undo easily."""
    n = len(t)
    a, b, c = sorted(rng.choice(np.arange(1, n), 3, replace=False))
    return np.concatenate([t[:a], t[c:], t[b:c], t[a:b]])


def tournament(pop, fit, k, rng):
    idx = rng.choice(len(pop), k, replace=False)
    return pop[idx[np.argmin(fit[idx])]]


# ----------------------------------------------------------------------------
# Memetic GA
# ----------------------------------------------------------------------------
def memetic_ga(D, pop_size=40, generations=150, tournament_k=3,
               p_mut=0.3, elite=2, patience=40, seed=0, verbose=False):
    rng = np.random.default_rng(seed)
    n = len(D)
    t0 = time.perf_counter()

    # --- initial population: some NN tours, the rest random; all 2-opted
    pop = []
    for s in rng.choice(n, min(n, pop_size // 4), replace=False):
        pop.append(two_opt(nearest_neighbour(D, int(s)), D))
    while len(pop) < pop_size:
        pop.append(two_opt(rng.permutation(n), D))
    pop = np.array(pop)
    fit = population_lengths(pop, D)

    history = [float(fit.min())]
    best_t, best_len = pop[np.argmin(fit)].copy(), float(fit.min())
    stall = 0
    for g in range(generations):
        order = np.argsort(fit)
        new = [pop[i] for i in order[:elite]]          # elitism
        seen = {tuple(np.roll(t, -int(np.argmin(t)))) for t in new}
        while len(new) < pop_size:
            p1 = tournament(pop, fit, tournament_k, rng)
            p2 = tournament(pop, fit, tournament_k, rng)
            child = order_crossover(p1, p2, rng)
            if rng.random() < p_mut:
                child = (double_bridge(child, rng) if rng.random() < 0.5
                         else inversion_mutation(child, rng))
            child = two_opt(child, D)
            key = tuple(np.roll(child, -int(np.argmin(child))))
            if key in seen:                               # keep diversity
                child = two_opt(double_bridge(child, rng), D)
                key = tuple(np.roll(child, -int(np.argmin(child))))
            seen.add(key)
            new.append(child)
        pop = np.array(new)
        fit = population_lengths(pop, D)
        gbest = float(fit.min())
        history.append(gbest)
        if gbest < best_len - 1e-9:
            best_len, best_t, stall = gbest, pop[np.argmin(fit)].copy(), 0
        else:
            stall += 1
        if verbose and g % 10 == 0:
            print(f"gen {g:4d}  best {best_len:.2f}")
        if stall >= patience:
            break

    best_t = or_opt(best_t, D)                         # final polishing
    best_t = two_opt(best_t, D)
    best_len = tour_length(best_t, D)
    history.append(best_len)
    return best_t, best_len, history, time.perf_counter() - t0


# ----------------------------------------------------------------------------
# Exact solver (for validation on small instances)
# ----------------------------------------------------------------------------
def held_karp(D):
    """Exact dynamic programme, O(n^2 2^n). Practical up to n ~ 15."""
    n = len(D)
    FULL = 1 << (n - 1)
    INF = float("inf")
    dp = np.full((FULL, n - 1), INF)
    parent = np.full((FULL, n - 1), -1, dtype=int)
    for k in range(n - 1):
        dp[1 << k, k] = D[0, k + 1]
    for mask in range(1, FULL):
        for last in range(n - 1):
            if not (mask >> last) & 1 or dp[mask, last] == INF:
                continue
            base = dp[mask, last]
            for nxt in range(n - 1):
                if (mask >> nxt) & 1:
                    continue
                nm = mask | (1 << nxt)
                c = base + D[last + 1, nxt + 1]
                if c < dp[nm, nxt]:
                    dp[nm, nxt] = c
                    parent[nm, nxt] = last
    final = dp[FULL - 1] + D[1:, 0]
    last = int(np.argmin(final))
    best = float(final[last])
    tour, mask = [], FULL - 1
    while last != -1:
        tour.append(last + 1)
        prev = parent[mask, last]
        mask ^= (1 << last)
        last = prev
    return np.array([0] + tour[::-1]), best


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    D = distance_matrix(rng.integers(0, 201, size=(50, 2)))
    tour, length, history, seconds = memetic_ga(D, seed=0)
    print(f"50 random cities: tour length {length:.1f} in {seconds:.2f} s")
    print("visiting order:", tour.tolist())
