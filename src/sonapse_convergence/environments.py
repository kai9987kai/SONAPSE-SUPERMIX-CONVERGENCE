"""Procedural variable-size environments with held-out layout families.

World state = (grid, agent). Grid classes: 0 floor, 1 wall, 2 resource, 3 hazard.
Everything outside the generated shape (inside the fixed NxN canvas) is wall, so
environment *size* and *shape* vary even though tensors are fixed-size.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

N = 10  # canvas size
FLOOR, WALL, RES, HAZ = 0, 1, 2, 3
MOVES = np.array([(-1, 0), (1, 0), (0, -1), (0, 1)])  # up, down, left, right
N_ACTIONS = 4
FAMILIES = ("rect", "circle", "blobs", "maze")
TRAIN_FAMILIES = ("rect", "circle", "blobs")
HOLDOUT_FAMILY = "maze"


@dataclass(frozen=True)
class State:
    grid: np.ndarray = field(compare=False)
    agent: tuple
    family: str
    seed: int
    size: int

    def key(self) -> bytes:
        return self.grid.tobytes() + bytes(self.agent)

    def layout_key(self) -> bytes:
        return self.grid.tobytes()

    def with_agent(self, agent) -> "State":
        return replace(self, agent=(int(agent[0]), int(agent[1])))


def _smooth(m: np.ndarray) -> np.ndarray:
    p = np.pad(m.astype(int), 1)
    s = sum(p[i:i + N, j:j + N] for i in range(3) for j in range(3))
    return s >= 5


def _floor_mask(family: str, n: int, rng: np.random.Generator) -> np.ndarray:
    f = np.zeros((N, N), bool)
    if family == "rect":
        f[:n, :n] = True
        f &= ~(rng.random((N, N)) < 0.06)
    elif family == "circle":
        yy, xx = np.mgrid[:N, :N]
        c = (n - 1) / 2
        f = ((yy - c) ** 2 + (xx - c) ** 2) <= (n / 2) ** 2
        f &= ~(rng.random((N, N)) < 0.04)
    elif family == "blobs":
        m = np.zeros((N, N), bool)
        m[:n, :n] = rng.random((n, n)) < 0.62
        m = _smooth(_smooth(m))
        m[n:, :] = False
        m[:, n:] = False
        f = m
    elif family == "maze":
        n = n | 1  # odd
        f = np.zeros((N, N), bool)
        stack = [(1, 1)]
        f[1, 1] = True
        while stack:
            r, c = stack[-1]
            nb = [(r + dr, c + dc, dr, dc) for dr, dc in ((-2, 0), (2, 0), (0, -2), (0, 2))
                  if 0 < r + dr < n - 1 and 0 < c + dc < n - 1 and not f[r + dr, c + dc]]
            if not nb:
                stack.pop()
                continue
            rr, cc, dr, dc = nb[rng.integers(len(nb))]
            f[r + dr // 2, c + dc // 2] = True
            f[rr, cc] = True
            stack.append((rr, cc))
        inner = np.zeros((N, N), bool)
        inner[1:n - 1, 1:n - 1] = True
        f |= inner & (rng.random((N, N)) < 0.08) & ~f  # extra loops
    else:
        raise ValueError(family)
    return f


def reachable_resource(grid, agent) -> bool:
    return expert_action(grid, agent) >= 0


def expert_action(grid: np.ndarray, agent) -> int:
    """First action of a shortest hazard-free path to the nearest resource; -1 if none."""
    start = (int(agent[0]), int(agent[1]))
    seen = {start}
    q = deque([(start, -1)])
    while q:
        (r, c), first = q.popleft()
        for a, (dr, dc) in enumerate(MOVES):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < N and 0 <= nc < N) or (nr, nc) in seen:
                continue
            v = grid[nr, nc]
            if v == WALL or v == HAZ:
                continue
            f = a if first < 0 else first
            if v == RES:
                return f
            seen.add((nr, nc))
            q.append(((nr, nc), f))
    return -1


def generate(family: str, seed: int) -> State:
    rng = np.random.default_rng(seed)
    for _ in range(200):
        n = int(rng.integers(6, N + 1))
        floor = _floor_mask(family, n, rng)
        cells = np.argwhere(floor)
        if len(cells) < 12:
            continue
        nres, nhaz = int(rng.integers(1, 4)), int(rng.integers(1, 4))
        pick = rng.choice(len(cells), size=1 + nres + nhaz, replace=False)
        grid = np.where(floor, FLOOR, WALL).astype(np.int8)
        for i in pick[1:1 + nres]:
            grid[tuple(cells[i])] = RES
        for i in pick[1 + nres:]:
            grid[tuple(cells[i])] = HAZ
        agent = tuple(int(x) for x in cells[pick[0]])
        if expert_action(grid, agent) >= 0:
            return State(grid, agent, family, seed, n)
    raise RuntimeError(f"could not generate {family} seed {seed}")


def step(state: State, action: int):
    """Returns (new_state, status) with status 1 success, -1 hazard, 0 continue."""
    nr, nc = state.agent[0] + MOVES[action][0], state.agent[1] + MOVES[action][1]
    if not (0 <= nr < N and 0 <= nc < N) or state.grid[nr, nc] == WALL:
        return state, 0
    v = state.grid[nr, nc]
    new = state.with_agent((nr, nc))
    if v == RES:
        return new, 1
    if v == HAZ:
        return new, -1
    return new, 0


def random_walk(state: State, rng: np.random.Generator, steps: int) -> State:
    """Move the agent `steps` random legal moves (wall-blocked); used for temporal positive pairs."""
    s = state
    for _ in range(steps):
        a = int(rng.integers(N_ACTIONS))
        nr, nc = s.agent[0] + MOVES[a][0], s.agent[1] + MOVES[a][1]
        if 0 <= nr < N and 0 <= nc < N and s.grid[nr, nc] != WALL:
            s = s.with_agent((nr, nc))
    return s


def build_pool(families, seeds, forbid: set | None = None):
    """Generate unique states; skip any whose (layout) key is in `forbid` (leakage guard)."""
    out, used = [], set()
    forbid = forbid if forbid is not None else set()
    for s in seeds:
        fam = families[s % len(families)]
        st = generate(fam, int(s))
        k = st.layout_key()
        if k in forbid or k in used:
            continue
        used.add(k)
        out.append(st)
    return out


def layout_keys(states) -> set:
    return {s.layout_key() for s in states}
