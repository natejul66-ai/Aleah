#!/usr/bin/env python3
"""ASCII sunflower bouquet. Run:  python sunflower_bouquet.py   (needs numpy, a truecolor terminal)"""
import gzip
import os
import shutil
import struct
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

TAU = 2 * np.pi
W0, H0, S0 = 110, 56, 21.0            # reference grid and rows per world unit
PITCH, TILT = 0.35, 0.42              # camera looks down a little; the bouquet leans to the viewer
RAMP = np.frombuffer(b".'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$", np.uint8)
LIGHT = np.array([-0.40, 0.70, 0.60]) / np.linalg.norm([-0.40, 0.70, 0.60])

WAIST = np.array([0.0, -0.50, 0.0])
BOTTOM_Y = -1.05
DOME = np.array([0.0, 0.10, 0.0])
DOME_R = 0.70

T_BUD, T_OPEN, OPEN_GAP, OPEN_LEN = 2.9, 6.3, 0.36, 2.2
T_TEXT, T_FALL = 15.2, 16.0
FALL_PERIOD, N_FALL = 5.0, 16
CYCLE = 24.0

GREEN = np.array([40.0, 170.0, 60.0])
GOLD = np.array([255.0, 200.0, 40.0])
GLINT = np.array([255.0, 250.0, 220.0])


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def tube(curve, radius, around):
    tan = unit(np.gradient(curve, axis=0))
    side = unit(np.cross(tan, [0.0, 0.0, 1.0]))
    up = np.cross(side, tan)
    a = np.linspace(0, TAU, around, endpoint=False)
    n = np.cos(a)[None, :, None] * side[:, None] + np.sin(a)[None, :, None] * up[:, None]
    return (curve[:, None] + radius * n).reshape(-1, 3), n.reshape(-1, 3)


def grid_normals(p):
    return unit(np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1))).reshape(-1, 3)


# ---- where every sunflower sits on the dome, and which way it faces
# (tilt from the top of the dome, angle round it, size, how far out): big heads first, small ones tucked in the gaps
_spots = ([(0.0, 0.0, 1.0, 1.0)] + [(1.10, TAU * (i + 0.5) / 6, 1.0 if i % 2 else 0.86, 1.0) for i in range(6)]
          + [(0.60, TAU * i / 6, 0.58 + 0.08 * (i % 3), 1.07) for i in range(6)]
          + [(1.42, TAU * i / 6, 0.62 + 0.07 * ((i + 1) % 3), 1.02) for i in range(6)])
_d = np.array([[np.sin(t) * np.sin(a), np.cos(t), np.sin(t) * np.cos(a)] for t, a, _, _ in _spots]) @ rot_x(TILT).T
N_FLOWERS = len(_spots)
FLOWER_SIZE = np.array([s[2] for s in _spots])
FLOWER_POS = DOME + DOME_R * np.array([s[3] for s in _spots])[:, None] * _d
FLOWER_DIR = unit(0.6 * _d + [0.0, 0.10, 0.75])
FLOWER_E1 = unit(np.cross(FLOWER_DIR, [0.0, 1.0, 0.0]))
FLOWER_E2 = np.cross(FLOWER_DIR, FLOWER_E1)
_rank = np.random.default_rng(5).permutation(N_FLOWERS)
OPEN_AT = T_OPEN + OPEN_GAP * _rank
FULL_AT = OPEN_AT + OPEN_LEN


# ---- the parts that never move: each returns points, normals, colours, the time each point appears, ramp range
def stems():
    out = []
    for k in range(9):
        spot = np.array([0.026 * np.sin(1.7 * k), 0.0, 0.026 * np.cos(1.7 * k)]) * (k > 0)
        top = WAIST + spot + [0.0, 0.10, 0.0]
        end = WAIST + spot * 2.4 + [0.0, BOTTOM_Y - WAIST[1], 0.0]
        lin = np.linspace(0, 1, 40)[:, None]
        p, n = tube(top + (end - top) * lin, 0.013, 6)
        out.append((p, n, 0.4 + 0.9 * (1 - np.repeat(lin[:, 0], 6))))
    for k in range(N_FLOWERS):
        base = FLOWER_POS[k] - FLOWER_DIR[k] * 0.02
        start = WAIST + [0.0, 0.10, 0.0] + np.array([0.026 * np.sin(1.7 * k), 0.0, 0.026 * np.cos(1.7 * k)])
        bend = np.array([0.35 * base[0], 0.5 * (start[1] + base[1]), 0.35 * base[2]])
        u = np.linspace(0, 1, 50)[:, None]
        p, n = tube((1 - u) ** 2 * start + 2 * (1 - u) * u * bend + u ** 2 * base, 0.012, 6)
        out.append((p, n, 1.3 + 1.6 * np.repeat(u[:, 0], 6)))
    P, N, A = (np.concatenate(x) for x in zip(*out))
    return P, N, np.tile(GREEN, (len(P), 1)), A, 20, 68


def foliage():
    tilt, a = np.meshgrid(np.linspace(0, 1.5, 26), np.linspace(0, TAU, 100, endpoint=False), indexing="ij")
    r = 0.50 + 0.03 * np.sin(7 * a + 14 * tilt)
    p = r[..., None] * np.stack([np.sin(tilt) * np.sin(a), np.cos(tilt), np.sin(tilt) * np.cos(a)], -1)
    p = DOME + p @ rot_x(TILT).T
    c = np.array([25.0, 120.0, 45.0]) * (0.75 + 0.5 * np.sin(5 * a + 9 * tilt)[..., None] ** 2)
    return p.reshape(-1, 3), unit(p - DOME).reshape(-1, 3), c.reshape(-1, 3), (2.3 + tilt).ravel(), 14, 60


def leaves():
    P, N, C, A = [], [], [], []
    u, v = np.meshgrid(np.linspace(0, 1, 26), np.linspace(-1, 1, 11), indexing="ij")
    for a in (1.15, -1.15, 1.9, -1.9, 0.45, -0.5, 2.7):
        h = np.array([np.sin(a), 0.0, np.cos(a)])
        across = np.cross(h, [0.0, 1.0, 0.0])
        line = np.array([0.0, -0.10, 0.0]) + h * (0.38 + 0.66 * u[..., None])
        line[..., 1] += 0.10 * u - 0.30 * u ** 2
        p = line + across * (0.13 * np.sin(np.pi * u ** 0.7) * v)[..., None]
        p[..., 1] -= 0.04 * v ** 2
        P.append(p.reshape(-1, 3))
        N.append(grid_normals(p))
        C.append((np.array([50.0, 190.0, 70.0]) * np.where(np.abs(v) < 0.15, 0.6, 1.0)[..., None]).reshape(-1, 3))
        A.append((3.0 + 0.9 * u).ravel())
    return np.concatenate(P), np.concatenate(N), np.concatenate(C), np.concatenate(A), 20, 68


def paper(rim):
    a, v = np.meshgrid(np.linspace(0, TAU, 200, endpoint=False), np.linspace(0, 1, 46), indexing="ij")
    front = (1 + np.cos(a)) / 2                                   # 1 at the front, 0 at the back
    top = 0.50 - 0.72 * smooth(front) + 0.05 * np.sin(9 * a)
    r = 0.075 + (0.84 + 0.05 * np.sin(9 * a + 1) - 0.075) * v ** 0.85
    p = np.stack([r * np.sin(a), WAIST[1] + v * (top - WAIST[1]), r * np.cos(a)], -1)
    keep = ((v > 0.955) if rim else (v <= 0.955)).ravel() & (rim | (np.random.default_rng(6).random(a.size) < 0.6))
    appear = (3.2 + 1.9 * (0.6 * front + 0.4 * v)).ravel()
    grey = np.array([190.0, 190.0, 198.0]) if rim else np.array([105.0, 105.0, 114.0])
    n = grid_normals(p)
    return p.reshape(-1, 3)[keep], n[keep], np.tile(grey, (keep.sum(), 1)), appear[keep], (10, 40) if rim else (0, 22)


def ribbon():
    P, N = [], []
    a, w = np.meshgrid(np.linspace(0, TAU, 90, endpoint=False), np.linspace(-1, 1, 5), indexing="ij")
    n = np.stack([np.sin(a), np.zeros_like(a), np.cos(a)], -1)
    P.append((WAIST + 0.088 * n + np.stack([0 * a, 0.035 * w, 0 * a], -1)).reshape(-1, 3))
    N.append(n.reshape(-1, 3))
    knot = WAIST + [0.0, 0.0, 0.10]
    for sgn in (-1, 1):
        s = np.linspace(0, TAU, 50)
        loop = knot + np.stack([sgn * 0.22 * (1 - np.cos(s)) / 2, 0.09 * np.sin(s) + 0.04 * (1 - np.cos(s)) / 2, 0.03 * np.sin(s / 2)], -1)
        u = np.linspace(0, 1, 26)
        tail = knot + np.stack([sgn * 0.12 * u + 0.02 * np.sin(6 * u), -0.30 * u, 0.02 + 0 * u], -1)
        for curve, rad in ((loop, 0.020), (tail, 0.018)):
            p, n_ = tube(curve, rad, 6)
            P.append(p)
            N.append(n_)
    ball = unit(np.random.default_rng(3).normal(size=(120, 3)))
    P.append(knot + 0.04 * ball)
    N.append(ball)
    P, N = np.concatenate(P), np.concatenate(N)
    return P, N, np.tile(GOLD, (len(P), 1)), 4.6 + 0.8 * np.linspace(0, 1, len(P)), 26, 68


def _build_static():
    parts = [stems(), foliage(), leaves(), paper(False), paper(True), ribbon()]
    P, N, C, A = (np.concatenate([part[i] for part in parts]) for i in range(4))
    lo = np.concatenate([np.full(len(part[0]), part[4][0] if isinstance(part[4], tuple) else part[4]) for part in parts])
    hi = np.concatenate([np.full(len(part[0]), part[4][1] if isinstance(part[4], tuple) else part[5]) for part in parts])
    return P, N, C, A, lo.astype(float), hi.astype(float), np.random.default_rng(1).random(len(P))


SP, SN, SC, SA, SLO, SHI, SJ = (x.astype(np.float32) for x in _build_static())
SN, SA_END = unit(SN), float(SA.max())


# ---- one sunflower, as a template: two rings of ray petals, a ring of green sepals and the seed disc
DISC_R = 0.13
_u, _v = (g.ravel() for g in np.meshgrid(np.linspace(0.04, 1, 10), np.linspace(-1, 1, 5), indexing="ij"))
_rings = [(14, 0.19, 0.030, -0.10, 0.0, 0.118), (14, 0.15, 0.027, 0.22, 0.5, 0.112), (9, 0.13, 0.036, -0.45, 0.25, 0.124)]
PT_TH = np.concatenate([np.repeat(TAU * (np.arange(n) + off) / n, len(_u)) for n, _, _, _, off, _ in _rings])
PT_U = np.concatenate([np.tile(_u, n) for n, *_ in _rings])
PT_V = np.concatenate([np.tile(_v, n) for n, *_ in _rings])
PT_L, PT_W, PT_PHI, PT_RB = (np.concatenate([np.full(n * len(_u), ring[i]) for n, *ring in _rings]) for i in (0, 1, 2, 4))
PT_SEPAL = np.concatenate([np.full(n * len(_u), i == 2) for i, (n, *_) in enumerate(_rings)])
_tip = (PT_U ** 0.7)[:, None]
PT_COL = np.where(PT_TH[:, None] * 0 + np.repeat([0, 1, 2], [n * len(_u) for n, *_ in _rings])[:, None] == 0,
                  np.array([240.0, 140.0, 10.0]) * (1 - _tip) + np.array([255.0, 215.0, 40.0]) * _tip,
                  np.array([225.0, 120.0, 5.0]) * (1 - _tip) + np.array([255.0, 200.0, 25.0]) * _tip)
PT_COL[PT_SEPAL] = [70.0, 150.0, 50.0]
PT_BUD = np.where(PT_SEPAL[:, None], PT_COL, PT_COL * 0.25 + np.array([120.0, 170.0, 50.0]) * 0.75)
PT_J = np.random.default_rng(2).random((N_FLOWERS, len(PT_U)))

_i = np.arange(400)
DC_R = DISC_R * np.sqrt((_i + 0.5) / 400)
DC_TH = _i * 2.39996
_q = (DC_R / DISC_R)[:, None]
DC_COL = np.where(_q < 0.4, [36.0, 22.0, 10.0], np.where(_q < 0.8, [80.0, 44.0, 14.0], [150.0, 84.0, 20.0])) * (0.8 + 0.4 * (_i % 3 == 0))[:, None]
DC_J = np.random.default_rng(4).random((N_FLOWERS, 400))
PT_SHAPE = PT_W * np.sin(np.pi * PT_U ** 0.8) ** 0.6 * PT_V
RHO = np.cos(PT_TH)[:, None] * FLOWER_E1[:, None] + np.sin(PT_TH)[:, None] * FLOWER_E2[:, None]
TAN = -np.sin(PT_TH)[:, None] * FLOWER_E1[:, None] + np.cos(PT_TH)[:, None] * FLOWER_E2[:, None]
RHO_D = np.cos(DC_TH)[:, None] * FLOWER_E1[:, None] + np.sin(DC_TH)[:, None] * FLOWER_E2[:, None]
DISC_AT = FLOWER_POS[:, None], RHO_D * DC_R[:, None] + FLOWER_DIR[:, None] * (0.012 + 0.03 * (1 - (DC_R / DISC_R) ** 2))[:, None]
DISC_N = FLOWER_DIR[:, None] + RHO_D * (0.5 * DC_R / DISC_R)[:, None]
for _name in ("PT_U", "PT_V", "PT_L", "PT_PHI", "PT_RB", "PT_COL", "PT_BUD", "PT_J", "PT_SHAPE", "RHO", "TAN", "DC_COL", "DC_J", "DISC_N"):
    globals()[_name] = globals()[_name].astype(np.float32)
DISC_AT = DISC_AT[0].astype(np.float32), DISC_AT[1].astype(np.float32)


def flowers(t):
    grow = (FLOWER_SIZE * smooth((t - (T_BUD + 0.07 * np.arange(N_FLOWERS))) / 1.6))[:, None].astype(np.float32)
    so = smooth((t - OPEN_AT) / OPEN_LEN)[:, None].astype(np.float32)
    d, pos = FLOWER_DIR[:, None].astype(np.float32), FLOWER_POS[:, None].astype(np.float32)

    # petals: wrapped forward over the disc as a short bud, then folding out flat as the flower opens
    ph = 1.2 + (PT_PHI - 1.2) * so + (0.9 - 1.15 * so) * PT_U
    length = PT_L * (0.55 + 0.45 * so)
    rad = (PT_RB + length * PT_U * np.cos(ph))[..., None]
    ax = (length * PT_U * np.sin(ph) + 0.01)[..., None]
    wid = (PT_SHAPE * (0.6 + 0.4 * so))[..., None]
    rho, tau = RHO, TAN
    p = pos + grow[..., None] * (rho * rad + d * ax + tau * wid)
    n = d * np.cos(ph)[..., None] - rho * np.sin(ph)[..., None] + tau * (0.35 * PT_V)[:, None]
    c = PT_BUD + (PT_COL - PT_BUD) * so[..., None]

    # the seed disc: a shallow brown dome
    pd = DISC_AT[0] + grow[..., None] * DISC_AT[1]
    nd = DISC_N
    cd = np.broadcast_to(DC_COL, pd.shape)

    alive = grow[:, 0] > 0.02
    seen = alive & (so[:, 0] > 0.2)
    P = np.concatenate([p[alive].reshape(-1, 3), pd[seen].reshape(-1, 3)])
    N = unit(np.concatenate([n[alive].reshape(-1, 3), nd[seen].reshape(-1, 3)]))
    C = np.concatenate([c[alive].reshape(-1, 3), cd[seen].reshape(-1, 3)])
    J = np.concatenate([PT_J[alive].ravel(), DC_J[seen].ravel()])
    return P, N, C, J


# ---- particles: sparks thrown out as each sunflower opens fully, petals drifting down, stars all round
POP = np.random.default_rng(13).random((N_FLOWERS, 14, 4))
N_STARS, STAR_FLARES = 460, 6
STARS = np.random.default_rng(21).random((N_STARS, 6))
STAR_TINT = np.array([[255.0, 255.0, 255.0], [255.0, 220.0, 180.0], [255.0, 185.0, 195.0]])
FALL = np.random.default_rng(8).random((N_FALL, 8))
FALL_POSES = [("(", ")"), ("/", ""), ("-", ""), ("\\", ""), ("{", "}"), ("<", ">")]
FALL_TURN = [0, 1, 2, 3, 4, 3, 2, 1]
FALL_FROM = [k for k in range(N_FLOWERS) if FLOWER_DIR[k][2] > -0.3]


def pops(t):
    P, B, T = [], [], []
    for k in range(N_FLOWERS):
        age = t - FULL_AT[k]
        if not 0 < age < 1.4:
            continue
        g = POP[k]
        a, up, speed = g[:, 0] * TAU, 0.4 + 0.8 * g[:, 1], 0.45 + 0.5 * g[:, 2]
        v = np.stack([np.cos(a) * speed, up, np.sin(a) * speed], 1)
        P.append(FLOWER_POS[k] + FLOWER_DIR[k] * 0.12 + v * age - np.array([0.0, 0.9, 0.0]) * age ** 2)
        B.append((1 - age / 1.4) ** 1.2 * (0.8 + 0.5 * g[:, 3]))
        T.append(np.where(g[:, 3:4] > 0.5, GLINT, GOLD))
    if not P:
        return np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3))
    return np.concatenate(P), np.concatenate(B), np.concatenate(T)


def falling(t):
    out = []
    for k, (a, b, c, d, e, f, g, h) in enumerate(FALL):
        since = t - T_FALL - k * FALL_PERIOD / N_FALL
        if since < 0:
            continue
        age = since % FALL_PERIOD
        k_from = FALL_FROM[int(a * len(FALL_FROM))]
        start = FLOWER_POS[k_from] + FLOWER_E1[k_from] * 0.2 * np.cos(b * TAU) + FLOWER_E2[k_from] * 0.2 * np.sin(b * TAU)
        drift = np.array([0.20 * (c - 0.5) * age + 0.06 * np.sin(age * (2 + 2 * d) + e * TAU),
                          -0.30 * age, 0.25 * age * f + 0.05 * np.cos(age * (2 + g))])
        pose = FALL_TURN[int(age * (3 + 3 * d) + e * 8) % len(FALL_TURN)]
        fade = float(smooth(age / 0.3) * smooth((FALL_PERIOD - age) / 0.6))
        out.append((start + drift, pose, fade))
    return out


def render(t, W=W0, H=H0):
    """One frame: (H, W) ASCII codes, (H, W, 3) colours, and the numbers shown in the corner."""
    S = S0 * min(W / W0, H / H0)
    cx, cy = W / 2, H * 0.43
    ch = np.full(H * W, 32, np.uint8)
    rgb = np.zeros((H * W, 3), np.uint8)
    R = (rot_x(PITCH) @ rot_y(0.22 * np.sin(0.45 * t))).astype(np.float32)

    def project(p):
        q = p @ R.T
        f = 1 / (1 - 0.10 * q[:, 2])
        return np.floor(cx + q[:, 0] * f * S * 2).astype(int), np.floor(cy - q[:, 1] * f * S).astype(int), q[:, 2]

    def put(col, row, char, colour):
        if 0 <= col < W and 0 <= row < H:
            ch[row * W + col] = ord(char)
            rgb[row * W + col] = colour

    def text(row, col, s, colour):
        for i, letter in enumerate(s):
            if letter != " ":
                put(col + i, row, letter, colour)

    # stars: faint most of the time, the brightest few flaring into a cross now and then
    g = STARS
    col = (g[:, 0] * W + 1.5 * np.sin(t * 0.5 + g[:, 5] * TAU)).astype(int) % W
    row = ((g[:, 1] - t * 0.004 * (0.5 + g[:, 3])) % 1.0 * H).astype(int)
    b = (0.25 + 0.75 * g[:, 2] ** 2) * (0.5 + 0.5 * np.sin(t * (0.8 + 2.5 * g[:, 3]) + g[:, 4] * TAU))
    tint = STAR_TINT[(g[:, 5] * 3).astype(int)]
    ch[row * W + col] = np.where(b < 0.3, ord("."), np.where(b < 0.6, ord("+"), ord("*")))
    rgb[row * W + col] = np.clip(tint * (0.25 + 0.75 * b)[:, None], 0, 255)
    for k in range(STAR_FLARES):
        amp = max(0.0, np.sin(t * 0.7 + k * 2.1)) ** 8
        if amp < 0.05:
            continue
        c0, r0, shade = col[k], row[k], np.array([255.0, 215.0, 170.0]) * amp
        across, down = int(2 + 9 * amp), int(1 + 4 * amp)
        for i in range(1, across + 1):
            for sgn in (-1, 1):
                put(c0 + sgn * i, r0, "-" if i <= across // 2 else ".", shade * (1 - i / (across + 1)))
        for i in range(1, down + 1):
            for sgn in (-1, 1):
                put(c0, r0 + sgn * i, "|" if i <= down // 2 else ".", shade * (1 - i / (down + 1)))
                if i <= down // 2 + 1:
                    put(c0 + 2 * i, r0 + sgn * i, ".", shade * 0.6)
                    put(c0 - 2 * i, r0 + sgn * i, ".", shade * 0.6)
        put(c0, r0, "*", [255, 255, 255])

    # the bouquet: every point lit, turned into a letter, nearest one wins each cell
    light = (R.T @ LIGHT).astype(np.float32)
    cells, depths, letters, colours = [], [], [], []

    def splat(P, N, C, J, lo, hi, amb, fresh=None):
        col, row, depth = project(P)
        shade = 0.28 + 0.72 * np.abs(N @ light)
        colour = C * (amb + (1 - amb) * shade)[:, None]
        if fresh is not None:
            colour += (255 - colour) * fresh[:, None]
        ok = (col >= 0) & (col < W) & (row >= 0) & (row < H)
        cells.append((row * W + col)[ok])
        depths.append(depth[ok])
        letters.append(RAMP[np.clip(lo + (hi - lo) * shade + 6 * (J - 0.5), 0, len(RAMP) - 1).astype(np.intp)][ok])
        colours.append(np.clip(colour, 0, 255).astype(np.uint8)[ok])

    if t >= SA_END + 0.4:
        splat(SP, SN, SC, SJ, SLO, SHI, 0.40)
    else:
        m = SA <= t
        splat(SP[m], SN[m], SC[m], SJ[m], SLO[m], SHI[m], 0.40, np.clip(1 - (t - SA[m]) / 0.4, 0, 1))
    splat(*flowers(t), 18.0, 68.0, 0.88)
    order = np.argsort(np.concatenate(depths))
    cell = np.concatenate(cells)[order]
    filled = np.zeros(H * W, bool)
    filled[cell] = True
    ch[cell] = np.concatenate(letters)[order]
    rgb[cell] = np.concatenate(colours)[order]

    sp, sb, st = pops(t)
    if len(sp):
        col, row, _ = project(sp)
        for i in range(len(sp)):
            put(col[i], row[i], "*" if sb[i] > 0.6 else "+" if sb[i] > 0.3 else ".", st[i] * min(1.0, 0.3 + sb[i]))

    drops = [d for d in falling(t) if d[2] > 0.05]
    for p, pose, fade in drops:
        col, row, _ = project(p[None])
        left, right = FALL_POSES[pose]
        put(col[0], row[0], left, np.array([255.0, 205.0, 40.0]) * fade)
        if right:
            put(col[0] + 1, row[0], right, np.array([240.0, 150.0, 20.0]) * fade)

    if t > T_TEXT:
        msg = "Merry Christmas, my baby"
        shown = int((t - T_TEXT) * 12)
        r0, c0 = int(cy + 1.24 * S), W // 2 - 9
        text(r0, c0, msg[:shown], [255, 255, 255])
        if shown > len(msg) + 2:
            text(r0, c0 + len(msg) + 3, ":)", [255, 60, 80])

    opened = int((t >= FULL_AT).sum())
    dim = [120, 120, 130]
    text(1, W - 12, "*", [255, 90, 120])
    text(1, W - 10, "t %05.2fs" % t, [255, 150, 170])
    if t < T_OPEN:
        text(H - 3, 1, "growing %5.1f%%" % (100 * float(np.clip((t - 0.4) / (5.4 - 0.4), 0, 1))), dim)
    else:
        text(H - 3, 1, "sunflowers open %2d/%d      petals falling %2d" % (opened, N_FLOWERS, len(drops)), dim)
    text(H - 2, 1, "letters {:,}".format(int(filled.sum())), dim)
    return ch.reshape(H, W), rgb.reshape(H, W, 3)


def to_ansi(ch, rgb):
    lines = []
    for letters, colours in zip(ch.tolist(), rgb.tolist()):
        line, last = [], None
        for code, colour in zip(letters, colours):
            if code == 32:
                line.append(" ")
                continue
            if colour != last:
                line.append("\x1b[38;2;%d;%d;%dm" % tuple(colour))
                last = colour
            line.append(chr(code))
        lines.append("".join(line))
    return "\x1b[H" + "\x1b[K\n".join(lines) + "\x1b[K"


def export(fps=20, seconds=CYCLE, W=W0, H=H0):
    """Every frame of one cycle, packed for the browser preview: header, then (letter, r, g, b) per cell."""
    n = int(fps * seconds)
    out = [struct.pack("<4H", W, H, n, fps)]
    for i in range(n):
        ch, rgb = render(i / fps, W, H)
        out.append(np.concatenate([ch[..., None], rgb], -1).tobytes())
    return gzip.compress(b"".join(out), 6)


def main():
    fps = 30
    sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[48;2;0;0;0m\x1b[2J")
    start = time.time()
    try:
        while True:
            cols, rows = shutil.get_terminal_size((W0, H0 + 1))
            frame = to_ansi(*render(time.time() - start, max(20, min(W0, cols)), max(10, min(H0, rows - 1))))
            sys.stdout.write(frame)
            sys.stdout.flush()
            time.sleep(max(0.0, 1 / fps - (time.time() - start) % (1 / fps)))
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\x1b[0m\x1b[?25h\x1b[?1049l")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
