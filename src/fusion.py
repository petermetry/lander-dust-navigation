"""Error-state filter: position, velocity and accelerometer bias, propagated with the IMU at 100 Hz and corrected at 5 Hz."""

from tracking import *

MODES = [
    "camera off in dust",
    "median, fixed noise",
    "consensus + gate",
    "learned weights",
    "radar, no camera",
    "learned weights + radar",
]


def consensus(D, h, w=None, tol_px=1.3):
    """Largest group of tracks that agree on one displacement.  Returns mean, covariance, inliers (weights w optional)."""
    tol = tol_px * h / FOC * 1.5 + 0.004
    w = np.ones(len(D)) if w is None else w
    best = (0, None)
    d = np.linalg.norm(D[:, None] - D[None], axis=2) < tol
    s = d @ w
    k = s.argmax()
    m = d[k]
    for _ in range(4):
        c = (w[m, None] * D[m]).sum(0) / w[m].sum()
        m = np.linalg.norm(D - c, axis=1) < tol
    if m.sum() < 3:
        return None
    c = (w[m, None] * D[m]).sum(0) / w[m].sum()
    s2 = (w[m] * ((D[m] - c) ** 2).sum(1)).sum() / w[m].sum() / 2
    return c, s2, m, w[m].sum()


def fuse(F, S, mode, prob=None, seed=0, tau=0.0, need=(8, 3)):
    """F: flight, S: tracks of one dust density, need: agreeing tracks asked for without and with the network.  Returns estimated positions and velocities at the frame times and the filter's sigma."""
    acc, Rn, v0, r = sensors(F, F["seed"] * 10 + seed)
    k = F["k"]
    x = np.r_[F["P"][k[0]], F["V"][k[0]] + v0, np.zeros(3)]
    C = np.diag([0.05, 0.05, 0.5, 0.12, 0.12, 0.07, 0.015, 0.015, 0.015]) ** 2
    X, sg, used = [x[:6].copy()], [np.sqrt(np.diag(C))[:6]], []
    hist = []

    def up(H, z, R, gate=None):
        nonlocal x, C
        y = z - H @ x
        Sg = H @ C @ H.T + R
        if gate and y @ np.linalg.solve(Sg, y) > gate:
            return False
        K = C @ H.T @ np.linalg.inv(Sg)
        x = x + K @ y
        I = np.eye(9) - K @ H
        C = I @ C @ I.T + K @ R @ K.T
        return True

    H2 = np.zeros((2, 9))
    H2[0, 3] = H2[1, 4] = 1
    Hz = np.zeros((1, 9))
    Hz[0, 2] = 1
    Hv = np.zeros((3, 9))
    Hv[:, 3:6] = np.eye(3)
    dead = 0
    for n in range(len(k) - 1):
        ha = max(x[2], 0.1) + H_CAM
        a = acc[k[n] : k[n + 1]]
        dt = 0.01
        for u in a:
            f = u - x[6:]
            x[:3] += x[3:6] * dt + 0.5 * f * dt * dt
            x[3:6] += f * dt
            A = np.eye(9)
            A[:3, 3:6] = np.eye(3) * dt
            A[3:6, 6:] = -np.eye(3) * dt
            C = A @ C @ A.T
            C[3:6, 3:6] += np.eye(3) * (0.024**2 * dt * dt)
            C[6:, 6:] += np.eye(3) * (2e-4**2)
        i = n + 1
        h = F["alt"][i]
        op = tau * np.clip((H_ON - h) / H_ON, 0, 1) ** 1.6
        if r.random() < np.exp(-0.45 * op):
            up(
                Hz,
                np.array(
                    [
                        h
                        + 0.08 * r.normal()
                        + (-r.uniform(0, 0.5) * h if r.random() < 0.06 * op else 0)
                    ]
                ),
                np.array([[0.30**2]]),
                9.0,
            )
        if "radar" in mode:
            up(
                Hv,
                F["V"][k[i]] * (1 + F.setdefault("sf", 0.01 * r.normal()))
                + np.r_[0.15, 0.15, 0.08] * r.normal(size=3),
                np.diag([0.15, 0.15, 0.08]) ** 2,
                16.0,
            )
        hb = max(x[2], 0.1) + H_CAM
        p, q = S[n]["p"], S[n]["q"]
        ok = False
        if (
            mode != "radar, no camera"
            and len(p) >= 3
            and not (mode == "camera off in dust" and h < H_ON)
        ):
            D = displacement(p, q, Rn[k[n]], Rn[k[n + 1]], ha, hb)
            corr = (acc[k[n] : k[n + 1]].mean(0) - x[6:])[:2] * DT / 2
            fl = (0.25 * hb / FOC) ** 2 + (0.012 * np.linalg.norm(x[3:5]) * DT) ** 2 + 1e-6
            if mode.startswith("median"):
                ok = up(H2, np.median(D, 0) * HZ + corr, np.eye(2) * 0.06**2)
            elif mode in ("consensus + gate", "camera off in dust"):
                c = consensus(D, hb)
                if c and c[2].sum() >= need[0] and c[2].mean() > 0.3:
                    ok = up(H2, c[0] * HZ + corr, np.eye(2) * (c[1] / c[3] + fl) * HZ**2 * 2, 9.2)
            else:
                w = prob[n]
                g = w > 0.5
                if w[g].sum() >= 3:
                    c = consensus(D[g], hb, w[g])
                    if c and c[3] >= need[1]:
                        ok = up(
                            H2, c[0] * HZ + corr, np.eye(2) * (c[1] / c[3] + fl) * HZ**2 * 2, 13.8
                        )
        used.append(ok)
        X.append(x[:6].copy())
        sg.append(np.sqrt(np.diag(C))[:6])
    return np.array(X), np.array(sg), np.array(used)
