"""Terminal descent from 60 m to touchdown: trajectory, downward camera, engine-raised dust, IMU, laser altimeter, radar velocimeter.

Dust veil: I = J T + A (1 - T) S.  The optical depth grows as the lander comes down and the veil carries bright and dark
streaks S that run outwards from the point under the engine, so a feature tracker sees motion that is not the ground.
"""

from lunar import *
import cv2

PX, FOV, HZ = 240, np.radians(62), 5.0
FOC = PX / 2 / np.tan(FOV / 2)
DT = 1 / HZ
G = 1.62
H_ON = 35.0  # altitude where dust first shows [m]
MOUNT = np.array([1.6, 0.0])
H_CAM = 1.0  # camera is 1.6 m off the engine axis, 1 m above the pads


def trajectory(seed):
    """Quintic descent sampled at 100 Hz: starts 60 m up with 2-4 m/s of horizontal speed, ends over the target at 0.8 m/s."""
    r = np.random.default_rng(seed)
    T = r.uniform(28, 34)
    a = r.uniform(0, 2 * np.pi)
    v0 = r.uniform(2, 4) * np.array([np.cos(a), np.sin(a)])
    p0 = -v0 * T * r.uniform(0.30, 0.42) + r.normal(0, 3, 2)
    t = np.arange(0, T, 0.01)
    P = []
    for p, v, pe, ve in ((p0[0], v0[0], 0, 0), (p0[1], v0[1], 0, 0), (60.0, -2.8, 0, -0.8)):
        h = pe - p - v * T
        d = ve - v
        c3, c4, c5 = (
            (20 * h - 8 * d * T) / (2 * T**3),
            (-30 * h + 14 * d * T) / (2 * T**4),
            (12 * h - 6 * d * T) / (2 * T**5),
        )
        P.append(p + v * t + c3 * t**3 + c4 * t**4 + c5 * t**5)
    P = np.stack(P, 1)
    w = (
        np.stack(
            [
                0.12 * np.sin(2 * np.pi * r.uniform(0.05, 0.2) * t + r.uniform(0, 6))
                for _ in range(2)
            ],
            1,
        )
        * np.clip(t[:, None] / 4, 0, 1)
        * np.clip((T - t[:, None]) / 4, 0, 1)
    )
    P[:, :2] += w
    V = np.gradient(P, 0.01, axis=0)
    A = np.gradient(V, 0.01, axis=0)
    return t, P, V, A


def attitude(A):
    """Body z along the thrust: tilt follows the horizontal acceleration.  Returns camera rotations (x right, y down, z to the ground)."""
    z = A + [0, 0, G]
    z = z / np.linalg.norm(z, axis=1, keepdims=True)
    x = np.array([1.0, 0, 0]) - z[:, :1] * z
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(z, x)
    return np.stack([x, -y, -z], 2)


def _tile(s, r):
    f = gaussian_filter(r.normal(size=(512, 512)), s, mode="wrap").astype(np.float32)
    return f / f.std()


_r = np.random.default_rng(3)
_N1, _N2 = _tile(2.2, _r), _tile(9, _r)


def dust(J, h, t, tau0, R, rng, phase):
    """Add the veil to a clean image J (0..1).  h: altitude of the camera.  Returns image and transmission."""
    tau = tau0 * np.clip((H_ON - h) / H_ON, 0, 1) ** 1.6
    if tau <= 0:
        return J, np.ones_like(J)
    u, v = np.meshgrid(np.arange(PX) - (PX - 1) / 2, np.arange(PX) - (PX - 1) / 2)
    d = np.stack([u / FOC, v / FOC, np.ones_like(u)], -1) @ R.T
    g = d[..., :2] / -d[..., 2:] * h + MOUNT  # ground point relative to the engine axis
    r = np.hypot(g[..., 0], g[..., 1]) + 0.3
    a = np.arctan2(g[..., 1], g[..., 0])
    s = np.log(r) * 60 - 95 * t
    wr = lambda N, x, y: cv2.remap(
        N, np.mod(x, 511).astype(np.float32), np.mod(y, 511).astype(np.float32), cv2.INTER_LINEAR
    )
    S = (
        1
        + 0.34 * wr(_N1, a / (2 * np.pi) * 511 * 1.0 + phase, s * 0.55)
        + 0.22 * wr(_N2, a / (2 * np.pi) * 511 + 2 * phase, s * 0.35 + 77)
    )
    dens = (
        tau
        * (0.55 + 0.9 * np.exp(-r / (0.55 * h + 2)))
        * (1 + 0.35 * wr(_N2, a / (2 * np.pi) * 511 + phase + 200, s * 0.3))
    )
    T = np.exp(-np.clip(dens, 0, 8))
    return J * T + 0.62 * (1 - T) * np.clip(S, 0.2, 2), T


def flight(seed, taus=(0.0, 1.0, 2.0, 3.5)):
    """One descent seen through several dust densities.  Images at 5 Hz, true track geometry for labels."""
    r = np.random.default_rng(seed + 1000)
    ter = make_terrain(
        900,
        0.1,
        seed,
        relief=0.45,
        dmin=1.2,
        dmax=22,
        density=0.25,
        rock_k=0.03,
        rock_dmin=0.25,
        rock_dmax=1.6,
    )
    sun = sun_vector(r.uniform(0, 360), r.uniform(15, 40))
    lit = ter.shadow(sun)
    t, P, V, A = trajectory(seed)
    R = attitude(A)
    k = np.arange(0, len(t), int(100 / HZ))
    k = k[P[k, 2] > 0.3]
    ph = r.uniform(0, 500)
    clean, rng_im, img = [], [], {q: [] for q in taus}
    z0 = ter.sample(ter.z, 0, 0)
    expo = None
    for i in k:
        c = P[i] + [0, 0, z0 + H_CAM] + R[i] @ np.array([MOUNT[0], -MOUNT[1], 0])
        I, g, X = render(ter, c, R[i], FOC, PX, PX, sun, lit)
        expo = expo or 0.55 / np.percentile(I, 95)
        J = np.clip(cv2.GaussianBlur(np.nan_to_num(I) * expo, (0, 0), 0.6), 0, 1.2)
        for q in taus:
            D, T = dust(J, P[i, 2] + H_CAM, t[i], q, R[i], r, ph)
            D = D / max(1, np.percentile(D, 99) / 0.95)
            e = np.clip(D, 0, 1) * 9000
            img[q].append(
                np.clip((r.poisson(e) + r.normal(0, 14, D.shape)) / 9000 * 255, 0, 255).astype(
                    np.uint8
                )
            )
        clean.append(X.astype(np.float32))
        rng_im.append(c)
    ground = np.array([ter.sample(ter.z, P[i, 0], P[i, 1]) - z0 for i in k])
    return dict(
        t=t,
        P=P,
        V=V,
        A=A,
        R=R,
        k=k,
        img=img,
        X=clean,
        cam=np.array(rng_im),
        alt=P[k, 2] - ground,
        seed=seed,
    )


def sensors(F, seed, bias=0.010, noise=0.008, tilt=0.08):
    """IMU at 100 Hz (accelerometer bias [m/s2], noise, constant tilt error [deg]) and laser altimeter at 5 Hz that loses returns in dust."""
    r = np.random.default_rng(seed + 5000)
    n = len(F["t"])
    b = bias * r.normal(size=3)
    e = np.radians(tilt) * r.normal(size=2)
    f = F["A"] + [0, 0, G]
    acc = (
        f
        + b
        + np.stack([e[0] * f[:, 2], e[1] * f[:, 2], 0 * f[:, 2]], 1)
        + noise * 3 * r.normal(size=(n, 3))
    )
    Rn = np.einsum("ij,njk->nik", cv2.Rodrigues(np.array([e[1], -e[0], 0.0]))[0], F["R"])
    v0 = np.r_[0.10 * r.normal(size=2), 0.05 * r.normal()]
    return acc - [0, 0, G], Rn, v0, r
