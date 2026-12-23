"""The last 35 m of one descent in light and in heavy dust, with the tracks and the velocity estimates.
Needs the flight cache that run.py writes.  Makes ../figures/descent.gif."""

import sys
from plotstyle import *
from run import *

F_ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "figures")
F = pickle.load(open(f"{CACHE}/201.pkl", "rb"))
R = json.load(open(f"{OUT}/results.json"))
net = Reliability()
net.load_state_dict(torch.load(f"{OUT}/reliability.pt"))
net.eval()
ev = lambda z: (
    torch.sigmoid(net(torch.from_numpy(z["x"].astype(np.float32)), torch.from_numpy(z["s"])))
    .detach()
    .numpy()
    if len(z["p"])
    else np.zeros(0)
)
Q_ = (1.0, 3.5)
PR = {q: [ev(z) for z in F["T"][q]] for q in Q_}
SHOW = {
    "median, fixed noise": ("median of all tracks", C["orange"], "--"),
    "camera off in dust": ("camera off in dust", C["grey"], ":"),
    "learned weights": ("network + consensus", C["blue"], "-"),
}
E, U = {}, {}
tv = F["V"][F["k"]][:, :2]
for q in Q_:
    for m in SHOW:
        X, _, u = fuse(F, F["T"][q], m, PR[q], 0, q, R["need"])
        E[q, m] = np.hypot(*(X[:, 3:5] - tv).T)
        U[q, m] = u
i0 = int(np.argmax(F["alt"] < 37))
n = len(F["k"]) - 1
fig = plt.figure(figsize=(8.0, 4.9), dpi=85)
g = fig.add_gridspec(2, 2, height_ratios=(1.7, 1))
im, on, off, ln, dot, tx = {}, {}, {}, {}, {}, {}
for j, q in enumerate(Q_):
    a = fig.add_subplot(g[0, j])
    im[q] = a.imshow(F["img"][q][i0], cmap="gray", vmin=0, vmax=255)
    off[q] = a.plot([], [], "x", color=C["red"], ms=4, mew=1)[0]
    on[q] = a.plot([], [], "o", mfc="none", color=C["gold"], ms=5, mew=1.3)[0]
    a.set(
        xlim=(-0.5, PX - 0.5),
        ylim=(PX - 0.5, -0.5),
        title={1.0: "Light dust", 3.5: "Heavy dust"}[q],
    )
    noaxis(a)
    tx[q] = a.text(1.03, 0.98, "", transform=a.transAxes, va="top", fontsize=8.5, linespacing=1.5)
    b = fig.add_subplot(g[1, j])
    ln[q] = {
        m: b.plot([], [], color=c, ls=s, label=l, lw=2 if s == "-" else 1.5)[0]
        for m, (l, c, s) in SHOW.items()
    }
    b.set(
        xlim=(36, 0),
        ylim=(0, 2.2),
        xlabel="altitude [m]",
        title="Error of the horizontal velocity [m/s]",
    )
    if j == 0:
        b.legend(loc="upper left", fontsize=7.5)


def draw(i):
    i = min(i0 + 2 * i, n - 1)
    for q in Q_:
        z, w = F["T"][q][i], PR[q][i]
        im[q].set_data(
            cv2.GaussianBlur(F["img"][q][i], (0, 0), 0.8)
        )  # a little smoothing keeps the file small
        on[q].set_data(*z["p"][w > 0.5].T)
        off[q].set_data(*z["p"][w <= 0.5].T)
        u = U[q, "learned weights"][i]
        true = 100 * np.mean(z["e"] < 1.5) if len(z["e"]) else 0
        tx[q].set_text(
            f"altitude\n{F['alt'][i]:.0f} m\n\ntracks on\nground\n{true:.0f} %\n\ncamera\n"
            + ("used" if u else "ignored")
        )
        for m in SHOW:
            ln[q][m].set_data(F["alt"][i0 : i + 2], E[q, m][i0 : i + 2])


if __name__ == "__main__":
    print("frames", n - i0, {(q, SHOW[m][0]): E[q, m][-1].round(2) for q, m in E})
    movie(f"{F_}/descent.gif", fig, draw, (n - i0 + 1) // 2, fps=5, colors=40, hold=3)
