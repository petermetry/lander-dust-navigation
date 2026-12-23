"""Every track votes for a velocity: ground tracks agree, dust tracks scatter.  Writes ../figures/votes.png."""

import sys
from plotstyle import *
from run import *

F_ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "figures")
F = pickle.load(open(f"{CACHE}/201.pkl", "rb"))
q = 2.0
fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.9))
for j, h in enumerate((28, 21, 13)):
    i = int(np.argmin(abs(F["alt"] - h)))
    z = F["T"][q][i]
    k = F["k"]
    D = (
        displacement(
            z["p"],
            z["q"],
            F["R"][k[i]],
            F["R"][k[i + 1]],
            F["alt"][i] + H_CAM,
            F["alt"][i + 1] + H_CAM,
        )
        * HZ
    )
    ok = z["e"] < 1.5
    v = F["V"][k[i]][:2]
    a = ax[0, j]
    a.imshow(F["img"][q][i], cmap="gray", vmin=0, vmax=255)
    for g, c in ((~ok, C["red"]), (ok, C["gold"])):
        d = z["q"][g] - z["p"][g]
        a.quiver(*z["p"][g].T, *d.T, color=c, angles="xy", scale_units="xy", scale=0.6, width=0.006)
    a.set(
        xlim=(-0.5, PX - 0.5),
        ylim=(PX - 0.5, -0.5),
        title=f"{F['alt'][i]:.0f} m: {ok.sum()} of {len(ok)} on ground",
    )
    noaxis(a)
    b = ax[1, j]
    b.plot(*D[~ok].T, "x", color=C["red"], ms=3.5, mew=0.9, label="track on dust")
    b.plot(*D[ok].T, "o", mfc="none", color=C["gold"], ms=4, label="track on the ground")
    m = np.median(D, 0)
    b.plot(*m, "^", color=C["orange"], mec="k", ms=8, label="median of all tracks", zorder=5)
    c = consensus(D / HZ, F["alt"][i + 1] + H_CAM)
    b.plot(
        *(c[0] * HZ),
        "s",
        color=C["blue"],
        mec="k",
        ms=7,
        label="largest group that agrees",
        zorder=6,
    )
    b.plot(*v, "*", color="w", mec="k", ms=12, label="true velocity", zorder=4)
    b.set(
        xlim=(v[0] - 9, v[0] + 9),
        ylim=(v[1] - 9, v[1] + 9),
        aspect="equal",
        xlabel="velocity x [m/s]",
        title=f"largest group: {c[2].sum()} tracks",
    )
    b.title.set_fontsize(8)
    a.title.set_fontsize(8)
    print(
        round(float(F["alt"][i]), 1),
        "tracks",
        len(ok),
        "on ground",
        int(ok.sum()),
        "median error",
        np.hypot(*(m - v)).round(2),
        "consensus size",
        int(c[2].sum()),
        "error",
        np.hypot(*(c[0] * HZ - v)).round(2),
    )
ax[1, 0].set_ylabel("velocity y [m/s]")
fig.legend(*ax[1, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
[letter(a, s) for a, s in zip(ax.flat, "abcdef")]
fig.savefig(f"{F_}/votes.png")
