import json, pickle
from plotstyle import *
from run import *

F = os.path.join(here, "..", "figures")
R = json.load(open(f"{OUT}/results.json"))
X = pickle.load(open(f"{OUT}/example.pkl", "rb"))
M = {
    "camera off in dust": (C["grey"], "s", "camera off in dust"),
    "median, fixed noise": (C["orange"], "^", "median of all tracks"),
    "consensus + gate": (C["purple"], "v", "consensus"),
    "learned weights": (C["blue"], "o", "network + consensus"),
    "radar, no camera": (C["green"], "D", "radar, no camera"),
    "learned weights + radar": ("#333333", "P", "network + consensus + radar"),
}
Q = [1.0, 2.0, 3.5]

fig, ax = plt.subplots(2, 4, figsize=(7.2, 4.0))
for j, h in enumerate(X["h"]):
    for i, q in enumerate((1.0, 3.5)):
        a = ax[i, j]
        a.imshow(X["img"][q][j], cmap="gray", vmin=0, vmax=255)
        noaxis(a)
        p, z, e, w = X["tr"][q][j]
        g = w > 0.5
        for k, c, mk in ((g, C["gold"], "o"), (~g, C["red"], "x")):
            a.plot(*p[k].T, mk, color=c, mfc="none", ms=3.2, mew=0.9)
        a.set(xlim=(-0.5, PX - 0.5), ylim=(PX - 0.5, -0.5))
        if i == 0:
            a.set_title(f"{h:.0f} m")
ax[0, 0].set_ylabel("light dust")
ax[1, 0].set_ylabel("heavy dust")
fig.legend(
    [
        plt.Line2D([], [], marker="o", mfc="none", color=C["gold"], ls=""),
        plt.Line2D([], [], marker="x", color=C["red"], ls=""),
    ],
    ["track accepted by the network", "track rejected"],
    loc="outside lower center",
    ncol=2,
)
fig.savefig(f"{F}/dust.png")
plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9))
B = R["by_altitude"]
h = [b["h"] for b in B]
ax[0].plot(h, [100 * b["ground"] for b in B], "s--", color=C["orange"], label="all tracks")
ax[0].plot(
    h,
    [100 * b["precision"] if b["precision"] is not None else np.nan for b in B],
    "o-",
    color=C["blue"],
    label="kept by the network",
)
ax[0].set(
    xlabel="altitude [m]",
    ylabel="tracks on the ground [%]",
    title="What the tracker follows",
    ylim=(0, 103),
    xlim=(35, 0),
)
ax[0].text(33, 34, "all tracks", color=C["orange"], fontsize=8)
ax[0].text(16.5, 90, "kept by network", color=C["blue"], fontsize=8)
for m, l in (
    ("consensus + gate", "agreeing tracks"),
    ("learned weights", "agreeing tracks the network trusts"),
):
    ax[1].plot(
        [int(n) for n in R["tune"][m]],
        list(R["tune"][m].values()),
        marker=M[m][1],
        color=M[m][0],
        ls=LS[list(M).index(m)],
        label=l,
    )
ax[1].set(
    xlabel="tracks needed to use an image",
    ylabel="velocity error [m/s]",
    title="12 validation descents",
    ylim=(0, 0.3),
)
for m, (c, mk, l) in M.items():
    ax[2].plot(
        range(3),
        [R["fusion"][str(q)][m]["v"][0] for q in Q],
        marker=mk,
        color=c,
        ls=LS[list(M).index(m) % 6],
        label=l,
    )
ax[2].axhline(0.3, color=C["light"], lw=0.8)
ax[2].set(
    yscale="log",
    xticks=range(3),
    xticklabels=["light", "medium", "heavy"],
    ylabel="velocity error [m/s]",
    title=f"{R['n_test']} test descents",
    yticks=[0.02, 0.05, 0.1, 0.2, 0.5, 1, 2],
    yticklabels=["0.02", "0.05", "0.1", "0.2", "0.5", "1", "2"],
)
ax[2].minorticks_off()
fig.legend(*ax[2].get_legend_handles_labels(), loc="outside lower center", ncol=3)
[letter(a, s) for a, s in zip(ax, "abc")]
fig.savefig(f"{F}/results.png")
