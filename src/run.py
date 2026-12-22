import json, os, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
from fusion import *

here = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(here, "..", "results")
cv2.setNumThreads(1)
TAUS = (1.0, 2.0, 3.5)
CACHE = os.environ.get("DUST_CACHE", "/tmp/dust")


def prepare(seed):
    """Render one flight, track it, keep tracks, patches and labels; images only for the example."""
    f = f"{CACHE}/{seed}.pkl"
    if os.path.exists(f):
        return f
    F = flight(seed, TAUS)
    T = {}
    for q in TAUS:
        T[q] = []
        for i in range(len(F["k"]) - 1):
            a, b = F["img"][q][i], F["img"][q][i + 1]
            p, z, fb = tracks(a, b)
            x, st = patches(a, b, p, z)
            T[q].append(
                dict(
                    p=p,
                    q=z,
                    x=x.astype(np.float16),
                    s=side(p, z, st, F["alt"][i], fb),
                    e=label(F, i, p, z) if len(p) else np.zeros(0),
                )
            )
    G_ = {k: F[k] for k in ("t", "P", "V", "A", "R", "k", "alt", "seed")}
    G_["T"] = T
    if seed == 201:
        G_["img"] = {q: F["img"][q] for q in TAUS}
    os.makedirs(CACHE, exist_ok=True)
    pickle.dump(G_, open(f, "wb"))
    return f


def auc(s, y):
    o = np.argsort(s)
    r = np.empty(len(s))
    r[o] = np.arange(1, len(s) + 1)
    n = y.sum()
    return float((r[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))


def dataset(files, stride=1):
    X, S, Y, H = [], [], [], []
    for f in files:
        F = pickle.load(open(f, "rb"))
        for q in TAUS:
            for i in range(0, len(F["k"]) - 1, stride):
                if F["alt"][i] < H_ON and len(F["T"][q][i]["p"]):
                    t = F["T"][q][i]
                    X.append(t["x"])
                    S.append(t["s"])
                    Y.append(t["e"] < 1.5)
                    H.append(np.full(len(t["e"]), F["alt"][i]))
    return np.concatenate(X), np.concatenate(S), np.concatenate(Y), np.concatenate(H)


if __name__ == "__main__":
    t = time.time()
    TR, VA, TE = list(range(1, 17)), list(range(101, 113)), list(range(201, 231))
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 2))) as ex:
        files = dict(zip(TR + VA + TE, ex.map(prepare, TR + VA + TE)))
    print("flights", round(time.time() - t), flush=True)
    X, S, Y, _ = dataset([files[s] for s in TR])
    Xv, Sv, Yv, _ = dataset([files[s] for s in VA[:4]], 2)
    print("tracks", len(Y), Y.mean(), flush=True)
    torch.set_num_threads(int(os.environ.get("THREADS", 2)))
    torch.manual_seed(0)
    net = Reliability()
    opt = torch.optim.Adam(net.parameters(), 1.5e-3)
    lf = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(0)
    T = lambda a: torch.from_numpy(a.astype(np.float32))
    hist = []
    ev = lambda X, S: np.concatenate(
        [
            torch.sigmoid(net(T(X[j : j + 4096]), T(S[j : j + 4096]))).detach().numpy()
            for j in range(0, len(X), 4096)
        ]
    )
    done = os.path.exists(f"{OUT}/reliability.pt")
    if done:
        net.load_state_dict(torch.load(f"{OUT}/reliability.pt"))
        net.eval()
        hist = [auc(ev(Xv, Sv), Yv)]
    for ep in range(0 if done else 8):
        o = rng.permutation(len(Y))
        net.train()
        for g in opt.param_groups:
            g["lr"] = 1.5e-3 * (1 - ep / 8)
        for j in range(0, len(o) - 255, 256):
            k = np.sort(o[j : j + 256])
            l = lf(net(T(X[k]), T(S[k])), T(Y[k]))
            opt.zero_grad()
            l.backward()
            opt.step()
        net.eval()
        hist.append(auc(ev(Xv, Sv), Yv))
        print(ep, round(hist[-1], 4), round(time.time() - t), flush=True)
    torch.save(net.state_dict(), f"{OUT}/reliability.pt")
    Xt, St, Yt, Ht = dataset([files[s] for s in TE], 2)
    P_ = ev(Xt, St)
    b = np.array([0, 2, 5, 10, 15, 20, 25, 30, 35])
    A = {
        "learned": auc(P_, Yt),
        "forward-backward error": auc(-St[:, 9], Yt),
        "contrast": auc(St[:, 6], Yt),
    }
    cal = [
        (float(P_[m].mean()), float(Yt[m].mean()), int(m.sum()))
        for m in ((P_ >= a) & (P_ < a + 0.1 + 1e-9) for a in np.arange(0, 1, 0.1))
        if m.sum() > 50
    ]
    by = []
    for a, c in zip(b, b[1:]):
        m = (Ht >= a) & (Ht < c)
        g = P_[m] > 0.5
        by.append(
            dict(
                h=(a + c) / 2,
                ground=float(Yt[m].mean()),
                kept=float(g.mean()),
                precision=float(Yt[m][g].mean()) if g.any() else None,
                recall=float(g[Yt[m]].mean()) if Yt[m].any() else None,
            )
        )
    print(A, by, flush=True)
    NEED, tune = (3, 8, 20, 40, 60, 80, 100), {}
    # how many agreeing tracks the camera modes ask for is chosen on the validation flights
    VF = [pickle.load(open(files[s], "rb")) for s in VA]
    VP = [
        {
            q: [ev(z.pop("x"), z.pop("s")) if len(z["p"]) else np.zeros(0) for z in F["T"][q]]
            for q in TAUS
        }
        for F in VF
    ]
    for m in ("consensus + gate", "learned weights"):
        for n in NEED:
            v = [
                np.hypot(
                    *(
                        fuse(F, F["T"][q], m, p[q], u, q, (n, n))[0][-1, 3:5]
                        - F["V"][F["k"][-1]][:2]
                    )
                )
                for F, p in zip(VF, VP)
                for q in TAUS
                for u in range(3)
            ]
            tune.setdefault(m, {})[n] = float(np.sqrt(np.mean(np.square(v))))
            print("need", m, n, round(tune[m][n], 3), flush=True)
    need = tuple(min(tune[m], key=tune[m].get) for m in ("consensus + gate", "learned weights"))
    del VF, VP
    E = {q: {m: [] for m in MODES} for q in TAUS}
    ex = {}
    for s in TE:
        F = pickle.load(open(files[s], "rb"))
        for q in TAUS:
            pr = [ev(z["x"], z["s"]) if len(z["p"]) else np.zeros(0) for z in F["T"][q]]
            j = int(np.argmax(F["alt"] < H_ON))
            tr = np.c_[F["P"][F["k"]], F["V"][F["k"]]]
            for m in MODES:
                F.pop("sf", None)
                X_, sg, us = fuse(F, F["T"][q], m, pr, 0, q, need)
                e = X_ - tr
                E[q][m].append(
                    dict(
                        v=float(np.hypot(*e[-1, 3:5])),
                        vmax=float(np.hypot(*e[j:, 3:5].T).max()),
                        drift=float(np.hypot(*(e[-1, :2] - e[j, :2]))),
                        nis=float((e[-1, 3:5] ** 2 / sg[-1, 3:5] ** 2).mean()),
                        used=float(us[j:].mean()),
                        last=float(F["alt"][1:][us].min()) if us.any() else 60.0,
                    )
                )
                if s == 201:
                    ex[(q, m)] = (X_, sg, us)
            if s == 201:
                ex[(q, "prob")] = pr
        if s == 201:
            ex["F"] = {k: F[k] for k in ("k", "t", "P", "V", "alt")}
            ii = [int(np.argmin(abs(F["alt"] - h))) for h in (30, 18, 9, 4)]
            ex["img"] = {q: [F["img"][q][i] for i in ii] for q in TAUS}
            ex["tr"] = {
                q: [
                    (F["T"][q][i]["p"], F["T"][q][i]["q"], F["T"][q][i]["e"], ex[(q, "prob")][i])
                    for i in ii
                ]
                for q in TAUS
            }
            ex["h"] = [float(F["alt"][i]) for i in ii]
    R = {
        str(q): {
            m: {
                k: [
                    (
                        float(np.sqrt(np.mean([x[k] ** 2 for x in v])))
                        if k in ("v", "drift", "vmax")
                        else float(np.mean([x[k] for x in v]))
                    ),
                    float(np.percentile([x[k] for x in v], 95)),
                ]
                for k in v[0]
            }
            | dict(over=float(np.mean([x["v"] > 0.3 for x in v])))
            for m, v in e.items()
        }
        for q, e in E.items()
    }
    json.dump(
        dict(
            fusion=R,
            raw={str(q): e for q, e in E.items()},
            auc=A,
            calibration=cal,
            by_altitude=by,
            val_auc=hist,
            tracks=len(Y),
            tune=tune,
            need=need,
            n_test=len(TE),
        ),
        open(f"{OUT}/results.json", "w"),
    )
    pickle.dump(ex, open(f"{OUT}/example.pkl", "wb"))
    for q in R:
        print(q)
        [
            print(
                "   %-26s" % m,
                {
                    k: (np.round(x, 3).tolist() if isinstance(x, list) else round(x, 3))
                    for k, x in v.items()
                },
            )
            for m, v in R[q].items()
        ]
    print(round(time.time() - t))
