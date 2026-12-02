"""Paper 8 revision checks RV1-RV3 (rules: pilot_REVISION_prereg.md). Light laptop job."""
import sys, json, numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
sys.argv = ["x"]
src = open("kaggle/rbme.py", encoding="utf8").read()
src = src.replace('F = sorted(glob.glob("/kaggle/input/**/bme_*.npz", recursive=True)) or sorted(glob.glob("../data/ncbme_upload/bme_*.npz"))',
                  'F = sorted(glob.glob("data/ncbme_upload/bme_*.npz"))').replace('or glob.glob("../data/ab_halves.npz"))[0]', 'or glob.glob("data/ab_halves.npz"))[0]')
exec(src[:src.index("res = {}\nfor S in SET:")])
K = dict(np.load("data/unit_keys.npz", allow_pickle=True))
def bacc(y, p): return float(np.mean([np.mean(p[y == c] == c) for c in np.unique(y)]))
OUT = {}

# ---------- RV1 ----------
rs = pd.read_csv("data/cog/RSME.txt")
MAP = {"MATB_easy": ("MATBeasy", 0), "MATB_med": ("MATBmed", 1), "MATB_diff": ("MATBdiff", 2), "ZeroBack": ("zeroBACK", 0), "OneBack": ("oneBACK", 1), "TwoBack": ("twoBACK", 2)}
rs = rs[rs.condition.isin(MAP)].copy(); rs["task"] = rs.condition.map(lambda c: MAP[c][0]); rs["lev"] = rs.condition.map(lambda c: MAP[c][1])
rs["fam"] = rs.task.map(lambda t: "matb" if "MATB" in t else "nback")
for fam, S in (("nback", "S1"), ("matb", "S2")):
    r = rs[rs.fam == fam]; rhos = []
    for p, g in r.groupby("sbj"):
        if g.Score.nunique() > 1: rhos.append(spearmanr(g.lev, g.Score)[0])
    rhos = np.array(rhos); OUT[f"RV1a_{fam}"] = dict(n=len(rhos), median_rho=float(np.median(rhos)), share_pos=float(np.mean(rhos > 0)), p=float(wilcoxon(rhos, alternative="greater").pvalue))
    # felt-workload labels
    lab = {}
    for p, g in r.groupby("sbj"):
        g = g.sort_values(["Score", "lev"]); g = g.assign(rank=np.arange(len(g)))
        for row in g.itertuples(): lab[(str(p), f"ses-S{row.Session}", row.task)] = int(min(row.rank // 3, 2)) if len(g) == 9 else None
    keys = K[S + "_key"].astype(str); s = Z[S + "_s"].astype(str); brain = Z[S + "_brain"].astype(float); A, B = AB[S + "_A"].astype(float), AB[S + "_B"].astype(float)
    yf = np.array([lab.get(tuple(k.split("|")[:3])) if lab.get(tuple(k.split("|")[:3])) is not None else -1 for k in keys]); ok = yf >= 0
    s2, y2, br, A2, B2 = s[ok], yf[ok], brain[ok], A[ok], B[ok]; y_old = Z[S + "_y"].astype(int)[ok]
    agree = float(np.mean(y2 == y_old)); res = {"units": int(ok.sum()), "agree_with_difficulty": agree}
    for nm, X, C in (("BEH", (A2 + B2) / 2, 1.0), ("BRAIN", br, .05), ("FUSED", np.c_[(A2 + B2) / 2, br], .05)):
        acc = []
        for te in np.unique(s2):
            tr, ts = s2 != te, s2 == te; sc = StandardScaler().fit(X[tr]); clf = LogisticRegression(max_iter=3000, C=C).fit(sc.transform(X[tr]), y2[tr])
            acc.append(bacc(y2[ts], clf.predict(sc.transform(X[ts]))))
        res[nm] = float(np.mean(acc))
    res["RBME"] = rbme(s2, y2, br, A2, B2)[0]; OUT[f"RV1b_{fam}"] = res
    print("RV1", fam, OUT[f"RV1a_{fam}"], res, flush=True)

# ---------- RV2 ----------
def sim(S, sd, kind, seed):
    s, y = Z[S + "_s"].astype(str), Z[S + "_y"].astype(int); T = (AB[S + "_A"] + AB[S + "_B"]).astype(float) / 2
    g = np.random.default_rng(seed); X = T + g.normal(scale=0.2, size=T.shape)
    if kind == "laplace": eA, eB = g.laplace(scale=sd / np.sqrt(2), size=T.shape), g.laplace(scale=sd / np.sqrt(2), size=T.shape)
    elif kind == "hetero": f = (1 + y)[:, None] / 2.0; eA, eB = g.normal(size=T.shape) * sd * f, g.normal(size=T.shape) * sd * f
    elif kind == "corr":
        z0, z1, z2 = g.normal(size=(3,) + T.shape); c = 0.3; eA, eB = sd * (np.sqrt(c) * z0 + np.sqrt(1 - c) * z1), sd * (np.sqrt(c) * z0 + np.sqrt(1 - c) * z2)
    else: eA, eB = g.normal(scale=sd, size=T.shape), g.normal(scale=sd, size=T.shape)
    return rbme(s, y, X, T + eA, T + eB)[0]
for S in ("S1", "S2"):
    for sd in (1.5, 1.0, 0.65, 0.33):
        for kind in ("gauss", "laplace", "hetero", "corr"):
            if kind != "gauss" and sd != 0.65: continue
            v = [sim(S, sd, kind, k) for k in range(20)]
            OUT[f"RV2_{S}_{kind}_sd{sd}"] = dict(rel=float(np.mean([x["rel"] for x in v])), mean_diff=float(np.mean([x["diff"] for x in v])), false_claim=float(np.mean([x["p"] < .01 for x in v])))
            print("RV2", S, kind, sd, OUT[f"RV2_{S}_{kind}_sd{sd}"], flush=True)

# ---------- RV3 ----------
for S in ("S1", "S2", "S4"):
    s, y = Z[S + "_s"].astype(str), Z[S + "_y"].astype(int); X = Z[S + "_brain"].astype(float); accs = []
    ses = dict(np.load("data/ses_info.npz", allow_pickle=True)).get(S + "_ses") if S != "S4" else None
    for p in np.unique(s):
        m = s == p; Xp, yp = X[m], y[m]
        if ses is not None:
            sp = ses[m]; pr = np.zeros(len(yp), int)
            for te in np.unique(sp):
                tr = sp != te; sc = StandardScaler().fit(Xp[tr]); pr[~tr] = LogisticRegression(max_iter=3000, C=.05).fit(sc.transform(Xp[tr]), yp[tr]).predict(sc.transform(Xp[~tr]))
        else:
            pr = np.zeros(len(yp), int)
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xp, yp):
                sc = StandardScaler().fit(Xp[tr]); pr[te] = LogisticRegression(max_iter=3000, C=.05).fit(sc.transform(Xp[tr]), yp[tr]).predict(sc.transform(Xp[te]))
        accs.append(bacc(yp, pr))
    OUT[f"RV3_{S}"] = dict(within_person_bacc=float(np.mean(accs)), sd=float(np.std(accs))); print("RV3", S, OUT[f"RV3_{S}"], flush=True)

ok_a = all(OUT[f"RV1a_{f}"]["median_rho"] > .5 and OUT[f"RV1a_{f}"]["p"] < .01 for f in ("nback", "matb"))
ok_2 = all(v["mean_diff"] <= .02 and v["false_claim"] <= .10 for k, v in OUT.items() if k.startswith("RV2") and "gauss" in k)
print("RV1a", ok_a, "| RV2", ok_2); json.dump(OUT, open("revision_checks_results.json", "w"), indent=1)
