"""Paper 8 SENS (rules: pilot_SENS_prereg.md). Load-definition sensitivity + assumptions of the RB-ME bound.
Inputs: bme_*.npz (Kaggle dataset paper8-bme-data) + embedded ab_halves / ab_halves_block / unit_keys / RSME."""
import glob, json, sys, time, io, base64, numpy as np, pandas as pd
from scipy.stats import wilcoxon, norm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
T0 = time.time(); QUICK = "--quick" in sys.argv
SEEDS = 2 if QUICK else 20; NBOOT = 30 if QUICK else 300; CAL = 0.15

def emb(name, local):
    if "EMB" in globals() and name in EMB: return io.BytesIO(base64.b64decode(EMB[name]))
    return local
F = sorted(glob.glob("/kaggle/input/**/bme_*.npz", recursive=True)) or sorted(glob.glob("paper8/data/ncbme_upload/bme_*.npz"))
Z = {}
for f in F:
    for k, v in np.load(f, allow_pickle=True).items(): Z[k] = np.concatenate([Z[k], v]) if k in Z else v
def load_ab(name):
    AB = dict(np.load(emb(name, f"paper8/data/{name}.npz"), allow_pickle=True))
    s4 = AB["S4_s"].astype(str); ppl = sorted(set(s4))
    o = np.r_[np.flatnonzero(np.isin(s4, ppl[:33])), np.flatnonzero(np.isin(s4, ppl[33:]))]
    for f in ("s", "y", "A", "B"): AB["S4_" + f] = AB["S4_" + f][o]
    return AB
ABS = {"ALT": load_ab("ab_halves"), "BLOCK": load_ab("ab_halves_block")}
K = dict(np.load(emb("unit_keys", "paper8/data/unit_keys.npz"), allow_pickle=True))
RS = pd.read_csv(emb("RSME", "paper8/data/cog/RSME.txt"))
SETS = ["S2"] if QUICK else ["S1", "S2", "S4"]
for S in SETS:
    for AB in ABS.values(): assert (Z[S + "_s"].astype(str) == AB[S + "_s"].astype(str)).all() and (Z[S + "_y"] == AB[S + "_y"]).all(), S

def loso(s, y, X, C):
    def fold(te):
        tr, ts = s != te, s == te; sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=3000, C=C).fit(sc.transform(X[tr]), y[tr]); return ts, clf.predict_proba(sc.transform(X[ts])) @ clf.classes_
    out = np.zeros(len(y))
    for ts, v in Parallel(n_jobs=-1)(delayed(fold)(te) for te in np.unique(s)): out[ts] = v
    return out

def resid(x, s, y):
    r = x.copy()
    for p in np.unique(s):
        for l in np.unique(y):
            m = (s == p) & (y == l)
            if m.any(): r[m] -= r[m].mean()
    return r

def auc(x, i, j): return np.mean((x[i] > x[j]) + 0.5 * (x[i] == x[j]))
def reliab(sA, sB, s, y): return max(np.corrcoef(resid(sA, s, y), resid(sB, s, y))[0, 1], 0.05)

def scores(s, y, brain, A, B):
    return loso(s, y, brain, 0.05), loso(s, y, A, 1.0), loso(s, y, B, 1.0)

def stat(s, y, sb, sA, sB, rel, cal=CAL, gap=None, dirs=(0, 1), minpairs=20):
    st, br, bd = [], [], []
    for p in np.unique(s):
        m = s == p; L = y[m]; b, a_, b_ = sb[m], sA[m], sB[m]
        D = L[:, None] - L[None, :]; i, j = np.where((D > 0) if gap is None else (D == gap)); vals = []
        for d in dirs:
            mt, tst = (a_, b_) if d == 0 else (b_, a_)
            k = np.abs(mt[i] - mt[j]) <= cal
            if k.sum() < minpairs: vals = None; break
            ab = np.clip(auc(tst, i[k], j[k]), 1e-3, 1 - 1e-3); vals.append((auc(b, i[k], j[k]), norm.cdf(norm.ppf(ab) / np.sqrt(rel))))
        if vals: v = np.mean(vals, 0); br.append(v[0]); bd.append(v[1]); st.append(v[0] - v[1])
    st = np.array(st); p = wilcoxon(st, alternative="greater").pvalue if len(st) > 5 and np.any(st != 0) else np.nan
    return dict(n=int(len(st)), rel=float(rel), brain=float(np.mean(br)) if br else np.nan, bound=float(np.mean(bd)) if bd else np.nan,
                diff=float(st.mean()) if len(st) else np.nan, p=float(p))

def rbme(s, y, brain, A, B, **kw):
    sb, sA, sB = scores(s, y, brain, A, B); return stat(s, y, sb, sA, sB, reliab(sA, sB, s, y), **kw)

def felt_labels(S, fam):
    MAP = {"MATB_easy": ("MATBeasy", 0), "MATB_med": ("MATBmed", 1), "MATB_diff": ("MATBdiff", 2), "ZeroBack": ("zeroBACK", 0), "OneBack": ("oneBACK", 1), "TwoBack": ("twoBACK", 2)}
    r = RS[RS.condition.isin(MAP)].copy(); r["task"] = r.condition.map(lambda c: MAP[c][0]); r["lev"] = r.condition.map(lambda c: MAP[c][1])
    r = r[r.task.str.contains("MATB") == (fam == "matb")]; ter, rank = {}, {}
    for p, g in r.groupby("sbj"):
        if len(g) != 9: continue
        g = g.sort_values(["Score", "lev"]).assign(rk=np.arange(9))
        for row in g.itertuples(): ter[(str(p), f"ses-S{row.Session}", row.task)] = int(row.rk // 3); rank[(str(p), f"ses-S{row.Session}", row.task)] = int(row.rk)
    keys = [tuple(k.split("|")[:3]) for k in K[S + "_key"].astype(str)]
    return np.array([ter.get(k, -1) for k in keys]), np.array([rank.get(k, -1) for k in keys])

def run(S, label, s, y, brain, A, B, extra=None):
    t = time.time(); r = rbme(s, y, brain, A, B, **(extra or {})); r["sec"] = round(time.time() - t)
    print(S, label, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, f"{time.time()-T0:.0f}s", flush=True); return r

OUT = {"L": {}, "A": {}}
# ---------------- Part L + real-data parts of A ----------------
for S in SETS:
    s, y = Z[S + "_s"].astype(str), Z[S + "_y"].astype(int); brain = Z[S + "_brain"].astype(float)
    A, B = ABS["ALT"][S + "_A"].astype(float), ABS["ALT"][S + "_B"].astype(float); R = OUT["L"][S] = {}
    sb, sA, sB = scores(s, y, brain, A, B); rel = reliab(sA, sB, s, y)
    R["L0_difficulty"] = stat(s, y, sb, sA, sB, rel); print(S, "L0", R["L0_difficulty"], flush=True)
    m = y != 1; R["L1_extremes"] = run(S, "L1", s[m], (y[m] > 0).astype(int), brain[m], A[m], B[m])
    R["L1b_extremes_min5pairs_EXPLORATORY"] = run(S, "L1b", s[m], (y[m] > 0).astype(int), brain[m], A[m], B[m], dict(minpairs=5))
    R["L2_adjacent"] = stat(s, y, sb, sA, sB, rel, gap=1); print(S, "L2", R["L2_adjacent"], flush=True)
    if S in ("S1", "S2"):
        ter, rk = felt_labels(S, "matb" if S == "S2" else "nback"); ok = ter >= 0
        R["L3_felt_tertile"] = run(S, "L3", s[ok], ter[ok], brain[ok], A[ok], B[ok])
        ag = ok & (ter == y); R["L4_agree_subset"] = run(S, "L4", s[ag], y[ag], brain[ag], A[ag], B[ag]); R["L4_agree_subset"]["share_units"] = float(ag.sum() / ok.sum())
        R["L5_felt_rank"] = run(S, "L5", s[ok], rk[ok], brain[ok], A[ok], B[ok])
    # A1 reliability bootstrap (people), generous bound with lower limit
    ppl = np.unique(s); g = np.random.default_rng(0); rels = []
    rA, rB = resid(sA, s, y), resid(sB, s, y); idx = {p: np.flatnonzero(s == p) for p in ppl}
    for _ in range(NBOOT):
        ii = np.concatenate([idx[p] for p in g.choice(ppl, len(ppl))]); rels.append(np.corrcoef(rA[ii], rB[ii])[0, 1])
    lo, hi = np.percentile(rels, [2.5, 97.5]); OUT["A"].setdefault(S, {})
    OUT["A"][S]["A1_rel_CI"] = [float(lo), float(hi)]
    OUT["A"][S]["A1_lower_rel"] = stat(s, y, sb, sA, sB, max(lo, 0.05))
    # A2a BLOCK halves
    Ab, Bb = ABS["BLOCK"][S + "_A"].astype(float), ABS["BLOCK"][S + "_B"].astype(float)
    sAb, sBb = loso(s, y, Ab, 1.0), loso(s, y, Bb, 1.0)
    OUT["A"][S]["A2a_block_halves"] = stat(s, y, sb, sAb, sBb, reliab(sAb, sBb, s, y))
    # A4 directions, A5 calipers
    OUT["A"][S]["A4_matchA_testB"] = stat(s, y, sb, sA, sB, rel, dirs=(0,)); OUT["A"][S]["A4_matchB_testA"] = stat(s, y, sb, sA, sB, rel, dirs=(1,))
    for c in (0.05, 0.10, 0.15, 0.25): OUT["A"][S][f"A5_cal_{c}"] = stat(s, y, sb, sA, sB, rel, cal=c)
    print(S, "A-real", json.dumps(OUT["A"][S], default=float)[:900], f"{time.time()-T0:.0f}s", flush=True)
    json.dump(OUT, open("sens_results.json", "w"), indent=1, default=float)

# ---------------- Part A simulations (NULL = brain reads only true performance) ----------------
def sim(S, kind, sd, r_err=0.0, skew=False, lap=False, tanh=False, pos=False):
    s, y = Z[S + "_s"].astype(str), Z[S + "_y"].astype(int); A, B = ABS["ALT"][S + "_A"].astype(float), ABS["ALT"][S + "_B"].astype(float)
    g = np.random.default_rng(sd); T = (A + B) / 2
    if skew: T = np.exp((T - T.mean(0)) / T.std(0))
    T = (T - T.mean(0)) / T.std(0); nz = 0.5
    e = (lambda: g.laplace(scale=nz / np.sqrt(2), size=T.shape)) if lap else (lambda: g.normal(scale=nz, size=T.shape))
    c = e(); hA = T + np.sqrt(r_err) * c + np.sqrt(1 - r_err) * e(); hB = T + np.sqrt(r_err) * c + np.sqrt(1 - r_err) * e()
    Tr = np.tanh(2 * T) if tanh else T
    X = Tr @ g.normal(size=(T.shape[1], 20)) / np.sqrt(T.shape[1]) + g.normal(size=(len(T), 20))
    if pos: X += 0.3 * (y - y.mean())[:, None] * g.normal(size=20)[None, :]
    return rbme(s, y, X, hA, hB)
SIMS = {"base": {}, "corr0.1": dict(r_err=.1), "corr0.2": dict(r_err=.2), "corr0.3": dict(r_err=.3), "skewed_T": dict(skew=True),
        "laplace_err": dict(lap=True), "tanh_reader": dict(tanh=True), "POS_base": dict(pos=True), "POS_corr0.3": dict(pos=True, r_err=.3)}
for S in [x for x in SETS if x in ("S1", "S2")]:
    OUT["A"].setdefault(S, {})["sims"] = {}
    for nm, kw in SIMS.items():
        v = [sim(S, nm, sd, **kw) for sd in range(SEEDS)]
        claims = float(np.mean([(x["diff"] > 0) and (x["p"] < .01) for x in v]))
        OUT["A"][S]["sims"][nm] = dict(rate_beyond=claims, mean_diff=float(np.mean([x["diff"] for x in v])), mean_rel=float(np.mean([x["rel"] for x in v])))
        print(S, "SIM", nm, OUT["A"][S]["sims"][nm], f"{time.time()-T0:.0f}s", flush=True)
        json.dump(OUT, open("sens_results.json", "w"), indent=1, default=float)

# ---------------- decisions (pre-registered) ----------------
L = OUT["L"].get("S2", {}); bey = lambda r: r and r["diff"] > 0 and r["p"] < .01
dec = {"MATB_robust_difficulty_defs": all(bey(L.get(k)) for k in ("L0_difficulty", "L2_adjacent")),
       "MATB_beyond_felt_L3": bool(bey(L.get("L3_felt_tertile"))), "MATB_beyond_felt_L5": bool(bey(L.get("L5_felt_rank"))),
       "memory_any_beyond": [f"{S}:{k}" for S in ("S1", "S4") for k, r in OUT["L"].get(S, {}).items() if bey(r)],
       "MATB_robust_rel_lower": bool(bey(OUT["A"].get("S2", {}).get("A1_lower_rel"))),
       "harmless": {f"{S}:{k}": v["rate_beyond"] <= .10 for S in OUT["A"] for k, v in OUT["A"][S].get("sims", {}).items() if not k.startswith("POS")}}
OUT["decisions"] = dec; print("DECISIONS", json.dumps(dec, indent=1), f"total {time.time()-T0:.0f}s")
json.dump(OUT, open("sens_results.json", "w"), indent=1, default=float)
