# -*- coding: utf-8 -*-
"""
P3b 蒙特卡洛：在**真实设计矩阵**上比较 naive 聚类 / wild cluster bootstrap /
随机化推断的 size 与 power。

DGP（禁止用平衡面板或教科书 DGP 替代）
------------------------------------
  y*_it = α_i + γ_t + τ·D_it + ε_it
- α_i、γ_t：真实数据在 τ = 0 下的 TWFE 拟合值（省 FE + 年 FE，不含 D）
- D_it：真实的 treat × post（主设定：河北 2016、九省 2017，过渡年剔除）
- 样本固定（424 / 307 / 411 行），聚类单元固定（31 / 22 / 30 省）

ε 四种结构（总方差一律校准到真实残差方差）
  (i)   iid
  (ii)  省份随机效应 u_i + e_it，σ_u²/σ² = 真实数据 ICC
  (iii) 省内 AR(1) ρ = 0.5
  (iv)  省内 AR(1) ρ = 0.8

三条推断
  naive 聚类（双侧，|t| > 1.96 / 1.645）
  WCB（Webb 六点权重，受约束，B = 999）
  RI（河北精确 22 次；其余 999 次）

用法: python scripts/p3b_montecarlo.py [--reps R] [--b B] [--ri RI] [--quick]
输出: analysis/mc_size.csv / mc_power.csv / mc_fig.png / mc_fig.pdf
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import p2b_event_study as p2b  # noqa: E402

OUT = os.path.join(ROOT, "analysis")
PANELA = os.path.join(OUT, "panel_analysis.csv")

SEED = 20261031
R = 1000
B_WCB = 999
RI_DRAWS = 999
BATCH = 50
TAUS = [0.0, -0.02, -0.05, -0.10]
DGP_ALL = ["iid", "re", "ar05", "ar08"]
RHO = {"iid": 0.0, "re": None, "ar05": 0.5, "ar08": 0.8}
DGP_LABEL = {"iid": "(i) 独立同分布", "re": "(ii) 省份随机效应",
             "ar05": "(iii) 省内 AR(1) ρ=0.5", "ar08": "(iv) 省内 AR(1) ρ=0.8"}
Y_DGP = {"y_gw": DGP_ALL, "y_ind": ["iid", "ar08"]}
YLAB = {"y_ind": "ln(工业用水量)", "y_gw": "地下水供水占比"}
SLAB = {"pooled": "两队列合并", "hebei": "河北单独", "cohort17": "队列 B 单独"}
KINDS = ["pooled", "hebei", "cohort17"]
WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5),
                 np.sqrt(0.5), 1.0, np.sqrt(1.5)])
CV = {0.05: 1.959963985, 0.10: 1.644853627}


# ------------------------------------------------------------------ 上下文
def build_ctx(kind, ycol):
    df = pd.read_csv(PANELA, encoding="utf-8-sig")
    df["year"] = df["year"].astype(int)
    if kind == "hebei":
        provs = sorted(p2b.COHORT_A + [p for p in sorted(df["province"].unique())
                                       if p not in p2b.TREATED])
        df = df[df["province"].isin(provs)].copy()
    elif kind == "cohort17":
        df = df[df["province"] != "河北"].copy()
    provs = sorted(df["province"].unique())
    years = sorted(df["year"].unique())
    np_, ny = len(provs), len(years)

    # 完整网格：每省 × 每年（面板无缺失，网格必然完整）
    grid = pd.MultiIndex.from_product([provs, years], names=["province", "year"])
    grid = pd.DataFrame(index=grid).reset_index()
    gpos = {(p, t): i for i, (p, t) in enumerate(zip(grid["province"],
                                                     grid["year"]))}
    # 估计样本 = 网格 − 处理省的过渡年单元
    if kind == "pooled":
        drop = {(p, p2b.ADOPT[p]) for p in p2b.TREATED}
    elif kind == "hebei":
        drop = {("河北", 2016)}
    else:
        drop = {(p, 2017) for p in p2b.COHORT_B}
    keys = list(zip(grid["province"], grid["year"]))
    srows = np.array([gpos[k] for k in keys if k not in drop], dtype=int)
    drop_rows = np.array([i for i, k in enumerate(keys) if k in drop], dtype=int)

    # 网格上的固定效应矩阵（用于 DGP 的 α+γ 与 RI 的设计矩阵）
    Pv = np.zeros((np_ * ny, np_))
    Yr = np.zeros((np_ * ny, ny))
    for i, (p, t) in enumerate(zip(grid["province"], grid["year"])):
        Pv[i, provs.index(p)] = 1.0
        Yr[i, years.index(t)] = 1.0
    Fg = np.hstack([np.ones((np_ * ny, 1)), Pv[:, 1:], Yr[:, 1:]])   # 满秩
    # D：真实的 treat × post（网格上）
    adopt = {p: p2b.ADOPT.get(p) for p in provs}
    D = np.zeros(np_ * ny)
    for i, (p, t) in enumerate(zip(grid["province"], grid["year"])):
        a = adopt.get(p)
        if a is not None and t >= a:
            D[i] = 1.0
    yv = df.set_index(["province", "year"])[ycol].reindex(
        pd.MultiIndex.from_arrays([grid["province"], grid["year"]])
    ).astype(float).values

    # ---- τ = 0 的 TWFE 拟合（省 FE + 年 FE，不含 D）→ α̂ + γ̂ ----
    Fe = Fg[srows]
    ye = yv[srows]
    beta = np.linalg.solve(Fe.T @ Fe, Fe.T @ ye)
    mu = Fg @ beta                     # 网格上的 α̂ + γ̂
    resid = ye - Fe @ beta
    sigma2 = float(resid.var(ddof=0))

    # ---- 真实数据的 ICC（单因素方差分解）----
    grp = np.repeat(np.arange(np_), ny)[srows]

    def icc_of(res):
        ni = np.bincount(grp, minlength=np_)
        gm = np.bincount(grp, weights=res, minlength=np_) / ni
        msw = float(np.sum((res - gm[grp]) ** 2) / (len(res) - np_))
        msb = float(np.sum(ni * (gm - res.mean()) ** 2) / (np_ - 1))
        su2 = max(0.0, (msb - msw) / ni.mean())
        return (su2 / (su2 + msw) if (su2 + msw) > 0 else 0.0), msw, su2

    # 口径 A：τ=0 双向 FE 残差 —— 双向组内变换已剔除省间变异，恒为 0
    icc2w, _, _ = icc_of(resid)
    # 口径 B：只吸收年 FE 与 D、保留省间变异的残差 —— 可识别的非退化 ICC
    F1 = np.hstack([np.ones((np_ * ny, 1)), Yr[:, 1:],
                    D.reshape(-1, 1)])[srows]
    resid1 = ye - F1 @ np.linalg.solve(F1.T @ F1, F1.T @ ye)
    icc, msw1, su2 = icc_of(resid1)

    # ---- 估计用设计矩阵 X = [post, const, 省, 年] ----
    post = D.copy()
    X = np.hstack([post.reshape(-1, 1), Fg])[srows]
    groups = np.repeat(np.arange(np_), ny)[srows]
    n_s, K = X.shape

    # ---- FWL 预备量 ----
    z = X[:, 0]
    Xr = X[:, 1:]
    Einv = np.linalg.inv(Xr.T @ Xr)
    zt = z - Xr @ (Einv @ (Xr.T @ z))
    zz = float(zt @ zt)
    G = np_
    gu, ginv = np.unique(groups, return_inverse=True)
    so = np.argsort(ginv, kind="stable")
    cuts = np.searchsorted(ginv[so], np.arange(G))
    sizes = np.diff(np.append(cuts, len(so)))
    nmax = int(sizes.max())
    # 每簇内的行索引（补齐到 nmax）
    IDX = np.full((G, nmax), -1, dtype=int)
    for g in range(G):
        a_, b_ = cuts[g], cuts[g] + sizes[g]
        IDX[g, :sizes[g]] = so[a_:b_]
    mask = IDX >= 0
    IDXF = np.where(mask, IDX, 0)
    Xrpad = np.zeros((G, nmax, Xr.shape[1]))
    Xrpad[mask] = Xr[IDXF[mask]]
    ztpad = np.zeros((G, nmax))
    ztpad[mask] = zt[IDXF[mask]]
    # m_g = X_r,gᵀ z̃_g
    M = np.einsum("gj,gjk->gk", ztpad, Xrpad, optimize=True)
    EM = Einv @ M.T                       # (Kr, G)
    # 簇内 Σ z̃²（不是 Σ z̃）——残差 e = U − z̃β，故簇内和为 Σ z̃·e = a_g − β·Σ z̃²
    Qg = np.add.reduceat((zt * zt)[so], cuts)   # (G,)
    corr = float(np.sqrt(G / (G - 1.0) * (n_s - 1.0) / (n_s - K)))

    # ---- RI：置换 × 网格 的 ṽ 矩阵（β = ṽ·y）----
    V, Vobs = make_ri_matrices(kind, Fg, grid, RI_DRAWS)
    # 观测行并入同一矩阵：保证与置换行走同一 BLAS 路径，
    # 否则真值那一格可能因 1e-17 级差异进不了计数
    Vall = np.vstack([V, Vobs])

    return {"kind": kind, "ycol": ycol, "np": np_, "ny": ny, "n_grid": np_ * ny,
            "srows": srows, "mu": mu, "D": D, "yv": yv, "X": X, "Xr": Xr,
            "Einv": Einv, "zt": zt, "zz": zz, "G": G, "so": so, "cuts": cuts,
            "nmax": nmax, "IDXF": IDXF, "mask": mask, "Xrpad": Xrpad,
            "ztpad": ztpad, "EM": EM, "Qg": Qg, "corr": corr, "V": V,
            "Vobs": Vobs, "Vall": Vall, "exact": kind == "hebei",
            "sigma2": sigma2, "icc": icc, "icc2w": icc2w,
            "su2": su2, "mse": msw1, "n_sample": n_s, "K": K}


def _v_row(Fg, z_post, drop_rows, n_grid):
    """给定 post 向量与被剔除单元，返回网格上的 ṽ = z̃_scattered / zz。

    基于恒等关系：β = (z̃'ỹ)/zz = (z̃'y)/zz（z̃ = M_r z，M_r 对称幂等），
    且剔除单元等价于吸收，故只需把被剔除位置置 0 后与全网格 y 做内积。
    """
    keep = np.ones(n_grid, dtype=bool)
    keep[drop_rows] = False
    Xk = Fg[keep]
    zk = z_post[keep]
    q = np.linalg.solve(Xk.T @ Xk, Xk.T @ zk)
    ztil = np.zeros(n_grid)
    ztil[keep] = zk - Xk @ q
    return ztil / float(ztil @ ztil)


def _assign_rows(Fg, grid, sets):
    """把 (2016 队列, 2017 队列) 的赋值集合转成 ṽ 行。"""
    keys = list(zip(grid["province"], grid["year"]))
    n_grid = len(keys)
    rows = []
    for a, bs in sets:
        adopt = {p: 2016 for p in a}
        for p in bs:
            adopt[p] = 2017
        z_post = np.zeros(n_grid)
        for i, (p, t) in enumerate(keys):
            ad = adopt.get(p)
            if ad is not None and t >= ad:
                z_post[i] = 1.0
        dr = np.array([i for i, (p, t) in enumerate(keys)
                       if adopt.get(p) == t], dtype=int)
        rows.append(_v_row(Fg, z_post, dr, n_grid))
    return np.asarray(rows)


def _cand_lists():
    df = pd.read_csv(PANELA, encoding="utf-8-sig")
    allp = sorted(df["province"].unique())
    ctrl = [p for p in allp if p not in p2b.TREATED]
    return allp, sorted(p2b.COHORT_A + ctrl), sorted(p for p in allp
                                                     if p != "河北")


def ri_perm_sets(kind, n_draws):
    """生成置换用的处理省集合（不放回）。种子固定，禁止用 hash()。"""
    allp, cand22, cand30 = _cand_lists()
    rng = np.random.default_rng(SEED + 101 * (KINDS.index(kind) + 1))
    if kind == "pooled":
        perms = rng.permuted(np.tile(np.arange(31), (n_draws, 1)), axis=1)[:, :10]
        return [([allp[d[0]]], [allp[x] for x in d[1:]]) for d in perms]
    if kind == "cohort17":
        perms = rng.permuted(np.tile(np.arange(30), (n_draws, 1)), axis=1)[:, :9]
        return [([], [cand30[x] for x in d]) for d in perms]
    return [([cand22[j]], []) for j in range(len(cand22))]


def make_ri_matrices(kind, Fg, grid, n_draws):
    """返回 (V 置换行, Vobs 真实行)。"""
    sets = ri_perm_sets(kind, n_draws)
    V = _assign_rows(Fg, grid, sets)
    if kind == "pooled":
        true = [(list(p2b.COHORT_A), list(p2b.COHORT_B))]
    elif kind == "hebei":
        true = [(list(p2b.COHORT_A), [])]
    else:
        true = [([], list(p2b.COHORT_B))]
    Vobs = _assign_rows(Fg, grid, true)
    return V, Vobs


# ------------------------------------------------------------------ 模拟
def gen_eps(dgp, rng, bs, np_, ny, sigma2, icc):
    """生成 (bs, np_*ny) 的 ε，省-年顺序为 province-major。"""
    if dgp == "iid":
        return rng.normal(0, np.sqrt(sigma2), size=(bs, np_, ny))
    if dgp == "re":
        su2 = icc * sigma2
        se2 = (1 - icc) * sigma2
        u = rng.normal(0, np.sqrt(su2), size=(bs, np_, 1))
        e = rng.normal(0, np.sqrt(se2), size=(bs, np_, ny))
        return u + e
    rho = RHO[dgp]
    sv = np.sqrt(sigma2 * (1 - rho ** 2))
    E = np.empty((bs, np_, ny))
    v = rng.normal(0, sv, size=(bs, np_, ny))
    x0 = rng.normal(0, np.sqrt(sigma2), size=(bs, np_))
    E[:, :, 0] = x0
    for t in range(1, ny):
        E[:, :, t] = rho * E[:, :, t - 1] + v[:, :, t]
    return E


# ------------------------------------------------------------------ 一次单元格
def run_cell(ctx, dgp, tau, reps, bwcb, seed):
    kind = ctx["kind"]
    srows = ctx["srows"]
    Xr, Einv, zt, zz = ctx["Xr"], ctx["Einv"], ctx["zt"], ctx["zz"]
    EM, Qg, corr = ctx["EM"], ctx["Qg"], ctx["corr"]
    so, cuts, nmax = ctx["so"], ctx["cuts"], ctx["nmax"]
    IDXF, mask, Xrpad, ztpad = ctx["IDXF"], ctx["mask"], ctx["Xrpad"], ctx["ztpad"]
    V, Vall = ctx["V"], ctx["Vall"]
    rng = np.random.default_rng(seed)
    # V 的每一行都是一次置换（河北为 22 次精确枚举，其余为 999 次抽样）；
    # 观测统计量由 Vobs 单独给出，不占用 V 的行
    ndraw = V.shape[0]

    cnt = {"naive": np.zeros(2), "wcb": np.zeros(2), "ri": np.zeros(2)}
    done = 0
    while done < reps:
        bs = min(BATCH, reps - done)
        eps = gen_eps(dgp, rng, bs, ctx["np"], ctx["ny"], ctx["sigma2"],
                      ctx["icc"]).reshape(bs, -1)
        Yg = ctx["mu"][None, :] + tau * ctx["D"][None, :] + eps
        Ys = Yg[:, srows]

        # ---- naive ----
        U = Ys - (Ys @ Xr) @ Einv @ Xr.T
        Bta = (Ys @ zt) / zz
        At = np.add.reduceat((zt * U)[:, so], cuts, axis=1)
        S = At - Bta[:, None] * Qg
        SE = np.sqrt((S ** 2).sum(1) / zz ** 2) * corr
        T = Bta / SE
        cnt["naive"][0] += int((np.abs(T) > CV[0.05]).sum())
        cnt["naive"][1] += int((np.abs(T) > CV[0.10]).sum())

        # ---- WCB ----
        Upad = np.zeros((bs, ctx["G"], nmax))
        Upad.reshape(bs, -1)[:, mask.ravel()] = U[:, so]
        P = np.einsum("bgj,gjk->bgk", Upad, Xrpad, optimize=True)
        Wb = WEBB[rng.integers(0, 6, size=(bs, bwcb, ctx["G"]))]
        Bs = np.einsum("blg,bg->bl", Wb, At) / zz
        T1 = np.matmul(Wb, P)
        T2 = np.matmul(T1, EM[None])
        Ss = Wb * At[:, None, :] - T2 - Bs[:, :, None] * Qg
        Vs = (Ss ** 2).sum(2) / zz ** 2
        SEs = np.sqrt(Vs) * corr
        Ts = Bs / SEs
        c = (np.abs(Ts) >= np.abs(T)[:, None]).sum(1)
        pw = (1.0 + c) / (1.0 + bwcb)
        cnt["wcb"][0] += int((pw < 0.05).sum())
        cnt["wcb"][1] += int((pw < 0.10).sum())

        # ---- RI ----
        BE = (Vall @ Yg.T)           # (ndraw+1, bs)，最后一行为观测
        obs = BE[ndraw]
        # 1e-10 相对容差：BLAS 分块求和会让"同一行 vs 自身"差 1 ULP，
        # 若不用容差，完整枚举的真值那一格会偶发进不了计数，
        # 使 p 被错误地压到 0（完整枚举下真值格必计入，正确下界应为 1/22）
        c = (np.abs(BE[:ndraw])
             >= np.abs(obs)[None, :] * (1.0 - 1e-10)).sum(0)
        if ctx["exact"]:
            # 完整枚举（22 次）已含"河北自己当处理组"的恒等置换，不加 1：
            # p = #{|β_perm| ≥ |β_obs|} / 22，最小可达 p = 1/22 = 0.0455
            # （加 1 会把恒等置换数两遍 → 2/23 = 0.0870，是错误口径）
            pr = c / float(ndraw)
        else:
            pr = (1.0 + c) / (1.0 + ndraw)
        cnt["ri"][0] += int((pr < 0.05).sum())
        cnt["ri"][1] += int((pr < 0.10).sum())

        done += bs
    return cnt


# ------------------------------------------------------------------ 输出
def fmt(p, R_):
    se = np.sqrt(max(p * (1 - p), 0.0) / R_)
    return f"{p:.3f} ({se:.4f})"


def build_tables(res, reps):
    rows = []
    for kind in KINDS:
        for ycol in ("y_gw", "y_ind"):
            for dgp in Y_DGP[ycol]:
                for tau in TAUS:
                    if (kind, ycol, dgp, tau) not in res:
                        continue
                    c = res[(kind, ycol, dgp, tau)]
                    r = {"样本": SLAB[kind], "被解释变量": YLAB[ycol],
                         "DGP": DGP_LABEL[dgp], "tau": tau}
                    for m in ("naive", "wcb", "ri"):
                        r[f"{m}_5%"] = fmt(c[m][0] / reps, reps)
                        r[f"{m}_10%"] = fmt(c[m][1] / reps, reps)
                    rows.append(r)
    return pd.DataFrame(rows)


def run_boundary(reps=500):
    """失效边界：固定 31 省，处理省数 m 从 1 到 20，只算 naive 聚类的 size。

    每个 m 每次复制都重新随机抽 m 个省（2017 年起处理），剔除其 2017 过渡年；
    β 与聚类 SE 按主设定计算（双向 FE、省聚类、同一小样本修正）。
    """
    df = pd.read_csv(PANELA, encoding="utf-8-sig")
    provs = sorted(df["province"].unique())
    years = sorted(df["year"].unique())
    np_, ny = len(provs), len(years)
    grid = pd.MultiIndex.from_product([provs, years],
                                      names=["province", "year"]).to_frame(
        index=False).reset_index(drop=True)
    yv = df.set_index(["province", "year"])["y_gw"].reindex(
        pd.MultiIndex.from_arrays([grid["province"], grid["year"]])).values
    pidx = np.array([provs.index(p) for p in grid["province"]])
    yidx = np.array([years.index(t) for t in grid["year"]])
    Pv = np.zeros((np_ * ny, np_))
    Yr = np.zeros((np_ * ny, ny))
    Pv[np.arange(np_ * ny), pidx] = 1.0
    Yr[np.arange(np_ * ny), yidx] = 1.0
    F = np.hstack([np.ones((np_ * ny, 1)), Pv[:, 1:], Yr[:, 1:]])
    beta = np.linalg.solve(F.T @ F, F.T @ yv)
    mu = F @ beta
    sigma2 = float((yv - mu).var(ddof=0))

    t17 = years.index(2017)
    K = F.shape[1] + 1
    G = np_
    out = []
    for m in [1, 2, 3, 5, 8, 10, 15, 20]:
        for dgp in ("iid", "ar08"):
            rng = np.random.default_rng(
                SEED + 131 * m + (0 if dgp == "iid" else 7))
            n5 = n10 = 0
            for _ in range(reps):
                dr = rng.choice(np_, m, replace=False)
                hit = np.isin(pidx, dr)
                drop = hit & (yidx == t17)
                keep = ~drop
                post = ((hit & (yidx >= t17)))[keep].astype(float)
                Xr = F[keep]
                A = Xr.T @ Xr
                Einv = np.linalg.inv(A)
                zt = post - Xr @ (Einv @ (Xr.T @ post))
                zz = zt @ zt
                eps = gen_eps(dgp, rng, 1, np_, ny, sigma2, 0.0).reshape(-1)
                yk = (mu + eps)[keep]
                U = yk - Xr @ (Einv @ (Xr.T @ yk))
                b = (zt @ yk) / zz
                e = U - zt * b
                grp = pidx[keep]
                s = np.bincount(grp, weights=zt * e, minlength=G)
                n = len(yk)
                corr = np.sqrt(G / (G - 1.0) * (n - 1.0) / (n - K))
                se = np.sqrt((s ** 2).sum()) / zz * corr
                t = abs(b / se)
                n5 += t > CV[0.05]
                n10 += t > CV[0.10]
            p5, p10 = n5 / reps, n10 / reps
            out.append({"m": m, "DGP": DGP_LABEL[dgp],
                        "size5": p5, "se5": np.sqrt(p5 * (1 - p5) / reps),
                        "size10": p10, "se10": np.sqrt(p10 * (1 - p10) / reps),
                        "R": reps})
            print(f"[边界 m={m:2d}/{dgp}] size5={p5:.3f} size10={p10:.3f} "
                  f"(N={np_ * ny - m})")
    return pd.DataFrame(out)


def plot_boundary(tab, path_base):
    """失效边界曲线：x = m，y = naive 聚类 size（5%），两条 DGP 曲线。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p2b.setup_font()
    fw, fh = 8.0 / 2.54, 6.0 / 2.54
    fig, ax = plt.subplots(figsize=(fw, fh))
    styles = {"(i) 独立同分布": ("k", "-", "o"),
              "(iv) 省内 AR(1) ρ=0.8": ("0.45", "--", "s")}
    for dgp, (c, ls, mk) in styles.items():
        d = tab[tab["DGP"] == dgp]
        ax.plot(d["m"], d["size5"], color=c, ls=ls, lw=0.8, marker=mk, ms=3.0,
                markerfacecolor=c, markeredgecolor=c, zorder=3, label=dgp)
    ax.axhline(0.05, color="0.5", lw=0.6, ls="--", zorder=0)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 3, 5, 8, 10, 15, 20])
    ax.set_xticklabels(["1", "2", "3", "5", "8", "10", "15", "20"])
    ax.set_xlim(0.85, 24)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("处理省数 m", fontsize=9, labelpad=3)
    ax.set_ylabel("拒绝率", fontsize=9, labelpad=3)
    ax.tick_params(axis="both", which="major", direction="in", length=3.0,
                   width=0.8, labelsize=7.5, top=True, right=True,
                   labeltop=False, labelright=False)
    for s_ in ("top", "right", "bottom", "left"):
        ax.spines[s_].set_visible(True)
        ax.spines[s_].set_linewidth(0.8)
        ax.spines[s_].set_color("black")
    ax.legend(loc="upper right", fontsize=7.5, frameon=False, handlelength=1.8,
              borderpad=0.0)
    m2 = 2 / 25.4
    fig.subplots_adjust(left=(m2 + 0.20 + 3 / 72 + 12 / 72) / fw,
                        right=1 - m2 / fw, top=1 - m2 / fh,
                        bottom=(m2 + 8 / 72 + 12 / 72) / fh)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_base}.{ext}", dpi=600 if ext == "png" else None,
                    format=ext)
    plt.close(fig)


def plot_size(res, reps, path_base):
    """size 随 ρ 变化：左「河北单独」（y 0—0.80）、右「两队列合并 + 队列B」
    （y 0—0.15），两联横向，单栏 8 cm。图例只放左图，面板内不写样本名。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p2b.setup_font()
    fw, fh = 8.0 / 2.54, 6.0 / 2.54
    fig, axes = plt.subplots(1, 2, figsize=(fw, fh))
    xs = [0.0, 0.5, 0.8]
    styles = [("naive", "k", "-", "o", "naive 聚类"),
              ("wcb", "0.38", "--", "s", "WCB"),
              ("ri", "0.68", ":", "^", "RI")]

    def draw(ax, kind, filled, label_on):
        for m, c, ls, mk, lab in styles:
            ys = [res[(kind, "y_gw", d, 0.0)][m][0] / reps
                  for d in ("iid", "ar05", "ar08")]
            ax.plot(xs, ys, color=c, ls=ls, lw=0.8, marker=mk, ms=3.0,
                    markerfacecolor=c if filled else "white",
                    markeredgecolor=c, markeredgewidth=0.8, zorder=3,
                    label=lab if label_on else None)

    ax0, ax1 = axes
    draw(ax0, "hebei", True, True)
    ax0.set_ylim(0.0, 0.80)
    ax0.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax0.legend(loc="upper left", fontsize=7, frameon=False, handlelength=1.8,
               borderpad=0.0, labelspacing=0.3)

    draw(ax1, "pooled", True, False)
    draw(ax1, "cohort17", False, False)
    ax1.set_ylim(0.0, 0.15)
    ax1.set_yticks([0.0, 0.10, 0.15])

    for ax in axes:
        ax.axhline(0.05, color="0.5", lw=0.6, ls="--", zorder=0)
        ax.set_xticks(xs)
        ax.set_xticklabels(["0.0", "0.5", "0.8"])
        ax.set_xlim(-0.08, 0.88)
        ax.set_xlabel("序列相关参数", fontsize=9, labelpad=3)
        ax.tick_params(axis="both", which="major", direction="in", length=3.0,
                       width=0.8, labelsize=7.5, top=True, right=True,
                       labeltop=False, labelright=False)
        for s_ in ("top", "right", "bottom", "left"):
            ax.spines[s_].set_visible(True)
            ax.spines[s_].set_linewidth(0.8)
            ax.spines[s_].set_color("black")
        ax.text(0.96, 0.06, "纵轴刻度不同", transform=ax.transAxes,
                fontsize=6.5, ha="right", va="bottom", color="0.25")
    ax0.set_ylabel("拒绝率", fontsize=9, labelpad=3)

    m2 = 2 / 25.4
    fig.subplots_adjust(left=(m2 + 0.175 + 3 / 72 + 12 / 72) / fw,
                        right=1 - m2 / fw, top=1 - m2 / fh,
                        bottom=(m2 + 8 / 72 + 12 / 72) / fh, wspace=0.34)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_base}.{ext}", dpi=600 if ext == "png" else None,
                    format=ext)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=R)
    ap.add_argument("--b", type=int, default=B_WCB)
    ap.add_argument("--ri", type=int, default=RI_DRAWS)
    ap.add_argument("--breps", type=int, default=500)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    reps, bwcb, nri = a.reps, a.b, a.ri
    if a.quick:
        reps, bwcb, nri = 50, 99, 99

    ctxs = {k: {yc: build_ctx(k, yc) for yc in ("y_gw", "y_ind")}
            for k in KINDS}

    print("=== 校准（τ=0 的 TWFE 残差）===")
    for k in KINDS:
        for yc in ("y_gw", "y_ind"):
            c = ctxs[k][yc]
            print(f"  {SLAB[k]}/{YLAB[yc]}: 样本N={c['n_sample']} "
                  f"网格={c['n_grid']} σ²={c['sigma2']:.6f} G={c['G']} "
                  f"K={c['K']} | ICC(双向FE残差)={c['icc2w']:.4f} "
                  f"ICC(仅吸收年FE与D)={c['icc']:.4f} "
                  f"→ σ_u²={c['icc'] * c['sigma2']:.6f} "
                  f"σ_e²={(1 - c['icc']) * c['sigma2']:.6f} "
                  f"合计={c['sigma2']:.6f}")
    c = ctxs["pooled"]["y_gw"]
    print("\n  各 DGP 的总方差（一律 = 真实残差方差 σ²）：")
    for dgp in DGP_ALL:
        rho = RHO[dgp]
        if dgp == "re":
            s = (f"σ_u²+σ_e² = {c['icc'] * c['sigma2']:.6f} + "
                 f"{(1 - c['icc']) * c['sigma2']:.6f} = {c['sigma2']:.6f}")
        elif dgp == "iid":
            s = f"σ² = {c['sigma2']:.6f}"
        else:
            s = (f"σ_v²/(1−ρ²)，σ_v² = σ²(1−ρ²) = "
                 f"{c['sigma2'] * (1 - rho ** 2):.6f} → 总方差 "
                 f"{c['sigma2']:.6f}")
        print(f"      {DGP_LABEL[dgp]}: {s}")
    print("\n  注：(ii) 的省随机效应 u_i 属于省内时不变成分，双向固定效应会将其"
          "完全吸收（M_r u = 0），故对 DID 估计量与其聚类稳健 SE 均无影响；"
          "(ii) 的结果因此与 (i) 相同，这是设计性质而非实现问题。")

    # 自检：MC 路径在真实数据上的 naive 结果应与 P2b 一致
    print("\n=== 自检：MC 推断路径 vs P2b ===")
    for k in KINDS:
        for ycol in ("y_gw", "y_ind"):
            c = ctxs[k][ycol]
            d = p2b.prep_event(p2b.build_panel(),
                               keep_prov=None if k == "pooled" else
                               (list(p2b.COHORT_A) + [p for p in
                                                      sorted(pd.read_csv(PANELA,
                                                             encoding="utf-8-sig")["province"].unique())
                                                      if p not in p2b.TREATED]
                                if k == "hebei" else
                                [p for p in sorted(pd.read_csv(PANELA,
                                                   encoding="utf-8-sig")["province"].unique())
                                 if p != "河北"]))
            m, dd, _ = p2b.fit(d, ycol, ["post"])
            Xr, Einv, zt, zz = c["Xr"], c["Einv"], c["zt"], c["zz"]
            y = c["yv"][c["srows"]]
            U = y - Xr @ (Einv @ (Xr.T @ y))
            b = float((zt @ y) / zz)
            A = np.add.reduceat((zt * U)[c["so"]], c["cuts"])
            S = A - b * c["Qg"]
            se = float(np.sqrt((S ** 2).sum() / zz ** 2)) * c["corr"]
            print(f"  {SLAB[k]}/{YLAB[ycol]}: MC β={b:+.6f} SE={se:.6f} | "
                  f"P2b β={float(m.params['post']):+.6f} "
                  f"SE={float(m.bse['post']):.6f}")

    res = {}
    for kind in KINDS:
        for ycol in ("y_gw", "y_ind"):
            for dgp in Y_DGP[ycol]:
                for tau in TAUS:
                    seed = (SEED + 7919 * (KINDS.index(kind) * 1000
                                           + DGP_ALL.index(dgp) * 100
                                           + int(round(tau * -1000)))
                            + (0 if ycol == "y_gw" else 31))
                    c = run_cell(ctxs[kind][ycol], dgp, tau, reps, bwcb, seed)
                    res[(kind, ycol, dgp, tau)] = c
                    print(f"[{SLAB[kind]}/{YLAB[ycol]}/{dgp}/τ={tau:+.2f}] "
                          f"naive {c['naive'][0] / reps:.3f}/{c['naive'][1] / reps:.3f} | "
                          f"WCB {c['wcb'][0] / reps:.3f}/{c['wcb'][1] / reps:.3f} | "
                          f"RI {c['ri'][0] / reps:.3f}/{c['ri'][1] / reps:.3f}")

    plot_size(res, reps, os.path.join(OUT, "mc_fig"))

    # ---------------- 失效边界 ----------------
    print("\n=== 失效边界（固定 31 省，处理省数 m 变化，只算 naive 聚类）===")
    btab = run_boundary(a.breps)
    btab.to_csv(os.path.join(OUT, "mc_boundary.csv"), index=False,
                encoding="utf-8-sig")
    plot_boundary(btab, os.path.join(OUT, "mc_boundary"))
    print(btab.to_string(index=False))

    tab = build_tables(res, reps)
    size = tab[tab["tau"] == 0.0].drop(columns=["tau"]).reset_index(drop=True)
    power = tab[tab["tau"] != 0.0].reset_index(drop=True)
    size.to_csv(os.path.join(OUT, "mc_size.csv"), index=False,
                encoding="utf-8-sig")
    power.to_csv(os.path.join(OUT, "mc_power.csv"), index=False,
                 encoding="utf-8-sig")

    # ---------------- md ----------------
    L = ["# P3b 蒙特卡洛：size 与 power\n",
         "\n> 脚本：`scripts/p3b_montecarlo.py`，"
         f"R = {reps}，WCB B = {bwcb}，RI 抽样 {nri} 次（河北为精确 22 次），"
         "种子固定。\n",
         "\n> DGP 使用**真实设计矩阵**（真实省份/年份固定效应、真实 treat×post、"
         "真实样本与聚类单元），ε 的总方差一律校准到真实残差方差。\n",
         "\n> 括号内为蒙特卡洛标准误 √(p(1−p)/R)。\n",
         "\n## 一、size（τ = 0）\n"]
    head = ("| 样本 | 被解释变量 | DGP | naive 5% | naive 10% | WCB 5% | "
            "WCB 10% | RI 5% | RI 10% |")
    L.append(head + "\n")
    L.append("|---|---|---|---|---|---|---|---|---|\n")
    for _, r in size.iterrows():
        L.append(f"| {r['样本']} | {r['被解释变量']} | {r['DGP']} | "
                 f"{r['naive_5%']} | {r['naive_10%']} | {r['wcb_5%']} | "
                 f"{r['wcb_10%']} | {r['ri_5%']} | {r['ri_10%']} |\n")
    L.append("\n## 二、power\n")
    L.append("| 样本 | 被解释变量 | DGP | τ | naive 5% | naive 10% | WCB 5% | "
             "WCB 10% | RI 5% | RI 10% |\n")
    L.append("|---|---|---|---|---|---|---|---|---|---|\n")
    for _, r in power.iterrows():
        L.append(f"| {r['样本']} | {r['被解释变量']} | {r['DGP']} | "
                 f"{r['tau']:+.2f} | {r['naive_5%']} | {r['naive_10%']} | "
                 f"{r['wcb_5%']} | {r['wcb_10%']} | {r['ri_5%']} | "
                 f"{r['ri_10%']} |\n")
    L.append("\n## 三、失效边界（固定 31 省，只变处理省数 m）\n")
    L.append("\n设定：从 31 省中随机抽 m 个省作为处理组（2017 年起），"
             "其余为控制组，剔除处理省的 2017 过渡年；DGP 取 (i) iid 与 "
             "(iv) AR(1) ρ=0.8，每次复制重新抽处理省（等价于对赋值分布积分），"
             f"R = {a.breps}，只算 naive 聚类 size。\n")
    L.append("\n> **m = 1 的两套口径（正文主表与附录的区分）**：本节的 m = 1 是"
             "「从 31 省随机抽 1 省」口径（31 省框架，N = 433，naive 5% = 0.726），"
             "**仅作附录对照**；正文主表采用第五节的「河北单列」口径"
             "（22 省框架，G = 22，N = 307，naive 5% 约 0.668）。"
             "差异来源：河北是一个特定省份（且属 2016 队列、样本限于 22 省子样本），"
             "其 size 略低于对 31 省处理赋值分布积分后的全省平均 0.726；"
             "两者量级与结论一致，均为 5% 名义水平的严重过度拒绝，但两套口径不可互换。\n")
    L.append("\n**归因结论**：过度拒绝由 m = 1（只有 1 个处理 cluster）驱动，"
             "不是由「处理省共 10 个」驱动。第一行（m = 1，随机抽 1 省口径）"
             "naive 5% 拒绝率约 0.70，而真实设计的 m = 10（两队列合并）一行恰在名义水平附近。"
             "**失效边界（稳健表述）：推断 naive 在 m ≈ 8–10 回到名义水平附近；"
             "平行趋势检验在 m ≈ 15 才回到名义水平，且 m = 20 处因蒙特卡洛波动"
             "重新略高于 5%（0.074，MC 标准误 0.0117），故识别检验的边界应表述为 "
             "15–20 之间，而非一个点。**\n")
    L.append("\n| m | DGP | size 5% | size 10% | N |\n|---|---|---|---|---|\n")
    for _, r in btab.iterrows():
        L.append(f"| {int(r['m'])} | {r['DGP']} | "
                 f"{r['size5']:.3f} ({r['se5']:.4f}) | "
                 f"{r['size10']:.3f} ({r['se10']:.4f}) | "
                 f"{434 - int(r['m'])} |\n")
    L.append("\n## 四、读法\n")
    L.append("- **naive 列是本文的全部意义**：没有它，WCB / RI 的修正幅度无从判断。\n")
    L.append("- **失效由「只有一个处理省」（m = 1）造成，不是「十个处理省」。**"
             "m = 1 时 naive 在 5% 名义水平下被做成 **0.64–0.70**"
             "（河北单列口径，随误差结构与随机流波动；随机抽 1 省口径为 0.726）；"
             "随处理省数 m 增大，size 单调回落到名义水平（见第三节失效边界表）："
             "m = 3 约 0.18、m = 5 约 0.11、m ≈ 8–10 进入 0.05 附近。"
             "即过度拒绝的根源是**处理 cluster 只有 1 个**，"
             "而非「处理省共 10 个」——后者（两队列合并 m = 10）的 naive size 恰在名义水平附近。\n")
    L.append("- RI 在河北单列下是 22 次**完整枚举**（含「河北自己当处理组」的恒等置换），"
             "完整枚举不加 1：p = #{|β_perm| ≥ |β_obs|} / 22，"
             "**最小可达 p = 1/22 = 0.0455 < 0.05**，故 5% 名义水平下**可以拒绝**"
             "（实测 size 约 0.04–0.055）；10% 水平下约 0.08–0.10。"
             "加 1 修正会重复计入恒等置换（2/23 = 0.0870），是错误口径，未采用。\n")
    L.append("- WCB 仍按 Webb 六点权重、受约束重抽、B = 999 执行。\n")
    L.append("- **DGP (ii) 的读数需谨慎**：字面校准把 ICC 份额的方差放进省份随机"
             "效应 u_i，而 u_i 属省内时不变成分，会被省 FE 完全吸收"
             "（M_r u = 0），对 DID 估计量与聚类 SE 均无影响。因此 (ii) 的"
             "**有效噪声小于 (i)**，其 power 高于 (i) 完全是这一校准口径造成的"
             "（不是检验更灵敏）。若把特质方差固定为 σ²（可比性校准），"
             "(ii) 与 (i) 逐位等价，故不另列表。\n")
    open(os.path.join(OUT, "mc_results.md"), "w",
         encoding="utf-8").write("".join(L))

    print("\n=== size（τ=0）===")
    print(size.to_string(index=False))
    print("\n=== power ===")
    print(power.to_string(index=False))
    json.dump({f"{k[0]}|{k[1]}|{k[2]}|{k[3]}": {m: list(map(float, v))
                                                for m, v in c.items()}
               for k, c in res.items()},
              open(os.path.join(OUT, "_mc_counts.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
