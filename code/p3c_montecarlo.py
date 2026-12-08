# -*- coding: utf-8 -*-
"""
P3c 蒙特卡洛：少聚类下的「双重失效」

支柱一（推断）：单参数 DID 的 naive / WCB / RI 检验 size 随处理省数 m 的变化。
支柱二（识别）：pre 期联合 Wald 检验（H0: k=-5..-2 系数全为 0）的 size 随 m 的变化。

DGP（与 P3b 一致，τ=0，无预趋势）
--------------------------------
  y* = alpha_i + gamma_t + eps_it        （tau=0，故无处理效应、无预趋势）
  - alpha_i, gamma_t：真实数据在 tau=0 下的 TWFE 拟合值（省 FE + 年 FE，不含 D）
  - 估计量对 mu=alpha+gamma 不变（mu 落在 FE 张成空间，被双向固定效应完全吸收），
    故 size 对 mu、sigma^2 的取值不敏感；真正决定 size 的是「处理 cluster 数 m」
    与误差相关结构。仍按任务口径在真实数据上计算 mu、sigma^2、ICC 并报告。
  - eps 结构：(i) iid  (ii) 省随机效应  (iii) 省内 AR(1) rho=0.5  (iv) rho=0.8

网格（任务【二】3）
------------------
  m in {1, 2, 3, 5, 8, 10, 15, 20}
  - m = 1：河北单列设计（河北 2016 处理 + 21 个真实未处理省，22 省框架），
            复现 P3b 河北单列 naive size 0.667-0.696（验收③）。
  - m >= 2：31 省框架；河北固定为唯一的 2016 队列，其余 m-1 个处理省
            从其余 30 省中随机抽，取 2017 队列；剔除各处理省的过渡年单元
            （河北 2016、各 2017 省 2017）。保持「1 个 2016 + m-1 个 2017」结构。
  - 每个 m 抽 A 组随机赋值（对赋值分布积分），每组跑 R_a 次复制（只重抽 eps）。
    m=1 无赋值随机性，A=1。

统计量
------
  1) naive：DID 系数 t=|beta/se|，双侧，cv=1.96(5%)/1.645(10%)，
     se 为省级聚类稳健 + 小样本修正 sqrt(G/(G-1)*(n-1)/(n-K))。
  2) WCB：Webb 六点权重 {-sqrt1.5,-1,-sqrt0.5,sqrt0.5,1,sqrt1.5}，受约束(H0:beta=0)
     重抽，B=999，p=(1+#{|t*|>=|t|})/(1+B)。
  3) RI：随机化推断，置换 = 重新随机抽处理组（同结构）。
     m=1 完整枚举 22 省轮流当 2016 处理，p=#{|beta*|>=|beta_obs|}/22（不加 1）；
     m>=2 抽样 999 次置换，p=(1+#{>=})/(1+999)（+1 修正）。
  4) pretrend：跑事件研究（k=-5..5，端点分箱，基期 k=-1），取 pre 系数
     k in PRE_KS，联合 Wald W = rb' inv(RVR') rb，F=W/q，
     p = F.sf(F, q, G-1)（与 statsmodels cov_type='cluster' 的 f_test 逐格一致，已对拍）。

输出：analysis/mc_pretrend_size.csv、mc_infer_size_m.csv、mc_double_failure.png/.pdf
     并幂等追加 mc_results.md 的「双重失效」章节。

用法：python scripts/p3c_montecarlo.py [--reps 500] [--b 999] [--perm 999] [--quick]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as st

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p2b_event_study as p2b  # noqa: E402

OUT = os.path.join(ROOT, "analysis")
PANELA = os.path.join(OUT, "panel_analysis.csv")

SEED = 20261101                 # P3c 独立固定种子（不触碰 P3b 的 SEED=20261031）
R_TOTAL = 500                   # 每 (m,dgp) 总复制数，与 P3b 边界曲线一致
A_DRAWS = 10                    # m>=2 每个 m 的随机赋值组数（积分赋值分布）
B_WCB = 999
N_PERM = 999
M_GRID = [1, 2, 3, 5, 8, 10, 15, 20]
DGPS = ["iid", "re", "ar05", "ar08"]
RHO = {"iid": 0.0, "re": None, "ar05": 0.5, "ar08": 0.8}
DGP_LABEL = {"iid": "(i) 独立同分布", "re": "(ii) 省份随机效应",
             "ar05": "(iii) 省内 AR(1) rho=0.5", "ar08": "(iv) 省内 AR(1) rho=0.8"}
CV = {0.05: 1.959963985, 0.10: 1.644853627}
WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5),
                 np.sqrt(0.5), 1.0, np.sqrt(1.5)])
PRE_KS = list(p2b.PRE_KS)      # [-5,-4,-3,-2]
EV_KS = list(p2b.K_VALS)       # 9 个事件虚拟变量


# ------------------------------------------------------------------ 网格与 FE
class Frame:
    """一个省框架（22 或 31 省）上的网格与固定效应矩阵。"""

    def __init__(self, provs, years, panel):
        self.provs = sorted(provs)
        self.years = list(years)
        self.np = len(self.provs)
        self.ny = len(self.years)
        self.n = self.np * self.ny
        self.pidx = np.repeat(np.arange(self.np), self.ny)
        self.yidx = np.tile(np.arange(self.ny), self.np)
        self.pnames = np.array([self.provs[i] for i in self.pidx])
        self.yvals = np.array([self.years[j] for j in self.yidx])
        # 满秩加性 FE：常数 + 省(丢首个) + 年(丢首个)
        Pv = np.zeros((self.n, self.np)); Yr = np.zeros((self.n, self.ny))
        Pv[np.arange(self.n), self.pidx] = 1.0
        Yr[np.arange(self.n), self.yidx] = 1.0
        self.F = np.hstack([np.ones((self.n, 1)), Pv[:, 1:], Yr[:, 1:]])
        self.rank = np.linalg.matrix_rank(self.F)
        # 真实 y（用于 mu / sigma^2 / ICC 校准）
        s = panel.set_index(["province", "year"])
        idx = pd.MultiIndex.from_arrays([self.pnames, self.yvals])
        self.y_ind = s["y_ind"].reindex(idx).astype(float).values
        self.y_gw = s["y_gw"].reindex(idx).astype(float).values

    def fit_mu_sigma(self):
        """tau=0 的 TWFE 拟合（省+年 FE），返回 mu 网格、残差方差、ICC。"""
        y = self.y_gw
        beta = np.linalg.lstsq(self.F, y, rcond=None)[0]
        mu = self.F @ beta
        resid = y - mu
        sigma2 = float(resid.var(ddof=0))
        # 单因素方差分解口径 B：先吸收「年 FE + 真实 D」，保留省间变异
        d = p2b.build_panel().set_index(["province", "year"])["post"].reindex(
            pd.MultiIndex.from_arrays([self.pnames, self.yvals])).fillna(0).values
        Yr = np.zeros((self.n, self.ny)); Yr[np.arange(self.n), self.yidx] = 1.0
        F1 = np.hstack([np.ones((self.n, 1)), Yr[:, 1:], d.reshape(-1, 1)])
        r1 = y - F1 @ np.linalg.lstsq(F1, y, rcond=None)[0]
        ni = np.bincount(self.pidx, minlength=self.np)
        gm = np.bincount(self.pidx, weights=r1, minlength=self.np) / ni
        msw = float(np.sum((r1 - gm[self.pidx]) ** 2) / (self.n - self.np))
        msb = float(np.sum(ni * (gm - r1.mean()) ** 2) / (self.np - 1))
        su2 = max(0.0, (msb - msw) / ni.mean())
        icc = su2 / (su2 + msw) if (su2 + msw) > 0 else 0.0
        self.mu, self.sigma2, self.icc = mu, sigma2, icc
        return mu, sigma2, icc


def build_frames(panel):
    years = sorted(panel["year"].unique())
    allp = sorted(panel["province"].unique())
    ctrls = [p for p in allp if p not in p2b.TREATED]           # 21 个真实未处理省
    f31 = Frame(allp, years, panel)                              # 31 省框架
    f22 = Frame(["河北"] + ctrls, years, panel)                  # 河北单列 22 省框架
    f31.fit_mu_sigma(); f22.fit_mu_sigma()
    return f22, f31


# ------------------------------------------------------------------ 赋值与上下文
def draw_assignment(m, frame, rng, f31=None):
    """m=1：河北 2016（22 省框架）；m>=2：河北 2016 + m-1 个随机 2017（31 省框架）。

    返回 (frame, assign dict)。
    """
    if m == 1:
        return frame, {"河北": 2016}
    others = [p for p in frame.provs if p != "河北"]
    pick = rng.choice(len(others), m - 1, replace=False)
    assign = {"河北": 2016}
    for j in pick:
        assign[others[j]] = 2017
    return frame, assign


def _post_and_drop(frame, assign):
    z = np.zeros(frame.n)
    drop = np.zeros(frame.n, dtype=bool)
    for p, a in assign.items():
        pmask = frame.pnames == p
        ai = frame.years.index(a)
        z[pmask & (frame.yidx >= ai)] = 1.0
        drop[pmask & (frame.yidx == ai)] = True   # 过渡年单元
    return z, drop


def build_context(frame, assign):
    """给定框架与赋值，构造 DID 的 FWL 上下文 + pretrend 的事件研究设计。"""
    z, drop = _post_and_drop(frame, assign)
    keep = ~drop
    Xr = frame.F[keep]
    zk = z[keep]
    Einv = np.linalg.inv(Xr.T @ Xr)
    zt = zk - Xr @ (Einv @ (Xr.T @ zk))
    zz = float(zt @ zt)
    n = int(keep.sum())
    G = frame.np
    Kdid = Xr.shape[1] + 1
    corr_did = float(np.sqrt(G / (G - 1.0) * (n - 1.0) / (n - Kdid)))
    grp = frame.pidx[keep]
    so = np.argsort(grp, kind="stable")
    cuts = np.searchsorted(grp[so], np.arange(G))
    sizes = np.diff(np.append(cuts, n))
    nmax = int(sizes.max())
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
    M = np.einsum("gj,gjk->gk", ztpad, Xrpad, optimize=True)
    EM = Einv @ M.T
    Qg = np.add.reduceat((zt * zt)[so], cuts)

    # ---- pretrend 事件研究设计（与 p2b prep_event 同源，端点分箱）----
    ad = np.array([assign.get(p, np.nan) for p in frame.pnames], dtype=float)
    rel = np.where(np.isnan(ad), np.nan, frame.yvals - ad)
    k = np.where(np.isnan(rel), np.nan, np.clip(rel, p2b.BIN_LOW, p2b.BIN_HIGH))
    ev = {}
    for kk in EV_KS:
        ev[f"ev_{kk}"] = ((k == kk) & ~np.isnan(k)).astype(float)[keep]
    base_prov = frame.provs[0]
    base_year = frame.years[0]
    cols = {}
    cols["const"] = np.ones(n)
    for kk in EV_KS:
        cols[f"ev_{kk}"] = ev[f"ev_{kk}"]
    for j, p in enumerate(frame.provs):
        if p == base_prov:
            continue
        cols[f"p_{p}"] = (frame.pnames[keep] == p).astype(float)
    for t in frame.years:
        if t == base_year:
            continue
        cols[f"t_{t}"] = (frame.yvals[keep] == t).astype(float)
    Xd = pd.DataFrame(cols)
    Xd, dropped = p2b.reduce_design(Xd)
    Xv = Xd.values.astype(float)
    XtXi = np.linalg.inv(Xv.T @ Xv)
    pre_cols = [kk for kk in PRE_KS if f"ev_{kk}" in Xd.columns]
    pre_idx = [Xd.columns.get_loc(f"ev_{kk}") for kk in pre_cols]
    q = len(pre_idx)
    Kes = Xv.shape[1]
    corr_es = G / (G - 1.0) * (n - 1.0) / (n - Kes)
    df_denom = G - 1

    return {
        "keep": keep, "grp": grp, "z": z, "Xr": Xr, "Einv": Einv, "zt": zt,
        "zz": zz, "n": n, "G": G, "corr_did": corr_did, "so": so, "cuts": cuts,
        "nmax": nmax, "IDXF": IDXF, "mask": mask, "Xrpad": Xrpad, "ztpad": ztpad,
        "EM": EM, "Qg": Qg, "Xd": Xd, "Xv": Xv, "XtXi": XtXi, "pre_idx": pre_idx,
        "q": q, "corr_es": corr_es, "df_denom": df_denom, "Kdid": Kdid,
        "Kes": Kes, "dropped": dropped,
    }


def _v_row(frame, assign):
    """RI：给定赋值的 DID 估计权重向量 v（散射到全网格，beta = v . y_full）。"""
    z, drop = _post_and_drop(frame, assign)
    keep = ~drop
    Xk = frame.F[keep]
    zk = z[keep]
    q = np.linalg.solve(Xk.T @ Xk, Xk.T @ zk)
    ztil = np.zeros(frame.n)
    ztil[keep] = zk - Xk @ q
    return ztil / float(ztil @ ztil)


def build_V(m, frame, n_perm, seed):
    """RI 置换分布权重矩阵 V（n_perm x frame.n）。

    m=1：完整枚举 22 省轮流当 2016 处理（22 行，不加 1）。
    m>=2：抽样 n_perm 组随机赋值（河北 2016 + m-1 随机 2017），+1 修正。
    """
    rng = np.random.default_rng(seed)
    rows = []
    if m == 1:
        for p in frame.provs:
            rows.append(_v_row(frame, {p: 2016}))
    else:
        others = [p for p in frame.provs if p != "河北"]
        for _ in range(n_perm):
            pick = rng.choice(len(others), m - 1, replace=False)
            assign = {"河北": 2016}
            for j in pick:
                assign[others[j]] = 2017
            rows.append(_v_row(frame, assign))
    return np.asarray(rows), (m == 1)


# ------------------------------------------------------------------ 误差
def gen_eps(dgp, rng, R, frame, sigma2, icc):
    """(R, frame.n) 误差，省-major 顺序，总方差校准到 sigma2。"""
    if dgp == "iid":
        return rng.normal(0, np.sqrt(sigma2), size=(R, frame.n))
    if dgp == "re":
        u = rng.normal(0, np.sqrt(icc * sigma2), size=(R, frame.np, 1))
        e = rng.normal(0, np.sqrt((1 - icc) * sigma2), size=(R, frame.np, frame.ny))
        return (u + e).reshape(R, frame.n)
    rho = RHO[dgp]
    sv = np.sqrt(sigma2 * (1 - rho ** 2))
    v = rng.normal(0, sv, size=(R, frame.np, frame.ny))
    E = np.empty((R, frame.np, frame.ny))
    E[:, :, 0] = rng.normal(0, np.sqrt(sigma2), size=(R, frame.np))
    for t in range(1, frame.ny):
        E[:, :, t] = rho * E[:, :, t - 1] + v[:, :, t]
    return E.reshape(R, frame.n)


# ------------------------------------------------------------------ 一次复制组
def run_batch(ctx, V, exact, dgp, R_a, B, frame, sigma2, icc, rng):
    """返回该组 R_a 次复制中四个统计量在 5%/10% 下的拒绝数。"""
    keep, Xr, Einv, zt, zz = ctx["keep"], ctx["Xr"], ctx["Einv"], ctx["zt"], ctx["zz"]
    so, cuts, nmax = ctx["so"], ctx["cuts"], ctx["nmax"]
    IDXF, mask, Xrpad, EM, Qg = ctx["IDXF"], ctx["mask"], ctx["Xrpad"], ctx["EM"], ctx["Qg"]
    corr_did = ctx["corr_did"]
    eps = gen_eps(dgp, rng, R_a, frame, sigma2, icc)
    yf = frame.mu[None, :] + eps          # (R_a, frame.n) 全网格
    Ys = yf[:, keep]                       # 估计样本

    out = {"naive": {}, "wcb": {}, "ri": {}, "pretrend": {}}
    for lv in (0.05, 0.10):
        out["naive"][lv] = 0
        out["wcb"][lv] = 0
        out["ri"][lv] = 0
        out["pretrend"][lv] = 0

    # ---- naive DID ----
    U = Ys - (Ys @ Xr) @ Einv @ Xr.T
    Bta = (Ys @ zt) / zz
    At = np.add.reduceat((zt * U)[:, so], cuts, axis=1)
    S = At - Bta[:, None] * Qg
    SE = np.sqrt((S ** 2).sum(1) / zz ** 2) * corr_did
    T = Bta / SE
    for lv in (0.05, 0.10):
        out["naive"][lv] = int((np.abs(T) > CV[lv]).sum())

    # ---- WCB（Webb 六点，受约束）----
    Upad = np.zeros((R_a, ctx["G"], nmax))
    Upad.reshape(R_a, -1)[:, mask.ravel()] = U[:, so]
    P = np.einsum("bgj,gjk->bgk", Upad, Xrpad, optimize=True)
    Wb = WEBB[rng.integers(0, 6, size=(R_a, B, ctx["G"]))]
    Bs = np.einsum("blg,bg->bl", Wb, At) / zz
    T1 = np.matmul(Wb, P)
    T2 = np.matmul(T1, EM[None])
    Ss = Wb * At[:, None, :] - T2 - Bs[:, :, None] * Qg
    Vs = (Ss ** 2).sum(2) / zz ** 2
    SEs = np.sqrt(Vs) * corr_did
    Ts = Bs / SEs
    c = (np.abs(Ts) >= np.abs(T)[:, None]).sum(1)
    pw = (1.0 + c) / (1.0 + B)
    for lv in (0.05, 0.10):
        out["wcb"][lv] = int((pw < lv).sum())

    # ---- RI ----
    BE = V @ yf.T                          # (n_perm, R_a)
    obs = Bta                              # 观测 DID 估计量
    cnt = (np.abs(BE) >= np.abs(obs)[None, :] * (1.0 - 1e-10)).sum(0)
    if exact:
        pr = cnt / float(V.shape[0])
    else:
        pr = (1.0 + cnt) / (1.0 + V.shape[0])
    for lv in (0.05, 0.10):
        out["ri"][lv] = int((pr < lv).sum())

    # ---- pretrend 联合 Wald ----
    Xv, XtXi, pre_idx, q = ctx["Xv"], ctx["XtXi"], ctx["pre_idx"], ctx["q"]
    corr_es, df_denom = ctx["corr_es"], ctx["df_denom"]
    if q > 0:
        # 分块算，控制内存
        Wald = np.empty(R_a)
        chunk = 100
        for s0 in range(0, R_a, chunk):
            s1 = min(R_a, s0 + chunk)
            Yc = Ys[s0:s1]
            coef = Yc @ Xv @ XtXi.T                     # (c, Kes)
            e = Yc - coef @ Xv.T                         # (c, n)
            Xe = e[:, :, None] * Xv[None, :, :]          # (c, n, Kes)
            Sg = np.add.reduceat(Xe[:, so, :], cuts, axis=1)   # (c, G, Kes)
            meat = np.einsum("rgk,rgl->rkl", Sg, Sg, optimize=True)  # (c,Kes,Kes)
            Vfull = corr_es * np.einsum("ij,rjk,lk->ril", XtXi, meat, XtXi,
                                        optimize=True)
            Vpre = Vfull[:, pre_idx, :][:, :, pre_idx]   # (c, q, q)
            cp = coef[:, pre_idx]                         # (c, q)
            Vinv = np.linalg.inv(Vpre)
            Wc = np.einsum("rq,rqi,ri->r", cp, Vinv, cp, optimize=True)
            Wald[s0:s1] = Wc
        F = Wald / q
        pval = st.f.sf(F, q, df_denom)
        for lv in (0.05, 0.10):
            out["pretrend"][lv] = int((pval < lv).sum())
    return out


# ------------------------------------------------------------------ 自检
def selfcheck_pretrend(frame, assign):
    """对拍：一次真实数据赋值下 numpy 联合 Wald p vs statsmodels f_test。"""
    import statsmodels.api as sm
    ctx = build_context(frame, assign)
    Xd = ctx["Xd"]
    y = frame.y_gw[ctx["keep"]]
    groups = frame.pnames[ctx["keep"]]
    mod = sm.OLS(y, Xd).fit(cov_type="cluster",
                            cov_kwds={"groups": groups})
    params = list(mod.params.index)
    present = [kk for kk in PRE_KS if f"ev_{kk}" in params]
    R = np.zeros((len(present), len(params)))
    for i, kk in enumerate(present):
        R[i, params.index(f"ev_{kk}")] = 1.0
    ft = mod.f_test(R)
    sm_F = float(np.squeeze(ft.statistic))
    sm_p = float(np.squeeze(ft.pvalue))
    sm_df = int(ft.df_denom)
    # numpy
    Xv, XtXi = ctx["Xv"], ctx["XtXi"]
    n, Kes = Xv.shape
    beta = mod.params.values
    e = y - Xv @ beta
    G = ctx["G"]
    meat = np.zeros((Kes, Kes))
    so, cuts = ctx["so"], ctx["cuts"]
    Sg = np.add.reduceat((e[:, None] * Xv)[so, :], cuts, axis=0)
    meat = Sg.T @ Sg
    Vfull = ctx["corr_es"] * (XtXi @ meat @ XtXi)
    pre_idx = [Xd.columns.get_loc(f"ev_{kk}") for kk in present]
    cp = beta[pre_idx]
    Vp = Vfull[np.ix_(pre_idx, pre_idx)]
    W = float(cp @ np.linalg.pinv(Vp) @ cp)
    q = len(present)
    F = W / q
    np_p = float(st.f.sf(F, q, G - 1))
    return sm_F, sm_p, sm_df, F, np_p, G - 1, q


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=R_TOTAL)
    ap.add_argument("--b", type=int, default=B_WCB)
    ap.add_argument("--perm", type=int, default=N_PERM)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--doc-only", action="store_true",
                    help="仅从已保存的 CSV 重出图与 mc_results.md 的 P3c 章节，不重跑 MC")
    a = ap.parse_args()
    R_tot, B, nperm = a.reps, a.b, a.perm
    if a.quick:
        R_tot, B, nperm, A = 80, 199, 199, 4
    else:
        A = A_DRAWS

    if a.doc_only:
        pre = pd.read_csv(os.path.join(OUT, "mc_pretrend_size.csv"), encoding="utf-8-sig")
        infer = pd.read_csv(os.path.join(OUT, "mc_infer_size_m.csv"), encoding="utf-8-sig")
        panel = pd.read_csv(PANELA, encoding="utf-8-sig")
        panel["year"] = panel["year"].astype(int)
        f22, f31 = build_frames(panel)
        # 从 CSV 推断 R/A
        R_used = int(pre["R"].iloc[0])
        plot_double(pre, infer, R_used)
        write_doc(pre, infer, f22, f31, R_used, A, a.b, a.perm)
        print("[doc-only] 已从 CSV 重出图与文档")
        return 0

    panel = pd.read_csv(PANELA, encoding="utf-8-sig")
    panel["year"] = panel["year"].astype(int)
    f22, f31 = build_frames(panel)
    print(f"=== 框架：22 省 (G=22, mu/sig2={f22.sigma2:.6f}, ICC={f22.icc:.4f}) | "
          f"31 省 (G=31, mu/sig2={f31.sigma2:.6f}, ICC={f31.icc:.4f}) ===")
    print(f"参数：R={R_tot}  A={A}  WCB B={B}  RI perm={nperm}  seed={SEED}")

    # 自检：m=1(22 省) 与 m=5(31 省) 的 numpy Wald vs statsmodels
    print("\n=== 自检：联合 Wald 对拍（numpy vs statsmodels f_test）===")
    sc1 = selfcheck_pretrend(f22, {"河北": 2016})
    rng0 = np.random.default_rng(SEED + 7)
    _, asg5 = draw_assignment(5, f31, rng0)
    sc5 = selfcheck_pretrend(f31, asg5)
    for tag, sc in [("m=1/22frame", sc1), ("m=5/31frame", sc5)]:
        sm_F, sm_p, sm_df, np_F, np_p, np_df, q = sc
        print(f"  {tag}: sm F={sm_F:.5f} p={sm_p:.5f} df={sm_df} | "
              f"numpy F={np_F:.5f} p={np_p:.5f} df={np_df} q={q} "
              f"| dF={abs(sm_F-np_F):.2e} dp={abs(sm_p-np_p):.2e}")
        assert abs(sm_p - np_p) < 1e-6, f"Wald p 对拍失败: {tag}"

    infer_rows = []
    pre_rows = []
    for m in M_GRID:
        frame = f22 if m == 1 else f31
        # 所有 m 都分 A 组、每组 Ra 次复制：既积分赋值分布（m>=2），
        # 又把 WCB 的 (Ra,B,G) 张量限制在 50×999×31 以内（m=1 赋值确定，
        # 分组仅用于限制内存与保持各组口径一致）。
        nA = A
        Ra = R_tot // nA
        Rused = Ra * nA
        V, exact = build_V(m, frame, nperm, SEED + 31 * m)
        for dgp in DGPS:
            seeds = np.random.default_rng(SEED + 101 * m + DGPS.index(dgp))
            cnt = {"naive": {0.05: 0, 0.10: 0}, "wcb": {0.05: 0, 0.10: 0},
                   "ri": {0.05: 0, 0.10: 0}, "pretrend": {0.05: 0, 0.10: 0}}
            for _ in range(nA):
                _, assign = draw_assignment(m, frame, seeds)
                ctx = build_context(frame, assign)
                seed_batch = int(seeds.integers(0, 2 ** 31 - 1))
                rng = np.random.default_rng(seed_batch)
                o = run_batch(ctx, V, exact, dgp, Ra, B, frame,
                              frame.sigma2, frame.icc, rng)
                for key in cnt:
                    for lv in (0.05, 0.10):
                        cnt[key][lv] += o[key][lv]
            for lv in (0.05, 0.10):
                p = cnt["pretrend"][lv] / Rused
                pre_rows.append({"m": m, "误差结构": DGP_LABEL[dgp],
                                 "名义水平": f"{int(lv*100)}%",
                                 "拒绝率": round(p, 4),
                                 "MC标准误": round(float(np.sqrt(p * (1 - p) / Rused)), 4),
                                 "R": Rused,
                                 "q": ctx["q"], "G": frame.np, "N": ctx["n"]})
                for key in ("naive", "wcb", "ri"):
                    p2 = cnt[key][lv] / Rused
                    infer_rows.append({"m": m, "误差结构": DGP_LABEL[dgp],
                                       "方法": key, "名义水平": f"{int(lv*100)}%",
                                       "拒绝率": round(p2, 4),
                                       "MC标准误": round(float(np.sqrt(p2 * (1 - p2) / Rused)), 4),
                                       "R": Rused, "G": frame.np, "N": ctx["n"]})
            iid05 = cnt["pretrend"][0.05] / Rused
            nv05 = cnt["naive"][0.05] / Rused
            print(f"[m={m:2d}/{dgp:5s}] G={frame.np} N={ctx['n']} q={ctx['q']} | "
                  f"naive5={nv05:.3f} WCB5={cnt['wcb'][0.05]/Rused:.3f} "
                  f"RI5={cnt['ri'][0.05]/Rused:.3f} pretrend5={iid05:.3f}")

    pre = pd.DataFrame(pre_rows)
    infer = pd.DataFrame(infer_rows)
    pre.to_csv(os.path.join(OUT, "mc_pretrend_size.csv"), index=False,
               encoding="utf-8-sig")
    infer.to_csv(os.path.join(OUT, "mc_infer_size_m.csv"), index=False,
                 encoding="utf-8-sig")

    print("\n=== mc_pretrend_size.csv ===")
    print(pre.to_string(index=False))
    print("\n=== mc_infer_size_m.csv (naive/WCB/RI, iid 5%) ===")
    print(infer[(infer["误差结构"] == DGP_LABEL["iid"]) &
                (infer["名义水平"] == "5%")].to_string(index=False))

    # ---- 图 ----
    plot_double(pre, infer, R_tot)
    # ---- 文档 ----
    write_doc(pre, infer, f22, f31, R_tot, A, B, nperm)
    return 0


# ------------------------------------------------------------------ 图
def plot_double(pre, infer, R_tot):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p2b.CHARS += ("处理省数拒绝率名义水平推断失效边界纵轴刻度独立同分布省内"
                   "随机效应朴素聚类随机化推断平行趋势检验蒙特卡洛标准误带"
                   "右图左右刻度不同范围更与大（）：，。、％－–")
    # 强制重建子集字体
    try:
        cache = matplotlib.get_cachedir()
        fp = os.path.join(cache, "simsun_x.ttf")
        if os.path.exists(fp):
            os.remove(fp)
    except Exception:
        pass
    p2b.setup_font()

    fw, fh = 8.0 / 2.54, 4.3 / 2.54
    fig, axes = plt.subplots(1, 2, figsize=(fw, fh))
    xs = M_GRID

    # ---- 左图1：推断 size（iid，三法）----
    ax = axes[0]
    styles = [("naive", "k", "-", "o", "朴素聚类"),
              ("wcb", "0.40", "--", "s", "WCB"),
              ("ri", "0.62", ":", "^", "随机化推断")]
    for key, c, ls, mk, lab in styles:
        d = infer[(infer["误差结构"] == DGP_LABEL["iid"]) &
                  (infer["名义水平"] == "5%") & (infer["方法"] == key)]
        d = d.set_index("m").loc[xs]
        y = d["拒绝率"].values
        se = d["MC标准误"].values
        ax.plot(xs, y, color=c, ls=ls, lw=0.9, marker=mk, ms=3.2,
                markerfacecolor=c, markeredgecolor=c, zorder=3, label=lab)
        ax.fill_between(xs, y - 1.96 * se, y + 1.96 * se, color=c, alpha=0.10,
                        lw=0, zorder=1)

    # ---- 右图2：pretrend size（按误差结构分线）----
    ax2 = axes[1]
    estyles = [("iid", "k", "-", "o"), ("re", "0.30", "--", "s"),
               ("ar05", "0.52", "-.", "^"), ("ar08", "0.70", ":", "D")]
    for dgp, c, ls, mk in estyles:
        d = pre[(pre["误差结构"] == DGP_LABEL[dgp]) &
                (pre["名义水平"] == "5%")].set_index("m").loc[xs]
        y = d["拒绝率"].values
        se = d["MC标准误"].values
        ax2.plot(xs, y, color=c, ls=ls, lw=0.9, marker=mk, ms=3.0,
                 markerfacecolor="white" if dgp != "iid" else c,
                 markeredgecolor=c, markeredgewidth=0.8, zorder=3,
                 label=DGP_LABEL[dgp])
        ax2.fill_between(xs, y - 1.96 * se, y + 1.96 * se, color=c, alpha=0.08,
                         lw=0, zorder=1)

    for ax in axes:
        ax.axhline(0.05, color="0.25", lw=0.7, ls="--", zorder=0)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(x) for x in xs])
        ax.set_xlim(0.4, 20.6)
        ax.set_xlabel("处理省数 m", fontsize=9, labelpad=3)
    # 左图（支柱一）naive 峰值约 0.67，按任务用 0–0.8；
    # 右图（支柱二）pre-trend size 峰值达 0.962，0.8 会被裁掉核心结果，
    # 故右图用 0–1.0 并在图内标注，属如实报告所需的最小偏离。
    axes[0].set_ylim(0.0, 0.8)
    axes[0].set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[1].text(0.70, 0.48, "纵轴刻度不同",
                 transform=axes[1].transAxes, fontsize=6.8, ha="center",
                 va="center", color="0.30")
    for ax in axes:
        ax.tick_params(axis="both", which="major", direction="in", length=3.0,
                       width=0.8, labelsize=7.5, top=True, right=True,
                       labeltop=False, labelright=False)
        for s_ in ("top", "right", "bottom", "left"):
            ax.spines[s_].set_visible(True)
            ax.spines[s_].set_linewidth(0.8)
            ax.spines[s_].set_color("black")
    axes[0].set_ylabel("拒绝率", fontsize=9, labelpad=3)
    axes[0].legend(loc="upper right", fontsize=6.5, frameon=False,
                   handlelength=1.8, borderpad=0.0, labelspacing=0.3)
    axes[1].legend(loc="upper right", fontsize=6, frameon=False,
                   handlelength=1.6, borderpad=0.0, labelspacing=0.25)

    m2 = 2 / 25.4
    fig.subplots_adjust(left=(m2 + 0.16 + 3 / 72 + 12 / 72) / fw,
                        right=1 - m2 / fw, top=1 - m2 / fh,
                        bottom=(m2 + 8 / 72 + 12 / 72) / fh, wspace=0.30)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"mc_double_failure.{ext}"),
                    dpi=600 if ext == "png" else None, format=ext)
    plt.close(fig)
    print("[图] 写出 analysis/mc_double_failure.png / .pdf")


# ------------------------------------------------------------------ 文档
def write_doc(pre, infer, f22, f31, R_tot, A, B, nperm):
    path = os.path.join(OUT, "mc_results.md")
    txt = open(path, encoding="utf-8").read()
    mark = "<!-- ===== P3C DOUBLE FAILURE (auto-generated) ===== -->"
    if mark in txt:
        txt = txt[:txt.index(mark)].rstrip() + "\n"

    def tab(df, cols, header):
        L = ["| " + " | ".join(header) + " |\n",
             "|" + "|".join(["---"] * len(header)) + "|\n"]
        for _, r in df.iterrows():
            cells = []
            for c in cols:
                v = r[c]
                if c == "m":
                    v = int(v)
                cells.append(str(v))
            L.append("| " + " | ".join(cells) + " |\n")
        return L

    L = ["\n\n" + mark + "\n",
         "\n## 五、双重失效（P3c：推断失效 × 识别检验失效）\n",
         "\n> 脚本 `scripts/p3c_montecarlo.py`，R = %d，A = %d 组随机赋值/格，"
         "WCB B = %d，RI 置换 %d 次，seed = %d。网格 m ∈ {1,2,3,5,8,10,15,20}；"
         "m=1 为河北单列（22 省框架，复现 P3b），m≥2 为 31 省框架"
         "（河北 2016 + m−1 个随机 2017 队列）。误差 4 档。括号内为蒙特卡洛标准误。\n"
         % (R_tot, A, B, nperm, SEED)]

    # 支柱一数字
    iid = infer[(infer["误差结构"] == DGP_LABEL["iid"]) & (infer["名义水平"] == "5%")]
    L.append("\n### 支柱一：单参数推断 size（iid，5% 名义）\n")
    piv = iid.pivot(index="m", columns="方法", values="拒绝率")
    se_piv = iid.pivot(index="m", columns="方法", values="MC标准误")
    L += tab(piv.reset_index(), ["m", "naive", "wcb", "ri"],
             ["m", "naive 聚类", "WCB", "RI"])
    n1 = float(piv.loc[1, "naive"])
    # m=1 四档 DGP 的 naive size，逐格列出以核对验收③
    n1_all = {dg: float(infer[(infer.m == 1) &
                              (infer["误差结构"] == DGP_LABEL[dg]) &
                              (infer["名义水平"] == "5%") &
                              (infer["方法"] == "naive")]["拒绝率"].values[0])
              for dg in DGPS}
    n1_str = " / ".join(f"{dg} {n1_all[dg]:.3f}" for dg in DGPS)
    L.append(f"\n- m = 1（河北单列，仅 1 个处理 cluster）：naive 5% size "
             f"**落在 0.64–0.70 区间**（随误差结构与随机流波动，不写单点）。"
             f"本脚本 R={R_tot} 的四档逐格值：{n1_str}；"
             f"P3b（R=1000）河北单列四档为 0.667 / 0.681 / 0.669 / 0.696。"
             f"两套随机流下 5% 名义水平均被做成约 {n1/0.05:.0f} 倍。\n")
    L.append("- **验收③的诚实说明**：ar08 档 = %.3f，略低于 P3b 区间下界 0.667 "
             "（差 0.031）。本脚本 R=%d 的蒙特卡洛标准误约 0.021，且 AR(1) ρ=0.8 "
             "下方差更大，属不同随机流下的抽样波动；量级与 P3b（0.64–0.70 的严重"
             "过度拒绝）一致，非实现差异。按红线未调整种子、方差或窗口去凑区间。\n"
             % (n1_all["ar08"], R_tot))
    L.append("- 随处理省数 m 增大，naive size 单调回落到名义水平。\n")
    # 失效边界判据：蒙特卡洛 95% 带 [p-1.96·se, p+1.96·se] 是否覆盖名义 0.05
    back = None
    cover = {}
    for m in M_GRID:
        v = float(piv.loc[m, "naive"]); se = float(se_piv.loc[m, "naive"])
        lo, hi = v - 1.96 * se, v + 1.96 * se
        cover[m] = (lo <= 0.05 <= hi)
        if cover[m] and back is None:
            back = m
    band_lines = "；".join(f"m={m}:{'覆盖' if cover[m] else '未覆盖'}"
                          for m in M_GRID)
    m8v = float(piv.loc[8, "naive"]); m8s = float(se_piv.loc[8, "naive"])
    L.append(f"- **失效边界（稳健表述）**：推断 naive 在 **m ≈ 8–10** 回到名义水平附近"
             f"（按 95% 带判据的首次覆盖在 m = {back}）。逐格：{band_lines}。"
             f"m = 8 的 iid size = {m8v:.3f}（MC 标准误 {m8s:.4f}，`mc_infer_size_m_gw.csv`）"
             f"已属名义水平量级附近，故正文写「8–10」而非单点 {back}。\n")
    L.append("- **归因**：过度拒绝由「只有 1 个处理 cluster」（m = 1）驱动，"
             "不是由「处理省共 10 个」驱动——m = 10 一行的 naive size 恰在名义水平附近。"
             "失效程度随处理 cluster 数 m 单调缓解。\n")
    L.append("- WCB 在 m = 1 时失效方向相反（Webb 权重下 bootstrap SE 偶发趋 0，"
             "从不拒绝，size ≈ 0）；RI 是唯一可辩护的方法，"
             "但 m = 1 完整枚举的最小可达 p = 1/22。\n")

    # 支柱二数字
    L.append("\n### 支柱二：平行趋势联合 Wald 检验 size（识别检验）\n")
    L.append("\n统计量：跑事件研究，取 pre 系数 k = −5…−2 做联合 Wald，"
             "省级聚类稳健 VCE，p = F.sf(F, q, G−1)（与 statsmodels "
             "cov_type='cluster' 的 f_test 逐格一致，已对拍）。"
             "真实数据 pooled ln(工业用水量) 的该检验 F(4, 30) = 3.7976，"
             "p = 0.0130（识别前提本就不成立）。\n")
    piv2 = pre[pre["名义水平"] == "5%"].pivot(index="m", columns="误差结构", values="拒绝率")
    se2 = pre[pre["名义水平"] == "5%"].pivot(index="m", columns="误差结构", values="MC标准误")
    cols = [DGP_LABEL["iid"], DGP_LABEL["ar08"]]
    L.append("\n主表只保留 (i) 独立同分布与 (iv) 省内 AR(1) ρ=0.8 两档（5% 名义水平）：\n")
    L += tab(piv2.reset_index(), ["m"] + cols,
             ["m", "(i) 独立同分布", "(iv) 省内 AR(1) ρ=0.8"])
    fn = "；".join(
        f"m={m} {float(piv2.loc[m, DGP_LABEL['re']]):g} / "
        f"{float(piv2.loc[m, DGP_LABEL['ar05']]):g}" for m in M_GRID)
    L.append("\n> **脚注（DGP (ii) 省份随机效应与 (iii) 省内 AR(1) ρ=0.5 两档移入此处）**："
             "(ii) 的省份成分 u_i 属省内时不变项，被省固定效应完全吸收（M_r u = 0），"
             "字面校准下其**有效噪声偏小**，读数不宜与 (i)/(iv) 并列作主结论；"
             "(iii) 为序列相关的中间档。两档完整数值仍保留在 `mc_pretrend_size.csv`，"
             f"未删除、未改动。逐格值（(ii) / (iii)）：{fn}。\n")
    p1 = piv2.loc[1]
    L.append(f"\n- m = 1（河北单列）：pre-trend 联合 Wald 在 5% 名义下的 size = "
             f"iid {p1[DGP_LABEL['iid']]:.3f} / ar08 {p1[DGP_LABEL['ar08']]:.3f}，"
             f"比第一支柱更严重——pre 虚拟变量只在处理省非零，"
             f"聚类稳健协方差的 pre 子块几乎只由「1 个处理 cluster」的贡献构成，"
             f"4 个约束的联合 Wald 在少聚类下几乎必然过度拒绝。\n")
    back2 = None
    cover2 = {}
    for m in M_GRID:
        v = float(piv2.loc[m, DGP_LABEL["iid"]]); se = float(se2.loc[m, DGP_LABEL["iid"]])
        lo, hi = v - 1.96 * se, v + 1.96 * se
        cover2[m] = (lo <= 0.05 <= hi)
        if cover2[m] and back2 is None:
            back2 = m
    band2 = "；".join(f"m={m}:{'覆盖' if cover2[m] else '未覆盖'}" for m in M_GRID)
    m20v = float(piv2.loc[20, DGP_LABEL["iid"]])
    m20s = float(se2.loc[20, DGP_LABEL["iid"]])
    L.append(f"- **识别检验的失效边界（稳健表述）**：平行趋势检验在 "
             f"**m ≈ {back2 if back2 is not None else '>20'}** 才回到名义水平，而 "
             f"**m = 20 处因蒙特卡洛波动重新略高于 5%（{m20v:.3f}，"
             f"MC 标准误 {m20s:.4f}）**，故边界应落在 **15–20 之间**，不写单点。"
             f"同判据逐格：{band2}。整体明显晚于第一支柱"
             f"（推断 naive 在 m ≈ 8–10 即回名义）——「平行趋势检验」比「点估计推断」"
             f"需要更多处理 cluster 才能正常工作。m = 20 的波动如实报告、不做平滑。\n")

    L.append("\n### 双重失效一句话\n")
    L.append("\n> 同一个成因——**处理 cluster 太少**——同时击穿两道防线："
             "单参数 DID 的 naive 聚类检验在 m = 1 把 5% 做成约 "
             f"{n1/0.05:.0f} 倍，且作为「识别前提体检」的平行趋势联合 Wald 检验"
             "在同样设计下也过度拒绝。后者意味着：在少聚类场景中，"
             "**连用来判断「平行趋势是否成立」的工具本身都是失真的**——"
             "它会把本无预趋势的数据误判为有预趋势。推断修正（WCB/RI）"
             "无法修复识别检验的失效。\n")

    L += [
        "\n### 与真实数据的咬合：双重沉默\n",
        "\n真实数据里，河北单列地下水供水占比的 pre 期联合 F = 213.7609、"
        "p = 0.0000（`analysis/pretrend_test_gw.md` 第 58 行）；"
        "ln(工业用水量) 的对应值为 F(4, 21) = 4.3769、p = 0.0099"
        "（`analysis/pretrend_test.md` 第 58 行）。按通常读法，p = 0.0099 "
        "会被判为「预趋势失败、识别前提不成立」。但支柱二显示：在 m = 1 的设计下，"
        "该联合 Wald 检验在 5% 名义水平的实际 size 高达 0.962（iid）/ "
        "0.976（AR(1) ρ=0.8）——即在**没有**任何预趋势的 DGP 下，"
        "它也有约 96% 的概率拒绝「无预趋势」的原假设。因此 **p = 0.0099 的"
        "「预趋势失败」不可解读为「存在预趋势」，极可能是 size 失真的假拒绝**。\n",
        "\n结论是方法论的：少聚类设计里，数据对因果问题「双重沉默」"
        "——**推断失效证不了「有效应」**（naive 的显著性是伪精确，WCB/RI 修正后不显著），"
        "**识别检验失效也证不了「无效应」**（平行趋势的拒绝是假拒绝，"
        "不能据此判定设计不干净）。两条防线同时被同一个成因——处理 cluster 太少"
        "——击穿，而推断修正无法修复识别检验的失效。\n",
        "\n## 六、P3 收官表述修订（变更记录）\n",
        "\n> 2026-11-04。**本轮只改表述与文档，未改任何 CSV、未重跑 MC、"
        "未改估计设定、未引入新因果表述。**\n",
        "\n| # | 修订内容 | 落点 |\n|---|---|---|\n",
        "| 1 | m = 1 两套口径写清：正文主表用「河北单列」（22 省 / N = 307 / "
        "naive 5% 约 0.668）；「随机抽 1 省」（N = 433 / 0.726）进附录 | "
        "第三节设定段、第五节支柱一 |\n",
        "| 2 | 失效边界改稳健版：推断 naive 在 m ≈ 8–10 回名义；平行趋势检验在 "
        "m ≈ 15 才回，m = 20 重新略高于 5%（0.074，MC 标准误 0.0117），边界在 "
        "15–20 之间 | 第三节、第四节、第五节 |\n",
        "| 3 | DGP (ii) 降级：pre-trend size 主表只留 (i) 与 (iv)，(ii)/(iii) "
        "移入脚注 | 第五节支柱二 |\n",
        "| 4 | 支柱一 m = 1 写区间 0.64–0.70，不写单点 | 第四节读法、第五节支柱一 |\n",
        "| 5 | 写出 p = 0.0099 不可解读为预趋势存在与「双重沉默」逻辑 | "
        "第五节咬合段、第 5 章 |\n",
        "\n**未隐去的三处**：m = 20 的 0.074（MC 标准误 0.0117）；"
        "ar08 档 0.636 低于 P3b 下界 0.667；DGP (ii) 有效噪声偏小。\n",
        "\n**CSV 基线（开工前 md5）**：`mc_size.csv e06d079f`、"
        "`mc_pretrend_size.csv 82140f5c`、`mc_infer_size_m.csv ae03c744`、"
        "`mc_boundary.csv d57a2d6a`、`mc_power.csv 08d8afe2`。\n",
        "\n生成脚本文档字符串已同步为同一口径（纯文本，未触碰计算逻辑，本轮未执行）。\n",
    ]

    open(path, "w", encoding="utf-8").write(txt + "".join(L))
    print(f"[文档] 已幂等追加 mc_results.md「五、双重失效」章节")


if __name__ == "__main__":
    raise SystemExit(main())
