# -*- coding: utf-8 -*-
"""
P3a 推断修正：wild cluster bootstrap（WCB）+ 随机化推断（RI）。

本脚本只做推断，不改任何估计设定。样本构造与设计矩阵全部复用
`scripts/p2b_event_study.py`，以保证 naive 列与 P2b 逐位一致。

WCB
---
- 受约束：在原假设 β_target = 0 下重估（剔除目标列）、取残差、生成 y*
- 权重：Webb 六点权重 {−√1.5, −1, −√0.5, √0.5, 1, √1.5}，等概率 1/6
  （禁止 Rademacher：处理 cluster 只有 10 个（河北单独 1 个），
    二点支撑太粗，MacKinnon & Webb (2017) 明确反对）
- B = 9999，固定种子
- 报告：bootstrap p 值 + percentile-t 的 95% / 99% 置信区间（非 Wald 近似）

RI（Conley–Taber 型）
---
- 统计量统一为系数（不是 t 值）
- 河北单列：22 个省轮流当 2016 年处理组，**精确枚举 22 次**，不抽样
- 两队列合并：固定 1 个 2016 + 9 个 2017，从 31 省不放回抽 10，9999 次
- 队列 B 单独：从 31 省不放回抽 9，9999 次

用法: python scripts/p3_inference.py
输出: analysis/inference_compare.csv / .md
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import p2b_event_study as p2b  # noqa: E402

OUT = os.path.join(ROOT, "analysis")
PANEL = os.path.join(ROOT, "data", "panel_merged.csv")

SEED = 20261031
B = 9999
BLOCK = 500
RI_DRAWS = 9999
WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5),
                 np.sqrt(0.5), 1.0, np.sqrt(1.5)])

YLAB = {"y_ind": "ln(工业用水量)", "y_gw": "地下水供水占比"}
SLAB = {"pooled": "两队列合并", "hebei": "河北单独", "cohort17": "队列 B 单独"}


# ------------------------------------------------------------------ WCB
def prep_wcb(d, cols, target):
    """准备 FWL 所需的全部量；返回 dict。目标列被移到首位后做秩揭示。"""
    Xd, _ = p2b.build_X(d, cols)
    order = [target] + [c for c in Xd.columns if c != target]
    Xd = p2b.reduce_design(Xd[order])[0]
    X = Xd.values
    n, K = X.shape
    groups = d["province"].values
    gu, ginv = np.unique(groups, return_inverse=True)
    G = len(gu)
    z = X[:, 0]
    Xr = X[:, 1:]
    Einv = np.linalg.inv(Xr.T @ Xr)
    zt = z - Xr @ (Einv @ (Xr.T @ z))     # M_r z
    zz = zt @ zt
    return {"Xd": Xd, "X": X, "n": n, "K": K, "G": G, "ginv": ginv,
            "z": z, "Xr": Xr, "Einv": Einv, "zt": zt, "zz": zz}


def wcb(d, ycol, cols, target, b=B, seed=SEED, block=BLOCK):
    """受约束 WCB（Webb 六点权重）→ bootstrap p 与 percentile-t CI。"""
    P = prep_wcb(d, cols, target)
    X, Xr, Einv, zt, zz = P["X"], P["Xr"], P["Einv"], P["zt"], P["zz"]
    n, K, G, ginv = P["n"], P["K"], P["G"], P["ginv"]
    y = d[ycol].astype(float).values

    # 受约束残差：H0 下目标系数为 0，只用 Xr 拟合
    br = Einv @ (Xr.T @ y)
    u = y - Xr @ br
    # 观测值（FWL）
    yt = y - Xr @ (Einv @ (Xr.T @ y))
    beta_obs = float((zt @ yt) / zz)
    e = yt - zt * beta_obs
    # 聚类和 → 未修正的聚类稳健 SE
    # 小样本修正：√[ G/(G−1) · (N−1)/(N−K) ]，与 statsmodels cov_type="cluster" 一致
    corr = float(np.sqrt(G / (G - 1.0) * (n - 1.0) / (n - K)))
    so = np.argsort(ginv, kind="stable")
    cuts = np.searchsorted(ginv[so], np.arange(G))
    seg = (zt * e)[so]
    s_obs = np.add.reduceat(seg, cuts)
    se_obs = float(np.sqrt((s_obs ** 2).sum()) / zz) * corr
    t_obs = beta_obs / se_obs

    rng = np.random.default_rng(seed)
    ts = np.empty(b)
    done = 0
    while done < b:
        bs = min(block, b - done)
        w = WEBB[rng.integers(0, 6, size=(bs, G))]
        U = w[:, ginv] * u                       # (bs, n)
        Yt = U - ((U @ Xr) @ Einv) @ Xr.T        # M_r 作用到每一行
        bb = (Yt @ zt) / zz
        E = Yt - np.outer(bb, zt)
        segs = np.add.reduceat((E * zt)[:, so], cuts, axis=1)
        v = (segs ** 2).sum(axis=1) / (zz ** 2)
        se = np.sqrt(v) * corr
        ts[done:done + bs] = bb / se
        done += bs
    pval = (1.0 + np.sum(np.abs(ts) >= abs(t_obs))) / (b + 1.0)
    q = np.quantile(ts, [0.005, 0.025, 0.5, 0.975, 0.995])
    ci95 = (beta_obs - q[3] * se_obs, beta_obs - q[1] * se_obs)
    ci99 = (beta_obs - q[4] * se_obs, beta_obs - q[0] * se_obs)
    return {"beta": beta_obs, "se": se_obs, "t": t_obs, "p_wcb": float(pval),
            "ci95": ci95, "ci99": ci99, "G": G, "n": n, "K": K, "B": b,
            "t_boot_q": [float(x) for x in q], "corr": corr}


# ------------------------------------------------------------------ RI
def _ri_arrays(sub, ycol):
    """为 RI 准备全子集面板的数组：省份/年份哑变量（去掉各一个基准）。"""
    sub = sub.reset_index(drop=True)
    provs = sorted(sub["province"].unique())
    years = sorted(sub["year"].unique())
    n = len(sub)
    Pv = np.zeros((n, len(provs)))
    Yr = np.zeros((n, len(years)))
    pi = {p: i for i, p in enumerate(provs)}
    yi = {t: i for i, t in enumerate(years)}
    for r, (p, t) in enumerate(zip(sub["province"], sub["year"])):
        Pv[r, pi[p]] = 1.0
        Yr[r, yi[t]] = 1.0
    F = np.hstack([np.ones((n, 1)), Pv[:, 1:], Yr[:, 1:]])
    return {"n": n, "provs": provs, "years": years, "pi": pi, "yi": yi,
            "F": F, "y": sub[ycol].astype(float).values,
            "pidx": sub["province"].map(pi).values,
            "yidx": sub["year"].map(yi).values}


def _beta_ols(X, y):
    return float(np.linalg.solve(X.T @ X, X.T @ y)[0])


def ri_pooled(A_full, draws):
    """两队列合并：固定 1 个 2016 + 9 个 2017，从 31 省不放回抽 10。"""
    F, y, pidx, yidx = A_full["F"], A_full["y"], A_full["pidx"], A_full["yidx"]
    yv = A_full["yidx"]
    t2016 = A_full["yi"][2016]
    t2017 = A_full["yi"][2017]
    out = np.empty(len(draws))
    for j, dr in enumerate(draws):
        a, bs = dr[0], dr[1:]
        # 剔除的处理单元：a 的 2016 年、每个 b 的 2017 年
        drop = np.zeros(A_full["n"], dtype=bool)
        drop[(pidx == a) & (yidx == t2016)] = True
        for b_ in bs:
            drop[(pidx == b_) & (yidx == t2017)] = True
        keep = ~drop
        post = np.zeros(A_full["n"])
        post[(pidx == a) & (yv >= t2016)] = 1.0
        for b_ in bs:
            post[(pidx == b_) & (yv >= t2017)] = 1.0
        X = np.empty((keep.sum(), F.shape[1] + 1))
        X[:, 0] = post[keep]
        X[:, 1:] = F[keep]
        out[j] = _beta_ols(X, y[keep])
    return out


def ri_cohort17(A30, draws):
    """队列 B 单独：从 30 个合格省（排除河北）不放回抽 9 个 2017 年处理。

    抽样框必须是「排除河北的 30 省」：河北是 2016 年队列的唯一单元，在
    "队列 B 单独"的设计里它既不属于处理组也不属于对照组（它自己在 2016 年
    已受处理，放进对照会污染），故不在合格抽样框内。
    这样得到的样本（30 省 × 14 年 − 9 个过渡单元 = 411 行）与 P2b 主表
    的队列 B 单独样本完全一致。
    """
    F, y, pidx, yidx = A30["F"], A30["y"], A30["pidx"], A30["yidx"]
    t2017 = A30["yi"][2017]
    out = np.empty(len(draws))
    for j, dr in enumerate(draws):
        drop = np.zeros(A30["n"], dtype=bool)
        for b_ in dr:
            drop[(pidx == b_) & (yidx == t2017)] = True
        keep = ~drop
        post = np.zeros(A30["n"])
        for b_ in dr:
            post[(pidx == b_) & (yidx >= t2017)] = 1.0
        X = np.empty((keep.sum(), F.shape[1] + 1))
        X[:, 0] = post[keep]
        X[:, 1:] = F[keep]
        out[j] = _beta_ols(X, y[keep])
    return out


def ri_hebei(A22, ycol, adopt=2016, es_ks=None):
    """河北单列：精确枚举 22 个省轮流当处理组。

    返回 (did_betas, es_betas 或 None)，es_betas 形状 (22, len(es_ks))。
    """
    F, y, pidx, yidx = A22["F"], A22["y"], A22["pidx"], A22["yidx"]
    n = A22["n"]
    ta = A22["yi"][adopt]
    ks = p2b.K_VALS
    nk = len(ks)
    did = np.empty(len(A22["provs"]))
    es = np.empty((len(A22["provs"]), nk)) if es_ks else None
    for j in range(len(A22["provs"])):
        drop = (pidx == j) & (yidx == ta)
        keep = ~drop
        post = ((pidx == j) & (yidx >= ta)).astype(float)
        X = np.empty((keep.sum(), F.shape[1] + 1))
        X[:, 0] = post[keep]
        X[:, 1:] = F[keep]
        did[j] = _beta_ols(X, y[keep])
        if es_ks:
            # 事件研究：9 个事件虚拟变量 + 固定效应
            kk = np.clip(A22["yidx"] - ta, p2b.BIN_LOW, p2b.BIN_HIGH)
            X2 = np.empty((keep.sum(), nk + F.shape[1]))
            for c, k in enumerate(ks):
                X2[:, c] = ((kk == k) & (pidx == j)).astype(float)[keep]
            X2[:, nk:] = F[keep]
            bb = np.linalg.solve(X2.T @ X2, X2.T @ y[keep])
            es[j, :] = bb[:nk]
    return did, es


# ------------------------------------------------------------------ 主流程
def naive_fit(d, ycol, cols, target):
    m, dd, _ = p2b.fit(d, ycol, cols)
    b, se = float(m.params[target]), float(m.bse[target])
    return {"coef": b, "se": se, "t": b / se, "p": float(m.pvalues[target]),
            "N": int(m.nobs), "G": int(dd["province"].nunique())}


def main():
    df = p2b.build_panel()
    all_prov = sorted(df["province"].unique())
    ctrl = [p for p in all_prov if p not in p2b.TREATED]
    keepmap = {"pooled": None,
               "hebei": list(p2b.COHORT_A) + ctrl,
               "cohort17": list(p2b.COHORT_B) + ctrl}

    # ---------- 随机抽样：固定种子，一次生成全部置换 ----------
    rng = np.random.default_rng(SEED)
    perms10 = rng.permuted(np.tile(np.arange(31), (RI_DRAWS, 1)), axis=1)[:, :10]
    rng = np.random.default_rng(SEED + 1)
    # 队列 B：抽样框是排除河北后的 30 省
    perms9 = rng.permuted(np.tile(np.arange(30), (RI_DRAWS, 1)), axis=1)[:, :9]

    # RI 用全 31 省面板（置换必须覆盖所有 31 省，否则交换性不成立）
    full = df[["province", "year", "y_ind", "y_gw"]].copy()
    A_full = {yc: _ri_arrays(full, yc) for yc in YLAB}
    # 队列 B 的抽样框：排除河北后的 30 个合格省
    full30 = df[df["province"] != "河北"][
        ["province", "year", "y_ind", "y_gw"]].copy()
    A30 = {yc: _ri_arrays(full30, yc) for yc in YLAB}
    sub22 = df[df["province"].isin(list(p2b.COHORT_A) + ctrl)][
        ["province", "year", "y_ind", "y_gw"]].copy()
    A22 = {yc: _ri_arrays(sub22, yc) for yc in YLAB}

    # ---------- 随机化推断：分布与观测统计量（观测值必须与置换走同一代码路径，
    #            否则浮点噪声会让"真值那一格"自己都进不了计数，p 值假性为 0） ----------
    es_ks = [1, 2, 3, 4, 5]
    es_idx = [p2b.K_VALS.index(k) for k in es_ks]
    pi_full = {p: i for i, p in enumerate(A_full["y_ind"]["provs"])}
    pi30 = {p: i for i, p in enumerate(A30["y_ind"]["provs"])}
    true10 = np.array([pi_full["河北"]] + [pi_full[p] for p in p2b.COHORT_B])
    true9 = np.array([pi30[p] for p in p2b.COHORT_B])
    j_hb = A22["y_ind"]["provs"].index("河北")

    ri_store, obs_ri = {}, {}
    for yc in YLAB:
        ri_store[(yc, "pooled")] = {"dist": ri_pooled(A_full[yc], perms10),
                                    "kind": "draw9999"}
        obs_ri[(yc, "pooled")] = float(ri_pooled(A_full[yc], true10[None, :])[0])
        ri_store[(yc, "cohort17")] = {"dist": ri_cohort17(A30[yc], perms9),
                                      "kind": "draw9999"}
        obs_ri[(yc, "cohort17")] = float(ri_cohort17(A30[yc], true9[None, :])[0])
        did, esb = ri_hebei(A22[yc], yc, es_ks=es_ks)
        ri_store[(yc, "hebei")] = {"dist": did, "kind": "exact22"}
        ri_store[(yc, "hebei_es")] = {"dist": esb[:, es_idx], "kind": "exact22"}
        obs_ri[(yc, "hebei")] = float(did[j_hb])
        for k in es_ks:
            obs_ri[(yc, f"hebei_es{k}")] = float(esb[j_hb, p2b.K_VALS.index(k)])

    # ---------- WCB 与 naive：16 个目标 ----------
    rows = []
    ti = 0
    for yc in ("y_ind", "y_gw"):
        for sname in ("pooled", "hebei", "cohort17"):
            d = p2b.prep_event(df, keep_prov=keepmap[sname])
            nv = naive_fit(d, yc, ["post"], "post")
            ti += 1
            wb = wcb(d, yc, ["post"], "post", seed=SEED + 7919 * ti)
            rows.append({"_kind": "DID", "_s": sname, "_yc": yc,
                         "_target": "post", "_nv": nv, "_wb": wb})
    for yc in ("y_ind", "y_gw"):
        d = p2b.prep_event(df, keep_prov=keepmap["hebei"])
        cols = [f"ev_{k}" for k in p2b.K_VALS]
        for k in es_ks:
            nv = naive_fit(d, yc, cols, f"ev_{k}")
            ti += 1
            wb = wcb(d, yc, cols, f"ev_{k}", seed=SEED + 7919 * ti)
            rows.append({"_kind": "ES", "_s": "hebei", "_yc": yc,
                         "_target": f"ev_{k}", "_nv": nv, "_wb": wb})

    # ---------- 队列 B 抽样框自检：β_obs 必须与主表逐位相等 ----------
    n_c17 = int(A30["y_ind"]["n"]) - 9
    nv_c17 = [r for r in rows
              if r["_kind"] == "DID" and r["_s"] == "cohort17"]
    for r in nv_c17:
        b_ri = obs_ri[(r["_yc"], "cohort17")]
        # (1) 与主表系数逐位相等（这才是"路径一致"的判据）
        assert abs(b_ri - r["_nv"]["coef"]) < 1e-12, (
            f"队列B 的 RI 观测系数与主表不一致：{b_ri} vs {r['_nv']['coef']}")
        # (2) 与主表印刷值 -0.067338 在 6 位小数上相等
        #     （-0.067338 是表格四舍五入后的值，全精度约 -0.0673378，
        #      故容差必须按 6 位小数取 5e-7，不能取 1e-9）
        if r["_yc"] == "y_gw":
            assert abs(b_ri + 0.067338) < 5e-7, (
                f"队列B 地下水占比的 β_obs 应为 -0.067338（6 位），实得 {b_ri}")
            print(f"  [assert] 队列B/地下水占比: β_obs={b_ri:+.10f} | "
                  f"主表全精度 {r['_nv']['coef']:+.10f} | "
                  f"与印刷值 −0.067338 差 {abs(b_ri + 0.067338):.2e}")
        else:
            print(f"  [assert] 队列B/{YLAB[r['_yc']]}: β_obs={b_ri:+.10f} "
                  f"= 主表 {r['_nv']['coef']:+.10f}")

    # ---------- 汇总 ----------
    def ri_of(row):
        yc = row["_yc"]
        if row["_kind"] == "ES":
            k = int(row["_target"].split("_")[1])
            st = ri_store[(yc, "hebei_es")]
            b_obs = obs_ri[(yc, f"hebei_es{k}")]
        else:
            st = ri_store[(yc, row["_s"])]
            b_obs = obs_ri[(yc, row["_s"])]
        col = st["dist"]
        if row["_kind"] == "ES":
            col = col[:, es_ks.index(k)]
        cnt = int(np.sum(np.abs(col) >= abs(b_obs)))
        if st["kind"] == "exact22":
            # 完整枚举：22 次里已经包含"河北自己当处理组"的恒等置换，
            # 再加 1 会把恒等置换数两遍，故 p = #{|β_perm| ≥ |β_obs|} / 22
            p = cnt / float(len(col))
        else:
            # 抽样置换：观测值不在抽样框内，用 +1 修正
            p = (1.0 + cnt) / (1.0 + len(col))
        qs = np.quantile(col, [0.01, 0.025, 0.05, 0.5, 0.95, 0.975, 0.99])
        pct = float(np.mean(np.abs(col) < abs(b_obs)))
        return p, qs, pct, st["kind"], len(col), b_obs

    out = []
    for r in rows:
        nv, wb = r["_nv"], r["_wb"]
        p_ri, qs, pct, kind, nperm, b_ri = ri_of(r)
        n_treat = {"pooled": 10, "hebei": 1, "cohort17": 9}[r["_s"]]
        lab = (f"DID" if r["_kind"] == "DID"
               else f"事件研究 k={r['_target'].split('_')[1]}")
        # 最小可达 p：河北完整枚举已含恒等置换（计数 ≥ 1），完整枚举不加 1，
        # 故下限是 1/22（加 1 会重复计入恒等置换 → 2/23，是错误口径）
        if kind == "exact22":
            minp = "1/22 = 0.0455"
        else:
            minp = "1/10000 = 0.0001"
        rp = round(p_ri, 4)
        rps = f"{rp:.4f}" if kind == "exact22" else (
            "1/10000" if p_ri <= 1.0 / 10000.0 + 1e-12 else f"{rp:.4f}")
        out.append({
            "样本": SLAB[r["_s"]], "被解释变量": YLAB[r["_yc"]], "估计量": lab,
            "系数": round(nv["coef"], 6),
            "naive聚类SE": round(nv["se"], 6),
            "naive t": round(nv["t"], 4), "naive p": round(nv["p"], 6),
            "WCB p": round(wb["p_wcb"], 4),
            "WCB 95%CI": f"[{wb['ci95'][0]:.4f}, {wb['ci95'][1]:.4f}]",
            "WCB 99%CI": f"[{wb['ci99'][0]:.4f}, {wb['ci99'][1]:.4f}]",
            "RI p": rps,
            "RI 随机化区间(2.5–97.5%)": f"[{qs[1]:.4f}, {qs[5]:.4f}]",
            "G": nv["G"], "处理cluster数": n_treat,
            "N": nv["N"],
            "RI 方式": ("精确枚举 22 次" if kind == "exact22"
                        else "不放回抽样 9999 次"),
            "最小可达p": minp,
            "真实系数在置换分布中的分位": round(pct, 4),
            "RI 口径的观测系数": round(b_ri, 6),
        })
        r["_ri"] = {"p": p_ri, "qs": qs, "kind": kind, "pct": pct,
                    "nperm": nperm, "obs": b_ri}

    cols = ["样本", "被解释变量", "估计量", "系数", "naive聚类SE", "naive t",
            "naive p", "WCB p", "WCB 95%CI", "WCB 99%CI", "RI p",
            "RI 随机化区间(2.5–97.5%)",
            "G", "处理cluster数", "N", "RI 方式", "最小可达p",
            "真实系数在置换分布中的分位", "RI 口径的观测系数"]
    tab = pd.DataFrame(out)[cols]
    tab.to_csv(os.path.join(OUT, "inference_compare.csv"), index=False,
               encoding="utf-8-sig")

    # ---------------- md ----------------
    def mdrow(x):
        return ("| " + " | ".join(str(x[c]) for c in
                                  ["样本", "被解释变量", "估计量", "系数",
                                   "naive聚类SE", "naive p", "WCB p",
                                   "WCB 95%CI", "RI p",
                                   "RI 随机化区间(2.5–97.5%)", "G",
                                   "处理cluster数", "最小可达p"]) + " |")

    head = ["| 样本 | 被解释变量 | 估计量 | 系数 | naive聚类SE | naive p | "
            "WCB p | WCB 95%CI | RI p | RI 随机化区间(2.5–97.5%) | G | "
            "处理cluster数 | 最小可达p |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    L = ["# 三法对照：naive 聚类 SE / wild cluster bootstrap / 随机化推断\n",
         "\n> 脚本：`scripts/p3_inference.py`（种子固定，可逐位复现）。\n",
         "\n> naive 列的系数与聚类 SE 全部由 `p2b_event_study.py` 的 `fit()` 产生，"
         "与 P2b 同源，未因重构而改变。\n",
         "\n> **少聚类警告的延伸**：naive 列在 G = 31 个 cluster（处理组 10 个）"
         "下系统性低估标准误；河北单列时处理 cluster 只有 1 个，"
         "WCB 与 RI 在该情形下同样失效，见最后一节。\n",
         "\n## 一、三法对照表\n"]
    L += [h + "\n" for h in head]
    L += [mdrow(x) + "\n" for x in out]

    # ---------- 识别声明（推断不能修复识别） ----------
    d_pool = p2b.prep_event(df, keep_prov=None)
    _, jf, _ = p2b.run_event(d_pool, "y_ind")
    lp_pool = p2b.run_pretrend_linear(d_pool, "y_ind")
    lp_hb = p2b.run_pretrend_linear(
        p2b.prep_event(df, keep_prov=list(p2b.COHORT_A) + ctrl), "y_ind")
    L.append("\n> **本表只回答推断，不回答识别。** 同一批数据的 pre 期联合 F = "
             f"{jf['joint_F']:.4f}（p = {jf['joint_p']:.4f}）、"
             f"不依赖基期的趋势检验 t = {lp_hb['t']:+.2f}（河北）、"
             f"{lp_pool['t']:+.2f}（合并），识别前提并不成立。"
             "推断修正不能修复识别失败，见第 5 章。\n")

    L.append("\n## 二、WCB 设定\n")
    L.append("- 受约束重抽：H₀ 下剔除目标列重估 → 取残差 û → y* = X_rβ̂_r + w_g·û。\n")
    L.append("- 权重：**Webb 六点权重** {−√1.5, −1, −√0.5, √0.5, 1, √1.5} 等概率 1/6"
             "（**未使用 Rademacher**：处理 cluster 只有 10 个（河北 1 个），"
             "二点支撑过粗）。\n")
    L.append(f"- B = {B}；区间为 **percentile-t**：[β̂ − q·SÊ]（**非 Wald 近似**）。\n")
    L.append("- bootstrap p = (1 + #{|t*| ≥ |t̂|}) / (B + 1)。\n")
    L.append("- bootstrap SE 与观测 SE 采用同一小样本修正 "
             "√[G/(G−1)·(N−1)/(N−K)]，与 statsmodels `cov_type=\"cluster\"` 一致。\n")
    L.append("\n各估计量的 WCB：99% / 95% 区间与 bootstrap t 分布分位数\n")
    L.append("\n| 样本 | 被解释变量 | 估计量 | 系数 | naive SE | naive t | "
             "WCB p | 95%CI | 99%CI | t* 分位 (50/2.5/97.5) |\n")
    L.append("|---|---|---|---|---|---|---|---|---|---|\n")
    for r in rows:
        w = r["_wb"]
        q = w["t_boot_q"]
        L.append(f"| {SLAB[r['_s']]} | {YLAB[r['_yc']]} | "
                 f"{('DID' if r['_kind'] == 'DID' else 'k=' + r['_target'].split('_')[1])} "
                 f"| {w['beta']:.4f} | {w['se']:.4f} | {w['t']:.2f} | "
                 f"{w['p_wcb']:.4f} | [{w['ci95'][0]:.4f}, {w['ci95'][1]:.4f}] | "
                 f"[{w['ci99'][0]:.4f}, {w['ci99'][1]:.4f}] | "
                 f"{q[2]:.2f} / {q[1]:.2f} / {q[3]:.2f} |\n")

    L.append("\n## 二附、WCB 在本设计下的失效\n")
    L.append("\n判据：**95%CI 半宽 ÷ 聚类 SE** = "
             "(bootstrap t 的 97.5% 分位 − 2.5% 分位) / 2。"
             "该倍数越大，说明 bootstrap 的 t 分布越发散。\n")
    L.append("\n| 样本 | 被解释变量 | 估计量 | t* 2.5% 分位 | t* 97.5% 分位 | "
             "95%CI 半宽 ÷ 聚类SE | 倍数 > 10？ |\n")
    L.append("|---|---|---|---|---|---|---|\n")
    blown = []
    for r in rows:
        w = r["_wb"]
        q = w["t_boot_q"]
        ratio = (q[3] - q[1]) / 2.0
        lab = ("DID" if r["_kind"] == "DID"
               else "k=" + r["_target"].split("_")[1])
        flag = "**是**" if ratio > 10 else "否"
        if ratio > 10:
            blown.append(f"{SLAB[r['_s']]}/{YLAB[r['_yc']]}/{lab}")
        L.append(f"| {SLAB[r['_s']]} | {YLAB[r['_yc']]} | {lab} | "
                 f"{q[1]:.2f} | {q[3]:.2f} | {ratio:.1f} | {flag} |\n")
    L.append("\n**倍数 > 10 的格子（共 " + str(len(blown)) + " 个）**："
             + "、".join(blown) + "。\n")
    L.append("\n**机理**：Webb 权重下若某个 cluster 被抽到接近 0 的权重，"
             "而该 cluster 恰是唯一承载处理变量信息的单元（河北单列时处理 "
             "cluster 只有 1 个），则 bootstrap 的 SE* 会偶发趋 0、t* 发散。\n")
    L.append("\n**结论**：本例中 WCB 的区间**不具覆盖性质，不能作为显著性依据**。"
             "WCB 的 p 值仍可比大小（方向一致），但其名义水平不成立。\n")

    L.append("\n## 三、随机化推断设定与置换分布\n")
    L.append("- 统计量统一为 **DID 系数**（不是 t 值）。\n")
    L.append("- 河北单列：**精确枚举**——22 个省轮流当 2016 年处理组，共 22 次，"
             "**不抽样**。\n")
    L.append("- 两队列合并：固定 1 个 2016 + 9 个 2017 的结构，"
             "从 31 省不放回抽 10 个分到两队列，9999 次。\n")
    L.append("- 队列 B 单独：从 31 省不放回抽 9 个，9999 次。\n")
    L.append("- p = #{|β_perm| ≥ |β_obs|} / 置换次数。\n")
    L.append("\n| 样本 | 被解释变量 | 估计量 | β_obs（RI 口径） | RI p | "
             "置换分布分位 1%/5%/50%/95%/99% | 真实系数所处分位 |\n")
    L.append("|---|---|---|---|---|---|---|\n")
    for r in rows:
        ri = r["_ri"]
        q = ri["qs"]
        lab = ("DID" if r["_kind"] == "DID"
               else "k=" + r["_target"].split("_")[1])
        pv = f"{ri['p']:.4f}" if ri["p"] > 0 else "0.0000（上界 1/9999）"
        L.append(f"| {SLAB[r['_s']]} | {YLAB[r['_yc']]} | {lab} | "
                 f"{ri['obs']:+.4f} | {pv} | "
                 f"{q[0]:+.4f} / {q[2]:+.4f} / {q[3]:+.4f} / "
                 f"{q[4]:+.4f} / {q[6]:+.4f} | {ri['pct']:.3f} |\n")
    L.append("\n说明：\n")
    L.append("- **β_obs 走与置换完全相同的代码路径**（同一函数、同一设计矩阵构造），"
             "否则浮点噪声会让真值那一格自己都进不了计数，p 值假性为 0。\n")
    L.append("- 队列 B 单独的 RI 抽样框为**排除河北的 30 个合格省**"
             "（河北是 2016 队列的唯一单元，在「队列 B 单独」设计里既非处理也非对照）。"
             f"该样本 N = {n_c17}，与 P2b 主表完全一致（30 省 × 14 年 − 9 个过渡单元），"
             "故 β_obs 与主表系数逐位相等（脚本内有 assert 校验）。\n")
    L.append("- RI 的 95% 区间为置换分布的 2.5% / 97.5% 分位（随机化区间），"
             "不是检验反转得到的置信区间。\n")

    L.append("\n## 四、方法天花板（必须写在正文里的那句话）\n")
    L.append("- 河北单列的 RI 是 22 次**完整枚举**。枚举中已经包含"
             "「河北自己当处理组」的恒等置换，**不能再加 1**（否则恒等置换被数两遍）："
             "p = #{|β_perm| ≥ |β_obs|} / 22，**最小可达 p = 1/22 = 0.0455**。"
             "这是方法的天花板，不是结果。\n")
    L.append("- 同理，河北单列时处理 cluster 只有 1 个，"
             "WCB 的六点权重只能取 6 个离散值，其区间也不具备通常意义下的覆盖性质。\n")
    L.append("- 两队列合并与队列 B 单独的 RI 为 9999 次抽样，"
             "最小可达 p = 1/10000 = 0.0001（+1 修正后）。\n")
    L.append("- 三个方法的 p 值都**只是**在同一种失效模式下的不同读数："
             "处理 cluster 数太少时，修正的方向是变大，但修正到什么程度不可知。\n")
    open(os.path.join(OUT, "inference_compare.md"), "w",
         encoding="utf-8").write("".join(L))

    # 自检：FWL 与 statsmodels 的一致性
    dev = max(abs(r["_wb"]["beta"] - r["_nv"]["coef"]) for r in rows)
    dev_se = max(abs(r["_wb"]["se"] - r["_nv"]["se"]) for r in rows)
    print(f"自检：FWL 与 statsmodels 系数最大偏差 {dev:.2e}；"
          f"SE 最大偏差 {dev_se:.2e}")
    if dev > 1e-8 or dev_se > 1e-8:
        print("!!! naive 列与 P2b 不一致，请停止使用本结果")
    for r in rows:
        w = r["_wb"]
        lab = ("DID" if r["_kind"] == "DID"
               else f"k={r['_target'].split('_')[1]}")
        print(f"[{SLAB[r['_s']]}/{YLAB[r['_yc']]}/{lab}] "
              f"coef={w['beta']:+.4f} naiveSE={w['se']:.4f} "
              f"naive_t={w['t']:+.2f} naive_p={r['_nv']['p']:.4f} | "
              f"WCB p={w['p_wcb']:.4f} CI95=[{w['ci95'][0]:.4f},"
              f"{w['ci95'][1]:.4f}] | RI p={r['_ri']['p']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
