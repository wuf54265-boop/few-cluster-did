# -*- coding: utf-8 -*-
"""
P2b 基准识别（修订版）：修正基期、拆分队列、第二被解释变量、COVID 稳健性、期刊规范图。

设定（全部写死，不允许为“好看”改动）：
  基期修正：adopt_year = 政策生效年（河北 2016、队列 B 2017）。
            过渡年（河北 2016、队列 B 2017）整体从估计样本中剔除，
            基期回到 k = −1（河北 2015 / 队列 B 2016）。
  被解释变量：y1 = ln(用水_工业)；y2 = 供水_地下水 / 供水总量。
  队列 A：河北（2016-07-01 生效）
  队列 B：京津晋蒙鲁豫川陕宁（2017-12-01 生效）
  控制组：其余 21 省（全国推广在 2024-12，样本内全程未处理）
  事件窗口 rel_year ∈ [−6, +6]；端点分箱（k≤−5 → −5；k≥+5 → +5）；基期 k = −1
  k = 0 不设虚拟变量（该期观测已整体剔除）
  双向固定效应（省 + 年），SE 按省聚类（31 cluster）

用法: python scripts/p2b_event_study.py
输出: analysis/ 下全部 P2b 文件
"""
import json
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # 仓库根目录（code/ 的上一级）
PANEL = os.path.join(ROOT, "data", "panel_merged.csv")
TAX = os.path.join(ROOT, "data", "tax_rates.csv")
OUT = os.path.join(ROOT, "analysis")
FIG = os.path.join(OUT, "fig")

COHORT_A = ["河北"]
COHORT_B = ["北京", "天津", "山西", "内蒙古", "山东", "河南", "四川", "陕西", "宁夏"]
TREATED = COHORT_A + COHORT_B

# 基期修正：adopt_year 取政策生效年
ADOPT = {**{p: 2016 for p in COHORT_A}, **{p: 2017 for p in COHORT_B}}
# 过渡年：政策年内生效、覆盖不足一年，整体剔除
TRANS_CELLS = {(p, ADOPT[p]) for p in TREATED}

K_MIN, K_MAX = -6, 6
BIN_LOW, BIN_HIGH = -5, 5
BASE = -1
K_ALL = list(range(BIN_LOW, BIN_HIGH + 1))
# 进入回归的事件虚拟变量：剔除基期 −1，剔除 k=0（观测已剔除，不可估计）
K_VALS = [k for k in K_ALL if k != BASE and k != 0]
PRE_KS = [k for k in K_VALS if k < BASE]

YCOLS = {"y_ind": "工业用水量对数的估计系数",
         "y_gw": "地下水供水占比的估计系数"}
YFILE = {"y_ind": "", "y_gw": "_gw"}

# ---------- 期刊规范图参数 ----------
FIG_W_CM = 8.0        # 单栏宽
FIG_H_CM = 6.2        # 含图注
DPI = 600
PT = 1.0 / 72.0       # 1 pt = 1/72 inch
FS_TICK, FS_AX, FS_NOTE = 7.5, 9.0, 8.0
C_BLACK, C_DARK, C_LIGHT = "black", "0.40", "0.70"


# 历史记录：本脚本上一版本与 P2 的实测值，仅用于改前改后对照，不参与任何计算
HIST = {"n_event": 414, "n_k5": 18, "n_k5_hb": 2,
        "k5_y_ind": (0.0816, 0.1323), "k5_y_gw": (-0.0700, 0.0364),
        "p2_joint_p": 0.8040}

# 图中出现的全部汉字与符号（用于子集化，控制 PDF 体积）
CHARS = ("相对年份工业用水量对数的估计系数地下水供水占比"
         "注：k=−1 为基期，系数约束为 0"
         "拒绝率两队列合并河北单独序列相关参数聚类"
         + "0123456789−., ")


def _ensure_simsun():
    """把 simsun.ttc 第 0 面提取为独立 TTF 并子集化。

    原因：SimSun 在 Windows 上只以 .ttc 集合形式提供，Agg 后端从集合取字形
    会失败并在 PNG 上显示方块（PDF 侧反而正常）。提取为独立 TTF 后两种后端一致。
    """
    try:
        cache = matplotlib.get_cachedir()
    except Exception:
        return None
    out = os.path.join(cache, "simsun_x.ttf")
    if os.path.exists(out):
        return out
    try:
        from fontTools.ttLib import TTCollection, TTFont
        from fontTools import subset as ft_subset
    except Exception:
        return None
    raw = os.path.join(cache, "_simsun_raw.ttf")
    try:
        if not os.path.exists(raw):
            TTCollection(r"C:\Windows\Fonts\simsun.ttc").fonts[0].save(raw)
        f = TTFont(raw)
        f["name"].names = [r for r in f["name"].names
                           if r.nameID not in (1, 4, 6)]
        for nid in (1, 4, 6):
            f["name"].setName("SimSunX", nid, 3, 1, 0x409)
        opts = ft_subset.Options()
        opts.drop_tables += ["DSIG"]
        ss = ft_subset.Subsetter(options=opts)
        ss.populate(text=CHARS)
        ss.subset(f)
        f.save(out)
    except Exception:
        return None
    return out if os.path.exists(out) else None


def setup_font():
    if os.path.exists(r"C:\Windows\Fonts\times.ttf"):
        font_manager.fontManager.addfont(r"C:\Windows\Fonts\times.ttf")
    p = _ensure_simsun()
    if p:
        font_manager.fontManager.addfont(p)
        fallback = ["Times New Roman", "SimSunX"]
    else:
        fallback = ["Times New Roman", "SimSun"]
    # 注意：不能用通用族名 "serif"——那样 _find_fonts_by_props 只解析出首个字体，
    # 中文字形将退到 Last Resort（方块）。必须显式给出候选清单以启用回退链。
    plt.rcParams["font.family"] = fallback
    plt.rcParams["font.serif"] = fallback
    plt.rcParams["axes.unicode_minus"] = True
    plt.rcParams["pdf.fonttype"] = 42      # 嵌入 TrueType，保证排版端可用
    plt.rcParams["ps.fonttype"] = 42


# ---------------------------------------------------------------- 样本构造
def build_panel():
    df = pd.read_csv(PANEL, encoding="utf-8-sig")
    df["year"] = df["year"].astype(int)
    for c in ["用水_工业", "供水_地下水", "供水总量"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["y_ind"] = np.log(df["用水_工业"])
    df["y_gw"] = df["供水_地下水"] / df["供水总量"]

    tax = pd.read_csv(TAX, encoding="utf-8-sig")
    dose = dict(zip(tax["province"],
                    pd.to_numeric(tax["倍率(地下/地表)"], errors="coerce")))
    df["dose"] = df["province"].map(dose).fillna(0.0)

    df["cohort"] = np.where(df["province"].isin(COHORT_A), "A_2016",
                    np.where(df["province"].isin(COHORT_B), "B_2017", "control"))
    df["treat"] = df["province"].isin(TREATED).astype(int)
    df["adopt_year"] = df["province"].map(ADOPT)
    df["post"] = ((df["adopt_year"].notna())
                  & (df["year"] >= df["adopt_year"])).astype(int)
    return df


def drop_transition(d):
    """过渡年（河北 2016、队列 B 2017）整体从估计样本中剔除。"""
    key = list(zip(d["province"], d["year"]))
    return d[[k not in TRANS_CELLS for k in key]].copy()


def prep_event(df, keep_prov=None):
    """构造相对年份、窗口内保留、端点分箱、事件虚拟变量。"""
    d = df.copy()
    if keep_prov is not None:
        d = d[d["province"].isin(keep_prov)].copy()
    d = drop_transition(d)
    d["_ad"] = d["adopt_year"]
    tr = d[d["_ad"].notna()].copy()
    ct = d[d["_ad"].isna()].copy()
    tr["rel_year"] = tr["year"] - tr["_ad"]
    ct["rel_year"] = np.nan
    d = pd.concat([tr, ct], ignore_index=True)
    # 端点分箱：先 clip 到 [−5,+5] 再筛。旧写法（先按 [−6,+6] 筛、后 clip）两端
    # 不对称——河北 2010（k=−6）被塞进 −5 箱，而河北 2023（k=+7）被整个丢弃。
    d["k"] = d["rel_year"].where(d["rel_year"].isna(),
                                 d["rel_year"].clip(BIN_LOW, BIN_HIGH))
    d["_inwin"] = d["k"].isna() | ((d["k"] >= K_MIN) & (d["k"] <= K_MAX))
    d = d[d["_inwin"]].copy()
    for k in K_VALS:
        d[f"ev_{k}"] = ((d["k"] == k) & d["_ad"].notna()).astype(float)
    return d


# ---------------------------------------------------------------- 设计矩阵
def dummies(d, exclude_years=()):
    X = pd.get_dummies(d["province"], prefix="p", drop_first=True).astype(float)
    T = pd.get_dummies(d["year"], prefix="t").astype(float)
    base_y = sorted(d["year"].unique())[0]
    T = T.drop(columns=[f"t_{base_y}"])
    for y in exclude_years:
        c = f"t_{y}"
        if c in T.columns:
            T = T.drop(columns=[c])
    return X, T


def covid_dummies(d):
    """省 × 2020 饱和交互（各省一个），与年份虚拟变量中的 2020 互斥。"""
    J = {}
    for p in sorted(d["province"].unique()):
        J[f"c20_{p}"] = ((d["province"] == p) & (d["year"] == 2020)).astype(float)
    return pd.DataFrame(J, index=d.index)


def reduce_design(Xd, tol=1e-9):
    """按给定列序做秩揭示：剔除与前列线性相关的列（列序保证事件项优先保留）。

    必须处理的两类退化：
      (1) 剔除 2020 年后，该年所在的事件虚拟变量恒为 0；
      (2) 加省×2020 饱和交互后，该年所在的事件虚拟变量被交互项完全吸收。
    两者都使该期系数不可识别，只能剔除并在输出中如实标注。
    """
    n = len(Xd)
    Q, keep = [], []
    for c in Xd.columns:
        v = Xd[c].values.astype(float).copy()
        for q in Q:
            v -= q * np.dot(q, v)
        nv = np.linalg.norm(v)
        if nv > tol * max(1.0, np.sqrt(n)):
            Q.append(v / nv)
            keep.append(c)
    return Xd[keep], [c for c in Xd.columns if c not in keep]


def build_X(dd, cols, covid=None):
    """构造设计矩阵（与 fit 完全同源，供 P3 推断脚本复用以保证 naive 一致）。"""
    X, T = dummies(dd, exclude_years=(2020,) if covid == "a" else ())
    # 列序：常数 → 省×2020 交互 → 事件项 → 省份 → 年份
    # （交互项先于事件项，使被吸收的事件期由秩揭示自动剔除）
    parts = [pd.DataFrame({"const": np.ones(len(dd))}, index=dd.index)]
    if covid == "a":
        parts.append(covid_dummies(dd))
    parts += [dd[cols].astype(float), X, T]
    return reduce_design(pd.concat(parts, axis=1))


def fit(d, ycol, cols, covid=None, drop_2020=False):
    dd = d
    if drop_2020:
        dd = dd[dd["year"] != 2020].copy()
    Xd, dropped = build_X(dd, cols, covid=covid)
    m = sm.OLS(dd[ycol].astype(float), Xd).fit(
        cov_type="cluster", cov_kwds={"groups": dd["province"]})
    return m, dd, dropped


def coef_row(m, c):
    b, se = float(m.params[c]), float(m.bse[c])
    return {"coef": b, "se": se, "t": b / se, "p": float(m.pvalues[c]),
            "ci95_low": b - 1.96 * se, "ci95_high": b + 1.96 * se}


# ---------------------------------------------------------------- 事件研究
def run_event(d, ycol, covid=None, drop_2020=False):
    cols = [f"ev_{k}" for k in K_VALS]
    m, dd, dropped = fit(d, ycol, cols, covid=covid, drop_2020=drop_2020)
    rows = []
    yy2020 = 2020
    for k in K_ALL:
        if k == BASE:
            rows.append({"rel_year": k, "coef": np.nan, "se": np.nan,
                         "t": np.nan, "p": np.nan, "ci95_low": np.nan,
                         "ci95_high": np.nan, "备注": "基期（系数约束为 0）"})
        elif k == 0:
            rows.append({"rel_year": k, "coef": np.nan, "se": np.nan,
                         "t": np.nan, "p": np.nan, "ci95_low": np.nan,
                         "ci95_high": np.nan,
                         "备注": "过渡年（观测已整体剔除，不估计）"})
        elif f"ev_{k}" not in m.params.index:
            rows.append({"rel_year": k, "coef": np.nan, "se": np.nan,
                         "t": np.nan, "p": np.nan, "ci95_low": np.nan,
                         "ci95_high": np.nan,
                         "备注": f"不可估计（该期全部观测为 {yy2020} 年，"
                                 f"被剔除或被省×2020 交互吸收）"})
        else:
            r = coef_row(m, f"ev_{k}")
            r["rel_year"] = k
            r["备注"] = ""
            rows.append(r)
    res = pd.DataFrame(rows)
    res["N"] = int(m.nobs)
    res["n_treat"] = int(dd.loc[dd["adopt_year"].notna(), "province"].nunique())
    res["n_ctrl"] = int(dd.loc[dd["adopt_year"].isna(), "province"].nunique())
    res["n_clusters"] = int(dd["province"].nunique())
    res = res[["rel_year", "coef", "se", "t", "p", "ci95_low", "ci95_high",
               "N", "n_treat", "n_ctrl", "n_clusters", "备注"]]

    R = np.zeros((len(PRE_KS), len(m.params)))
    for i, k in enumerate(PRE_KS):
        R[i, list(m.params.index).index(f"ev_{k}")] = 1.0
    ft = m.f_test(R)
    pre = {"joint_F": float(np.squeeze(ft.statistic)),
           "joint_p": float(np.squeeze(ft.pvalue)),
           "df_num": len(PRE_KS), "df_denom": int(ft.df_denom)}
    return res, pre, m


def run_pretrend_linear(d, ycol, treat_col="treat"):
    """不依赖基期的 pre 期趋势检验。

    仅用 pre 期观测（treat 组取 post=0 的年份；控制组 post 恒为 0，全部保留），
    估计  y = 省FE + 年FE + treat × (year − 2015) + e，SE 按省聚类。
    与事件研究不同，它不依赖任何基期选择，也不受端点分箱影响。
    """
    dd = d[d["post"] == 0].copy()
    dd["tr"] = (dd[treat_col].astype(float) * (dd["year"] - 2015)).astype(float)
    X, T = dummies(dd)
    Xd = pd.concat([pd.DataFrame({"const": np.ones(len(dd))}, index=dd.index),
                    dd[["tr"]], X, T], axis=1)
    m = sm.OLS(dd[ycol].astype(float), Xd).fit(
        cov_type="cluster", cov_kwds={"groups": dd["province"]})
    return {"coef": float(m.params["tr"]), "se": float(m.bse["tr"]),
            "t": float(m.tvalues["tr"]), "p": float(m.pvalues["tr"]),
            "N": int(m.nobs), "n_clusters": int(dd["province"].nunique())}


def run_event_nobin5(d, ycol):
    """k=−5 端点箱敏感性：剔除 k=−5 的观测后重跑，联合 F 只含 k=−4…−2。"""
    dd = d[(d["k"] != BIN_LOW) | d["k"].isna()].copy()
    cols = [f"ev_{k}" for k in K_VALS if k != BIN_LOW]
    for c in cols:
        if c not in dd.columns:
            dd[c] = 0.0
    m, _, _ = fit(dd, ycol, cols)
    ks = [k for k in K_VALS if k != BIN_LOW and k < BASE]
    R = np.zeros((len(ks), len(m.params)))
    for i, k in enumerate(ks):
        R[i, list(m.params.index).index(f"ev_{k}")] = 1.0
    ft = m.f_test(R)
    base = {k: coef_row(m, f"ev_{k}") for k in ks}
    return {"joint_F": float(np.squeeze(ft.statistic)),
            "joint_p": float(np.squeeze(ft.pvalue)),
            "df_num": len(ks), "df_denom": int(ft.df_denom),
            "N": int(m.nobs), "coefs": base}


def run_did(d, ycol, covid=None, drop_2020=False):
    m, dd, _ = fit(d, ycol, ["post"], covid=covid, drop_2020=drop_2020)
    r = coef_row(m, "post")
    r.update({"N": int(m.nobs), "n_clusters": int(dd["province"].nunique()),
              "n_treat": int(dd.loc[dd["adopt_year"].notna(), "province"].nunique()),
              "n_ctrl": int(dd.loc[dd["adopt_year"].isna(), "province"].nunique()),
              "r2": float(m.rsquared), "df_resid": int(m.df_resid)})
    return r


# ---------------------------------------------------------------- 作图
def plot_event(res, stem, ylabel):
    """统一模板：单栏 8.0 cm，600 dpi，宋体 + Times New Roman，灰度。"""
    setup_font()
    fw, fh = FIG_W_CM / 2.54, FIG_H_CM / 2.54
    fig, ax = plt.subplots(figsize=(fw, fh))
    est = res[res["备注"] == ""].copy()
    x = est["rel_year"].astype(float).values
    y = est["coef"].astype(float).values
    lo = est["ci95_low"].astype(float).values
    hi = est["ci95_high"].astype(float).values

    # 连线：pre 段连到基期点（k=−1），post 段只连 post 各点；
    # 两段之间不画穿 k=0 的连线（k=0 是过渡年，未估计，留为断口）
    seg = est[est["rel_year"] < 0]
    if len(seg) >= 1:
        xs = np.append(seg["rel_year"].astype(float).values, BASE)
        ys = np.append(seg["coef"].astype(float).values, 0.0)
        ax.plot(xs, ys, color=C_LIGHT, lw=0.8, solid_capstyle="round", zorder=1)
    seg = est[est["rel_year"] > 0]
    if len(seg) >= 2:
        ax.plot(seg["rel_year"].astype(float).values,
                seg["coef"].astype(float).values, color=C_LIGHT, lw=0.8,
                solid_capstyle="round", zorder=1)

    ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="none", ecolor=C_DARK,
                elinewidth=0.8, capsize=3, capthick=0.8, zorder=2)
    ax.plot(x, y, linestyle="none", marker="o", ms=4.0, color=C_BLACK,
            markerfacecolor=C_BLACK, markeredgecolor=C_BLACK, zorder=3)
    ax.plot([BASE], [0.0], linestyle="none", marker="s", ms=4.5,
            color=C_BLACK, markerfacecolor="white", markeredgecolor=C_BLACK,
            markeredgewidth=0.8, zorder=4)

    ax.axhline(0.0, color="black", lw=0.8, ls="-", zorder=0)

    ax.set_xlabel("相对年份", fontsize=FS_AX, labelpad=3)
    ax.set_ylabel(ylabel, fontsize=FS_AX, labelpad=3)
    # k = 0 处给出刻度与标签（该期不估计，故不画点）；
    # 不手动 set_xticklabels，交给默认格式化器以保留 U+2212 减号字形
    ax.set_xticks([k for k in K_ALL])
    ax.set_xlim(BIN_LOW - 0.6, BIN_HIGH + 0.6)
    ax.tick_params(axis="both", which="major", direction="in", length=3.0,
                   width=0.8, labelsize=FS_TICK, top=True, right=True,
                   labeltop=False, labelright=False)
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_visible(True)
        ax.spines[s].set_linewidth(0.8)
        ax.spines[s].set_color("black")

    # 留白 2 mm（四边）+ 标签所需物理空间（图注移到 Word 图题下，图内不写）
    m = 2 / 25.4                                   # 2 mm → inch
    y_tick = 0.20                                  # y 刻度标签宽度（约 −0.20）
    x_tick = (FS_TICK + 3) * PT                    # x 刻度标签高 + 刻度长
    ax_lbl = (FS_AX + 3) * PT                      # 轴标题 + labelpad
    fig.subplots_adjust(
        left=(m + y_tick + 3 * PT + ax_lbl) / fw,
        right=1 - m / fw, top=1 - m / fh,
        bottom=(m + x_tick + ax_lbl) / fh)

    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=DPI if ext == "png" else None,
                    format=ext, bbox_inches=None, pad_inches=0.0)
    plt.close(fig)


# ---------------------------------------------------------------- 文档
def fmt_md_table(rows, header):
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out) + "\n"


CLUSTER_WARN = (
    "> **少聚类警告**：本表标准误为省级聚类，处理 cluster 仅 10 个"
    "（河北单独时仅 1 个），存在系统性低估，p 值不可作为显著性结论，"
    "推断修正见 P3。\n")


def num(x, nd=4):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main():
    os.makedirs(FIG, exist_ok=True)
    df = build_panel()
    all_prov = sorted(df["province"].unique())
    ctrl_prov = [p for p in all_prov if p not in TREATED]
    specs = [("pooled", None, "两队列合并"),
             ("hebei", list(COHORT_A) + ctrl_prov, "河北单独（对照为 21 个未处理省）"),
             ("cohort17", list(COHORT_B) + ctrl_prov, "队列 B 单独（对照为 21 个未处理省）")]

    base = build_panel()
    pa = base.merge(
        prep_event(base)[["province", "year", "rel_year", "k"]],
        on=["province", "year"], how="left").rename(columns={"k": "rel_year_binned"})
    pa["剔除_过渡年"] = [1 if (p, y) in TRANS_CELLS else 0
                        for p, y in zip(pa["province"], pa["year"])]
    ev_keys = {(p, y) for p, y in zip(prep_event(base)["province"],
                                      prep_event(base)["year"])}
    pa["in_event_sample"] = [1 if (p, y) in ev_keys else 0
                             for p, y in zip(pa["province"], pa["year"])]
    pa_out = pa[["province", "year", "y_ind", "y_gw", "用水_工业", "供水_地下水",
                 "供水总量", "treat", "cohort", "adopt_year", "post", "rel_year",
                 "rel_year_binned", "dose", "剔除_过渡年", "in_event_sample"]].copy()
    pa_out.to_csv(os.path.join(OUT, "panel_analysis.csv"), index=False,
                  encoding="utf-8-sig")

    results, pretests, dids, linpre, nobin5 = {}, {}, {}, {}, {}
    for yc in YCOLS:
        for name, keep, label in specs:
            d = prep_event(df, keep_prov=keep)
            res, pre, _ = run_event(d, yc)
            res.to_csv(os.path.join(OUT, f"event_study{YFILE[yc]}_{name}.csv"),
                       index=False, encoding="utf-8-sig")
            results[(yc, name)] = res
            pretests[(yc, name)] = pre
            dids[(yc, name)] = run_did(d, yc)
            linpre[(yc, name)] = run_pretrend_linear(d, yc)
            nobin5[(yc, name)] = run_event_nobin5(d, yc)
        # 主表 = pooled
        results[(yc, "pooled")].to_csv(
            os.path.join(OUT, f"event_study{YFILE[yc]}.csv"),
            index=False, encoding="utf-8-sig")

    # ---- 图（每个被解释变量三张，统一模板）----
    figmap = {"pooled": "event_study_pooled", "hebei": "appendix_hebei",
              "cohort17": "appendix_cohort17"}
    for yc, ylab in YCOLS.items():
        for name, keep, label in specs:
            stem = os.path.join(FIG, f"{figmap[name]}{YFILE[yc]}")
            plot_event(results[(yc, name)], stem, ylab)

    # ---- COVID 稳健性 ----
    rob = {}
    for yc in YCOLS:
        for name, keep, label in specs:
            d = prep_event(df, keep_prov=keep)
            main = run_did(d, yc)
            a = run_did(d, yc, covid="a")
            b = run_did(d, yc, drop_2020=True)
            ev_a, _, _ = run_event(d, yc, covid="a")
            ev_b, _, _ = run_event(d, yc, drop_2020=True)
            rob[(yc, name)] = {"main": main, "a": a, "b": b,
                               "ev_a": ev_a, "ev_b": ev_b}

    # ---------------- 文档：基准 DID ----------------
    for yc, ylab in YCOLS.items():
        M = [f"# 基准 DID（post 自 adopt_year 起）\n",
             "\n> 被解释变量：" + ("ln(用水_工业)" if yc == "y_ind"
                                  else "地下水供水占比 = 供水_地下水 / 供水总量") + "\n",
             "\n" + CLUSTER_WARN,
             "\n| 样本 | 系数 | 聚类SE | t | p | 95%CI 下限 | 95%CI 上限 | N | "
             "cluster 数 | 处理省 | 控制省 |\n",
             "|---|---|---|---|---|---|---|---|---|---|---|\n"]
        for name, keep, label in specs:
            r = dids[(yc, name)]
            M.append(f"| {label} | {r['coef']:.4f} | {r['se']:.4f} | {r['t']:.3f} | "
                     f"{r['p']:.4f} | {r['ci95_low']:.4f} | {r['ci95_high']:.4f} | "
                     f"{r['N']} | {r['n_clusters']} | {r['n_treat']} | "
                     f"{r['n_ctrl']} |\n")
        M.append("\n## COVID 稳健性（两列全部列出）\n")
        M.append("\n| 样本 | (a) 加省×2020 系数 | (a) 聚类SE | (b) 剔除 2020 系数 | "
                 "(b) 聚类SE | (b) 的 N |\n")
        M.append("|---|---|---|---|---|---|\n")
        for name, keep, label in specs:
            a = rob[(yc, name)]["a"]
            b = rob[(yc, name)]["b"]
            M.append(f"| {label} | {a['coef']:.4f} | {a['se']:.4f} | "
                     f"{b['coef']:.4f} | {b['se']:.4f} | {b['N']} |\n")
        M.append("\n- 主设定列见上表；本表 (a)(b) 两列为同一 post 变量在两种"
                 "设定下的系数，未做任何挑选或删改。\n")
        M.append("- `post = 1{year ≥ adopt_year}`，adopt_year 取政策生效年"
                 "（河北 2016、队列 B 2017）；控制组全程为 0。\n")
        M.append("- 三个样本共用同一估计样本：过渡年（河北 2016、队列 B 2017）"
                 "已整体剔除，且限于事件窗口 rel_year ∈ [−6, +6]。\n")
        open(os.path.join(OUT, f"baseline_did{YFILE[yc]}.md"), "w",
             encoding="utf-8").write("".join(M))

    # ---------------- 文档：平行趋势 ----------------
    for yc, ylab in YCOLS.items():
        L = [f"# 平行趋势检验\n",
             "\n> 被解释变量：" + ("ln(用水_工业)" if yc == "y_ind"
                                  else "地下水供水占比 = 供水_地下水 / 供水总量") + "\n",
             "\n" + CLUSTER_WARN,
             "\n> 基期 k = −1；pre 系数（k = −5…−2）全部报告，含不显著者，"
             "未做任何挑选。\n"]

        # ---- 先出「不依赖基期的 pre 期趋势检验」，再出依赖基期的联合 F ----
        L.append("\n## 一、pre 期线性趋势检验（不依赖基期）\n")
        L.append("\n设定：仅用 pre 期观测（处理组取 post = 0 的年份；控制组 post 恒为 0，"
                 "全部保留），估计\n\n```\n"
                 "y = 省FE + 年FE + treat × (year − 2015) + e\n```\n\n"
                 "SE 按省聚类。该检验不依赖基期选择，也不受端点分箱影响。\n")
        rows = []
        for name, keep, label in specs:
            v = linpre[(yc, name)]
            rows.append([label, f"{v['coef']:+.4f}", f"{v['se']:.4f}",
                         f"{v['t']:+.2f}", f"{v['p']:.4f}", str(v["N"]),
                         str(v["n_clusters"])])
        L.append(fmt_md_table(rows, ["样本", "treat×year 系数", "聚类SE", "t", "p",
                                     "N", "cluster 数"]))

        for name, keep, label in specs:
            r = results[(yc, name)]
            pt = pretests[(yc, name)]
            L.append(f"\n## 二、事件研究 pre 系数与联合 F（{label}）\n")
            rows = []
            for _, x in r[r["rel_year"] < 0].sort_values("rel_year").iterrows():
                if x["备注"]:
                    rows.append([f"{int(x['rel_year'])}", "—", "—", "—", "—",
                                 "—", "—", x["备注"]])
                else:
                    rows.append([f"{int(x['rel_year'])}", f"{x['coef']:.4f}",
                                 f"{x['se']:.4f}", f"{x['t']:.3f}",
                                 f"{x['p']:.4f}", f"{x['ci95_low']:.4f}",
                                 f"{x['ci95_high']:.4f}", x["备注"]])
            L.append(fmt_md_table(rows, ["k", "系数", "聚类SE", "t", "p",
                                         "95%CI 下限", "95%CI 上限", "备注"]))
            L.append(f"\n**联合 F 检验（H₀: 全部 pre 系数为 0）**："
                     f"F({pt['df_num']}, {pt['df_denom']}) = {pt['joint_F']:.4f}，"
                     f"**p = {pt['joint_p']:.4f}**\n")
            L.append(f"是否触发 p < 0.10 的停止条件："
                     f"**{'是' if pt['joint_p'] < 0.10 else '否'}**\n")

        L.append("\n## 三、k = −5 端点箱敏感性（剔除 k = −5 后重跑）\n")
        rows = []
        for name, keep, label in specs:
            v = nobin5[(yc, name)]
            ks = sorted(v["coefs"])
            cs = " / ".join(f"k={k}: {v['coefs'][k]['coef']:+.4f}" for k in ks)
            rows.append([label, cs, f"{v['joint_F']:.4f}", f"{v['joint_p']:.4f}",
                         f"F({v['df_num']}, {v['df_denom']})", str(v["N"]),
                         "是" if v["joint_p"] < 0.10 else "否"])
        L.append(fmt_md_table(rows, ["样本", "pre 系数（k=−4/−3/−2）", "联合F",
                                     "p 值", "自由度", "N", "p < 0.10？"]))

        L.append("\n## 四、pre 系数单调性目视检查（k 由远及近）\n")
        for name, keep, label in specs:
            r = results[(yc, name)]
            pr = r[(r["rel_year"] < 0) & (r["备注"] == "")].sort_values("rel_year")
            L.append(f"- {label}：" + " → ".join(f"{v:.4f}" for v in pr["coef"]) + "\n")
        L.append("\n## 五、全部事件研究系数（含 post）\n")
        for name, keep, label in specs:
            r = results[(yc, name)]
            L.append(f"\n### {label}\n")
            rows = []
            for _, x in r.sort_values("rel_year").iterrows():
                if x["备注"]:
                    rows.append([f"{int(x['rel_year'])}", "—", "—", "—", "—", "—",
                                 "—", x["备注"]])
                else:
                    rows.append([f"{int(x['rel_year'])}", f"{x['coef']:.4f}",
                                 f"{x['se']:.4f}", f"{x['t']:.3f}", f"{x['p']:.4f}",
                                 f"{x['ci95_low']:.4f}", f"{x['ci95_high']:.4f}", ""])
            L.append(fmt_md_table(rows, ["k", "系数", "聚类SE", "t", "p",
                                         "95%CI 下限", "95%CI 上限", "备注"]))
        open(os.path.join(OUT, f"pretrend_test{YFILE[yc]}.md"), "w",
             encoding="utf-8").write("\n".join(L))

    # ---------------- 文档：COVID 稳健性 ----------------
    Rc = ["# COVID 稳健性：全部系数\n",
          "\n" + CLUSTER_WARN,
          "\n- (a) 加省 × 2020 饱和交互（各省一个虚拟变量，与 2020 年虚拟变量互斥）；\n",
          "- (b) 直接剔除 2020 年。\n",
          "\n> 代数说明：饱和交互会把落入 2020 的单元完全吸收，其代数效果等价于剔除"
          "这些单元，故 **点估计应当与 (b) 完全相同**；但 (a) 仍把这些单元计入 N，"
          "使小样本修正项不同，聚类 SE 会略大。下表给出核验所需的全部数值。\n"]

    eq = []
    for yc in YCOLS:
        for name, keep, label in specs:
            a, b = rob[(yc, name)]["a"], rob[(yc, name)]["b"]
            pred = (((a["N"] - 1) / a["df_resid"])
                    / ((b["N"] - 1) / b["df_resid"])) ** 0.5
            eq.append([label, ("ln(工业用水量)" if yc == "y_ind"
                               else "地下水供水占比"),
                       f"{abs(a['coef'] - b['coef']):.2e}",
                       f"{a['se'] / b['se']:.4f}", f"{pred:.4f}",
                       f"{a['se'] / b['se'] - pred:+.4f}"])
    Rc.append("\n## 一、(a) 与 (b) 的等价性核验\n")
    Rc.append(fmt_md_table(eq, ["样本", "被解释变量", "点估计绝对差",
                                "SE 比 (a/b) 实测", "小样本修正比理论值",
                                "实测 − 理论"]))
    Rc.append("\n理论值 = √{[(Nₐ−1)/dfₐ] / [(N_b−1)/df_b]}；"
              "点估计差应为 0（浮点级），SE 差异应仅由该修正项产生。\n")
    Rc.append("\n> 注意：在分队列样本下，2020 年所在的事件期（河北 k=4、"
              "队列 B k=3）在 (a)(b) 两种设定下均不可识别，已由秩揭示剔除，"
              "系数留空并注明；pooled 样本下该期仍可识别，但 2020 单元被吸收后"
              "只由另一队列的同 k 期提供信息。\n")

    for yc, ylab in YCOLS.items():
        Rc.append(f"\n## 被解释变量：{ylab}\n")
        Rc.append("\n### 基准 DID\n")
        rows = []
        for name, keep, label in specs:
            g = rob[(yc, name)]
            rows.append([label, num(g["main"]["coef"]), num(g["main"]["se"]),
                         num(g["a"]["coef"]), num(g["a"]["se"]),
                         num(g["b"]["coef"]), num(g["b"]["se"]),
                         str(g["b"]["N"])])
        Rc.append(fmt_md_table(rows, ["样本", "主设定系数", "主设定SE",
                                      "(a) 系数", "(a) SE", "(b) 系数", "(b) SE",
                                      "(b) N"]))
        for name, keep, label in specs:
            Rc.append(f"\n### 事件研究全部系数（{label}）\n")
            rows = []
            ev = results[(yc, name)].sort_values("rel_year")
            ea = rob[(yc, name)]["ev_a"].set_index("rel_year")
            eb = rob[(yc, name)]["ev_b"].set_index("rel_year")
            for _, x in ev.iterrows():
                k = int(x["rel_year"])
                if str(x["备注"]).strip():
                    rows.append([f"{k}", "—", "—", "—", "—", "—", "—", x["备注"]])
                elif (k not in ea.index or pd.isna(ea.loc[k, "coef"])):
                    rows.append([f"{k}", f"{x['coef']:.4f}", f"{x['se']:.4f}",
                                 "不可估计", "不可估计", "不可估计", "不可估计",
                                 "该期全部观测为 2020 年"])
                else:
                    rows.append([f"{k}", f"{x['coef']:.4f}", f"{x['se']:.4f}",
                                 f"{ea.loc[k, 'coef']:.4f}", f"{ea.loc[k, 'se']:.4f}",
                                 f"{eb.loc[k, 'coef']:.4f}", f"{eb.loc[k, 'se']:.4f}",
                                 ""])
            Rc.append(fmt_md_table(rows, ["k", "主设定系数", "主设定SE", "(a) 系数",
                                          "(a) SE", "(b) 系数", "(b) SE", "备注"]))
    open(os.path.join(OUT, "robustness_covid.md"), "w",
         encoding="utf-8").write("\n".join(Rc))

    # ---------------- descriptive.csv ----------------
    pre = df[df["year"] <= 2015].copy()
    pre["grp"] = np.where(pre["province"].isin(TREATED), "处理组", "控制组")
    desc = []
    for var, nm in [("y_ind", "ln(工业用水量)"), ("用水_工业", "工业用水量(亿m³)"),
                    ("y_gw", "地下水供水占比"), ("供水_地下水", "地下水供水量(亿m³)"),
                    ("供水_地表水", "地表水供水量(亿m³)"),
                    ("供水总量", "供水总量(亿m³)"), ("用水总量", "用水总量(亿m³)")]:
        v = pd.to_numeric(pre[var], errors="coerce")
        for g in ("处理组", "控制组"):
            s = v[pre["grp"] == g]
            desc.append({"变量": nm, "组别": g, "均值": s.mean(),
                         "标准差": s.std(), "样本数": int(s.notna().sum())})
    desc = pd.DataFrame(desc)
    desc["差异(处理-控制)"] = np.nan
    for var in desc["变量"].unique():
        t = desc[(desc["变量"] == var) & (desc["组别"] == "处理组")]["均值"].iloc[0]
        c = desc[(desc["变量"] == var) & (desc["组别"] == "控制组")]["均值"].iloc[0]
        desc.loc[desc["变量"] == var, "差异(处理-控制)"] = t - c
    desc.to_csv(os.path.join(OUT, "descriptive.csv"), index=False,
                encoding="utf-8-sig")

    # ---------------- README ----------------
    n_all = len(df)
    pooled_d = prep_event(df)
    n_es = len(pooled_d)
    n_k5 = int((pooled_d["k"] == BIN_HIGH).sum())
    n_k5_hb = int(((pooled_d["k"] == BIN_HIGH)
                   & (pooled_d["province"] == "河北")).sum())
    k5_ind = results[("y_ind", "pooled")]
    k5_ind = k5_ind[k5_ind["rel_year"] == BIN_HIGH].iloc[0]
    k5_gw = results[("y_gw", "pooled")]
    k5_gw = k5_gw[k5_gw["rel_year"] == BIN_HIGH].iloc[0]

    R = ["# P2b 基准识别：分析设定说明\n",
         "> 脚本：`scripts/p2b_event_study.py`（一键重跑）\n",
         "\n## 〇、估计设定变更与结论变化\n",
         "\n| 版本 | adopt_year | 过渡年处理 | 基期（k = −1） | "
         "pooled · ln(工业用水量) 联合 F 的 p |\n",
         "|---|---|---|---|---|\n",
         "| 第一版（P2） | 河北 2017 / 队列 B 2018 | "
         "留在样本内、被归入基期 | 河北 2016 / 队列 B 2017 | **0.8040** |\n",
         f"| 第二版（P2b，本版） | 河北 2016 / 队列 B 2017 | **整体剔除** | "
         f"河北 2015 / 队列 B 2016 | "
         f"**{pretests[('y_ind', 'pooled')]['joint_p']:.4f}** |\n",
         "\n**为何以第二版为准**：\n",
         "1. 第一版把政策已覆盖的年份（河北 2016 下半年、队列 B 2017 年 12 月）"
         "当作基期，等于用\"已部分受处理\"的期作参照，会系统性压低处理组与控制组"
         "在基期上的差异，p = 0.8040 是这一设定造成的，不是数据本身平稳。\n",
         "2. 基期必须是政策生效前的完整年份，第二版满足，第一版不满足。\n",
         "3. 代价是真实差异暴露出来：第二版两个被解释变量、三套样本的联合 F "
         "全部 p < 0.10。这是把已知设定缺陷修掉之后的诚实结果。\n",
         "\n### 端点分箱不对称的修复（本版内部）\n",
         "\n旧写法先按 rel_year ∈ [−6, +6] 筛、再 clip 到 [−5, +5]，导致两端不对称："
         "河北 2010（k = −6）被塞进 −5 箱，而河北 2023（k = +7）被整个丢弃。"
         "现改为先 clip 再筛。\n",
         "\n| | 修复前 | 修复后 |\n",
         "|---|---|---|\n",
         f"| 事件研究 N（两队列合并） | {HIST['n_event']} | **{n_es}** |\n",
         f"| k = +5 观测数 | {HIST['n_k5']} | **{n_k5}** |\n",
         f"| 其中河北 | {HIST['n_k5_hb']}（2021/2022） | "
         f"**{n_k5_hb}**（2021/2022/2023） |\n",
         f"| k = +5 系数 ln(工业用水量) | {HIST['k5_y_ind'][0]:+.4f} "
         f"(SE {HIST['k5_y_ind'][1]:.4f}) | **{k5_ind['coef']:+.4f}** "
         f"(SE {k5_ind['se']:.4f}) |\n",
         f"| k = +5 系数 地下水供水占比 | {HIST['k5_y_gw'][0]:+.4f} "
         f"(SE {HIST['k5_y_gw'][1]:.4f}) | **{k5_gw['coef']:+.4f}** "
         f"(SE {k5_gw['se']:.4f}) |\n",
         "\n> 与预期值 N = 415 的差是 **9 条 = 队列 B 2010（k = −7）**。按先 clip 再筛"
         "的对称写法，k = −7 与 k = +7 应一并进入各自的端点箱，故这 9 条必须保留。"
         "若只回收河北 2023（+1）而仍剔除队列 B 2010（−9），可得 N = 415，"
         "但那是负端开窗、正端闭窗的单向处理，与本项修复的对称性目标相悖，"
         "故未采用。k = +5 的验证目标（21 条、其中河北 3 条）两端一致。\n",
         "\n## 一、基期修正（相对 P2 的变更）\n",
         "- **adopt_year 改取政策生效年**：河北 2016、队列 B 2017。\n",
         "- **过渡年整体剔除**：河北 2016、队列 B 2017 两个（省, 年）单元"
         "全部从估计样本中删除，不再作为基期。\n",
         "- **基期回到 k = −1**：河北 2015 年、队列 B 2016 年。\n",
         "- k = 0 不设事件虚拟变量（该期观测已剔除，不可估计），"
         "故图中 k = 0 处为断口。\n",
         "\n## 二、处理定义\n",
         "| 组别 | 省份 | 政策生效 | adopt_year | 剔除的过渡年 |\n",
         "|---|---|---|---|---|\n",
         f"| 队列 A | {'、'.join(COHORT_A)} | 2016-07-01 | **2016** | 2016 |\n",
         f"| 队列 B | {'、'.join(COHORT_B)} | 2017-12-01 | **2017** | 2017 |\n",
         "| 控制组 | 其余 21 省 | —（全国推广 2024-12，样本内全程未处理） | — | — |\n",
         "\n## 三、被解释变量\n",
         "| 代号 | 定义 | 单位 |\n",
         "|---|---|---|\n",
         "| `y_ind` | ln(用水_工业) | 对数 |\n",
         "| `y_gw` | 供水_地下水 / 供水总量 | 占比（0—1） |\n",
         "\n两套结果分文件存放，`_gw` 后缀为第二被解释变量，互不覆盖。\n",
         "\n## 四、事件窗口与分箱规则\n",
         f"- rel_year = year − adopt_year。\n",
         f"- **保留窗口**：rel_year ∈ [{K_MIN}, {K_MAX}]，超出者剔除。\n",
         f"- **端点分箱**：k ≤ {BIN_LOW} 合为 {BIN_LOW}；k ≥ {BIN_HIGH} 合为 {BIN_HIGH}。\n",
         f"- **基期**：k = {BASE}（系数约束为 0，不估计）。\n",
         f"- **进入回归的 k**：{K_VALS}（k = 0 因观测剔除而不设虚拟变量）。\n",
         f"- **pre 系数**：{PRE_KS}，全部报告。\n",
         "- 控制组 rel_year 缺失，事件虚拟变量取 0，但其观测全部保留"
         "（用于估计省份与年份固定效应）。\n",
         "\n## 五、样本剔除与规模\n",
         f"- 原始 `panel_merged.csv`：{n_all} 行（31 省 × 2010—2023，无缺失）。\n",
         f"- 事件研究样本（两队列合并）：**{n_es}** 行。\n",
         "- 剔除项：过渡年 10 个单元（河北 2016、队列 B 各省 2017）；"
         "窗口外 9 个单元（队列 B 2010，k = −7）与 1 个单元（河北 2023，k = 7）。\n",
         f"- 河北单独样本：{len(prep_event(df, keep_prov=list(COHORT_A) + ctrl_prov))} 行；"
         f"队列 B 单独样本：{len(prep_event(df, keep_prov=list(COHORT_B) + ctrl_prov))} 行。\n",
         "- 未因被解释变量缺失剔除任何观测。\n",
         "\n## 六、模型\n",
         "```\n",
         "y_pt = α_p + λ_t + Σ_{k≠−1} β_k · 1{year − adopt_year = k} + ε_pt\n",
         "```\n",
         "- α_p 省份固定效应；λ_t 年份固定效应。\n",
         "- OLS 双向固定效应；**SE 按省聚类（31 个 cluster）**。\n",
         "- 本步**不做** wild cluster bootstrap / 随机化推断 / Callaway–Sant'Anna（属 P3）。\n",
         "\n## 七、COVID 稳健性\n",
         "- **(a)** 加省 × 2020 饱和交互（各省一个虚拟变量；与 2020 年虚拟变量"
         "互斥，避免共线）。\n",
         "- **(b)** 直接剔除 2020 年（每省一年）。\n",
         "- 两者系数全部列于 `robustness_covid.md`，未做挑选。\n",
         "- **不可识别期**：分队列样本下，2020 年所在的事件期"
         "（河北 k = 4、队列 B k = 3）在 (a)(b) 下均不可识别，由秩揭示自动剔除，"
         "系数留空并注明，不插值、不替代。\n",
         "- **等价性**：(a)(b) 点估计完全相同（差 < 1e-14），聚类 SE 差异完全来自"
         "小样本修正项；(a) 中被吸收的 2020 单元仍计入 N。实测与理论值逐条核对"
         "见 `robustness_covid.md` 第一节。\n",
         "\n## 八、作图规范\n",
         "| 项目 | 取值 |\n",
         "|---|---|\n",
         f"| 图幅 | 单栏宽 {FIG_W_CM:.1f} cm × 高 {FIG_H_CM:.1f} cm |\n",
         f"| 分辨率 | PNG **{DPI} dpi**（{int(FIG_W_CM / 2.54 * DPI)} × "
         f"{int(FIG_H_CM / 2.54 * DPI)} px）；另出 PDF 矢量版 |\n",
         "| 中文字体 | 宋体 SimSun（`simsun.ttc` 第 0 面；运行时提取为独立 TTF 后登记，"
         "否则 Agg 侧取字形失败会显示方块） |\n",
         "| 西文字体 | Times New Roman（`times.ttf`） |\n",
         f"| 字号 | 刻度 {FS_TICK} pt、轴标题 {FS_AX} pt、图注 {FS_NOTE} pt |\n",
         "| 四周留白 | 2 mm |\n",
         "| 坐标轴 | 闭合框四边；刻度朝内长 3 pt；无网格线；y = 0 为黑色实线 0.8 pt |\n",
         "| 估计点 | 实心圆 ⌀ 4 pt，黑色 |\n",
         "| 基期点 | 空心方形，白填充黑边 |\n",
         "| 误差棒 | 0.8 pt 线 + 横帽 capsize = 3 |\n",
         "| 连线 | 0.8 pt 实线，浅灰 0.70，在 k = 0 处断开（该期未估计） |\n",
         "| 配色 | 仅黑 / 深灰 0.40 / 浅灰 0.70 / 白，黑白打印可辨 |\n",
         "| 图内文字 | **仅轴标签与刻度**；无标题、无 N=、无竖线元信息串 |\n",
         "| x 轴刻度 | −5…−1、0、1…5 全部给出；k = 0 只有刻度与标签、不画点"
         "（该期不估计） |\n",
         "| 图注 | 写在 Word 图题下方，8 pt：「k = −1 为基期，系数约束为 0」，"
         "图内不出现 |\n",
         "\n图题（写在 Word 中，不在图内）：\n",
         "- 图 1 水资源税改革对工业用水量的动态效应（两队列合并）\n",
         "- 图 A1 水资源税改革对工业用水量的动态效应：河北队列\n",
         "- 图 A2 水资源税改革对工业用水量的动态效应：2017 扩围九省队列\n",
         "- 图 2 水资源税改革对地下水供水占比的动态效应（两队列合并）\n",
         "- 图 A3 / 图 A4 同上，分队列\n",
         "\n图注（Word 中，8 pt）：k = −1 为基期，系数约束为 0；k = 0 为过渡年，"
         "观测已剔除、不估计。样本量与处理省数量见对应 md，图内一律不写。\n",
         "\n## 九、产出文件\n",
         "| 文件 | 内容 |\n",
         "|---|---|\n",
         "| `panel_analysis.csv` | 分析样本（y_ind、y_gw、treat、cohort、"
         "adopt_year、post、rel_year、dose） |\n",
         "| `event_study.csv` / `_hebei.csv` / `_cohort17.csv` | "
         "ln(工业用水量) 三套样本事件研究 |\n",
         "| `event_study_gw.csv` / `_gw_hebei.csv` / `_gw_cohort17.csv` | "
         "地下水供水占比三套样本事件研究 |\n",
         "| `baseline_did.md` / `baseline_did_gw.md` | 基准 DID + COVID 两列 |\n",
         "| `pretrend_test.md` / `pretrend_test_gw.md` | 一、pre 期线性趋势检验"
         "（不依赖基期）；二、pre 系数逐个 + 联合 F；三、k=−5 敏感性；"
         "四、单调性；五、全部系数 |\n",
         "| `robustness_covid.md` | COVID 两种设定的全部系数 |\n",
         "| `descriptive.csv` | 政策前（2010—2015）处理组 vs 控制组描述统计 |\n",
         "| `fig/*.png` + `fig/*.pdf` | 6 张图，统一模板 |\n",
         ]
    open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write("".join(R))

    summary = {
        "n_event_sample": int(n_es),
        "joint_p": {f"{yc}_{n}": pretests[(yc, n)]["joint_p"]
                    for yc in YCOLS for n, _, _ in specs},
        "did": {f"{yc}_{n}": {k: v for k, v in dids[(yc, n)].items()}
                for yc in YCOLS for n, _, _ in specs},
    }
    json.dump(summary, open(os.path.join(OUT, "_summary.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=2)

    for yc in YCOLS:
        for name, keep, label in specs:
            p = pretests[(yc, name)]
            d = dids[(yc, name)]
            print(f"[{yc}/{name}] N={d['N']} jointF={p['joint_F']:.3f} "
                  f"p={p['joint_p']:.4f} | DID={d['coef']:.4f}({d['se']:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
