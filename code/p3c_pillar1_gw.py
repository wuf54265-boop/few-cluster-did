"""P3c 支柱一：真 y_gw 版单参数推断 size 的 m 网格。

被解释变量由 p3c_montecarlo.py 本身真正切换（Frame.fit_mu_sigma 的 L107
与 selfcheck_pretrend 的 L383 已字面改为 y_gw）；本脚本不再做任何属性覆盖，
只逐行复刻主循环的支柱一部分并输出到 mc_infer_size_m_gw.csv。

其余设定一律不变：R = 500、A = 10、WCB B = 999、RI 999 次、
m ∈ {1,2,3,5,8,10,15,20}、四档误差、seed = 20261101、df_denom = G-1。

不写 mc_infer_size_m.csv（y_ind 版）、不写 mc_pretrend_size.csv（支柱二）、
不重出图、不改 mc_results.md。run_batch 的 pretrend 计数在此丢弃。

自证（stdout 末尾）：
  1) y_ind 与 y_gw 的 sigma2 / ICC / rho 对比；
  2) mc_infer_size_m.csv 与 mc_infer_size_m_gw.csv 的逐格 diff；
  3) 若 diff 为 0 格，按红线停机，不写任何解释。
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3c_montecarlo as P  # noqa: E402
import p2b_event_study as p2b  # noqa: E402


def post_col(frame):
    return (p2b.build_panel().set_index(["province", "year"])["post"]
            .reindex(pd.MultiIndex.from_arrays([frame.pnames, frame.yvals]))
            .fillna(0).values)


def calib(frame, ycol, d):
    """复刻 P.Frame.fit_mu_sigma 的口径，对指定被解释变量算校准参数。"""
    y = getattr(frame, ycol)
    beta = np.linalg.lstsq(frame.F, y, rcond=None)[0]
    resid = y - frame.F @ beta
    sigma2 = float(resid.var(ddof=0))
    Yr = np.zeros((frame.n, frame.ny))
    Yr[np.arange(frame.n), frame.yidx] = 1.0
    F1 = np.hstack([np.ones((frame.n, 1)), Yr[:, 1:], d.reshape(-1, 1)])
    r1 = y - F1 @ np.linalg.lstsq(F1, y, rcond=None)[0]
    ni = np.bincount(frame.pidx, minlength=frame.np)
    gm = np.bincount(frame.pidx, weights=r1, minlength=frame.np) / ni
    msw = float(np.sum((r1 - gm[frame.pidx]) ** 2) / (frame.n - frame.np))
    msb = float(np.sum(ni * (gm - r1.mean()) ** 2) / (frame.np - 1))
    su2 = max(0.0, (msb - msw) / ni.mean())
    icc = su2 / (su2 + msw) if (su2 + msw) > 0 else 0.0
    e = resid.reshape(frame.np, frame.ny)
    rho_emp = float(np.corrcoef(e[:, :-1].ravel(), e[:, 1:].ravel())[0, 1])
    return sigma2, icc, rho_emp


def main():
    panel = pd.read_csv(P.PANELA, encoding="utf-8-sig")
    panel["year"] = panel["year"].astype(int)
    # P.Frame.fit_mu_sigma 已改为 y = self.y_gw，此处得到的即 y_gw 校准
    f22, f31 = P.build_frames(panel)

    # ---------------- 自证 1：校准参数对比 ----------------
    print("=== 自证 1：校准参数对比（y_ind vs y_gw） ===")
    print("框架   被解释变量      sigma2        ICC      rho_emp(残差一阶自相关)")
    cal = {}
    for tag, f in [("22省", f22), ("31省", f31)]:
        d = post_col(f)
        for ycol in ("y_ind", "y_gw"):
            s2, icc, rho = calib(f, ycol, d)
            cal[(tag, ycol)] = (s2, icc, rho)
            print(f"{tag:6s} {ycol:10s} {s2:.8f}  {icc:.4f}   {rho:+.4f}")
    print("DGP 设定 rho（AR 档，固定常数，不随被解释变量变化）："
          f"ar05 = {P.RHO['ar05']}, ar08 = {P.RHO['ar08']}; "
          "iid = 0, re = 无 rho（用 ICC）")
    for tag, f in [("22省", f22), ("31省", f31)]:
        a, b = cal[(tag, "y_ind")], cal[(tag, "y_gw")]
        print(f"{tag}: |Δsigma2|={abs(a[0]-b[0]):.8f}  "
              f"|ΔICC|={abs(a[1]-b[1]):.4f}  |Δrho_emp|={abs(a[2]-b[2]):.4f}  "
              f"ICC 是否变化: {'是' if abs(a[1]-b[1]) > 1e-9 else '否'}")
        # 断言：主脚本当前口径确实是 y_gw
        assert abs(f.sigma2 - b[0]) < 1e-12, f"{tag}: frame.sigma2 不是 y_gw 口径"
        assert abs(f.icc - b[1]) < 1e-9, f"{tag}: frame.icc 不是 y_gw 口径"
    print("断言通过：frame.sigma2 / frame.icc 与 y_gw 校准值逐位一致（主脚本已切到 y_gw）")

    R_tot, A, B, nperm = P.R_TOTAL, P.A_DRAWS, P.B_WCB, P.N_PERM
    print(f"\n参数：R={R_tot} A={A} WCB B={B} RI perm={nperm} seed={P.SEED}")
    print("被解释变量：y_gw（地下水供水占比）；随机流逐行复刻主循环")

    # ---------------- 主循环（支柱一） ----------------
    rows = []
    for m in P.M_GRID:
        frame = f22 if m == 1 else f31
        nA = A
        Ra = R_tot // nA
        Rused = Ra * nA
        V, exact = P.build_V(m, frame, nperm, P.SEED + 31 * m)
        for dgp in P.DGPS:
            seeds = np.random.default_rng(P.SEED + 101 * m + P.DGPS.index(dgp))
            cnt = {k: {0.05: 0, 0.10: 0} for k in ("naive", "wcb", "ri")}
            for _ in range(nA):
                _, assign = P.draw_assignment(m, frame, seeds)
                ctx = P.build_context(frame, assign)
                seed_batch = int(seeds.integers(0, 2 ** 31 - 1))
                rng = np.random.default_rng(seed_batch)
                o = P.run_batch(ctx, V, exact, dgp, Ra, B, frame,
                                frame.sigma2, frame.icc, rng)
                # pretrend 计数不收集、不输出（支柱二保持原状）
                for key in cnt:
                    for lv in (0.05, 0.10):
                        cnt[key][lv] += o[key][lv]
            for lv in (0.05, 0.10):
                for key in ("naive", "wcb", "ri"):
                    p2 = cnt[key][lv] / Rused
                    rows.append({
                        "m": m, "误差结构": P.DGP_LABEL[dgp], "方法": key,
                        "名义水平": f"{int(lv * 100)}%",
                        "拒绝率": round(p2, 4),
                        "MC标准误": round(float(np.sqrt(p2 * (1 - p2) / Rused)), 4),
                        "R": Rused, "G": frame.np, "N": ctx["n"],
                    })
            print(f"[m={m:2d}/{dgp:5s}] G={frame.np} N={ctx['n']} | "
                  f"naive5={cnt['naive'][0.05]/Rused:.3f} "
                  f"WCB5={cnt['wcb'][0.05]/Rused:.3f} "
                  f"RI5={cnt['ri'][0.05]/Rused:.3f}")

    out = pd.DataFrame(rows)
    path = os.path.join(P.OUT, "mc_infer_size_m_gw.csv")
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"\n已覆盖写出 {path}  行数={len(out)}")
    print("\n=== mc_infer_size_m_gw.csv (naive/WCB/RI, iid 5%) ===")
    print(out[(out["误差结构"] == P.DGP_LABEL["iid"]) &
              (out["名义水平"] == "5%")].to_string(index=False))

    # ---------------- 自证 2：diff ----------------
    old = pd.read_csv(os.path.join(P.OUT, "mc_infer_size_m.csv"),
                      encoding="utf-8-sig")
    key = ["m", "误差结构", "方法", "名义水平"]
    cmp = old.merge(out, on=key, suffixes=("_yind", "_ygw"))
    dif = (cmp["拒绝率_ygw"] - cmp["拒绝率_yind"]).abs()
    ndiff = int((dif > 1e-12).sum())
    print("\n=== 自证 2：diff（mc_infer_size_m.csv vs mc_infer_size_m_gw.csv） ===")
    print(f"总格数 = {len(cmp)} | 有差异格数 = {ndiff} | 最大 |差| = {dif.max():.4f}")
    by_dgp = cmp.assign(d=dif).groupby("误差结构")["d"].agg(
        格数="size", 有差异=lambda x: int((x > 1e-12).sum()), 最大差="max")
    print("\n按误差结构分组：")
    print(by_dgp.to_string())
    if ndiff:
        print("\n差异明细（前 30 行）：")
        print(cmp[dif > 1e-12][key + ["拒绝率_yind", "拒绝率_ygw"]]
              .head(30).to_string(index=False))
        print(f"\n结论：有差异格数 {ndiff} > 0，真 y_gw 版与 y_ind 版不同。")
        return 0

    # ---- 红线：diff 为 0 时停机，不写任何解释 ----
    print("\n=== STOP：有差异格数 = 0 ===")
    print("已字面修改 p3c_montecarlo.py 的 L107 / L383 为 y_gw；自证 1 显示 ICC 确实变化。")
    print("但两版 CSV 有差异格数 = 0。按任务红线，此处停止，不写任何解释，交回用户判断。")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
