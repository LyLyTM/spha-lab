"""Benchmark 15 bảng cho spha-lab (mặc định regime khó vừa).

Chạy: python3 benchmarks/bench_spha.py
Regime mặc định: n=240, K=4, d=16, signal=1.2, noise=0.8, proto_corr=1.0,
hard_frac=0.18, unstable_frac=0.15, p_in=0.10, p_out=0.012, lọc t=2,
120 epoch. Số liệu là trung bình theo seed ghi ở từng bảng.
"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from spha_lab.core import baselines, generate, run_spha

HARD = dict(signal=1.2, noise=0.8, proto_corr=1.0)


def mean_runs(seeds, gen_kw=None, run_kw=None, keys=("ari", "acc")):
    gen_kw = {**HARD, **(gen_kw or {})}
    rows = [run_spha(generate(seed=s, **gen_kw), seed=s, **(run_kw or {}))
            for s in seeds]
    out = {}
    for k in keys:
        vals = [r[k] for r in rows]
        if isinstance(vals[0], tuple):
            out[k] = tuple(float(np.mean([v[i] for v in vals])) for i in range(3))
        else:
            out[k] = float(np.nanmean(vals))
    return out


def table(title, header, rows):
    print(f"\n== {title} ==")
    print(" | ".join(header))
    for r in rows:
        print(" | ".join(str(x) for x in r))


def f(x, nd=3):
    return f"{x:.{nd}f}"


def main():
    t0 = time.time()
    S5, S4 = range(5), range(4)

    # 1. Regimes vs baselines
    rows = []
    for name, gk in [("de (signal2.2,orth)", dict(signal=2.2, noise=0.55, proto_corr=0.0)),
                     ("kho-vua (mac dinh)", {}),
                     ("kho (signal1.0,noise0.9)", dict(signal=1.0, noise=0.9)),
                     ("proto-gan (corr2.0)", dict(proto_corr=2.0))]:
        g = {**HARD, **gk}
        bl = [baselines(generate(seed=s, **g), seed=s) for s in S5]
        r = mean_runs(S5, gk, keys=("ari", "acc", "frac_B", "frac_S"))
        rows.append([name, f(np.mean([b["spherical_km"]["ari"] for b in bl])),
                     f(np.mean([b["euclidean_km"]["ari"] for b in bl])),
                     f(np.mean([b["oracle_proto"]["ari"] for b in bl])),
                     f(r["ari"]), f(r["acc"]), f(r["frac_B"]), f(r["frac_S"])])
    table("1. Regime: baseline ARI vs SPHA-toy (5 seed)",
          ["regime", "sph-km", "euc-km", "oracleC", "spha", "acc", "|B|/n", "|S|/n"], rows)

    # 2. Ablation
    rows = []
    for name, rk in [("full", {}), ("-attention", dict(attention=False)),
                     ("-dynamic-noise", dict(dynamic_noise=False)),
                     ("-aux (lam=0)", dict(lam=0.0)),
                     ("-JS-downweight", dict(js_downweight=False)),
                     ("-conflict-feedback", dict(conflict=False)),
                     ("oracle-prototypes", dict(oracle_protos=True)),
                     ("chi-aux+dyn (no-att)", dict(attention=False))]:
        r = mean_runs(S5, run_kw=rk, keys=("ari", "acc", "aux_precision"))
        rows.append([name, f(r["ari"]), f(r["acc"]), f(r["aux_precision"])])
    table("2. Ablation tung co che (5 seed)", ["variant", "ARI", "ACC", "aux-prec"], rows)

    # 3. Attention context + selection mode
    rows = []
    for name, rk in [("att=paper(hard+proto)", {}),
                     ("att=proto-only", dict(attention_mode="proto")),
                     ("att=hard-only", dict(attention_mode="hard")),
                     ("att=none", dict(attention=False)),
                     ("sel=fused-margin", dict(select_mode="fused")),
                     ("sel=random", dict(select_mode="random")),
                     ("sel=oracle-boundary", dict(select_mode="oracle"))]:
        r = mean_runs(S5, run_kw=rk, keys=("ari", "H_prf"))
        rows.append([name, f(r["ari"]), f(r["H_prf"][0]), f(r["H_prf"][1]), f(r["H_prf"][2])])
    table("3. Attention context + cach chon H (5 seed)",
          ["variant", "ARI", "H-prec", "H-rec", "H-F1"], rows)

    # 4. delta sweep
    rows = []
    for delta in [0.01, 0.02, 0.04, 0.06, 0.10, 0.20]:
        r = mean_runs(S4, run_kw=dict(delta=delta), keys=("ari", "frac_B", "B_prf"))
        rows.append([delta, f(r["ari"]), f(r["frac_B"]), f(r["B_prf"][2])])
    table("4. Nguong margin delta (4 seed)", ["delta", "ARI", "|B|/n", "B-F1"], rows)

    # 5. Tp sweep
    rows = []
    for Tp in [0.02, 0.05, 0.10, 0.20, 0.40]:
        r = mean_runs(S4, run_kw=dict(Tp=Tp),
                      keys=("ari", "frac_S", "auc_js_unstable", "aux_precision"))
        rows.append([Tp, f(r["ari"]), f(r["frac_S"]), f(r["auc_js_unstable"]), f(r["aux_precision"])])
    table("5. Nhiet do gan mem Tp (4 seed)", ["Tp", "ARI", "|S|/n", "AUC-JS", "aux-prec"], rows)

    # 6. lambda_pos sweep
    rows = []
    for lam in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]:
        r = mean_runs(S4, run_kw=dict(lam=lam), keys=("ari", "acc", "loss"))
        rows.append([lam, f(r["ari"]), f(r["acc"]), f(r["loss"])])
    table("6. Trong so quan he phu lambda_pos (4 seed)", ["lambda", "ARI", "ACC", "loss"], rows)

    # 7. JS downweight: rho, delta_js, xi, s_mode
    rows = []
    for name, rk in [("rho=1 (tat)", dict(rho=1.0)), ("rho=0.75 (bai bao)", {}),
                     ("rho=0.5", dict(rho=0.5)), ("rho=0.25", dict(rho=0.25)),
                     ("rho=0", dict(rho=0.0)),
                     ("deltaJS=0.005", dict(delta_js=0.005)),
                     ("deltaJS=0.05", dict(delta_js=0.05)),
                     ("xi=0.5", dict(xi=0.5)), ("xi=0.9", dict(xi=0.9)),
                     ("S=label-disagree", dict(s_mode="label"))]:
        r = mean_runs(S4, run_kw=rk, keys=("ari", "frac_S", "aux_precision", "aux_mass"))
        rows.append([name, f(r["ari"]), f(r["frac_S"]), f(r["aux_precision"]), f(r["aux_mass"], 1)])
    table("7. Ha trong so JS: rho/deltaJS/xi (4 seed)",
          ["variant", "ARI", "|S|/n", "aux-prec", "aux-mass/n"], rows)

    # 8. Noise grouping
    rows = []
    for name, rk in [("dong deu sigma_s=0.05", dict(dynamic_noise=False)),
                     ("sigma_h/s=0.03/0.05 (bai bao)", {}),
                     ("0.01/0.05", dict(sigma_h=0.01)),
                     ("0.01/0.10", dict(sigma_h=0.01, sigma_s=0.10)),
                     ("0.05/0.10", dict(sigma_h=0.05, sigma_s=0.10)),
                     ("khong nhieu view2", dict(sigma_s=0.0, sigma_h=0.0))]:
        r = mean_runs(S4, run_kw=rk, keys=("ari", "frac_F", "auc_js_unstable"))
        rows.append([name, f(r["ari"]), f(r["frac_F"]), f(r["auc_js_unstable"])])
    table("8. Nhom nhieu dong sigma_h/sigma_s (4 seed)",
          ["variant", "ARI", "|F|/n", "AUC-JS"], rows)

    # 9. Hard/unstable fractions
    rows = []
    for hf in [0.0, 0.18, 0.36]:
        for uf in [0.0, 0.15, 0.30]:
            r = mean_runs(S4, gen_kw=dict(hard_frac=hf, unstable_frac=uf),
                          keys=("ari", "err_boundary", "err_unstable", "err_easy"))
            rows.append([hf, uf, f(r["ari"]), f(r["err_boundary"]),
                         f(r["err_unstable"]), f(r["err_easy"])])
    table("9. Ti le boundary x unstable (4 seed)",
          ["hard", "unst", "ARI", "err-bnd", "err-unst", "err-easy"], rows)

    # 10. Homophily x filtering
    rows = []
    for name, gk in [("homophily cao .10/.012", {}),
                     ("trung .06/.03", dict(p_in=0.06, p_out=0.03)),
                     ("khong homophily .03/.03", dict(p_in=0.03, p_out=0.03)),
                     ("heterophily .01/.06", dict(p_in=0.01, p_out=0.06))]:
        for ft in [0, 1, 2, 4]:
            g = {**HARD, **gk}
            bl = [baselines(generate(seed=s, **g), seed=s, filter_t=ft) for s in S4]
            r = mean_runs(S4, gk, run_kw=dict(filter_t=ft), keys=("ari",))
            rows.append([name, ft, f(np.mean([b["spherical_km"]["ari"] for b in bl])), f(r["ari"])])
    table("10. Homophily x so buoc loc Laplacian t (4 seed)",
          ["graph", "t", "sph-km ARI", "spha ARI"], rows)

    # 11. K / d / imbalance
    rows = []
    for name, gk in [("K=2", dict(K=2)), ("K=4 (mac dinh)", {}), ("K=6", dict(K=6)),
                     ("d=4", dict(d=4)), ("d=32", dict(d=32)),
                     ("imbalance=0.8", dict(imbalance=0.8)),
                     ("n=120", dict(n=120)), ("n=480", dict(n=480))]:
        r = mean_runs(S4, gen_kw=gk, keys=("ari", "acc", "frac_B"))
        rows.append([name, f(r["ari"]), f(r["acc"]), f(r["frac_B"])])
    table("11. K / d / mat can bang / n (4 seed)", ["variant", "ARI", "ACC", "|B|/n"], rows)

    # 12. Conflict threshold + warmup
    rows = []
    for name, rk in [("c=0.38", dict(c_conf=0.38)), ("c=0.55 (mac dinh)", {}),
                     ("c=0.70", dict(c_conf=0.70)), ("c=0.85", dict(c_conf=0.85)),
                     ("warmup=0", dict(warmup=0)), ("warmup=60", dict(warmup=60)),
                     ("epochs=40", dict(epochs=40)), ("epochs=200", dict(epochs=200))]:
        r = mean_runs(S4, run_kw=rk, keys=("ari", "frac_F"))
        rows.append([name, f(r["ari"]), f(r["frac_F"])])
    table("12. Nguong xung dot c + warmup + epochs (4 seed)",
          ["variant", "ARI", "|F|/n"], rows)

    # 13. Prototype EMA momentum
    rows = []
    for m in [0.0, 0.5, 0.9, 0.95, 0.99, 1.0]:
        r = mean_runs(S4, run_kw=dict(m_ema=m), keys=("ari", "frac_B"))
        rows.append([m, f(r["ari"]), f(r["frac_B"])])
    table("13. He so EMA prototype m (4 seed; m=1 dong bang)", ["m", "ARI", "|B|/n"], rows)

    # 14. Detection diagnostics: init vs final, across regimes
    rows = []
    for name, gk in [("de", dict(signal=2.2, noise=0.55, proto_corr=0.0)),
                     ("kho-vua", {}), ("kho", dict(signal=1.0, noise=0.9)),
                     ("proto-gan", dict(proto_corr=2.0))]:
        r = mean_runs(S5, gen_kw=gk,
                      keys=("auc_margin_boundary_init", "auc_margin_boundary",
                            "auc_js_unstable_init", "auc_js_unstable",
                            "B0_prf", "S0_prf", "S_prf", "auc_margin_err", "auc_js_err"))
        rows.append([name, f(r["auc_margin_boundary_init"]), f(r["auc_margin_boundary"]),
                     f(r["B0_prf"][2]), f(r["auc_js_unstable_init"]),
                     f(r["auc_js_unstable"]), f(r["S0_prf"][2]), f(r["S_prf"][2]),
                     f(r["auc_margin_err"]), f(r["auc_js_err"])])
    table("14. Chan doan hard node: dau vs cuoi huan luyen (5 seed)",
          ["regime", "AUC-bnd0", "AUC-bnd", "B0-F1", "AUC-JS0", "AUC-JS",
           "S0-F1", "S-F1", "AUC-bnd-err", "AUC-JS-err"], rows)

    # 15. Cost scaling (ops model of paper IV-G + measured epoch time)
    rows = []
    for n in [240, 480, 960]:
        d = generate(n=n, seed=0, **HARD)
        t = time.time(); run_spha(d, seed=0, epochs=10); dt = (time.time() - t) / 10
        K, dd, M = 4, 16, int(0.15 * n)
        ops = n * K * dd + M * (M + K) * dd + n * n * dd + n * n * K
        rows.append([n, f"{ops/1e6:.2f}M", f"{dt*1000:.1f} ms",
                     f"{(n*n*8)/1024:.0f} KiB"])
    table("15. Chi phi theo n (mo hinh O(NKd+M(M+K)d+N^2 d+N^2 K) bai bao IV-G)",
          ["n", "ops/epoch", "do thuc/epoch", "ma tran N x N"], rows)

    print(f"\nTong thoi gian benchmark: {time.time()-t0:.0f} giay")


if __name__ == "__main__":
    main()
