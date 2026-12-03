"""
Baseline OPF equivalente a opf_matpower_all.m, usando pandapower (sin MATLAB).

Uso:
    # una vez, desde tu codigo de entrenamiento:
    #   pp.to_pickle(env.powergrid, "net33.p")
    python opf_pandapower.py --data_dir traditional_control/case33 \
        --net_pickle net33.p --episodes 100 --workers 4

Revisar: orden de los sgen vs gen(2:end) de MATPOWER, gencost, convencion de signo de sgen (hay un assert).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandapower as pp
from scipy.io import loadmat
import pandas as pd

def _csv(path):
    return pd.read_csv(path, index_col=0).to_numpy(dtype=float)

def _mat(path, key):
    m = loadmat(path)[key]
    m = m.toarray() if hasattr(m, "toarray") else m
    return np.asarray(m, dtype=float)

def load_data(folder, case, pv_scale, load_scale):
    return dict(
        load_p=_csv(f"{folder}/load_active.csv") * load_scale,
        load_q=_csv(f"{folder}/load_reactive.csv") * load_scale,
        pv=_csv(f"{folder}/pv_active.csv") * pv_scale,
        inc=_mat(f"{folder}/load_incidence_matrix_{case}.mat", "load_incidence_matrix"),
    )


def prepare_net(net, v_min, v_max):
    net.bus["min_vm_pu"] = v_min
    net.bus["max_vm_pu"] = v_max
    net.ext_grid["min_p_mw"], net.ext_grid["max_p_mw"] = -1e3, 1e3
    net.ext_grid["min_q_mvar"], net.ext_grid["max_q_mvar"] = -1e3, 1e3
    net.sgen["controllable"] = True
    net.poly_cost = net.poly_cost.iloc[0:0]
    # minimizar P del slack == minimizar perdidas (P de PV y carga fijos)
    pp.create_poly_cost(net, 0, "ext_grid", cp1_eur_per_mw=1.0)
    for i in net.sgen.index:
        pp.create_poly_cost(net, i, "sgen", cp1_eur_per_mw=0.0)
    return net


def solve_step(net, pv_p, lp_bus, lq_bus, s_rated):
    b = net.load.bus.values
    net.load["p_mw"] = lp_bus[b]
    net.load["q_mvar"] = lq_bus[b]
    q_lim = np.sqrt(np.maximum(s_rated ** 2 - pv_p ** 2, 0.0))
    EPS = 5e-4  # MW (0.5 kW)
    net.sgen["scaling"] = 1.0
    net.sgen["p_mw"] = pv_p
    net.sgen["min_p_mw"] = np.maximum(pv_p - EPS, 0.0)
    net.sgen["max_p_mw"] = pv_p + EPS
    net.sgen["min_q_mvar"] = -q_lim
    net.sgen["max_q_mvar"] = q_lim
    pp.runopp(net)
    assert np.allclose(net.res_sgen.p_mw.values, pv_p, atol=2e-3), "signo/limites de sgen"
    return (net.res_bus.vm_pu.values.copy(),
            net.res_sgen.q_mvar.values.copy(),
            net.res_line.pl_mw.values.copy())


def run_episode(job):
    net, d, start, test_len, s_rated, noise, seed = job
    rng = np.random.default_rng(seed)
    sl = slice(start, start + test_len + 1)
    pv, lp, lq = d["pv"][sl], d["load_p"][sl], d["load_q"][sl]
    out_v, out_q, out_l = [], [], []
    for t in range(pv.shape[0]):
        pv_t, lp_t, lq_t = pv[t], lp[t], lq[t]
        if noise:
            pv_t = pv_t + rng.normal(0, 0.01 * d["pv"].std(0, ddof=1))
            lp_t = lp_t + rng.normal(0, 0.01 * d["load_p"].std(0, ddof=1))
            lq_t = lq_t + rng.normal(0, 0.01 * d["load_q"].std(0, ddof=1))
        pv_t = np.maximum(pv_t, 0.0)
        lp_t = np.maximum(lp_t, 0.0)
        try:
            v, q, l = solve_step(net, pv_t, d["inc"] @ lp_t, d["inc"] @ lq_t, s_rated)
        except Exception as e:
            print(f"fallo t={t}, start={start}, pv_t={pv_t.round(4)}, carga_total={lp_t.sum():.3f} -> {type(e).__name__}")
            v = np.full(len(net.bus), np.nan)
            q = np.full(len(net.sgen), np.nan)
            l = np.full(len(net.line), np.nan)
        out_v.append(v);
        out_q.append(q);
        out_l.append(l)
    return np.array(out_v), np.array(out_q), np.array(out_l)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="C:/PDN_runs/MAPDN/baselines/case3_3min_final")
    ap.add_argument("--net_pickle", default="C:/PDN_runs/MAPDN/baselines/case3_3min_final/model.p")
    ap.add_argument("--case", default="case33")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--test_len", type=int, default=2 * 20 * 12 - 1)  # 480 pasos
    ap.add_argument("--days", default=[775, 866, 957, 1048, 880], type=int, nargs="+", help="dias (indice desde 0) a evaluar; 1 dia = 480 pasos")
    ap.add_argument("--pv_scale", type=float, default=1.0)
    ap.add_argument("--load_scale", type=float, default=1.0)
    ap.add_argument("--oversize", type=float, default=1.2)
    ap.add_argument("--v_min", type=float, default=0.95)
    ap.add_argument("--v_max", type=float, default=1.05)
    ap.add_argument("--no_noise", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="opf_pandapower_result.npz")
    a = ap.parse_args()

    d = load_data(a.data_dir, a.case, a.pv_scale, a.load_scale)
    net = prepare_net(pp.from_pickle(a.net_pickle), a.v_min, a.v_max)
    # inc = d["inc"]
    # print(inc.shape, inc.sum(0)[:5], inc.sum(1)[:5])
    # print(d["load_p"].shape, d["inc"].shape, len(net.load), len(net.bus))
    # print(d["pv"].shape, d["load_p"].shape, d["load_q"].shape)
    # print(len(net.sgen), len(net.load))
    s_rated = d["pv"].max(0) * a.oversize

    if a.days:
        starts = np.array(a.days) * 480
    else:
        rng = np.random.default_rng(a.seed)
        n = d["pv"].shape[0]
        starts = rng.permutation(n - a.test_len - 1)[:a.episodes]
    jobs = [(net, d, int(s), a.test_len, s_rated, not a.no_noise, a.seed + i)
            for i, s in enumerate(starts)]

    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(run_episode, jobs))
    else:
        res = [run_episode(j) for j in jobs]

    v = np.stack([r[0] for r in res])   # (ep, T, n_bus)
    q = np.stack([r[1] for r in res])   # (ep, T, n_pv)
    loss = np.stack([r[2] for r in res])
    np.savez(a.out, v=v, q=q, line_loss=loss, starts=starts)

    ok = ~np.isnan(v).any(-1)
    in_rng = ((v >= a.v_min) & (v <= a.v_max)).all(-1)
    out_frac = ((v < a.v_min) | (v > a.v_max)).mean(-1)
    print(f"pasos resueltos: {ok.mean():.3f}")
    print(f"pasos con todas las V en rango: {np.nanmean(np.where(ok, in_rng, np.nan)):.3f}")
    print(f"fraccion de buses fuera de rango: {np.nanmean(np.where(ok, out_frac, np.nan)):.4f}")
    print(f"perdida media de linea [MW]: {np.nanmean(loss.sum(-1)):.5f}")


if __name__ == "__main__":
    main()
