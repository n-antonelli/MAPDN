"""
Droop control y "sin control" (power flow), equivalentes a pf_droop_matpower_all.m,
con pandapower (sin MATLAB).

Uso:
    python droop_pandapower.py --data_dir <carpeta con los csv y el .mat de incidencia> \
        --net_pickle net33.p --days 775 866 957 1048 880 --workers 6 --chunks 6

- Cada paso es independiente (q parte de 0 en cada paso, como en el .m), asi que cada dia
  se parte en trozos y se reparte entre procesos sin cambiar el resultado.
- El ruido depende solo de (seed, fila del dato). Cualquier script que use la misma
  funcion `noisy` ve exactamente los mismos escenarios (util para comparar con el OPF).
- Revisar igual que en el OPF: orden de los sgen vs columnas de PV, y signo de sgen
  (q > 0 = inyecta; el OPF ya verifica el signo de P con un assert).
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pandapower as pp
from scipy.io import loadmat


def _csv(path):
    return pd.read_csv(path, index_col=0).to_numpy(dtype=float)


def load_data(folder, case, pv_scale, load_scale):
    inc = loadmat(f"{folder}/load_incidence_matrix_{case}.mat")["load_incidence_matrix"]
    inc = inc.toarray() if hasattr(inc, "toarray") else np.asarray(inc, dtype=float)
    return dict(
        load_p=_csv(f"{folder}/load_active.csv") * load_scale,
        load_q=_csv(f"{folder}/load_reactive.csv") * load_scale,
        pv=_csv(f"{folder}/pv_active.csv") * pv_scale,
        inc=inc,
    )


def noisy(row, seed, pv, lp, lq, stds):
    """std = 0.01 * std temporal de cada columna (como el .m), determinista por fila."""
    r = np.random.default_rng([seed, int(row)])
    return (np.maximum(pv + r.normal(0, 0.01 * stds[0]), 0.0),
            np.maximum(lp + r.normal(0, 0.01 * stds[1]), 0.0),
            lq + r.normal(0, 0.01 * stds[2]))


def droop_q(p, s_rated, v, q_max_manual, v_ref=1.0, v_sat=0.05):
    """Mismo comportamiento que droop_control.m: sin zona muerta, recta entre 0.95 y 1.05,
    saturada en +-q_max."""
    q_max = np.minimum(np.sqrt(np.maximum(s_rated ** 2 - p ** 2, 0.0)), q_max_manual)
    return np.clip(q_max * (v_ref - v) / v_sat, -q_max, q_max)


def run_step(net, pv, lp_bus, lq_bus, s_rated, q_man, p):
    b = net.load.bus.values
    net.load["p_mw"] = lp_bus[b]
    net.load["q_mvar"] = lq_bus[b]
    net.sgen["scaling"] = 1.0
    net.sgen["p_mw"] = pv

    # --- sin control: q = 0 ---
    net.sgen["q_mvar"] = 0.0
    pp.runpp(net)
    v = net.res_bus.vm_pu.values.copy()
    v_pf, loss_pf = v.copy(), net.res_line.pl_mw.values.copy()

    # --- droop: q_last = (1-gain) q_last + gain q_new, hasta que V de los PV deje de cambiar ---
    pv_bus = net.sgen.bus.values
    q_last = np.zeros(len(pv))
    v_last = np.full(len(pv), 100.0)
    it = 0
    for it in range(1, p["max_ite"] + 1):
        v_pv = v[pv_bus]
        if np.linalg.norm(v_last - v_pv) < p["tol"]:
            break
        v_last = v_pv
        q_last = (1 - p["gain"]) * q_last + p["gain"] * droop_q(pv, s_rated, v_pv, q_man)
        net.sgen["q_mvar"] = q_last
        pp.runpp(net, init="results")
        v = net.res_bus.vm_pu.values.copy()
    return (v_pf, loss_pf, v, net.res_sgen.q_mvar.values.copy(),
            net.res_line.pl_mw.values.copy(), it)


def run_chunk(job):
    net, rows, pv, lp, lq, stds, inc, s_rated, q_man, p = job
    nb, npv, nl = len(net.bus), len(net.sgen), len(net.line)
    res = dict(v_pf=[], loss_pf=[], v=[], q=[], loss=[], it=[])
    for k, row in enumerate(rows):
        if p["noise"]:
            pv_t, lp_t, lq_t = noisy(row, p["seed"], pv[k], lp[k], lq[k], stds)
        else:
            pv_t, lp_t, lq_t = pv[k], lp[k], lq[k]
        try:
            vals = run_step(net, pv_t, inc @ lp_t, inc @ lq_t, s_rated, q_man, p)
        except Exception as e:
            print(f"fallo fila={row}: {type(e).__name__}")
            vals = (np.full(nb, np.nan), np.full(nl, np.nan), np.full(nb, np.nan),
                    np.full(npv, np.nan), np.full(nl, np.nan), np.nan)
        for key, val in zip(res, vals):
            res[key].append(val)
    return {k: np.array(v) for k, v in res.items()}


def report(name, v, loss, a):
    ok = ~np.isnan(v).any(-1)
    in_rng = ((v >= a.v_min) & (v <= a.v_max)).all(-1)
    out_frac = ((v < a.v_min) | (v > a.v_max)).mean(-1)
    print(f"[{name}] pasos resueltos {ok.mean():.3f} | "
          f"todas V en rango {np.nanmean(np.where(ok, in_rng, np.nan)):.3f} | "
          f"buses fuera de rango {np.nanmean(np.where(ok, out_frac, np.nan)):.4f} | "
          f"perdida media [MW] {np.nanmean(loss):.5f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="C:/PDN_runs/MAPDN/baselines/case3_3min_final")
    ap.add_argument("--net_pickle", default="C:/PDN_runs/MAPDN/baselines/case3_3min_final/model.p")
    ap.add_argument("--case", default="case33")
    ap.add_argument("--days", type=int, nargs="+", default=[775, 866, 957, 1048, 880])
    ap.add_argument("--steps", type=int, default=480)            # pasos por dia evaluado
    ap.add_argument("--steps_per_day", type=int, default=480)    # filas por dia en los datos
    ap.add_argument("--pv_scale", type=float, default=1.0)
    ap.add_argument("--load_scale", type=float, default=1.0)
    ap.add_argument("--oversize", type=float, default=1.2)
    ap.add_argument("--reactive_ratio", type=float, default=1.0)
    ap.add_argument("--gain", type=float, default=0.1)
    ap.add_argument("--max_ite", type=int, default=100)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--v_min", type=float, default=0.95)
    ap.add_argument("--v_max", type=float, default=1.05)
    ap.add_argument("--no_noise", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--chunks", type=int, default=6)             # trozos por dia
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="droop_pandapower_result.npz")
    a = ap.parse_args()

    d = load_data(a.data_dir, a.case, a.pv_scale, a.load_scale)
    net = pp.from_pickle(a.net_pickle)
    n = d["pv"].shape[0]
    assert max(a.days) * a.steps_per_day + a.steps <= n, "dia fuera de rango"

    stds = (d["pv"].std(0, ddof=1), d["load_p"].std(0, ddof=1), d["load_q"].std(0, ddof=1))
    s_rated = d["pv"].max(0) * a.oversize
    q_man = a.reactive_ratio * s_rated
    params = dict(noise=not a.no_noise, seed=a.seed, gain=a.gain, max_ite=a.max_ite, tol=a.tol)

    chunk = int(np.ceil(a.steps / a.chunks))
    jobs = []
    for day in a.days:
        s0 = day * a.steps_per_day
        for off in range(0, a.steps, chunk):
            rows = np.arange(s0 + off, s0 + min(off + chunk, a.steps))
            # se mandan solo los trozos de datos, no el dataset completo
            jobs.append((net, rows, d["pv"][rows], d["load_p"][rows], d["load_q"][rows],
                         stds, d["inc"], s_rated, q_man, params))

    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(run_chunk, jobs))
    else:
        res = [run_chunk(j) for j in jobs]

    per_day = len(jobs) // len(a.days)
    out = {}
    for key in res[0]:
        out[key] = np.stack([
            np.concatenate([res[di * per_day + c][key] for c in range(per_day)])
            for di in range(len(a.days))])      # (dias, pasos, ...)
    np.savez(a.out, days=np.array(a.days), **out)

    report("sin control", out["v_pf"], out["loss_pf"].sum(-1), a)
    report("droop", out["v"], out["loss"].sum(-1), a)
    print(f"iteraciones medias del droop: {np.nanmean(out['it']):.1f} "
          f"(max {np.nanmax(out['it']):.0f}, tope {a.max_ite})")


if __name__ == "__main__":
    main()
