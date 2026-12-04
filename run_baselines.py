"""
Baselines unificados (Sin control / PF, Droop y OPF) con pandapower,
usando exactamente las mismas métricas que el entorno RL (VoltageBarrier).

Uso:
    python run_baselines.py --methods pf droop opf \
        --days 775 866 957 1048 880 --workers 6 --chunks 6
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pandapower as pp
from scipy.io import loadmat

# Asegura que Python encuentre el paquete `environments` si ejecutas desde /baselines
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from environments.var_voltage_control.voltage_barrier.voltage_barrier_backend import VoltageBarrier


# =====================================================================
# 1. Carga de datos y ruido determinista
# =====================================================================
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
    """std = 0.01 * std temporal de cada columna, determinista por (seed, fila)."""
    r = np.random.default_rng([seed, int(row)])
    return (
        np.maximum(pv + r.normal(0, 0.01 * stds[0]), 0.0),
        np.maximum(lp + r.normal(0, 0.01 * stds[1]), 0.0),
        lq + r.normal(0, 0.01 * stds[2]),
    )


def _apply_inputs(net, pv, lp_bus, lq_bus):
    b = net.load.bus.values
    net.load["p_mw"] = lp_bus[b]
    net.load["q_mvar"] = lq_bus[b]
    net.sgen["scaling"] = 1.0
    net.sgen["p_mw"] = pv
    net.sgen["q_mvar"] = 0.0


# =====================================================================
# 2. Métodos baseline (todos devuelven: v, line_loss, q)
# =====================================================================
def step_pf(net, pv, lp_bus, lq_bus, **kw):
    """Sin control: q = 0."""
    _apply_inputs(net, pv, lp_bus, lq_bus)
    pp.runpp(net)
    return (
        net.res_bus.vm_pu.values.copy(),
        net.res_line.pl_mw.values.copy(),
        np.zeros(len(pv), dtype=float),
    )


def droop_q(p, s_rated, v, q_max_manual, v_ref=1.0, v_sat=0.05):
    q_max = np.minimum(np.sqrt(np.maximum(s_rated ** 2 - p ** 2, 0.0)), q_max_manual)
    return np.clip(q_max * (v_ref - v) / v_sat, -q_max, q_max)


def step_droop(net, pv, lp_bus, lq_bus, s_rated, q_man, p):
    """Control droop iterativo."""
    _apply_inputs(net, pv, lp_bus, lq_bus)
    pp.runpp(net)
    v = net.res_bus.vm_pu.values.copy()

    pv_bus = net.sgen.bus.values
    q_last = np.zeros(len(pv))
    v_last = np.full(len(pv), 100.0)
    for _ in range(1, p["max_ite"] + 1):
        v_pv = v[pv_bus]
        if np.linalg.norm(v_last - v_pv) < p["tol"]:
            break
        v_last = v_pv
        q_last = (1 - p["gain"]) * q_last + p["gain"] * droop_q(pv, s_rated, v_pv, q_man)
        net.sgen["q_mvar"] = q_last
        pp.runpp(net, init="results")
        v = net.res_bus.vm_pu.values.copy()

    return (
        v,
        net.res_line.pl_mw.values.copy(),
        net.res_sgen.q_mvar.values.copy(),
    )


def step_opf(net, pv, lp_bus, lq_bus, s_rated, q_man, p):
    """
    OPF estándar con pandapower (minimiza pérdidas activas respetando [v_min, v_max]).
    Si tu script de OPF usa otra formulación o solver, reemplaza el cuerpo de esta función.
    """
    _apply_inputs(net, pv, lp_bus, lq_bus)
    q_max = np.minimum(np.sqrt(np.maximum(s_rated ** 2 - pv ** 2, 0.0)), q_man)

    net.bus["min_vm_pu"] = p["v_min"]
    net.bus["max_vm_pu"] = p["v_max"]
    net.sgen["controllable"] = True
    net.sgen["min_p_mw"] = pv
    net.sgen["max_p_mw"] = pv
    net.sgen["min_q_mvar"] = -q_max
    net.sgen["max_q_mvar"] = q_max

    if len(net.poly_cost) == 0:
        for idx in net.ext_grid.index:
            pp.create_poly_cost(net, idx, "ext_grid", cp1_eur_per_mw=1.0)

    pp.runopp(net, verbose=False)
    return (
        net.res_bus.vm_pu.values.copy(),
        net.res_line.pl_mw.values.copy(),
        net.res_sgen.q_mvar.values.copy(),
    )


METHODS = {
    "pf": step_pf,
    "droop": step_droop,
    "opf": step_opf,
}


# =====================================================================
# 3. Ejecución por chunks
# =====================================================================
def run_chunk(job):
    net, rows, pv, lp, lq, stds, inc, s_rated, q_man, p = job
    nb, npv, nl = len(net.bus), len(net.sgen), len(net.line)
    res = {m: dict(v=[], loss=[], q=[]) for m in p["methods"]}

    for k, row in enumerate(rows):
        if p["noise"]:
            pv_t, lp_t, lq_t = noisy(row, p["seed"], pv[k], lp[k], lq[k], stds)
        else:
            pv_t, lp_t, lq_t = pv[k], lp[k], lq[k]

        lp_bus, lq_bus = inc @ lp_t, inc @ lq_t

        for m in p["methods"]:
            try:
                v, loss, q = METHODS[m](
                    net, pv_t, lp_bus, lq_bus, s_rated=s_rated, q_man=q_man, p=p
                )
            except Exception as e:
                print(f"[{m}] fallo fila={row}: {type(e).__name__}")
                v = np.full(nb, np.nan)
                loss = np.full(nl, np.nan)
                q = np.full(npv, np.nan)
            res[m]["v"].append(v)
            res[m]["loss"].append(loss)
            res[m]["q"].append(q)

    return {m: {k: np.array(val) for k, val in d.items()} for m, d in res.items()}


# =====================================================================
# 4. Métricas comparables con el entorno RL
# =====================================================================
def compute_baseline_metrics(v, line_loss, q, v_min=0.95, v_max=1.05, barrier_type="bowl"):
    barrier = VoltageBarrier(barrier_type)
    ok = ~np.isnan(v).any(axis=-1)

    in_rng = ((v >= v_min) & (v <= v_max)).all(axis=-1)
    out_frac = ((v < v_min) | (v > v_max)).mean(axis=-1)

    total_line_loss = np.sum(line_loss, axis=-1)
    total_q_loss = np.sum(np.abs(q), axis=-1)  # esfuerzo reactivo total (sin cancelación)
    v_loss_ok = np.array([np.sum(barrier.step(v_t)) for v_t in v[ok]])

    return {
        "converged_ratio": float(ok.mean()),
        "totally_controllable_ratio": float(in_rng[ok].mean()),
        "percentage_of_v_out_of_control": float(out_frac[ok].mean()),
        "total_line_loss": float(total_line_loss[ok].mean()),
        "total_q_loss": float(total_q_loss[ok].mean()),
        "total_v_loss": float(v_loss_ok.mean()),
    }


def report_and_save(results_dict, save_path=None):
    header = (
        f"{'Baseline':<12} | {'Conv':>6} | {'Ctrl%':>6} | {'OutV%':>7} | "
        f"{'LineLoss':>9} | {'QLoss':>9} | {'VLoss':>9}"
    )
    print("\n" + header)
    print("-" * len(header))
    for name, m in results_dict.items():
        print(
            f"{name:<12} | {m['converged_ratio']:>6.3f} | "
            f"{m['totally_controllable_ratio']:>6.3f} | "
            f"{m['percentage_of_v_out_of_control']:>7.4f} | "
            f"{m['total_line_loss']:>9.5f} | "
            f"{m['total_q_loss']:>9.5f} | "
            f"{m['total_v_loss']:>9.5f}"
        )
    if save_path:
        with open(save_path, "w") as f:
            json.dump(results_dict, f, indent=2)
        print(f"\nResumen guardado en: {save_path}")


# =====================================================================
# 5. Main
# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["pf", "droop", "opf"], choices=list(METHODS.keys()))
    ap.add_argument("--data_dir", default="C:/PDN_runs/MAPDN/baselines/case3_3min_final")
    ap.add_argument("--net_pickle", default="C:/PDN_runs/MAPDN/baselines/case3_3min_final/model.p")
    ap.add_argument("--case", default="case33")
    ap.add_argument("--days", type=int, nargs="+", default=[775, 866, 957, 1048, 880])
    ap.add_argument("--steps", type=int, default=480)
    ap.add_argument("--steps_per_day", type=int, default=480)
    ap.add_argument("--pv_scale", type=float, default=1.0)
    ap.add_argument("--load_scale", type=float, default=1.0)
    ap.add_argument("--oversize", type=float, default=1.2)
    ap.add_argument("--reactive_ratio", type=float, default=1.0)
    ap.add_argument("--gain", type=float, default=0.1)
    ap.add_argument("--max_ite", type=int, default=100)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--v_min", type=float, default=0.95)
    ap.add_argument("--v_max", type=float, default=1.05)
    ap.add_argument("--barrier_type", default="bowl")
    ap.add_argument("--no_noise", dest="noise", action="store_false")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--chunks", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_npz", default="baselines_result.npz")
    ap.add_argument("--out_json", default="baselines_summary.json")
    a = ap.parse_args()

    d = load_data(a.data_dir, a.case, a.pv_scale, a.load_scale)
    net = pp.from_pickle(a.net_pickle)
    n = d["pv"].shape[0]
    assert max(a.days) * a.steps_per_day + a.steps <= n, "dia fuera de rango"

    stds = (d["pv"].std(0, ddof=1), d["load_p"].std(0, ddof=1), d["load_q"].std(0, ddof=1))
    s_rated = d["pv"].max(0) * a.oversize
    q_man = a.reactive_ratio * s_rated
    params = dict(
        methods=a.methods, noise=a.noise, seed=a.seed,
        gain=a.gain, max_ite=a.max_ite, tol=a.tol,
        v_min=a.v_min, v_max=a.v_max,
    )

    chunk = int(np.ceil(a.steps / a.chunks))
    jobs = []
    for day in a.days:
        s0 = day * a.steps_per_day
        for off in range(0, a.steps, chunk):
            rows = np.arange(s0 + off, s0 + min(off + chunk, a.steps))
            jobs.append((
                net, rows, d["pv"][rows], d["load_p"][rows], d["load_q"][rows],
                stds, d["inc"], s_rated, q_man, params,
            ))

    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(run_chunk, jobs))
    else:
        res = [run_chunk(j) for j in jobs]

    per_day = len(jobs) // len(a.days)
    npz_payload = {"days": np.array(a.days)}
    summary = {}

    for m in a.methods:
        out_m = {}
        for key in ("v", "loss", "q"):
            out_m[key] = np.stack([
                np.concatenate([res[di * per_day + c][m][key] for c in range(per_day)])
                for di in range(len(a.days))
            ])
            npz_payload[f"{m}_{key}"] = out_m[key]

        summary[m] = compute_baseline_metrics(
            out_m["v"], out_m["loss"], out_m["q"],
            v_min=a.v_min, v_max=a.v_max, barrier_type=a.barrier_type,
        )

    np.savez(a.out_npz, **npz_payload)
    report_and_save(summary, save_path=a.out_json)


if __name__ == "__main__":
    main()