import numpy as np
import json
# Ajusta el import según la ruta de tu repo MAPDN
from environments.var_voltage_control.voltage_barrier.voltage_barrier_backend import VoltageBarrier


def compute_baseline_metrics(v, line_loss, q=None, v_min=0.95, v_max=1.05, barrier_type="bowl"):
    """
    v:         ndarray (..., n_buses) en p.u.
    line_loss: ndarray (..., n_lines) en MW (res_line['pl_mw'])
    q:         ndarray (..., n_sgen)  en Mvar (res_sgen['q_mvar']) o None si es sin control
    """
    barrier = VoltageBarrier(barrier_type)

    # Máscara de pasos convergidos
    ok = ~np.isnan(v).any(axis=-1)

    # 1. Métricas de control de tensión (idénticas al entorno RL)
    in_rng = ((v >= v_min) & (v <= v_max)).all(axis=-1)
    out_frac = ((v < v_min) | (v > v_max)).mean(axis=-1)

    # 2. Losses totales por paso (idénticos a tu _calc_reward / info)
    total_line_loss = np.sum(line_loss, axis=-1)
    total_q_loss = np.sum(q, axis=-1) if q is not None else np.zeros_like(total_line_loss)
    total_q_abs = np.sum(np.abs(q), axis=-1) if q is not None else np.zeros_like(total_line_loss)

    # Aplicamos la misma voltage_barrier.step(v) paso a paso
    v_flat = v[ok]
    v_loss_ok = np.array([np.sum(barrier.step(v_t)) for v_t in v_flat])

    return {
        "converged_ratio": float(ok.mean()),
        "totally_controllable_ratio": float(in_rng[ok].mean()),
        "percentage_of_v_out_of_control": float(out_frac[ok].mean()),
        "total_line_loss": float(total_line_loss[ok].mean()),
        "total_q_loss": float(total_q_loss[ok].mean()),
        "total_q_abs": float(total_q_abs[ok].mean()),  # útil si quieres ver esfuerzo reactivo neto
        "total_v_loss": float(v_loss_ok.mean()),
    }


def report_and_save(results_dict, save_path=None):
    """Imprime todos los baselines con el mismo formato y opcionalmente guarda un JSON."""
    header = (f"{'Baseline':<15} | {'Conv':>6} | {'Ctrl%':>6} | {'OutV%':>7} | "
              f"{'LineLoss':>9} | {'QLoss':>9} | {'VLoss':>9}")
    print("\n" + header)
    print("-" * len(header))
    for name, m in results_dict.items():
        print(f"{name:<15} | {m['converged_ratio']:>6.3f} | "
              f"{m['totally_controllable_ratio']:>6.3f} | "
              f"{m['percentage_of_v_out_of_control']:>7.4f} | "
              f"{m['total_line_loss']:>9.5f} | "
              f"{m['total_q_loss']:>9.5f} | "
              f"{m['total_v_loss']:>9.5f}")
    if save_path:
        with open(save_path, "w") as f:
            json.dump(results_dict, f, indent=2)