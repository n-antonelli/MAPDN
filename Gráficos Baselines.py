import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Asegura que Python encuentre `environments` si ejecutas desde /baselines
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from environments.var_voltage_control.voltage_barrier.voltage_barrier_backend import VoltageBarrier

V_MIN, V_MAX = 0.95, 1.05
BARRIER_TYPE = "bowl"
SAVE_FIGS = False  # Cambia a True si quieres guardar los PNG

TITULOS = {
    "pf": "Sin control pandapower",
    "droop": "Droop pandapower",
    "opf": "OPF pandapower",
}

data = np.load("baselines_result.npz")
dias = data["days"]
barrier = VoltageBarrier(BARRIER_TYPE)


def plot_escenario(v, q, line_loss, titulo, prefijo):
    for i, dia in enumerate(dias):
        # Figura 1: tensiones por bus y pérdidas por línea
        fig, ax = plt.subplots(2, 1, figsize=(12, 6))
        fig.suptitle(titulo)

        ax[0].plot(v[i])  # (T, n_bus)
        ax[0].axhline(V_MAX, color="r", ls="--", lw=1)
        ax[0].axhline(V_MIN, color="r", ls="--", lw=1)
        ax[0].set_title(f"bus_voltage - día {dia}")
        ax[0].set_xticks([])
        ax[0].grid(alpha=0.3)

        ax[1].plot(line_loss[i])  # (T, n_line)
        ax[1].set_title(f"line_loss - día {dia}")
        ax[1].set_xticks([])
        ax[1].grid(alpha=0.3)
        fig.tight_layout()
        if SAVE_FIGS:
            fig.savefig(f"{prefijo}_voltage_lineloss_dia{dia}.png", dpi=100)

        # Figura 2: métricas totales idénticas al entorno RL
        total_v_loss = np.array([
            np.sum(barrier.step(v_t)) if not np.isnan(v_t).any() else np.nan
            for v_t in v[i]
        ])
        total_q_loss = np.sum(np.abs(q[i]), axis=1)
        total_line_loss = np.sum(line_loss[i], axis=1)

        fig2, ax2 = plt.subplots(figsize=(12, 6))
        fig2.suptitle(titulo)
        ax2.plot(total_v_loss, color="blue", label="total_v_loss")
        ax2.plot(total_q_loss, color="orange", label="total_q_loss")
        ax2.plot(total_line_loss, color="red", label="total_line_loss")
        ax2.set_title(f"losses totales - día {dia}")
        ax2.legend()
        ax2.grid(alpha=0.3)
        fig2.tight_layout()
        if SAVE_FIGS:
            fig2.savefig(f"{prefijo}_losses_dia{dia}.png", dpi=100)


# Recorre automáticamente solo los métodos guardados en el .npz
for m, titulo in TITULOS.items():
    if f"{m}_v" in data:
        plot_escenario(data[f"{m}_v"], data[f"{m}_q"], data[f"{m}_loss"], titulo, m)

plt.show()