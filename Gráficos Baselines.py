import numpy as np
import matplotlib.pyplot as plt

V_MIN, V_MAX = 0.95, 1.05
#### opf ####
data = np.load("opf_pandapower_result.npz") #droop_pandapower_result.npz / opf_pandapower_result.npz
v, q, line_loss, starts = data["v"], data["q"], data["line_loss"], data["starts"]
dias = starts // 480
T = v.shape[1]
titulo = "OPF pandapower"

for i, dia in enumerate(dias):
    # Figura 1: tensiones y perdidas por linea
    fig, ax = plt.subplots(2, 1, figsize=(12, 6))
    fig.suptitle(titulo)

    ax[0].plot(v[i])                       # (T, n_bus): una curva por bus
    ax[0].axhline(V_MAX, color="r", ls="--", lw=1)
    ax[0].axhline(V_MIN, color="r", ls="--", lw=1)
    ax[0].set_title(f"bus_voltage-día {dia}")
    ax[0].set_xticks([]); ax[0].grid(alpha=0.3)

    ax[1].plot(line_loss[i])               # (T, n_line)
    ax[1].set_title(f"line_loss-día {dia}")
    ax[1].set_xticks([]); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    # fig.savefig(f"opf_voltage_lineloss_dia{dia}.png", dpi=100)

    # Figura 2: v_loss, q_loss y avg_line_loss
    viol = np.clip(v[i] - V_MAX, 0, None) + np.clip(V_MIN - v[i], 0, None)
    v_loss = viol.mean(axis=1)                      # (T,)
    q_loss = (q[i] ** 2).mean(axis=1)               # ver nota
    avg_line_loss = line_loss[i].mean(axis=1)

    fig2, ax2 = plt.subplots(figsize=(12, 6))
    fig2.suptitle(titulo)
    ax2.plot(v_loss, color="blue", label="v_loss")
    ax2.plot(q_loss, color="orange", label="q_loss")
    ax2.plot(avg_line_loss, color="red", label="avg_line_loss")
    ax2.set_title(f"v_loss-día {dia}")
    ax2.legend(); ax2.grid(alpha=0.3)
    fig2.tight_layout()
    # fig2.savefig(f"opf_vloss_dia{dia}.png", dpi=100)

plt.show()

#### droop ####

data = np.load("droop_pandapower_result.npz")
dias = data["days"]

def plot_escenario(v, q, line_loss, titulo, prefijo):
    for i, dia in enumerate(dias):
        # Figura 1: tensiones y perdidas por linea
        fig, ax = plt.subplots(2, 1, figsize=(12, 6))
        fig.suptitle(titulo)
        ax[0].plot(v[i])
        ax[0].axhline(V_MAX, color="r", ls="--", lw=1)
        ax[0].axhline(V_MIN, color="r", ls="--", lw=1)
        ax[0].set_title(f"bus_voltage-día {dia}")
        ax[0].set_xticks([]); ax[0].grid(alpha=0.3)
        ax[1].plot(line_loss[i])
        ax[1].set_title(f"line_loss-día {dia}")
        ax[1].set_xticks([]); ax[1].grid(alpha=0.3)
        fig.tight_layout()
        # fig.savefig(f"{prefijo}_voltage_lineloss_dia{dia}.png", dpi=100)

        # Figura 2: v_loss, q_loss, avg_line_loss
        viol = np.clip(v[i] - V_MAX, 0, None) + np.clip(V_MIN - v[i], 0, None)
        fig2, ax2 = plt.subplots(figsize=(12, 6))
        fig2.suptitle(titulo)
        ax2.plot(viol.mean(axis=1), color="blue", label="v_loss")
        ax2.plot((q[i] ** 2).mean(axis=1), color="orange", label="q_loss")
        ax2.plot(line_loss[i].mean(axis=1), color="red", label="avg_line_loss")
        ax2.set_title(f"v_loss-día {dia}")
        ax2.legend(); ax2.grid(alpha=0.3)
        fig2.tight_layout()
        # fig2.savefig(f"{prefijo}_vloss_dia{dia}.png", dpi=100)

# Droop
plot_escenario(data["v"], data["q"], data["loss"], "Droop pandapower", "droop")

# Sin control (q = 0)
plot_escenario(data["v_pf"], np.zeros_like(data["q"]), data["loss_pf"],
               "Sin control pandapower", "sincontrol")

plt.show()