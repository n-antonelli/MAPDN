import glob
import os
import sys
import pickle
import re
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from environments.var_voltage_control.voltage_barrier.voltage_barrier_backend import VoltageBarrier

V_MIN, V_MAX = 0.95, 1.05
BARRIER_TYPE = "bowl"
SKIP = 2  # Pasos iniciales a omitir (0 para usar los 480 completos)

# Etiquetas opcionales según el orden de data["days"]

ESTILOS = {
    "pf":    {"label": "Sin control", "color": "#7f7f7f", "ls": ":",  "alpha": 0.08},
    "droop": {"label": "Droop",       "color": "#ff7f0e", "ls": "--", "alpha": 0.15},
    "opf":   {"label": "OPF",         "color": "#2ca02c", "ls": "-.", "alpha": 0.15},
    "mappo": {"label": "MAPPO",       "color": "#1f77b4", "ls": "-",  "alpha": 0.18},
}

barrier = VoltageBarrier(BARRIER_TYPE)


def alinear(arr, skip=SKIP, pasos_episodio=480):
    arr = np.asarray(arr)
    offset = 1 + skip if len(arr) > pasos_episodio else skip
    return arr[offset:]


def calcular_metricas_v(v):
    return {
        "v_min": np.nanmin(v, axis=1),
        "v_max": np.nanmax(v, axis=1),
        "en_banda": ((v >= V_MIN) & (v <= V_MAX)).all(axis=1),
    }


def calcular_totales_baseline(v, q, loss):
    res = calcular_metricas_v(v)
    res["total_v_loss"] = np.array([
        np.sum(barrier.step(v_t)) if not np.isnan(v_t).any() else np.nan
        for v_t in v
    ])
    res["total_q_loss"] = np.nansum(np.abs(q), axis=1)
    res["total_line_loss"] = loss if loss.ndim == 1 else np.nansum(loss, axis=1)
    return res

mode = 'train'  # train/test
topology = 'case33_3min_final'
clase = 'decentralised'  # distributed/decentralised
algoritmo = "mappo" # maddpg/mappo
loss_type = 'bowl'
alias = 'Rew_sep.1-480' # Rew_sep.1-line_lossx1.5-q_loss-480 # Rew_sep.1-line_lossx2-entr-480'  # Rew_sep.1-480'
nombre_modelo = f'var_voltage_control-{topology}-{clase}-{algoritmo}-{loss_type}-{alias}'
carpeta = 'eval_save'
url = f"C:\\PDN_runs\\MAPDN\\{carpeta}"

# 1. Cargar todos los días testeados de MAPPO
patron = os.path.join(url, f"test_{nombre_modelo}_*.pickle")
# archivos = glob.glob(patron)
mappo_por_dia = {}
for ruta in glob.glob(patron):
    match = re.search(r"day(\d+)", os.path.basename(ruta))
    if not match:
        continue
    dia = int(match.group(1))
    with open(ruta, "rb") as f:
        test_archive = pickle.load(f)

    v = alinear(test_archive["bus_voltage"])
    res_mappo = calcular_metricas_v(v)
    res_mappo["total_v_loss"] = alinear(test_archive["total_v_loss"])
    res_mappo["total_line_loss"] = alinear(test_archive["total_line_loss"])
    res_mappo["total_q_loss"] = alinear(test_archive["total_q_loss"])
    mappo_por_dia[dia] = res_mappo

print(f"Archivos MAPPO cargados ({len(mappo_por_dia)}): días {sorted(mappo_por_dia.keys())}")

# 2. Cargar baselines y combinar por día
resultados = {}
if os.path.exists("baselines_result.npz"):
    data = np.load("baselines_result.npz")
    for i, d in enumerate(data["days"]):
        dia = int(d)
        resultados.setdefault(dia, {})
        for m in ["pf", "droop", "opf"]:
            if f"{m}_v" in data:
                resultados[dia][m] = calcular_totales_baseline(
                    data[f"{m}_v"][i][SKIP:],
                    data[f"{m}_q"][i][SKIP:],
                    data[f"{m}_loss"][i][SKIP:],
                )

for dia, res_mappo in mappo_por_dia.items():
    resultados.setdefault(dia, {})["mappo"] = res_mappo

dias_ordenados = sorted(resultados.keys())

# 3. Figura comparativa por día
for dia in dias_ordenados:
    metodos = resultados[dia]
    fig, ax = plt.subplots(4, 1, figsize=(12, 9.5), sharex=True)
    fig.suptitle(f"{algoritmo}-{clase} vs Baselines — Día {dia}", fontsize=13)

    for m, cfg in ESTILOS.items():
        if m not in metodos:
            continue
        r = metodos[m]
        horas = (np.arange(len(r["v_min"])) + SKIP) * (24.0 / 480.0)

        ax[0].fill_between(horas, r["v_min"], r["v_max"], color=cfg["color"], alpha=cfg["alpha"])
        ax[0].plot(horas, r["v_min"], color=cfg["color"], ls=cfg["ls"], lw=1.0)
        ax[0].plot(horas, r["v_max"], color=cfg["color"], ls=cfg["ls"], lw=1.0, label=cfg["label"])

        ax[1].plot(horas, r["total_v_loss"],    color=cfg["color"], ls=cfg["ls"], lw=1.5)
        ax[2].plot(horas, r["total_line_loss"], color=cfg["color"], ls=cfg["ls"], lw=1.5)
        ax[3].plot(horas, r["total_q_loss"],    color=cfg["color"], ls=cfg["ls"], lw=1.5)

    ax[0].axhline(V_MAX, color="red", ls="--", lw=1)
    ax[0].axhline(V_MIN, color="red", ls="--", lw=1)
    ax[0].set_ylabel("Tensión [p.u.]\n(mín – máx)")
    ax[0].legend(loc="upper right", ncol=4, frameon=True)

    ax[1].set_ylabel("total_v_loss")
    ax[2].set_ylabel("total_line_loss")
    ax[3].set_ylabel("total_q_loss")
    ax[3].set_xlabel("Hora del día")
    ax[3].set_xticks([0, 6, 12, 18, 24])
    ax[3].set_xticklabels(["00:00", "06:00", "12:00", "18:00", "24:00"])

    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()

# 4. Resumen de barras agrupadas para todos los días
metodos_presentes = [m for m in ESTILOS if any(m in resultados[d] for d in dias_ordenados)]
x = np.arange(len(dias_ordenados))
ancho = 0.8 / max(len(metodos_presentes), 1)

fig_res, ax_res = plt.subplots(1, 3, figsize=(15, 4.5))
fig_res.suptitle("Resumen comparativo por escenario", fontsize=13)

for idx_m, m in enumerate(metodos_presentes):
    cfg = ESTILOS[m]
    offset = (idx_m - (len(metodos_presentes) - 1) / 2) * ancho

    sum_v, sum_ll, sum_q = [], [], []
    for d in dias_ordenados:
        if m not in resultados[d]:
            sum_v.append(np.nan)
            sum_ll.append(np.nan)
            sum_q.append(np.nan)
            continue
        r = resultados[d][m]
        sum_v.append(np.nansum(r["total_v_loss"]))
        sum_ll.append(np.nansum(r["total_line_loss"]))
        sum_q.append(np.nansum(r["total_q_loss"]))

    ax_res[0].bar(x + offset, sum_v,  width=ancho, color=cfg["color"], label=cfg["label"])
    ax_res[1].bar(x + offset, sum_ll, width=ancho, color=cfg["color"], label=cfg["label"])
    ax_res[2].bar(x + offset, sum_q,  width=ancho, color=cfg["color"], label=cfg["label"])

titulos_res = ["total_v_loss acumulado", "total_line_loss acumulado", "total_q_loss acumulado"]
for k, titulo_sub in enumerate(titulos_res):
    ax_res[k].set_title(titulo_sub)
    ax_res[k].set_xticks(x)
    ax_res[k].set_xticklabels([f"Día {d}" for d in dias_ordenados], rotation=15)
    ax_res[k].grid(axis="y", alpha=0.3)

ax_res[0].legend(loc="best")
fig_res.tight_layout()
plt.show()