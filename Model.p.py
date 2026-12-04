import pickle
from pprint import pprint

# # Abrir de forma visible el archivo model.p
# ruta = "environments/var_voltage_control/data/case33_3min_final/model.p"
#
# # Abrir en modo de lectura binaria ('rb')
# with open(ruta, "rb") as f:
#     datos_red = pickle.load(f)
#
# # Esto te imprimirá en la consola las claves y variables reales del caso 33
# pprint(datos_red)

########################
###### Probar la red ######

# import pandapower as pp, numpy as np
# net = pp.from_pickle(r"C:/Users/Usuario/Documents/Programas/MAPDN/environments/var_voltage_control/data/case33_3min_final/model.p")
#
# # 1) inspeccionar la red tal como viene
# print(net.sgen[["bus","p_mw","q_mvar","scaling","in_service"]])
# print(net.ext_grid)
# print(net.bus[["vn_kv"]].drop_duplicates())
# print(net.poly_cost)
#
# pp.runpp(net)
# print(net.res_bus.vm_pu.min(), net.res_bus.vm_pu.max())

########################
###### Probar desfase ######

import pickle, numpy as np
import pandas as pd
from scipy.io import loadmat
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
rec = pickle.load(open(r"C:\PDN_runs\MAPDN\eval_save\test_var_voltage_control-case33_3min_final-decentralised-mappo-bowl-R_orig-480_day880.pickle", "rb"))
pv_env = np.array(rec["pv_active"])          # (481, 6)
# print(pv_env.shape)

pv_csv = pd.read_csv(r"C:\Users\Usuario\Documents\Programas\MAPDN\environments\var_voltage_control\data\case3_3min_final/pv_active.csv", index_col=0).to_numpy(float)
fila0 = 880 * 480

# para varios corrimientos posibles, error entre el record y el CSV
for off in (-1, 0, 1, 2):
    n = 480
    e = np.abs(pv_env[:n] - pv_csv[fila0 + off: fila0 + off + n]).max()
    # print(f"record[0:480] vs CSV fila0{off:+d}: error max = {e:.6f}")

v_env = np.array(rec["bus_voltage"])     # (481, 33)
# comparar con el droop/OPF del mismo dia, fila a fila
d = np.load("droop_pandapower_result.npz")
i = list(d["days"]).index(880)
for off in (0, 1):
    e = np.abs(v_env[off:off+480] - d["v_pf"][i]).max()   # sin control
    # print(np.abs(v_env[0] - d["v_pf"][i][0]).max())

pv_csv = pd.read_csv(r"C:\Users\Usuario\Documents\Programas\MAPDN\environments\var_voltage_control\data\case3_3min_final/pv_active.csv", index_col=0).to_numpy(float)
fila0 = 880 * 480
import pandapower as pp
net = pp.from_pickle(r"C:/PDN_runs/MAPDN/baselines/case3_3min_final/model.p")
data = load_data(r"C:/PDN_runs/MAPDN/baselines/case3_3min_final", "case33", 1.0, 1.0)
q_env = np.array(rec["pv_reactive"])
r = 880 * 480
b = net.load.bus.values

net.load["p_mw"] = (data["inc"] @ data["load_p"][r])[b]
net.load["q_mvar"] = (data["inc"] @ data["load_q"][r])[b]
net.sgen["scaling"] = 1.0
net.sgen["p_mw"] = data["pv"][r]
net.sgen["q_mvar"] = q_env[0]
pp.runpp(net)
# print(np.abs(net.res_bus.vm_pu.values - v_env[0]).max())

# v = np.array(rec["bus_voltage"])                      # (481, 33)
# fuera = ((v < 0.95) | (v > 1.05)).any(1)
# print(np.where(fuera)[0][:10])                        # primeros pasos fuera de rango
# print(np.array(rec["v_loss"])[:10])

########################
###### Probar losses ######
import numpy as np

def bowl(v, v_ref=1.0, scale=0.1):
    """Version vectorizada de tu bowl (acepta cualquier shape)."""
    normal = 1 / np.sqrt(2 * np.pi * scale**2) * np.exp(-0.5 * np.square(v - v_ref) / scale**2)
    d = np.abs(v - v_ref)
    return np.where(d > 0.05, 2 * d - 0.095, -0.01 * normal + 0.04)

def zone_info(net):
    """Indices por zona, sacados del mismo model.p que usa el entorno."""
    zones = sorted(net.bus["zone"].dropna().unique())
    bus_idx, line_idx, sgen_idx = {}, {}, {}
    for z in zones:
        buses = net.bus.index[net.bus["zone"] == z]
        bus_idx[z] = np.where(np.isin(net.bus.index, buses))[0]
        line_idx[z] = np.where(net.line["to_bus"].isin(buses).values)[0]
        sgen_idx[z] = np.where((net.sgen["name"] == z).values)[0]
    return zones, bus_idx, line_idx, sgen_idx

def zone_losses(net, v, q, line_loss):
    """
    v: (..., T, n_bus)  q: (..., T, n_pv)  line_loss: (..., T, n_line)
    Devuelve dict con arrays (..., T, n_zonas): v_loss, q_loss, line_loss.
    """
    zones, bi, li, si = zone_info(net)
    vb = bowl_vec(v)
    out_v = np.stack([vb[..., bi[z]].mean(-1) if len(bi[z]) else np.zeros(v.shape[:-1]) for z in zones], -1)
    out_l = np.stack([np.abs(line_loss[..., li[z]]).mean(-1) if len(li[z]) else np.zeros(v.shape[:-1]) for z in zones], -1)
    out_q = np.stack([np.abs(q[..., si[z]]).mean(-1) if len(si[z]) else np.zeros(v.shape[:-1]) for z in zones], -1)
    return dict(v_loss=out_v, q_loss=out_q, line_loss=out_l)
import numpy as np
from environments.var_voltage_control.voltage_barrier.voltage_barrier_registry import bowl  # la version vectorizada de antes

def bowl_vec(v, v_ref=1.0, scale=0.1):
    """Misma funcion que voltage_barrier/bowl.py, pero acepta arrays de cualquier shape."""
    normal = 1 / np.sqrt(2 * np.pi * scale**2) * np.exp(-0.5 * np.square(v - v_ref) / scale**2)
    d = np.abs(v - v_ref)
    return np.where(d > 0.05, 2 * d - 0.095, -0.01 * normal + 0.04)

def total_losses(v, q, line_loss):
    total_line_loss = line_loss.sum(-1)
    total_q_loss = q.sum(-1)
    total_v_loss = bowl_vec(v).sum(-1)
    return total_line_loss, total_q_loss, total_v_loss


v_all  = np.array(rec["bus_voltage"])     # (481, 33)
q_all  = np.array(rec["pv_reactive"])     # (481, 6)
ll_all = np.array(rec["line_loss"])       # (481, n_line)

# estado posterior al step k  ->  indice k+1
z = zone_losses(net, v_all[1:], q_all[1:], ll_all[1:])   # cada uno (480, n_zonas)

for nombre, k in [("v_loss", "v_loss"), ("q_loss", "q_loss"), ("avg_line_loss", "line_loss")]:
    ref = np.array(rec[nombre])
    for agg in ("mean", "sum"):
        est = getattr(z[k], agg)(-1)
        e = np.abs(est - ref)
        print(nombre, agg, "| mediana:", np.median(e).round(6), "| max sin 5 primeros:", e[5:].max().round(6))
print(net.sgen["name"].tolist())
print(sorted(net.bus["zone"].dropna().unique()))
zones, bi, li, si = zone_info(net)

z = zone_losses(net, v_all[1:], q_all[1:], ll_all[1:])
ref = np.array(rec["v_loss"])
Z = z["v_loss"]                                  # (480, 5): main, zone1..zone4
w, *_ = np.linalg.lstsq(Z[5:], ref[5:], rcond=None)
print(dict(zip(zones, w.round(3))))
print("error max:", np.abs(Z[5:] @ w - ref[5:]).max())