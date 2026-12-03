import pickle
from pprint import pprint

# Abrir de forma visible el archivo model.p
ruta = "environments/var_voltage_control/data/case33_3min_final/model.p"

# Abrir en modo de lectura binaria ('rb')
with open(ruta, "rb") as f:
    datos_red = pickle.load(f)

# Esto te imprimirá en la consola las claves y variables reales del caso 33
pprint(datos_red)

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