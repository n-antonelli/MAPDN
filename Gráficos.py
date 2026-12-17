import pickle
import json
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import pandas as pd
from pathlib import Path
import time
import ast
import matplotlib.ticker as ticker
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import glob
import os
import re


mode = 'train'  # train/test
topology = 'case141_3min_final'  # case33_3min_final/case141_3min_final/case322_3min_final
top = 'case141'
clase = 'decentralised'  # distributed/decentralised
algoritmo = "mappo"  # maddpg/mappo
loss_type = 'bowl'
alias = 'Rew_sep.1-line_lossx1.5-q_loss-480'  # get_actions-batch-episodic-returns-shared-lrate-sin_norm-480
nombre_modelo = f'var_voltage_control-{topology}-{clase}-{algoritmo}-{loss_type}-{alias}'

if mode == 'train':
    carpeta = 'train_save'
else:
    carpeta = 'eval_save'
url = f"C:\\PDN_runs\\MAPDN\\{carpeta}"
# url = "C:\\Users\\Usuario\\Documents\\Programas\MAPDN\\tensorboard"
# if device == 'oficina':
# # else:
# #     url = 'C:\\Users\\Nicolas\\Documents\\UNSL\\Programas\\MARLlib-PDN'

steps = np.arange(480)
time_index = pd.date_range(start="00:00", periods=480, freq="3min")
time_labels = time_index.strftime("%H:%M")
tick_positions = np.arange(0, 480, 40)  # cada 48 steps = cada 2.4 hs ~ cada 2hs

def calcular_promedio_movil(datos, ventana, mode):
    """
    Calcula el promedio móvil.
    En los bordes donde no cabe la ventana, MANTIENE los datos originales.
    """
    datos = np.asarray(datos)
    n = len(datos)

    # Si hay menos datos que la ventana, devolvemos tal cual
    if n < ventana:
        return datos

    # 1. Crear el kernel de promedio
    ventana_kernel = np.ones(ventana) / ventana

    # 2. Calcular la parte central suavizada ('valid')
    # Esto reduce el tamaño del array
    datos_validos = np.convolve(datos, ventana_kernel, mode='valid')

    # 3. Calcular el offset (cuántos datos quedan a la izquierda)
    # Al centrar la ventana, sobran 'ventana // 2' elementos a cada lado aprox.
    offset = ventana // 2

    # 4. Construir el resultado final
    # a) Inicio: Tomamos los datos ORIGINALES desde el 0 hasta el offset
    parte_inicio = datos[:offset]

    # b) Final: Tomamos los datos ORIGINALES desde el final de la parte válida
    # Calculamos dónde termina la parte válida dentro del array original
    indice_final = offset + len(datos_validos)
    # if mode == 'eval':
    parte_final = datos[indice_final:]
    # else:
    #     parte_final = datos[indice_final: -ventana]

    # c) Concatenar: Originales + Promedio + Originales
    datos_suavizados = np.concatenate([parte_inicio, datos_validos, parte_final])

    return datos_suavizados

init = 0
final = 10000
cantidad_valores_mostrados = 100

if mode == 'train':
    # ruta = f'{url}\\{nombre_modelo}\\events.out.tfevents.{evento}.DESKTOP-I6IL4F1'
    patron = os.path.join(url, nombre_modelo, 'events.out.tfevents.*')
    ruta = glob.glob(patron)[0]
    train_archive = EventAccumulator(ruta)
    train_archive.Reload()
    # print(train_archive.Tags()["scalars"])

    df = pd.DataFrame({
        tag.removeprefix("data/"): pd.Series(
            [e.value for e in train_archive.Scalars(tag)],
            index=[e.step for e in train_archive.Scalars(tag)]
        )
        for tag in train_archive.Tags()["scalars"]
    })
    if "train_time_min" in df.columns:
        print('tiempos:', df["train_time_min"].dropna())
        print('tiempo total:', df["train_time_min"].dropna().iloc[-1])

    folder = Path(r'C:\PDN_runs\Pruebas\results')
    # print(df.keys())
    # cantidad_agentes = len(train_archive['pv_active'])
    # agents = [f'agent_{i + 1}' for i in range(cantidad_agentes)]

    ####### train/test #######
    mean_train_reward = calcular_promedio_movil(df["mean_train_reward"], 20, mode)
    test_clean = df['mean_test_reward'].dropna()
    fig, ax1 = plt.subplots()
    # ax2 = ax1.twinx()
    l1, = ax1.plot(mean_train_reward, label='mean_train_reward', alpha=0.35, color='gray')
    l2, = ax1.plot(test_clean.index, test_clean, marker='o', linestyle='-',
                   color='tab:blue', label='mean_test_reward')
    ax1.set_xlabel("episode")
    ax1.set_ylabel("reward", color='gray')
    # ax2.set_ylabel("test reward", color='tab:blue')
    ax1.tick_params(axis='y', labelcolor='gray')
    # ax2.tick_params(axis='y', labelcolor='tab:blue')
    ax1.set_title(f"{top}-{clase} - mean train test reward")
    ax1.grid(True, alpha=0.3)
    # leyenda unica: juntar las lineas de ambos ejes
    ax1.legend(handles=[l1, l2], loc='best')
    fig.tight_layout()
    plt.show()

    # # mean_test_reward_ag1 = calcular_promedio_movil(df["mean_test_reward_ag1"], 20, mode)  #
    # # plt.plot(mean_train_reward, label='mean_train_reward', alpha=0.35, color='gray')
    # train_clean1 = df['mean_train_reward_ag1'].dropna()
    # plt.plot(train_clean1.index, train_clean1, color='tab:blue', label='mean_train_reward1', alpha=0.3)
    # train_clean2 = df['mean_train_reward_ag2'].dropna()
    # plt.plot(train_clean2.index, train_clean2, color='green', label='mean_train_reward2', alpha=0.3)
    # train_clean3 = df['mean_train_reward_ag3'].dropna()
    # plt.plot(train_clean3.index, train_clean3, color='red', label='mean_train_reward3', alpha=0.3)
    # train_clean4 = df['mean_train_reward_ag4'].dropna()
    # plt.plot(train_clean4.index, train_clean4, color='grey', label='mean_train_reward4', alpha=0.3)
    # test_clean1 = df['mean_test_reward_ag1'].dropna()
    # plt.plot(test_clean1.index, test_clean1, marker='o', linestyle='-', color='tab:blue', label='mean_test_reward1')
    # test_clean2 = df['mean_test_reward_ag2'].dropna()
    # plt.plot(test_clean2.index, test_clean2, marker='o', linestyle='-', color='green', label='mean_test_reward2')
    # test_clean3 = df['mean_test_reward_ag3'].dropna()
    # plt.plot(test_clean3.index, test_clean3, marker='o', linestyle='-', color='red', label='mean_test_reward3')
    # test_clean4 = df['mean_test_reward_ag4'].dropna()
    # plt.plot(test_clean4.index, test_clean4, marker='o', linestyle='-', color='grey', label='mean_test_reward4')
    # plt.title(f"{top}-{clase} - mean train test reward")
    # plt.grid(True, alpha=0.3)
    # plt.legend(loc='best')
    # plt.xlabel("episode")
    # plt.ylabel("reward")
    # plt.show()

    if clase == 'decentralised':
        pattern = re.compile(r"^mean_(?:train|test)_reward_ag(\d+)$")
        agent_ids = sorted({
            int(pattern.match(col).group(1))
            for col in df.columns
            if pattern.match(col)
        })

        n_ag = len(agent_ids)
        if n_ag == 0:
            raise ValueError("No se encontraron columnas mean_train/test_reward_ag* en el DataFrame.")

        # Paleta según cantidad de agentes (evita repetir colores en bus_141 / bus_322)
        if n_ag <= 10:
            cmap = plt.get_cmap("tab10")
            colors = [cmap(i) for i in range(n_ag)]
        elif n_ag <= 20:
            cmap = plt.get_cmap("tab20")
            colors = [cmap(i) for i in range(n_ag)]
        else:
            cmap = plt.get_cmap("turbo")
            colors = [cmap(i) for i in np.linspace(0, 1, n_ag)]

        # Con muchos agentes, ocultar train (si existe test) reduce mucho el ruido visual
        show_train = n_ag <= 12

        plt.figure(figsize=(10, 5) if n_ag > 10 else (8, 5))

        for color, ag_id in zip(colors, agent_ids):
            train_col = f"mean_train_reward_ag{ag_id}"
            test_col = f"mean_test_reward_ag{ag_id}"

            train_clean = df[train_col].dropna() if train_col in df.columns else None
            test_clean = df[test_col].dropna() if test_col in df.columns else None
            has_train = train_clean is not None and not train_clean.empty
            has_test = test_clean is not None and not test_clean.empty

            if has_train and (show_train or not has_test):
                label_train = f"mean_train_reward{ag_id}" if n_ag <= 6 else (None if has_test else f"ag{ag_id}")
                plt.plot(
                    train_clean.index,
                    train_clean,
                    color=color,
                    alpha=0.25 if n_ag > 6 else 0.3,
                    label=label_train,
                )

            if has_test:
                label_test = f"mean_test_reward{ag_id}" if n_ag <= 6 else f"ag{ag_id}"
                plt.plot(
                    test_clean.index,
                    test_clean,
                    marker="o",
                    markersize=3 if n_ag > 10 else 5,
                    linewidth=1.1 if n_ag > 10 else 1.5,
                    linestyle="-",
                    color=color,
                    label=label_test,
                )

        plt.title(f"{top}-{clase} - mean train test reward ({n_ag} agentes)")
        plt.grid(True, alpha=0.3)
        plt.xlabel("episode")
        plt.ylabel("reward")

        if n_ag <= 6:
            plt.legend(loc="best")
        else:
            ncol = 1 if n_ag <= 15 else 2
            plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize="small", ncol=ncol)

        plt.tight_layout()
        plt.show()

    mean_train_totally_cr = calcular_promedio_movil(df["mean_train_totally_controllable_ratio"], 20, mode)  #
    test_clean = df['mean_test_totally_controllable_ratio'].dropna()
    plt.plot(mean_train_totally_cr, label='mean_train_totally_cr', alpha=0.35, color='gray')
    plt.plot(test_clean.index, test_clean, marker='o', linestyle='-', color='tab:blue', label='mean_test_totally_cr')
    plt.title(f"{top}-{clase} - mean train/test totally controllable ratio")
    plt.grid(True, alpha=0.3)
    plt.xlabel("episode")
    plt.ylabel("mean_train/test_totally_cr")
    plt.legend(loc='best')
    plt.show()

    mean_train_avg_line_loss = calcular_promedio_movil(df["mean_train_avg_line_loss"], 20, mode)  #
    test_clean = df['mean_test_avg_line_loss'].dropna()
    plt.plot(mean_train_avg_line_loss, label='mean_train_avg_line_loss', alpha=0.35, color='gray')
    plt.plot(test_clean.index, test_clean, marker='o', linestyle='-', color='tab:blue', label='mean_test_avg_line_loss')
    plt.title(f"{top}-{clase} - mean train/test avg line loss")
    plt.grid(True, alpha=0.3)
    plt.xlabel("episode")
    plt.ylabel("mean_train/test_avg_line_loss")
    plt.legend(loc='best')
    plt.show()

    mean_train_percentage_of_v_ooc = calcular_promedio_movil(df["mean_train_percentage_of_v_out_of_control"], 20, mode)  #
    test_clean = df['mean_test_percentage_of_v_out_of_control'].dropna()
    plt.plot(mean_train_percentage_of_v_ooc, label='mean_train_percentage_of_v_ooc', alpha=0.35, color='gray')
    plt.plot(test_clean.index, test_clean, marker='o', linestyle='-', color='tab:blue', label='mean_test_percentage_of_v_ooc')
    plt.title(f"{top}-{clase} - mean train/test totally v out of control")
    plt.grid(True, alpha=0.3)
    plt.xlabel("episode")
    plt.ylabel("mean_train_percentage_of_v_out_of_control")
    plt.show()

    ###### train #######
    df["mean_train_value_loss"] = calcular_promedio_movil(df["mean_train_value_loss"], 20, mode)
    mean_train_value_loss = df["mean_train_value_loss"].dropna()
    #test_clean = df['mean_train_destroy']*3
    plt.plot(mean_train_value_loss, label='mean_train_value_loss')
    #plt.plot(test_clean.index, test_clean, linestyle='-', color='orange', label='destroy')
    plt.title(f"{top}-{clase} - mean train value loss")
    plt.xlabel("episode")
    plt.ylabel("mean_train_value_loss")
    plt.grid(True, alpha=0.3)
    plt.legend(loc='best')
    plt.show()

    df["mean_train_policy_loss"] = calcular_promedio_movil(df["mean_train_policy_loss"], 20, mode)
    mean_train_policy_loss = df["mean_train_policy_loss"].dropna()
    mean_train_policy_loss.plot()
    plt.title(f"{top}-{clase} - mean train policy loss")
    plt.grid(True, alpha=0.3)
    plt.xlabel("episode")
    plt.ylabel("mean_train_policy_loss")
    plt.show()

    df["mean_train_entropy"] = calcular_promedio_movil(df["mean_train_entropy"], 20, mode)
    mean_train_entropy = df["mean_train_entropy"].dropna()
    mean_train_entropy.plot()
    plt.title(f"{top}-{clase} - mean train entropy")
    plt.grid(True, alpha=0.3)
    plt.xlabel("episode")
    plt.ylabel("mean_train_entropy")
    plt.show()

    df["mean_train_total_line_loss"] = calcular_promedio_movil(df["mean_train_total_line_loss"], 20, mode)
    total_line_loss = df["mean_train_total_line_loss"]
    df["mean_train_total_q_loss"] = calcular_promedio_movil(df["mean_train_total_q_loss"], 20, mode)
    total_q_loss = df["mean_train_total_q_loss"]
    df["mean_train_total_v_loss"] = calcular_promedio_movil(df["mean_train_total_v_loss"], 20, mode)
    total_v_loss = df["mean_train_total_v_loss"]
    figl, axl = plt.subplots()
    axlq = axl.twinx()
    l1, = axl.plot(total_line_loss, label='line_loss', color='gray')
    l2, = axl.plot(total_v_loss, label='v_loss', color='orange')
    l3, = axlq.plot(total_q_loss, label='q_loss', color='blue')
    axl.set_xlabel("episode")
    axl.set_ylabel("total losses", color='gray')
    axlq.set_ylabel("Q loss", color='tab:blue')
    axl.tick_params(axis='y', labelcolor='gray')
    axlq.tick_params(axis='y', labelcolor='tab:blue')
    axl.set_title(f"{top}-{clase} - total losses")
    axl.grid(True, alpha=0.3)
    axl.legend(handles=[l1, l2, l3], loc='best')
    figl.tight_layout()
    plt.show()

    df["mean_train_ev"] = calcular_promedio_movil(df["mean_train_ev"], 20, mode)
    mean_train_ev = df["mean_train_ev"].dropna()
    mean_train_ev.plot()
    plt.title(f"{top}-{clase} - mean train ev")
    plt.grid(True, alpha=0.3)
    plt.xlabel("episode")
    plt.ylabel("mean_train_ev")
    plt.show()

    df["mean_train_policy_grad_norm"] = calcular_promedio_movil(df["mean_train_policy_grad_norm"], 20, mode)
    mean_train_policy_grad_norm = df["mean_train_policy_grad_norm"].dropna()
    mean_train_policy_grad_norm.plot()
    plt.title(f"{top}-{clase} - mean train policy grad norm")
    plt.grid(True, alpha=0.3)
    plt.xlabel("episode")
    plt.ylabel("mean_train_policy_grad_norm")
    plt.show()


elif mode == 'test':
    # archivo = f"test_{nombre_modelo}_{dia}.pickle"
    patron = os.path.join(url, f"test_{nombre_modelo}_*.pickle")
    archivos = glob.glob(patron)
    for ruta in archivos:
        with open(ruta, "rb") as f:
            test_archive = pickle.load(f)
        ############ sacar pimeros 3 steps
        test_archive = {clave: (valor[3:] if clave != 'n_agent' else valor) for clave, valor in test_archive.items()}
        ## cálculo de tensiones fuera de rango
        v = np.array(test_archive["bus_voltage"])  # (481, 33)
        fuera = ((v < 0.95) | (v > 1.05)).any(1)
        print('primeros 10 steps con tensión fuera de rango: ', np.where(fuera)[0][:10])
        # cantidad_agentes = len(test_archive['pv_active'])
        # agents = [f'agent_{i + 1}' for i in range(cantidad_agentes)]
        # print(test_archive)
        match = re.search(r"day(\d+)", ruta)
        dia = match.group(1)
        # figli, axli = plt.subplots(2, 1, figsize=(12, 6))
        # figli.suptitle(f'{top}-{clase}')
        # axli[0].set_title(f"bus_voltage-día {dia}")
        # axli[1].set_title(f"line_loss-día {dia}")
        # axli[0].plot(range(0, len(np.asarray(test_archive["bus_voltage"]))), np.asarray(test_archive["bus_voltage"]), label='bus_voltage')
        # axli[0].axhline(y=0.95, color='red', linestyle='--', linewidth=1)
        # axli[0].axhline(y=1.05, color='red', linestyle='--', linewidth=1)
        # axli[1].plot(range(0, len(np.asarray(test_archive["line_loss"]))), np.asarray(test_archive["line_loss"]), label='line_loss')
        # axli[0].set_xticks([])
        # axli[1].set_xticks([])
        # axli[0].grid(True, alpha=0.3)
        # axli[1].grid(True, alpha=0.3)
        # # axli[0].legend(loc='best')
        # # axli[1].legend(loc='upper left')
        # figli.show()

        # figlo, axlo = plt.subplots(1, 1, figsize=(12, 6))
        # figlo.suptitle(f'{top}-{clase}')
        # axlo.set_title(f'v_loss-día {dia}')
        # # axlo[1].set_title('q_loss')
        # # axlo0 = axlo[0].twinx()
        # axlo.plot(range(0, len(np.asarray(test_archive["total_v_loss"]))), np.asarray(test_archive["total_v_loss"]), label='total_v_loss', color='blue')
        # # axlo0.plot(range(0, len(np.asarray(test_archive["pv_reactive"]))), np.asarray(test_archive["pv_reactive"]), label='reactive', color='orange')
        # axlo.plot(range(0, len(np.asarray(test_archive["total_q_loss"]))), np.asarray(test_archive["total_q_loss"]), label='total_q_loss', color='orange')
        # axlo.plot(range(0, len(np.asarray(test_archive["total_line_loss"]))), np.asarray(test_archive["total_line_loss"]), label='total_line_loss', color='red')
        # # axlo[1].plot(range(0, len(np.asarray(test_archive["actual_actions"]))), np.asarray(test_archive["actual_actions"]), label='actual_actions', color='orange')
        # axlo.legend(loc='upper left')
        # axlo.grid(True, alpha=0.3)
        # # axlo[0].set_ylabel('pv_active(blue)')
        # # axlo0.legend(loc='upper right')
        # # axlo0.set_ylabel('pv_reactive(orange)')
        # # axlo[1].legend(loc='upper left')
        # # axlo[1].set_xticks([])
        # figlo.show()


        def plot_agents(archive, step_min=3, act_lim=0.8):
            P = np.asarray(archive["pv_active"][1:])       # (T, 6)
            Q = np.asarray(archive["pv_reactive"][1:])     # (T, 6)
            Aa = np.asarray(archive["actual_actions"])     # (T, 6) aplicadas por PV
            A_raw = np.squeeze(np.asarray(archive["actions"]))
            T, n_pv = P.shape

            # 1. Alinear acciones crudas según la arquitectura (4 agentes vs 6 agentes)
            if A_raw.ndim == 3 and A_raw.shape[1:] == (4, 6):
                # Descentralizado: (T, 4 agentes, 6 salidas)
                mask = np.array([
                    [1, 1, 0, 0, 0, 0],  # Agente 0 (Zona 1) -> PV 0, 1
                    [0, 0, 1, 0, 0, 0],  # Agente 1 (Zona 2) -> PV 2
                    [0, 0, 0, 1, 0, 0],  # Agente 2 (Zona 3) -> PV 3
                    [0, 0, 0, 0, 1, 1],  # Agente 3 (Zona 4) -> PV 4, 5
                ], dtype=float)
                A = (A_raw * mask[None, :, :]).sum(axis=1)

            elif A_raw.ndim == 2 and A_raw.shape[1] == 24:
                # Descentralizado aplanado: (T, 4*6)
                mask = np.array([
                    [1, 1, 0, 0, 0, 0],
                    [0, 0, 1, 0, 0, 0],
                    [0, 0, 0, 1, 0, 0],
                    [0, 0, 0, 0, 1, 1],
                ], dtype=float)
                A = (A_raw.reshape(T, 4, 6) * mask[None, :, :]).sum(axis=1)

            elif A_raw.ndim == 3 and A_raw.shape[1:] == (6, 6):
                # Distribuido con máscara 6x6: (T, 6 agentes, 6 salidas)
                A = np.diagonal(A_raw, axis1=1, axis2=2)

            elif A_raw.ndim == 2 and A_raw.shape[1] == 6:
                # Distribuido (6 agentes, 1 salida c/u): ya está alineado 1 a 1 con PV 0..5
                if clase != "distributed":
                    print(f"[Aviso] archive['actions'] tiene shape {A_raw.shape} en modo '{clase}'. "
                          "Si PV 2..5 no coinciden con 'aplicada', se guardó solo el vector del Agente 0.")
                A = A_raw
            else:
                raise ValueError(f"Forma inesperada para archive['actions']: {A_raw.shape}")

            # 2. Etiquetas diferenciadas por arquitectura
            if clase == "distributed":
                pv_p_agente = [
                    "ag0-n13", "ag1-n18", "ag2-n22",
                    "ag3-n25", "ag4-n29", "ag5-n33"
                ]
            else:
                pv_p_agente = [
                    "ag0(Z1)-n13", "ag0(Z1)-n18", "ag1(Z2)-n22",
                    "ag2(Z3)-n25", "ag3(Z4)-n29", "ag3(Z4)-n33"
                ]

            h = np.arange(T) * step_min / 60  # horas del día
            q_lim = np.abs(Q).max() * 1.1
            fig, axs = plt.subplots(n_pv, 2, figsize=(13, 2.0 * n_pv), sharex=True)
            fig.suptitle(f"{top}-{clase}")

            for i in range(n_pv):
                # Izquierda: P (área, eje izq.) y Q (línea, eje der.)
                ax = axs[i, 0]
                ax.fill_between(h, P[:, i], color="tab:blue", alpha=0.35, lw=0)
                ax.set_ylabel(f"PV {i}\nP [MW]\n{pv_p_agente[i]}", color="tab:blue")
                axq = ax.twinx()
                axq.plot(h, Q[:, i], color="tab:orange", lw=1.3)
                axq.axhline(0, color="k", lw=0.4)
                axq.set_ylim(-q_lim, q_lim)
                axq.set_ylabel("Q [MVAR]", color="tab:orange")

                # Derecha: acciones
                ax = axs[i, 1]
                ax.plot(h, A[:, i], color="gray", ls="--", lw=1, label="cruda")
                ax.plot(h, Aa[:, i], color="tab:green", lw=1.4, label="aplicada")
                ax.axhline(0, color="k", lw=0.4)
                for y in (act_lim, -act_lim):
                    ax.axhline(y, color="r", lw=0.5, ls=":")
                ax.set_ylim(-1, 1)
                ax.set_ylabel("acción")

                for a in axs[i]:
                    a.grid(alpha=0.25)

            axs[0, 0].set_title(f"Potencia generada (P azul, Q naranja)-día {dia}")
            axs[0, 1].set_title(f"Acciones-día {dia}")
            axs[0, 1].legend(loc="upper left", fontsize=7)
            for a in axs[-1]:
                a.set_xlabel("hora del día")
                a.set_xticks(range(0, 25, 4))
            fig.tight_layout()
            return fig


        fig = plot_agents(test_archive)
        plt.show()
        # fig.savefig("agentes.png", dpi=150)


        ######## Gráfico de Tensión por nodo ########
        def to_time_by_bus(bv, n_bus=33):
            parts = []
            for x in bv:
                a = np.asarray(x, dtype=float)
                # n_bus = x.shape[-1]
                if a.ndim >= 2 and a.shape[-1] != n_bus and a.shape[-2] == n_bus:
                    a = np.swapaxes(a, -1, -2)  # estaba como (33, T)

                parts.append(a.reshape(-1, n_bus))  # (33,) -> (1,33) ; (T,33) -> (T,33)

            return np.concatenate(parts, axis=0)


        v = to_time_by_bus(test_archive["bus_voltage"])
        v_mean = np.nanmean(v, axis=0)  # un valor por nodo
        v_min = np.nanmin(v, axis=0)
        v_max = np.nanmax(v, axis=0)
        print("nodo con tensión mínima: ", v.min(0).argmin() + 1)
        print("nodo con tensión máxima: ", v.max(0).argmax() + 1)

        num_buses = len(v_mean)
        buses = [str(i) for i in range(1, num_buses + 1)]
        angles = np.linspace(0, 2 * np.pi, num_buses, endpoint=False).tolist()
        # Cerrar los polígonos uniendo el último nodo con el primero
        angles += angles[:1]
        avg_v_verano = np.append(v_mean, v_mean[0])
        min_v_verano = np.append(v_min, v_min[0])
        max_v_verano = np.append(v_max, v_max[0])
        # avg_v_invierno = np.append(avg_v_invierno, avg_v_invierno[0])
        # Generar la gráfica polar comparativa
        fig1, ax1 = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
        fig1.suptitle(f'{top}-{clase}')
        ax1.set_theta_offset(np.pi / 2)
        ax1.set_theta_direction(-1)
        # Configurar límites radiales
        r_min = min(min_v_verano.min(), min_v_verano.min()) - 0.02
        r_max = max(max_v_verano.max(), max_v_verano.max()) + 0.02
        ax1.set_rlim(r_min, r_max)
        # --- PINTAR BANDAS DE VOLTAJE ---
        theta_contour = np.linspace(0, 2 * np.pi, 500)
        # Zona normal (0.95 a 1.05 pu) en verde
        ax1.fill_between(
            theta_contour, 0.95, 1.05, color="green", alpha=0.15, zorder=0
        )
        # Zona fuera de rango (< 0.95 y > 1.05 pu) en rojo
        ax1.fill_between(theta_contour, r_min, 0.95, color="red", alpha=0.10, zorder=0)
        ax1.fill_between(theta_contour, 1.05, r_max, color="red", alpha=0.10, zorder=0)
        # Trazar las series de cada estación
        ax1.plot(
            angles,
            avg_v_verano,
            label="AVG - Verano",
            color="blue",
            linewidth=1.8,
            zorder=2,
        )
        ax1.plot(
            angles,
            min_v_verano,
            label="MIN - Verano",
            color="green",
            linewidth=1.8,
            zorder=2,
        )
        ax1.plot(
            angles,
            max_v_verano,
            label="MAX - Verano",
            color="red",
            linewidth=1.8,
            zorder=2,
        )
        # Configurar etiquetas del eje y formato
        ax1.set_xticks(angles[:-1])
        ax1.set_xticklabels(buses, fontsize=8)
        ax1.yaxis.set_major_locator(ticker.MultipleLocator(0.05))
        ax1.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
        ax1.legend(loc="lower right", bbox_to_anchor=(1.25, 0.1))
        plt.title(f"Perfil Promedio de Tensión por Nodo-día {dia}", pad=20)
        plt.tight_layout()
        fig1.show()

        ######## Gráfico de Pot Reactica por nodo ########
        q = to_time_by_bus(test_archive["bus_reactive"])
        q = q[:, 1:]
        q_mean = np.nanmean(q, axis=0)  # un valor por nodo
        q_min = np.nanmin(q, axis=0)
        q_max = np.nanmax(q, axis=0)
        print("nodo con Q mínima: ", q.min(0).argmin() + 1)
        print("nodo con Q máxima: ", q.max(0).argmax() + 1)

        num_buses = len(q_mean)
        buses = [str(i) for i in range(1, num_buses + 1)]
        angles = np.linspace(0, 2 * np.pi, num_buses, endpoint=False).tolist()
        # Cerrar los polígonos uniendo el último nodo con el primero
        angles += angles[:1]
        avg_q_verano = np.append(q_mean, q_mean[0])
        min_q_verano = np.append(q_min, q_min[0])
        max_q_verano = np.append(q_max, q_max[0])
        # avg_v_invierno = np.append(avg_v_invierno, avg_v_invierno[0])
        # Generar la gráfica polar comparativa
        fig2, ax2 = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
        fig2.suptitle(f'{top}-{clase}')
        ax2.set_theta_offset(np.pi / 2)
        ax2.set_theta_direction(-1)
        # Configurar límites radiales
        r_min = min(min_q_verano.min(), min_q_verano.min()) - 0.02
        r_max = max(max_q_verano.max(), max_q_verano.max()) + 0.02
        ax2.set_rlim(r_min, r_max)
        # Trazar las series de cada estación
        ax2.plot(
            angles,
            avg_q_verano,
            label="AVG - Verano",
            color="blue",
            linewidth=1.8,
            zorder=2,
        )
        ax2.plot(
            angles,
            min_q_verano,
            label="MIN - Verano",
            color="green",
            linewidth=1.8,
            zorder=2,
        )
        ax2.plot(
            angles,
            max_q_verano,
            label="MAX - Verano",
            color="red",
            linewidth=1.8,
            zorder=2,
        )
        # Configurar etiquetas del eje y formato
        ax2.set_xticks(angles[:-1])
        ax2.set_xticklabels(buses, fontsize=8)
        # ax1.yaxis.set_major_locator(ticker.MultipleLocator(0.05))
        ax2.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
        ax2.legend(loc="lower right", bbox_to_anchor=(1.25, 0.1))
        plt.title(f"Perfil Promedio de Potencia Reactiva por Nodo-día {dia}", pad=20)
        plt.tight_layout()
        fig2.show()

        ######## Gráfico de line loss por línea (barras + rango min-max) ########
        line_loss = to_time_by_bus(test_archive["line_loss"], n_bus=32)  # (T, 32)
        line_loss_mean = np.nanmean(line_loss, axis=0)
        line_loss_min = np.nanmin(line_loss, axis=0)
        line_loss_max = np.nanmax(line_loss, axis=0)
        print("línea con line_loss mínima: ", line_loss.min(0).argmin())
        print("línea con line_loss máxima: ", line_loss.max(0).argmax())

        num_lines = len(line_loss_mean)
        x = np.arange(num_lines)

        fig3, ax3 = plt.subplots(figsize=(12, 5))
        fig3.suptitle(f'{top}-{clase}')

        # Barra = promedio diario
        ax3.bar(x, line_loss_mean, width=0.65, color="#1f77b4", alpha=0.75, label="AVG", zorder=2)

        # Rango vertical entre MIN y MAX + marcadores
        ax3.vlines(x, line_loss_min, line_loss_max, color="#444444", linewidth=1.2, zorder=3)
        ax3.scatter(x, line_loss_max, color="red", s=22, label="MAX", zorder=4)
        ax3.scatter(x, line_loss_min, color="green", s=22, label="MIN", zorder=4)

        ax3.set_xticks(x)
        ax3.set_xticklabels([str(i) for i in x], fontsize=8)
        ax3.set_xlabel("Línea")
        ax3.set_ylabel("Pérdidas de línea [MW]")
        ax3.set_ylim(0, line_loss_max.max() * 1.1)
        ax3.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))
        ax3.grid(axis="y", alpha=0.3)
        ax3.legend(loc="upper right")
        ax3.set_title(f"Perfil de Pérdidas por Línea - día {dia}")
        fig3.tight_layout()
        fig3.show()