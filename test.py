import torch
import os
import argparse
import yaml
import pickle

from models.model_registry import Model, Strategy
from environments.var_voltage_control.voltage_control_env import VoltageControl
from utilities.util import convert, setup_voltage_control_scenario
from utilities.tester import PGTester



parser = argparse.ArgumentParser(description="Train rl agent.")
parser.add_argument("--save-path", type=str, nargs="?", default="C:/PDN_runs/MAPDN", help="Please enter the directory of saving model.")
parser.add_argument("--alg", type=str, nargs="?", default="mappo", help="Please enter the alg name.")
parser.add_argument("--env", type=str, nargs="?", default="var_voltage_control", help="Please enter the env name.")
parser.add_argument("--alias", type=str, nargs="?", default="Rew_sep.1-line_lossx1.5-q_loss-480", help="Please enter the alias for exp control.")
parser.add_argument("--mode", type=str, nargs="?", default="decentralised", help="Please enter the mode: distributed or decentralised.")
parser.add_argument("--scenario", type=str, nargs="?", default="case33_3min_final", help="Please input the valid name of an environment scenario.")
parser.add_argument("--voltage-barrier-type", type=str, nargs="?", default="bowl", help="Please input the valid voltage barrier type: l1, courant_beltrami, l2, bowl or bump.")
parser.add_argument("--test-mode", type=str, nargs="?", default="4seasson", help="Please input the valid test mode: single or batch.") #single/4seasson/batch
parser.add_argument("--test-day", type=int, nargs="?", default=880, help="Please input the day you would test if the test mode is single.") #730
parser.add_argument("--render", action="store_true", help="Activate the rendering of the environment.")
argv = parser.parse_args()

# load env args
with open("./args/env_args/"+argv.env+".yaml", "r") as f:
    env_config_dict = yaml.safe_load(f)["env_args"]
net_topology = argv.scenario

setup_voltage_control_scenario(env_config_dict, net_topology)

assert argv.mode in ['distributed', 'decentralised'], "Please input the correct mode, e.g. distributed or decentralised."
env_config_dict["mode"] = argv.mode
env_config_dict["voltage_barrier_type"] = argv.voltage_barrier_type

# for one-day test
env_config_dict["episode_limit"] = 480

# load default args
with open("./args/default.yaml", "r") as f:
    default_config_dict = yaml.safe_load(f)
default_config_dict["max_steps"] = 480

# load alg args
with open("./args/alg_args/"+argv.alg+".yaml", "r") as f:
    alg_config_dict = yaml.safe_load(f)["alg_args"]
    alg_config_dict["action_scale"] = env_config_dict["action_scale"]
    alg_config_dict["action_bias"] = env_config_dict["action_bias"]

log_name = "-".join([argv.env, net_topology, argv.mode, argv.alg, argv.voltage_barrier_type, argv.alias])
alg_config_dict = {**default_config_dict, **alg_config_dict}

# define envs
env = VoltageControl(env_config_dict)

##################
avail = env.get_avail_actions()  # forma: (n_agents, max_pv_por_zona) = (4, 2)
sgen_buses = env.base_powergrid.sgen["bus"].values  # nodo pandapower de cada PV (0..5)

print("=== 1. Máscara de acciones por Agente (Zona) ===")
for ag_idx, mask in enumerate(avail):
    print(f"  Agente {ag_idx} (reward{ag_idx + 1} / Zona {ag_idx + 1}) -> slots activos: {mask}")

print("\n=== 2. Orden físico de PV 0..5 en net.sgen ===")
for pv_idx, bus in enumerate(sgen_buses):
    print(f"  PV {pv_idx} -> nodo {bus}")

print("\n=== 3. Atributos internos de regiones/zonas en env ===")
for attr in ["regions", "pv_index", "pv_region", "zone_pv", "bus_region"]:
    if hasattr(env, attr):
        print(f"  env.{attr}: {getattr(env, attr)}")
##################

alg_config_dict["agent_num"] = env.get_num_of_agents()
alg_config_dict["obs_size"] = env.get_obs_size()
alg_config_dict["action_dim"] = env.get_total_actions()
alg_config_dict["cuda"] = False
args = convert(alg_config_dict)

# define the save path
save_path = os.path.normpath(argv.save_path)

LOAD_PATH = os.path.join(save_path, "train_save", log_name, "model.pt")
if not os.path.isfile(LOAD_PATH):
    raise FileNotFoundError(
        f"Checkpoint not found: {LOAD_PATH}\n"
        "Please ensure training has completed and that --save-path/--alg/--alias/--mode/--scenario/--voltage-barrier-type match the training run."
    )

model = Model[argv.alg]

strategy = Strategy[argv.alg]

if args.target:
    target_net = model(args)
    behaviour_net = model(args, target_net)
else:
    behaviour_net = model(args)
checkpoint = torch.load(LOAD_PATH, map_location='cpu') if not args.cuda else torch.load(LOAD_PATH)
behaviour_net.load_state_dict(checkpoint['model_state_dict'])

print (f"{args}\n")

if strategy == "pg":
    test = PGTester(args, behaviour_net, env, argv.render)
elif strategy == "q":
    raise NotImplementedError("This needs to be implemented.")
else:
    raise RuntimeError("Please input the correct strategy, e.g. pg or q.")

if "eval_save" not in os.listdir(save_path):
    os.mkdir(os.path.join(save_path, "eval_save"))

if argv.test_mode == 'single':
    # record = test.run(199, 23, 2) # (day, hour, 3min)
    # record = test.run(730, 23, 2) # (day, hour, 3min)
    record = test.run(argv.test_day, 00, 1)
    with open('C:\\PDN_runs\\MAPDN\\eval_save\\test_'+log_name+f'_day{argv.test_day}'+'.pickle', 'wb') as f:
        pickle.dump(record, f, pickle.HIGHEST_PROTOCOL)
elif argv.test_mode == 'batch':
    record = test.batch_run(10)
    with open('test_record_'+log_name+'_'+argv.test_mode+'.pickle', 'wb') as f:
        pickle.dump(record, f, pickle.HIGHEST_PROTOCOL)
elif argv.test_mode == '4seasson': # mitad del verano, otoño, invierno y primavera (730 -> 31 diciembre del 2° año)
    for day in [730+45, 730+91+45, 730+91*2+45, 730+91*3+45]:
        record = test.run(day, 00, 1)
        with open('C:\\PDN_runs\\MAPDN\\eval_save\\test_' + log_name + f'_day{day}' + '.pickle', 'wb') as f:
            pickle.dump(record, f, pickle.HIGHEST_PROTOCOL)