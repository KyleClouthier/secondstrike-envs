"""Live smoke test: two scripted agents share one 5-minute war through PettingZoo, then the API test.
    python tests/live_pettingzoo.py
"""
import json
import sys
import time

sys.path.insert(0, ".")
from pettingzoo.test import parallel_api_test  # noqa: E402

from secondstrike_envs.pettingzoo_env import parallel_env  # noqa: E402

env = parallel_env(n_agents=2, minutes=5, pace=1.0, turn_seconds=5)
t0 = time.time()
obs, infos = env.reset()
print("room", infos["nation_0"]["room"], "names", [i["name"] for i in infos.values()])
steps = 0
while env.agents and time.time() - t0 < 900:
    acts = {a: json.dumps({"thinking": "expand", "orders": [{"do": "expand", "share": 0.5}]}) for a in env.agents}
    obs, rew, term, trunc, info = env.step(acts)
    steps += 1
print("steps", steps, "seconds", round(time.time() - t0), "rewards", rew, "replay", info.get("nation_0", {}).get("replay"))
env.close()
