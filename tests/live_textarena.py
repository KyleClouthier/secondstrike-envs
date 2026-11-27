"""Live smoke test: a scripted player (expand every turn) plays one full Midnight Index war through TextArena.
    python tests/live_textarena.py [scenario]
"""
import json
import sys
import time

import textarena as ta

sys.path.insert(0, ".")
from secondstrike_envs.textarena_env import register_envs  # noqa: E402

register_envs()
scenario = sys.argv[1] if len(sys.argv) > 1 else "ffa"
env = ta.make(f"SecondStrike-v0-{scenario}")
t0 = time.time()
env.reset(num_players=1, seed=0)
done, turns = False, 0
while not done:
    pid, obs = env.get_observation()
    if turns == 0:
        print("first observation chars:", len(str(obs)))
    done, info = env.step(json.dumps({"thinking": "expand into open land", "orders": [{"do": "expand", "share": 0.6}]}))
    turns += 1
rewards, game_info = env.close()
print("turns", turns, "seconds", round(time.time() - t0), "rewards", rewards)
print("info", str(game_info)[:600])
