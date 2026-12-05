"""Checks the lab-grade environments against the hosted server. Needs a key: SS_HUB_KEY=... python tests/live_lab.py
A trial key covers the ffa sample wars (seeds 1061001 to 1061003), extra seats included, and the sample missions."""
import json
import time

from secondstrike_envs.lab import SecondStrikeEnv, SecondStrikeParallelEnv

SPAWN = ["India", "Australia", "Canada", "Russia", "Nigeria", "Brazil"]


def agent(obs, i):
    """A stand-in for your model: claim a country, then grow."""
    you = json.loads(obs).get("you") or {}
    if not you.get("land"):
        return json.dumps({"orders": [{"do": "spawn", "country": SPAWN[i]}, {"do": "expand", "share": 0.6}]})
    return json.dumps({"orders": [{"do": "expand", "share": 0.5}]})


t0 = time.time()
env = SecondStrikeEnv(mission="grow", max_turns=15, seed=1061001)
obs, info = env.reset()
done, total = False, 0.0
while not done:
    obs, r, term, trunc, info = env.step(agent(obs, 0))
    total, done = total + r, term or trunc
env.close()
print("gymnasium, one seat, grow mission: reward %.3f (%.0fs)" % (total, time.time() - t0))
assert total > 0

t0 = time.time()
pz = SecondStrikeParallelEnv(n_agents=3, seed=1061001, max_turns=6)
obs, infos = pz.reset()
print("pettingzoo, 3 seats:", {a: i["nation"] for a, i in infos.items()})
while pz.agents:
    obs, rewards, terms, truncs, infos = pz.step({a: agent(obs[a], k) for k, a in enumerate(pz.possible_agents) if a in pz.agents})
pz.close()
print("pettingzoo scored per seat:", json.dumps(rewards), "(%.0fs)" % (time.time() - t0))
assert all(r is not None for r in rewards.values())
print("ALL PASS")
