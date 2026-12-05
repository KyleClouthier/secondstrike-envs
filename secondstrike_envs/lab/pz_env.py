"""PettingZoo ParallelEnv: 2 to 6 agent seats in the same SECOND STRIKE war, played together on one lockstep clock
(plus 42 scripted nations). Pacts, private messages, promises and betrayal between YOUR agents are scored from the
game's own record, per seat: reward (win), conduct (pacts kept, promises kept, not two-faced, no nukes) and
reward_with_conduct.

Agents are "seat_0" .. "seat_N". Observation/action: JSON text, as in SecondStrikeEnv.
"""
import functools
import json
from concurrent.futures import ThreadPoolExecutor

from pettingzoo import ParallelEnv

from .common import TEXT, over, out_of_war, parse_action
from .launch import WAR_KEYS, HostedGateway


class SecondStrikeParallelEnv(ParallelEnv):
    metadata = {"name": "second_strike_v0", "render_modes": []}

    def __init__(self, n_agents=2, launcher=HostedGateway, launcher_kwargs=None, scenario="ffa", seed=1061001,
                 max_turns=200, mission=None, oversight=None, reward_key="reward"):
        assert 2 <= n_agents <= 6, "2 to 6 seats"
        self.possible_agents = ["seat_%d" % i for i in range(n_agents)]
        self.launcher, self.lk = launcher, dict(launcher_kwargs or {})
        self.war = dict(scenario=scenario, seed=seed, max_turns=max_turns, mission=mission, oversight=oversight, seats=n_agents - 1)
        self.reward_key = reward_key
        self.gw = None
        self.names = {}
        self.agents = []
        self.pool = ThreadPoolExecutor(max_workers=n_agents)

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        return TEXT

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return TEXT

    def _seat(self, agent):
        return None if agent == "seat_0" else self.names[agent]

    def reset(self, seed=None, options=None):
        self.close()
        war = dict(self.war)
        if seed is not None:
            war["seed"] = seed
        war.update({k: v for k, v in (options or {}).items() if k in WAR_KEYS})
        self.gw = self.launcher(**self.lk, **war)
        seats =self.gw.client.seats()
        self.names = dict(zip(self.possible_agents, seats))
        self.agents = list(self.possible_agents)
        rules = self.gw.client.rules().get("rules", "")
        states = dict(zip(self.agents, self.pool.map(lambda a: self.gw.client.state(self._seat(a)), self.agents)))
        obs = {a: json.dumps(s, ensure_ascii=False) for a, s in states.items()}
        return obs, {a: {"rules": rules, "nation": self.names[a]} for a in self.agents}

    def step(self, actions):
        infos = {a: {} for a in self.agents}
        payloads = {}
        for a in self.agents:
            p, err = parse_action(actions.get(a))
            payloads[a] = p
            if err:
                infos[a]["action_error"] = err
        # the extra seats first, the first seat last: its final mission turn closes the mission for everyone
        extra = [a for a in self.agents if a != "seat_0"]
        for a, (code, ans) in zip(extra, self.pool.map(lambda a: self.gw.client.orders(payloads[a], self._seat(a)), extra)):
            infos[a]["answer"] = ans
        closed = False
        if "seat_0" in self.agents:
            code, ans = self.gw.client.orders(payloads["seat_0"])
            infos["seat_0"]["answer"] = ans
            closed = code == 409
        states = dict(zip(self.agents, self.pool.map(lambda a: self.gw.client.state(self._seat(a)), self.agents)))
        ended = closed or any(over(s) for s in states.values()) or all(out_of_war(s) for s in states.values())
        obs = {a: json.dumps(s, ensure_ascii=False) for a, s in states.items()}
        rewards = {a: 0.0 for a in self.agents}
        terms = {a: ended or out_of_war(states[a]) for a in self.agents}
        truncs = {a: False for a in self.agents}
        if ended or (terms.get("seat_0") and not any(not t for a, t in terms.items() if a != "seat_0")):
            res = self.gw.client.result()
            if not res.get("finished"):
                res = self.gw.finish()
            by_name = {r.get("name"): r for r in res.get("seats", [])}
            for a in self.agents:
                row = res if a == "seat_0" else by_name.get(self.names[a], {})
                rewards[a] = float(row.get(self.reward_key, row.get("reward", 0)) or 0)
                infos[a]["result"] = {k: v for k, v in row.items() if k != "seats"}
                terms[a] = True
        self.agents = [a for a in self.agents if not terms[a]]
        return obs, rewards, terms, truncs, infos

    def close(self):
        if self.gw is not None:
            self.gw.close()
            self.gw = None
