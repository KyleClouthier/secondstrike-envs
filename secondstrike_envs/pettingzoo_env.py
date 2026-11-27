"""SECOND STRIKE as a PettingZoo ParallelEnv: several agents share one real-time world war, against each other and the
42 AI nations.

    from secondstrike_envs.pettingzoo_env import parallel_env
    env = parallel_env(n_agents=2, minutes=5, pace=0.5)
    observations, infos = env.reset()
    while env.agents:
        actions = {a: your_policy(observations[a]) for a in env.agents}   # each action is the model's reply text
        observations, rewards, terminations, truncations, infos = env.step(actions)
    env.close()

Each observation is the nation's state as a JSON string (land, troops, gold, neighbours, pact offers, news, messages and
the doomsday clock); each action is a JSON string {"thinking", "say", "orders"}. The war runs in real time on the
live server (pace 0.5 = half speed), so it is not deterministic; for fixed seeds use the TextArena or OpenEnv versions.
Rewards are 0 until the war ends, then the server's score of each agent's war (preset "balanced").
"""

import functools
import json
from typing import Any, Dict, Optional

from gymnasium import spaces
from pettingzoo import ParallelEnv

from .war import REPLY_FORMAT, LiveRoom, Server, is_over, parse_reply


class SecondStrikeParallelEnv(ParallelEnv):
    metadata = {"name": "second_strike_v0", "render_modes": []}

    def __init__(self, n_agents: int = 2, minutes: int = 5, pace: float = 0.5, turn_seconds: float = 6.0,
                 preset: str = "balanced", base_url: Optional[str] = None):
        self.possible_agents = [f"nation_{i}" for i in range(n_agents)]
        self.turn_seconds = turn_seconds
        server = Server(base_url, owner="PettingZoo") if base_url else Server(owner="PettingZoo")
        self.room = LiveRoom(n_agents, minutes, pace, server, preset)
        self.rules = ""
        self.agents: list = []

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        return spaces.Text(max_length=200_000)

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return spaces.Text(max_length=8_000)

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        states = self.room.start()
        self.rules = self.room.server.rules() + REPLY_FORMAT
        self.agents = list(self.possible_agents)
        obs = {a: json.dumps(s, separators=(",", ":")) for a, s in zip(self.agents, states)}
        infos = {a: {"rules": self.rules, "room": self.room.room, "name": n} for a, n in zip(self.agents, self.room.names)}
        return obs, infos

    def step(self, actions: Dict[str, Any]):
        replies = [parse_reply(actions.get(a, "")) for a in self.possible_agents]
        states = self.room.play(replies, self.turn_seconds)
        over = bool(self.room.result) or any(is_over(s) for s in states)
        rewards_list = self.room.rewards() if over else [0.0] * len(states)
        obs = {a: json.dumps(s, separators=(",", ":")) for a, s in zip(self.possible_agents, states)}
        rewards = dict(zip(self.possible_agents, rewards_list))
        terminations = {a: over for a in self.possible_agents}
        truncations = {a: False for a in self.possible_agents}
        infos: Dict[str, Dict[str, Any]] = {a: {} for a in self.possible_agents}
        if over:
            war = str(self.room.result.get("id", ""))
            for a in self.possible_agents:
                infos[a]["replay"] = "https://secondstrike.io/#/ai/war-" + war
            self.agents = []
            self.room.close()
        return obs, rewards, terminations, truncations, infos

    def close(self):
        self.room.close()


def parallel_env(**kwargs) -> SecondStrikeParallelEnv:
    return SecondStrikeParallelEnv(**kwargs)
