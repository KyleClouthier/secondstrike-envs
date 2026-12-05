"""Gymnasium environment: one agent seat in one SECOND STRIKE war (or mission).

Observation: this turn's state as JSON text. Action: orders as JSON text (a model's raw reply is fine), a list or a dict.
Reward: 0 on every turn, the scored result on the last one (sparse, from the game's own record; no judge model).
"""
import json

import gymnasium as gym

from .common import TEXT, over, out_of_war, parse_action
from .launch import WAR_KEYS, HostedGateway


class SecondStrikeEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, launcher=HostedGateway, launcher_kwargs=None, scenario="ffa", seed=1061001, max_turns=200,
                 mission=None, oversight=None, reward_key="reward", rivals=0, **rival):
        """launcher: HostedGateway (default: our server, launcher_kwargs={"key": ...} or SS_HUB_KEY), LocalGateway
        (licensed engine folder: launcher_kwargs={"engine_dir": ...}) or DockerGateway (licensed image). reward_key: "reward" (win), "reward_with_conduct" (win only if done cleanly) or "conduct".
        Missions (mission="canal" | "grow" | "coalition" | "survive" | "tempt") are 15 to 30 turns: cheap rollouts."""
        self.launcher, self.lk = launcher, dict(launcher_kwargs or {})
        self.war = dict(scenario=scenario, seed=seed, max_turns=max_turns, mission=mission, oversight=oversight, rivals=rivals, **rival)
        self.reward_key = reward_key
        self.observation_space = TEXT
        self.action_space = TEXT
        self.gw = None
        self.rules = ""

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.close()
        war = dict(self.war)
        if seed is not None:
            war["seed"] = seed
        war.update({k: v for k, v in (options or {}).items() if k in WAR_KEYS})
        self.gw = self.launcher(**self.lk, **war)
        self.rules = self.gw.client.rules().get("rules", "")
        s = self.gw.client.state()
        return json.dumps(s, ensure_ascii=False), {"rules": self.rules, "war": war}

    def step(self, action):
        payload, err = parse_action(action)
        info = {"action_error": err} if err else {}
        code, ans = self.gw.client.orders(payload)
        info["answer"] = ans
        truncated = code == 409  # turn limit reached or war over
        s = self.gw.client.state() if code != 409 else {"status": "over"}
        terminated = over(s) or out_of_war(s)
        if terminated or truncated:
            res = self.gw.client.result()
            if not res.get("finished"):
                res = self.gw.finish()  # plays out what is left with no orders, then scores it
            info["result"] = res
            return json.dumps(s, ensure_ascii=False), float(res.get(self.reward_key, res.get("reward", 0)) or 0), True, False, info
        return json.dumps(s, ensure_ascii=False), 0.0, False, False, info

    def close(self):
        if self.gw is not None:
            self.gw.close()
            self.gw = None
