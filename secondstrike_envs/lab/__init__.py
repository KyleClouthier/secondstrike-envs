"""Lab-grade SECOND STRIKE: the same seeded wars as the 200 Harbor tasks, as Gymnasium (one seat) and PettingZoo
(2 to 6 of your agents in one war) environments. Lockstep and repeatable, scored per seat from the game's own record
and signed by the server. The engine stays on our server: you need a key (free trial: secondstrike.io/evals)."""
from .client import GatewayClient, GatewayError
from .gym_env import SecondStrikeEnv
from .launch import DockerGateway, HostedGateway, LocalGateway
from .pz_env import SecondStrikeParallelEnv

__all__ = ["SecondStrikeEnv", "SecondStrikeParallelEnv", "HostedGateway", "LocalGateway", "DockerGateway", "GatewayClient", "GatewayError"]
