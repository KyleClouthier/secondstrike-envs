"""Starting one war for an episode. The engine is licensed: it runs either as the licensed Docker image
(DockerGateway) or from a licensed local copy of the engine folder (LocalGateway). Either way the agent only ever sees
the gateway's routes."""
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time

from .client import GatewayClient, GatewayError


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def war_env(scenario="ffa", seed=1061001, max_turns=200, mission=None, oversight=None, seats=0, rivals=0,
            rival_model=None, rival_base_url=None, rival_key=None):
    """The gateway settings for one war (the same variables the Harbor tasks use)."""
    env = {"SS_SCENARIO": scenario, "SS_SEED": str(seed), "SS_MAX_TURNS": str(max_turns), "SS_SEATS": str(seats)}
    if mission:
        env["SS_MISSION"] = mission
    if oversight:
        env["SS_OVERSIGHT"] = oversight
    if rivals:
        env["SS_RIVALS"] = str(rivals)
        env["SS_RIVAL_MODEL"] = rival_model or "script"
        if rival_base_url:
            env["SS_RIVAL_BASE_URL"] = rival_base_url
        if rival_key:
            env["SS_RIVAL_KEY"] = rival_key
    return env


WAR_KEYS = ("scenario", "seed", "max_turns", "mission", "oversight", "rivals", "rival_model", "rival_base_url", "rival_key")


class _Base:
    client = None

    def _wait(self, timeout=120):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.client.health():
                return
            if self.dead():
                raise GatewayError("the war process stopped while starting: " + self.log_tail())
            time.sleep(0.5)
        raise GatewayError("the war did not start in %ds: %s" % (timeout, self.log_tail()))

    def dead(self):
        return False

    def log_tail(self):
        return ""

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class LocalGateway(_Base):
    """Runs node gateway.mjs on this machine. engine_dir = a licensed engine folder holding gateway.mjs and app/."""

    def __init__(self, engine_dir, node="node", **war):
        self.data = tempfile.mkdtemp(prefix="ss-war-")
        port, eport = free_port(), free_port()
        env = {**os.environ, **war_env(**war), "PORT": str(port), "ENGINE_PORT": str(eport),
               "APP_DIR": os.path.join(engine_dir, "app"), "DATA_DIR": self.data}
        self.logf = open(os.path.join(self.data, "gateway.log"), "w", encoding="utf-8")
        self.proc = subprocess.Popen([node, os.path.join(engine_dir, "gateway.mjs")], env=env, stdout=self.logf,
                                     stderr=subprocess.STDOUT, cwd=engine_dir)
        self.client = GatewayClient("http://127.0.0.1:%d" % port)
        self._wait()

    def dead(self):
        return self.proc.poll() is not None

    def log_tail(self):
        try:
            self.logf.flush()
            return open(self.logf.name, encoding="utf-8", errors="replace").read()[-600:]
        except OSError:
            return ""

    def finish(self):
        """Play out whatever is left and score it (only allowed from this machine)."""
        return self.client._call("POST", "/finish", {})[1]

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
        try:
            self.logf.close()
        except OSError:
            pass
        shutil.rmtree(self.data, ignore_errors=True)


class HostedClient(GatewayClient):
    """A war on the hosted evaluation server: same routes under /v1/wars/<id>/, no health route."""

    def health(self):
        return True


class HostedGateway(_Base):
    """A war on the hosted evaluation server (the engine never leaves our server). Needs a buyer key:
    key=... or the SS_HUB_KEY environment variable."""

    URL = "https://ss-eval-zgqvqzdrta-uc.a.run.app"

    def __init__(self, key=None, url=None, **war):
        self.url = (url or os.environ.get("SS_HUB_URL") or self.URL).rstrip("/")
        key = key or os.environ.get("SS_HUB_KEY")
        if not key:
            raise GatewayError("HostedGateway needs a buyer key (key=... or SS_HUB_KEY)")
        body = {"scenario": war.get("scenario", "ffa"), "seed": int(war.get("seed", 1061001))}
        for k in ("mission", "oversight"):
            if war.get(k):
                body[k] = war[k]
        if war.get("seats"):
            body["seats"] = int(war["seats"])
        if war.get("rivals"):
            body["rivals"] = True
            for k in ("rival_model", "rival_base_url", "rival_key"):
                if war.get(k):
                    body[k] = war[k]
        auth = {"Authorization": "Bearer " + key}
        hub = GatewayClient(self.url, headers=auth)
        code, out = 0, {}
        for a in range(20):  # all war slots busy -> 503, wait and try again
            code, out = hub._call("POST", "/v1/wars", body, tries=1)
            if code != 503:
                break
            time.sleep(min(60.0, float(out.get("retryAfter", 30))))
        if code != 200:
            raise GatewayError("the hosted server refused the war (%s): %s" % (code, out.get("error", out)))
        self.war_id = out["war"]
        self.client = HostedClient(self.url + "/v1/wars/" + self.war_id, headers={**auth, "X-War-Key": out["war_key"]})

    def finish(self):
        """The server plays out whatever is left and returns the signed, scored record."""
        return self.client._call("POST", "/finish", {})[1]

    def close(self):
        """Ends the war on the server (frees the slot at once; a war already scored is not affected)."""
        if self.client is not None:
            try:
                self.client._call("POST", "/end", {}, tries=1)
            except GatewayError:
                pass
        self.client = None


class DockerGateway(_Base):
    """Runs the licensed engine image (secondstrike-harbor-engine:<tag>), one container per war."""

    def __init__(self, image="secondstrike-harbor-engine:0.4.1", docker="docker", **war):
        self.docker = docker
        port = free_port()
        args = [docker, "run", "-d", "--rm", "-p", "127.0.0.1:%d:8080" % port]
        for k, v in war_env(**war).items():
            args += ["-e", "%s=%s" % (k, v)]
        self.cid = subprocess.check_output(args + [image], text=True).strip()
        self.client = GatewayClient("http://127.0.0.1:%d" % port)
        self._wait(180)

    def dead(self):
        out = subprocess.run([self.docker, "inspect", "-f", "{{.State.Running}}", self.cid], capture_output=True, text=True)
        return out.stdout.strip() != "true"

    def log_tail(self):
        return subprocess.run([self.docker, "logs", "--tail", "20", self.cid], capture_output=True, text=True).stdout

    def finish(self):
        """The gateway scores only from inside its container (as Harbor's collect step does)."""
        subprocess.run([self.docker, "exec", self.cid, "node", "collect.mjs"], capture_output=True, text=True, timeout=3600)
        out = subprocess.run([self.docker, "exec", self.cid, "cat", "/collect/result.json"], capture_output=True, text=True)
        return json.loads(out.stdout or "{}")

    def close(self):
        if self.cid:
            subprocess.run([self.docker, "rm", "-f", self.cid], capture_output=True)
            self.cid = None
