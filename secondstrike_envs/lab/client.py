"""HTTP client for one SECOND STRIKE war (the episode gateway). Standard library only."""
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid


class GatewayError(RuntimeError):
    pass


class GatewayClient:
    """Talks to one war's gateway: rules, state, orders, result. Extra seats (SS_SEATS) use seat=<name>."""

    def __init__(self, base_url, timeout=1800, headers=None):
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        self.headers = dict(headers or {})  # hosted wars: buyer key + war key

    def _call(self, method, path, body=None, headers=None, tries=5):
        data = json.dumps(body).encode() if body is not None else None
        h = {"Content-Type": "application/json", **self.headers, **(headers or {})}
        last = None
        for a in range(tries):
            req = urllib.request.Request(self.base + path, data=data, method=method, headers=h)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return r.status, json.loads(r.read().decode() or "{}")
            except urllib.error.HTTPError as e:
                try:
                    out = json.loads(e.read().decode() or "{}")
                except ValueError:
                    out = {"error": "HTTP %d" % e.code}
                if e.code == 503 and a < tries - 1:  # still setting up
                    time.sleep(1 + a)
                    continue
                return e.code, out
            except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
                last = e
                time.sleep(1 + a)
        raise GatewayError("gateway not reachable at %s: %s" % (self.base, last))

    @staticmethod
    def _seat(seat, route):
        return route if seat is None else "/seat/%s/%s" % (urllib.parse.quote(seat), route.strip("/"))

    def health(self):
        try:
            code, _ = self._call("GET", "/health", tries=1)
            return code == 200
        except GatewayError:
            return False

    def rules(self):
        return self._call("GET", "/rules")[1]

    def seats(self):
        code, out = self._call("GET", "/seats")
        return out.get("seats", []) if code == 200 else []

    def state(self, seat=None):
        return self._call("GET", self._seat(seat, "/state"))[1]

    def orders(self, payload, seat=None):
        """payload: a list of orders, or {"orders": [...], "say": ..., "to": ..., "thinking": ...}.
        Returns (http_code, answer). 409 = the war or the seat's turns are over."""
        if isinstance(payload, list):
            payload = {"orders": payload}
        hdr = {"X-Order-Id": uuid.uuid4().hex} if seat is None else {}
        return self._call("POST", self._seat(seat, "/orders"), payload, hdr)

    def result(self):
        return self._call("GET", "/result")[1]
