#!/usr/bin/env python3
"""Coding Agent Latency Monitor (first build 2026-07-06).

v3: REAL KILL SWITCH. All N runs are launched server-side and multiplexed over one
SSE connection (bypasses the browser 6-conn limit). /kill sets a stop flag AND slams
every upstream model connection shut, so vLLM aborts the requests instantly and the
GPUs actually stop (v1/v2 Stop only cut the browser; the server kept generating → GPUs
pinned). Also real per-node GPU%/RAM via SSH for the 3090.
"""
import json, re, urllib.request, urllib.parse, urllib.error, os, threading, queue, subprocess, time, socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.environ.get("PORT", "7900"))
HERE = os.path.dirname(os.path.abspath(__file__))

def _load_json(name, default):
    p = os.path.join(HERE, name)
    if os.path.exists(p):
        try:
            return json.load(open(p))
        except Exception:
            pass
    return default

# Endpoints: label -> "base_url|model". Put yours in presets.json (see presets.example.json).
PRESETS = _load_json("presets.json", {"Local vLLM (:8000)": "http://localhost:8000/v1|your-model-name"})
# Optional real GPU%/RAM via SSH. Each value is [user@host, ssh_key] OR
# [user@host, ssh_key, "Display Name"] (3rd element optional; defaults to the host).
# See nodes.example.json. Empty -> the hardware strip just shows vLLM /metrics.
def _parse_nodes(raw):
    """substring -> (hostspec, expanded_key, display_name). Backward-compatible with
    2-element [user@host, key] entries; ignores non-list values like a "_comment" key."""
    out = {}
    for k, v in (raw or {}).items():
        if not isinstance(v, (list, tuple)) or len(v) < 2:
            continue
        hostspec = v[0]
        key = os.path.expanduser(v[1])
        name = (v[2] if len(v) >= 3 and v[2] else hostspec.split("@")[-1])
        out[k] = (hostspec, key, name)
    return out

NODES = _parse_nodes(_load_json("nodes.json", {}))

# Agent-mode harness profiles: label -> {sys, tools, tool_result} token sizes. These model
# the REAL prefill/context weight a model carries inside an agent harness (system prompt +
# tool schemas + injected tool results) so the felt end-to-end latency is authentic. Content
# is generic filler — prefill cost depends on token COUNT, not text — so nothing proprietary
# is needed or shipped. Override with harness-profiles.json (see harness-profiles.example.json).
HARNESS = _load_json("harness-profiles.json", {
    "Bare endpoint (control)": {"sys": 0, "tools": 0, "tool_result": 0},
    "Light agent (~4k ctx)":   {"sys": 2500, "tools": 1200, "tool_result": 300},
    "Standard agent (~12k ctx)": {"sys": 7000, "tools": 4500, "tool_result": 700},
    "Supervisor (~26k ctx)":   {"sys": 16000, "tools": 8500, "tool_result": 1400},
    "Heavy agent (~46k ctx)":  {"sys": 30000, "tools": 14000, "tool_result": 2200},
})

# Persistent run history + recordings: runs_dir from config.json (or $CALM_RUNS_DIR), e.g. an external drive
# so runs survive; default = next to the server.
_RUNS_ROOT = os.environ.get("CALM_RUNS_DIR") or _load_json("config.json", {}).get("runs_dir") or HERE
RUNS_DIR = _RUNS_ROOT if os.path.isdir(os.path.dirname(_RUNS_ROOT.rstrip("/"))) else HERE
try:
    os.makedirs(RUNS_DIR, exist_ok=True)
except Exception:
    RUNS_DIR = HERE
RUNS_FILE = os.path.join(RUNS_DIR, "runs.jsonl")
# v2: recorded runs (every SSE event + its arrival time) for 1.0x real-time replay. They live next to
# runs.jsonl (an external drive by default), never in the repo; recordings/ is gitignored as a fallback.
REC_DIR = os.path.join(RUNS_DIR, "recordings")
_REC_ID = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")

STOP = threading.Event()         # set by /kill -> workers bail
CONNS = []                        # live upstream responses (so /kill can slam them shut)
CLOCK = threading.Lock()
# Each /runall gets its own stop flag + upstream list, so a browser that drops ONE run (or a dead
# endpoint timing out late) can only ever stop that run. /kill still stops every run.
RUNS_LIVE = []

# ---- Endpoint health (/health): GET <ep>/models, 3 s timeout, cached. One probe per endpoint per
# HEALTH_TTL at most (some endpoints are shared, busy boxes; keep this to a whisper). Real runs also
# feed it for free: a streamed chunk proves "up" (and which model really answered), a connect error
# proves "down". ----
HEALTH_TTL = 60
HEALTH_TIMEOUT = 3
_HEALTH = {}             # endpoint -> {"up", "ms", "models", "err", "src", "ts"}
_HEALTH_SEEN = {}        # endpoint -> (model id that answered a real run, ts)
_HEALTH_INFLIGHT = {}    # endpoint -> threading.Event, set when its probe finishes
_HEALTH_LOCK = threading.Lock()


def _ep_model(val):
    parts = str(val).split("|")
    return parts[0].strip(), (parts[1].strip() if len(parts) > 1 else "")


def _health_err(e):
    """A short, host-free reason for a failed request."""
    if isinstance(e, urllib.error.HTTPError):
        return "http %d" % e.code
    r = getattr(e, "reason", e)
    s = str(r).lower()
    if isinstance(r, socket.timeout) or "timed out" in s:
        return "timeout"
    if "refused" in s:
        return "refused"
    if "unreachable" in s or "no route" in s:
        return "unreachable"
    if "nodename" in s or "not known" in s or "name resolution" in s:
        return "dns"
    if "reset" in s:
        return "reset"
    return "error"


def _model_match(expected, served):
    n = lambda x: str(x).strip().lower().rsplit("/", 1)[-1]
    e = n(expected)
    return any(n(x) == e for x in served) if e else None


def _health_probe(ep, ev):
    t0 = time.time()
    res = {"up": False, "ms": None, "models": [], "err": None, "src": "probe"}
    try:
        with urllib.request.urlopen(ep.rstrip("/") + "/models", timeout=HEALTH_TIMEOUT) as r:
            raw = r.read(512 * 1024)
        res.update(up=True, ms=int((time.time() - t0) * 1000))
        try:
            j = json.loads(raw.decode("utf-8", "ignore"))
            data = [m for m in (j.get("data") or []) if isinstance(m, dict) and m.get("id")][:8]
            res["models"] = [str(m.get("id"))[:120] for m in data]
            res["max_len"] = next((int(m["max_model_len"]) for m in data if isinstance(m.get("max_model_len"), int)), None)
            # vLLM's "root" = the weights behind a (possibly aliased) id; basename only, never a path
            res["roots"] = [str(m.get("root") or "").rstrip("/").rsplit("/", 1)[-1][:120] for m in data]
        except Exception:
            pass
    except urllib.error.HTTPError as e:
        # the server answered, it just has no model list (some shims): up, flagged in the UI
        res.update(up=True, ms=int((time.time() - t0) * 1000), err=_health_err(e))
    except Exception as e:
        res["err"] = _health_err(e)
    res["ts"] = time.time()
    with _HEALTH_LOCK:
        _HEALTH[ep] = res
        _HEALTH_INFLIGHT.pop(ep, None)
    ev.set()


def _health_note(ep, up, model=None, err=None):
    now = time.time()
    with _HEALTH_LOCK:
        if model:
            _HEALTH_SEEN[ep] = (str(model)[:120], now)
        cur = _HEALTH.get(ep)
        if up:
            if cur and cur.get("up"):
                cur["ts"] = max(cur["ts"], now)
            else:
                _HEALTH[ep] = {"up": True, "ms": None, "models": [], "err": None, "src": "run", "ts": now}
        else:
            _HEALTH[ep] = {"up": False, "ms": None, "models": [], "err": err, "src": "run", "ts": now}


def _health_snapshot(keys=None):
    """Health of every preset (or just `keys`), probing only endpoints whose result is older than
    HEALTH_TTL. Presets that share an endpoint share one probe. Never returns the endpoint itself."""
    items = [(k, v) for k, v in PRESETS.items() if keys is None or k in keys]
    waits = []
    now = time.time()
    with _HEALTH_LOCK:
        for ep in dict.fromkeys(_ep_model(v)[0] for _, v in items):
            if not ep:
                continue
            ev = _HEALTH_INFLIGHT.get(ep)
            if ev is None:
                cur = _HEALTH.get(ep)
                if cur is not None and now - cur["ts"] < HEALTH_TTL:
                    continue
                ev = threading.Event()
                _HEALTH_INFLIGHT[ep] = ev
                threading.Thread(target=_health_probe, args=(ep, ev), daemon=True).start()
            waits.append(ev)
    for ev in waits:
        ev.wait(HEALTH_TIMEOUT + 2)
    out = []
    now = time.time()
    with _HEALTH_LOCK:
        for k, v in items:
            ep, model = _ep_model(v)
            h = _HEALTH.get(ep)
            row = {"key": k, "expected": model}
            if not h:
                row["state"] = "checking"
            else:
                served = h.get("models") or []
                row.update(state="up" if h["up"] else "down", ms=h.get("ms"), err=h.get("err"),
                           served=served, roots=h.get("roots") or [], max_len=h.get("max_len"), age=int(now - h["ts"]), src=h.get("src"),
                           match=_model_match(model, served) if served else None)
            seen = _HEALTH_SEEN.get(ep)
            if seen and now - seen[1] < 6 * 3600:
                row.update(seen=seen[0], seen_match=_model_match(model, [seen[0]]))
            out.append(row)
    return {"ttl": HEALTH_TTL, "presets": out}

# ---- Live Fleet + Live Models (/api/fleet): every device + switch + every up model ----
# The rich fleet is described by a gitignored fleet.json (see fleet.example.json):
#   * per-DEVICE GPU nodes, each reached either DIRECT (ssh -i key user@host) or through
#     an SSH ProxyJump bastion (ssh -i key -J jumpuser@jumphost user@innerhost),
#   * an optional RouterOS/MikroTik SWITCH (temps + fabric ports over SSH, jump supported).
# When fleet.json is absent we fall back to the simple nodes.json entries (direct only,
# no switch) so existing setups keep their Live Fleet view. The /api/fleet response returns
# one entry per device with a per-GPU list (so the UI renders a module per GPU), a switch
# object, and the existing models list.
_FLEET_TTL = 4.0                  # cache window; fleet SSH is slow, poll gently
_FLEET_LOCK = threading.Lock()
_FLEET_CACHE = {"ts": 0.0, "data": None}
_SSH_OPTS = ["-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
             "-o", "ConnectTimeout=6", "-o", "StrictHostKeyChecking=no"]
_NVIDIA_CMD = ("nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu "
               "--format=csv,noheader,nounits; echo ---; free -g | awk '/Mem:/{print $3\"/\"$2}'")
_DEV_SSH_TIMEOUT = 12             # per-device ssh; jump-host round-trips are slow
_SW_STMT_TIMEOUT = 10             # per RouterOS statement
_SW_INTERVAL = 8.0                # switch refreshed at most this often (background, never blocks)


def _expand_key(k):
    return os.path.expanduser(k) if k else k


def _load_fleet():
    """Build (DEVICES, SWITCH) from fleet.json, or fall back to nodes.json (direct devices,
    no switch). A device is: name, hostspec(user@host), key, optional jump ("juser@jhost"),
    optional port, temp thresholds. SWITCH mirrors that plus a ports list."""
    raw = _load_json("fleet.json", None)
    if not raw:
        devices = []
        for sub, (hs, ky, nm) in NODES.items():
            devices.append({"name": nm, "host": hs.split("@")[-1], "hostspec": hs,
                            "key": ky, "jump": None, "port": None, "group": None,
                            "temp_warn": 65, "temp_hot": 80})
        return devices, None
    default_key = _expand_key((raw.get("ssh") or {}).get("default_key") or "~/.ssh/id_ed25519")
    devices = []
    for d in (raw.get("devices") or []):
        if not isinstance(d, dict) or not d.get("host") or str(d.get("name", "")).startswith("_"):
            continue
        user = d.get("user")
        host = d["host"]
        hostspec = "%s@%s" % (user, host) if user else host
        devices.append({
            "name": d.get("name") or host,
            "host": host, "hostspec": hostspec,
            "key": _expand_key(d.get("ssh_key") or default_key),
            "jump": d.get("jump"),            # "jumpuser@jumphost" -> ssh ProxyJump, or None
            "jump_key": _expand_key(d["jump_key"]) if d.get("jump_key") else None,  # separate key for the bastion hop
            "port": d.get("port"),
            "group": d.get("group"),          # optional row-grouping label (e.g. "DGX Sparks"); None = standalone
            "temp_warn": d.get("temp_warn", 65), "temp_hot": d.get("temp_hot", 80),
        })
    sw_raw = raw.get("switch")
    switch = None
    if isinstance(sw_raw, dict) and sw_raw.get("host"):
        su = sw_raw.get("user", "admin")
        switch = {
            "name": sw_raw.get("name", "Fabric Switch"),
            "host": sw_raw["host"], "hostspec": "%s@%s" % (su, sw_raw["host"]),
            "key": _expand_key(sw_raw.get("ssh_key") or default_key),
            "jump": sw_raw.get("jump"), "port": sw_raw.get("port"),
            "ports": sw_raw.get("ports") or [],   # fabric interfaces to show; [] = auto-detect running
            "temp_warn": sw_raw.get("temp_warn", 55),
            "temp_hot": sw_raw.get("temp_hot", 70),
        }
    return devices, switch


DEVICES, SWITCH = _load_fleet()


def _dev_ssh(dev, remote):
    """ssh argv for a device: identity + opts, optional -p port, optional -J ProxyJump bastion."""
    flags = ["ssh", "-i", dev["key"]] + _SSH_OPTS
    if dev.get("port"):
        flags += ["-p", str(dev["port"])]
    if dev.get("jump"):
        # NESTED bastion: ssh into the jump host (with jump_key if given, else the device key),
        # which then ssh's to the inner host using ITS OWN reachability (a jump host on the same
        # LAN as gated cluster nodes reaches them directly). The inner remote command is quoted so
        # the bastion runs it verbatim on the inner node. This is how clusters expose Tailscale-gated
        # nodes behind one reachable bastion. Optional inner_key = a key that lives ON the bastion.
        jflags = ["ssh", "-i", dev.get("jump_key") or dev["key"]] + _SSH_OPTS
        inner_i = ("-i %s " % dev["inner_key"]) if dev.get("inner_key") else ""
        inner = ("ssh -o BatchMode=yes -o ConnectTimeout=6 -o StrictHostKeyChecking=no %s%s %s"
                 % (inner_i, dev["hostspec"], json.dumps(remote)))
        return jflags + [dev["jump"], inner]
    return flags + [dev["hostspec"], remote]


def _probe_device(dev, out, i):
    """SSH one device for per-GPU util/mem/temp + RAM. Fills out[i]; leaves the pre-seeded
    offline stub on any failure so unreachable devices still render (dimmed)."""
    node = out[i]
    try:
        r = subprocess.run(_dev_ssh(dev, _NVIDIA_CMD),
                           capture_output=True, text=True, timeout=_DEV_SSH_TIMEOUT)
        gsec, _, rsec = r.stdout.partition("---")
        gpus = []
        for ln in gsec.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) == 5:
                gpus.append({"i": p[0], "util": p[1], "used": p[2], "total": p[3], "temp": p[4]})
        node["gpus"] = gpus
        node["ram"] = rsec.strip() or None
        if gpus or node["ram"]:
            node["up"] = True
    except Exception:
        pass


def _probe_model(name, ep, out):
    """Is this endpoint serving? Hit /v1/models (up check) then /metrics for load. Fills out[ep]
    only when up so callers can drop dead endpoints."""
    try:
        urllib.request.urlopen(ep.rstrip("/") + "/models", timeout=1.5).read()
    except Exception:
        return
    host = urllib.parse.urlparse(ep).hostname or ep
    m = {"name": name, "endpoint": ep, "host": host, "up": True,
         "running": None, "waiting": None, "kv": None}
    try:
        base = ep.rsplit("/v1", 1)[0]
        raw = urllib.request.urlopen(base + "/metrics", timeout=1.5).read().decode("utf-8", "ignore")
        for line in raw.splitlines():
            if line.startswith("#"):
                continue
            if "num_requests_running{" in line:
                m["running"] = float(line.rsplit(" ", 1)[-1])
            elif "num_requests_waiting{" in line:
                m["waiting"] = float(line.rsplit(" ", 1)[-1])
            elif "gpu_cache_usage_perc{" in line:
                m["kv"] = round(float(line.rsplit(" ", 1)[-1]) * 100, 1)
    except Exception:
        pass
    out[ep] = m


# ---- Optional fabric switch (RouterOS/MikroTik over SSH, ProxyJump supported). READ-ONLY. ----
# Every statement only QUERIES state (`print` / `monitor once`); nothing reconfigures anything.
# The switch is refreshed on a slow background cadence so a slow jump-host round-trip NEVER
# blocks /api/fleet; the snapshot always attaches the most recent reading.
_SW_LOCK = threading.Lock()
_SW_STATE = {"ts": 0.0, "data": None, "busy": False}
_iface_prev = {}    # port -> (ts, rx_bytes, tx_bytes) for throughput deltas
_port_rate = {}     # port -> "100Gbps" (static link rate, fetched once)


def _switch_ssh(sw, statement):
    flags = ["ssh", "-i", sw["key"]] + _SSH_OPTS
    if sw.get("port"):
        flags += ["-p", str(sw["port"])]
    if sw.get("jump"):
        flags += ["-J", sw["jump"]]
    return flags + [sw["hostspec"], statement]


def _sw_offline(sw, err=None):
    return {"name": sw["name"], "up": False, "err": err, "temp": None, "cpu_temp": None,
            "cpu_load": None, "uptime": None, "version": None, "ports": [],
            "temp_warn": sw["temp_warn"], "temp_hot": sw["temp_hot"]}


def _sw_float(v):
    try:
        return float(v)
    except Exception:
        return None


def _parse_health(text):
    """`/system health print` value rows: "  #  NAME  VALUE  TYPE"."""
    h = {}
    for line in text.splitlines():
        mm = re.match(r"\s*\d+\s+([a-z0-9\-]+)\s+([0-9.]+|ok|fail|critical|warning)\b", line)
        if mm:
            h[mm.group(1)] = mm.group(2)
    return h


def _parse_resource(text):
    """`/system resource print` "key: value" rows."""
    r = {}
    for line in text.splitlines():
        mm = re.match(r"\s*([a-z0-9\-]+):\s+(.+?)\s*$", line)
        if mm:
            r[mm.group(1)] = mm.group(2).strip()
    return r


def _parse_iface_stats(text):
    """`/interface print stats` rows -> {name: (rx_bytes, tx_bytes)}. RouterOS uses single-space
    thousands separators inside counters and 2+ spaces between columns."""
    out = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or not s[0].isdigit():
            continue
        m = re.match(r"\d+\s+(?:[A-Z]{1,3}\s+)?([A-Za-z][\w\-]*)\s+(.*)$", s)
        if not m:
            continue
        cols = re.split(r"\s{2,}", m.group(2).strip())
        vals = [int(c.replace(" ", "")) for c in cols if c.replace(" ", "").isdigit()]
        if len(vals) >= 2:
            out[m.group(1)] = (vals[0], vals[1])
    return out


def _poll_switch(sw):
    """One switch cycle: health (temps) -> resource (cpu/uptime/version) -> per-port throughput."""
    res = _sw_offline(sw)
    to = _SW_STMT_TIMEOUT
    try:
        r = subprocess.run(_switch_ssh(sw, "/system health print"),
                           capture_output=True, text=True, timeout=to)
    except Exception as e:
        res["err"] = str(e)[:140]
        return res
    if r.returncode != 0 or "NAME" not in r.stdout:
        res["err"] = (r.stderr or r.stdout or "switch unreachable").strip()[:140]
        return res
    h = _parse_health(r.stdout)
    res["up"] = True
    res["temp"] = _sw_float(h.get("switch-temperature") or h.get("board-temperature1") or h.get("temperature"))
    res["cpu_temp"] = _sw_float(h.get("cpu-temperature"))
    try:
        r = subprocess.run(_switch_ssh(sw, "/system resource print"),
                           capture_output=True, text=True, timeout=to)
        if r.returncode == 0 and "version" in r.stdout:
            rr = _parse_resource(r.stdout)
            res["cpu_load"] = rr.get("cpu-load")
            res["uptime"] = rr.get("uptime")
            v = rr.get("version")
            res["version"] = v.split(" ")[0] if v else None
    except Exception:
        pass
    try:
        r = subprocess.run(_switch_ssh(sw, "/interface print stats where running"),
                           capture_output=True, text=True, timeout=to)
        stats = _parse_iface_stats(r.stdout) if r.returncode == 0 else {}
    except Exception:
        stats = {}
    now = time.time()
    names = sw["ports"] or list(stats.keys())
    ports = []
    for p in names:
        d = stats.get(p)
        entry = {"name": p, "running": d is not None, "rx_bps": 0, "tx_bps": 0,
                 "rate": _port_rate.get(p)}
        if d:
            rx, tx = d
            prev = _iface_prev.get(p)
            if prev:
                dt = now - prev[0]
                if dt > 0:
                    entry["rx_bps"] = max(0, (rx - prev[1]) * 8 / dt)
                    entry["tx_bps"] = max(0, (tx - prev[2]) * 8 / dt)
            _iface_prev[p] = (now, rx, tx)
        ports.append(entry)
    # fetch one running port's static link rate per cycle (never hammer the switch)
    for entry in ports:
        if entry["running"] and _port_rate.get(entry["name"]) is None:
            try:
                r2 = subprocess.run(_switch_ssh(sw, "/interface ethernet monitor %s once" % entry["name"]),
                                    capture_output=True, text=True, timeout=to)
                if r2.returncode == 0:
                    rm = re.search(r"\brate:\s*([0-9A-Za-z]+)", r2.stdout)
                    if rm:
                        _port_rate[entry["name"]] = rm.group(1)
                        entry["rate"] = rm.group(1)
            except Exception:
                pass
            break
    res["ports"] = ports
    return res


def _switch_refresh_bg(sw):
    try:
        data = _poll_switch(sw)
    except Exception as e:
        data = _sw_offline(sw, str(e)[:140])
    with _SW_LOCK:
        _SW_STATE["data"] = data
        _SW_STATE["ts"] = time.time()
        _SW_STATE["busy"] = False


def _maybe_refresh_switch():
    """Return the latest switch snapshot immediately; kick a background refresh if it's due.
    Never blocks the caller (switch SSH through a bastion can take several seconds)."""
    if not SWITCH:
        return None
    now = time.time()
    with _SW_LOCK:
        if _SW_STATE["data"] is None:
            _SW_STATE["data"] = _sw_offline(SWITCH, "warming up")
        cur = _SW_STATE["data"]
        if (now - _SW_STATE["ts"]) >= _SW_INTERVAL and not _SW_STATE["busy"]:
            _SW_STATE["busy"] = True
            threading.Thread(target=_switch_refresh_bg, args=(SWITCH,), daemon=True).start()
    return cur


def _fleet_snapshot():
    """Poll ALL devices (direct or via ProxyJump) + unique preset endpoints in parallel, attach the
    latest switch reading, cached ~4s. Devices/switch that are unreachable render as offline stubs."""
    now = time.time()
    with _FLEET_LOCK:
        c = _FLEET_CACHE
        if c["data"] is not None and (now - c["ts"]) < _FLEET_TTL:
            return c["data"]
    # devices: pre-seed offline stubs so timed-out/unreachable hosts still appear (dimmed)
    dev_out = {}
    for i, dev in enumerate(DEVICES):
        dev_out[i] = {"name": dev["name"], "host": dev["host"], "gpus": [], "ram": None,
                      "up": False, "jump": bool(dev.get("jump")), "group": dev.get("group"),
                      "temp_warn": dev["temp_warn"], "temp_hot": dev["temp_hot"]}
    threads = []
    for i, dev in enumerate(DEVICES):
        t = threading.Thread(target=_probe_device, args=(dev, dev_out, i), daemon=True)
        t.start(); threads.append(t)
    # switch: non-blocking; attach whatever the background poller has (kicks a refresh if due)
    switch = _maybe_refresh_switch()
    # models: one probe per UNIQUE endpoint (split preset value on '|')
    eps = {}
    for val in PRESETS.values():
        parts = str(val).split("|")
        ep = parts[0].strip()
        if ep and ep not in eps:
            eps[ep] = (parts[1].strip() if len(parts) > 1 and parts[1].strip() else ep)
    model_out = {}
    mthreads = []
    for ep, mname in eps.items():
        t = threading.Thread(target=_probe_model, args=(mname, ep, model_out), daemon=True)
        t.start(); mthreads.append(t)
    for t in threads:
        t.join(timeout=_DEV_SSH_TIMEOUT + 2)
    for t in mthreads:
        t.join(timeout=5)
    devices = [dev_out[i] for i in range(len(DEVICES))]
    # keep "nodes" as an alias of "devices" for backward compatibility with older clients
    data = {"devices": devices, "nodes": devices, "switch": switch,
            "models": list(model_out.values()), "ts": int(now)}
    with _FLEET_LOCK:
        _FLEET_CACHE["data"] = data
        _FLEET_CACHE["ts"] = time.time()
    return data


def stream_one(idx, ep, model, prompt, mx, temp, think, q, cus=False, ctl=None):
    stop = ctl["stop"] if ctl else STOP
    conns = ctl["conns"] if ctl else CONNS
    # GLM-5.3-Flash: force thinking OFF regardless of the global toggle (2026-08-26)
    if "glm-5.3" in model.lower() or "glm53" in model.lower():
        think = False
    ctk = {"enable_thinking": think}
    # MiniMax-M3 uses its own thinking flag, not enable_thinking. Only send it to M3/MiniMax
    # endpoints (sending it to other models errors them out).
    if "minimax" in model.lower() or "m3" in model.lower():
        ctk["thinking_mode"] = "enabled" if think else "disabled"
    so = {"include_usage": True}
    if cus:
        # v2 opt-in: usage on EVERY chunk (vLLM continuous_usage_stats) so the live token count is
        # exact even when spec decode puts several tokens in one chunk. v1 never sends this.
        so["continuous_usage_stats"] = True
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": mx, "temperature": temp, "stream": True,
            "stream_options": so,
            "chat_template_kwargs": ctk}
    r = None
    first = True
    sent_p = False
    try:
        if stop.is_set():
            q.put({"run": idx, "killed": True}); return
        req = urllib.request.Request(ep.rstrip("/") + "/chat/completions",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        r = urllib.request.urlopen(req, timeout=900)
        with CLOCK:
            conns.append(r)
        for raw in r:
            if stop.is_set():
                break
            line = raw.decode("utf-8", "ignore")
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            try:
                j = json.loads(d)
            except Exception:
                continue
            m_id = None
            if first:
                first = False
                _health_note(ep, True, j.get("model"))
                if cus and j.get("model"):
                    m_id = str(j.get("model"))[:120]   # v2: which model really answered
            ch = (j.get("choices") or [{}])[0]
            _dd = ch.get("delta") or {}
            # reasoning models (M3, DS4, GLM) stream thinking in delta.reasoning with content=null;
            # count those tokens too or the monitor shows nothing during the think phase
            delta = (_dd.get("content") or "") or (_dd.get("reasoning") or "") or (_dd.get("reasoning_content") or "")
            usage = j.get("usage") or {}
            u = usage.get("completion_tokens")
            fr = ch.get("finish_reason") if cus else None
            pt = usage.get("prompt_tokens") if (cus and not sent_p) else None
            if delta or u or m_id or fr or pt:
                ev = {"run": idx, "c": delta, "u": u}
                if m_id:
                    ev["m"] = m_id
                if pt:
                    ev["p"] = pt; sent_p = True      # v2: exact prompt size (context sweep)
                if fr:
                    ev["f"] = fr                     # v2: stop vs length (quality badge)
                q.put(ev)
        q.put({"run": idx, "killed": True} if stop.is_set() else {"run": idx, "done": True})
    except Exception as e:
        if r is None and not stop.is_set() and not isinstance(e, urllib.error.HTTPError):
            _health_note(ep, False, err=_health_err(e))
        msg = str(e)
        if isinstance(e, urllib.error.HTTPError):
            try:   # the server's own reason (e.g. "model ... does not exist") beats "HTTP Error 404"
                j = json.loads(e.read(4096).decode("utf-8", "ignore"))
                em = j.get("message") or (j.get("error") or {}).get("message") if isinstance(j, dict) else None
                if em:
                    msg = "HTTP %d: %s" % (e.code, em)
            except Exception:
                pass
        q.put({"run": idx, "killed": True} if stop.is_set() else {"run": idx, "err": msg[:160]})
    finally:
        try:
            if r:
                r.close()
        except Exception:
            pass


# ---- 🤖 Agent mode: measure REAL felt end-to-end latency through a harness ----
_FILLER = ("the assistant carefully analyzes each request considers the available tools and the "
           "provided context then responds with a clear correct and well structured answer ").split()


def _filler(tokens):
    """Generic text of ~`tokens` tokens. No proprietary content — prefill cost is token-count
    based, so a size-matched generic prompt measures the identical felt latency as a real one."""
    if tokens <= 0:
        return ""
    words = max(1, int(tokens * 0.75))  # ~1.33 tokens/word for English-ish text
    return " ".join(_FILLER[i % len(_FILLER)] for i in range(words))


def _stream_turn(run, turn, ep, model, messages, cap, temp, think, q):
    """One real streaming chat call. Emits live ttft/deltas; returns timing. Captures the REAL
    prefill size (usage.prompt_tokens) and decode tokens (usage.completion_tokens)."""
    # GLM-5.3-Flash: force thinking OFF regardless of the global toggle (2026-08-26)
    if "glm-5.3" in model.lower() or "glm53" in model.lower():
        think = False
    ctk = {"enable_thinking": think}
    if "minimax" in model.lower() or "m3" in model.lower():
        ctk["thinking_mode"] = "enabled" if think else "disabled"
    body = {"model": model, "messages": messages, "max_tokens": cap, "temperature": temp,
            "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": ctk}
    res = {"ttft": None, "decode_s": 0.0, "out_tokens": 0, "in_tokens": None, "text": ""}
    r = None
    t0 = time.time()
    try:
        if STOP.is_set():
            q.put({"run": run, "turn": turn, "killed": True}); return res
        req = urllib.request.Request(ep.rstrip("/") + "/chat/completions",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        r = urllib.request.urlopen(req, timeout=900)
        with CLOCK:
            CONNS.append(r)
        first = None
        for raw in r:
            if STOP.is_set():
                break
            line = raw.decode("utf-8", "ignore")
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            try:
                j = json.loads(d)
            except Exception:
                continue
            ch = (j.get("choices") or [{}])[0]
            _dd = ch.get("delta") or {}
            delta = (_dd.get("content") or "") or (_dd.get("reasoning") or "") or (_dd.get("reasoning_content") or "")
            usage = j.get("usage") or {}
            if usage.get("completion_tokens"):
                res["out_tokens"] = usage["completion_tokens"]
            if usage.get("prompt_tokens"):
                res["in_tokens"] = usage["prompt_tokens"]
            if delta:
                if first is None:
                    first = time.time(); res["ttft"] = first - t0
                    q.put({"run": run, "turn": turn, "ttft": round(res["ttft"], 3)})
                res["text"] += delta
                q.put({"run": run, "turn": turn, "c": delta})
        if res["ttft"] is not None:
            res["decode_s"] = max(0.0, time.time() - (t0 + res["ttft"]))
        if not res["out_tokens"] and res["text"]:
            res["out_tokens"] = max(1, len(res["text"]) // 4)
    except Exception as e:
        q.put({"run": run, "turn": turn, "err": str(e)[:160]})
    finally:
        try:
            if r:
                r.close()
        except Exception:
            pass
    return res


def _agent_one(run, ep, model, prof, prompt, history, turns, tool_ms, final_max, tool_max, temp, think, q):
    """Simulate one agent servicing a request THROUGH a harness: it carries the profile's
    system+tools prefill every turn, does `turns` tool round-trips (model turn -> tool latency
    -> injected tool result), then a final answer turn. All timing is measured against the real
    endpoint, so vLLM prefix-caching applies exactly as in production. Reports true felt E2E."""
    try:
        sys_txt = _filler(prof.get("sys", 0))
        tools_txt = _filler(prof.get("tools", 0))
        system = (sys_txt + ("\n\nAVAILABLE TOOLS:\n" + tools_txt if tools_txt else "")).strip()
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        # prior conversation turns (real back-and-forth) grow the prefill each follow-up
        for h in (history or []):
            if isinstance(h, dict) and h.get("role") in ("user", "assistant") and h.get("content"):
                messages.append({"role": h["role"], "content": str(h["content"])})
        messages.append({"role": "user", "content": prompt})
        felt = 0.0; total_out = 0; decode_tps = []; final_text = ""
        total_turns = turns + 1
        for t in range(1, total_turns + 1):
            if STOP.is_set():
                q.put({"run": run, "killed": True}); return
            is_final = (t == total_turns)
            cap = final_max if is_final else tool_max
            q.put({"run": run, "turn": t, "phase": "start", "final": is_final})
            res = _stream_turn(run, t, ep, model, messages, cap, temp, think, q)
            if res["ttft"] is None and not res["text"]:
                q.put({"run": run, "killed": True} if STOP.is_set() else {"run": run, "err": "turn %d empty" % t})
                return
            turn_s = (res["ttft"] or 0) + res["decode_s"]
            felt += turn_s; total_out += res["out_tokens"]
            if res["decode_s"] > 0.05:
                decode_tps.append(res["out_tokens"] / res["decode_s"])
            q.put({"run": run, "turn": t, "phase": "turn_done", "ttft": round(res["ttft"] or 0, 3),
                   "decode_s": round(res["decode_s"], 3), "out": res["out_tokens"], "in": res["in_tokens"],
                   "tps": round(res["out_tokens"] / res["decode_s"], 1) if res["decode_s"] > 0.05 else None})
            if is_final:
                final_text = res["text"] or ""
            if not is_final:
                messages.append({"role": "assistant", "content": res["text"] or "(calling tool)"})
                if tool_ms > 0:
                    q.put({"run": run, "turn": t, "phase": "tool", "tool_ms": tool_ms})
                    time.sleep(tool_ms / 1000.0); felt += tool_ms / 1000.0
                tr = "TOOL RESULT:\n" + _filler(prof.get("tool_result", 0))
                # On the LAST tool result before the final answer turn, re-anchor to the user's
                # real question so the model answers IT (not the filler placeholder). The filler
                # stays for realistic prefill SIZE — only the tail is appended. turns>=1 is implied
                # here (t starts at 1); the 0-turns bare path never reaches this branch, so it is
                # unchanged and still answers the prompt directly.
                if t == turns:
                    tr += "\n\nWith the tool results above, now answer my original question: " + prompt
                messages.append({"role": "user", "content": tr})
        avg_tps = round(sum(decode_tps) / len(decode_tps), 1) if decode_tps else 0
        q.put({"run": run, "phase": "final", "felt_e2e": round(felt, 2), "total_out": total_out,
               "avg_decode_tps": avg_tps, "turns": total_turns, "tool_ms": tool_ms, "answer": final_text})
    except Exception as e:
        q.put({"run": run, "err": str(e)[:160]})


def _read_jsonl(path):
    rows = []
    try:
        with open(path) as f:
            for ln in f:
                ln = ln.strip()
                if ln:
                    try:
                        rows.append(json.loads(ln))
                    except Exception:
                        pass
    except FileNotFoundError:
        pass
    return rows


def _rec_list():
    """Recordings, newest first: just the small header of each file (meta + summary), not the events."""
    out = []
    try:
        names = sorted((n for n in os.listdir(REC_DIR) if n.endswith(".json")), reverse=True)[:100]
    except Exception:
        names = []
    for n in names:
        try:
            with open(os.path.join(REC_DIR, n)) as f:
                rec = json.load(f)
            out.append({"id": n[:-5], "meta": rec.get("meta", {}), "summary": rec.get("summary", {}),
                        "events": len(rec.get("events", []))})
        except Exception:
            pass
    return {"recordings": out, "store": REC_DIR}


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, ctype, body=b""):
        self.send_response(code); self.send_header("Content-Type", ctype)
        if body:
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        if u.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "index.html"), "rb") as f:
                self._send(200, "text/html; charset=utf-8", f.read())
        elif u.path in ("/v2", "/v2a", "/v2b"):
            # v2: one page, two themes (CORE / TAPE). /v2a and /v2b open it in that theme.
            with open(os.path.join(HERE, "index_v2.html"), "rb") as f:
                self._send(200, "text/html; charset=utf-8", f.read())
        elif u.path == "/rec/list":
            self._send(200, "application/json", json.dumps(_rec_list()).encode())
        elif u.path == "/rec/get":
            rid = q.get("id", [""])[0]
            p = os.path.join(REC_DIR, rid + ".json")
            if _REC_ID.match(rid) and os.path.isfile(p):
                with open(p, "rb") as f:
                    self._send(200, "application/json", f.read())
            else:
                self._send(404, "application/json", b'{"err":"no such recording"}')
        elif u.path == "/presets":
            self._send(200, "application/json", json.dumps(PRESETS).encode())
        elif u.path == "/health":
            keys = q.get("key")
            self._send(200, "application/json", json.dumps(_health_snapshot(set(keys) if keys else None)).encode())
        elif u.path == "/kill":
            STOP.set()
            n = 0
            with CLOCK:
                for r in CONNS:
                    try:
                        r.close(); n += 1
                    except Exception:
                        pass
                CONNS.clear()
                for c in RUNS_LIVE:
                    c["stop"].set()
                    for r in c["conns"]:
                        try:
                            r.close(); n += 1
                        except Exception:
                            pass
                    c["conns"].clear()
            self._send(200, "application/json", json.dumps({"ok": True, "closed": n}).encode())
        elif u.path == "/hw":
            self._hw(q.get("ep", [""])[0])
        elif u.path == "/api/fleet":
            self._send(200, "application/json", json.dumps(_fleet_snapshot()).encode())
        elif u.path == "/runall":
            self._runall(q)
        elif u.path == "/artall":
            self._artall(q)
        elif u.path == "/harness":
            self._send(200, "application/json", json.dumps(HARNESS).encode())
        elif u.path == "/agentrun":
            self._agentrun(q)
        elif u.path == "/runs":
            rows = []
            try:
                with open(RUNS_FILE) as f:
                    for ln in f:
                        ln = ln.strip()
                        if ln:
                            try:
                                rows.append(json.loads(ln))
                            except Exception:
                                pass
            except FileNotFoundError:
                pass
            rows.reverse()  # newest first
            # annotations (e.g. a peak inflated by a delivery pause) live beside runs.jsonl; rows are never rewritten
            notes = {}
            for n in _read_jsonl(os.path.join(RUNS_DIR, "run_notes.jsonl")):
                notes[(n.get("ts"), n.get("model"))] = n
            for r in rows:
                n = notes.get((r.get("ts"), r.get("model")))
                if n:
                    r["note"] = n.get("note")
                    if n.get("peak_fixed") is not None:
                        r["peak_fixed"] = n["peak_fixed"]
            self._send(200, "application/json", json.dumps({"runs": rows, "store": RUNS_FILE}).encode())
        elif u.path == "/sweeps":
            rows = _read_jsonl(os.path.join(RUNS_DIR, "sweeps.jsonl"))
            rows.reverse()
            self._send(200, "application/json", json.dumps({"sweeps": rows[:200]}).encode())
        else:
            self._send(404, "text/plain", b"nope")

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/save":
            try:
                ln = int(self.headers.get("Content-Length", 0))
                rec = json.loads(self.rfile.read(ln).decode("utf-8", "ignore"))
                with open(RUNS_FILE, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                self._send(200, "application/json", json.dumps({"ok": True, "store": RUNS_FILE}).encode())
            except Exception as e:
                self._send(200, "application/json", json.dumps({"ok": False, "err": str(e)[:140]}).encode())
        elif u.path == "/qa":
            # quality badge helper: does this Python parse? compile() only, the code is never run
            try:
                ln = int(self.headers.get("Content-Length", 0))
                if ln <= 0 or ln > 400 * 1024:
                    raise ValueError("bad size")
                req = json.loads(self.rfile.read(ln).decode("utf-8", "ignore"))
                res = {"ok": True, "err": None}
                if req.get("lang") == "py":
                    try:
                        compile(str(req.get("code", "")), "<qa>", "exec")
                    except SyntaxError as e:
                        res = {"ok": False, "err": "line %s: %s" % (e.lineno, (e.msg or "syntax error")[:80])}
                self._send(200, "application/json", json.dumps(res).encode())
            except Exception as e:
                self._send(200, "application/json", json.dumps({"ok": None, "err": str(e)[:80]}).encode())
        elif u.path == "/sweep/save":
            try:
                ln = int(self.headers.get("Content-Length", 0))
                if ln <= 0 or ln > 2 * 1024 * 1024:
                    raise ValueError("bad size")
                rec = json.loads(self.rfile.read(ln).decode("utf-8", "ignore"))
                if not isinstance(rec, dict) or rec.get("kind") not in ("ctx", "users"):
                    raise ValueError("bad sweep")
                with open(os.path.join(RUNS_DIR, "sweeps.jsonl"), "a") as f:
                    f.write(json.dumps(rec) + "\n")
                self._send(200, "application/json", json.dumps({"ok": True}).encode())
            except Exception as e:
                self._send(200, "application/json", json.dumps({"ok": False, "err": str(e)[:140]}).encode())
        elif u.path == "/rec/save":
            try:
                ln = int(self.headers.get("Content-Length", 0))
                if ln <= 0 or ln > 40 * 1024 * 1024:
                    raise ValueError("bad size")
                rec = json.loads(self.rfile.read(ln).decode("utf-8", "ignore"))
                if not isinstance(rec, dict) or not isinstance(rec.get("events"), list):
                    raise ValueError("bad recording")
                os.makedirs(REC_DIR, exist_ok=True)
                rid = time.strftime("%Y%m%d-%H%M%S") + "-" + re.sub(r"[^A-Za-z0-9]+", "-", str(rec.get("meta", {}).get("model", "run")))[:40].strip("-")
                rec["id"] = rid
                with open(os.path.join(REC_DIR, rid + ".json"), "w") as f:
                    json.dump(rec, f, separators=(",", ":"))
                self._send(200, "application/json", json.dumps({"ok": True, "id": rid}).encode())
            except Exception as e:
                self._send(200, "application/json", json.dumps({"ok": False, "err": str(e)[:140]}).encode())
        else:
            self._send(404, "text/plain", b"nope")

    def _hw(self, ep):
        out = {"running": None, "waiting": None, "gpu_cache": None, "gpus": [], "ram": None,
               # v2 extras (v1 ignores them): newer-vLLM KV %, spec-decode counters, engine token counter
               "kv": None, "spec": None, "gen_total": None}
        try:
            base = ep.rsplit("/v1", 1)[0]
            raw = urllib.request.urlopen(base + "/metrics", timeout=5).read().decode("utf-8", "ignore")
            spec = {}
            for line in raw.splitlines():
                if line.startswith("#"):
                    continue
                if line.startswith("vllm:cache_config_info{"):
                    lab = dict(re.findall(r'(\w+)="([^"]*)"', line))
                    try:
                        out["kv_block"] = int(lab.get("block_size"))
                        out["kv_blocks"] = int(lab.get("num_gpu_blocks"))
                        out["kv_pool"] = out["kv_block"] * out["kv_blocks"]   # tokens the KV cache can hold
                    except Exception:
                        pass
                elif "num_requests_running{" in line:
                    out["running"] = float(line.rsplit(" ", 1)[-1])
                elif "num_requests_waiting{" in line:
                    out["waiting"] = float(line.rsplit(" ", 1)[-1])
                elif "gpu_cache_usage_perc{" in line:
                    out["gpu_cache"] = round(float(line.rsplit(" ", 1)[-1]) * 100, 1)
                elif "kv_cache_usage_perc{" in line:
                    out["kv"] = round(float(line.rsplit(" ", 1)[-1]) * 100, 1)
                elif line.startswith("vllm:generation_tokens_total{"):
                    out["gen_total"] = float(line.rsplit(" ", 1)[-1])
                elif line.startswith("vllm:spec_decode_num_drafts_total{"):
                    spec["drafts"] = float(line.rsplit(" ", 1)[-1])
                elif line.startswith("vllm:spec_decode_num_draft_tokens_total{"):
                    spec["draft_tokens"] = float(line.rsplit(" ", 1)[-1])
                elif line.startswith("vllm:spec_decode_num_accepted_tokens_total{"):
                    spec["accepted"] = float(line.rsplit(" ", 1)[-1])
            if spec:
                out["spec"] = spec
            if out["kv"] is None:
                out["kv"] = out["gpu_cache"]
        except Exception:
            pass
        for sub, (hostspec, key, name) in NODES.items():
            if sub in ep:
                try:
                    cmd = ("nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,name "
                           "--format=csv,noheader,nounits; echo ---; free -g | awk '/Mem:/{print $3\"/\"$2}'")
                    r = subprocess.run(["ssh", "-i", key, "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
                                        "-o", "ConnectTimeout=6", "-o", "StrictHostKeyChecking=no", hostspec, cmd],
                                       capture_output=True, text=True, timeout=12)
                    gsec, _, rsec = r.stdout.partition("---")
                    for ln in gsec.strip().splitlines():
                        p = [x.strip() for x in ln.split(",")]
                        if len(p) >= 5:
                            g = {"i": p[0], "util": p[1], "used": p[2], "total": p[3], "temp": p[4]}
                            if len(p) >= 7:
                                g["power"] = p[5]
                                g["name"] = ",".join(p[6:])
                            out["gpus"].append(g)
                    out["ram"] = rsec.strip() or None
                except Exception:
                    pass
                break
        self._send(200, "application/json", json.dumps(out).encode())

    def _runall(self, q):
        ep = q.get("ep", [""])[0]; model = q.get("model", ["?"])[0]
        prompt = q.get("prompt", ["Say hi."])[0]
        # Optional mixed-prompt mode: prompts = JSON array of strings; run i (1-indexed)
        # gets prompts[(i-1) % len(prompts)]. Falls back to `prompt` when absent/invalid.
        prompts = None
        raw_prompts = q.get("prompts", [""])[0]
        if raw_prompts:
            try:
                pl = json.loads(raw_prompts)
                if isinstance(pl, list) and pl and all(isinstance(x, str) for x in pl):
                    prompts = pl
            except Exception:
                prompts = None
        mx = int(q.get("max_tokens", ["1024"])[0]); temp = float(q.get("temp", ["0.2"])[0])
        think = q.get("think", ["1"])[0] == "1"; n = max(1, min(256, int(q.get("n", ["6"])[0])))
        cus = q.get("cus", ["0"])[0] == "1"   # v2 opt-in: exact per-chunk token counts
        # v2 context sweep: prepend ~ctx tokens of generic filler, opened by a unique tag so the server's
        # prefix cache can't serve it (that would fake the prefill time)
        try:
            ctx = max(0, min(2000000, int(q.get("ctx", ["0"])[0] or 0)))
        except ValueError:
            ctx = 0
        nonce = re.sub(r"[^A-Za-z0-9]", "", q.get("nonce", [""])[0])[:24] or ("%x" % int(time.time() * 1000))
        STOP.clear()
        with CLOCK:
            CONNS.clear()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")  # the stream has no length: closing is how the browser learns it ended (else each run leaks one of its 6 sockets)
        self.close_connection = True
        self.end_headers()
        evq = queue.Queue()
        ctl = {"stop": threading.Event(), "conns": []}
        with CLOCK:
            RUNS_LIVE.append(ctl)
        for i in range(1, n + 1):
            p_i = prompts[(i - 1) % len(prompts)] if prompts else prompt
            if ctx:
                p_i = ("Context sample %s-%d. Filler text for a context-length test follows.\n\n" % (nonce, i)
                       + _ctx_filler(ctx) + "\n\nEnd of filler. Ignore it and answer this instead: " + p_i)
            threading.Thread(target=stream_one, args=(i, ep, model, p_i, mx, temp, think, evq, cus, ctl), daemon=True).start()
        done = 0
        try:
            while done < n:
                try:
                    ev = evq.get(timeout=5)
                except queue.Empty:
                    # heartbeat: an SSE comment every client skips. While a dead or stuck endpoint
                    # sends nothing, this is how a closed browser gets noticed within seconds.
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    continue
                if ev.get("done") or ev.get("err") or ev.get("killed"):
                    done += 1
                self.wfile.write(("data: " + json.dumps(ev) + "\n\n").encode())
                self.wfile.flush()
        except ConnectionError:
            # browser vanished — slam THIS run's upstream calls so GPUs don't keep churning
            # (other runs, e.g. the other side of a Compare, keep going)
            ctl["stop"].set()
            with CLOCK:
                for r in ctl["conns"]:
                    try:
                        r.close()
                    except Exception:
                        pass
                ctl["conns"].clear()
        finally:
            with CLOCK:
                if ctl in RUNS_LIVE:
                    RUNS_LIVE.remove(ctl)


_CTX_WORDS = ("river stone table window garden morning signal pattern number letter market station "
              "bridge forest silver paper engine circle orange planet winter summer valley harbor "
              "lantern meadow copper canyon violet thunder marble castle compass ladder").split()


def _ctx_filler(tokens):
    """~`tokens` tokens of plain filler (common words are ~1 token each). Generic, nothing proprietary."""
    out, k = [], 0
    for i in range(max(1, tokens)):
        out.append(_CTX_WORDS[(i * 7 + k) % len(_CTX_WORDS)])
        if i % 13 == 12:
            out[-1] += "."; k += 1
    return " ".join(out)


def _art_prompt(i, n, w, h, shape):
    """Conductor pattern: every agent imagines the SAME full canvas, renders only its column slice.
    For math shapes (wave/sine) the conductor PRECOMPUTES each column's ink row, so slices align
    perfectly even on small models."""
    import math
    x0 = (i - 1) * w // n
    x1 = i * w // n
    sw = x1 - x0
    hint = ""
    s = shape.lower()
    if "wave" in s or "sine" in s or "sin" in s:
        amp = max(1, h // 2 - 2)
        rows = [int(round(h / 2 + amp * math.sin(2 * math.pi * x / w))) for x in range(x0, x1)]
        rows = [min(h - 1, max(0, r)) for r in rows]
        table = ", ".join(f"col {c}→row {r}" for c, r in enumerate(rows))
        hint = (f" I have PRECOMPUTED your ink positions. Your slice has {sw} local columns (0..{sw-1}). "
                f"Place a '#' at exactly these (local column → row) positions, one '#' per column: {table}. "
                f"Every other character in your slice is a space. Do not add any other ink.")
    return (
        f"You are renderer {i} of {n} in a perfectly synchronized ASCII-art grid. "
        f"The GLOBAL canvas is {w} columns wide and {h} rows tall and depicts: {shape}.{hint} "
        f"Coordinate system: column 0 is the far left of the FULL canvas, row 0 is the top. "
        f"First mentally render the ENTIRE {w}x{h} picture, then output ONLY your vertical slice: "
        f"columns {x0} through {x1-1} (slice width {sw}) for ALL {h} rows, top to bottom. "
        f"Use '#' for solid ink, '~' or '.' for soft edges, and spaces for empty background. "
        f"Every other renderer imagines the exact same full picture, so your slice must line up with theirs. "
        f"OUTPUT FORMAT (strict): exactly {h} lines, each line exactly {sw} characters. "
        f"No code fences, no commentary, no blank lines before or after, nothing else."
    )


class ArtH:  # namespace holder (methods bound onto H below)
    def _artall(self, q):
        ep = q.get("ep", [""])[0]; model = q.get("model", ["?"])[0]
        shape = q.get("shape", ["a sine wave"])[0]
        w = max(20, min(240, int(q.get("w", ["120"])[0])))
        h = max(6, min(60, int(q.get("h", ["24"])[0])))
        n = max(1, min(16, int(q.get("n", ["6"])[0])))
        temp = float(q.get("temp", ["0.2"])[0])
        think = q.get("think", ["0"])[0] == "1"
        STOP.clear()
        with CLOCK:
            CONNS.clear()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")  # the stream has no length: closing is how the browser learns it ended (else each run leaks one of its 6 sockets)
        self.close_connection = True
        self.end_headers()
        evq = queue.Queue()
        for i in range(1, n + 1):
            threading.Thread(target=stream_one,
                             args=(i, ep, model, _art_prompt(i, n, w, h, shape), h * (w // n + 10) + 500, temp, think, evq),
                             daemon=True).start()
        done = 0
        try:
            while done < n:
                ev = evq.get()
                if ev.get("done") or ev.get("err") or ev.get("killed"):
                    done += 1
                self.wfile.write(("data: " + json.dumps(ev) + "\n\n").encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            STOP.set()
            with CLOCK:
                for r in CONNS:
                    try:
                        r.close()
                    except Exception:
                        pass
                CONNS.clear()


H._artall = ArtH._artall


class AgentH:  # namespace holder (methods bound onto H below)
    def _agentrun(self, q):
        ep = q.get("ep", [""])[0]; model = q.get("model", ["?"])[0]
        prompt = q.get("prompt", ["Write a function to merge two sorted lists."])[0]
        prof_name = q.get("profile", ["Standard agent (~12k ctx)"])[0]
        prof = HARNESS.get(prof_name, {"sys": 0, "tools": 0, "tool_result": 0})
        turns = max(0, min(12, int(q.get("turns", ["3"])[0])))
        tool_ms = max(0, min(10000, int(q.get("tool_ms", ["300"])[0])))
        final_max = int(q.get("max_tokens", ["512"])[0])
        tool_max = max(8, min(512, int(q.get("tool_max", ["64"])[0])))
        temp = float(q.get("temp", ["0.2"])[0]); think = q.get("think", ["0"])[0] == "1"
        n = max(1, min(256, int(q.get("n", ["1"])[0])))
        # prior conversation (for follow-up messages in the chat) — JSON [{role,content},...]
        history = []
        raw_hist = q.get("history", [""])[0]
        if raw_hist:
            try:
                hl = json.loads(raw_hist)
                if isinstance(hl, list):
                    history = hl[-40:]  # cap
            except Exception:
                history = []
        STOP.clear()
        with CLOCK:
            CONNS.clear()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")  # the stream has no length: closing is how the browser learns it ended (else each run leaks one of its 6 sockets)
        self.close_connection = True
        self.end_headers()
        evq = queue.Queue()
        for i in range(1, n + 1):
            threading.Thread(target=_agent_one,
                             args=(i, ep, model, prof, prompt, history, turns, tool_ms, final_max, tool_max, temp, think, evq),
                             daemon=True).start()
        done = 0
        try:
            while done < n:
                ev = evq.get()
                if ev.get("phase") == "final" or (("err" in ev or ev.get("killed")) and "turn" not in ev):
                    done += 1
                self.wfile.write(("data: " + json.dumps(ev) + "\n\n").encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            STOP.set()
            with CLOCK:
                for r in CONNS:
                    try:
                        r.close()
                    except Exception:
                        pass
                CONNS.clear()


H._agentrun = AgentH._agentrun

if __name__ == "__main__":
    print(f"Coding Agent Latency Monitor v3 (kill switch) on http://0.0.0.0:{PORT}/")
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
