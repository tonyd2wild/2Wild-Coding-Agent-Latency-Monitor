# ⚡ Coding Agent Latency Monitor

A tiny, dependency-free live dashboard that fires **N parallel streaming coding-agent runs** at any **OpenAI-compatible** endpoint (vLLM, SGLang, llama.cpp server, TGI, …) and shows real-time **TTFT · tok/s · E2E · tokens** per run, an aggregate throughput readout, a hardware strip, and a **shareable run-summary** you can copy straight into a post.

Great for stress-testing a local rig (DGX Spark, RTX box, etc.) under concurrent agent traffic and getting honest numbers.

> Inspired by [@sonoda_mj](https://x.com/sonoda_mj)'s parallel-agent DGX Spark bench. Built to make that kind of result one click to reproduce and share.

## v2 · CALM (new)

![CORE theme, replay of an 8-agent run](docs/v2-core.png)

A second front end for the same server, at **`/v2`**. v1 stays at `/` unchanged.

| TAPE theme | Context + users sweeps |
|---|---|
| ![TAPE theme](docs/v2-tape.png) | ![Sweeps](docs/v2-sweeps.png) |

**What's new**

- **Two themes, one page.** **CORE** puts live code cards on the left and the aggregate tok/s ring on the right. **TAPE** is a wide bar tape over a grid of agent cards. Switch in the top bar or press `T`. The choice is remembered, and switching never drops a live run or a replay. `/v2a` opens CORE and `/v2b` opens TAPE.
- **Throughput tape.** Each bar covers 250 ms. The peak bar is amber with a PEAK flag, the running average is a dashed AVG line, and a green tick marks each agent's finish.
- **GPU and KV meters.** These show per-GPU utilization, power and temperature (`nvidia-smi` over SSH when `nodes.json` is set up), plus the server's KV-cache use and requests running/waiting from vLLM `/metrics`.
- **Workload picker.** The chip next to RUN (or `P`) picks one of 8 workloads: coding agents, code, math, prose, structured, narrative, JSON, or mixed. Each has 8 synthetic benchmark prompts. Run history and recordings store the workload, and the **Types** tab shows the latest run, the best run and a recent list for each one.
- **Health check and fail-fast.** The endpoint list shows up, down or wrong model. Each endpoint gets one `GET /v1/models` at most once a minute. A run that gets no first token within *Fail after* seconds stops cleanly. It reports **Endpoint down**, or **Endpoint busy** with the queue depth when the server is up but saturated.
- **Record and replay.** Every live run saves its full token timeline. Replay any run at 1.0× real time from the RIG panel or with `?replay=<id>`.
- **Film mode.** `F` or `?film=1` hides the app chrome for clean screen recordings.
- **Context sweep.** One request at growing prompt sizes (2K, 9K, 32K, 128K, then the model's max context, capped by the KV pool). It charts TTFT, prefill tok/s and decode tok/s, with a fresh nonce on every step so the prefix cache can't flatter the numbers.
- **Users sweep.** Runs 1, 2, 4, 8 and 16 parallel streams and reports aggregate tok/s, per-stream tok/s, TTFT and scaling efficiency.
- **QA badges.** Each agent's output gets a quick check: Python must parse (the server only calls `compile()` and never runs it), JSON must parse, and code or JSON truncated at *Max tok* is marked `cut`.
- **Honest peaks.** If no tokens arrive for 400 ms or more while streams are open (a browser or network stall), the peak window can't straddle that gap, so a catch-up burst can't inflate the peak. Runs that had a pause are flagged.
- **Share card.** A 1200×630 PNG of the run: model, quant chips, aggregate, peak, per agent, TTFT and the tape. It never shows hosts, IPs or ports.

![Share card](docs/v2-share-card.png)

- **Board.** A leaderboard by model and workload, with filters. Partial runs (some agents failed) are saved and flagged but kept off the board.
- **Auto-start.** An optional launchd job keeps the server up on macOS (see below).

**Run it**

```bash
python3 server.py                     # serves on :7900
# v2:  http://localhost:7900/v2       (CORE / TAPE toggle in the top bar)
#      http://localhost:7900/v2a      CORE    http://localhost:7900/v2b   TAPE
# v1:  http://localhost:7900/
```

Open **RIG** (`G`) to pick an endpoint, *Parallel* (default 8), *Max tok*, temperature, thinking and *Fail after*. Pick prompts with the chip by RUN (`P`), then press **RUN** (`R`).

| Key | Action |
|---|---|
| `R` | run |
| `K` / `Esc` | stop the run (or close RIG) |
| `P` | prompt / workload picker |
| `G` | RIG panel |
| `F` | film mode |
| `T` | switch theme (CORE / TAPE) |

**Auto-start on macOS (optional)**

Save as `~/Library/LaunchAgents/com.example.calm.plist`, edit the two paths, then run `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.example.calm.plist`.

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>com.example.calm</string>
  <key>ProgramArguments</key><array><string>/usr/bin/env</string><string>python3</string><string>server.py</string></array>
  <key>WorkingDirectory</key><string>/path/to/coding-agent-latency-monitor</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>10</integer>
  <key>StandardOutPath</key><string>/tmp/latency-monitor.log</string>
  <key>StandardErrorPath</key><string>/tmp/latency-monitor.log</string>
  <key>EnvironmentVariables</key><dict><key>PYTHONUNBUFFERED</key><string>1</string></dict>
</dict></plist>
```

- Restart: `launchctl kickstart -k gui/$(id -u)/com.example.calm`
- Stop: `launchctl bootout gui/$(id -u)/com.example.calm`
- If `runs_dir` is on an external drive, macOS privacy controls can stop a launchd job from reading or writing it. The page then warns *not saved*. Point `ProgramArguments` at a Python that has Full Disk Access, or keep `runs_dir` local.
- Fallback without launchd: `nohup python3 server.py > /tmp/latency-monitor.log 2>&1 &`

## Features

- **True parallelism** — all N runs are launched **server-side** and multiplexed back over one connection, so you're not capped by the browser's ~6-connections-per-host limit. Goes up to 32 parallel.
- **Real kill switch** — `Stop` / `🛑 KILL ALL` (and closing the tab) tell the server to slam every upstream model connection shut, so the backend **actually aborts** the requests and your GPUs stop. No runaway jobs after you hit stop.
- **Live per-run metrics** — TTFT, live tok/s, end-to-end time, token count, streaming output.
- **Hardware strip** — pulls vLLM `/metrics` (running/waiting/KV-cache) for the current endpoint during a run, and — optionally — **real per-GPU util / memory / temperature via SSH** (see `nodes.json`).
- **🖥️ Live Fleet** — an always-on, command-center-dense view of your **whole rig** at once, polled in parallel (starts on page load, not just during a run). Each device gets a compact header (name + reachable dot + jump badge) followed by **one mini-module per GPU** (GPU 0, GPU 1, … each its own card with an animated util bar, a colored temp pill, and VRAM used/total), plus system RAM. Add an optional **`"group"`** to lay several devices out together: every device sharing a group value renders as **one full-width horizontal row** of GPU modules — a multi-GPU box (e.g. a quad-3090) spreads its four GPUs across the row, while a set of single-GPU boxes (e.g. four DGX Sparks) each contribute a module tagged with the device name (`Node A · GPU0`) so you can tell them apart. Devices with no `group` render standalone as before. Devices can be **direct** (`ssh -i key user@host`) or reached through a **nested bastion** (`"jump": "jumpuser@jumphost"`): the app ssh's into the jump host, which then reaches the inner node with its own LAN access, so you only need to reach the bastion (ideal for Tailscale-gated or LAN-only cluster nodes). An optional **fabric-switch module** (RouterOS/MikroTik over SSH) shows switch/CPU temps and a dense row of active fabric ports with live Tx/Rx and link speed. Unreachable devices/GPUs/switch dim gracefully as *offline* instead of erroring. Config-driven via `fleet.json` (see below). Backed by `GET /api/fleet` (parallel SSH with short timeouts + a server-side cache so rapid polls never spam SSH; the switch is refreshed on a slow background cadence so a slow jump-host round-trip never blocks the view).
- **🧠 Live Models** — a big live card per model that's actually up, spread across one full-width row: it probes each unique preset endpoint's `/v1/models`, and for the ones responding shows the model name, endpoint host, live **requests running / waiting**, **KV-cache %** (with an animated bar), and an **up/idle status dot** (busy when there are running requests). Shows *No models running* when nothing answers. Same `/api/fleet` poll.
- **Shareable summary** — on finish/stop it computes peak aggregate, sustained avg, per-stream high/low/avg tok/s, total tokens, avg TTFT/E2E, wall time, and gives you a **📋 Copy for sharing** block.
- **Zero dependencies** — pure Python stdlib (`http.server`) + one static HTML file. Runs anywhere Python 3 does.
- **🟩 Matrix Mode** — header toggle that reskins the whole monitor Matrix-style: black everything, phosphor-green glow, digital-rain canvas falling behind your streaming agents. Persists via localStorage.
- **🎨 Art Mode** — the fun experiment: N agents each render one vertical slice of the SAME ASCII canvas (conductor pattern — every agent gets the global spec + its exact column range) and the UI stitches them live into one picture. Doubles as a surprisingly brutal *spatial-sync benchmark*: small models produce chaos, big models produce recognizable shapes. Try `a sine wave` (ink positions get precomputed) or freestyle (`a dog`, `a rocket`).

## Quick start

```bash
# 1. point it at your endpoint(s)
cp presets.example.json presets.json
$EDITOR presets.json          # label -> "base_url|model"

# 2. (optional) real GPU%/RAM/temp via SSH
cp nodes.example.json nodes.json   # simple: host-substring -> [user@host, ssh_key]
# ...or the richer fleet (per-device + jump-host + switch):
cp fleet.example.json fleet.json   # devices[] with optional "jump", plus a "switch" block

# 3. run
python3 server.py             # serves on :7900
# open http://localhost:7900/
```

Set **Parallel**, **Max tokens**, **Temp**, **Thinking**, pick an endpoint, hit **▶ Run**.

## Config

**`presets.json`** — endpoint dropdown. Each value is `"<base_url>|<model_id>"`:
```json
{ "Local vLLM (:8000)": "http://localhost:8000/v1|my-model" }
```

**`nodes.json`** (optional, simple) — powers the per-run **hardware strip** and, when `fleet.json` is absent, the **Live Fleet** view as direct-only nodes. Key is a substring of the endpoint host; value is `[user@host, ssh_key_path]` **or** `[user@host, ssh_key_path, "Display Name"]` (the 3rd element is optional and just labels the card — it defaults to the host). Needs passwordless SSH + `nvidia-smi` on each host. Omit the file and the hardware strip just uses vLLM `/metrics`.
```json
{
  "192.0.2.10": ["user@192.0.2.10", "~/.ssh/id_ed25519", "GPU Rig A"],
  "192.0.2.20": ["user@192.0.2.20", "~/.ssh/id_ed25519"]
}
```

**`fleet.json`** (optional, rich) — the config-driven **Live Fleet**: per-device GPU nodes (direct **or** via a nested bastion; optional `jump_key`/`inner_key`) plus an optional fabric switch. When present it drives the fleet view (and `nodes.json` still powers the per-run hardware strip independently). See `fleet.example.json`. Shape:
```json
{
  "ssh": { "default_key": "~/.ssh/id_ed25519" },
  "devices": [
    { "name": "GPU Rig A", "user": "youruser", "host": "192.0.2.10", "ssh_key": "~/.ssh/id_ed25519", "group": "GPU Rig A", "temp_warn": 70, "temp_hot": 84 },
    { "name": "Spark 1", "user": "youruser", "host": "192.0.2.21", "group": "DGX Sparks", "jump": "bastionuser@bastion.example.local" },
    { "name": "Spark 2", "user": "youruser", "host": "192.0.2.22", "group": "DGX Sparks" }
  ],
  "switch": {
    "name": "Fabric Switch", "user": "admin", "host": "192.0.2.254",
    "ssh_key": "~/.ssh/id_ed25519", "jump": "bastionuser@bastion.example.local",
    "ports": ["ether1", "ether2"], "temp_warn": 55, "temp_hot": 70
  }
}
```
- **`devices[]`** — `name` (card label), `user` + `host` (→ `user@host`), optional `ssh_key` (falls back to `ssh.default_key`), optional `group` (string; devices sharing a value render together as one full-width row — see Live Fleet above), optional `jump` = `"jumpuser@jumphost"` (adds `ssh -J …` ProxyJump for bastion-only boxes), optional `port`, optional `temp_warn`/`temp_hot` (°C for the GPU temp pills). Each device renders **one module per GPU**.
- **`switch`** (omit to hide) — a RouterOS/MikroTik device polled READ-ONLY over SSH (`/system health print`, `/system resource print`, `/interface print stats`, `/interface ethernet monitor`). Supports the same `ssh_key`/`jump`/`port`. `ports` lists the fabric interfaces to show (empty = auto-detect running). Returns switch/CPU temps + per-port live Tx/Rx and link speed.

**`PORT`** — the server listens on `7900` by default; override with an env var: `PORT=7905 python3 server.py`.

`presets.json`, `nodes.json`, and `fleet.json` are all **git-ignored** — keep your real hosts/keys out of the repo.

## Run history & Past Runs

Every finished run auto-saves to `runs.jsonl` — model, quant/note, cluster, parallel count, peak & sustained aggregate tok/s, per-stream high/low/avg, TTFT, E2E, total tokens, and timestamp. The **📊 Past Runs** tab renders them in a searchable, model-filterable table with a per-run throughput chart, so nothing is ever lost.

By default runs are stored next to the server. To persist them on an external drive, add a `config.json` (or set `CALM_RUNS_DIR`):
```json
{ "runs_dir": "/path/to/your/drive/coding-agent-monitor-runs" }
```
v2 also keeps `recordings/` (full replays), `sweeps.jsonl` (context/users sweeps) and `run_notes.jsonl` (corrections such as a fixed peak; the original rows are never rewritten) in the same folder. `config.json` and every data file are git-ignored.

## Notes

- The `thinking` toggle sends `chat_template_kwargs.enable_thinking` (works with models that honor it; harmless otherwise).
- Token counts use the stream's `usage.completion_tokens` when the server sends it, else a `chars/4` estimate for the live readout.
- It only ever *calls* your endpoint — no data leaves your machine except to the endpoint you configure.

## License

MIT — see [LICENSE](LICENSE).
