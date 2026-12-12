"""Tiny progress dashboard for mem-search-agent runs on a Spark. Standard library only.

Serves on 127.0.0.1 only; open it from your own computer through an SSH tunnel:
    ssh -N -L 18080:127.0.0.1:18080 aim-spark03      then browse http://localhost:18080
Reads the logs of runs under ~/work (sft_trial, sft_full, ...) and never writes anything.
"""
import glob
import html
import json
import os
import re
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOME = os.path.expanduser("~")
WORK = os.path.join(HOME, "work")
DATA = os.path.join(WORK, "mem-search-agent", "data")
PORT = int(os.environ.get("DASH_PORT", "18080"))
# USD per million tokens (input, output), from the Claude API price list.
PRICES = {"claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50), "claude-opus-5-5": (4.0, 20.0)}
BUDGET = float(os.environ.get("DASH_BUDGET", "90"))


def read(path, tail_bytes=None):
    try:
        with open(path, "rb") as f:
            if tail_bytes:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - tail_bytes))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def count_lines(path):
    try:
        with open(path, "rb") as f:
            return sum(1 for _ in f)
    except OSError:
        return None


def run_dirs():
    dirs = [d for d in glob.glob(os.path.join(WORK, "sft_*")) + glob.glob(os.path.join(WORK, "run_*")) if os.path.isdir(d)]
    return sorted(dirs, key=os.path.getmtime, reverse=True)


def last_progress(text):
    """Last tqdm progress bar in a log, e.g. 'pass-rate: 42% 334/800 [02:47<03:20]'."""
    bars = re.findall(r"([\w\- ]{0,30}):\s*(\d+)%\|[^|]*\|\s*(\d+)/(\d+)\s*\[([^\]]*)\]", text)
    if not bars:
        return None
    name, pct, done, total, timing = bars[-1]
    return {"name": name.strip(), "pct": int(pct), "done": int(done), "total": int(total), "timing": timing}


def usage(run_dir):
    """Claude token usage: live per-request log if present, else the totals printed at the end of each teacher run."""
    totals = {}
    for path in glob.glob(os.path.join(run_dir, "claude_usage*.log")):
        for line in read(path).splitlines():
            parts = line.split()
            if len(parts) == 4:
                t = totals.setdefault(parts[1], [0, 0, 0])
                t[0] += 1
                t[1] += int(parts[2])
                t[2] += int(parts[3])
    if not totals:
        for path in glob.glob(os.path.join(run_dir, "*.log")):
            for m in re.finditer(r"\[claude usage\] model=(\S+) requests=(\d+) input_tokens=(\d+) output_tokens=(\d+)", read(path)):
                t = totals.setdefault(m.group(1), [0, 0, 0])
                t[0] += int(m.group(2))
                t[1] += int(m.group(3))
                t[2] += int(m.group(4))
    rows = []
    for model, (n, i, o) in totals.items():
        pi, po = PRICES.get(model, (0, 0))
        rows.append({"model": model, "requests": n, "input": i, "output": o, "usd": i / 1e6 * pi + o / 1e6 * po})
    return rows


def machine():
    mem = {}
    for line in read("/proc/meminfo").splitlines():
        k, v = line.split(":", 1)
        mem[k] = int(v.split()[0]) / 1048576
    gpu = ""
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu,power.draw", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    return {"total": mem.get("MemTotal", 0), "avail": mem.get("MemAvailable", 0), "gpu": gpu, "load": os.getloadavg()[0]}


def mem_series(run_dir, n=600):
    pts = []
    for line in read(os.path.join(run_dir, "mem.log"), tail_bytes=20000).splitlines()[-n:]:
        p = line.split()
        if len(p) == 2 and p[1].isdigit():
            pts.append(int(p[1]))
    return pts


def sparkline(values, width=560, height=70, vmax=121):
    if len(values) < 2:
        return ""
    step = width / (len(values) - 1)
    pts = " ".join(f"{i * step:.1f},{height - v / vmax * height:.1f}" for i, v in enumerate(values))
    y20 = height - 20 / vmax * height
    return (f'<svg width="{width}" height="{height}" class="spark"><line x1="0" x2="{width}" y1="{y20:.1f}" '
            f'y2="{y20:.1f}" class="limit"/><polyline points="{pts}" class="line"/></svg>')


def teacher_outcomes(text):
    out = []
    for m in re.finditer(r"kept (\d+) trajectories for (\d+) tasks -> (\S+)\s*\noutcome counts: (\{.*\})", text):
        out.append({"kept": int(m.group(1)), "tasks": int(m.group(2)), "file": os.path.basename(m.group(3)), "reasons": m.group(4)})
    return out


def snapshot():
    runs = []
    for d in run_dirs()[:3]:
        build = read(os.path.join(d, "build.log"), tail_bytes=400000)
        haiku = read(os.path.join(d, "haiku.log"), tail_bytes=400000)
        runs.append({
            "name": os.path.basename(d),
            "status": read(os.path.join(d, "status.log")).strip().splitlines()[-6:],
            "progress": last_progress(haiku) if haiku else last_progress(build),
            "filters": re.findall(r"kept (\d+)/(\d+) questions .*?pools/(\S+)_sft\.jsonl", build),
            "teacher": teacher_outcomes(build + "\n" + haiku),
            "usage": usage(d),
            "mem": mem_series(d),
            "errors": [l for l in (build + haiku).splitlines() if re.search(r"Traceback|Error:|WATCHDOG", l)][-5:],
        })
    trajs = {os.path.basename(p): count_lines(p) for p in glob.glob(os.path.join(DATA, "teacher", "*.jsonl"))}
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "machine": machine(), "runs": runs, "trajs": trajs}


CSS = """
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:24px;color:#1d1d1f;background:#fafafa;max-width:920px}
h1{font-size:20px;margin:0 0 4px} .sub{color:#666;font-size:13px;margin-bottom:18px}
.card{background:#fff;border:1px solid #e3e3e3;border-radius:10px;padding:14px 16px;margin-bottom:14px}
h2{font-size:15px;margin:0 0 10px} table{border-collapse:collapse;font-size:13px;width:100%}
td,th{padding:4px 8px;border-bottom:1px solid #eee;text-align:left} th{color:#666;font-weight:500}
.num{text-align:right;font-variant-numeric:tabular-nums} .bar{background:#eee;border-radius:6px;height:10px;overflow:hidden}
.bar>div{background:#3b6fd8;height:10px} .bad{color:#b3261e} .muted{color:#888;font-size:12px}
.kpis{display:flex;gap:24px;flex-wrap:wrap} .kpi b{display:block;font-size:20px} .kpi span{color:#666;font-size:12px}
.spark .line{fill:none;stroke:#3b6fd8;stroke-width:1.5} .spark .limit{stroke:#b3261e;stroke-dasharray:4 3}
pre{font-size:12px;background:#f4f4f4;padding:8px;border-radius:6px;white-space:pre-wrap;margin:0}
"""


def render(s):
    e = html.escape
    m = s["machine"]
    spent = sum(u["usd"] for r in s["runs"] for u in r["usage"])
    out = [f"<!doctype html><html><head><meta charset='utf-8'><meta http-equiv='refresh' content='10'>"
           f"<title>mem-search-agent</title><style>{CSS}</style></head><body>",
           "<h1>mem-search-agent 进度</h1>",
           f"<div class='sub'>aim-spark03 · {e(s['time'])} · 每 10 秒自动刷新</div>",
           "<div class='card kpis'>",
           f"<div class='kpi'><b>{m['avail']:.0f}G / {m['total']:.0f}G</b><span>可用内存（低于 20G 自动停）</span></div>",
           f"<div class='kpi'><b>{e(m['gpu'] or '-')}</b><span>GPU 利用率, 温度, 功耗</span></div>",
           f"<div class='kpi'><b>${spent:.2f}</b><span>Claude 已花费（预算 ${BUDGET:.0f}）</span></div>",
           "</div>"]
    for r in s["runs"]:
        out.append(f"<div class='card'><h2>{e(r['name'])}</h2>")
        if r["status"]:
            out.append("<pre>" + e("\n".join(r["status"])) + "</pre>")
        p = r["progress"]
        if p:
            out.append(f"<p>{e(p['name'])}：{p['done']}/{p['total']}（{p['pct']}%，{e(p['timing'])}）</p>"
                       f"<div class='bar'><div style='width:{p['pct']}%'></div></div>")
        if r["filters"]:
            out.append("<p class='muted'>基座模型筛题（留下做不稳的题）："
                       + "，".join(f"{e(n)} {k}/{t}" for k, t, n in r["filters"]) + "</p>")
        if r["teacher"]:
            out.append("<table><tr><th>教师结果文件</th><th class='num'>接受</th><th class='num'>任务</th>"
                       "<th class='num'>接受率</th><th>失败原因</th></tr>")
            for t in r["teacher"]:
                rate = t["kept"] / t["tasks"] * 100 if t["tasks"] else 0
                out.append(f"<tr><td>{e(t['file'])}</td><td class='num'>{t['kept']}</td><td class='num'>{t['tasks']}</td>"
                           f"<td class='num'>{rate:.0f}%</td><td class='muted'>{e(t['reasons'])}</td></tr>")
            out.append("</table>")
        if r["usage"]:
            out.append("<table><tr><th>模型</th><th class='num'>请求</th><th class='num'>输入 token</th>"
                       "<th class='num'>输出 token</th><th class='num'>费用</th></tr>")
            for u in r["usage"]:
                out.append(f"<tr><td>{e(u['model'])}</td><td class='num'>{u['requests']}</td><td class='num'>{u['input']:,}</td>"
                           f"<td class='num'>{u['output']:,}</td><td class='num'>${u['usd']:.2f}</td></tr>")
            out.append("</table>")
        if r["mem"]:
            out.append("<p class='muted'>可用内存（最近约 10 分钟，红线 20G）</p>" + sparkline(r["mem"]))
        if r["errors"]:
            out.append("<p class='bad'>最近的错误行</p><pre>" + e("\n".join(r["errors"])) + "</pre>")
        out.append("</div>")
    if s["trajs"]:
        out.append("<div class='card'><h2>已生成的教师轨迹</h2><table>")
        out += [f"<tr><td>{e(k)}</td><td class='num'>{v}</td></tr>" for k, v in sorted(s["trajs"].items())]
        out.append("</table></div>")
    out.append("<p class='muted'>训练开始后，训练曲线在 TensorBoard 里看（另一个端口，到时候会给链接）。"
               "原始数据：<a href='/api'>/api</a></p></body></html>")
    return "".join(out)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        s = snapshot()
        if self.path.startswith("/api"):
            body, ctype = json.dumps(s, ensure_ascii=False, indent=1).encode(), "application/json"
        else:
            body, ctype = render(s).encode(), "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
