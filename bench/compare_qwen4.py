#!/usr/bin/python3 -I
"""Compare Citron with AIMD Core on Qwen4: one fresh server, every workload, one JSON result per workload.

    compare_qwen4.py SETUP.json ENGINE MODE ROUND [WORKLOAD ...]

ENGINE is citron or core, MODE is plain or draft. SETUP.json (kept outside the repository, it holds paths):
  model, draft, document, citron (its folder), probe (frame-probe script), out (results folder),
  core_args (Unsloth's own options for this model, without model, port, context, key, image part and drafter),
  draft_args (Unsloth's options for the drafter).
Both engines get the same context, messages and greedy sampling, with thinking off.
"""
import glob
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PORT, CONTEXT = 8094, 65536
LEAST_FREE_MIB = 2000


def memory():
    with open("/proc/meminfo", encoding="ascii") as file:
        fields = {line.split(":")[0]: int(line.split()[1]) // 1024 for line in file}
    gpu = sum(int(open(p, encoding="ascii").read()) for p in glob.glob("/sys/class/drm/card*/device/mem_info_*_used")
              if p.endswith(("gtt_used", "/mem_info_vram_used"))) >> 20
    return fields["MemAvailable"], gpu


class Watch(threading.Thread):
    """Samples memory twice a second and stops the server before the laptop runs out."""

    def __init__(self, server):
        super().__init__(daemon=True)
        self.server, self.low, self.gpu, self.stopped = server, 1 << 30, 0, False

    def run(self):
        while self.server.poll() is None:
            free, gpu = memory()
            self.low, self.gpu = min(self.low, free), max(self.gpu, gpu)
            if free < LEAST_FREE_MIB:
                self.stopped = True
                self.server.kill()
            time.sleep(0.5)


def post(body):
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as reply:
        return json.load(reply)


def frames(path, start, stop):
    with open(path, encoding="ascii") as file:
        rows = [tuple(map(float, line.split())) for line in file if line.endswith("\n")]
    gaps = sorted(gap for at, gap in rows if start <= at <= stop)
    if not gaps:
        return None
    usual = gaps[len(gaps) // 2]
    return {"frames": len(gaps), "usual_ms": usual, "longest_ms": gaps[-1],
            "late_percent": round(100 * sum(g > 1.5 * usual for g in gaps) / len(gaps), 2)}


def command(setup, engine, mode):
    if engine == "citron":
        args = ["bin/citron", "--listen", f"127.0.0.1:{PORT}", "--model", setup["model"], "--context-size", str(CONTEXT)]
        return args + (["--draft", setup["draft"]] if mode == "draft" else []), setup["citron"]
    args = [os.path.join(HERE, "../bin/llama-server"), "-m", setup["model"], "--port", str(PORT), "-c", str(CONTEXT)]
    args += setup["core_args"]
    return args + (["--model-draft", setup["draft"], *setup["draft_args"]] if mode == "draft" else []), None


def main(setup_file, engine, mode, round_number, *names):
    with open(setup_file, encoding="utf-8") as file:
        setup = json.load(file)
    with open(os.path.join(HERE, "workloads.json"), encoding="utf-8") as file:
        workloads = json.load(file)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))  # so that the server is stopped too
    label = f"{engine}-{mode}-{round_number}"
    base = os.path.join(setup["out"], label)
    os.makedirs(setup["out"], exist_ok=True)
    if subprocess.run(["pgrep", "-x", "llama-server"], stdout=subprocess.DEVNULL).returncode == 0:
        sys.exit("another llama-server is running: unload the model in Unsloth first")
    free_before, gpu_before = memory()
    args, folder = command(setup, engine, mode)
    with open(base + ".log", "w", encoding="utf-8") as log:
        begin = time.monotonic()
        server = subprocess.Popen(args, cwd=folder, env={**os.environ, "CITRON_ANY_GPU": "1"}, stdout=log, stderr=log)
    watch = Watch(server)
    watch.start()
    probe = None
    try:
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).close()
                break
            except OSError:
                if server.poll() is not None or time.monotonic() - begin > 180:
                    sys.exit(f"{label}: the server did not start, see {base}.log")
                time.sleep(0.25)
        common = {"temperature": 0, "seed": 0, "chat_template_kwargs": {"enable_thinking": False}}
        # Citron loads its weights here, and both engines build what they build on first use.
        post({**common, "messages": [{"role": "user", "content": "Count from one to twenty in words."}], "max_tokens": 48})
        loaded = time.monotonic() - begin
        if setup.get("probe"):
            probe = subprocess.Popen(["/usr/bin/python3", setup["probe"], "900", base + ".frames"], stderr=subprocess.DEVNULL)
            time.sleep(4)
        for name in names or workloads:
            work = dict(workloads[name])
            if work.pop("document", False):
                with open(setup["document"], encoding="utf-8") as file:
                    work["messages"] = [{"role": "user", "content": file.read() + "\n\n" + work["messages"][0]["content"]}]
            start = time.monotonic()
            reply = post({**common, **work})
            stop = time.monotonic()
            timings = reply["timings"]
            result = {
                "engine": engine, "mode": mode, "round": int(round_number), "workload": name,
                "prompt_tokens": reply["usage"]["prompt_tokens"], "tokens": reply["usage"]["completion_tokens"],
                "prompt_tok_s": round(timings["prompt_per_second"], 2), "tok_s": round(timings["predicted_per_second"], 2),
                "seconds": round(stop - start, 2),
                "drafted": timings.get("draft_n"), "accepted": timings.get("draft_n_accepted"),
                "ready_s": round(loaded, 1), "ram_used_mib": free_before - watch.low, "gpu_used_mib": watch.gpu - gpu_before,
                "lowest_free_mib": watch.low, "frames": frames(base + ".frames", start, stop) if probe else None,
                "finish": reply["choices"][0]["finish_reason"],
            }
            with open(os.path.join(setup["out"], "results.jsonl"), "a", encoding="utf-8") as file:
                file.write(json.dumps(result) + "\n")
            with open(f"{base}-{name}.json", "w", encoding="utf-8") as file:
                json.dump(reply["choices"][0]["message"], file, indent=1, ensure_ascii=False)
            print(json.dumps(result), flush=True)
    except OSError as error:
        sys.exit(f"{label}: {'stopped, memory ran low' if watch.stopped else error}")
    finally:
        if probe:
            probe.kill()
        server.send_signal(signal.SIGTERM)
        try:
            server.wait(20)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


if __name__ == "__main__":
    main(*sys.argv[1:])
