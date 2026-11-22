#!/usr/bin/env python3
"""Drives the kernel REPL over the emulated serial port and checks a multi-turn conversation.
usage: chat_test.py ISO [--accel "-enable-kvm -cpu host"] [--out build/transcript.txt] [--timeout 240]
Exit code 0 only if every expectation holds. Standard library only."""
import os, re, select, subprocess, sys, time

iso = sys.argv[1]
opt = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
accel = opt("--accel", "-enable-kvm -cpu host" if os.access("/dev/kvm", os.W_OK) else "-cpu max").split()
out_path = opt("--out", "build/transcript.txt")
limit = float(opt("--timeout", 240))
smp = opt("--smp", "1")

# (line to type, regex the reply must match or None, regex it must NOT match or None)
# scenarios: default (full conversation), smoke (no generation; for slow TCG), ctx (fill the context window; needs a CTX=96 ISO)
scenario = opt("--scenario", "default")
script = [
    ("Hello! What is the capital of France? Answer in one sentence.", r"Paris", None),
    ("My name is Ada and I love astronomy. Please remember my name.", r"\S", None),
    ("What is my name?", r"Ada", None),
    ("/seed 7\x7f9\r", r"seed 9\r?\n", r"you> \n"),                 # backspace + CRLF: one command, no phantom empty line
    ("Reply with the single word OK \u00e9\x7f", r"OK", None),     # UTF-8 backspace removes the whole character
    ("/temp 0.7", r"temperature 0\.700", None),
    ("/seed 42", r"seed 42", None),
    ("Write one short sentence about the Moon.", r"\S", None),
    ("/stats", r"\[stats\].*temp 0\.700 seed 42", None),
    ("/reset", r"conversation reset", None),
    ("/temp 0", r"greedy", None),
    ("What is my name?", r"\S", r"Ada"),
    ("/quit", r"bye", None),
]

if scenario == "smoke":
    script = [("/seed 3", r"seed 3", None), ("/temp 0.5", r"0\.500", None), ("/stats", r"\[stats\].*temp 0\.500 seed 3", None), ("/bogus", r"unknown", None), ("/quit", r"bye", None)]
elif scenario == "sample":
    script = [("/temp 0.7", r"0\.700", None), ("/seed 42", r"seed 42", None), ("Write two short sentences about the ocean.", r"\S", None),
              ("Now write a short sentence about mountains.", r"\S", None), ("/quit", r"bye", None)]
elif scenario == "ctx":
    long = "Tell me about the history of the Roman Empire, its emperors, its roads, its armies, and its fall."
    script = [(long, r"\S", None)] * 6 + [("/reset", r"conversation reset", None), ("Say hi.", r"\S", r"context full"), ("/quit", r"bye", None)]

cmd = ["qemu-system-x86_64", "-M", "q35", "-m", "2G", *accel, "-smp", smp, "-display", "none", "-no-reboot",
       "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04", "-serial", "stdio", "-monitor", "none", "-cdrom", iso]
p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
buf = b""
t_start = time.time()

def wait_for(pattern_end, start, what):
    """Reads until buf[start:] ends with pattern_end (or the process exits)."""
    global buf
    while not buf[start:].endswith(pattern_end):
        if time.time() - t_start > limit: raise SystemExit(f"TIMEOUT waiting for {what}\n" + buf.decode(errors="replace")[-600:])
        r, _, _ = select.select([p.stdout], [], [], 0.5)
        if r:
            d = os.read(p.stdout.fileno(), 65536)
            if not d: return False
            buf += d
        elif p.poll() is not None: return False
    return True

ok = True
if not wait_for(b"you> ", 0, "boot"): raise SystemExit("kernel exited before the first prompt:\n" + buf.decode(errors="replace")[-800:])
for i, (line, want, forbid) in enumerate(script):
    mark = len(buf)
    p.stdin.write(line.encode() + b"\n"); p.stdin.flush()
    alive = wait_for(b"you> ", mark, f"reply to {line!r}")
    reply = buf[mark:].decode(errors="replace")
    reply = reply.split("\n", 1)[1] if "\n" in reply else reply          # drop the echoed input line
    body = re.sub(r"\[stats\].*", "", reply.replace("\r", "")).replace("you> ", "").strip()
    if scenario == "ctx" and line == long and "[context full" in reply: want = None   # reaching the limit is the point
    if want and not re.search(want, reply, re.S): ok = False; print(f"FAIL turn {i} {line!r}: expected /{want}/")
    if scenario == "ctx" and line == long and "[context full" in reply: want = None   # reaching the limit is the point
    if forbid and re.search(forbid, body): ok = False; print(f"FAIL turn {i} {line!r}: must not match /{forbid}/")
    if not alive: break
text = buf.decode(errors="replace").replace("\r", "")
os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
open(out_path, "w").write(text)
try: p.wait(timeout=10)
except subprocess.TimeoutExpired: p.kill(); ok = False; print("FAIL: kernel did not exit after /quit")
# kernel replies of the greedy turns must equal tests/host_main chat (same chat.c, run as a Linux program)
host = opt("--host-prefix", "build/models/qwen3")
if scenario == "ctx":
    hit = "[context full" in text
    if not hit: ok = False
    text += f"\n[check] context limit reached and handled: {'yes' if hit else 'NO'}\n"
if scenario in ("default", "sample") and os.path.exists("build/host_main") and os.path.exists(host + ".model"):
    msgs = [t[0] for t in script if not t[0].startswith("/") and "\x7f" not in t[0]]
    msgs = msgs[:3] if scenario == "default" else msgs
    env = dict(os.environ, **({"TEMP": "700", "SEED": "42", "TOPK": "40"} if scenario == "sample" else {}))
    h = subprocess.run(["build/host_main", "chat", host + ".model", host + ".tok", *msgs], capture_output=True, text=True, env=env).stdout
    bots = lambda t: [b.strip() for b in re.findall(r"bot> (.*?)(?=\n\[stats\]|\nyou> |\Z)", t, re.S)]
    n = len(msgs); kb, hb = bots(text)[:n], bots(h)[:n]
    same = kb == hb and len(kb) == n
    if not same: ok = False
    text += f"\n[check] kernel replies == host replies for the {'first 3 (greedy)' if scenario == 'default' else 'sampled (temp 0.7, seed 42)'} turns: {'yes' if same else 'NO'}\n"
    if not same: text += f"  kernel: {kb}\n  host:   {hb}\n"
print(text)
print("CHAT TEST", "PASS" if ok else "FAIL", f"({time.time() - t_start:.0f}s)")
sys.exit(0 if ok else 1)
