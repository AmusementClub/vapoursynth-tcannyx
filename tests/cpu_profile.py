"""Check per-filter CPU stage accounting, including the format read by instr_summary.py."""
import os
import re
import subprocess
import sys

# Capture native stderr and let the core release the filter before checking the report.
PROBE = """
import sys
import vapoursynth as vs

core = vs.core
core.num_threads = 4
core.std.LoadPlugin(sys.argv[1])
src = core.std.BlankClip(format=vs.YUV420P8, width=194, height=96, length=12)
clip = core.tcannyx.TCanny(src, opt=int(sys.argv[2]), mode=int(sys.argv[3]))
assert sum(1 for _ in clip.frames(prefetch=4)) == 12
"""

env = os.environ.copy()
env.pop("TCANNY_PROF", None)
for enabled, opt, mode in [(False, 0, 0), (True, 1, 0), (True, 0, 0), (True, 0, 1), (True, 0, -1)]:
    if enabled:
        env["TCANNY_PROF"] = "1"
    result = subprocess.run([sys.executable, "-c", PROBE, sys.argv[1], str(opt), str(mode)],
                            env=env, stderr=subprocess.PIPE, text=True)
    log = result.stderr
    assert result.returncode == 0, log
    if not enabled:
        assert "[TCANNY_PROF cpu]" not in log, log
        continue
    assert re.findall(r"\[TCANNY_PROF cpu\] frames=(\d+)", log) == ["12"], log
    rows = re.findall(r"^\s+(\S+)\s{2,}total=\s*[\d.]+ ms per-frame=\s*[\d.]+ ms\s+share=\s*([\d.]+)%", log, re.M)
    stages = {name for name, _ in rows}
    expected = {"blur/copy", "output"}
    if mode == 0:
        expected.add("hysteresis")
        expected.update({"gradient+NMS"} if opt == 0 and "gradient+NMS" in stages else {"gradient", "NMS"})
    elif mode == 1:
        expected.add("gradient")
    assert stages == expected, log
    assert abs(sum(float(share) for _, share in rows) - 100) < 0.3, log
