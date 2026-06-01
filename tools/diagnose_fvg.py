import re
from pathlib import Path
from re import Match

root = Path("/Users/u000/white.worktrees/agents-diagnostic-fvg-ifvg-detection-tools")

print("=" * 80)
print("FVG/IFVG Detection Diagnostic")
print("=" * 80)

# SMCConfig
print("\n[1] SMCConfig Defaults")
print("-" * 80)
with open(root / "smc_platform/services/signal_service/smc/config.py") as f:
    for match in re.finditer(r"(\w+):\s+\w+\s*=\s*Field\(([^)]+)", f.read()):
        name = match.group(1)
        val = match.group(2).split(",")[0].strip().replace('Decimal("', "").replace('")', "")
        print(f"    {name:30s}: {val}")

# SignalEngineConfig
print("\n[2] SignalEngineConfig Defaults")
print("-" * 80)
with open(root / "smc_platform/services/signal_service/signal_engine/config.py") as f:
    for match in re.finditer(r"(\w+):\s+[\w\[].*?=\s*Field\(([^)]+)", f.read()):
        name = match.group(1)
        val = match.group(2).split(",")[0].strip().replace('Decimal("', "").replace('")', "")
        print(f"    {name:30s}: {val}")

# Triggering events
print("\n[2a] triggering_events Whitelist (default)")
print("-" * 80)
with open(root / "smc_platform/services/signal_service/signal_engine/config.py") as f:
    match_result: Match[str] | None = re.search(
        r"triggering_events:.*?\{([^}]+)\}", f.read(), re.DOTALL
    )
    if match_result:
        for evt in sorted(set(re.findall(r'"([^"]+)"', match_result.group(1)))):
            print(f"      - {evt}")

print("\n    NOTE: Unfilled FVG_BULL/FVG_BEAR excluded by default.")
print("    This means unfilled FVGs do NOT generate signals.")

# FVG Formula
print("\n[3] FVG Detection Formula")
print("-" * 80)
fvg_path = root / "smc_platform/services/signal_service/smc/detectors/fvg_detector.py"
with open(fvg_path) as f:
    lines = f.readlines()
    in_doc = False
    for line in lines[:25]:
        if '"""' in line:
            in_doc = not in_doc
        elif in_doc and line.strip():
            print("    " + line.rstrip())

# Functions
print("\n[4] FVG Detector Functions")
print("-" * 80)
with open(fvg_path) as f:
    content = f.read()
    for fn in ["detect_fvg", "create_ifvg", "check_fvg_filled", "update_fvg_fill_ratio"]:
        if f"def {fn}" in content:
            print(f"    - {fn}()")

# Event types
print("\n[5] SMC Event Types")
print("-" * 80)
with open(root / "smc_platform/services/signal_service/smc/events.py") as f:
    content = f.read()
    for cls in ["BullishFVGEvent", "BearishFVGEvent", "BullishIFVGEvent", "BearishIFVGEvent"]:
        if f"class {cls}" in content:
            print(f"    - {cls}")

print("\n[6] Key Insight: FVG vs IFVG")
print("-" * 80)
print("    BullishFVGEvent : gap detected when Low[i+1] > High[i-1]")
print("    BullishIFVGEvent: gap created + already filling within same candle")
print("    (IFVG = Incomplete FVG = already partially filled at detection)")

print("\n" + "=" * 80)
print("Done.")
print("=" * 80)
