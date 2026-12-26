"""Check that the campus plans of examples/campus.vx add up.

Reads the example's output on stdin. For each plan: each class's calls follow from the session
rate, each pool serves its calls on the fewest whole racks its layout allows, the racks add up
within the campus (and within the split, where the plan has one), and the plans rank as they must.
"""

import sys

RACKS, GPD = 2304, 72
MIX = [(0.5, 3.0), (0.5, 22.0)]  # (share of the sessions, calls a session) of chat and coding
SPLIT = {"game split": (460, 1844), "best on the game split": (460, 1844)}

failed = []
plans = {}
name = None
for line in sys.stdin:
    line = line.rstrip("\n")
    if line.endswith(("any layout", "TP 8 x DP 4")) or "decode racks" in line:
        name = line.split(":")[0]
        plans[name] = {"pools": []}
    elif line.startswith("sessions a second: "):
        rest = line[len("sessions a second: "):]
        plans[name]["rate"] = float(rest.split()[0])
        plans[name]["racks"] = int(rest.split("(")[1].split()[0])
    elif line.startswith("pool: "):
        f = line.split()[1:]
        plans[name]["pools"].append({
            "k": int(f[0]), "role": int(f[1]), "gpus": int(f[2]), "domains": int(f[3]),
            "rate": float(f[11]), "per_rack": int(f[12]), "racks_per": int(f[13]),
            "racks": int(f[14]), "need": float(f[15])})


def close(a, b, rel=1e-6):
    return abs(a - b) <= rel * max(abs(a), abs(b))


for name, p in plans.items():
    used = 0
    by_role = {0: 0, 1: 0, 2: 0}
    for q in p["pools"]:
        share, calls = MIX[q["k"]]
        # The printed rate has two decimals; the calls are printed in full.
        if not close(q["need"], share * calls * p["rate"], 1e-3):
            failed.append(f"{name}: class {q['k']} needs {q['need']} calls, not {share} * {calls} * {p['rate']}")
        if q["gpus"] < GPD:
            ok_place = q["per_rack"] == GPD // q["gpus"] and q["racks_per"] == 1 and q["domains"] == 1
            replicas = q["racks"] * q["per_rack"]
            fewer = (q["racks"] - 1) * q["per_rack"]
        else:
            ok_place = q["per_rack"] == 1 and q["racks_per"] == q["gpus"] // GPD and q["racks"] % q["racks_per"] == 0
            replicas = q["racks"] // q["racks_per"]
            fewer = replicas - 1
        if not ok_place:
            failed.append(f"{name}: a pool of {q['gpus']} GPUs sits {q['per_rack']} to a rack on {q['racks_per']} racks")
        if replicas * q["rate"] < q["need"] * (1 - 1e-9):
            failed.append(f"{name}: {replicas} replicas of {q['rate']} calls/s do not serve {q['need']}")
        if fewer * q["rate"] >= q["need"] * (1 + 1e-9):
            failed.append(f"{name}: a pool of class {q['k']} has more racks than it needs")
        used += q["racks"]
        by_role[q["role"]] += q["racks"]
    if used != p["racks"] or used > RACKS:
        failed.append(f"{name}: the pools take {used} racks, the plan says {p['racks']} of {RACKS}")
    if name in SPLIT:
        pre, dec = SPLIT[name]
        if by_role[0] or by_role[1] > pre or by_role[2] > dec:
            failed.append(f"{name}: {by_role} racks by role, outside the split {pre} and {dec}")

rate = {name: p["rate"] for name, p in plans.items()}
if len(rate) != 4:
    failed.append(f"expected 4 plans, read {sorted(rate)}")
else:
    order = [("best", "game"), ("best", "best on the game split"), ("game", "game split"),
             ("best on the game split", "game split")]
    for a, b in order:
        if rate[a] < rate[b] * (1 - 1e-6):
            failed.append(f"the plan '{a}' serves {rate[a]}, less than '{b}' with {rate[b]}")

for f in failed:
    print(f"FAIL: {f}")
if failed:
    sys.exit(1)
print(f"ok: the campus plans add up ({len(plans)} plans)")
