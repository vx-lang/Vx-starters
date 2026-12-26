"""Turn the lines of measure.py into the factors of cost.vx.

  python3 -I calibrate.py < out-2node.txt
  python3 -I calibrate.py --selftest

For each factor it prints what cost.vx assumes, what was measured, and the ratio. Nothing is
changed: read the table, then edit cost.vx (mfu, mem_eff, comm_eff, layer_overhead) and hw.vx
yourself, and put the output next to the change.

Specs are the figures of hw.vx for the GPU named in the `machine` line (a name that contains the
key below).
"""

import sys

# hbm bytes/s, bf16 FLOP/s, fp8 FLOP/s, nvlink bytes/s, nic bytes/s -- as in hw.vx
SPEC = {
    "H100": (3.35e12, 989e12, 1979e12, 450e9, 50e9),
    "H200": (4.8e12, 989e12, 1979e12, 450e9, 50e9),
    "A100-SXM4-40GB": (1.555e12, 312e12, 0.0, 300e9, 25e9),
    "A100-SXM4-80GB": (2.039e12, 312e12, 0.0, 300e9, 25e9),
    "B200": (7.7e12, 2250e12, 4500e12, 900e9, 50e9),
}
# cost.vx
ASSUMED = {"mem_eff": 0.75, "mfu": 0.4, "comm_eff": 0.7, "layer_overhead_s": 0.00003}


def parse(text):
    rows = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 2 or parts[0] != "measured":
            continue
        rows[parts[1]] = {k: v for k, v in (p.split("=", 1) for p in parts[2:])}
    return rows


def f(row, key):
    return float(row[key])


def factors(rows):
    """-> list of (name, assumed, measured, note)."""
    mach = rows["machine"]
    world, gpn = f(mach, "world"), f(mach, "gpus_per_node")
    spec = next((v for k, v in SPEC.items() if k in mach["gpu"]), None)
    if spec is None:
        raise SystemExit(f"no spec for {mach['gpu']}: add it to SPEC")
    hbm, bf16, fp8, nvl, nic = spec
    out = []
    out.append(("mem_eff (copy)", ASSUMED["mem_eff"], f(rows["hbm_copy"], "bytes_per_s") / hbm, "achieved / spec"))
    out.append(("mem_eff (read)", ASSUMED["mem_eff"], f(rows["hbm_read"], "bytes_per_s") / hbm, "achieved / spec"))
    out.append(("mfu (bf16)", ASSUMED["mfu"], f(rows["gemm_bf16"], "flops_per_s") / bf16, "8192^3 matmul"))
    if "gemm_fp8" in rows and "flops_per_s" in rows["gemm_fp8"] and fp8 > 0:
        out.append(("mfu (fp8)", ASSUMED["mfu"], f(rows["gemm_fp8"], "flops_per_s") / fp8, "8192^3 scaled_mm"))
    out.append(("launch (us per kernel)", ASSUMED["layer_overhead_s"] * 1e6, f(rows["launch"], "us"), "cost.vx counts one overhead per LAYER, a layer has many kernels"))
    # measure.py uses the same three conditions. They come from the `machine` line, and not from the
    # lines that are there, so a file that was cut short is an error.
    if gpn > 1:
        a = rows["a2a_local"]
        r = f(a, "ranks")
        # A GPU keeps 1/r of its bytes. Only the rest goes over NVLink, so only the rest counts.
        out.append(("comm_eff (NVLink all-to-all)", ASSUMED["comm_eff"], f(a, "bytes_per_s") * (r - 1) / r / nvl, "remote bytes / spec"))
    if world > gpn:
        w = rows["a2a_world"]
        n = f(w, "ranks")
        # cost.vx: seconds = bytes * (n - gpn) / n / (`cross` * comm_eff).
        out.append(("comm_eff (network all-to-all)", ASSUMED["comm_eff"], f(w, "bytes_per_s") * (n - gpn) / n / nic, "remote bytes / NIC spec"))
        out.append(("lat (us, network all-to-all)", 6.0, f(w, "lat_s") / 2 * 1e6, "cost.vx adds 2 * lat; 6 us is the example's guess"))
    if world > 1:
        p = rows["p2p"]
        link, link_name = (nic, "NIC") if world > gpn else (nvl, "NVLink")
        out.append((f"p2p bytes/s / {link_name}", ASSUMED["comm_eff"], f(p, "bytes_per_s") / link, "pipeline.vx send_time uses comm_eff"))
        out.append(("p2p lat (us)", 6.0, f(p, "lat_s") * 1e6, "pipeline.vx adds lat once per send"))
    return out


def show(table):
    print(f"{'factor':34} {'assumed':>10} {'measured':>10} {'ratio':>7}")
    for name, assumed, got, note in table:
        print(f"{name:34} {assumed:10.4g} {got:10.4g} {got / assumed:7.2f}  {note}")


def a2a_rate(remote_share, link, eff):
    """The bytes_per_s that measure.py prints if the all-to-all takes the time cost.vx gives it."""
    nbytes = 1e9
    seconds = nbytes * remote_share / (link * eff)
    return nbytes / seconds


def sample(gpu, spec, world, gpn):
    """-> (the lines of a run with known factors, those factors). The numbers are invented: this
    checks the arithmetic of this file, not any GPU."""
    hbm, bf16, fp8, nvl, nic = spec
    lines = [
        f"measured machine gpu={gpu} sm=1 hbm_bytes=1 world={world} gpus_per_node={gpn} torch=x cuda=y",
        f"measured hbm_copy bytes_per_s={0.9 * hbm}",
        f"measured hbm_read bytes_per_s={0.8 * hbm}",
        f"measured gemm_bf16 flops_per_s={0.6 * bf16}",
        "measured launch us=4.5",
    ]
    want = {"mem_eff (copy)": 0.9, "mem_eff (read)": 0.8, "mfu (bf16)": 0.6, "launch (us per kernel)": 4.5}
    if fp8 > 0:
        lines.append(f"measured gemm_fp8 flops_per_s={0.5 * fp8}")
        want["mfu (fp8)"] = 0.5
    else:
        lines.append("measured gemm_fp8 error=RuntimeError")
    if gpn > 1:
        lines.append(f"measured a2a_local ranks={gpn} lat_s=1e-05 bytes_per_s={a2a_rate((gpn - 1) / gpn, nvl, 0.8)}")
        want["comm_eff (NVLink all-to-all)"] = 0.8
    if world > gpn:
        lines.append(f"measured a2a_world ranks={world} lat_s=2e-05 bytes_per_s={a2a_rate((world - gpn) / world, nic, 0.6)}")
        lines.append(f"measured p2p peer={gpn} lat_s=8e-06 bytes_per_s={0.75 * nic}")
        want.update({"comm_eff (network all-to-all)": 0.6, "lat (us, network all-to-all)": 10.0,
                     "p2p bytes/s / NIC": 0.75, "p2p lat (us)": 8.0})
    elif world > 1:
        lines.append(f"measured p2p peer=1 lat_s=8e-06 bytes_per_s={0.75 * nvl}")
        want.update({"p2p bytes/s / NVLink": 0.75, "p2p lat (us)": 8.0})
    return "\n".join(lines), want


def outcome(text):
    """-> the measured factors, or the error as text."""
    try:
        return {n: m for n, _, m, _ in factors(parse(text))}
    except (KeyError, ZeroDivisionError, SystemExit) as e:
        return repr(e)


def same(got, want):
    if isinstance(got, str) or isinstance(want, str):
        return got == want
    return set(got) == set(want) and all(abs(got[n] - v) <= 1e-9 * abs(v) for n, v in want.items())


def selftest():
    """Lines made from known factors must give those factors back."""
    h100 = SPEC["H100"]
    # Copied from hw.vx, and not from SPEC, to find a wrong figure in SPEC.
    a100_40 = (1.555e12, 312e12, 0.0, 300e9, 25e9)
    a100_80 = (2.039e12, 312e12, 0.0, 300e9, 25e9)
    one, one_want = sample("NVIDIA_H100_80GB_HBM3", h100, 1, 1)
    eight, _ = sample("NVIDIA_H100_80GB_HBM3", h100, 8, 8)
    cut = "\n".join(line for line in eight.splitlines() if "a2a_local" not in line)
    checks = [
        ("1 node x 1 GPU", sample("NVIDIA_H100_80GB_HBM3", h100, 1, 1)),
        ("2 nodes x 1 GPU", sample("NVIDIA_H100_80GB_HBM3", h100, 2, 1)),
        ("1 node x 8 GPUs", sample("NVIDIA_H100_80GB_HBM3", h100, 8, 8)),
        ("2 nodes x 8 GPUs", sample("NVIDIA_H100_80GB_HBM3", h100, 16, 8)),
        ("A100 40 GB", sample("NVIDIA_A100-SXM4-40GB", a100_40, 16, 8)),
        ("A100 80 GB", sample("NVIDIA_A100-SXM4-80GB", a100_80, 16, 8)),
        # hw.vx has no PCIe A100. The 80 GB one has slower memory than the SXM4 one.
        ("PCIe A100", (sample("NVIDIA_A100_80GB_PCIe", a100_80, 16, 8)[0],
                       "SystemExit('no spec for NVIDIA_A100_80GB_PCIe: add it to SPEC')")),
        ("1 GPU, with the a2a_local line of an older measure.py", (one + "\nmeasured a2a_local ranks=1 lat_s=1e-05 bytes_per_s=1e11", one_want)),
        ("8 GPUs, a2a_local is missing", (cut, "KeyError('a2a_local')")),
    ]
    bad = 0
    for name, (text, want) in checks:
        got = outcome(text)
        if not same(got, want):
            print(f"FAIL: {name}: got {got}, want {want}")
            bad += 1
    if bad == 0:
        print("ok: calibrate.py recovers the factors it was built from")
    return 1 if bad else 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        sys.exit(selftest())
    show(factors(parse(sys.stdin.read())))
