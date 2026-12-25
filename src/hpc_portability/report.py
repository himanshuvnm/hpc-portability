"""Self-contained HTML. No remote assets or scripts."""

from html import escape


def show(value):
    if isinstance(value, list):
        value = ", ".join(value) or "None detected"
    return escape(str(value) if value is not None else "—")


def table(title, items):
    rows = "".join(f"<tr><th>{key}</th><td>{show(value)}</td></tr>" for key, value in items)
    return f"<section><h2>{title}</h2><table>{rows}</table></section>"


def render(data):
    e, p, h = data["environment"], data["probe"], data["heat"]
    status = "Local checks passed" if data["ok"] else "Review failed checks"
    color = "#007265" if data["ok"] else "#af421c"
    checks = [("Temporary write", p["write"]), ("Free space", p["capacity_ok"]),
              ("Matrix product", p["matmul"]), ("Heat equation", h["ok"])]
    cards = "".join(f'<div>{label}<b>{"Pass" if passed else "Fail"}</b></div>'
                    for label, passed in checks)
    system = table("01 &nbsp; Environment", [
        ("Operating system", e["os"]), ("Architecture", e["arch"]),
        ("Python", e["python"]), ("NumPy", e["numpy"]), ("PyTorch", e["torch"]),
        ("HIP", e["hip"]), ("MPS built", e["mps_built"]), ("Scheduler hints", e["schedulers"])])
    runtime = table("02 &nbsp; Execution", [
        ("Visible devices", e["devices"]), ("Selected", p["device"]), ("Engine", p["engine"]),
        ("Build backends", e["backends"]), ("Suggested backend", p["backend"]),
        ("Collective", "Untested"), ("Free space", f'{p["free_bytes"]/2**30:.2f} GiB'),
        ("Required", f'{p["min_bytes"]:,} bytes')])

    def metric(key):
        return f"{h[key]:.4e}" if h.get(key) is not None else None

    numeric = table("03 &nbsp; Numerical verification", [
        ("Discrete mode · max absolute error", metric("max_abs")),
        ("Absolute tolerance · zero relative tolerance", metric("atol")),
        ("Continuous solution · max absolute error", metric("continuous_max_abs"))])
    tips = []
    if not p["capacity_ok"]:
        tips.append("Choose a filesystem with sufficient free space and verify your quota.")
    if not p["matmul"] or not h["ok"]:
        tips.append("Review device support and precision. Repeat the reference solve on CPU.")
    tips.append("Compare application outputs at a justified tolerance before migration. "
                "Test collectives separately for distributed jobs.")
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HPC Portability · Local audit</title>
<style>
*{{box-sizing:border-box}}body{{margin:auto;max-width:960px;padding:4vw;background:#f4f6fa;
font:16px/1.5 system-ui,sans-serif;color:#152744}}header{{background:#11233e;color:white;
padding:30px;border-radius:14px}}small{{color:#82e2d1;letter-spacing:.16em;font-weight:700}}
h1{{font:normal clamp(29px,5vw,44px) Georgia,serif;margin:18px 0 10px}}
aside,main{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin:14px 0}}
aside{{grid-template-columns:repeat(4,minmax(0,1fr))}}div,section{{border:1px solid #dae2ec;
background:white;padding:18px;border-radius:12px;break-inside:avoid}}
div,p,footer{{color:#485b72;font-size:14px}}b{{display:block;color:{color};font-size:21px}}
h2{{font-size:17px;margin:0 0 10px}}table{{width:100%;border-collapse:collapse;font-size:14px}}
td,th{{border-top:1px solid #e6ebf2;padding:7px 0;overflow-wrap:anywhere}}
th{{font-weight:400;text-align:left}}td{{text-align:right;font-family:monospace}}
footer{{margin:20px 0}}@media(max-width:700px){{main{{display:block}}section{{margin-bottom:12px}}
aside{{grid-template-columns:1fr 1fr}}}}@media print{{header,small{{color:#11233e}}}}
</style><body>
<header><small>HPC PORTABILITY &nbsp; / &nbsp; LOCAL AUDIT</small>
<h1>{status}</h1>{show(e["os"])} · {show(e["arch"])} · {show(p["device"])} &nbsp; / &nbsp; {show(data["utc"])}</header>
<aside>{cards}</aside><main>{system}{runtime}</main>{numeric}
<p>Periodic heat equation · 64 cells · 164 steps · float32 · final time 0.01.
The discrete mode sets the pass criterion. The continuous error also includes discretization.</p>
<footer><strong>Scope and next steps</strong><br>{" ".join(tips)}
This run measures neither speedup nor cluster readiness. Free space may exceed your quota.</footer>
</body></html>"""
