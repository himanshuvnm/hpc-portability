"""Illustrate both scaling definitions with the repository's synthetic CSVs."""
import csv
from _plot import panels, save, ROOT, teal, violet, gray
from hpc_portability import scaling_table


def read(mode):
    with (ROOT / "benchmarks" / (mode + ".csv")).open(newline="") as f:
        pairs = [(int(r["workers"]), float(r["seconds"])) for r in csv.DictReader(f)]
    return scaling_table(pairs, mode)


fig, (a,b) = panels(2, "Scaling efficiency    /    Synthetic timings    ·    illustrative only")
strong, weak = read("strong"), read("weak")
x = [r["workers"] for r in strong]
a.set_title("(a)  Fixed total work", loc="left", pad=12)
a.plot(x, [p/x[0] for p in x], "--", color=gray, label="Ideal")
a.plot(x, [r["speedup"] for r in strong], "o-", color=teal, label="Strong scaling")
a.set(ylabel=f"Speedup relative to {x[0]} workers", xticks=x, xlabel="Workers")
a.legend()
b.set_title("(b)  Efficiency by scaling protocol", loc="left", pad=12)
b.axhline(100, ls="--", color=gray, lw=1.4)
for data, name, marker, color in [(strong, "Strong", "o-", teal), (weak, "Weak", "s-", violet)]:
    b.plot([r["workers"] for r in data], [100*r["efficiency"] for r in data],
           marker, mfc="white", mew=2, color=color, label=name)
b.set(xticks=sorted({r["workers"] for r in strong+weak}), xlabel="Workers",
      ylabel="Efficiency (%)")
b.legend(loc="lower left")
save(fig, "performance_scaling")
