"""Run the repository solver in float64 and visualize its error at t=0.01."""
import numpy as np
from _plot import panels, save, blue, teal, violet, gray
from examples.heat import solve

sizes = np.array([32, 64, 128, 256, 512])
errors = []
print("cells,discrete_max,pde_max")
for n in sizes:
    field, mode, exact = solve(int(n))
    errors.append(np.max(np.abs(field - exact)))
    print(f"{n},{np.max(np.abs(field-mode)):.12g},{errors[-1]:.12g}")

u, _, exact = solve(128)
x = np.arange(128) / 128
fig, (a, b, c) = panels(3, "Periodic heat equation    /    NumPy CPU    ·    float64    ·    t = 0.01")
a.set_title("(a)  Solution on 128 cells", loc="left", pad=12)
a.plot(x, exact, color=blue, label="Exact")
a.plot(x[::4], u[::4], "o", mfc="white", mec=teal, mew=1.5, label="FTCS")
a.set(ylim=(-.85, 1.1), ylabel="Temperature")
a.legend(ncol=2, loc="upper center")
b.set_title("(b)  Pointwise error", loc="left", pad=12)
err = np.abs(u - exact)*1e5
b.plot(x, err, color=violet)
b.fill_between(x, err, alpha=.09, color=violet)
b.set(ylabel="Absolute error  (×10⁻⁵)", ylim=(0, 3))
for ax in [a,b]:
    ax.set(xlim=(0,1), xlabel="Position  x", xticks=[0,.25,.5,.75,1])
c.set_title("(c)  Grid refinement", loc="left", pad=12)
c.loglog(sizes, errors, "o-", color=teal, label="Max. error")
c.loglog(sizes, errors[0]*.4*(sizes[0]/sizes)**2, "--", color=gray,
         label=r"$N^{-2}$ guide")
c.set(xlabel="Cells  N", ylabel="Maximum error")
c.set_xticks(sizes, labels=sizes)
c.minorticks_off()
c.set_xlim(24, 700)
c.legend(loc="upper right", borderaxespad=.8)
save(fig, "heat_equation_validation")
