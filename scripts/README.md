# Rebuilding the numerical figures

From the root of the checkout with the toolkit installed, run

```bash
python -m pip install matplotlib
python scripts/generate_heat_equation_figure.py
python scripts/generate_scaling_figure.py
```

The scripts overwrite only their respective SVGs in figures/. They load the solver and metrics from this checkout. The heat script also prints a CSV table to standard output. The scaling script reads the two illustrative CSVs under benchmarks/. To plot independent measurements, use copies of the script and files and update the caption and baseline accordingly.

The reference plots were made with Python 3.12, NumPy 2.3.5 and Matplotlib 3.10.8. Different numerical libraries may affect the last digits. The shared style embeds glyphs as vector paths, fixes SVG identifiers and omits the generation date. Expect rendering differences across Matplotlib versions.

The banner, execution stack, portability dimensions, software architecture and migration workflow are conceptual SVG illustrations. They contain no observations or timing measurements.
