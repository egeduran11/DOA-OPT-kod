"""F04 figure 1: confirmation results for H2, H3 (fresh synthetic instances) and H4, H5 (reserved scenario bank)."""
import glob as _glob, os, pathlib, json
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

apply_figure_style(sizes=(9, 8, 7))
OUT = pathlib.Path("research/finalization/F04_CONFIRMATION/figures"); OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv("research/finalization/F04_CONFIRMATION/F04_static_long.csv")
res = json.loads(pathlib.Path("research/finalization/F04_CONFIRMATION/F04_RESULTS.json").read_text())
REG = ["scarcity", "transition", "access"]
FOCAL, GREY = "#1f5fa8", "#9a9a9a"
rng = np.random.default_rng(0)

fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
# a: H2
ax = axs[0, 0]
vals = [(df.gap_G5 - df.gap_G4)[df.regime == r].values for r in REG]
for i, v in enumerate(vals):
    ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=6, color=FOCAL if i == 2 else GREY, alpha=0.45, linewidths=0)
    ax.plot([i - 0.28, i + 0.28], [np.mean(v)] * 2, color="black", lw=1.6)
ax.axhline(0, color="#555555", lw=0.6, ls=":")
ax.set_xticks(range(3), [f"{r}\n(n={len(v)})" for r, v in zip(REG, vals)])
ax.set_ylabel("gap(G5) − gap(G4), pp")
ax.set_title("Capacity-first loses only when access binds")
ax.margins(0.04)
panel_letter(ax, "a", dx=-0.2)
# b: H3
ax = axs[0, 1]
d = (df.gap_G1 - df.gap_G4).values
ax.hist(d, bins=np.arange(-2, max(d.max(), 10) + 0.5, 0.5), color=FOCAL, alpha=0.85)
ax.axvline(0, color="#555555", lw=0.6, ls=":")
h3 = res["static"]["H3"]
ax.set_xlabel("gap(G1) − gap(SABIO), pp")
ax.set_ylabel("instances")
ax.set_title(f"SABIO nearer optimum ({h3['wins_G4']}/{h3['ties']}/{h3['losses']} W/T/L)")
ax.margins(0.04)
panel_letter(ax, "b", dx=-0.2)
# c: H4
ax = axs[1, 0]
h4 = res["scen"]["H4"]; mods = ["mnl", "decay", "ca_mnl", "logistic"]
m = [h4[k]["mean_gain_pct"] for k in mods]; lo = [h4[k]["ci95"][0] for k in mods]; hi = [h4[k]["ci95"][1] for k in mods]
ax.errorbar(range(4), m, yerr=[np.subtract(m, lo), np.subtract(hi, m)], fmt="o", color=FOCAL, capsize=3, ms=5)
ax.axhline(0, color="#555555", lw=0.6, ls=":")
ax.set_xticks(range(4), ["MNL", "decay", "capacity-\nadjusted MNL", "logistic\n(unseen)"])
ax.set_ylabel("SABIO gain over G1, %")
ax.set_ylim(0, max(hi) * 1.15)
ax.set_title("SABIO gains in all 64 reserved scenarios")
panel_letter(ax, "c", dx=-0.2)
# d: H5
ax = axs[1, 1]
h5 = res["scen"]["H5"]
mods5 = ["native", "mnl", "decay", "ca_mnl", "logistic"]
r = [h5[k]["ratio"] for k in mods5]; l5 = [h5[k]["ci95"][0] for k in mods5]; u5 = [min(h5[k]["ci95"][1], 3.0) for k in mods5]
ax.errorbar(range(5), r, yerr=[np.subtract(r, l5), np.subtract(u5, r)], fmt="o", color=FOCAL, capsize=3, ms=5)
ax.axhline(1.0, color="#555555", lw=0.6, ls=":")
ax.axhline(1.05, color=GREY, lw=0.6, ls="--")
ax.text(4.45, 1.07, "threshold 1.05", fontsize=7, color="#555555", ha="right", va="bottom")
ax.set_xticks(range(5), ["sampled\nmodel", "MNL", "decay", "capacity-\nadjusted", "logistic"])
ax.set_ylabel("CV ratio (nominal / SAA)")
ax.set_ylim(0.8, 3.1)
ax.set_title("Scenario-aware training is steadier")
panel_letter(ax, "d", dx=-0.2)
fig.tight_layout()
path = OUT / "F04_fig1_static_scenario.png"
fig.savefig(path)
scratch = pathlib.Path(".cache"); scratch.mkdir(exist_ok=True)
found = render_check(fig, final_width_in=7.2, min_pt=7)
findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open(path).info.get("dpi", (0,))[0], 1) or 400
saved_w = round(Image.open(path).size[0] / saved_dpi, 2)
print(f"layout check: {saved_w} in wide (target 7.2 in);", f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
for stale in (*scratch.glob("whole.png"), *scratch.glob("crop_*.png")):
    stale.unlink(missing_ok=True)
im = Image.open(path); w = 720
im.resize((w, round(im.height * w / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items():
    Image.open(path).crop(box).save(scratch / f"crop_{letter}.png")
