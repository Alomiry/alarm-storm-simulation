# Fig. 2 and Fig. 3 from the data files written by alarm_storm_sim_simple.py
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = {"HTTP": "#1B2433", "CoAP": "#E8962E"}   # navy, amber: readable in black and white
plt.rcParams.update({"font.size": 10})

# Fig. 2: network delay (dashed) and processing delay (solid)
curves = pd.read_csv("fig2_delay.csv")
tips = pd.read_csv("table3_tipping_points.csv")
fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
for ax, c in zip(axes, [1, 4, 16]):
    for p in ["HTTP", "CoAP"]:
        d = curves[(curves.protocol == p) & (curves.cores == c)]
        ax.plot(d.N, d.net, ls=(0, (4, 2.5)), color=COL[p], lw=1.7, label=f"{p} network")
        ax.plot(d.N, d.proc, "-", color=COL[p], lw=1.7, label=f"{p} processing")
        for x in tips[(tips.protocol == p) & (tips.cores == c)].tipping_point:
            ax.axvline(x, color=COL[p], lw=1, ls=":")
    ax.set(xscale="log", yscale="log", ylim=(1e-4, 1e2), xlim=(70, 1.4e6), xlabel="Alarms in the storm",
           title=f"{c} core" + ("s" if c > 1 else ""))
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Average delay (s)")
h, l = axes[0].get_legend_handles_labels()
axes[0].legend([h[i] for i in (0, 2, 1, 3)], [l[i] for i in (0, 2, 1, 3)], fontsize=8, loc="upper left", frameon=False)
fig.tight_layout(); fig.savefig("fig2_delay.png", dpi=200)

# Fig. 3: alarms missing the 20 s deadline and time to clear the storm
df = pd.read_csv("fig3_deadline.csv")
marker = {1: "o", 4: "s", 16: "^"}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
for p in ["HTTP", "CoAP"]:
    for c in [1, 4, 16]:
        d = df[(df.protocol == p) & (df.cores == c)]
        face = COL[p] if p == "HTTP" else "white"   # HTTP filled, CoAP hollow
        label = f"{p}, {c} core" + ("s" if c > 1 else "")
        axes[0].plot(d.N, d.missed_pct, "-", marker=marker[c], ms=5, lw=1.5, color=COL[p], mfc=face, label=label)
        axes[1].plot(d.N, d.clear_s, "-", marker=marker[c], ms=5, lw=1.5, color=COL[p], mfc=face)
axes[0].set(xscale="log", ylim=(-3, 103), xlabel="Alarms in the storm", ylabel="Alarms missing the 20 s deadline (%)")
axes[1].set(xscale="log", yscale="log", xlabel="Alarms in the storm", ylabel="Time to clear the storm (s)")
for ax in axes: ax.grid(alpha=0.3)
axes[0].legend(fontsize=8, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig("fig3_deadline.png", dpi=200)
