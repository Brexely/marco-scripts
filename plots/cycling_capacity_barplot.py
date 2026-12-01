# Let's check Wiley small style guidelines or standard journal sizes for single-column (often ~85 mm width) 
# The user wants "wiley small style", which might refer to figure sizing or styling for Wiley journals (single column width ~85 mm or small column width).
# In the script provided, they used:
# fig, ax = plt.subplots(figsize=(85 * (1/25.4) * 2, 65 * (1/25.4)), dpi=300)
# But an actual single-column width in Wiley is typically 85 mm. Let's make it truly single column width (85 mm) and adjust height proportionally or follow standard Wiley single-column dimensions (e.g., width = 85 mm, height = ~60-65 mm, font sizes 7-8 pt).
# Let's refine the script to fit strict Wiley single-column dimensions and clean up styling.

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

cycles = ['Cycle 1', 'Cycle 2', 'Cycle 3', 'Cycle 4']
capacities = [2.14, 3.04, 5.60, 5.33]
theoretical_capacity = 5.50

def apply_wiley_style(ax, xlabel="Cycle", ylabel="Capacity (wt %)"):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.5)
    ax.tick_params(
        axis="both", which="both",
        top=False, right=False,
        width=0.5, length=3,
        labelsize=7,
    )
    ax.set_xlabel(xlabel, fontsize=8, fontfamily="Arial")
    ax.set_ylabel(ylabel, fontsize=8, fontfamily="Arial")
    ax.grid(False)

# Wiley single column width is typically 85 mm (~3.35 inches)
fig, ax = plt.subplots(figsize=(85 * (1/25.4), 60 * (1/25.4)), dpi=300)
fig.subplots_adjust(left=0.15, right=0.95, top=0.92, bottom=0.18)

bars = ax.bar(cycles, capacities, color="#005F83", width=0.5, label="Measured Capacity")
ax.axhline(y=theoretical_capacity, color="#D71920", linestyle="--", linewidth=1, label=f"Theoretical Max ({theoretical_capacity} wt%)")

apply_wiley_style(ax, xlabel="Cycle Number", ylabel="Desorption Capacity (wt %)")
ax.set_ylim(0, 6.5)

for bar in bars:
    height = bar.get_height()
    ax.annotate(f"{height:.2f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha='center', va='bottom', fontsize=6, fontfamily="Arial")

ax.legend(frameon=False, fontsize=6, loc='lower right')
fig.savefig('cycling_capacity_bar_chart_wiley_small.svg', dpi=600, bbox_inches='tight')
plt.close()
print("Wiley small single-column chart generated successfully.")