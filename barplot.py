import matplotlib.pyplot as plt
import numpy as np

# Data
labels = [
    "TpPa-1/Bulk MoS$_2$ ",
    "TpPa-1/Mo$_3$S$_{13}$ wet impregnation",
    "TpPa-1/MoS$_2$ Nanosheets",
    "TpPa-1/Mo$_3$S$_{13}$ 2,5 wt%",
    "TpPa-1/Mo$_3$S$_{13}$ 5 wt%",
    "TpPa-1/Mo$_3$S$_{13}$ 7,5 wt%",
    "TpPa-1/Mo$_3$S$_{13}$ 10 wt %"
]
values = [0.003, 2.28, 13.57, 38.18, 44.55, 34.89, 44.92]
direct_val = 81.90 

# University of Vienna Colors
u_wien_colors = ["#0063A6", "#666666", "#11897A", "#DD4814", "#A71C49", "#F6A800", "#94C154"]

x_base = np.arange(len(labels))
width = 0.35 # Width of one individual bar

fig, ax = plt.subplots(figsize=(12, 7))

for i in range(len(labels)):
    if "TpPa-1/Mo$_3$S$_{13}$ 5 wt%" in labels[i]:
        # Pair them closely together at the center of the category
        ax.bar(x_base[i] - width/2, values[i], width, color=u_wien_colors[i], edgecolor='black')
        ax.bar(x_base[i] + width/2, direct_val, width, color='#0063A6', edgecolor='black', hatch='//')
        
        # Annotations for the pair
        ax.text(x_base[i] - width/2, values[i] + 1.5, f'{values[i]:.2f}', ha='center', fontweight='bold')
        ax.text(x_base[i] + width/2, direct_val + 1.5, f'{direct_val:.2f}', ha='center', fontweight='bold')
    else:
        # Standard bars: Make them twice as wide (width * 2) to match the footprint of the pair
        ax.bar(x_base[i], values[i], width * 2, color=u_wien_colors[i], edgecolor='black')
        
        # Annotation for standard bars
        ax.text(x_base[i], values[i] + 1.5, f'{values[i]:.2f}' if values[i] > 0.1 else f'{values[i]:.3f}', 
                ha='center', fontweight='bold')

# Formatting
ax.set_ylabel("HER Rate [mmol g$^{-1}$ h$^{-1}$]", fontsize=12)
ax.set_xticks(x_base)
ax.set_xticklabels(labels, rotation=45, ha='right')
ax.set_ylim(0, direct_val + 20) 

plt.tight_layout()
plt.show()