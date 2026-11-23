"""Fig. B.4 (fig:CW_effect): mean AP over the seven BOP datasets with and without CW.

Printed at 0.8\\linewidth (259.5 pt) of the 576 pt wide figure, i.e. scale 0.45: font 18 -> 8.1 pt, 16 -> 7.2 pt.
Usage: python Code/lab/CW_plot.py   (writes cw_effect.pdf next to main.tex)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Importing necessary libraries and preparing the updated plot with transparent dotted gray horizontal lines

# Data and font sizes
methods = ['SAM6D', 'SAM6D+CW', 'MPG', 'MPG+CW', 'MPG+SG', 'MPG+SG+CW']
values = [48.0, 47.8, 48.5, 49.3, 48.4, 49.2]
text_font_size = 18
value_font_size = 16

# Plotting with horizontal dotted lines for better emphasis on levels
plt.figure(figsize=(8, 3))
bar_width = 0.20
x = np.arange(3)

# Plot bars with color, cropping lower limit to emphasize differences
plt.bar(x - bar_width/2, values[::2], width=bar_width, label='Without CW', color='#af4b91')
plt.bar(x + bar_width/2, values[1::2], width=bar_width, label='With CW', color='#41afaa')

# Adding transparent, dotted gray horizontal lines across plot
for y in np.arange(47, 50.1, 0.5):  # Spacing lines every 0.5 units
    plt.axhline(y=y, color='gray', linestyle=':', linewidth=0.75, alpha=0.5)

# Labels and titles with specified font sizes
plt.xlabel('', fontsize=text_font_size)
plt.ylabel('Mean AP', fontsize=text_font_size)
# no in-plot title (PR guide: the caption carries it)
plt.xticks(x, ['SAM6D', 'MPG', 'MPG+SG'], fontsize=text_font_size)
plt.yticks(fontsize=value_font_size)
plt.ylim(47, 50)  # Cropped lower values for emphasis

# Displaying values on top of each bar
for i, v in enumerate(values[::2]):
    plt.text(x[i] - bar_width/2, v + 0.05, f"{v:.1f}", ha='center', fontsize=value_font_size)
for i, v in enumerate(values[1::2]):
    plt.text(x[i] + bar_width/2, v + 0.05, f"{v:.1f}", ha='center', fontsize=value_font_size)

# Legend with font size
plt.legend(fontsize=text_font_size)

# Final adjustments and display
plt.tight_layout()
plt.savefig(os.path.join(ROOT, 'cw_effect.pdf'))