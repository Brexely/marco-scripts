import tkinter as tk
from tkinter import simpledialog, messagebox
import pandas as pd
import matplotlib.pyplot as plt
from io import StringIO

# Uni Wien color palette
UNIWEN_COLORS = ["#002147", "#d71920", "#ffcc00", "#4e7ab1",
                 "#8fb339", "#6d6e70", "#005f83", "#ff9d00"]

datasets = []

def add_dataset():
    raw = text_box.get("1.0", tk.END).strip()
    if not raw:
        messagebox.showwarning("Empty Input", "Please paste some data first.")
        return

    try:
        raw_cleaned = raw.replace(",", ".")
        df = pd.read_csv(StringIO(raw_cleaned), sep="\t")
        name = simpledialog.askstring("Legend Name", "Enter name for this dataset:")
        if not name:
            name = f"Dataset {len(datasets)+1}"
        datasets.append((df, name))
        dataset_listbox.insert(tk.END, name)
        text_box.delete("1.0", tk.END)

        another = messagebox.askyesno("Add Another?", "Do you want to add another dataset?")
        if not another:
            plot_all()
    except Exception as e:
        messagebox.showerror("Error", f"Could not parse dataset:\n\n{e}")

def delete_selected():
    selected = dataset_listbox.curselection()
    if not selected:
        messagebox.showinfo("No Selection", "Select at least one dataset to delete.")
        return
    for index in reversed(selected):
        dataset_listbox.delete(index)
        del datasets[index]

def plot_all():
    if not datasets:
        messagebox.showwarning("No Data", "No datasets to plot.")
        return

    plt.figure(figsize=(8, 5))

    for idx, (df, label) in enumerate(datasets):
        x = df["time [min]"]
        y = df["mmol/g"] * 1000  # Convert to µmol

        # Format chemical formulas
        label = label.replace("TiO2", "TiO$_2$").replace("MoS2", "MoS$_2$")

        color = UNIWEN_COLORS[idx % len(UNIWEN_COLORS)]
        plt.plot(x, y, marker="o", label=label, color=color)

    plt.xlabel("Time [min]")
    plt.ylabel("Total H$_2$ [µmol]")
    plt.legend()
    plt.grid(False)
    plt.tight_layout()
    plt.show()

# GUI setup
root = tk.Tk()
root.title("Multi-Curve µmol H₂ Plotter")

# Paste field
label = tk.Label(root, text="Paste your table below (tab-separated from Excel):")
label.pack()
text_box = tk.Text(root, height=10, width=90)
text_box.pack(padx=10, pady=5)

# Add dataset button
add_btn = tk.Button(root, text="Add Dataset", command=add_dataset)
add_btn.pack(pady=5)

# Dataset list and delete button
frame = tk.Frame(root)
frame.pack(pady=5)

dataset_listbox = tk.Listbox(frame, width=50, selectmode=tk.MULTIPLE)
dataset_listbox.pack(side=tk.LEFT, padx=5)

delete_btn = tk.Button(frame, text="Delete Selected", command=delete_selected)
delete_btn.pack(side=tk.LEFT)

# Run
root.mainloop()
