import tkinter as tk
from tkinter import filedialog, messagebox
import pandas as pd
import matplotlib.pyplot as plt
import os

# ------------------- XPS Reading -------------------
def read_xps_file(filename):
    data = []
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            try:
                numbers = [float(p) for p in parts]
                data.append(numbers)
            except ValueError:
                continue
    if not data:
        return pd.DataFrame()
    
    df = pd.DataFrame(data)
    # Assign columns safely
    default_cols = ["K.E.", "Counts", "Background", "Envelope", "dummy1",
                    "B.E.", "CPS", "Background CPS", "Envelope CPS"]
    df.columns = default_cols[:df.shape[1]]
    if "K.E." not in df.columns or "Counts" not in df.columns:
        df.rename(columns={df.columns[0]: "K.E.", df.columns[1]: "Counts"}, inplace=True)
    return df

# ------------------- GUI -------------------
class XPSGui:
    def __init__(self, root):
        self.root = root
        root.title("XPS Plot GUI")
        root.geometry("600x400")
        
        self.files = []
        
        tk.Button(root, text="Select XPS Files", command=self.select_files).pack(pady=5)
        tk.Button(root, text="Plot Spectra", command=self.plot_spectra).pack(pady=5)
        
    def select_files(self):
        fns = filedialog.askopenfilenames(filetypes=[("Text/CSV Files","*.txt *.csv"),("All Files","*.*")])
        if fns:
            self.files = list(fns)
            messagebox.showinfo("Files Selected", f"{len(self.files)} files selected.")
    
    def plot_spectra(self):
        if not self.files:
            messagebox.showwarning("No files", "Please select XPS files first.")
            return
        plt.figure(figsize=(8,5))
        for f in self.files:
            df = read_xps_file(f)
            if df.empty:
                continue
            plt.plot(df["K.E."], df["Counts"], label=os.path.basename(f))
        plt.xlabel("K.E. (eV)")
        plt.ylabel("Counts")
        plt.title("XPS Spectra")
        plt.legend()
        plt.show()

# ------------------- Run -------------------
if __name__ == "__main__":
    root = tk.Tk()
    gui = XPSGui(root)
    root.mainloop()
