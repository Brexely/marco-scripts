import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

STRUCTURES = {
    "C10-MEA-CO₂  —  P̄1 (triclinic)": {
        "cell": [4.6369, 22.822, 26.805, 88.899, 88.695, 87.176],
        "sg": "P-1 (#2)",
    },
    "C12-MEA-CO₂  —  P2₁/n (monoclinic)": {
        "cell": [4.6137, 59.335, 11.7220, 90.0, 90.412, 90.0],
        "sg": "P21/n (#14)",
    },
    "C14-MEA-CO₂  —  P2₁/n (monoclinic)": {
        "cell": [4.6145, 66.92, 11.6815, 90.0, 90.253, 90.0],
        "sg": "P21/n (#14)",
    },
}

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("XYZ → CIF converter")
        self.resizable(False, False)
        self.configure(padx=24, pady=20)

        self.xyz_path = tk.StringVar()
        self.structure_var = tk.StringVar(value=list(STRUCTURES.keys())[0])

        tk.Label(self, text="XYZ → CIF  (Cn-MEA-CO₂)",
                 font=("", 13, "bold")).grid(row=0, column=0, columnspan=3,
                 sticky="w", pady=(0, 16))

        tk.Label(self, text="XYZ file").grid(row=1, column=0, sticky="w")
        tk.Entry(self, textvariable=self.xyz_path, width=44).grid(
            row=1, column=1, padx=8)
        tk.Button(self, text="Browse…", command=self.browse).grid(
            row=1, column=2)

        tk.Label(self, text="Structure").grid(row=2, column=0, sticky="w",
                                              pady=(12, 0))
        cb = ttk.Combobox(self, textvariable=self.structure_var,
                          values=list(STRUCTURES.keys()), state="readonly",
                          width=42)
        cb.grid(row=2, column=1, columnspan=2, padx=8, pady=(12, 0),
                sticky="w")

        self.info = tk.Label(self, text="", fg="gray", font=("", 9),
                             justify="left")
        self.info.grid(row=3, column=0, columnspan=3, sticky="w",
                       pady=(6, 0))
        cb.bind("<<ComboboxSelected>>", self.update_info)
        self.update_info()

        tk.Button(self, text="Convert → write CIF", command=self.convert,
                  width=22).grid(row=4, column=0, columnspan=3,
                  pady=(18, 0))

        self.status = tk.Label(self, text="", font=("", 9))
        self.status.grid(row=5, column=0, columnspan=3, pady=(8, 0))

    def browse(self):
        path = filedialog.askopenfilename(
            title="Select XYZ file",
            filetypes=[("XYZ files", "*.xyz"), ("All files", "*.*")])
        if path:
            self.xyz_path.set(path)

    def update_info(self, *_):
        d = STRUCTURES[self.structure_var.get()]
        a, b, c, al, be, ga = d["cell"]
        self.info.config(
            text=f"  a={a} Å   b={b} Å   c={c} Å\n"
                 f"  α={al}°   β={be}°   γ={ga}°   SG: {d['sg']}")

    def convert(self):
        xyz = self.xyz_path.get().strip()
        if not xyz:
            messagebox.showerror("No file", "Please select an XYZ file first.")
            return
        if not Path(xyz).exists():
            messagebox.showerror("Not found", f"File not found:\n{xyz}")
            return

        try:
            from ase.io import read, write
        except ImportError:
            messagebox.showerror("ASE missing",
                "ASE is not installed.\nRun:  pip install ase")
            return

        d = STRUCTURES[self.structure_var.get()]
        atoms = read(xyz)
        atoms.set_cell(d["cell"])
        atoms.set_pbc([True, True, True])

        out = Path(xyz).with_suffix(".cif")
        write(str(out), atoms)
        self.status.config(text=f"✓  Written: {out.name}", fg="green")
        messagebox.showinfo("Done", f"CIF written to:\n{out}")


if __name__ == "__main__":
    App().mainloop()