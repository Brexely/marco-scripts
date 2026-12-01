import pandas as pd
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog, Label, Button, Frame
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from tkinter.ttk import Combobox

# UIWEN color palette
UIWEN_COLORS = ["#002147", "#d71920", "#ffcc00", "#4e7ab1",
                "#8fb339", "#6d6e70", "#005f83", "#ff9d00"]

class DLSPlotter:
    def __init__(self, root):
        self.root = root
        self.root.title("DLS Size vs. Intensity Plotter")
        self.root.geometry("1100x800")
        
        # Data storage
        self.all_data = {}  # {filename: (sizes, intensities)}
        
        # GUI Elements
        Label(root, text="Dynamic Light Scattering Analysis", 
              font=('Arial', 16, 'bold')).pack(pady=10)
        
        # File controls
        Button(root, text="Load DLS Files", command=self.load_files, 
               width=15).pack(pady=10)
        self.file_selector = Combobox(root, state='readonly', width=100)
        self.file_selector.pack(pady=5)
        self.file_selector.bind("<<ComboboxSelected>>", self.plot_selected)
        
        # Plot controls
        control_frame = Frame(root)
        control_frame.pack(pady=10)
        Button(control_frame, text="Overlay All", command=self.plot_overlay).pack(side='left', padx=5)
        Button(control_frame, text="Clear Plot", command=self.clear_plot).pack(side='left', padx=5)
        
        # Plot area
        self.plot_frame = Frame(root, bg='white')
        self.plot_frame.pack(fill="both", expand=True, padx=20, pady=10)
    
    def load_files(self):
        filepaths = filedialog.askopenfilenames(
            title="Select DLS Data Files",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
        )
        
        for path in filepaths:
            try:
                # Load with encoding fallback
                try:
                    df = pd.read_csv(path, delimiter='\t', encoding='utf-8')
                except UnicodeDecodeError:
                    df = pd.read_csv(path, delimiter='\t', encoding='latin1')
                
                # Find data row (skips header)
                data_row = df[df.iloc[:, 0].str.contains('Size', na=False)].index[0]
                
                # Extract size and intensity data
                sizes = df.filter(like='Sizes[').iloc[data_row].astype(float).values
                intensities = df.filter(like='Intensities[').iloc[data_row].astype(float).values
                
                # Filter out zero intensities
                mask = intensities > 0
                sizes = sizes[mask]
                intensities = intensities[mask]
                
                # Store data
                filename = path.split('/')[-1].replace('.txt', '')
                self.all_data[filename] = (sizes, intensities)
                
            except Exception as e:
                print(f"Skipped {path}: {str(e)}")
        
        self.update_filelist()
    
    def update_filelist(self):
        self.file_selector['values'] = list(self.all_data.keys())
        if self.all_data:
            self.file_selector.current(0)
            self.plot_selected()
    
    def plot_selected(self, event=None):
        selected = self.file_selector.get()
        if selected in self.all_data:
            self.clear_plot()
            sizes, intensities = self.all_data[selected]
            self.create_plot([(selected, sizes, intensities)])
    
    def plot_overlay(self):
        if not self.all_data:
            return
        self.clear_plot()
        data_to_plot = [(name, sizes, intensities) 
                        for name, (sizes, intensities) in self.all_data.items()]
        self.create_plot(data_to_plot)
    
    def create_plot(self, datasets):
        fig, ax = plt.subplots(figsize=(12, 7))
        
        # Plot each dataset
        for idx, (label, sizes, intensities) in enumerate(datasets):
            ax.semilogx(sizes, intensities,
                       linewidth=2.5,
                       color=UIWEN_COLORS[idx % len(UIWEN_COLORS)],
                       alpha=0.8,
                       label=label)
        
        # Styling
        ax.set_xlabel('Hydrodynamic Diameter (nm)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Intensity (%)', fontsize=12, fontweight='bold')
        ax.set_title('DLS Size Distribution', fontsize=14, pad=20)
        ax.grid(True, which="both", ls="--", alpha=0.3)
        ax.legend(loc='upper right')
        
        # Remove top/right spines
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)
        
        # Display
        canvas = FigureCanvasTkAgg(fig, master=self.plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
    
    def clear_plot(self):
        for widget in self.plot_frame.winfo_children():
            widget.destroy()

if __name__ == "__main__":
    root = Tk()
    app = DLSPlotter(root)
    root.mainloop()