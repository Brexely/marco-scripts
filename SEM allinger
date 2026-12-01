"""Build a publication-ready SEM montage from selected Zeiss TIFF files.

If run without file arguments, a file-selection window opens. The chosen TIFFs
are placed left-to-right and then top-to-bottom. Zeiss pixel-size metadata is
read from TIFF tag 34118/34119 and used to draw calibrated scale bars.

Examples
--------
GUI mode:
    python sem_montage_builder.py

Command-line mode (the path order is preserved):
    python sem_montage_builder.py image1.tif image2.tif --columns 3
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from typing import Iterable

try:
    from PIL import Image, ImageDraw, ImageFont, ImageOps
except ImportError as exc:
    raise SystemExit("Pillow is required. Install it with: pip install Pillow") from exc


# Visual settings. These can be edited without changing the montage logic.
PANEL_WIDTH = 1200
PANEL_ASPECT = 1.5  # width / height
OUTER_MARGIN = 90
PANEL_GAP = 0
CAPTION_GAP = 70
BACKGROUND = "white"
BAR_COLOR = "black"
BAR_BOX_COLOR = "white"
BAR_THICKNESS = 6
DPI = 300


def _metadata_text(value: object) -> str:
    """Return a readable string for ASCII or UTF-16 Zeiss metadata."""
    if isinstance(value, bytes):
        for encoding in ("utf-16-le", "utf-8", "latin-1"):
            try:
                decoded = value.decode(encoding)
                if decoded:
                    return decoded
            except UnicodeDecodeError:
                pass
        return value.decode("latin-1", errors="ignore")
    return str(value).replace("\x00", "")


def extract_pixel_size_nm(image: Image.Image) -> float:
    """Extract the lateral pixel size in nanometres from a Zeiss SEM TIFF.

    Zeiss stores a repeated numeric parameter block in private tag 34118 (ASCII)
    and often again in tag 34119 (UTF-16). The first small positive value is the
    pixel size in metres. A descriptive error is raised if it cannot be found.
    """
    for tag_id in (34118, 34119):
        if tag_id not in image.tag_v2:
            continue
        text = _metadata_text(image.tag_v2[tag_id])
        values = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)]
        for value in values:
            # Practical SEM pixel sizes: 0.001 nm to 1000 nm, expressed in m.
            if 1e-12 <= value <= 1e-6:
                return value * 1e9
    raise ValueError("Zeiss pixel-size metadata was not found in TIFF tags 34118/34119")


def detect_footer_top(image: Image.Image) -> int:
    """Locate the dark instrument-information footer near the image bottom."""
    gray = image.convert("L")
    width, height = gray.size
    # Row means are inexpensive and sufficient for the abrupt image/footer edge.
    px = gray.load()
    means = [sum(px[x, y] for x in range(0, width, max(1, width // 256))) /
             len(range(0, width, max(1, width // 256))) for y in range(height)]
    start = int(height * 0.65)
    stop = int(height * 0.97)
    best_y = None
    best_drop = 0.0
    for y in range(start + 4, stop - 4):
        before = sum(means[y - 4:y]) / 4
        after = sum(means[y:y + 4]) / 4
        drop = before - after
        if drop > best_drop and after < 70:
            best_drop = drop
            best_y = y
    if best_y is not None and best_drop >= 18:
        return best_y
    # Zeiss 4:3 exports commonly reserve about 9% for the footer.
    return round(height * 0.91)


def choose_nice_bar_nm(nm_per_source_px: float, source_width: int) -> float:
    """Choose a 1/2/5 × 10^n scale length near 7.5% of image width."""
    target_nm = nm_per_source_px * source_width * 0.075
    exponent = math.floor(math.log10(target_nm))
    candidates = []
    for exp in range(exponent - 2, exponent + 3):
        candidates.extend(multiplier * (10 ** exp) for multiplier in (1, 2, 5))
    return min((x for x in candidates if x > 0), key=lambda x: abs(math.log(x / target_nm)))


def format_scale_length(length_nm: float) -> str:
    """Format nanometres using nm below 1000 nm and µm at/above 1000 nm."""
    if length_nm >= 1000:
        value = length_nm / 1000
        return f"{value:g} µm"
    return f"{length_nm:g} nm"


def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """Load a clean Windows/macOS/Linux font, falling back to Pillow's font."""
    candidates = (
        [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\arial.ttf"]
        if bold else
        [r"C:\Windows\Fonts\times.ttf", r"C:\Windows\Fonts\arial.ttf"]
    )
    candidates += [
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def prepare_panel(path: Path, panel_size: tuple[int, int]) -> Image.Image:
    """Read one TIFF, remove its footer, resize it, and add a calibrated bar."""
    with Image.open(path) as source:
        nm_per_source_px = extract_pixel_size_nm(source)
        raw = ImageOps.exif_transpose(source).convert("L")

    footer_top = detect_footer_top(raw)
    micrograph = raw.crop((0, 0, raw.width, footer_top))
    panel_w, panel_h = panel_size
    scale_factor = max(panel_w / micrograph.width, panel_h / micrograph.height)
    panel = ImageOps.fit(
        micrograph,
        panel_size,
        method=Image.Resampling.LANCZOS,
        centering=(0.5, 0.5),
    ).convert("RGB")

    length_nm = choose_nice_bar_nm(nm_per_source_px, micrograph.width)
    bar_px = max(4, round((length_nm / nm_per_source_px) * scale_factor))
    label = format_scale_length(length_nm)
    font = load_font(max(22, round(panel_w * 0.031)), bold=True)

    draw = ImageDraw.Draw(panel)
    text_box = draw.textbbox((0, 0), label, font=font)
    text_w = text_box[2] - text_box[0]
    text_h = text_box[3] - text_box[1]
    pad_x = max(12, round(panel_w * 0.012))
    pad_top = max(8, round(panel_w * 0.007))
    pad_bottom = max(12, round(panel_w * 0.010))
    box_w = max(text_w + 2 * pad_x, bar_px + 2 * pad_x)
    box_h = text_h + pad_top + pad_bottom + BAR_THICKNESS + 6
    margin = max(12, round(panel_w * 0.012))
    x1 = panel_w - margin - box_w
    y1 = panel_h - margin - box_h
    x2 = panel_w - margin
    y2 = panel_h - margin
    draw.rectangle((x1, y1, x2, y2), fill=BAR_BOX_COLOR)
    draw.text(
        (x1 + (box_w - text_w) / 2, y1 + pad_top - text_box[1]),
        label,
        fill=BAR_COLOR,
        font=font,
    )
    bar_x = x1 + (box_w - bar_px) / 2
    bar_y = y2 - pad_bottom // 2
    draw.line((bar_x, bar_y, bar_x + bar_px, bar_y), fill=BAR_COLOR, width=BAR_THICKNESS)
    return panel


def build_montage(
    paths: Iterable[Path],
    columns: int,
    caption: str,
    output_png: Path,
    dpi: int = DPI,
) -> list[Path]:
    paths = [Path(p) for p in paths]
    if not paths:
        raise ValueError("No TIFF files were selected")
    columns = max(1, min(columns, len(paths)))
    rows = math.ceil(len(paths) / columns)
    panel_size = (PANEL_WIDTH, round(PANEL_WIDTH / PANEL_ASPECT))
    panel_w, panel_h = panel_size

    prepared = []
    errors = []
    for path in paths:
        try:
            prepared.append((path, prepare_panel(path, panel_size)))
        except Exception as exc:  # report all problematic files together
            errors.append(f"{path.name}: {exc}")
    if errors:
        raise ValueError("Could not process:\n" + "\n".join(errors))

    caption_font = load_font(max(28, round(PANEL_WIDTH * 0.052)))
    caption_lines = caption.splitlines() if caption else []
    caption_height = 0
    if caption_lines:
        dummy = Image.new("RGB", (10, 10))
        d = ImageDraw.Draw(dummy)
        caption_box = d.multiline_textbbox((0, 0), caption, font=caption_font, spacing=12)
        caption_height = caption_box[3] - caption_box[1] + CAPTION_GAP

    content_w = columns * panel_w + (columns - 1) * PANEL_GAP
    content_h = rows * panel_h + (rows - 1) * PANEL_GAP
    canvas_w = content_w + 2 * OUTER_MARGIN
    canvas_h = content_h + 2 * OUTER_MARGIN + caption_height
    montage = Image.new("RGB", (canvas_w, canvas_h), BACKGROUND)

    for index, (_, panel) in enumerate(prepared):
        row, col = divmod(index, columns)
        x = OUTER_MARGIN + col * (panel_w + PANEL_GAP)
        y = OUTER_MARGIN + row * (panel_h + PANEL_GAP)
        montage.paste(panel, (x, y))

    if caption:
        draw = ImageDraw.Draw(montage)
        y = OUTER_MARGIN + content_h + CAPTION_GAP // 2
        draw.multiline_text((OUTER_MARGIN, y), caption, fill="black", font=caption_font, spacing=12)

    output_png = output_png.with_suffix(".png")
    output_png.parent.mkdir(parents=True, exist_ok=True)
    output_tif = output_png.with_suffix(".tif")
    output_pdf = output_png.with_suffix(".pdf")
    montage.save(output_png, dpi=(dpi, dpi), optimize=True)
    montage.save(output_tif, dpi=(dpi, dpi), compression="tiff_lzw")
    montage.save(output_pdf, "PDF", resolution=float(dpi))
    return [output_png, output_tif, output_pdf]


def select_files_and_settings() -> tuple[list[Path], int, str, Path] | None:
    """Open a simple GUI for selecting TIFFs and building a grid."""
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox
    except ImportError:
        raise SystemExit("Tkinter is unavailable. Pass TIFF paths on the command line instead.")

    root = tk.Tk()
    root.title("SEM Montage Builder")
    root.geometry("820x560")
    root.minsize(680, 440)

    chosen: list[Path] = []
    result: dict[str, object] = {}
    last_folder = {"path": Path.cwd()}

    heading = tk.Label(
        root,
        text="Select the TIFF files to place in the montage",
        font=("Segoe UI", 13, "bold"),
        anchor="w",
    )
    heading.pack(fill="x", padx=16, pady=(16, 4))
    tk.Label(
        root,
        text="Files are placed left-to-right, then top-to-bottom in the order shown below.",
        anchor="w",
    ).pack(fill="x", padx=16, pady=(0, 10))

    list_frame = tk.Frame(root)
    list_frame.pack(fill="both", expand=True, padx=16)
    scrollbar = tk.Scrollbar(list_frame, orient="vertical")
    chosen_box = tk.Listbox(
        list_frame,
        selectmode=tk.SINGLE,
        font=("Segoe UI", 10),
        yscrollcommand=scrollbar.set,
    )
    scrollbar.config(command=chosen_box.yview)
    scrollbar.pack(side="right", fill="y")
    chosen_box.pack(side="left", fill="both", expand=True)

    def refresh_list() -> None:
        chosen_box.delete(0, tk.END)
        for number, path in enumerate(chosen, 1):
            chosen_box.insert(tk.END, f"{number:02d}   {path.name}    —    {path.parent}")

    def choose_tiffs() -> None:
        selected = filedialog.askopenfilenames(
            parent=root,
            title="Select SEM TIFF files",
            initialdir=str(last_folder["path"]),
            filetypes=[("TIFF images", "*.tif *.tiff"), ("All files", "*.*")],
        )
        if not selected:
            return
        last_folder["path"] = Path(selected[0]).parent
        for filename in selected:
            path = Path(filename)
            if path not in chosen:
                chosen.append(path)
        refresh_list()
        if chosen:
            chosen_box.selection_clear(0, tk.END)
            chosen_box.selection_set(len(chosen) - 1)
            chosen_box.see(len(chosen) - 1)

    def remove_selected() -> None:
        selection = chosen_box.curselection()
        if not selection:
            return
        index = selection[0]
        chosen.pop(index)
        refresh_list()
        if chosen:
            chosen_box.selection_set(min(index, len(chosen) - 1))

    def clear_all() -> None:
        chosen.clear()
        refresh_list()

    def move(delta: int) -> None:
        selection = chosen_box.curselection()
        if not selection:
            return
        old = selection[0]
        new = max(0, min(len(chosen) - 1, old + delta))
        if new == old:
            return
        chosen[old], chosen[new] = chosen[new], chosen[old]
        refresh_list()
        chosen_box.selection_set(new)
        chosen_box.see(new)

    controls = tk.Frame(root)
    controls.pack(fill="x", padx=16, pady=10)
    tk.Button(controls, text="Select TIFF files…", width=18, command=choose_tiffs).pack(side="left")
    tk.Button(controls, text="Remove", width=11, command=remove_selected).pack(side="left", padx=(8, 0))
    tk.Button(controls, text="Clear", width=11, command=clear_all).pack(side="left", padx=(8, 0))
    tk.Button(controls, text="Move down", width=11, command=lambda: move(1)).pack(side="right")
    tk.Button(controls, text="Move up", width=11, command=lambda: move(-1)).pack(side="right", padx=(0, 8))

    options = tk.LabelFrame(root, text="Grid settings")
    options.pack(fill="x", padx=16, pady=(0, 10))
    tk.Label(options, text="Columns:").grid(row=0, column=0, sticky="w", padx=(10, 4), pady=10)
    columns_var = tk.IntVar(value=3)
    tk.Spinbox(options, from_=1, to=20, width=5, textvariable=columns_var).grid(
        row=0, column=1, sticky="w", padx=(0, 24), pady=10
    )
    tk.Label(options, text="Optional caption:").grid(row=0, column=2, sticky="w", pady=10)
    caption_var = tk.StringVar()
    tk.Entry(options, textvariable=caption_var).grid(
        row=0, column=3, sticky="ew", padx=(6, 10), pady=10
    )
    options.columnconfigure(3, weight=1)

    def current_grid_options() -> tuple[int, str] | None:
        if not chosen:
            messagebox.showwarning("No TIFF files", "Click ‘Select TIFF files…’ first.", parent=root)
            return None
        try:
            columns = int(columns_var.get())
        except (TypeError, ValueError):
            messagebox.showwarning("Invalid columns", "Enter a whole number of columns.", parent=root)
            return None
        if columns < 1:
            messagebox.showwarning("Invalid columns", "Columns must be at least 1.", parent=root)
            return None
        return min(columns, len(chosen)), caption_var.get().strip()

    def preview_grid() -> None:
        grid_options = current_grid_options()
        if grid_options is None:
            return
        columns, caption = grid_options
        try:
            from PIL import ImageTk

            root.config(cursor="watch")
            root.update_idletasks()
            preview_panel_size = (360, round(360 / PANEL_ASPECT))
            preview_panels = [prepare_panel(path, preview_panel_size) for path in chosen]
            rows = math.ceil(len(preview_panels) / columns)
            gap = 2
            margin = 18
            panel_w, panel_h = preview_panel_size
            content_w = columns * panel_w + (columns - 1) * gap
            content_h = rows * panel_h + (rows - 1) * gap
            caption_height = 52 if caption else 0
            preview_image = Image.new(
                "RGB",
                (content_w + 2 * margin, content_h + 2 * margin + caption_height),
                "white",
            )
            for index, panel in enumerate(preview_panels):
                row, col = divmod(index, columns)
                x = margin + col * (panel_w + gap)
                y = margin + row * (panel_h + gap)
                preview_image.paste(panel, (x, y))
            if caption:
                preview_draw = ImageDraw.Draw(preview_image)
                preview_draw.text(
                    (margin, margin + content_h + 16),
                    caption,
                    fill="black",
                    font=load_font(25),
                )

            preview_image.thumbnail((1120, 720), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(preview_image)
            preview_window = tk.Toplevel(root)
            preview_window.title("SEM montage preview")
            preview_window.transient(root)
            tk.Label(preview_window, image=photo, bg="white").pack(padx=10, pady=(10, 4))
            tk.Label(
                preview_window,
                text="Preview only — the exported montage uses full-resolution panels.",
            ).pack(padx=10, pady=(0, 8))
            tk.Button(preview_window, text="Close", width=12, command=preview_window.destroy).pack(
                pady=(0, 10)
            )
            preview_window.preview_photo = photo  # type: ignore[attr-defined]
        except Exception as exc:
            messagebox.showerror("Preview error", str(exc), parent=root)
        finally:
            root.config(cursor="")

    def create_montage() -> None:
        grid_options = current_grid_options()
        if grid_options is None:
            return
        columns, caption = grid_options
        output = filedialog.asksaveasfilename(
            parent=root,
            title="Save SEM montage",
            initialdir=str(last_folder["path"]),
            initialfile="SEM_montage.png",
            defaultextension=".png",
            filetypes=[("PNG image", "*.png")],
        )
        if not output:
            return
        result["value"] = (
            list(chosen),
            columns,
            caption,
            Path(output),
        )
        root.destroy()

    bottom = tk.Frame(root)
    bottom.pack(fill="x", padx=16, pady=(0, 16))
    tk.Button(bottom, text="Cancel", width=13, command=root.destroy).pack(side="right")
    tk.Button(
        bottom,
        text="Create montage",
        width=16,
        command=create_montage,
        font=("Segoe UI", 9, "bold"),
    ).pack(side="right", padx=(0, 8))
    tk.Button(
        bottom,
        text="Preview grid",
        width=14,
        command=preview_grid,
    ).pack(side="right", padx=(0, 8))

    root.mainloop()
    return result.get("value")  # type: ignore[return-value]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path, help="TIFF files in panel order")
    parser.add_argument("--columns", type=int, default=3, help="number of columns (default: 3)")
    parser.add_argument("--caption", default="", help="optional figure caption")
    parser.add_argument("--output", type=Path, default=Path("SEM_montage.png"))
    parser.add_argument("--dpi", type=int, default=DPI)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    gui_mode = not bool(args.files)
    if args.files:
        settings = (args.files, args.columns, args.caption, args.output)
    else:
        settings = select_files_and_settings()
        if settings is None:
            return 0

    files, columns, caption, output = settings
    try:
        outputs = build_montage(files, columns, caption, output, args.dpi)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        try:
            import tkinter as tk
            from tkinter import messagebox
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror("SEM montage error", str(exc), parent=root)
            root.destroy()
        except Exception:
            pass
        return 1

    print("Created:")
    for path in outputs:
        print(path.resolve())
    if gui_mode:
        try:
            import tkinter as tk
            from tkinter import messagebox
            root = tk.Tk()
            root.withdraw()
            messagebox.showinfo(
                "SEM montage created",
                "Created:\n\n" + "\n".join(str(path.resolve()) for path in outputs),
                parent=root,
            )
            root.destroy()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
