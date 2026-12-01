"""Extract EDX mapping panels from Word reports and arrange them in a grid."""

from __future__ import annotations

import argparse
import colorsys
import math
import re
import sys
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Iterable
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

try:
    from PIL import Image, ImageDraw, ImageFont, ImageOps
except ImportError as exc:
    raise SystemExit("Pillow is required. Install it with: pip install Pillow") from exc


DPI = 300
NS = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "pr": "http://schemas.openxmlformats.org/package/2006/relationships",
}


@dataclass
class EdxPanel:
    source: Path
    media_name: str
    image: Image.Image
    label: str
    scale_patch: Image.Image | None = None
    scale_reference_width: int | None = None
    scale_fraction: float | None = None

    @property
    def key(self) -> tuple[str, str]:
        return str(self.source.resolve()).lower(), self.media_name.lower()


def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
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


def image_color_statistics(image: Image.Image) -> tuple[float, float | None]:
    """Return colored-pixel fraction and circular mean hue in degrees."""
    sample = image.convert("RGB")
    sample.thumbnail((100, 100), Image.Resampling.LANCZOS)
    colored = 0
    total = 0
    sum_sin = 0.0
    sum_cos = 0.0
    pixels = (
        sample.get_flattened_data()
        if hasattr(sample, "get_flattened_data")
        else sample.getdata()
    )
    for red, green, blue in pixels:
        total += 1
        hue, saturation, value = colorsys.rgb_to_hsv(red / 255, green / 255, blue / 255)
        if saturation >= 0.45 and value >= 0.16:
            weight = saturation * value
            angle = hue * 2 * math.pi
            sum_sin += math.sin(angle) * weight
            sum_cos += math.cos(angle) * weight
            colored += 1
    if not colored:
        return 0.0, None
    hue = (math.degrees(math.atan2(sum_sin, sum_cos)) + 360) % 360
    return colored / max(total, 1), hue


def infer_panel_label(image: Image.Image, position: int, map_number: int) -> tuple[str, int]:
    """Infer common Bruker EDX panel labels without altering the source image."""
    width, height = image.size
    colored_fraction, hue = image_color_statistics(image)

    if position == 0 and width >= 500 and width / max(height, 1) >= 1.35:
        return "Element overlay", map_number
    if width >= 500 and colored_fraction < 0.03:
        return "Electron image", map_number
    if width >= 500:
        return f"EDX panel {position + 1}", map_number

    map_number += 1
    if hue is None:
        return f"Element map {map_number}", map_number
    # Color assignments visible in the report overlay legend.
    if hue < 25 or hue >= 340:
        return "C", map_number
    if 35 <= hue < 80:
        return "O", map_number
    if 80 <= hue < 155:
        return "S", map_number
    if 155 <= hue < 195:
        return "Au", map_number
    if 195 <= hue < 250:
        return "N", map_number
    if 275 <= hue < 340:
        return "Mo", map_number
    return f"Element map {map_number}", map_number


def extract_spatial_scale_patch(electron_image: Image.Image) -> tuple[Image.Image, int] | None:
    """Extract the printed spatial scale bar and its label from the electron panel."""
    gray = electron_image.convert("L")
    width, height = gray.size
    search_width = max(1, round(width * 0.40))
    candidates: list[tuple[float, int, int, int]] = []
    for y in range(round(height * 0.86), min(height, round(height * 0.98))):
        row = [gray.getpixel((x, y)) for x in range(search_width)]
        row_mean = sum(row) / len(row)
        x = 0
        while x < len(row):
            if row[x] < 80:
                start = x
                while x < len(row) and row[x] < 80:
                    x += 1
                run = x - start
                if width * 0.05 <= run <= width * 0.25:
                    # Prefer a long dark bar on the bright scale-label strip.
                    score = run + row_mean * 0.65 + y / height
                    candidates.append((score, y, start, x))
            x += 1
    if not candidates:
        return None
    _, line_y, x1, x2 = max(candidates)
    crop = (
        max(0, x1 - 7),
        max(0, line_y - 6),
        min(width, x2 + 7),
        min(height, line_y + 28),
    )
    patch = electron_image.crop(crop).convert("RGB")
    return patch, width


def active_mapping_bounds(image: Image.Image) -> tuple[int, int, int, int]:
    """Estimate the colored mapping field, excluding the bottom intensity scale."""
    upper = image.crop((0, 0, image.width, max(1, round(image.height * 0.82)))).convert("L")
    mask = upper.point(lambda value: 255 if value > 8 else 0)
    bounds = mask.getbbox()
    if bounds is None:
        return 0, 0, image.width, round(image.height * 0.78)
    return bounds


def crop_mapping_field(panel: EdxPanel, remove_color_bar: bool) -> Image.Image:
    """Remove the separate EDX intensity strip from elemental-map panels."""
    image = panel.image.copy()
    if not remove_color_bar:
        return image
    if panel.label == "Electron image":
        # Remove the title and the original bottom scale/intensity strip. A
        # consistent SEM-style bar is redrawn inside the image afterwards.
        return image.crop(
            (
                0,
                round(image.height * 0.05),
                image.width,
                round(image.height * 0.93),
            )
        )
    # Individual maps use a near-square export with the mapping field above a
    # detached color-intensity strip. Crop to the detected field itself.
    if image.width < 500:
        return image.crop(active_mapping_bounds(image))
    # The overlay has wider black margins and a bottom legend strip. Its field
    # is detected conservatively so the scientific image is retained.
    if panel.label == "Element overlay":
        upper = image.crop((0, 0, image.width, round(image.height * 0.90))).convert("L")
        bounds = upper.point(lambda value: 255 if value > 8 else 0).getbbox()
        if bounds is not None:
            return image.crop(bounds)
    return image


def add_sem_style_scale_bar(image: Image.Image, fraction: float, label: str) -> Image.Image:
    """Draw the same white-box/black-line scale style used by the SEM tool."""
    image = image.copy()
    width, height = image.size
    bar_px = max(12, round(width * fraction))
    font = load_font(max(10, round(width * 0.043)), bold=True)
    draw = ImageDraw.Draw(image)
    text_box = draw.textbbox((0, 0), label, font=font)
    text_w = text_box[2] - text_box[0]
    text_h = text_box[3] - text_box[1]
    pad_x = max(4, round(width * 0.014))
    pad_top = max(3, round(width * 0.009))
    pad_bottom = max(5, round(width * 0.015))
    line_width = max(2, round(width * 0.006))
    box_w = max(text_w + 2 * pad_x, bar_px + 2 * pad_x)
    box_h = text_h + pad_top + pad_bottom + line_width + 3
    margin = max(4, round(width * 0.018))
    x1 = width - margin - box_w
    y1 = height - margin - box_h
    x2 = width - margin
    y2 = height - margin
    draw.rectangle((x1, y1, x2, y2), fill="white")
    draw.text(
        (x1 + (box_w - text_w) / 2, y1 + pad_top - text_box[1]),
        label,
        fill="black",
        font=font,
    )
    line_x = x1 + (box_w - bar_px) / 2
    line_y = y2 - max(3, pad_bottom // 2)
    draw.line((line_x, line_y, line_x + bar_px, line_y), fill="black", width=line_width)
    return image


def prepare_mapping_panel(
    panel: EdxPanel,
    remove_color_bar: bool,
    add_scale_bars: bool,
    scale_label: str,
) -> Image.Image:
    image = crop_mapping_field(panel, remove_color_bar)
    if (
        add_scale_bars
        and panel.scale_fraction is not None
    ):
        image = add_sem_style_scale_bar(image, panel.scale_fraction, scale_label)
    return image


def extract_edx_panels(report: Path) -> list[EdxPanel]:
    """Extract referenced EDX images from a DOCX in their document order."""
    report = Path(report)
    try:
        with ZipFile(report) as archive:
            rels_root = ET.fromstring(archive.read("word/_rels/document.xml.rels"))
            relationships = {
                rel.attrib["Id"]: rel.attrib["Target"]
                for rel in rels_root.findall("pr:Relationship", NS)
            }
            document = ET.fromstring(archive.read("word/document.xml"))
            ordered_targets: list[str] = []
            for blip in document.findall(".//a:blip", NS):
                rel_id = blip.attrib.get(f"{{{NS['r']}}}embed")
                target = relationships.get(rel_id or "")
                if target and target.startswith("media/") and target not in ordered_targets:
                    ordered_targets.append(target)

            panels: list[EdxPanel] = []
            map_number = 0
            for position, target in enumerate(ordered_targets):
                member = f"word/{target}"
                if member not in archive.namelist():
                    continue
                try:
                    with Image.open(BytesIO(archive.read(member))) as embedded:
                        image = embedded.convert("RGB").copy()
                except Exception:
                    continue
                # Report logos are small; scientific panels are substantially larger.
                if image.width < 220 or image.height < 160:
                    continue
                label, map_number = infer_panel_label(image, len(panels), map_number)
                panels.append(
                    EdxPanel(
                        source=report,
                        media_name=Path(target).name,
                        image=image,
                        label=label,
                    )
                )
    except (BadZipFile, KeyError, ET.ParseError) as exc:
        raise ValueError(f"{report.name} is not a readable EDX Word report: {exc}") from exc

    if not panels:
        raise ValueError(f"No EDX mapping panels were found in {report.name}")

    electron = next((panel for panel in panels if panel.label == "Electron image"), None)
    if electron is not None:
        extracted_scale = extract_spatial_scale_patch(electron.image)
        if extracted_scale is not None:
            patch, reference_width = extracted_scale
            scale_fraction = max(0.03, (patch.width - 14) / reference_width)
            electron.scale_patch = patch.copy()
            electron.scale_reference_width = reference_width
            electron.scale_fraction = scale_fraction
            for panel in panels:
                if panel is electron:
                    continue
                colored_fraction, _ = image_color_statistics(panel.image)
                if colored_fraction >= 0.03:
                    panel.scale_patch = patch.copy()
                    panel.scale_reference_width = reference_width
                    panel.scale_fraction = scale_fraction
    return panels


def compose_montage(
    panels: Iterable[EdxPanel],
    columns: int,
    caption: str = "",
    show_labels: bool = True,
    add_scale_bars: bool = True,
    scale_label: str = "100 µm",
    remove_color_bars: bool = True,
    preview: bool = False,
) -> Image.Image:
    panels = list(panels)
    if not panels:
        raise ValueError("No EDX panels were selected")
    columns = max(1, min(columns, len(panels)))
    rows = math.ceil(len(panels) / columns)

    if preview:
        cell_w, image_h, label_h = 360, 300, 40
        margin, gap, caption_gap = 18, 8, 18
        label_font = load_font(22, bold=True)
        caption_font = load_font(24)
    else:
        cell_w, image_h, label_h = 900, 720, 76
        margin, gap, caption_gap = 70, 20, 48
        label_font = load_font(45, bold=True)
        caption_font = load_font(54)

    if not show_labels:
        label_h = 0
    cell_h = image_h + label_h
    content_w = columns * cell_w + (columns - 1) * gap
    content_h = rows * cell_h + (rows - 1) * gap
    caption_height = 0
    if caption:
        dummy = Image.new("RGB", (10, 10))
        draw = ImageDraw.Draw(dummy)
        box = draw.multiline_textbbox((0, 0), caption, font=caption_font, spacing=10)
        caption_height = box[3] - box[1] + caption_gap * 2

    canvas = Image.new(
        "RGB",
        (content_w + 2 * margin, content_h + 2 * margin + caption_height),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    for index, panel in enumerate(panels):
        row, col = divmod(index, columns)
        x = margin + col * (cell_w + gap)
        y = margin + row * (cell_h + gap)
        source_image = prepare_mapping_panel(
            panel,
            remove_color_bars,
            add_scale_bars,
            scale_label,
        )
        fitted = ImageOps.contain(
            source_image,
            (cell_w - 24, image_h - 24),
            method=Image.Resampling.LANCZOS,
        )
        paste_x = x + (cell_w - fitted.width) // 2
        paste_y = y + (image_h - fitted.height) // 2
        canvas.paste(fitted, (paste_x, paste_y))
        if show_labels:
            label_box = draw.textbbox((0, 0), panel.label, font=label_font)
            label_w = label_box[2] - label_box[0]
            draw.text(
                (x + (cell_w - label_w) / 2, y + image_h + 6 - label_box[1]),
                panel.label,
                fill="black",
                font=label_font,
            )

    if caption:
        draw.multiline_text(
            (margin, margin + content_h + caption_gap),
            caption,
            fill="black",
            font=caption_font,
            spacing=10,
        )
    return canvas


def save_montage(image: Image.Image, output: Path, dpi: int = DPI) -> list[Path]:
    output_png = Path(output).with_suffix(".png")
    output_png.parent.mkdir(parents=True, exist_ok=True)
    output_tif = output_png.with_suffix(".tif")
    output_pdf = output_png.with_suffix(".pdf")
    image.save(output_png, dpi=(dpi, dpi), optimize=True)
    image.save(output_tif, dpi=(dpi, dpi), compression="tiff_lzw")
    image.save(output_pdf, "PDF", resolution=float(dpi))
    return [output_png, output_tif, output_pdf]


def run_gui() -> tuple[list[EdxPanel], int, str, bool, bool, str, bool, Path] | None:
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, simpledialog
    except ImportError:
        raise SystemExit("Tkinter is unavailable. Use command-line mode instead.")

    root = tk.Tk()
    root.title("EDX Mapping Montage Builder")
    root.geometry("900x610")
    root.minsize(720, 500)
    panels: list[EdxPanel] = []
    result: dict[str, object] = {}
    last_folder = {"path": Path.cwd()}

    tk.Label(
        root,
        text="Build a grid from EDX mapping reports",
        font=("Segoe UI", 13, "bold"),
        anchor="w",
    ).pack(fill="x", padx=16, pady=(16, 4))
    tk.Label(
        root,
        text="Select one or more Word reports. Embedded mapping panels are extracted automatically.",
        anchor="w",
    ).pack(fill="x", padx=16, pady=(0, 10))

    list_frame = tk.Frame(root)
    list_frame.pack(fill="both", expand=True, padx=16)
    scrollbar = tk.Scrollbar(list_frame, orient="vertical")
    panel_box = tk.Listbox(
        list_frame,
        selectmode=tk.SINGLE,
        font=("Segoe UI", 10),
        yscrollcommand=scrollbar.set,
    )
    scrollbar.config(command=panel_box.yview)
    scrollbar.pack(side="right", fill="y")
    panel_box.pack(side="left", fill="both", expand=True)

    def refresh_list(selected_index: int | None = None) -> None:
        panel_box.delete(0, tk.END)
        for number, panel in enumerate(panels, 1):
            panel_box.insert(
                tk.END,
                f"{number:02d}   {panel.label}    —    {panel.source.name} / {panel.media_name}",
            )
        if panels and selected_index is not None:
            index = max(0, min(selected_index, len(panels) - 1))
            panel_box.selection_set(index)
            panel_box.see(index)

    def select_reports() -> None:
        filenames = filedialog.askopenfilenames(
            parent=root,
            title="Select EDX Word reports",
            initialdir=str(last_folder["path"]),
            filetypes=[("Word reports", "*.docx"), ("All files", "*.*")],
        )
        if not filenames:
            return
        last_folder["path"] = Path(filenames[0]).parent
        existing = {panel.key for panel in panels}
        errors = []
        root.config(cursor="watch")
        root.update_idletasks()
        try:
            for filename in filenames:
                try:
                    extracted = extract_edx_panels(Path(filename))
                    for panel in extracted:
                        if panel.key not in existing:
                            panels.append(panel)
                            existing.add(panel.key)
                except Exception as exc:
                    errors.append(str(exc))
        finally:
            root.config(cursor="")
        refresh_list(len(panels) - 1)
        if errors:
            messagebox.showerror("Some reports could not be read", "\n\n".join(errors), parent=root)

    def remove_selected() -> None:
        selection = panel_box.curselection()
        if not selection:
            return
        index = selection[0]
        panels.pop(index)
        refresh_list(min(index, len(panels) - 1) if panels else None)

    def clear_all() -> None:
        panels.clear()
        refresh_list()

    def move(delta: int) -> None:
        selection = panel_box.curselection()
        if not selection:
            return
        old = selection[0]
        new = max(0, min(len(panels) - 1, old + delta))
        if new == old:
            return
        panels[old], panels[new] = panels[new], panels[old]
        refresh_list(new)

    def rename_selected() -> None:
        selection = panel_box.curselection()
        if not selection:
            return
        index = selection[0]
        label = simpledialog.askstring(
            "Rename panel label",
            "Panel label:",
            initialvalue=panels[index].label,
            parent=root,
        )
        if label is not None and label.strip():
            panels[index].label = label.strip()
            refresh_list(index)

    controls = tk.Frame(root)
    controls.pack(fill="x", padx=16, pady=10)
    tk.Button(controls, text="Select EDX reports…", width=19, command=select_reports).pack(side="left")
    tk.Button(controls, text="Remove", width=10, command=remove_selected).pack(side="left", padx=(8, 0))
    tk.Button(controls, text="Rename label", width=12, command=rename_selected).pack(side="left", padx=(8, 0))
    tk.Button(controls, text="Clear", width=10, command=clear_all).pack(side="left", padx=(8, 0))
    tk.Button(controls, text="Move down", width=11, command=lambda: move(1)).pack(side="right")
    tk.Button(controls, text="Move up", width=11, command=lambda: move(-1)).pack(side="right", padx=(0, 8))

    options = tk.LabelFrame(root, text="Grid settings")
    options.pack(fill="x", padx=16, pady=(0, 10))
    columns_var = tk.IntVar(value=3)
    labels_var = tk.BooleanVar(value=True)
    scale_bars_var = tk.BooleanVar(value=True)
    remove_color_bars_var = tk.BooleanVar(value=True)
    scale_label_var = tk.StringVar(value="100 µm")
    caption_var = tk.StringVar()
    tk.Label(options, text="Columns:").grid(row=0, column=0, padx=(10, 4), pady=10)
    tk.Spinbox(options, from_=1, to=20, width=5, textvariable=columns_var).grid(
        row=0, column=1, sticky="w", padx=(0, 18), pady=10
    )
    tk.Checkbutton(options, text="Show labels", variable=labels_var).grid(
        row=0, column=2, sticky="w", padx=(0, 18), pady=10
    )
    tk.Checkbutton(options, text="SEM-style scale bars", variable=scale_bars_var).grid(
        row=0, column=3, sticky="w", padx=(0, 18), pady=10
    )
    tk.Checkbutton(options, text="Remove color bars", variable=remove_color_bars_var).grid(
        row=0, column=4, sticky="w", padx=(0, 10), pady=10
    )
    tk.Label(options, text="Scale label:").grid(row=1, column=0, sticky="w", padx=(10, 4), pady=(0, 10))
    tk.Entry(options, textvariable=scale_label_var, width=10).grid(
        row=1, column=1, sticky="w", padx=(0, 18), pady=(0, 10)
    )
    tk.Label(options, text="Optional caption:").grid(row=1, column=2, sticky="w", pady=(0, 10))
    tk.Entry(options, textvariable=caption_var).grid(
        row=1, column=3, columnspan=2, sticky="ew", padx=(6, 10), pady=(0, 10)
    )
    options.columnconfigure(4, weight=1)

    def current_options() -> tuple[int, str, bool, bool, str, bool] | None:
        if not panels:
            messagebox.showwarning("No EDX panels", "Select at least one EDX report first.", parent=root)
            return None
        try:
            columns = int(columns_var.get())
        except (TypeError, ValueError):
            messagebox.showwarning("Invalid columns", "Enter a whole number of columns.", parent=root)
            return None
        if columns < 1:
            messagebox.showwarning("Invalid columns", "Columns must be at least 1.", parent=root)
            return None
        return (
            min(columns, len(panels)),
            caption_var.get().strip(),
            bool(labels_var.get()),
            bool(scale_bars_var.get()),
            scale_label_var.get().strip() or "100 µm",
            bool(remove_color_bars_var.get()),
        )

    def preview_grid() -> None:
        options_value = current_options()
        if options_value is None:
            return
        columns, caption, show_labels, add_scale_bars, scale_label, remove_color_bars = options_value
        try:
            from PIL import ImageTk

            root.config(cursor="watch")
            root.update_idletasks()
            preview = compose_montage(
                panels,
                columns,
                caption,
                show_labels,
                add_scale_bars,
                scale_label,
                remove_color_bars,
                preview=True,
            )
            preview.thumbnail((1120, 740), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(preview)
            window = tk.Toplevel(root)
            window.title("EDX montage preview")
            window.transient(root)
            tk.Label(window, image=photo, bg="white").pack(padx=10, pady=(10, 4))
            tk.Label(window, text="Preview only — export uses the embedded images at full resolution.").pack(
                padx=10, pady=(0, 8)
            )
            tk.Button(window, text="Close", width=12, command=window.destroy).pack(pady=(0, 10))
            window.preview_photo = photo  # type: ignore[attr-defined]
        except Exception as exc:
            messagebox.showerror("Preview error", str(exc), parent=root)
        finally:
            root.config(cursor="")

    def create_montage() -> None:
        options_value = current_options()
        if options_value is None:
            return
        columns, caption, show_labels, add_scale_bars, scale_label, remove_color_bars = options_value
        output = filedialog.asksaveasfilename(
            parent=root,
            title="Save EDX montage",
            initialdir=str(last_folder["path"]),
            initialfile="EDX_mapping_montage.png",
            defaultextension=".png",
            filetypes=[("PNG image", "*.png")],
        )
        if not output:
            return
        result["value"] = (
            list(panels),
            columns,
            caption,
            show_labels,
            add_scale_bars,
            scale_label,
            remove_color_bars,
            Path(output),
        )
        root.destroy()

    bottom = tk.Frame(root)
    bottom.pack(fill="x", padx=16, pady=(0, 16))
    tk.Button(bottom, text="Cancel", width=12, command=root.destroy).pack(side="right")
    tk.Button(
        bottom,
        text="Create montage",
        width=16,
        command=create_montage,
        font=("Segoe UI", 9, "bold"),
    ).pack(side="right", padx=(0, 8))
    tk.Button(bottom, text="Preview grid", width=14, command=preview_grid).pack(
        side="right", padx=(0, 8)
    )

    root.mainloop()
    return result.get("value")  # type: ignore[return-value]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="*", type=Path, help="EDX DOCX reports")
    parser.add_argument("--columns", type=int, default=3)
    parser.add_argument("--caption", default="")
    parser.add_argument("--hide-labels", action="store_true")
    parser.add_argument("--no-scale-bars", action="store_true")
    parser.add_argument("--scale-label", default="100 µm")
    parser.add_argument("--keep-color-bars", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("EDX_mapping_montage.png"))
    parser.add_argument("--dpi", type=int, default=DPI)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    gui_mode = not bool(args.reports)
    if args.reports:
        panels = []
        for report in args.reports:
            panels.extend(extract_edx_panels(report))
        settings = (
            panels,
            args.columns,
            args.caption,
            not args.hide_labels,
            not args.no_scale_bars,
            args.scale_label,
            not args.keep_color_bars,
            args.output,
        )
    else:
        settings = run_gui()
        if settings is None:
            return 0

    (
        panels,
        columns,
        caption,
        show_labels,
        add_scale_bars,
        scale_label,
        remove_color_bars,
        output,
    ) = settings
    try:
        montage = compose_montage(
            panels,
            columns,
            caption,
            show_labels,
            add_scale_bars,
            scale_label,
            remove_color_bars,
            preview=False,
        )
        outputs = save_montage(montage, output, args.dpi)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        if gui_mode:
            try:
                import tkinter as tk
                from tkinter import messagebox
                root = tk.Tk()
                root.withdraw()
                messagebox.showerror("EDX montage error", str(exc), parent=root)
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
                "EDX montage created",
                "Created:\n\n" + "\n".join(str(path.resolve()) for path in outputs),
                parent=root,
            )
            root.destroy()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
