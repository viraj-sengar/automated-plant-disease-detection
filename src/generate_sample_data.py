"""Synthetic PlantVillage-style leaf dataset generator for immediate end-to-end execution.

When the full Kaggle PlantVillage dataset (~54,000 images, 38 classes) is available at
`data/PlantVillage`, pass `--data-dir data/PlantVillage` to `src/train.py`. Otherwise,
this module generates realistic leaf images with distinct leaf silhouettes, venation,
and pathology patterns (blight rings, rust pustules, powdery mildew, bacterial spots,
viral yellowing) so preprocessing, model training, Grad-CAM, and the web app run cleanly.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, Resampling

from src.config import BASE_DIR, DEFAULT_SAMPLE_DATA_DIR, IMAGE_SIZE, RANDOM_SEED

DEMO_CLASSES: tuple[str, ...] = (
    "Apple___Apple_scab",
    "Apple___healthy",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___healthy",
)


def _draw_leaf_silhouette(
    rng: np.random.Generator,
    size: int,
    base_green: tuple[int, int, int],
    crop_style: str = "oval",
) -> tuple[Image.Image, np.ndarray]:
    """Render a natural textured leaf onto a soft soil/lab background and return (image, mask)."""
    bg_shade = int(rng.integers(185, 225))
    bg_color = (bg_shade + int(rng.integers(-8, 8)), bg_shade + int(rng.integers(-5, 8)), bg_shade - 10)
    img = Image.new("RGB", (size, size), bg_color)
    mask = Image.new("L", (size, size), 0)

    draw = ImageDraw.Draw(img)
    mask_draw = ImageDraw.Draw(mask)

    cx = size // 2 + int(rng.integers(-12, 13))
    cy = size // 2 + int(rng.integers(-10, 11))
    narrow = crop_style == "corn"
    rx = int(size * (0.15 if narrow else (0.34 if crop_style == "potato" else 0.28)) * rng.uniform(0.92, 1.10))
    ry = int(size * (0.42 if narrow else 0.37) * rng.uniform(0.92, 1.08))

    # Build crop-specific leaf polygon (serrated apple, lobed tomato, broad potato, narrow corn)
    angles = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    pts: list[tuple[float, float]] = []
    for theta in angles:
        taper = 1.0 - 0.28 * max(0.0, -np.sin(theta))
        if crop_style == "tomato":
            # Distinct lobed tomato leaflet silhouette
            lobe = 1.0 + 0.16 * np.cos(7 * theta)
        elif crop_style == "apple":
            # Fine serrated apple leaf edge
            lobe = 1.0 + 0.05 * np.sin(24 * theta)
        elif crop_style == "potato":
            # Broad rounded potato leaflet
            lobe = 1.0 + 0.04 * np.cos(3 * theta)
        else:
            lobe = 1.0 + 0.03 * np.sin(4 * theta + rng.uniform(0, 1))
        px = cx + rx * np.cos(theta) * taper * lobe
        py = cy + ry * np.sin(theta)
        pts.append((float(px), float(py)))

    draw.polygon(pts, fill=base_green)
    mask_draw.polygon(pts, fill=255)

    # Stem petiole
    stem_color = (max(20, base_green[0] - 10), max(30, base_green[1] - 25), max(10, base_green[2] - 10))
    draw.line([(cx, cy + ry - 8), (cx + int(rng.integers(-8, 9)), min(size - 4, cy + ry + 24))], fill=stem_color, width=5)

    # Midrib and lateral veins
    vein_color = (
        min(255, base_green[0] + 22),
        min(255, base_green[1] + 26),
        min(255, base_green[2] + 10),
    )
    draw.line([(cx, cy - ry + 10), (cx, cy + ry - 6)], fill=vein_color, width=3)
    num_veins = 6 if not narrow else 8
    for i in range(1, num_veins):
        vy = cy - ry + int((2 * ry * i) / num_veins)
        span = int(rx * 0.72 * np.sin(np.pi * i / num_veins))
        draw.line([(cx, vy), (cx - span, vy - int(span * 0.35))], fill=vein_color, width=2)
        draw.line([(cx, vy), (cx + span, vy - int(span * 0.35))], fill=vein_color, width=2)

    # Subtle rotation for orientation diversity
    angle = float(rng.uniform(-22, 22))
    img = img.rotate(angle, resample=Resampling.BILINEAR, fillcolor=bg_color)
    mask = mask.rotate(angle, resample=Resampling.NEAREST, fillcolor=0)
    return img, np.array(mask) > 128


def _apply_pathology(
    img: Image.Image,
    leaf_mask: np.ndarray,
    class_name: str,
    rng: np.random.Generator,
) -> Image.Image:
    """Paint class-specific disease symptoms onto the leaf mask region."""
    arr = np.array(img, dtype=np.float32)
    ys, xs = np.where(leaf_mask)
    if len(ys) == 0:
        return img

    draw = ImageDraw.Draw(img)

    def pick_leaf_point() -> tuple[int, int]:
        idx = int(rng.integers(0, len(ys)))
        return int(xs[idx]), int(ys[idx])

    if "healthy" in class_name.lower():
        # Subtle natural chlorophyll variation only
        noise = rng.normal(0, 4.0, size=arr.shape)
        arr[leaf_mask] = np.clip(arr[leaf_mask] + noise[leaf_mask], 0, 255)
        return Image.fromarray(arr.astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=0.5))

    if "Apple_scab" in class_name:
        for _ in range(int(rng.integers(7, 15))):
            px, py = pick_leaf_point()
            r = int(rng.integers(6, 15))
            draw.ellipse((px - r, py - r, px + r, py + r), fill=(68, 66, 38), outline=(42, 40, 25))

    elif "Common_rust" in class_name:
        for _ in range(int(rng.integers(25, 45))):
            px, py = pick_leaf_point()
            rx_p = int(rng.integers(3, 6))
            ry_p = int(rng.integers(5, 10))
            draw.ellipse((px - rx_p, py - ry_p, px + rx_p, py + ry_p), fill=(158, 72, 24), outline=(195, 128, 45))

    elif "Early_blight" in class_name:
        # Target-like concentric brown rings with yellow chlorotic halo
        for _ in range(int(rng.integers(4, 9))):
            px, py = pick_leaf_point()
            r_outer = int(rng.integers(14, 24))
            draw.ellipse((px - r_outer, py - r_outer, px + r_outer, py + r_outer), fill=(196, 175, 48))
            r_mid = int(r_outer * 0.75)
            draw.ellipse((px - r_mid, py - r_mid, px + r_mid, py + r_mid), fill=(102, 62, 30))
            r_in = int(r_outer * 0.42)
            draw.ellipse((px - r_in, py - r_in, px + r_in, py + r_in), fill=(64, 38, 22))

    elif "Late_blight" in class_name:
        # Large irregular water-soaked dark necrotic blotches with pale margin
        for _ in range(int(rng.integers(3, 6))):
            px, py = pick_leaf_point()
            rw = int(rng.integers(22, 38))
            rh = int(rng.integers(18, 34))
            draw.ellipse((px - rw - 4, py - rh - 4, px + rw + 4, py + rh + 4), fill=(185, 198, 165))
            draw.ellipse((px - rw, py - rh, px + rw, py + rh), fill=(48, 44, 34))

    elif "Yellow_Leaf_Curl_Virus" in class_name:
        # Marginal yellowing & upward curl mottling
        arr = np.array(img, dtype=np.float32)
        h, w, _ = arr.shape
        yy, xx = np.mgrid[0:h, 0:w]
        dist_center = np.sqrt(((xx - w / 2) / (w * 0.3)) ** 2 + ((yy - h / 2) / (h * 0.35)) ** 2)
        yellow_zone = leaf_mask & (dist_center > 0.52)
        arr[yellow_zone, 0] = np.clip(arr[yellow_zone, 0] + 105, 0, 255)
        arr[yellow_zone, 1] = np.clip(arr[yellow_zone, 1] + 85, 0, 255)
        arr[yellow_zone, 2] = np.clip(arr[yellow_zone, 2] - 20, 0, 255)
        img = Image.fromarray(arr.astype(np.uint8))

    # Keep background clean outside leaf mask and add realistic camera grain
    final_arr = np.array(img, dtype=np.float32)
    orig_arr = np.array(img, dtype=np.float32)
    grain = rng.normal(0, 3.5, size=final_arr.shape)
    final_arr = np.where(leaf_mask[:, :, None], np.clip(final_arr + grain, 0, 255), orig_arr)
    return Image.fromarray(final_arr.astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=0.6))


def _crop_base_color(class_name: str, rng: np.random.Generator) -> tuple[tuple[int, int, int], str]:
    if class_name.startswith("Corn"):
        return (int(rng.integers(64, 88)), int(rng.integers(135, 165)), int(rng.integers(38, 56))), "corn"
    if class_name.startswith("Apple"):
        return (int(rng.integers(42, 62)), int(rng.integers(112, 138)), int(rng.integers(44, 62))), "apple"
    if class_name.startswith("Potato"):
        return (int(rng.integers(72, 96)), int(rng.integers(132, 158)), int(rng.integers(52, 72))), "potato"
    return (int(rng.integers(45, 68)), int(rng.integers(126, 156)), int(rng.integers(36, 54))), "tomato"


def generate_sample_dataset(
    output_dir: Path | str = DEFAULT_SAMPLE_DATA_DIR,
    images_per_class: int = 60,
    image_size: int = IMAGE_SIZE,
    seed: int = RANDOM_SEED,
    overwrite: bool = False,
) -> Path:
    """Create a multi-class PlantVillage-compatible dataset directory on disk."""
    out_path = Path(output_dir)
    rng = np.random.default_rng(seed)

    for class_name in DEMO_CLASSES:
        class_dir = out_path / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        existing = list(class_dir.glob("*.jpg"))
        if not overwrite and len(existing) >= images_per_class:
            continue

        for idx in range(images_per_class):
            base_color, crop_style = _crop_base_color(class_name, rng)
            leaf_img, leaf_mask = _draw_leaf_silhouette(rng, image_size, base_color, crop_style=crop_style)
            final_img = _apply_pathology(leaf_img, leaf_mask, class_name, rng)
            final_img.save(class_dir / f"{class_name}_{idx:03d}.jpg", quality=92)

    # Also export 5 crisp showcase test leaves to `samples/` for easy UI upload testing
    samples_dir = BASE_DIR / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    showcase_classes = [
        "Tomato___Early_blight",
        "Tomato___Late_blight",
        "Tomato___healthy",
        "Corn_(maize)___Common_rust_",
        "Potato___Early_blight",
    ]
    for cls in showcase_classes:
        base_color, crop_style = _crop_base_color(cls, rng)
        leaf_img, leaf_mask = _draw_leaf_silhouette(rng, image_size, base_color, crop_style=crop_style)
        final_img = _apply_pathology(leaf_img, leaf_mask, cls, rng)
        safe_name = cls.replace("(", "").replace(")", "").replace(" ", "_")
        final_img.save(samples_dir / f"sample_{safe_name}.jpg", quality=95)

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PlantVillage-format demo dataset.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_SAMPLE_DATA_DIR)
    parser.add_argument("--images-per-class", type=int, default=60)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    out = generate_sample_dataset(args.output_dir, images_per_class=args.images_per_class, overwrite=args.overwrite)
    print(f"Generated sample dataset at: {out} ({len(DEMO_CLASSES)} classes, {args.images_per_class} images/class)")


if __name__ == "__main__":
    main()
