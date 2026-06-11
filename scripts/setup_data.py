"""
Data setup helper.

Modes
-----
synthetic   Generate 5 synthetic cross-season image pairs (no download needed).
            Useful for verifying the pipeline before obtaining the real dataset.

instructions  Print the CMU-Seasons download instructions.

Usage
-----
    python scripts/setup_data.py --mode synthetic
    python scripts/setup_data.py --mode instructions
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def make_synthetic_pair(
    idx: int,
    summer_dir: Path,
    winter_dir: Path,
    size: tuple[int, int] = (640, 480),
) -> tuple[Path, Path]:
    """
    Generate one synthetic cross-season pair.

    Summer image -- warm colour cast + textured ground + green foliage.
    Winter image -- cold blue cast + white snow cover + bare-branch silhouettes.
    Both images share the same structural layout so matches can be found.
    """
    W, H = size
    rng = np.random.default_rng(seed=idx * 42)

    # -- Shared structural skeleton -----------------------------------------
    base = rng.integers(60, 180, (H, W, 3), dtype=np.uint8)

    # Structural elements: vertical edges (buildings / trees)
    for _ in range(20):
        x = rng.integers(10, W - 10)
        thickness = rng.integers(5, 25)
        colour = rng.integers(80, 200, 3).tolist()
        cv2.rectangle(base, (x, 0), (x + thickness, H), colour, -1)

    # Horizontal stripe -- road / path
    road_y = int(H * 0.65)
    base[road_y : road_y + 60] = rng.integers(90, 140, (60, W, 3), dtype=np.uint8)

    # Corner feature blobs (reliable landmarks across seasons)
    for cx, cy in [(80, 80), (W - 80, 80), (W // 2, H // 2),
                    (80, H - 80), (W - 80, H - 80)]:
        cv2.circle(base, (cx, cy), 25, rng.integers(50, 200, 3).tolist(), -1)

    # -- Summer variant -----------------------------------------------------
    summer = base.copy().astype(np.float32)
    # Warm tint: boost R, drop B
    summer[:, :, 2] = np.clip(summer[:, :, 2] * 1.3, 0, 255)
    summer[:, :, 0] = np.clip(summer[:, :, 0] * 0.75, 0, 255)
    # Green foliage blobs above road
    for _ in range(15):
        cx = rng.integers(0, W)
        cy = rng.integers(0, road_y)
        r = rng.integers(10, 40)
        green = np.array([20, rng.integers(100, 200), 20], dtype=np.float32)
        mask_y, mask_x = np.ogrid[:H, :W]
        mask = (mask_x - cx) ** 2 + (mask_y - cy) ** 2 < r ** 2
        summer[mask] = summer[mask] * 0.4 + green * 0.6

    summer_bgr = np.clip(summer, 0, 255).astype(np.uint8)

    # -- Winter variant -----------------------------------------------------
    winter = base.copy().astype(np.float32)
    # Cold tint: boost B, drop R
    winter[:, :, 0] = np.clip(winter[:, :, 0] * 1.3, 0, 255)
    winter[:, :, 2] = np.clip(winter[:, :, 2] * 0.70, 0, 255)
    # Snow cover on ground
    snow_mask = np.zeros((H, W), dtype=bool)
    snow_mask[road_y:] = True
    winter[snow_mask] = np.clip(winter[snow_mask] * 0.3 + 220, 0, 255)
    # Mild snow on vertical structures
    winter[:road_y, ::3] = np.clip(winter[:road_y, ::3] * 0.5 + 180, 0, 255)
    # Slight Gaussian blur to simulate snow softening textures
    winter_bgr = np.clip(winter, 0, 255).astype(np.uint8)
    winter_bgr = cv2.GaussianBlur(winter_bgr, (3, 3), 0)

    # -- Save ---------------------------------------------------------------
    s_path = summer_dir / f"summer_{idx:04d}.jpg"
    w_path = winter_dir / f"winter_{idx:04d}.jpg"
    cv2.imwrite(str(s_path), summer_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(w_path), winter_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"  Generated pair {idx:02d}: {s_path.name}  <->  {w_path.name}")
    return s_path, w_path


def generate_synthetic(data_dir: Path, n_pairs: int = 5) -> None:
    summer_dir = data_dir / "summer"
    winter_dir = data_dir / "winter"
    summer_dir.mkdir(parents=True, exist_ok=True)
    winter_dir.mkdir(parents=True, exist_ok=True)

    pair_list_path = data_dir / "pair_list.txt"
    pairs = []
    print(f"Generating {n_pairs} synthetic cross-season pairs ...")
    for i in range(n_pairs):
        s, w = make_synthetic_pair(i, summer_dir, winter_dir)
        pairs.append((s, w))

    with open(pair_list_path, "w") as f:
        f.write("# summer_path,winter_path\n")
        for s, w in pairs:
            f.write(f"{s},{w}\n")

    print(f"\nPair list written -> {pair_list_path}")
    print("Run  python scripts/task1_match.py  to start the pipeline.")


def print_instructions() -> None:
    print(
        """
CMU-Seasons Dataset
===================
1. Visit  https://data.ciirc.cvut.cz/public/projects/2020VisualLocalization/Extended-CMU-Seasons/
2. Download the image slices for any two matching sequences (e.g. slice2).
3. Organise images as:
       data/summer/<image>.jpg   (summer / spring images)
       data/winter/<image>.jpg   (winter / snow images)
4. Write a pair_list.txt file under data/ with lines:
       data/summer/img_0001.jpg,data/winter/img_0001.jpg
       ...
5. Run  python scripts/task1_match.py

Alternatively, use  python scripts/setup_data.py --mode synthetic
to test the full pipeline without downloading the dataset.
"""
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Set up data for the matching pipeline.")
    parser.add_argument(
        "--mode",
        choices=["synthetic", "instructions"],
        default="synthetic",
        help="'synthetic' creates test images; 'instructions' prints download guide.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data",
        help="Root data directory (default: ./data).",
    )
    parser.add_argument(
        "--n-pairs",
        type=int,
        default=5,
        help="Number of synthetic pairs to generate (default: 5).",
    )
    args = parser.parse_args()

    if args.mode == "synthetic":
        generate_synthetic(args.data_dir, args.n_pairs)
    else:
        print_instructions()


if __name__ == "__main__":
    main()
