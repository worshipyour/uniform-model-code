#!/usr/bin/env python3
"""Generate a YOLOv8 SegmentPose toy dataset: white squares on black backgrounds.

Combined label order per object:
    class cx cy w h  kpt1_x kpt1_y vis1 ... kpt4_x kpt4_y vis4  seg_x1 seg_y1 ... seg_x4 seg_y4
All geometric coordinates are normalized to [0, 1].
"""

import argparse
import random
from pathlib import Path

import cv2
import numpy as np


def generate_dataset(root: Path, image_size: int, train_count: int, val_count: int, seed: int):
    root = root.expanduser().resolve()
    rng = random.Random(seed)
    min_side = max(20, round(image_size * 0.12))
    max_side = round(image_size * 0.42)
    margin = max(8, round(image_size * 0.04))
    if image_size < 128 or max_side + 2 * margin >= image_size:
        raise ValueError('Please use --imgsz >= 128')

    for split, count in [('train2017', train_count), ('val2017', val_count)]:
        image_dir = root / 'images' / split
        label_dir = root / 'labels' / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        paths = []

        for index in range(1, count + 1):
            # Random axis-aligned square, entirely within the image.
            side = rng.randint(min_side, max_side)
            x1 = rng.randint(margin, image_size - side - margin)
            y1 = rng.randint(margin, image_size - side - margin)
            x2, y2 = x1 + side, y1 + side

            image = np.zeros((image_size, image_size, 3), dtype=np.uint8)
            image[y1:y2, x1:x2] = 255

            filename = f'{index:06d}'
            image_path = image_dir / f'{filename}.png'
            label_path = label_dir / f'{filename}.txt'
            if not cv2.imwrite(str(image_path), image):
                raise OSError(f'Failed to write image: {image_path}')

            # Four corner points, in clockwise order, starting top-left.
            corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
            normalized = [(x / image_size, y / image_size) for x, y in corners]
            cx = (x1 + x2) / (2 * image_size)
            cy = (y1 + y2) / (2 * image_size)
            bw = side / image_size
            bh = side / image_size

            tokens = ['0', *(f'{v:.6f}' for v in (cx, cy, bw, bh))]
            # 4 pose keypoints; visibility=2 (annotated and visible).
            for x, y in normalized:
                tokens.extend((f'{x:.6f}', f'{y:.6f}', '2'))
            # Instance segmentation polygon from the exact same four corners.
            for x, y in normalized:
                tokens.extend((f'{x:.6f}', f'{y:.6f}'))

            assert len(tokens) == 25, f'Expected 25 columns, got {len(tokens)}'
            label_path.write_text(' '.join(tokens) + '\n', encoding='utf-8')
            paths.append(f'./images/{split}/{filename}.png')

        (root / f'{split}.txt').write_text('\n'.join(paths) + '\n', encoding='utf-8')
        print(f'{split}: {count} images and {count} labels')

    yaml_text = f'''# Synthetic square dataset for yolov8_segment_pose
path: {root.as_posix()}
train: train2017.txt
val: val2017.txt

nc: 1
names:
  0: square

# Top-left, top-right, bottom-right, bottom-left
kpt_shape: [4, 3]
flip_idx: [1, 0, 3, 2]
'''
    (root / 'data.yaml').write_text(yaml_text, encoding='utf-8')
    print(f'\nDataset: {root}')
    print(f'YAML:    {root / "data.yaml"}')
    print('Each label line: 1 class + 4 box + 12 pose + 8 polygon = 25 values')


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic YOLO SegmentPose squares')
    parser.add_argument('--out', type=Path, default=Path('datasets/square_segpose'))
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--train', type=int, default=50)
    parser.add_argument('--val', type=int, default=50)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    generate_dataset(args.out, args.imgsz, args.train, args.val, args.seed)


if __name__ == '__main__':
    main()

