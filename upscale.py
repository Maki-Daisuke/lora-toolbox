#!/usr/bin/env python3

import argparse
import cv2
import glob
import os
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer

INPUT_DIR = "/input"
OUTPUT_DIR = "/output"

# Initialize upsample using default values of inference_realesrgan.py in Real-ESRGAN package.
upsampler = RealESRGANer(
    scale=4,
    model_path="weights/RealESRGAN_x4plus.pth",
    dni_weight=None,
    model=RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                  num_block=23, num_grow_ch=32, scale=4),
    tile=0,
    tile_pad=10,
    pre_pad=0,
    half=False,
    gpu_id=None)


def main(args):
    # Get all image files in input directory
    for img_path in glob.glob(os.path.join(INPUT_DIR, '*.png')) + glob.glob(os.path.join(INPUT_DIR, '*.jpg')):
        print(f"Upscaling {img_path}...")
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        # Get image size
        height, width = img.shape[:2]
        while min([height, width]) < args.target_size:
            # If image is smaller than target size, upscale it
            img, _ = upsampler.enhance(img)
            height *= 4
            width *= 4
        # If image is larger than target size, downscale it
        if min([height, width]) > args.target_size:
            if height > width:
                new_width = args.target_size
                new_height = int(height * args.target_size / width)
            elif height < width:
                new_width = int(width * args.target_size / height)
                new_height = args.target_size
            else:
                new_width = new_height = args.target_size
            img = cv2.resize(img, (new_width, new_height),
                             interpolation=cv2.INTER_CUBIC)
        # Save image
        cv2.imwrite(os.path.join(OUTPUT_DIR, os.path.basename(img_path)), img)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-s', '--target-size', type=int,
                        default=1024, help='Target size of resized image(s)')
    args = parser.parse_args()
    main(args)
