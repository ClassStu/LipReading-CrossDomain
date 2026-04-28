from __future__ import annotations

import argparse

from openlip_dg.preprocess import video_to_roi_npy


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a video into a demo lip ROI .npy file.")
    parser.add_argument("video")
    parser.add_argument("output")
    parser.add_argument("--size", type=int, default=96)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    output = video_to_roi_npy(args.video, args.output, size=args.size, max_frames=args.max_frames)
    print(f"saved {output}")


if __name__ == "__main__":
    main()
