"""Grader entry point: run detection on an image and print/save results."""

import argparse

import cv2

from src.detect import process_image


def main():
    parser = argparse.ArgumentParser(description="Enhanced Road Sign Detection")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument(
        "--output", default="output.png", help="Path to save annotated image"
    )
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    results, annotated = process_image(image)

    print(results)
    cv2.imwrite(args.output, annotated)


if __name__ == "__main__":
    main()
