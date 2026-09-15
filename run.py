import argparse
import os
import sys
import time
import cv2
from ultralytics import YOLO

def parse_args():
    parser = argparse.ArgumentParser(
        description="Worker Safety PPE Detection Runner - YOLO Real-time Monitoring"
    )
    parser.add_argument(
        "--source", "-s",
        type=str,
        default="assets/demo.mp4",
        help="Path to video file, image file, or webcam index (e.g., '0' for default webcam, or 'assets/demo.mp4')"
    )
    parser.add_argument(
        "--weights", "-w",
        type=str,
        default="best.pt",
        help="Path to trained YOLO model weights (.pt file)"
    )
    parser.add_argument(
        "--conf", "-c",
        type=float,
        default=0.40,
        help="Confidence threshold for object detection (0.0 to 1.0)"
    )
    parser.add_argument(
        "--save", "-o",
        type=str,
        default=None,
        help="Path to save annotated output video (e.g., 'output_demo.mp4')"
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Disable interactive window display (useful for headless servers)"
    )
    return parser.parse_args()

def main():
    args = parse_args()

    # Verify model file existence
    if not os.path.exists(args.weights):
        print(f"[ERROR] Model weights file '{args.weights}' not found.")
        print("Please ensure 'best.pt' is present in the project directory.")
        sys.exit(1)

    print(f"==================================================")
    print(f" Worker Safety PPE Detection System")
    print(f"==================================================")
    print(f" Loading model: {args.weights}")
    model = YOLO(args.weights)

    # Determine input source
    source = args.source
    if source.isdigit():
        source = int(source)
        print(f" Input source: Webcam (Index {source})")
    else:
        if not os.path.exists(source):
            # Fallback check for root video file if assets/demo.mp4 not found directly
            if os.path.exists("Trail Videos.mp4"):
                source = "Trail Videos.mp4"
                print(f" Input source: {source}")
            elif os.path.exists("assets/demo.mp4"):
                source = "assets/demo.mp4"
                print(f" Input source: {source}")
            else:
                print(f"[WARNING] Input source '{args.source}' not found. Falling back to default webcam (0)...")
                source = 0
        else:
            print(f" Input source: {source}")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Unable to open video source: {source}")
        sys.exit(1)

    # Video Writer setup if --save is requested
    writer = None
    if args.save:
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.save, fourcc, fps, (width, height))
        print(f" Saving output video to: {args.save}")

    window_name = "Worker Safety PPE Detection"
    print(f" Detection confidence threshold: {args.conf}")
    print(" Starting detection loop... Press 'q' to quit, 'space' to pause.")
    print(f"==================================================")

    paused = False

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("End of video stream reached.")
                break

            # Run inference
            results = model(frame, conf=args.conf, verbose=False)
            annotated_frame = results[0].plot()

            # Save frame if output writer configured
            if writer is not None:
                writer.write(annotated_frame)

            # Display frame
            if not args.no_show:
                cv2.imshow(window_name, annotated_frame)

        # Key handling
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("User requested exit.")
            break
        elif key == ord(' '):
            paused = not paused
            status = "PAUSED" if paused else "RESUMED"
            print(f"Stream {status}")

    cap.release()
    if writer is not None:
        writer.release()
        print(f"Output video successfully saved to {args.save}")
    cv2.destroyAllWindows()
    print("Worker Safety PPE Detection finished.")

if __name__ == "__main__":
    main()