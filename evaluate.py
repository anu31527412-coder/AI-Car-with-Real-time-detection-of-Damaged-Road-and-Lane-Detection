"""
Simple evaluation helper for YOLO/Ultralytics models.

Usage:
    python evaluate.py --data data.yaml --model best.pt --imgsz 640 --batch 8

Requirements:
- ultralytics installed (same env as app)
- `data.yaml` in YOLO format (with validation path)

What it does:
- Loads `best.pt` with Ultralytics
- Runs model.val(...) which prints out mAP@0.5, mAP@0.5:0.95, precision, recall
- Saves summary to `evaluation_report.txt`

Note: If you don't have a `data.yaml`/validation set, see suggestions below to create one.
"""

import argparse
import sys
from ultralytics import YOLO


def run_val(model_path, data_yaml, imgsz=640, batch=8, device=None):
    model = YOLO(model_path)
    print(f"Running validation: model={model_path}, data={data_yaml}, imgsz={imgsz}, batch={batch}")

    # The `val` method prints metrics to console and returns a Results object.
    # We call it and also capture the returned object for programmatic access.
    res = model.val(data=data_yaml, imgsz=imgsz, batch=batch, device=device)

    # Print basic result object info
    print("\nValidation completed. Result object:")
    try:
        print(res)  # Ultralytics prints a human-readable summary
    except Exception:
        pass

    # Write output to file for review
    try:
        with open('evaluation_report.txt', 'w', encoding='utf-8') as f:
            f.write('Validation summary for model: ' + str(model_path) + '\n')
            f.write(str(res) + '\n')
        print("Saved summary to evaluation_report.txt")
    except Exception as e:
        print(f"Could not write report file: {e}")

    return res


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate YOLO model (Ultralytics)')
    parser.add_argument('--data', required=True, help='Path to data.yaml (YOLO format)')
    parser.add_argument('--model', default='best.pt', help='Path to model weights')
    parser.add_argument('--imgsz', type=int, default=640, help='Image size for validation')
    parser.add_argument('--batch', type=int, default=8, help='Batch size')
    parser.add_argument('--device', default=None, help='Device to use (e.g., 0 or cpu)')

    args = parser.parse_args()

    try:
        run_val(args.model, args.data, imgsz=args.imgsz, batch=args.batch, device=args.device)
    except Exception as e:
        print(f"Error running validation: {e}")
        sys.exit(1)
