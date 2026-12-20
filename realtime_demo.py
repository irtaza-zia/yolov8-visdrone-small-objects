"""Real-time YOLOv8 detection on a webcam / camera stream / video file, with FPS overlay and recording.

    python realtime_demo.py --weights best.pt --source 0              # webcam
    python realtime_demo.py --weights best.pt --source clip.mp4       # video file
    python realtime_demo.py --weights best.pt --source rtsp://...     # IP or drone camera
Press q to stop early.
"""
import argparse
import time

import cv2
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default='best.pt')
    ap.add_argument('--source', default='0')
    ap.add_argument('--imgsz', type=int, default=1024)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--seconds', type=float, default=20)
    ap.add_argument('--out', default='demo_output.mp4')
    ap.add_argument('--no-show', action='store_true', help='no preview window (for Colab / Kaggle)')
    args = ap.parse_args()

    model = YOLO(args.weights)
    source = int(args.source) if args.source.isdigit() else args.source
    live = isinstance(source, int) or str(source).startswith(('rtsp://', 'http://', 'https://'))
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f'could not open {args.source}')

    def detect(frame):
        t0 = time.perf_counter()
        res = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        return res, time.perf_counter() - t0

    # a live stream is recorded at the speed it is processed, so the warm-up frames
    # are used to measure that speed; a file keeps its own frame rate
    if live:
        times = []
        for _ in range(20):
            ok, frame = cap.read()
            if not ok:
                raise SystemExit('stream ended during warm-up')
            times.append(detect(frame)[1])
        out_fps = max(1.0, 1 / (sum(times[5:]) / len(times[5:])))
    else:
        out_fps = cap.get(cv2.CAP_PROP_FPS) or 25

    writer = None
    fps = None
    n_frames = 0
    start = time.time()
    while True:
        if live and time.time() - start > args.seconds:
            break
        if not live and n_frames >= args.seconds * out_fps:
            break
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        res, _ = detect(frame)
        annotated = res.plot(line_width=2)              # boxes, class names and confidences
        dt = time.perf_counter() - t0
        fps = 1 / dt if fps is None else 0.9 * fps + 0.1 / dt

        text = f'FPS: {fps:.1f}   objects: {len(res.boxes)}'
        cv2.putText(annotated, text, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(annotated, text, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(annotated, 'YOLOv8s fine-tuned on VisDrone', (15, annotated.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        if writer is None:
            h, w = annotated.shape[:2]
            writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*'mp4v'), out_fps, (w, h))
        writer.write(annotated)
        n_frames += 1

        if not args.no_show:
            cv2.imshow('YOLOv8 real-time detection', annotated)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print(f'{n_frames} frames written to {args.out} at {out_fps:.1f} fps, mean processing speed {fps:.1f} FPS')


if __name__ == '__main__':
    main()
