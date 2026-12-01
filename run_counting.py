"""Run from any working directory. Paths resolve relative to this package."""
import argparse
import json
import os
from pathlib import Path

def main():
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description='YOLOv8m + ByteTrack + ConvNeXt counting')
    p.add_argument('--video', default='data/cam_7_sample_10s.mp4')
    p.add_argument('--output', default='outputs/counting_demo.mp4')
    p.add_argument('--start', type=float, default=0)
    p.add_argument('--end', type=float, default=10)
    p.add_argument('--frame-skip', type=int, default=1)
    p.add_argument('--config', default='configs/runtime.json')
    p.add_argument('--preview-sec', type=float, default=None)
    args = p.parse_args()
    def resolve(v):
        f = Path(v)
        return f if f.is_absolute() else root / f
    video, output = resolve(args.video), resolve(args.output)
    if not video.is_file(): raise FileNotFoundError(video)
    os.environ['VEHICLE_CONFIG'] = str(resolve(args.config))
    from src.vehicle_pipeline import count_vehicles, print_count_summary, preview_zone
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.preview_sec is not None:
        import matplotlib
        matplotlib.use('Agg')
        preview_zone(str(video), sec=args.preview_sec)
        import matplotlib.pyplot as plt
        preview = output.with_suffix('.zone.png')
        plt.savefig(preview, dpi=150, bbox_inches='tight')
        plt.close('all')
        print('Zone preview:', preview)
    counts, path = count_vehicles(str(video), str(output), start_sec=args.start,
                                  end_sec=args.end, frame_skip=args.frame_skip)
    print_count_summary(counts)
    report = dict(video=str(video), output=str(path), start_sec=args.start,
                  requested_end_sec=args.end, frame_skip=args.frame_skip,
                  counts=counts, total=sum(counts.values()),
                  note='Counts are tracker-ID based, not ground-truth unique vehicles.')
    output.with_suffix('.counts.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Saved:', path)

if __name__ == '__main__': main()
