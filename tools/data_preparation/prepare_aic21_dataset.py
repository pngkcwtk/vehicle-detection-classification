import csv
import shutil
from pathlib import Path

import cv2


ROOT = Path.cwd()  # run from the project root
AIC_ROOT = ROOT / "AIC21_Track1_Vehicle_Counting"
OUT_ROOT = ROOT / "aic21_prepared"
SAMPLE_FPS = 1.0
JPEG_QUALITY = 92


def ensure_dirs() -> None:
    for path in [
        OUT_ROOT / "docs",
        OUT_ROOT / "rois",
        OUT_ROOT / "movement_descriptions",
        OUT_ROOT / "screenshots_with_roi_and_movement",
        OUT_ROOT / "labels_and_stats",
        OUT_ROOT / "samples",
        OUT_ROOT / "frames_1fps",
        OUT_ROOT / "manifests",
    ]:
        path.mkdir(parents=True, exist_ok=True)


def copy_files(pattern: str, destination: Path) -> int:
    count = 0
    for src in AIC_ROOT.glob(pattern):
        if src.is_file():
            shutil.copy2(src, destination / src.name)
            count += 1
    return count


def base_camera(video_stem: str) -> str:
    return (
        video_stem.replace("_dawn", "")
        .replace("_rain", "")
        .replace("_snow", "")
    )


def extract_video(video_path: Path, writer: csv.DictWriter) -> tuple[int, float, int, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, round(fps / SAMPLE_FPS)) if fps else 1

    out_dir = OUT_ROOT / "frames_1fps" / video_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    frame_index = 0
    params = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_index % step == 0:
            timestamp_sec = frame_index / fps if fps else 0.0
            name = f"{video_path.stem}_frame_{frame_index:06d}_t{timestamp_sec:08.2f}.jpg"
            rel_path = Path("frames_1fps") / video_path.stem / name
            out_path = OUT_ROOT / rel_path
            if not out_path.exists():
                cv2.imwrite(str(out_path), frame, params)
            writer.writerow(
                {
                    "frame_path": str(rel_path).replace("\\", "/"),
                    "source_video": str(video_path.relative_to(ROOT)).replace("\\", "/"),
                    "video_name": video_path.name,
                    "base_camera": base_camera(video_path.stem),
                    "frame_index": frame_index,
                    "timestamp_sec": f"{timestamp_sec:.3f}",
                    "source_fps": f"{fps:.6f}",
                    "source_width": width,
                    "source_height": height,
                    "source_frame_count": frame_count,
                    "sample_fps": SAMPLE_FPS,
                }
            )
            saved += 1

        frame_index += 1

    cap.release()
    return saved, fps, width, height


def extract_frames() -> None:
    videos = sorted((AIC_ROOT / "Dataset_A").glob("*.mp4"))
    frame_manifest = OUT_ROOT / "manifests" / "frames_1fps_manifest.csv"
    video_manifest = OUT_ROOT / "manifests" / "videos_manifest.csv"

    with frame_manifest.open("w", encoding="utf-8", newline="") as frame_file, video_manifest.open(
        "w", encoding="utf-8", newline=""
    ) as video_file:
        frame_writer = csv.DictWriter(
            frame_file,
            fieldnames=[
                "frame_path",
                "source_video",
                "video_name",
                "base_camera",
                "frame_index",
                "timestamp_sec",
                "source_fps",
                "source_width",
                "source_height",
                "source_frame_count",
                "sample_fps",
            ],
        )
        video_writer = csv.DictWriter(
            video_file,
            fieldnames=[
                "video_name",
                "base_camera",
                "source_video",
                "source_fps",
                "source_width",
                "source_height",
                "source_frame_count",
                "extracted_frames",
            ],
        )
        frame_writer.writeheader()
        video_writer.writeheader()

        total_frames = 0
        for video in videos:
            saved, fps, width, height = extract_video(video, frame_writer)
            total_frames += saved
            cap = cv2.VideoCapture(str(video))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap.release()
            video_writer.writerow(
                {
                    "video_name": video.name,
                    "base_camera": base_camera(video.stem),
                    "source_video": str(video.relative_to(ROOT)).replace("\\", "/"),
                    "source_fps": f"{fps:.6f}",
                    "source_width": width,
                    "source_height": height,
                    "source_frame_count": frame_count,
                    "extracted_frames": saved,
                }
            )
            print(f"{video.name}: {saved} frames")

    print(f"total_extracted_frames={total_frames}")


def main() -> None:
    ensure_dirs()

    copied = {
        "docs": copy_files("*.pdf", OUT_ROOT / "docs") + copy_files("ReadMe.txt", OUT_ROOT / "docs"),
        "rois": copy_files("ROIs/*.txt", OUT_ROOT / "rois"),
        "movement_descriptions": copy_files(
            "movement_description/*.txt", OUT_ROOT / "movement_descriptions"
        ),
        "screenshots": copy_files(
            "screen_shot_with_roi_and_movement/*.jpg",
            OUT_ROOT / "screenshots_with_roi_and_movement",
        ),
        "labels_and_stats": copy_files("Dataset_A/*.txt", OUT_ROOT / "labels_and_stats")
        + copy_files("counting_gt_sample/*.csv", OUT_ROOT / "labels_and_stats"),
        "samples": copy_files("counting_gt_sample/*.mp4", OUT_ROOT / "samples"),
    }

    extract_frames()

    with (OUT_ROOT / "summary.txt").open("w", encoding="utf-8") as f:
        f.write("AIC21 prepared dataset\n")
        f.write(f"source={AIC_ROOT}\n")
        f.write(f"sample_fps={SAMPLE_FPS}\n")
        f.write(f"jpeg_quality={JPEG_QUALITY}\n")
        for key, value in copied.items():
            f.write(f"copied_{key}={value}\n")


if __name__ == "__main__":
    main()
