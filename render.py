#!/usr/bin/env python3
"""Render a predicted [T,56] motion array as an opaque FLAME head animation.

FLAME 2020 assets must be obtained separately from the official provider.
Rendering defaults to CPU and needs FFmpeg with libx264, not OpenGL/PyTorch3D.
Only load a trusted FLAME pickle. Identity shape and audio are optional.
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", type=Path, required=True, help="Prediction NPY with shape [T,56].")
    parser.add_argument("--flame-model", type=Path, required=True,
                        help="Trusted FLAME 2020 generic_model.pkl obtained from the official site.")
    parser.add_argument("--output", type=Path, required=True, help="New output .mp4 file.")
    parser.add_argument("--identity-npz", type=Path,
                        help="Optional target NPZ with shape coefficients. Otherwise use zero shape.")
    parser.add_argument("--audio", type=Path, help="Optional audio track to mux into the animation.")
    parser.add_argument("--device", default="cpu", help="FLAME geometry device, cpu or cuda:N.")
    parser.add_argument("--image-size", type=int, default=512,
                        help="Video width; height is 1.5 times width. Must be a multiple of four.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-frames", type=int, help="Render only a prefix for a quick preview.")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable name or path.")
    parser.add_argument("--no-neck-smoothing", action="store_true",
                        help="Disable the original seven-frame display-only neck smoothing.")
    parser.add_argument("--overwrite", action="store_true", help="Explicitly replace an existing output.")
    return parser


def load_identity_shape(path):
    import numpy as np

    shape = np.zeros(100, dtype=np.float32)
    if path is None:
        return shape
    with np.load(path, allow_pickle=False) as source:
        if "shape" not in source:
            raise ValueError("The identity NPZ must contain a shape array")
        value = np.asarray(source["shape"], dtype=np.float32)
    if value.ndim == 2 and len(value) > 0:
        value = value[0]
    if value.ndim != 1 or value.size < 1 or not np.isfinite(value).all():
        raise ValueError("Identity shape must be a finite [D] or [T,D] array")
    count = min(100, len(value))
    shape[:count] = value[:count]
    return shape


def stop_encoder(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    if process is not None and process.stdin is not None and not process.stdin.closed:
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass


def encode_video(ffmpeg, path, frames, width, height, log_path):
    import numpy as np
    from utils.software_renderer import verify_visible

    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s:v", "{}x{}".format(width, height),
               "-r", "25", "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(path)]
    process = None
    with log_path.open("wb") as log:
        try:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log,
                                       stdout=subprocess.DEVNULL)
            for index, frame in enumerate(frames):
                if index == 0:
                    verify_visible(frame)
                process.stdin.write(np.ascontiguousarray(frame).tobytes())
                if (index + 1) % 25 == 0:
                    print("Rendered {} frames".format(index + 1), flush=True)
            process.stdin.close()
            returncode = process.wait()
        except BrokenPipeError:
            stop_encoder(process)
            log.flush()
            raise RuntimeError("FFmpeg stopped while encoding:\n{}".format(
                log_path.read_text(encoding="utf-8", errors="replace"))) from None
        finally:
            stop_encoder(process)
    if returncode:
        raise RuntimeError("FFmpeg failed:\n{}".format(
            log_path.read_text(encoding="utf-8", errors="replace")))


def mux_audio(ffmpeg, video, audio, output, duration):
    # Pad short audio with silence and trim long audio to the video. Do not
    # shorten a motion sequence merely because its optional audio ends sooner.
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
               "-i", str(video), "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0",
               "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-af", "apad",
               "-shortest", "-t", "{:.9f}".format(duration),
               "-movflags", "+faststart", str(output)]
    result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if result.returncode:
        raise RuntimeError("FFmpeg audio mux failed:\n{}".format(
            result.stderr.decode("utf-8", errors="replace")))


def main(argv=None):
    args = build_parser().parse_args(argv)
    for path in (args.motion, args.flame_model, args.identity_npz, args.audio):
        if path is not None and not path.is_file():
            raise FileNotFoundError(path)
    if args.output.suffix.lower() != ".mp4":
        raise ValueError("--output must end with .mp4")
    if args.output.exists() and (not args.overwrite or not args.output.is_file()):
        raise FileExistsError("Output exists. Use a new filename or explicitly pass --overwrite.")
    if args.image_size < 128 or args.image_size % 4 or args.batch_size < 1:
        raise ValueError("image-size must be a multiple of four >=128, and batch-size must be positive")
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError("--max-frames must be positive")
    for source in (args.motion, args.flame_model, args.identity_npz, args.audio):
        if source is not None and source.resolve() == args.output.resolve():
            raise ValueError("The output must not overwrite an input file")
    ffmpeg = shutil.which(args.ffmpeg)
    if ffmpeg is None:
        raise FileNotFoundError("FFmpeg was not found. Install FFmpeg or pass --ffmpeg /path/to/ffmpeg.")

    import numpy as np
    import torch
    from utils.flame import FlameCanonicalizer, FlameGeometry, prediction_to_flame
    from utils.software_renderer import SoftwareMeshRenderer

    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Only CPU and CUDA geometry devices are supported")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use the default --device cpu.")
    motion = np.asarray(np.load(args.motion, allow_pickle=False), dtype=np.float32)
    if args.max_frames is not None:
        motion = motion[:args.max_frames]
    expression, pose = prediction_to_flame(motion, smooth=not args.no_neck_smoothing)
    shape = load_identity_shape(args.identity_npz)
    print("Generating {} FLAME frames on {}".format(len(expression), device), flush=True)
    flame = FlameGeometry(args.flame_model, device=str(device))
    neutral = flame.vertices(shape, np.zeros((1, 50), np.float32),
                             np.zeros((1, 6), np.float32), batch_size=1)[0]
    canonicalize = FlameCanonicalizer(neutral)
    vertices = flame.vertices(shape, expression, pose, batch_size=args.batch_size)
    width, height = args.image_size, args.image_size * 3 // 2
    renderer = SoftwareMeshRenderer(flame.faces, width, height)
    frames = (renderer.render(canonicalize(frame)) for frame in vertices)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".render-", dir=str(args.output.parent)) as directory:
        temporary = Path(directory)
        silent = temporary / "silent.mp4"
        encode_video(ffmpeg, silent, frames, width, height, temporary / "ffmpeg.log")
        ready = silent
        if args.audio is not None:
            ready = temporary / "with_audio.mp4"
            mux_audio(ffmpeg, silent, args.audio, ready, len(vertices) / 25.0)
        if not ready.is_file() or ready.stat().st_size == 0:
            raise RuntimeError("FFmpeg did not produce a video")
        if args.overwrite:
            os.replace(str(ready), str(args.output))
        else:
            # Commit without overwriting a file created by a concurrent run.
            os.link(str(ready), str(args.output))
    print("Saved {} frames at 25 FPS: {}".format(len(vertices), args.output), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
