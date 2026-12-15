"""Render the 40-second Sightline film from recorded frames and the interactive model."""
import argparse
import base64
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "research/sightline"
CACHE = ROOT / ".aether/sightline"
FF = imageio_ffmpeg.get_ffmpeg_exe()
SECONDS, FPS = 40, 30
PREVIEW = (0, 2.8, 4.8, 8.3, 10.5, 11.9, 13.58, 14.4, 15.98, 16.7, 19.1,
           21.4, 24, 27.4, 31.9, 38.0)


def command(*args):
    return [FF, "-loglevel", "error", "-y", "-threads", "1", *map(str, args)]


def load_clips(page, work):
    for view, start in (("car", 84), ("drone", 109)):
        subprocess.run(command(
            "-i", WEB / "study" / (view + ".mp4"),
            "-vf", f"trim=start_frame={start}:end_frame=134,setpts=PTS-STARTPTS",
            "-start_number", start, "-q:v", 1, "-threads", 1, work / (view + "%d.jpg")
        ), check=True)
        for index in range(start, 134):
            key = f"{view}{index}"
            data = base64.b64encode((work / (key + ".jpg")).read_bytes()).decode()
            page.evaluate("([n,url])=>SightlineFilm.add(n,url)", [key, "data:image/jpeg;base64," + data])


def frame(page, sec):
    return base64.b64decode(page.evaluate("t=>SightlineFilm.render(t)", sec), validate=True)


def previews(page, work):
    for index, sec in enumerate(PREVIEW):
        (work / f"still{index}.jpg").write_bytes(frame(page, sec))
    subprocess.run(command("-i", work / "still%d.jpg", "-vf", "scale=272:340,tile=4x4",
                           "-frames:v", 1, "-threads", "1", "-q:v", 2, CACHE / "film-preview.jpg"),
                   check=True)


def export(page, work, target):
    movie = work / "Sightline.mp4"
    args = command(
        "-f", "image2pipe", "-framerate", FPS, "-vcodec", "mjpeg", "-i", "-", "-an",
        "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
        "-c:v", "libx264", "-threads", 2, "-preset", "fast", "-crf", 16,
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-movflags", "+faststart",
        "-metadata", "title=Sightline / What can the second driver see?",
        "-metadata", "artist=Hari", movie
    )
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        for i in range(FPS * SECONDS):
            proc.stdin.write(frame(page, i / FPS))
            if i % 60 == 0:
                print(f"{i / FPS:.0f}s of {SECONDS}s", flush=True)
        proc.stdin.close()
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, args)
    count, duration = imageio_ffmpeg.count_frames_and_secs(str(movie))
    if count != FPS * SECONDS or abs(SECONDS - duration) > .05:
        raise ValueError(f"Unexpected output: {count} frames, {duration} seconds")
    movie.replace(target)
    print(f"Verified {target}, {count} frames in {duration}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="Render a contact sheet only")
    parser.add_argument("--out", type=Path, default=WEB / "Sightline.mp4")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=CACHE) as folder, sync_playwright() as pw:
        work = Path(folder)
        browser = pw.chromium.launch(channel="chrome", headless=True, timeout=120_000)
        try:
            page = browser.new_page(offline=True)
            page.on("pageerror", lambda err: print("Browser error:", err, flush=True))
            page.goto(WEB.with_suffix(".html").as_uri() + "#evidence", timeout=90_000)
            page.add_script_tag(path=WEB / "film.js")
            print("Renderer", page.evaluate("()=>SightlineFilm.init()"), flush=True)
            load_clips(page, work)
            if args.preview:
                previews(page, work)
            else:
                export(page, work, args.out)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
