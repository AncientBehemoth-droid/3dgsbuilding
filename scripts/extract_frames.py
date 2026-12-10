"""Video → frames. ffmpeg wrapper, no logic beyond a scale filter."""
import argparse, os, subprocess

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--max_side", type=int, default=1600)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    vf = (f"fps={args.fps},"
          f"scale='if(gt(iw,ih),min(iw,{args.max_side}),-2)':"
          f"'if(gt(iw,ih),-2,min(ih,{args.max_side}))'")
    cmd = ["ffmpeg", "-y", "-i", args.video, "-vf", vf, "-q:v", "2",
           os.path.join(args.out, "%05d.jpg")]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"extracted {len(os.listdir(args.out))} frames to {args.out}")

if __name__ == "__main__":
    main()