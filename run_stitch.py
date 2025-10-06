import argparse, os, subprocess, sys

def run(cmd):
    print("+", " ".join(cmd))
    return subprocess.call(cmd)

def main():
    ap = argparse.ArgumentParser(description="Run CPU/GPU stitchers with optional visualization.")
    ap.add_argument("--mode", choices=["cpu","gpu"], default="cpu", help="Which pipeline to run")
    ap.add_argument("--left", required=True, help="Path to left image")
    ap.add_argument("--right", required=True, help="Path to right image")
    ap.add_argument("--vis", action="store_true", help="Also save matches.jpg (CPU vis)")
    ap.add_argument("--out", default=None, help="Output prefix for CPU vis pano")
    args = ap.parse_args()

    proj = "/content/gpupanorama"
    build = os.path.join(proj, "build")
    if not os.path.isdir(build):
        print("Build folder not found. Building ...")
        subprocess.check_call(["cmake","-S",proj,"-B",build,"-DCMAKE_BUILD_TYPE=Release"])
        subprocess.check_call(["cmake","--build",build,"-j"])

    if args.mode == "cpu":
        exe = os.path.join(build, "cpu_stitch")
        if not os.path.exists(exe): sys.exit("cpu_stitch not built.")
        rc = run([exe, args.left, args.right])
        if rc!=0: sys.exit(rc)
        if args.vis:
            vis_exe = os.path.join(build, "cpu_vis")
            if not os.path.exists(vis_exe): sys.exit("cpu_vis not built.")
            outp = args.out if args.out else "pano_cpu"
            rc = run([vis_exe, args.left, args.right, "--out_prefix", outp])
            if rc!=0: sys.exit(rc)
    else:  # gpu
        exe = os.path.join(build, "gpupanorama")
        if not os.path.exists(exe): sys.exit("gpupanorama not built or CUDA unavailable.")
        rc = run([exe, args.left, args.right])
        if rc!=0: sys.exit(rc)
        if args.vis:
            vis_exe = os.path.join(build, "cpu_vis")
            if not os.path.exists(vis_exe): sys.exit("cpu_vis not built.")
            outp = args.out if args.out else "pano_from_gpu"
            rc = run([vis_exe, args.left, args.right, "--out_prefix", outp])
            if rc!=0: sys.exit(rc)

    print("Done. Check outputs under", proj)

if __name__ == "__main__":
    main()
