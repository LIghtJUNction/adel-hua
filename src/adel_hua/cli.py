"""Command-line interface for Adel-Hua (画)."""

from __future__ import annotations

import argparse
import http.server
import json
import socketserver
import sys
from pathlib import Path

from . import __version__
from .engine import CLASSES, CLASSES_ZH, PLAYGROUND_DIR, AdelHua, load_metadata, read_png_rgb


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="adel-hua",
        description=f"Adel-Hua v{__version__} — 470.49 KiB 1.58-bit Wavelet-Isometric Rectified Flow Image Generator & Editor",
    )
    sub = ap.add_subparsers(dest="cmd")

    p_gen = sub.add_parser("generate", aliases=["gen"], help="Generate an image in 2-8 ODE steps")
    p_gen.add_argument("--class", "-c", dest="cls", default="automobile", help=f"Class ({', '.join(CLASSES)})")
    p_gen.add_argument("--steps", type=int, default=4)
    p_gen.add_argument("--solver", choices=["euler", "heun"], default="euler")
    p_gen.add_argument("--cfg", type=float, default=1.0)
    p_gen.add_argument("--seed", type=int, default=2026)
    p_gen.add_argument("--scale", type=int, default=4, help="PNG pixel upscale factor")
    p_gen.add_argument("-o", "--output", default="adel_hua_out.png")

    p_inp = sub.add_parser("inpaint", help="Mask inpainting on an input PNG")
    p_inp.add_argument("input", help="Input PNG path")
    p_inp.add_argument("--class", "-c", dest="cls", default="automobile")
    p_inp.add_argument("--mask", choices=["center", "left", "right", "top", "bottom"], default="center")
    p_inp.add_argument("--steps", type=int, default=8)
    p_inp.add_argument("--cfg", type=float, default=1.2)
    p_inp.add_argument("--seed", type=int, default=2026)
    p_inp.add_argument("--scale", type=int, default=4)
    p_inp.add_argument("-o", "--output", default="adel_hua_inpaint.png")

    p_ed = sub.add_parser("edit", help="Exact Flow Inversion + Semantic Class Editing")
    p_ed.add_argument("input", help="Input PNG path")
    p_ed.add_argument("--from", dest="src_cls", required=True)
    p_ed.add_argument("--to", dest="dst_cls", required=True)
    p_ed.add_argument("--strength", type=float, default=0.55)
    p_ed.add_argument("--steps", type=int, default=8)
    p_ed.add_argument("--cfg", type=float, default=1.6)
    p_ed.add_argument("--scale", type=int, default=4)
    p_ed.add_argument("-o", "--output", default="adel_hua_edit.png")

    p_ver = sub.add_parser("verify", help="Verify bit-exact golden velocity & SO(4) orthogonality")
    p_ver.add_argument("--json", action="store_true")

    p_info = sub.add_parser("info", help="Show model metadata and benchmark summary")
    p_info.add_argument("--json", action="store_true")

    p_srv = sub.add_parser("serve", help="Launch local Browser Canvas Studio (WASM)")
    p_srv.add_argument("--port", type=int, default=8000)

    args = ap.parse_args(argv)
    if not args.cmd:
        ap.print_help()
        return 0

    if args.cmd in ("generate", "gen"):
        m = AdelHua()
        res = m.generate(args.cls, steps=args.steps, solver=args.solver, cfg=args.cfg, seed=args.seed)
        out_p = res.save(args.output, scale=args.scale)
        print(f"Saved {out_p} | class={res.cls_name} | steps={res.steps} (NFE={res.nfe}) | {res.elapsed_ms:.1f} ms | SO(4) drift={res.so4_max_drift:.2e}")
        return 0

    if args.cmd == "inpaint":
        import numpy as np
        m = AdelHua()
        img = read_png_rgb(args.input)
        mask = np.zeros((32, 32), dtype=np.float32)
        if args.mask == "center":
            mask[8:24, 8:24] = 1.0
        elif args.mask == "left":
            mask[:, :16] = 1.0
        elif args.mask == "right":
            mask[:, 16:] = 1.0
        elif args.mask == "top":
            mask[:16, :] = 1.0
        else:
            mask[16:, :] = 1.0
        res = m.inpaint(img, mask, args.cls, steps=args.steps, cfg=args.cfg, seed=args.seed)
        out_p = res.save(args.output, scale=args.scale)
        print(f"Inpainted {out_p} | mask={args.mask} | class={res.cls_name} | {res.elapsed_ms:.1f} ms")
        return 0

    if args.cmd == "edit":
        m = AdelHua()
        img = read_png_rgb(args.input)
        res = m.edit(img, args.src_cls, args.dst_cls, t_edit=args.strength, steps=args.steps, cfg=args.cfg)
        out_p = res.save(args.output, scale=args.scale)
        print(f"Edited {out_p} | {args.src_cls} -> {args.dst_cls} (t={args.strength}) | {res.elapsed_ms:.1f} ms")
        return 0

    if args.cmd == "verify":
        res = AdelHua().verify()
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"Adel-Hua verify: {'PASSED' if res['passed'] else 'FAILED'} | max_diff={res['max_diff_first8']:.2e} | SO(4) drift={res['so4_max_drift']:.2e} | size={res['model_bytes']} B")
        return 0 if res["passed"] else 1

    if args.cmd == "info":
        meta = load_metadata()
        if args.json:
            print(json.dumps(meta, indent=2, ensure_ascii=False))
        else:
            print(f"Adel-Hua v{__version__} | {meta['total_params']:,} params | {meta['bytes']:,} B ({meta['kib']} KiB)")
            print("Classes:", ", ".join(f"{e}({z})" for e, z in zip(CLASSES, CLASSES_ZH)))
        return 0

    if args.cmd == "serve":
        root = PLAYGROUND_DIR
        class Handler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *a, **kw):
                super().__init__(*a, directory=str(root), **kw)
        print(f"Adel-Hua WASM Studio running at http://127.0.0.1:{args.port}/")
        with socketserver.TCPServer(("127.0.0.1", args.port), Handler) as httpd:
            httpd.serve_forever()
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
