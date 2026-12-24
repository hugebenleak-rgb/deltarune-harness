"""Build the harness-bridge ``data.win`` for DELTARUNE chapter 1.

Steps (all local, using your own game copy):

1. Export the chapter-1 code with UndertaleModTool's ``ExportAllCode.csx`` into
   ``<repo>/exported_data/chapter1/code/CodeEntries/`` (the folder containing
   ``gml_Object_obj_time_Step_1.gml``).  This is game code and must stay private —
   it is in .gitignore and never redistributed.
2. Run this script with the UndertaleModTool CLI and a CLEAN chapter-1 data.win:

       python game_harness/tools/gml_patch/build_bridge.py ^
           --umt "C:\\path\\to\\UndertaleModCli.exe" ^
           --source "C:\\path\\to\\clean\\chapter1_windows\\data.win"

   The script substitutes the ``__HARNESS_ROOT__`` placeholder in
   ``bridge_append.gml`` with your absolute repo root (the GML bridge writes its
   runtime files to ``<repo>\\game_harness\\runtime\\``), writes
   ``bridge_append_build.gml`` / ``inject_bridge_build.csx`` next to this file,
   and runs the CLI to produce ``ch1_data_harness_build.win``.
3. Back up your original ``chapter1_windows\\data.win`` and copy the build over it.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # game_harness/tools/gml_patch -> repo root


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--umt", default=os.environ.get("UMT_CLI", ""),
                    help="path to UndertaleModCli.exe (the CLI build of UndertaleModTool)")
    ap.add_argument("--source", required=True, help="clean chapter1_windows/data.win")
    ap.add_argument("--output", default=str(HERE / "ch1_data_harness_build.win"))
    ap.add_argument("--root", default=str(ROOT),
                    help="absolute harness root baked into the bridge (default: this repo)")
    ap.add_argument("--force", action="store_true", help="overwrite the output file if it exists")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    source = Path(args.source).resolve()
    output = Path(args.output).resolve()
    umt = Path(args.umt).resolve() if args.umt else None
    if umt is None or not umt.exists():
        print("ERROR: --umt (UndertaleModCli.exe) is required and must exist.", file=sys.stderr)
        print("       Get it from https://github.com/UndertaleModTool/UndertaleModTool releases "
              "(the CLI build) or build it from source.", file=sys.stderr)
        return 2
    if not source.exists():
        print("ERROR: source data.win not found: %s" % source, file=sys.stderr)
        return 2
    exported = root / "exported_data" / "chapter1" / "code" / "CodeEntries" / "gml_Object_obj_time_Step_1.gml"
    if not exported.exists():
        print("ERROR: exported chapter-1 code not found: %s" % exported, file=sys.stderr)
        print("       Export ALL code of chapter 1 with UndertaleModTool's ExportAllCode.csx into that folder",
              file=sys.stderr)
        print("       (the folder must contain gml_Object_obj_time_Step_1.gml).", file=sys.stderr)
        return 2
    if output.exists() and not args.force:
        print("ERROR: output exists (use --force): %s" % output, file=sys.stderr)
        return 2

    # 1) bridge GML with the real runtime root (GML string escaping: backslash -> \\).
    gml_root = str(root).replace("\\", "\\\\")
    bridge_src = (HERE / "bridge_append.gml").read_text(encoding="utf-8")
    if "__HARNESS_ROOT__" not in bridge_src:
        print("ERROR: bridge_append.gml has no __HARNESS_ROOT__ placeholder", file=sys.stderr)
        return 2
    build_gml = HERE / "bridge_append_build.gml"
    build_gml.write_text(bridge_src.replace("__HARNESS_ROOT__", gml_root), encoding="utf-8")
    print("wrote", build_gml)

    # 2) csx with the absolute root (C# verbatim string: " -> "").
    csx_src = (HERE / "inject_bridge.csx").read_text(encoding="utf-8")
    csx_root = str(root).replace('"', '""')
    marker = 'var root = Environment.GetEnvironmentVariable("HARNESS_ROOT") ?? Directory.GetCurrentDirectory();'
    if marker not in csx_src:
        print("WARNING: root line not found in inject_bridge.csx; writing it as-is", file=sys.stderr)
    csx = csx_src.replace(marker, 'var root = @"%s";' % csx_root)
    # the script appends bridge_append.gml; point it at the substituted build copy
    csx = csx.replace('"bridge_append.gml"', '"bridge_append_build.gml"')
    build_csx = HERE / "inject_bridge_build.csx"
    build_csx.write_text(csx, encoding="utf-8")
    print("wrote", build_csx)

    # 3) run UndertaleModCli:  load <in> -s <script> -o <out>
    cmd = [str(umt), "load", str(source), "-s", str(build_csx), "-o", str(output)]
    print("running:", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True)
    out = (proc.stdout or "") + (proc.stderr or "")
    print(out.strip()[:2000])
    if not output.exists():
        print("ERROR: build failed (no output file).", file=sys.stderr)
        return 1
    print("\nOK:", output, "(%d bytes)" % output.stat().st_size)
    print("Next: back up chapter1_windows\\data.win, then copy this file over it. "
          "Restart the game for the bridge to take effect.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
