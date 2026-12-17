"""Read an assigned brief and embedded technical references without external access."""
import argparse
import json
import shutil
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / ".claude" / "skills" / "motion-unit"
guides = json.loads((ROOT / "spec/guides.json").read_text(encoding="utf8"))
parser = argparse.ArgumentParser()
parser.add_argument("number",type=int,choices=range(1,13))
parser.add_argument("--round",type=int,choices=(1,2,3,4),default=1)
parser.add_argument("--summary",action="store_true")
args = parser.parse_args()
slug, = [k for k in guides["roles"] if k.startswith(f"{args.number:02d}-")]
sys.stdout.reconfigure(encoding="utf-8")
print(slug, "Python", sys.version.split()[0])
print("PATH only | " + ", ".join(name+"="+("found" if shutil.which(name) else "unavailable") for name in ("blender","node","ffmpeg","ffprobe")))
print("Reading material only. This does not install or run the tools.")
documents = [slug]
if args.round >= 2:
    documents.extend(["direction", "review-" + slug])
if args.round >= 3:
    documents.extend(["round-three", "third-" + slug])
if args.round == 4:
    documents.extend(["round-four", "fourth-" + slug])
for name in documents:
    path = ROOT / "tasks" / (name+".md")
    brief = path.read_text(encoding="utf8")
    print(path.relative_to(ROOT) if args.summary else brief)
for name in guides["roles"][slug]:
    origin = guides["sources"][name]
    ref = (BASE / "references" / (name+".md")).read_text(encoding="utf8")
    license_text = (BASE / "licenses" / (origin["license"]+".txt")).read_text(encoding="utf8")
    assert len(license_text) > 500 and origin["revision"] in ref and origin["guide"] in ref
    print(name, origin["repository"], origin["revision"][:10])
    if not args.summary:
        print(ref)
