"""Check new unit submissions without importing code from remote branches or changing files."""
import ast
import argparse
import json
import subprocess
from pathlib import Path
import re
from collections import defaultdict

root = Path(__file__).resolve().parents[1]
roles = list(json.loads((root / "spec/guides.json").read_text(encoding="utf-8"))["roles"])

def git(*args):
    return subprocess.run(["git", *args], cwd=root, check=True,
                          stdout=subprocess.PIPE).stdout.decode("utf-8",errors="replace").strip()

def classify(paths):
    groups=set()
    for path in paths:
        parts=path.split("/")
        if len(parts)!=3 or parts[0]!="units" or parts[1] not in roles:
            return None
        groups.add(parts[1])
    if len(groups)!=1:
        return None
    return groups.pop()

def review(base, head):
    common=git("merge-base",base,head)
    paths=git("diff","--no-renames","--name-only","-z",common,head).strip("\0").split("\0")
    group=classify(paths)
    if not group:
        return None, ["review shared paths or multiple assignments"]
    num=roles.index(group)+1
    required={1:"layout.py",7:"materials.py",11:"index.html",12:"sound.py"}.get(num,"build.py")
    expected=[f"units/{group}/{p}" for p in (required,"NOTES.md")]
    flags=[]
    if not set(expected)<=set(paths):
        flags.append("missing entry or report")
    if any(not re.fullmatch(r"[a-zA-Z0-9_.-]+\.(?:py|mjs|html|css|json|md)",p.split("/")[-1]) for p in paths):
        flags.append("review file types")
    for path in paths:
        entry=git("ls-tree",head,"--",path)
        if not entry.startswith("100644 blob "):
            flags.append("review file mode or deletion")
            continue
        if int(git("cat-file","-s",head+":"+path))>262144:
            flags.append("review large file")
            continue
        data=git("show",head+":"+path)
        if not data:
            flags.append("empty file")
        if path.endswith(".py"):
            try: ast.parse(data)
            except (SyntaxError,ValueError):
                flags.append("Python syntax")
    return group,sorted(set(flags))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--base",default="origin/main")
    args=parser.parse_args()
    base=git("rev-parse","--verify",args.base+"^{commit}")
    branches=git("for-each-ref","--format=%(objectname) %(refname:short)","refs/remotes/origin/").splitlines()
    results=defaultdict(list)
    for item in branches:
        sha,branch=item.split(" ",1)
        if sha==base or not git("rev-list","--max-count=1",base+".."+sha):
            continue
        group,flags=review(base,sha)
        results[group].append((branch,sha[:10],flags))
    for name in roles+[None]:
        rows=results.get(name,[])
        if name and not rows:
            print(f"{name:20} pending")
        for branch,sha,flags in rows:
            state="; ".join(flags) if flags else "awaiting code review"
            print(f"{name or 'other':20} {branch}  {sha}  {state}")
    print(f"Received {sum(r in results for r in roles)}/12 | read only | fetched refs")

if __name__=="__main__":
    main()
