#!/bin/bash
#SBATCH -J tanaka_download
#SBATCH -p datamover
#SBATCH -n 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8g
#SBATCH -t 6:00:00
#SBATCH -o logs/download_tanaka_%j.out
# Downloads the Tanaka et al. (2023) "Dataset of Mouse Facial Expressions" from
# figshare (article 22083137) into $DATA/tanaka2023 and unpacks it.
#   sbatch longleaf/download_tanaka.sl
# Safe to re-run: files already downloaded completely are skipped.
set -e
source longleaf/env.sh
mkdir -p logs "$DATA/tanaka2023"
cd "$DATA/tanaka2023"

python - <<'PY'
import json, os, urllib.request
art = json.load(urllib.request.urlopen("https://api.figshare.com/v2/articles/22083137"))
print(art.get("title", ""), "|", len(art["files"]), "files")
for f in art["files"]:
    name, size = f["name"], f["size"]
    print(f"{name:60s} {size/1e6:9.1f} MB", flush=True)
    if os.path.exists(name) and os.path.getsize(name) == size:
        print("  already downloaded"); continue
    print("  downloading ...", flush=True)
    urllib.request.urlretrieve(f["download_url"], name)
PY

for z in *.zip; do [ -e "$z" ] && unzip -oq "$z" && echo "unzipped $z"; done
for t in *.tar* *.tgz; do [ -e "$t" ] && tar -xf "$t" && echo "extracted $t"; done
for r in *.rar *.7z; do [ -e "$r" ] && echo "NOTE: $r needs manual extraction (7z/unrar)"; done
echo "Images found: $(find . -type f \( -iname '*.jpg' -o -iname '*.png' -o -iname '*.tif*' -o -iname '*.bmp' \) | wc -l)"
echo "Done. Next: \$PY tools/inspect_tanaka.py --root $DATA/tanaka2023"
