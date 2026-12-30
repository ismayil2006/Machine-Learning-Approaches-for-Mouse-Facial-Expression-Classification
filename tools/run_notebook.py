"""Run a notebook top to bottom and save it WITH outputs (plots, tables, logs).

  python tools/run_notebook.py Final_Training_Evidence.ipynb
  -> Final_Training_Evidence_executed.ipynb (and an .html copy for easy viewing)
"""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

src = Path(sys.argv[1])
dst = src.with_name(src.stem + "_executed.ipynb")
nb = nbformat.read(src, as_version=4)
t = time.time()
try:
    NotebookClient(nb, timeout=None, kernel_name="python3",
                   resources={"metadata": {"path": str(src.parent.resolve())}}).execute()
finally:                      # save even if a cell fails, so the error is visible
    nbformat.write(nb, dst)
    try:
        from nbconvert import HTMLExporter
        Path(dst.with_suffix(".html")).write_text(HTMLExporter().from_notebook_node(nb)[0])
    except Exception as e:
        print("(no HTML copy:", e, ")")
print(f"saved {dst} in {(time.time() - t) / 60:.1f} min")
