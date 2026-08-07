"""Convert a percent-format script into an .ipynb notebook.

Format:
    # %% [markdown]
    r'''markdown source'''

    # %%
    code source
"""
import json
import re
import sys
from pathlib import Path

SRC, DST = Path(sys.argv[1]), Path(sys.argv[2])
raw = SRC.read_text(encoding="utf-8")

parts = re.split(r"^# %%(.*)$", raw, flags=re.MULTILINE)
cells = []
for header, body in zip(parts[1::2], parts[2::2]):
    is_md = "[markdown]" in header
    text = body.strip("\n")
    if is_md:
        m = re.match(r"^r?['\"]{3}\n?(.*?)\n?['\"]{3}\s*$", text, flags=re.DOTALL)
        if m:
            text = m.group(1)
        cells.append({"cell_type": "markdown", "metadata": {},
                      "source": text.splitlines(keepends=True)})
    else:
        if not text.strip():
            continue
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                      "outputs": [], "source": text.splitlines(keepends=True)})

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.14.6"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
DST.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"wrote {DST} - {len(cells)} cells "
      f"({sum(c['cell_type'] == 'code' for c in cells)} code)")
