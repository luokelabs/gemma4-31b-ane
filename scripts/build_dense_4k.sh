#!/bin/bash
# Dense Gemma 4 text decoder, all layers in the existing scalar LUT4 format.
# Point GEMMA_HF at the original checkpoint and QDIR at L0..L{N-1}.npz + head.npz.
set -euo pipefail
: "${GEMMA_HF:?set GEMMA_HF}" "${QDIR:?set QDIR}"
D=${1:?usage: build_dense_4k.sh NEW_OUTPUT_DIR}
PY=${PY:-.venv/bin/python}
mkdir "$D"
export KT_ATTN=1 KT_TILE_MIN=0 TS=1,8,64 LUT_GROUP=128
unset CTX_TIERS TS_ORDER TAPS
"$PY" gemma_ane.py build "$D" --ctx 4096 --chunk 6 --quant lut --qdir "$QDIR"
"$PY" gemma_ane.py head "$D" --quant lut --qdir "$QDIR"
"$PY" - "$GEMMA_HF" "$D" <<'PY'
import json, sys
from pathlib import Path

src, dst = map(Path, sys.argv[1:])
path = dst / "manifest.json"
manifest = json.loads(path.read_text())
layers = [i for chunk in manifest["chunks"] for i in chunk["layers"]]
assert layers == list(range(json.loads((src / "config.json").read_text())["text_config"]["num_hidden_layers"]))
manifest["kT"] = True
path.write_text(json.dumps(manifest))
PY
cp "$GEMMA_HF"/{tokenizer.json,tokenizer_config.json,chat_template.jinja,config.json,generation_config.json} "$D"/
