"""Check both Hugging Face checkpoint layouts without loading a real model."""
import json
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gemma_ane as g

with tempfile.TemporaryDirectory() as d:
    g.MODEL = Path(d)
    save_file({"x": torch.tensor([2])}, str(g.MODEL / "model.safetensors"))
    assert g.tensor("x").item() == 2
    save_file({"x": torch.tensor([3])}, str(g.MODEL / "part.safetensors"))
    (g.MODEL / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "part.safetensors"}}))
    g._idx = None
    assert g.tensor("x").item() == 3
    print("single file and indexed shard passed")
