cp configs/muon_cpu.json configs/fineweb_muon.json
FINEWEB_MANIFEST=data/fineweb_100k/manifest.json
VOCAB_SIZE=$(
  .venv/bin/python - "$FINEWEB_MANIFEST" <<'PY'
import json
import sys
print(json.load(open(sys.argv[1]))["tokenizer"]["vocab_size"])
PY
)
.venv/bin/python - "$FINEWEB_MANIFEST" "$VOCAB_SIZE" <<'PY'
import json
import sys
from pathlib import Path

path = Path("configs/fineweb_muon.json")
config = json.loads(path.read_text())
config["model"]["vocab_size"] = int(sys.argv[2])
config["data"]["manifest"] = sys.argv[1]
config["train"]["device"] = "cuda"
config["logging"]["wandb"] = True
config["logging"]["mode"] = "online"
path.write_text(json.dumps(config, indent=2) + "\n")
PY