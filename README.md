# LoRA-toolbox

Image preprocessing pipeline for LoRA training: upscale images → auto-tag with WD14 Tagger → analyze.

## Quick Start

### Docker
```bash
docker build -t lora-toolbox .
docker run --rm -v ./input:/input -v ./output:/output lora-toolbox
```

### Local with uv

```bash
# Create venv
uv venv

# Activate (macOS/Linux: source .venv/bin/activate)
.venv\Scripts\Activate.ps1  # Windows PowerShell

# Install dependencies
uv pip install -r requirements.txt

# Run tools
python upscale.py --input-dir input --output-dir upscaled --target-size 512 --device cuda
python interrogate.py --trigger-word "character-name" upscaled
python count-tags.py upscaled/*.txt
```

## Tools

- **upscale.py** — 4x upscaling using RealESRGAN
- **interrogate.py** — Auto-tagging with WD14 Tagger (outputs `.txt` per image)
- **count-tags.py** — Frequency analysis of tags

## Options

**upscale.py:**
- `--input-dir` — input directory
- `--output-dir` — output directory
- `--target-size` — target size (default: 512)
- `--device` — `cpu` or `cuda` (default: cpu)

**interrogate.py:**
- `--trigger-word` — prepend to tags (e.g., character name)

## Requirements

- Python 3.7+
- CUDA 11.7 (optional, for GPU)

## Credits

- WD14 Tagger: https://huggingface.co/spaces/SmilingWolf/wd-tagger
- Real-ESRGAN: https://github.com/xinntao/Real-ESRGAN

## License

Apache License 2.0
