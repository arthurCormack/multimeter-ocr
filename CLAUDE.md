# Multimeter OCR Project

## Overview
Extract voltage readings from a multimeter video (IMG_3052.mov) using computer vision / OCR, producing a timestamped data file of measurements.

## Sacred Rule: All Code Runs in Docker
**All project code MUST be executed inside the Docker container defined by the Dockerfile and docker-compose.yml in this repo.** Never run project code directly on the host machine. This ensures portability across macOS (Arthur's machine) and Linux (Zachary's System76 laptop).

### Running code
```bash
# Build the image
docker compose build

# Run a script
docker compose run --rm ocr python src/<script>.py

# Interactive shell
docker compose run --rm ocr bash
```

### Project structure
- `Dockerfile` — container image with ffmpeg, Tesseract, OpenCV, Python
- `docker-compose.yml` — service definition with bind mounts
- `src/` — all project source code (bind-mounted into container at /app/src)
- `output/` — generated data files and results (bind-mounted at /app/output)
- `IMG_3052.mov` — source video (mounted read-only at /app/IMG_3052.mov)

### Key dependencies (installed in container)
- Python 3.12, OpenCV, pytesseract, numpy
- ffmpeg (frame extraction)
- Tesseract OCR
