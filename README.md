# Worker Safety PPE

A demo project for detecting/monitoring worker personal protective equipment (PPE). Includes a short demo video and instructions to run the demo locally.

---

## Demo
Play the demo video included in this repository: `assets/demo.mp4` (click in GitHub to stream).

## Features
- PPE detection demo
- Single-file runner: `run.py`
- Demo video included for quick preview

## Quick Start
1. (Recommended) Create and activate a Python virtual environment:

   Windows:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies (if requirements.txt exists) or install packages used by the project.

3. Run demo:

   ```powershell
   python run.py
   ```

Note: Large model files and datasets are commonly excluded from this repo to keep it small. See the `Models/` and `Datasets/` folders for local data; if they are large they may be git-ignored.

## Project Structure
- `run.py` — main runner
- `assets/demo.mp4` — demo video
- `Models/`, `Datasets/` — model and dataset directories (may be excluded from VCS)
- `best.pt` — trained model (large binary)

## License
This project is licensed under the MIT License — see `LICENSE`.

## Contact
For questions or help, open an issue or contact the project owner.
