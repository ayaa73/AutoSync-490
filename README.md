# AutoSync

AutoSync lines up a video with a separately recorded audio file. It tells you whether the audio belongs to the video, how far to shift it, and how sure it is.

EECE 490 project by Rabab Kanaan and Aya Halawi.

## For the professor

Here are the demos. Feel free to try it out yourself (see the steps below).

- [Final report](report/AutoSync_Final_Report_3Dec.pdf) (the main demo links are in Sections 1 and 11)
- [Demo links](report/AutoSync_Demo_Links.docx), a separate document added for easier access
- [Presentation slides](report/AutoSync_Presentation.pptx)

**Quickest way to try it:** use [Docker](#other-option-docker). You do not need to install Python or FFmpeg, or download the models by hand.

## 1. Install these first

| Program | Windows | macOS | Ubuntu / Debian |
|---|---|---|---|
| Python 3.11 | [python.org](https://www.python.org/downloads/) (tick **Add python.exe to PATH**) | `brew install python@3.11` | `sudo apt install python3 python3-venv` |
| Git | `winget install Git.Git` | `brew install git` | `sudo apt install git` |
| FFmpeg | `winget install Gyan.FFmpeg` | `brew install ffmpeg` | `sudo apt install ffmpeg` |

You can use any terminal. In [VS Code](https://code.visualstudio.com/), open one with **Terminal > New Terminal**.
Close and reopen it after installing the programs. A GPU is not needed.

## 2. Download the code

```bash
git clone https://github.com/ayaa73/AutoSync-490
cd AutoSync-490
```

## 3. Install the Python packages

**Windows (PowerShell)**

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r docker/requirements-serve.txt -e .
```

**macOS**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch
pip install -r docker/requirements-serve.txt -e .
```

**Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r docker/requirements-serve.txt -e .
```

The main packages are PyTorch, NumPy, SciPy, OpenCV, SoundFile, FastAPI and Uvicorn.
The full list is in [`docker/requirements-serve.txt`](docker/requirements-serve.txt).

## 4. Download SyncNet (about 140 MB, once)

AutoSync uses the pretrained [SyncNet](https://github.com/joonson/syncnet_python) model, which is not stored in this repository.

**Windows (PowerShell)**

```powershell
git clone https://github.com/joonson/syncnet_python third_party/syncnet_python
cd third_party/syncnet_python
git checkout 907c0b579c2e2d83f0eae1b2ac9e720cde4e5623
New-Item -ItemType Directory -Force data, detectors/s3fd/weights
curl.exe -L -o data/syncnet_v2.model http://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model
curl.exe -L -o detectors/s3fd/weights/sfd_face.pth https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/sfd_face.pth
cd ../..
```

**macOS / Linux**

```bash
git clone https://github.com/joonson/syncnet_python third_party/syncnet_python
cd third_party/syncnet_python
git checkout 907c0b579c2e2d83f0eae1b2ac9e720cde4e5623
mkdir -p data detectors/s3fd/weights
curl -L -o data/syncnet_v2.model http://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model
curl -L -o detectors/s3fd/weights/sfd_face.pth https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/sfd_face.pth
cd ../..
```

Our trained model is already in the `models/` folder.

## 5. Run it

```bash
python scripts/run_gui.py --check
python scripts/run_gui.py
```

The first command should end with `All files found`. The second opens AutoSync in your browser, usually at <http://127.0.0.1:8000>.

1. Choose your video file and your audio file.
2. Press **Sync**.
3. Read the answer:
   - **AUTO**: the audio was moved and the synced video is ready.
   - **REVIEW**: this is the best guess; check the preview.
   - **NO MATCH**: the audio does not seem to belong to this video.

Press `Ctrl+C` in the terminal to stop.

**Next time:** open the `AutoSync-490` folder, activate the environment (`.venv\Scripts\Activate.ps1` on Windows, `source .venv/bin/activate` on macOS / Linux), then run `python scripts/run_gui.py`.
On Windows, if activation is blocked, run the `Set-ExecutionPolicy` line from step 3 first.

## If something goes wrong

| Problem | Fix |
|---|---|
| `AutoSync cannot start yet` | Read the lines below it: they name the missing file or package. |
| `ffmpeg` is not recognised | Install FFmpeg, then reopen the terminal. |
| `No module named ...` | Activate `.venv`, then repeat step 3. |
| A model file is only a few KB | The download failed. Run its `curl` line again. |
| `git` is not recognised | Install Git (step 1), then close and reopen the terminal. |
| `python` is not recognised | Install Python 3.11 and make sure it is on PATH, then reopen the terminal. |
| `sfd_face.pth` or `syncnet_v2.model` not found | Go to the `AutoSync-490` folder and repeat the two `curl` lines of step 4 inside `third_party/syncnet_python`. |
| `No such file or directory` | Check that the terminal is in the `AutoSync-490` folder. |
| `Activate.ps1` cannot be loaded | Run the `Set-ExecutionPolicy` line from step 3, then activate again. |

## Other option: Docker

With Docker you do not need Python or FFmpeg, and you can skip steps 3 to 5. Get the code (step 2), then run:

```bash
docker build -t autosync .
docker run -p 8000:8000 -v "$PWD/models:/models:ro" autosync
```

Then open <http://localhost:8000>.
