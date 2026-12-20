# MaRTiNE (Magenta RealTime Numerical Explorer)

A single, version-toggleable tool for exploring embedding-space
"numerical prompting" with Google's Magenta RealTime, versions 1 (MRT1),
2 (MRT2) and 3 (MRT3), with a Tkinter GUI that lets you set up a sweep ("survey") 
over any of the generation parameters by specifying, per parameter:

- a fixed value
- an arbitrary list of values ("5, 10, 17.5")
- a range with a step increment ("0-768 step 1", "5-10 step 0.2")
        (not offered for Text prompt, since a numeric range doesn't apply)

Watch griffonage.com or griffonagedotcom.wordpress.com for instructions,
audio examples, and further development details.

Setting up
----------
MaRTiNE is a single script, `martine.py`. Each model version runs in its
own Python virtual environment ("venv"), because the versions need
different, mutually incompatible releases of Google's packages. You can
set up just the version(s) you want. Start MaRTiNE from the venv of the
version you want, and choose that version in the GUI.

These steps were current as of December 2026. Package versions move
quickly, so the reason for each pin is given, to help if something has
changed since.

### 1. Platform

- **Operating system:** Linux, or Windows 11 with WSL2 (Windows Subsystem
  for Linux). On Windows, run MRT1, MRT2 and MRT3 inside WSL2: MRT1
  depends on `uvloop`, which doesn't run on Windows, and JAX's GPU support
  is Linux-only. MRT2-Torch also runs natively on Windows. Ubuntu 24.04
  is recommended, because its standard Python (3.12) suits every version.
- **GPU:** an NVIDIA GPU. 12 GB of VRAM is enough for every version
  (MRT3 needs its "Half-precision weights" option at that size).
- **Memory:** 16 GB of system RAM is workable. By default WSL2 gets only
  half the machine's RAM; see the WSL note below.
- **Disk:** allow plenty of space for model downloads (MRT3 alone is
  ~10.5 GB). They're cached under `~/.cache`.

### 2. One-time system setup

**Windows only: install WSL2 with Ubuntu 24.04** (PowerShell, as administrator):

    wsl --install -d Ubuntu-24.04

Then open the Ubuntu terminal for everything below.

**NVIDIA driver:**
- On Windows, install the normal NVIDIA driver *on Windows*. WSL2 uses it
  automatically. Don't install an NVIDIA driver inside WSL.
- On native Linux, install your distribution's NVIDIA driver.
- Either way, you don't need the CUDA toolkit or cuDNN. The pip packages
  below bring their own CUDA libraries, and a system-wide cuDNN can
  conflict with them.

Check that the GPU is visible:

    nvidia-smi

**System packages** (Python venv support, Tk for the GUI, git):

    sudo apt update
    sudo apt install -y python3-venv python3-tk python3-dev git

If your Ubuntu's Python is older than 3.12 (check with `python3 --version`;
Ubuntu 22.04 has 3.10), install 3.12 from the deadsnakes PPA. Then use
`python3.12` wherever `python3` appears below:

    sudo apt install -y software-properties-common
    sudo add-apt-repository ppa:deadsnakes/ppa
    sudo apt install -y python3.12 python3.12-venv python3.12-dev python3.12-tk

**WSL memory (recommended for MRT3):** WSL2 defaults to half your RAM
(about 7.6 GB on a 16 GB machine). To give it more, create
`C:\Users\<you>\.wslconfig` containing:

    [wsl2]
    memory=12GB

Then run `wsl --shutdown` in PowerShell and reopen Ubuntu.

**Get MaRTiNE:** put `martine.py` in a folder you can reach from Linux,
e.g. `~/martine`. On Windows, `C:\griffcode\MaRTiNE` is
`/mnt/c/griffcode/MaRTiNE` inside WSL.

### 3. The environments

| Option in MaRTiNE | Package | Python |
|---|---|---|
| MRT1 | magenta_rt `v1_legacy` branch (git, not PyPI) | 3.12 |
| MRT2 | `magenta-rt==2.0.2`, exactly | 3.11+ |
| MRT2-Torch | no magenta_rt; PyTorch + transformers | 3.10+ |
| MRT3 | `magenta-rt==3.0.0` | 3.12+ |

Each venv below is created under `~/venvs`; any location works.

**Exact tested versions:** the `requirements/` folder holds the package
lists of the author's working environments (December 2026, RTX 4070). In a
fresh venv, `pip install -r requirements/requirements-mrt2.txt` (etc.)
reproduces one exactly. That's the most reliable route. The commands under
each heading install the same thing more loosely, and are easier to adapt
when versions move on.

#### MRT1

Python 3.12 (`numpy` 2.3 needs at least 3.11). Tested list:
`requirements/requirements-mrt1.txt`.

    python3 -m venv ~/venvs/mrt1
    source ~/venvs/mrt1/bin/activate
    pip install -U pip
    pip install \
      git+https://github.com/magenta/magenta-realtime.git@1a2815efef6bbfb4b19aba2e5518486071a6f853 \
      git+https://github.com/google-research/t5x.git@fb02040e4c7e7a910ccaed1bc69053981307e451 --no-deps \
      git+https://github.com/google/airio.git@da74a259cc0e7a4b8b0b728c8deb0c182210bafd --no-deps \
      git+https://github.com/google-research/jestimator.git@326824a477feef6d92e6f44175000907a72899ca --no-deps \
      git+https://github.com/google/flaxformer@399ea3a85e9807ada653fd0de1a9de627eb0acde --no-deps \
      "jax[cuda12]==0.9.0.1" "optax==0.2.6" "grain==0.2.12" \
      cached-property fiddle tensorflow-cpu huggingface_hub

Why:
- **magenta_rt commit:** MRT1 code now lives only on the `v1_legacy`
  branch of Google's repository; the main branch is MRT2/MRT3. This
  installs a specific MRT1 commit.
- **The other git commits:** MRT1's dependencies t5x, airio, jestimator and
  flaxformer aren't usefully versioned on PyPI. These commits work
  together. `--no-deps` stops each from pulling in conflicting
  requirements of its own.
- **jax 0.9.0.1:** the version tested with this combination.
- **t5x on a GPU:** t5x expects a TPU's device mesh. MaRTiNE sets JAX
  options for a single GPU itself, so no patch is needed.

Alternative: the `v1_legacy` branch's own README has Google's official
local-GPU recipe. It patches a different t5x commit and seqio, and
MaRTiNE hasn't been tested with it.

#### MRT2

    python3 -m venv ~/venvs/mrt2
    source ~/venvs/mrt2/bin/activate
    pip install -U pip
    pip install "magenta-rt[jax]==2.0.2" "jax[cuda12]==0.9.0.1"
    pip install pretty-midi        # only needed for MIDI conditioning

Tested list: `requirements/requirements-mrt2.txt` (flax 0.12.7).

Why:
- **magenta-rt:** it must be exactly 2.0.2. Version 2.0.3 (July 2026)
  changed the conditioning interface MaRTiNE's MRT2 option uses, and
  3.x replaced it. MaRTiNE checks for this and refuses to load
  otherwise.
- **jax:** 2.0.2 doesn't pin jax itself. 0.9.0.1 is a release known to
  work with it.
- **One command:** install both in the same `pip install` command, so
  pip picks a compatible flax.

#### MRT2-Torch

MRT2-Torch doesn't use JAX, so unlike the others it also runs on native
Windows. Use Python 3.12. The pins below were tested in December 2026 on
native Windows 11 with an RTX 4070: torch 2.5.1 (CUDA 12.1 build) and
transformers 5.13.1. Install transformers pinned: releases from 5.20 on
need torch 2.6 or later.

On Windows (Command Prompt; the python.org installer includes Tk and the
`py` launcher):

    py -3.12 -m venv %USERPROFILE%\venvs\mrt2torch
    %USERPROFILE%\venvs\mrt2torch\Scripts\activate
    python -m pip install -U pip
    pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
    pip install -r requirements\requirements-mrt2torch.txt

On Linux or WSL:

    python3 -m venv ~/venvs/mrt2torch
    source ~/venvs/mrt2torch/bin/activate
    pip install -U pip
    pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
    pip install -r requirements/requirements-mrt2torch.txt

Notes:
- **Install order:** torch comes first, from PyTorch's own index. That's
  the CUDA build; the ordinary PyPI torch for Windows has no GPU support.
- **Newer versions:** a newer torch (from https://pytorch.org/get-started/locally/)
  with an unpinned transformers will probably work too, but it hasn't been
  tried with the community model code.
- **Model code:** it comes from the `magenta-community/magenta-realtime-2(-small)`
  repositories on Hugging Face (loaded with `trust_remote_code`), and
  downloads on first use.
- **Speed:** expect it to run slower than the JAX MRT2.

#### MRT3

    python3 -m venv ~/venvs/mrt3          # needs Python 3.12+
    source ~/venvs/mrt3/bin/activate
    pip install -U pip
    pip install "magenta-rt[jax]==3.0.0" "jax[cuda12]" soundfile

- **Tested list:** `requirements/requirements-mrt3.txt` (jax 0.12.1,
  flax 0.12.12).
- **Python:** 3.0.0 requires Python 3.12 or later.
- **Platform:** only Google's MLX (Apple Silicon) path has official
  audio-input support. MaRTiNE adds its own JAX/GPU equivalent.
- **First load:** the first Load Model downloads ~10.5 GB from
  `google/magenta-realtime-3`.
- **12 GB GPUs:** keep "Half-precision weights" on.

### 4. Check the GPU is used

Inside the activated venv:

    python -c "import jax; print(jax.devices())"                 # MRT1/MRT2/MRT3: expect a CUDA device
    python -c "import torch; print(torch.cuda.is_available())"   # MRT2-Torch: expect True

If JAX lists only `CpuDevice`, the CUDA plugin didn't install. Re-run the
`pip install` line, including `"jax[cuda12]"`, and check `nvidia-smi`.

### 5. Run MaRTiNE

    source ~/venvs/mrt3/bin/activate     # or mrt1 / mrt2 / mrt2torch
    cd ~/martine                         # wherever martine.py is
    python martine.py

The GUI opens in a window; WSL2 on Windows 11 displays Linux windows
directly. Pick the version matching the venv you activated, then
Load Model.

### Known pitfalls

- **One venv per version.** Installing a second version's packages into
  the same venv will break the first.
- **"Killed" while loading** means Linux ran out of RAM. In WSL, raise
  `memory` in `.wslconfig` (see above).
- **Out-of-memory errors on the GPU:** use MRT3's half-precision option.
  Close other GPU programs, and restart MaRTiNE between versions.
- **MRT2 after Stop:** JAX can occasionally misbehave after stopping and
  restarting a survey. Relaunching Python fixes it.
- **Recording your own environment:** in a venv that works,
  `pip freeze > my-requirements.txt` records every package version;
  `pip install -r` that file recreates it. A conda environment's freeze
  lists local build paths instead of versions; use
  `pip list --format=freeze` there.
