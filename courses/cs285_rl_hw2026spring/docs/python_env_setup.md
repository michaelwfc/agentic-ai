# CS285 HW2 – Python Environment Setup with uv

## 1. Overview

This tutorial describes how to set up and maintain the Python development environment for CS285 Homework 2: Policy Gradients.

The recommended development environment is:

| Component                | Configuration        |
| ------------------------ | -------------------- |
| Host OS                  | Windows 11           |
| Linux environment        | WSL2 + Ubuntu 24.04  |
| Code editor              | VS Code + Remote WSL |
| Python version           | 3.10                 |
| Environment manager      | uv                   |
| Deep learning framework  | PyTorch              |
| RL framework             | Gym 0.25.2           |
| Physics simulation       | MuJoCo 2.2.0         |
| Dependency configuration | pyproject.toml       |
| Dependency locking       | uv.lock              |
| Virtual environment      | .venv                |

### Why WSL2 + Ubuntu?

The assignment depends on several packages with native components:

- Gym 0.25.2
- MuJoCo 2.2.0
- Box2D (`box2d-py`)
- PyTorch
- OpenCV

Linux generally provides a more predictable environment for older reinforcement-learning packages and their native dependencies.

Comparison:

| Environment        | Compatibility                              | Recommendation |
| ------------------ | ------------------------------------------ | -------------- |
| Windows + Git Bash | Some legacy RL packages can be troublesome | Not preferred  |
| WSL2 + Ubuntu      | Good Linux compatibility                   | Recommended    |
| Remote Ubuntu VM   | Good Linux compatibility                   | Alternative    |
| Modal              | Cloud execution                            | Optional       |

WSL2 also supports NVIDIA CUDA workloads when the host has a compatible NVIDIA GPU and driver.

**Recommendation:** Use Windows for general desktop operations and WSL2 Ubuntu for Python development and execution.

---

## 2. Understand the Project Structure

The HW2 project follows the Python `src` layout:

```
hw2/
├── .python-version
├── .gitignore
├── README.md
├── pyproject.toml
├── uv.lock
├── .venv/
└── src/
    ├── agents/
    │   ├── __init__.py
    │   └── pg_agent.py
    ├── infrastructure/
    │   ├── __init__.py
    │   ├── log_utils.py
    │   ├── pytorch_util.py
    │   └── utils.py
    ├── networks/
    │   ├── __init__.py
    │   ├── critics.py
    │   └── policies.py
    └── scripts/
        ├── __init__.py
        ├── modal_run.py
        └── run.py
```

Important configuration files:

| File              | Responsibility                                       |
| ----------------- | ---------------------------------------------------- |
| `.python-version` | Specifies the preferred Python version               |
| `pyproject.toml`  | Declares project metadata and dependency constraints |
| `uv.lock`         | Records resolved dependency versions                 |
| `.venv/`          | Contains the actual Python virtual environment       |
| `src/`            | Contains project source code                         |

The `.venv/` directory is generated locally and should not be committed to Git.

---

## 3. Install and Configure WSL2 Ubuntu

### 3.1 Open Ubuntu

From Windows PowerShell:

```
wsl -l -v
```

Check that Ubuntu is running under WSL version 2.

Start Ubuntu:

```
wsl -d Ubuntu-24.04
```

Inside Ubuntu, verify:

```
uname -a
lsb_release -a
```

### 3.2 Install system dependencies

Update the package manager:

```
sudo apt update
sudo apt upgrade -y
```

Install the system packages required by the assignment:

```
sudo apt install -y \
    build-essential \
    cmake \
    swig \
    git \
    curl
```

Explanation:

| Package         | Purpose                                               |
| --------------- | ----------------------------------------------------- |
| build-essential | GCC, G++, Make and compilation tools                  |
| cmake           | Native library build configuration                    |
| swig            | Python bindings for native libraries, including Box2D |
| git             | Version control                                       |
| curl            | Downloading installation scripts                      |

The HW2 README specifically mentions installing SWIG and CMake if `box2d-py` installation fails.

---

## 4. Install uv in WSL2

uv is a Python project and package manager that can manage:

1. Python interpreters.
2. Virtual environments.
3. Dependency resolution.
4. Dependency installation.
5. Dependency locking.

Install uv inside Ubuntu:

```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Reload the shell:

```
source ~/.bashrc
```

Verify:

```
uv --version
```

Example:

```
uv 0.x.x
```

### Important: Windows and WSL have separate uv installations

Previously, uv was installed from Windows Git Bash:

```
C:\Users\michael\.local\bin\uv.exe
```

That installation is a Windows executable.

WSL requires its own Linux executable:

```
/home/<username>/.local/bin/uv
```

Do not copy the Windows `uv.exe` into WSL.

The two environments should also have separate `.venv` directories because Windows and Linux use different Python interpreters and binary packages.

### Optional: Windows Git Bash configuration

If you also want to use uv in Git Bash, add this to `~/.bashrc` in Git Bash:

```
export PATH="$HOME/.local/bin:$PATH"
```

Reload:

```
source ~/.bashrc
```

The Windows installation directory is:

```
C:\Users\<username>\.local\bin
```

Do not add the `env` shell script itself to Windows PATH. Add the directory containing `uv.exe`.

---

## 5. Understand Python Version Management

The HW2 project has a `.python-version` file:

```
3.10
```

This tells uv which Python version to use for the project.

### 5.1 Install Python

From the HW2 project root:

```
uv python install 3.10
```

Verify:

```
uv python list --only-installed
```

### 5.2 Understand the difference between pin and install

| Command                  | Responsibility                               |
| ------------------------ | -------------------------------------------- |
| `uv python pin 3.10`     | Creates or updates `.python-version`         |
| `uv python install 3.10` | Downloads and installs Python 3.10           |
| `uv python find 3.10`    | Locates an installed Python 3.10 interpreter |

Since `.python-version` already specifies Python 3.10, there is no need to run `uv python pin 3.10` again.

### 5.3 Understand requires-python

Your `pyproject.toml` contains:

```
requires-python = ">=3.10"
```

This means the project allows Python 3.10 and newer compatible versions.

It does not force uv to use Python 3.10. The `.python-version` file determines the preferred version.

If you want to restrict the project to Python 3.10:

```
requires-python = ">=3.10,<3.11"
```

For this assignment, keeping Python 3.10 is a sensible choice because of the older Gym dependency.

---

## 6. Configure pyproject.toml

The existing HW2 configuration:

```
[project]
name = "hw2-pg"
version = "0.1.0"
description = "Add your description here"
readme = "README.md"
requires-python = ">=3.10"
dependencies = [
    "matplotlib>=3.10.8",
    "ml-collections>=1.1.0",
    "modal>=1.3.0.post1",
    "opencv-python<4.12.0.88",
    "torch>=2.9.1",
    "tqdm>=4.67.1",
    "wandb[media]>=0.23.1",
    "gym[classic_control,mujoco,box2d]==0.25.2",
    "numpy<2.0.0",
]

[build-system]
requires = ["setuptools>=69"]
build-backend = "setuptools.build_meta"

[tool.setuptools]
package-dir = {"" = "src"}

[tool.setuptools.packages.find]
where = ["src"]
```

### 6.1 Project metadata

```
[project]
name = "hw2-pg"
version = "0.1.0"
requires-python = ">=3.10"
```

Defines project information and the supported Python version.

### 6.2 Dependencies

The dependency list specifies which packages are required.

Examples:

```
"torch>=2.9.1"
"numpy<2.0.0"
"gym[classic_control,mujoco,box2d]==0.25.2"
```

Version constraint operators:

| Operator | Meaning               |
| -------- | --------------------- |
| `==`     | Exact version         |
| `>=`     | Minimum version       |
| `<`      | Strictly less than    |
| `<=`     | Less than or equal to |
| `~=`     | Compatible release    |

The Gym extras specify which optional environment dependencies should be installed:

| Extra           | Environments                |
| --------------- | --------------------------- |
| classic_control | CartPole, MountainCar       |
| mujoco          | Ant, Hopper, Walker2d, etc. |
| box2d           | LunarLander, BipedalWalker  |

Do not remove extras unless you have verified that the assignment does not require those environments.

### 6.3 Build system and src layout

```
[build-system]
requires = ["setuptools>=69"]
build-backend = "setuptools.build_meta"

[tool.setuptools]
package-dir = {"" = "src"}

[tool.setuptools.packages.find]
where = ["src"]
```

These settings tell setuptools to discover Python packages under `src/`.

For example:

```
from agents.pg_agent import PGAgent
from networks.policies import Actor
from infrastructure.utils import some_function
```

The project can therefore be installed in editable mode, making these imports available without manually modifying `sys.path`.

---

## 7. Initialize the Environment

From the HW2 project root:

```
cd ~/projects/agentic-ai/courses/cs285_rl_hw2026spring/hw2
```

Install the Python interpreter:

```
uv python install 3.10
```

Create and synchronize the environment:

```
uv sync
```

This command automatically:

1. Reads `.python-version`.
2. Selects Python 3.10.
3. Creates `.venv/` if it does not exist.
4. Reads `pyproject.toml`.
5. Resolves direct and transitive dependencies.
6. Creates or updates `uv.lock`.
7. Installs the dependencies.
8. Installs the current project in editable mode.

Result:

```
hw2/
├── .python-version
├── .venv/
├── pyproject.toml
├── uv.lock
└── src/
```

There is no need to manually execute:

```
python -m venv .venv
pip install -r requirements.txt
```

uv handles environment creation and dependency installation.

---

## 8. Understand uv.lock

`uv.lock` is the dependency lockfile.

Its purpose is to make dependency installation reproducible across machines.

### 8.1 pyproject.toml vs uv.lock

Consider:

```
"torch>=2.9.1"
"numpy<2.0.0"
```

These specify acceptable dependency versions rather than exact versions.

uv resolves the dependency constraints and generates a lockfile.

For example, the resolved versions might be:

```
torch 2.9.1
numpy 1.26.4
```

The actual lockfile also contains:

- Transitive dependencies.
- Dependency relationships.
- Package sources.
- Platform-specific markers.
- Artifact hashes.

Three important layers:

| Component      | Responsibility                             |
| -------------- | ------------------------------------------ |
| pyproject.toml | Declares acceptable dependency constraints |
| uv.lock        | Records resolved dependency versions       |
| .venv/         | Contains installed packages                |

### 8.2 uv lock vs uv sync

| Command             | Responsibility                                   |
| ------------------- | ------------------------------------------------ |
| `uv lock`           | Resolve dependencies and update the lockfile     |
| `uv sync`           | Synchronize the environment with the lockfile    |
| `uv lock --upgrade` | Re-resolve dependencies, allowing newer versions |
| `uv sync --locked`  | Synchronize without allowing lockfile changes    |

### 8.3 Common scenarios

**Scenario A: First-time setup**

```
uv sync
```

If no lockfile exists, uv resolves dependencies and generates `uv.lock`.

**Scenario B: Normal development**

```
uv sync
```

uv uses the existing lockfile and makes the environment match it.

It does not arbitrarily upgrade every dependency just because newer versions are available.

**Scenario C: Upgrade all dependencies**

```
uv lock --upgrade
uv sync
```

**Scenario D: Upgrade one dependency**

```
uv lock --upgrade-package torch
uv sync
```

This targets PyTorch for an upgrade while preserving other locked versions where possible.

### 8.4 What if pyproject.toml changes?

Suppose you add:

```
"scipy>=1.15.0"
```

Update the lockfile:

```
uv lock
uv sync
```

Or simply:

```
uv sync
```

uv normally detects configuration changes and updates the lockfile automatically.

However:

```
uv sync --locked
```

will fail if the lockfile needs updating.

This is useful in CI/CD and reproducible installation workflows.

---

## 9. Run Python Code

Because this project uses the `src` layout and is installed in editable mode, use `uv run` to execute Python code.

### 9.1 Run the assignment

The HW2 README provides this command:

```
uv run src/scripts/run.py \
    --env_name CartPole-v0 \
    -n 100 \
    -b 1000 \
    --exp_name cartpole
```

You can also use module execution:

```
uv run python -m scripts.run \
    --env_name CartPole-v0 \
    -n 100 \
    -b 1000 \
    --exp_name cartpole
```

Both are valid ways to run the assignment. The first follows the course README exactly.

### 9.2 Run on Modal

```
uv run modal run src/scripts/modal_run.py \
    --env_name CartPole-v0 \
    -n 100 \
    -b 1000 \
    --exp_name cartpole
```

The course README notes that Modal is optional and that local laptop CPU execution may be faster for this assignment.

### 9.3 Verify imports

```
uv run python -c "import torch, gym, cv2, matplotlib; print('All imports successful')"
```

Check Python:

```
uv run python --version
```

Check PyTorch:

```
uv run python -c "import torch; print(torch.__version__)"
```

Check CUDA:

```
uv run python -c "import torch; print(torch.cuda.is_available())"
```

Check Gym:

```
uv run python -c "import gym; print(gym.__version__)"
```

Check MuJoCo:

```
uv run python -c "import mujoco; print(mujoco.__version__)"
```

---

## 10. Troubleshooting: MuJoCo Download Failure

### 10.1 Understand the error

A previous Windows installation produced:

```
error: Failed to download `mujoco==2.2.0`

cause: Request failed after 3 retries

cause: Failed to fetch:
https://files.pythonhosted.org/packages/.../
mujoco-2.2.0-cp310-cp310-win_amd64.whl

cause: operation timed out
```

Interpretation:

| Error detail           | Meaning                           |
| ---------------------- | --------------------------------- |
| mujoco==2.2.0          | Required package version          |
| cp310                  | CPython 3.10                      |
| win_amd64              | Windows 64-bit wheel              |
| files.pythonhosted.org | PyPI package download server      |
| operation timed out    | Download did not complete in time |

uv had already completed dependency resolution:

```
Using CPython 3.10.22
Creating virtual environment at: .venv
Resolved 119 packages in 2ms
```

Therefore, this was a download failure, not a dependency-resolution failure.

### 10.2 Test PyPI connectivity

```
curl -I --connect-timeout 10 https://pypi.org/simple/mujoco/
```

Test the package file server:

```
curl -I --connect-timeout 10 https://files.pythonhosted.org/
```

If these commands time out, investigate network connectivity or proxy settings.

### 10.3 Configure the proxy

If using Clash or another proxy, configure the HTTP proxy.

For example, if the proxy listens on port 7890:

```
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
```

Test:

```
curl -I https://files.pythonhosted.org/
```

If successful:

```
uv sync
```

Replace 7890 with your actual proxy port.

Note:

- In Windows Git Bash, `127.0.0.1` normally refers to Windows itself.
- In WSL, networking and localhost forwarding depend on the WSL networking configuration.
- If the Windows proxy is not reachable through WSL localhost, use the appropriate Windows host address or configure mirrored networking.

### 10.4 Increase download timeout

If the connection works but is slow:

```
export UV_HTTP_TIMEOUT=120
uv sync
```

Increase retry count:

```
export UV_HTTP_RETRIES=5
uv sync
```

These settings help with slow downloads but cannot fix a blocked server or invalid proxy configuration.

### 10.5 Linux vs Windows wheel

The previous error requested:

```
mujoco-2.2.0-cp310-cp310-win_amd64.whl
```

In WSL Ubuntu, uv should select a Linux-compatible wheel when one is available:

```
mujoco-2.2.0-cp310-cp310-manylinux_*.whl
```

The exact wheel tag depends on the published artifact.

Changing operating systems does not automatically solve a network timeout, but WSL provides a more suitable Linux environment for this assignment.

---

## 11. Troubleshooting: Box2D and Native Dependencies

The course README mentions:

```
If you see an error about swig when installing box2d-py,
you may need to install swig and cmake.
```

On Ubuntu:

```
sudo apt install -y swig cmake build-essential
```

Then retry:

```
uv sync
```

If the environment already exists and the package installation failed, uv can retry the synchronization.

---

## 12. VS Code Integration

Use VS Code Remote - WSL to work directly inside Ubuntu.

### 12.1 Open the project

Inside WSL:

```
cd ~/projects/agentic-ai/courses/cs285_rl_hw2026spring/hw2
code .
```

VS Code should open the project in the WSL environment.

Install these VS Code extensions in the WSL environment:

- Python
- Pylance
- Jupyter

### 12.2 Select the Python interpreter

Press:

```
Ctrl + Shift + P
```

Select:

```
Python: Select Interpreter
```

Choose:

```
<project-root>/.venv/bin/python
```

Verify in the VS Code terminal:

```
which python
```

Expected:

```
/home/<username>/projects/agentic-ai/.../hw2/.venv/bin/python
```

### 12.3 Optional VS Code settings

Create `.vscode/settings.json`:

```
{
    "python.defaultInterpreterPath": "${workspaceFolder}/.venv/bin/python",
    "python.analysis.extraPaths": [
        "${workspaceFolder}/src"
    ],
    "python.terminal.activateEnvironment": true
}
```

`python.analysis.extraPaths` helps Pylance resolve imports under `src/`.

It affects editor analysis and does not replace the editable installation.

---

## 13. Git Management

Recommended `.gitignore`:

```
# Python virtual environment
.venv/

# Python cache
__pycache__/
*.py[cod]

# Testing
.pytest_cache/

# IDE
.vscode/
.idea/

# Jupyter
.ipynb_checkpoints/

# Build artifacts
dist/
build/
*.egg-info/
```

Recommended Git policy:

| File              | Commit to Git? | Reason                             |
| ----------------- | -------------- | ---------------------------------- |
| `.python-version` | Yes            | Python version consistency         |
| `pyproject.toml`  | Yes            | Dependency constraints             |
| `uv.lock`         | Yes            | Reproducible dependency resolution |
| `.venv/`          | No             | Machine-specific environment       |
| `src/`            | Yes            | Source code                        |

### Recreate the environment on another machine

After cloning:

```
git clone <repository-url>
cd hw2

uv python install
uv sync --locked
```

`--locked` ensures that the existing lockfile is not modified.

### Rebuild the environment from scratch

If `.venv` becomes corrupted:

```
rm -rf .venv
uv sync --locked
```

This recreates the virtual environment using the existing lockfile.

---

## 14. PyTorch and CUDA Considerations

Before configuring CUDA, check whether WSL can access your NVIDIA GPU.

From WSL:

```
nvidia-smi
```

Then:

```
uv run python -c "import torch; print(torch.cuda.is_available())"
```

If CUDA is available, PyTorch can use the GPU.

If not, the assignment can still run on CPU.

Important:

- Install the NVIDIA Windows driver that supports WSL GPU computing.
- Do not install a separate Linux NVIDIA display driver inside WSL.
- Check the PyTorch installation selector for the appropriate CUDA-enabled wheel.
- Avoid changing the course dependency versions unnecessarily.

References:

[https://docs.nvidia.com/cuda/wsl-user-guide/](https://docs.nvidia.com/cuda/wsl-user-guide/)

[https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)

---

## 15. Recommended Daily Workflow

### Initial setup

```
cd ~/projects/agentic-ai/courses/cs285_rl_hw2026spring/hw2

uv python install
uv sync
```

### Run the assignment

```
uv run src/scripts/run.py \
    --env_name CartPole-v0 \
    -n 100 \
    -b 1000 \
    --exp_name cartpole
```

### Add a dependency

```
uv add scipy
```

### Run tests

```
uv run pytest
```

### Inspect dependencies

```
uv tree
```

### Upgrade dependencies

```
uv lock --upgrade
uv sync
```

### Recreate the environment

```
rm -rf .venv
uv sync --locked
```

---

## 16. Quick Reference

| Task                      | Command                                            |
| ------------------------- | -------------------------------------------------- |
| Install uv                | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Install Python 3.10       | `uv python install 3.10`                           |
| Create/update environment | `uv sync`                                          |
| Run Python script         | `uv run python script.py`                          |
| Run HW2                   | `uv run src/scripts/run.py ...`                    |
| Add dependency            | `uv add scipy`                                     |
| Remove dependency         | `uv remove scipy`                                  |
| Update dependencies       | `uv lock --upgrade && uv sync`                     |
| Inspect dependency tree   | `uv tree`                                          |
| Reinstall environment     | `uv sync --reinstall`                              |
| Recreate environment      | `rm -rf .venv && uv sync --locked`                 |

### Core principles

1. `pyproject.toml` defines project requirements.
2. `.python-version` specifies the preferred Python version.
3. `uv.lock` records the resolved dependency versions.
4. `.venv/` contains the installed Python environment.
5. `uv sync` synchronizes the environment.
6. `uv sync --locked` enforces the existing lockfile.
7. Commit `.python-version`, `pyproject.toml`, and `uv.lock`.
8. Never commit `.venv/`.
9. Use WSL2 Ubuntu for Linux-based RL development.
10. Avoid upgrading legacy assignment dependencies unless necessary.

---

## 17. Official Documentation

- uv project guide: [https://docs.astral.sh/uv/guides/projects/](https://docs.astral.sh/uv/guides/projects/)
- uv Python management: [https://docs.astral.sh/uv/concepts/python-versions/](https://docs.astral.sh/uv/concepts/python-versions/)
- uv dependency management: [https://docs.astral.sh/uv/concepts/projects/dependencies/](https://docs.astral.sh/uv/concepts/projects/dependencies/)
- uv lockfile: [https://docs.astral.sh/uv/concepts/projects/lockfile/](https://docs.astral.sh/uv/concepts/projects/lockfile/)
- uv synchronization: [https://docs.astral.sh/uv/concepts/projects/sync/](https://docs.astral.sh/uv/concepts/projects/sync/)
- Gym documentation: [https://www.gymlibrary.dev/](https://www.gymlibrary.dev/)
- MuJoCo: [https://mujoco.org/](https://mujoco.org/)
- PyTorch: [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)
- CUDA on WSL: [https://docs.nvidia.com/cuda/wsl-user-guide/](https://docs.nvidia.com/cuda/wsl-user-guide/)

## **My recommended next steps**

I would implement this in the following order rather than trying to fix everything in Windows Git Bash:

1. Open WSL Ubuntu 24.04.
2. Install Linux uv and Python 3.10.
3. Clone the repository into `~/projects/`, not `/mnt/e/`.
4. Install `swig`, `cmake`, and build tools.
5. Run `uv sync`.
6. If MuJoCo download times out, configure the WSL proxy and retry.
7. Run the CartPole experiment before attempting more complex environments.

**One important distinction:** The WSL migration addresses the platform compatibility concerns, but the MuJoCo timeout still needs network connectivity to PyPI. It is not guaranteed to disappear simply by switching to Linux.