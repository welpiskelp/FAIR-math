# FAIR-Math project setup, Ollama installation, and running instructions

## 1. Which Ollama and model does this project use?

Ollama is the application that downloads and runs language models locally. The model used by FAIR-Math is **Qwen3 1.7B**, identified by **`qwen3:1.7b`**. Here, 1.7B means approximately 1.7 billion parameters.

Checked on this Windows device on 5 December 2026:

| Item | Value |
| --- | --- |
| Installed Ollama CLI version | `0.40.21` |
| Running Ollama server version | `0.40.21` |
| Installed model | `qwen3:1.7b` |
| Local model ID | `8f68893c685c` |
| Model download size | Approximately 1.4 GB |
| Executable | `C:\Users\HP\AppData\Local\Programs\Ollama\ollama.exe` |
| Project API address | `http://localhost:11434` |

The project calls this local API without an API key. Internet access is needed to download Ollama, the model, and project dependencies; downloaded model inference runs locally.

Use the explicit tag `qwen3:1.7b`. The unqualified name `qwen3` can select a different model size. See the [official model page](https://ollama.com/library/qwen3:1.7b).

## 2. Install Ollama on another computer

### Windows

1. Open the [official Windows download page](https://ollama.com/download/windows).
2. Download and run `OllamaSetup.exe`, then complete installation.
3. Open Ollama from the Start menu.
4. Open a new PowerShell window and check installation:

```powershell
ollama --version
```

Current official requirements include Windows 10 22H2 or newer. Allow at least 4 GB for the Windows application plus model storage and working space. The 1.4 GB model file size is not its total runtime memory requirement. See [Windows installation documentation](https://docs.ollama.com/windows).

### macOS

Download from the [official download page](https://ollama.com/download), open the disk image, drag Ollama into Applications, and launch it. Complete the command-line setup if prompted, then run `ollama --version` in Terminal. Current documentation requires macOS 14 or newer; see [macOS requirements](https://docs.ollama.com/macos).

### Linux

Run the official installer in a terminal:

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama --version
```

On a systemd installation, start the service if needed:

```bash
sudo systemctl start ollama
```

See the [official Linux instructions](https://docs.ollama.com/linux) for architecture, GPU, and service setup details.

## 3. Download and run the model

These commands work in PowerShell or a macOS/Linux terminal:

```text
ollama pull qwen3:1.7b
ollama list
ollama run qwen3:1.7b
```

The first command downloads the model; the second confirms it is available; the third starts an interactive chat. Try:

```text
What is 12 multiplied by 8? /no_think
```

Type `/bye` to exit the chat. To release the model from memory afterward:

```text
ollama stop qwen3:1.7b
```

If the commands cannot connect to Ollama, open the desktop app or run the following in a separate terminal and leave it open:

```text
ollama serve
```

Only start a server if one is not already running. An address-already-in-use message on port 11434 usually means the existing server is already listening.

## 4. Verify the local API on Windows

In PowerShell:

```powershell
Invoke-RestMethod -Uri 'http://localhost:11434/api/version'

$body = @{
    model = 'qwen3:1.7b'
    messages = @(@{ role = 'user'; content = 'What is 12 multiplied by 8?' })
    stream = $false
    think = $false
} | ConvertTo-Json -Depth 5

$result = Invoke-RestMethod -Uri 'http://localhost:11434/api/chat' -Method Post -ContentType 'application/json' -Body $body
$result.message.content
```

The version request checks the running server. The chat request should return a response containing 96. This matches the project's use of the native chat API with thinking disabled.

## 5. Run this FAIR-Math project

FAIR-Math is a Python command-line experiment pipeline. You run its modules from PowerShell and view generated JSON results or the saved HTML report in a browser.

### Step 1: Open the project folder

Install Python 3.10 or newer and copy or clone the project onto the destination computer. Open PowerShell and enter the project root, where `requirements.txt` and `fair_math` are located. On this computer:

```powershell
Set-Location 'C:\Users\HP\Desktop\Final Year Projects\Prompt Eng'
python --version
```

On another device, replace the path with the location of your copied project.

### Step 2: Create the Python environment

Create a fresh environment on the destination device; do not copy an existing virtual environment from another computer.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

The commands below call the environment's Python directly, so activating it is unnecessary. If `python` is not recognized but the Windows Python launcher is installed, use `py -3 -m venv .venv` for environment creation.

### Step 3: Prepare the dataset and corrupted examples

```powershell
.\.venv\Scripts\python -m fair_math.prepare_data --download
.\.venv\Scripts\python -m fair_math.prepare_corruptions
```

These commands prepare GSM8K cases under `data/processed` and reasoning-error examples under `data/corruptions`. If the raw dataset is already cached in `data/raw`, omit `--download` to rebuild offline.

### Step 4: Check the project installation

```powershell
.\.venv\Scripts\python -m unittest discover -s tests -v
```

To try the baseline pipeline without loading a real model, optionally run:

```powershell
.\.venv\Scripts\python -m fair_math.run_baselines --config configs/baselines.mock.json --output-dir runs/my-device-mock
```

Mock results are synthetic and only check the pipeline; they do not measure model quality.

### Step 5: Run a small experiment with Ollama

Open the Ollama app and verify the model is installed:

```powershell
ollama list
Invoke-RestMethod -Uri 'http://localhost:11434/api/version'
```

If needed, download the model using `ollama pull qwen3:1.7b`. If the server is stopped, run `ollama serve` in a separate terminal and leave it open. Then run the baseline experiments E1-E4:

```powershell
.\.venv\Scripts\python -m fair_math.run_baselines --config configs/baselines.live.json --output-dir runs/my-device-smoke
```

This selects one development corruption per error type by default. Wait for the command to finish and print its summary. Generation time depends on the device.

To include adaptive recovery and the oracle comparison (E1-E6), run:

```powershell
.\.venv\Scripts\python -m fair_math.run_recovery --config configs/recovery.live.json --output-dir runs/my-device-recovery
```

Use a new output directory name for each run; the runner rejects existing directories. The recovery command includes the baselines, so it can also be run independently after setup.

### Step 6: Inspect your results

Each experiment directory contains:

| File | Contents |
| --- | --- |
| `summary.json` | Overall execution summary and completion status |
| `runs.jsonl` | Individual results, scores, and recovery metadata |
| `calls.jsonl` | Model requests, responses, usage, and latency |
| `config.json` | Configuration used for the run |
| `batch_manifest.json` | Batch scope and provenance |

Read the recovery summary and generate development metrics:

```powershell
Get-Content runs/my-device-recovery/summary.json
.\.venv\Scripts\python -m fair_math.report_development --candidate-dir runs/my-device-recovery --output-dir reports/my-device-recovery
Get-Content reports/my-device-recovery/report.json
```

The development report is JSON. For the completed project's existing visual report, open `reports/phase8-final-v2/report.html` in a browser, or use:

```powershell
Start-Process 'reports/phase8-final-v2/report.html'
```

That HTML file shows the saved final held-out experiment, not the new development smoke test. Viewing it does not require Ollama.

### Step 7: Optional larger development run

After the small test succeeds, run all eligible development variants:

```powershell
.\.venv\Scripts\python -m fair_math.run_recovery --config configs/recovery.live.json --all-development --output-dir runs/my-device-full-development
.\.venv\Scripts\python -m fair_math.report_development --candidate-dir runs/my-device-full-development --output-dir reports/my-device-full-development
```

This makes substantially more model calls. Keep the computer awake and Ollama running until it finishes. It uses development data; frozen held-out reproduction is described in section 6.

### Step 8: Optional regeneration of the final HTML report

If the saved `runs/phase7-held-out-final-v2` batch and its supporting project artifacts are present, regenerate the final report without new model calls:

```powershell
.\.venv\Scripts\python -m pip install -r requirements-analysis.txt
.\.venv\Scripts\python -m fair_math.report_held_out --run-dir runs/phase7-held-out-final-v2 --output-dir reports/my-device-final-report
Start-Process 'reports/my-device-final-report/report.html'
```

Use a fresh report directory. If dependency installation reports an incompatible Python version, use a Python version supported by the pinned reporting dependency in `requirements-analysis.txt` and create a fresh environment.

### macOS/Linux command equivalents

Create the environment with `python3 -m venv .venv` and replace `.\.venv\Scripts\python` with `.venv/bin/python` in the commands above. Use `cd` to enter the project folder and `cat` instead of `Get-Content`. Open the HTML report using your file manager or browser.

### Live model settings

The live configuration in `configs/baselines.live.json` uses:

- Model: `qwen3:1.7b` through Ollama at `http://localhost:11434`.
- Temperature: `0`; top-p: `1`; maximum output tokens: `1024`.
- Thinking: disabled; request timeout: `300` seconds.

## 6. Reproducing the frozen experiments

The completed experiments have a stricter runtime requirement than a normal development smoke test. `freezes/phase6-v2/manifest.json` records:

```text
Ollama version: 0.40.17
Model: qwen3:1.7b
Model digest: 8f68893c685c3ddff2aa3fffce2aa60a30bb2da65ca488b61fff134a4d1730e7
```

The currently installed version, `0.40.21`, does not match this frozen runtime. A current installer is suitable for ordinary setup, but it does not establish exact experiment reproduction. For that purpose, obtain the matching platform package from [Ollama's official release archive](https://github.com/ollama/ollama/releases), verify the running server version and model digest, then run:

```powershell
.\.venv\Scripts\python -m fair_math.run_held_out --preflight
```

Preflight checks the frozen setup without starting the held-out inference batch. Do not change the frozen manifest to bypass a mismatch. The model tag alone does not prove a matching digest. Refer to `README.md` for the completed experiment and reporting workflows.

## 7. Common problems

| Problem | What to do |
| --- | --- |
| `ollama` is not recognized | Reopen the terminal after installation. On Windows, check that `%LOCALAPPDATA%\Programs\Ollama` is on PATH. |
| Cannot connect to Ollama | Start the Ollama app or `ollama serve`, then check `/api/version`. |
| Model not found | Run `ollama pull qwen3:1.7b` and check `ollama list`. |
| Slow response or memory error | Close other memory-heavy applications and stop unused models. Initial model loading can take longer. |
| Project request times out | Confirm a direct model chat works first. Development timeout settings are in `configs/baselines.live.json`; leave frozen experiment settings intact. |
| Virtual environment fails after copying the project | Create a fresh environment with a locally installed Python and reinstall requirements. |
| Output directory already exists | Choose a new `--output-dir` instead of overwriting saved results. |
| Frozen preflight reports a version mismatch | Restore the recorded runtime for reproduction, or use the development smoke-test workflow for ordinary testing. |
