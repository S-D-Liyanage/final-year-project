# FER-2013 Facial Emotion Recognition: Julia and Python

This workspace contains final-year project experiments comparing image
classification in Julia and Python. The main comparison uses convolutional
neural networks to classify the seven facial-expression categories in the
FER-2013 dataset. It includes data preparation, CPU/GPU training, hyperparameter
tuning, and saved experiment metrics and plots.

## Workspace layout

| Folder | Contents |
| --- | --- |
| `julia_vs_python/` | Main, side-by-side Julia and Python workflow, with scripts, dependencies, and structured results. |
| `julia/` | Additional Julia experiments, historical runs, plots, and result files. |
| `python/` | Additional Python/TensorFlow experiments, tuning and thesis results, and plots. |

The `julia/` and `python/` folders contain experiments from different iterations.
For a reproducible language-to-language comparison, start with the scripts and
results in `julia_vs_python/`.

## Dataset

The scripts expect the FER-2013 CSV file at:

```text
julia_vs_python/data/fer2013.csv
```

Obtain the dataset from a source whose terms permit your intended use. The
dataset is not included in this repository. Do not upload it, or derived data,
unless you have confirmed that redistribution is allowed. The preparation
scripts use the dataset's `Usage` column to preserve its Training, PublicTest,
and PrivateTest splits.

The seven labels are Angry, Disgust, Fear, Happy, Sad, Surprise, and Neutral.
The Julia preparation script creates `data/fer_data.bson`; the Python
preparation script creates NumPy arrays in `data/`. These are generated locally
and are excluded from Git.

## Requirements

- Python 3.10 and the packages pinned in `julia_vs_python/python/requirements.txt`
- Julia 1.10 and the packages declared in `julia_vs_python/julia/Project.toml`
- A compatible NVIDIA GPU and driver for GPU training; CPU training scripts are
  also provided

GPU support depends on your operating system, hardware, driver, and framework
installation. The recorded GPU results are from this workspace and may not be
bit-for-bit reproducible on another machine.

## Run the main comparison

Run commands from the `julia_vs_python/` directory. First place the dataset at
`data/fer2013.csv`.

### Python

Create and activate a virtual environment, then install the pinned packages:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r python/requirements.txt
```

Prepare data, then run either the CPU or GPU tuning/training scripts:

```bash
python python/01_prepare_data.py
python python/02_tune_cpu.py
python python/03_train_cpu.py
```

For GPU runs, use `python/02_tune_gpu.py` and `python/03_train_gpu.py` instead.

### Julia

Instantiate the project dependencies and prepare the Julia data:

```bash
julia --project=julia -e 'using Pkg; Pkg.instantiate()'
julia --project=julia julia/01_prepare_data.jl
```

Then run either the CPU or GPU tuning/training scripts:

```bash
julia --project=julia julia/02_tune_cpu.jl
julia --project=julia julia/03_train_cpu.jl
```

For GPU runs, use `julia/02_tune_gpu.jl` and `julia/03_train_gpu.jl` instead.
Julia GPU training requires a working CUDA setup.

Training and tuning metrics are written under `julia_vs_python/results/`.
Inspect the JSON files there for the configuration and metrics associated with
each recorded run.

## Recorded GPU results

The following values are from the result JSON files in `julia_vs_python/` and
are included as recorded experiment outputs, not as a guarantee of results on
other machines:

| Implementation | Best validation accuracy | Test accuracy |
| --- | ---: | ---: |
| Julia / Flux | 61.24% | 60.10% |
| Python / TensorFlow | 56.95% | 57.37% |

## Preparing the workspace for GitHub

The root `.gitignore` excludes local virtual environments, dataset copies and
generated arrays, model/checkpoint files, and installer packages. In
particular, the workspace contains a large CUDA `.deb` package that should not
be committed. Keep experiment summaries, source scripts, and reasonably sized
plots/results if you want to share them.

Before publishing, review `git status` and confirm that no dataset, credentials,
private files, or other material you are not allowed to share is staged.
GitHub blocks individual files larger than 100 MB; use Git LFS only when you
have permission to share a large artifact and have a reason to include it.

To publish this workspace as a new GitHub repository:

1. Create an empty repository on GitHub (do not initialize it with a README).
2. From this folder, run:

   ```bash
   git init
   git add README.md .gitignore julia julia_vs_python python
   git status --short
   ```

3. Review the staged files, then commit and connect the GitHub repository:

   ```bash
   git commit -m "Add final-year project"
   git branch -M main
   git remote add origin https://github.com/<YOUR-USERNAME>/<YOUR-REPOSITORY>.git
   git push -u origin main
   ```

Replace the placeholders with your GitHub username and repository name. If Git
asks for your author name or email, configure them with the values you want
associated with your commits.

## License and responsible use

No project license is included. Before making the repository public, confirm
that you have permission to publish the code and results, and choose a license
for your own work if appropriate. The dataset may have separate terms.

This project is for research and educational benchmarking. Facial-expression
classification can be inaccurate and should not be used to make consequential
decisions about people.
