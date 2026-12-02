# Artifact Appendix

Paper title: **Private in Isolation, Revealing in Sequence: Privacy Games for Multi-Turn LLM Prompts**

Requested Badge(s):
  - [x] **Available**
  - [x] **Functional**
  - [ ] **Reproduced**

## Description

Code for the paper by Ahmad Mohammadi and Ivan Habernal, PoPETs 2027, issue 2.

The repository holds:

- `synthetic/` and `run_synthetic.sh`: the synthetic experiments that rebuild Figures 3 and 8,
- `poc/poc.py` and `poc/poc.yaml`: a proof of concept of the sequential LP (Algorithm 1),
- `poc/full_horizon.py`: a proof of concept of the full-horizon LP (Section 4.2),
- `poc/toy_bundle.json` and `poc/example_*.jsonl`: hand-written example inputs,
- `privseq/`: the library (per-turn and full-horizon LP, posterior update, stop rule, budget
  allocation, certified bound, candidate assembly, cost tables, metrics),
- `scripts/`, `configs/` and `run_all.sh`: the pipeline as run for the paper, for reference.

It is code only. It has no data and no results. The real-data tables and figures are not
reproduced. License: MIT (file `LICENSE`).

### Security/Privacy Issues and Ethical Concerns

There is no risk for the machine that runs the artifact, and nothing needs elevated rights. Mode B
of `poc/poc.py` contacts only the endpoint you set. It sends only the public pool entries and the
public reference questions, never the private session texts. The API key is read from an
environment variable and is never logged or written. There is no personal data and no dataset text.
If you use your own data or models, check their licenses first.

## Basic Requirements

### Hardware Requirements

A laptop is enough: no GPU, 2 CPU cores, 2 GB of free RAM. Mode B needs a chat model that you
provide, either an OpenAI-compatible endpoint or a local model on a GPU. The pipeline in `scripts/`
needs several GPUs and is not part of the evaluation.

### Software Requirements

1. OS: tested on Ubuntu 24.04 (Linux x86_64). Any OS that runs Docker or Python 3.12 should work.
2. OS packages: none beyond Docker. Without Docker you need Python 3.12 with `venv` and `pip`.
3. Packaging: Docker, tested with Docker 29.9.3. The `Dockerfile` builds the image.
4. Interpreter: Python 3.12 (3.12.16 in the `python:3.12-slim` image, 3.12.3 without Docker).
5. Packages: pinned in `requirements.txt`: numpy 2.1.3, scipy 1.14.1, PyYAML 6.0.4, matplotlib
   3.9.4 and the dependencies of matplotlib. The extras in `pyproject.toml` are not needed.
6. ML models: none required. `backend: mock` (fake answers) and `embedder: hash` (no download)
   are the dummy model. They run the same code path as a real model.
7. Datasets: none required, none included. Hand-written example files in `poc/` show the formats.

### Estimated Time and Storage Consumption

Human time is about 10 minutes. Image build: about 1 minute. `poc/poc.py`: about 2 s.
`poc/full_horizon.py`: under 1 s. Figure 3: about 100 s and 0.5 GB RAM. Figure 8: about 12 min and
1.4 GB RAM at the paper setting (100000 rollouts), or about 1 min with 15000 rollouts. Both figures
in quick mode take about 3 minutes. The image takes about 0.6 GB. The outputs take a few MB.

## Environment

### Accessibility

Public GitHub repository of the TrustHLT group, MIT license:
https://github.com/trusthlt/multi-turn-privacy-games/tree/main

### Set Up the Environment

With Docker (`-t` names the image, the final `.` means "build from the Dockerfile here"):

```bash
git clone https://github.com/trusthlt/multi-turn-privacy-games.git
cd multi-turn-privacy-games
docker build -t multi-turn-privacy-games:main .
```

Without Docker, from the repository root:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

`-m venv .venv` makes a private Python environment in `.venv`. `-r` installs the packages listed in
the file. `-e .` installs `privseq` from this folder, so code edits take effect at once.

### Testing the Environment

```bash
docker run --rm multi-turn-privacy-games:main python poc/poc.py
```

`--rm` deletes the container when the command ends. Without Docker, run `python poc/poc.py`. It
needs no model and no network. The exit code is 0. The output ends with a summary table with one row per mechanism, and then the
line `All per-session bounds hold.`

## Artifact Evaluation

### Main Results and Claims

#### Main Result 1: Distortion-only has the same cost as DP and Joint but far less privacy

Figure 3 (Section 6.2, Appendix B.2): synthetic single-turn instances, K = 25, 12 users, 7 DP
budgets. DP and Joint overlap. At the same utility cost, Distortion-only has a much lower Bayes
error than DP and Joint. See [Experiment 1](#experiment-1-figure-3).

#### Main Result 2: The certified bounds hold

Figure 8 (Appendix B.1): capped randomized response, K in {10, 20}, eps in {0.25, 0.5, 1.0},
d_m = 0.3, T = 50. At every turn the empirical Bayes error stays above the general guarantee
(Theorem 1) and the mechanism-specific guarantee (Corollary 3). See [Experiment 2](#experiment-2-figure-8).

#### Main Result 3: The sequential LP mechanism runs end to end

Algorithm 1 runs end to end, and every session meets its per-session bound. This is a functional
claim, not a number of the paper. See [Experiment 3](#experiment-3-sequential-lp-proof-of-concept).

#### Main Result 4: The full-horizon LP runs and is never worse than the sequential LP

Its cost is never above the sequential LP's at the same total budget. This is a functional claim,
not a number of the paper. See [Experiment 4](#experiment-4-full-horizon-lp-proof-of-concept).

### Experiments

Run all commands from the repository root. One command runs Experiments 1 and 2 (the second line is
quick mode, about 3 minutes):

```bash
docker run --rm -v "$PWD/figures:/workspace/figures" multi-turn-privacy-games:main \
    bash run_synthetic.sh
docker run --rm -v "$PWD/figures:/workspace/figures" -e FIG8_ROLLOUTS=15000 \
    multi-turn-privacy-games:main bash run_synthetic.sh
```

`-v` links the folder `./figures` on your machine to the container, so the figures appear there (on
Linux they are owned by root). `-e` sets an environment variable in the container. Without Docker,
run `bash run_synthetic.sh` or `FIG8_ROLLOUTS=15000 bash run_synthetic.sh`. The run ends with
`Done. Figures are in ...`. Font warnings such as `'created' timestamp seems very low` are harmless.

#### Experiment 1: Figure 3

- Time: about 100 compute-seconds.

Output: `figures/fig3_constraint_tradeoff.pdf` and `.png`. The script prints the cost range
and the Bayes-error range (`re-id`) of each mechanism. The Distortion-only `re-id` range should lie
clearly below the DP and Joint range.

#### Experiment 2: Figure 8

- Time: about 12 compute-minutes, or about 1 minute in quick mode.

Output: `figures/fig8_guarantee_validation.pdf` and `.png`. The script prints a table with one
row per (K, eps).

`D^emp` is the empirical Bayes error, `D^cnt` the guarantee of Corollary 3 and `D^CPG` the guarantee
of Theorem 1, at the final turn. `valid` is `True` if the empirical curve stays above both
guarantees at every turn (tolerance 0.006 for simulation noise). All six rows should end with
`True`.

#### Experiment 3: Sequential LP proof of concept

- Time: about 2 compute-seconds. Command: `python poc/poc.py` (Docker form in
  [Testing the Environment](#testing-the-environment)).

It runs `ours`, `uniform_split`, `dp_only` and `distortion_only` on the toy bundle (K = 5, T = 3,
M = 10, 5 calibration and 10 evaluation sessions):

1. At each turn it draws M public candidates from the toy pool. The draw never uses the secret.
2. It solves the per-turn LP (DP budget plus distortion floor) and releases one candidate.
3. It updates the adversary's exact Bayes posterior. A session stops when the LP is infeasible.
4. The budget split of `ours` comes from the calibration sessions, as in the paper.
5. It checks every session against its per-session bound and exits with code 1 if one fails.

Expected result: the summary described in [Testing the Environment](#testing-the-environment).

#### Experiment 4: Full-horizon LP proof of concept

- Time: under 1 compute-second.

```bash
docker run --rm multi-turn-privacy-games:main python poc/full_horizon.py
```

Optional flags: `--seed N` (seed of the candidate draw) and `--bundle PATH`. On the toy bundle it
compares the full-horizon LP (the exact optimum over all release sequences) with the sequential LP
at the same total budget eps_T, split evenly over the turns, with no distortion floor. It uses eps_T
in {0.5, 1.0, 2.5}, T in {2, 3}, M in {2, 3} candidates per turn, K = 5 and a uniform prior, as in
Section 6.3 and Appendix B.4. Both costs are exact. It exits with code 1 if one of four checks
fails: the full-horizon cost is never above the sequential cost, the returned table meets the DP
constraint and its rows sum to 1, an extra instance with a sequence-level distortion floor meets
the floor, and at T = 1 the full-horizon LP equals the per-turn LP. Expected output: one row per setting with both
costs and their relative gap, then a line that ends with `all passed`.

The toy costs are only 0, 0.5 or 1, so the gap it prints is larger than in the paper. The script shows that the solver works. It does not reproduce Figure 4.

#### Experiment 5 (optional): Mode B with your own model

- Time: a few compute-seconds with the mock backend. With a model, 46 calls with the example files.

Mode B builds the paper's public-reference cost, candidate assembler and semantic distance from the
answers of a chat model and a sentence embedder. The first command needs no model and checks the
code path only. The second uses an OpenAI-compatible endpoint:

```bash
docker run --rm -e PRIVSEQ_BACKEND=mock -e PRIVSEQ_EMBEDDER=hash \
    multi-turn-privacy-games:main python poc/poc.py --llm

export MY_API_KEY=...    # only if the server needs a key
docker run --rm -e PRIVSEQ_BASE_URL=https://your-endpoint/v1 -e PRIVSEQ_MODEL=your-model \
    -e PRIVSEQ_API_KEY_ENV=MY_API_KEY -e MY_API_KEY -e PRIVSEQ_EMBEDDER=hash \
    multi-turn-privacy-games:main python poc/poc.py --llm
```

`-e MY_API_KEY` passes the key from your shell without writing it in the command. For a server
without a key, use `-e PRIVSEQ_API_KEY_ENV=` instead. Inside a container, `localhost` is the
container itself, so give an address the container can reach. Without Docker, set the same
variables in your shell. A real embedder needs `pip install -e ".[llm]"`. The output looks like
that of Experiment 3. Mode B was tested only with the mock backend and a local fake endpoint. It
was not run with a real chat model for this release.

## Limitations

- The real-data tables (Tables 2 to 9 and 13) and figures (Figures 4 to 7 and 9 to 11) are not
  reproduced. They need several GPUs, 70B-class and licensed models, and the MedQA and CaseHOLD
  data. The repository ships no data, no model outputs and no results.
- The pipeline scripts are the ones used for the paper, with cleaned comments. They were not run
  again for this release, and no script writes the paper's tables or figures.
- Figure 3 depends on the solver. The Distortion-only LP has many optimal solutions with the same
  cost but different Bayes error, so the position of many Distortion-only points depends on the
  machine. The conclusion is the same on
  every machine.
- The two proofs of concept use tiny toy inputs. Their numbers are not the paper's numbers.

Why the badges still apply. The Reproduced badge is not requested. The two synthetic experiments
and the two proofs of concept are complete, documented, and each runs on a laptop with one command.
The proofs of concept run the same library code that the pipeline uses, including the sequential LP
of Algorithm 1 and the full-horizon LP.

## Notes on Reusability

**Your own data and model.** Run mode B with your own JSONL files, one object per line. The three
lines below are, in order: a session (`sample`, at least T private turns), a public pool entry
(`public_pool`, `kind` is `rewrite`, `generic`, `distant` or `filler`, the pool needs every kind and
at least M + T entries, and never private text), and a public reference question
(`reference_questions`, at least one per category).

```
{"session_id": "eval-neurology", "category": "neurology", "turns": ["first private question", "second", "third"]}
{"text": "How can I tell if a mole has changed?", "kind": "rewrite", "topic": "dermatology"}
{"category": "neurology", "text": "What are common signs of a stroke?"}
```

Every setting is explained in `poc/poc.yaml`. Each can be overridden with an environment variable
`PRIVSEQ_<KEY in upper case>`, for example `PRIVSEQ_SAMPLE=my_sessions.jsonl`.

**The full-horizon solver.** `from privseq.lp.full_horizon import solve_full_horizon` solves small
instances. Its table has K times the product of the per-turn candidate counts as entries, so it
grows fast with T.

**The pipeline.** It needs GPUs and the models named in `configs/`. Run it from the repository root
with `pip install -e ".[vllm,pipeline]"` and then `bash run_all.sh configs/medqa_k5.yaml`. Settings
for your machine go into `pipeline.env` in the repository root, as `export NAME=value` lines. All
are optional:

| Variable | Meaning | Default |
|---|---|---|
| `PRIVSEQ_DATA_DIR`, `PRIVSEQ_CACHE_DIR`, `PRIVSEQ_OUTPUT_DIR` | data, cache, output folders | config |
| `HF_HOME` | Hugging Face cache | Hugging Face default |
| `GPU_70B`, `TP_70B` | GPU ids and tensor parallel size for the 70B-class models | `0,1` and `2` |
| `GPU_GEN`, `GPU_ATK` | GPU id for the 7B models and for the text adversaries | `0` |
| `EMBED_DEVICE` | device of the sentence embedder | `cpu` |
| `BACKEND` | `vllm`, or `mock` for fake model outputs | `vllm` |
