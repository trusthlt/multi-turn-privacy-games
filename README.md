# Private in Isolation, Revealing in Sequence: Privacy Games for Multi-Turn LLM Prompts

Code for the paper by Ahmad Mohammadi and Ivan Habernal, PoPETs 2027, issue 2.

## What is here

- `synthetic/` and `run_synthetic.sh`: the synthetic experiments that rebuild Figures 3 and 8.
- `poc/poc.py`: a proof of concept of the sequential LP (Algorithm 1).
- `poc/full_horizon.py`: a proof of concept of the full-horizon LP (Section 4.2).
- `privseq/`: the library.
- `scripts/`, `configs/` and `run_all.sh`: the pipeline as run for the paper, for reference.

It is code only. It has no data and no results.

## Install

```bash
git clone https://github.com/trusthlt/multi-turn-privacy-games.git
cd multi-turn-privacy-games
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Python 3.12 was used. A `Dockerfile` is included as well.

## Run

```bash
python poc/poc.py            # sequential LP on a toy example, a few seconds
python poc/full_horizon.py   # full-horizon LP against the sequential LP, under a second
bash run_synthetic.sh        # Figures 3 and 8 into ./figures, about 14 minutes
```

None of these needs a dataset, a model or a GPU. `FIG8_ROLLOUTS=15000 bash run_synthetic.sh` is a
quick mode of about 3 minutes.

[ARTIFACT-APPENDIX.md](ARTIFACT-APPENDIX.md) has the details: requirements, expected outputs, how
to use your own data and model, and what is not reproduced.

## License

MIT, see `LICENSE`.
