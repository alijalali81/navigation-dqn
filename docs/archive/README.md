# Archived original Udacity artifacts

This folder preserves files from the original Udacity Deep Reinforcement
Learning Nanodegree Project 1 repository. They are kept for provenance and are
not used by the modern `navrl` package.

- `../ORIGINAL_UDACITY_README.md` — the original repository README with the
  Udacity project instructions.
- `../../Navigation.ipynb` — archived original training notebook. It trained a
  DQN-style agent against the Unity `Banana.x86_64` environment using the
  legacy `unityagents` package (CUDA-only code, 2,000 episodes, best rolling
  average ≈ 10.4, below the target score of 13).
- `../../Report.html` — archived HTML export of the original notebook run,
  including logs and the reward curve.
- `legacy_save/model.pt.py` and `legacy_save/reward.png` — files uploaded to
  the original `save/` folder. Inspection shows both are actually HTML pages
  saved from the browser/Jupyter file viewer rather than a valid PyTorch
  checkpoint or PNG, so they are preserved here as-is and are not loadable.

The modern implementation lives in `navrl/`, with its own tests, scripts and
benchmark artifacts.
