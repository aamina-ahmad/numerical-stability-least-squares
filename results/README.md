# Generated Results

Running:

```bash
python run_experiments.py
```

writes the experiment figures to this directory.

The default run reproduces the original 1,000-trial design. For a faster
sanity check:

```bash
python run_experiments.py --trials 100
```

Generated PNG files are ignored by Git by default so the repository stays
lightweight. Remove `results/*.png` from `.gitignore` if you want to commit
selected figures.
