# Netflix Prize: a small, readable GenZ demo

GenZ learns **which yes/no questions to ask about movies**. The questions become
features that predict a movie's 32-dimensional rating-derived embedding.
The LLM sees **titles and release years**, never rating vectors or residual
coordinates.

## Run

From this directory, using Python 3.10 or later:

```shell
python -m pip install -r requirements.txt
python -m jupyterlab netflix_demo.ipynb
```

The notebook defaults to **no downloads and no paid API calls**. It first shows a
saved real Netflix run: learned feature descriptions, all 512 movie assignments,
and training/test learning curves.

To perform new discovery, set `OPENAI_API_KEY` in your environment (or use the
notebook's hidden `getpass` prompt), choose models, and enable `RUN_LIVE`.
Defaults: `gpt-5` for naming and `gpt-4o` for classification. Model availability
depends on your account. Use JSON-capable Chat Completions models supporting
`max_completion_tokens`. Credentials are never stored in notebooks or caches.

Command-line equivalent:

```shell
python learn.py --cycles 1 --run runs/netflix --allow-paid-api
```

One cycle attempts five additions, then removes two features. With 512 movies
and batches of 64, five novel proposals require up to 45 successful API requests
(five naming requests plus forty classification requests). Token use and cost
depend on model/response length; these are not cost caps. Start with one cycle,
inspect the output, then increase `--cycles`, e.g. to 20. Duplicate requests and
completed steps are reused. There are no automatic model changes or silent
fallbacks on API errors.

## Data: two starting points

**Quick start: `sample/netflix_512.npz`**

The original experiment's 512 most-rated movies, their first 32 SVD coordinates,
movie IDs, titles/years, and original 410/102 train/test indices. It contains no
individual user rating rows. `saved_run.json` and `saved_assignments.npz` are a
separate historical two-cycle, ten-proposal run, not preloaded API responses or a
checkpoint for the new implementation.

**From ratings: `netflix_data.npz`**

The full processed Netflix Prize matrix is a ~207 MB release download, not a
large file in Git. `ratings_manifest.json` pins its URL, byte count, and SHA-256.
The notebook downloads it only when requested, verifies it, and reuses it.
It has 480,189 anonymous user rows, 17,770 movie columns, and 100,480,507 observed
ratings. Columns correspond to movie ID minus one. Values are 1..5; sparse
zeros mean unobserved ratings, not zero-star ratings. No original user-ID map or
dates are distributed with this matrix.

You can also use an existing local copy:

```shell
python data.py --ratings downloads/netflix_data.npz --titles sample/movie_titles.csv --output prepared/netflix_512.npz
```

This fits an **uncentered sparse truncated SVD** on the complete ratings matrix,
sorts singular components descending, and uses `Vt.T` (not `Vt.T * S`) as movie
targets. Only the requested right singular vectors are retained: no dense
users-by-movies matrix or saved user factors are needed. The original analysis
computed 256 components then used the first 32; the demo requests 32 directly.
The resulting subspace should agree up to numerical differences/sign conventions.
The demo normalizes component signs and makes its own seeded 80/20 movie split.
Thus a recomputed dataset is not the exact original `.mat` checkpoint.

The full sparse input plus SVD workspace requires substantial RAM (allow several
GB) and time. The prepared dataset and its settings/checksum manifest are saved,
so reopening the notebook does not refactorize the matrix.

**Evaluation boundary:** SVD is a fixed target representation built from the
full ratings, including the eventual held-out movies. The *supervised GenZ fit*
holds out movies. This reproduces the paper's embedding-prediction setup; it is
not a strictly inductive matrix-completion evaluation. Held-out targets are
used only for reporting, never to name, accept, or prune features.

Netflix Prize is a third-party dataset, not authored or relicensed by this
repository. Follow its original terms and attribution requirements. Even
pseudonymous rating patterns may carry privacy risks: do not attempt to identify
users or upload rating histories to an LLM. Only movie titles and years are sent.

## The complete practical loop

The code is split into three small modules:

1. **`data.py`**: download/load, sparse SVD, movie selection, and split validation.
2. **`learn.py`**: the feature-discovery loop, regression, pruning, and plots.
3. **`cache.py`**: exact-request hashing, validation, file locks, and atomic saves.

For each feature addition:

```text
start with current semantic feature columns and a random new binary column
repeat:
    fit the numerical predictor on training movies
    compare each movie's prediction error with the new bit set to 0 and to 1
    update its soft membership; threshold it for the next refit
select contrasting training exemplars
ask the LLM for a description that distinguishes the groups
ask the LLM whether every movie has that property
append the resulting semantic labels and refit
```

The numerical step uses a Gaussian likelihood with per-coordinate residual
variances and a sigmoid update. Existing semantic labels stay fixed while a new
bit is optimized. By default, exemplars come from the highest-error existing
feature-pattern group that contains both sides of the split. Set
`Settings(targeted=False)` for global contrasting groups, as in the supplied
historical stability run.

Rare/almost-universal features are rejected based only on training frequency
(default strictly between 2% and 98%). Repeated descriptions or identical
training assignments are not added twice. A rejected attempt is recorded and
advances the schedule; it does not trigger an unbounded sequence of paid retries.
If no existing group can be split, the attempt is explicitly recorded as skipped.

After five attempts, greedy backward elimination removes the feature whose
removal gives the best **training cosine** after refitting. This is the practical
Netflix criterion; the reported MAE is descriptive, not the optimized objective.
The intercept is never removed, and the last semantic feature is retained.

This is a transparent **linear practical GenZ implementation**, not a claim of
bit-for-bit reproduction of every MATLAB experiment or the full general
variational model with jointly updated latent labels and FM error rates. It
includes all operational stages: numerical splitting, naming, classification,
refitting, and contraction. It does not promise to reproduce the paper's 0.59
test cosine with changed models/prompts. Test metrics are reported after every
action; the demo does not automatically select a best-test checkpoint.

## Resume and avoid redundant API calls

- `runs/llm_cache/<hash>.json`: validated response for the exact prompt, model,
  backend, and completion limit. Naming and every classification batch are
  committed separately, so an interrupted classification reuses earlier batches.
- `runs/netflix/state.json`: authoritative action cursor, all discovered
  descriptions and assignments (including pruned/rejected features), active
  feature indices, numerical memberships, exemplar IDs, and metrics.
- `runs/netflix/features.json`: active descriptions in output-column order.
- `runs/netflix/model.npz`: active 0/1 assignment matrix (no intercept column),
  fitted weights (intercept first), predictions, movie IDs, train/test indices.

Restart with the same command to resume. Increase `cycles` to continue. Changed
data, models, or algorithm settings require a new run directory, preventing
accidental cache/checkpoint mixing. Multiple runs can share the request cache.
Locks prevent concurrent writers; state and cache entries use atomic replacement.
Prediction/model exports are regenerated from the authoritative state on resume.

**Limits:** No client can guarantee exactly-once billing if a process dies after
the provider accepted a request but before its response is durably saved. SDK
automatic retries are disabled. A network error stops the run; inspect it before
retrying. Invalid/refused/truncated responses raise errors rather than silently
assigning missing items to zero.

`--offline` prohibits network calls. It reuses completed states and cached
requests; a missing request raises an explicit error. The historical sample is
for viewing results, not a substitute for a live model or a compatible cache.

## Checks

```shell
python -m pytest -q
```

Tests use a clearly synthetic transport, not paid LLM calls. They cover sparse
SVD/movie indexing, cache validation, interruption/resume, feature contraction,
and invariance of discovery to held-out targets.
