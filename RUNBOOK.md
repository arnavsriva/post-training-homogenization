# RUNBOOK: running the Colab share

This is for anyone who runs the Colab notebooks for this project, with no knowledge of the research
needed. You press **Run all**, watch for a few known messages, and send the author what the
notebook prints. Everything is resumable: a notebook that dies is simply started again.

The work is split between two platforms (DECISIONS D-072):

- **Modal** (the author starts it): Tulu, RL-Zero, the RL trajectory, the decoding sweep.
- **Colab Pro+** (these notebooks): Olmo core, Olmo deployed decoding, the Think chain, and
  anything Modal hands over. Colab starts once the Modal share has finished, or when the author
  says so.

## 1. One-time setup (about 15 minutes)

1. **Google Drive.** The author shares a Drive folder with you. In Drive, open *Shared with
   me*, right-click the folder, and choose **Organize > Add shortcut**, placing the shortcut in
   **My Drive**. Note the shortcut's name (e.g. `acl2027`). In Colab it will appear as
   `/content/drive/MyDrive/acl2027`.
2. **Hugging Face.** Make an account at huggingface.co, open
   <https://huggingface.co/meta-llama/Llama-3.1-8B> and request access (Meta usually approves
   in minutes to hours). Then create a **read** token at
   <https://huggingface.co/settings/tokens>.
3. **GitHub** (only if the repository is private). Create a fine-grained token with read-only
   access to the repository's contents.
4. **Colab Pro+.** You need it for the A100 GPU. Each session uses compute units: an A100
   (40 GB) uses about 5.4 an hour, an L4 about 1.7 (`configs/compute.yaml`).
5. **Colab secrets.** Open `notebooks/run_colab.ipynb` from GitHub in Colab
   (<https://colab.research.google.com/github/>, paste the repo URL). Click the **key icon** in
   the left bar and add:

   | Name | Value | Needed |
   |---|---|---|
   | `HF_TOKEN` | your Hugging Face token | always, on a GPU |
   | `GITHUB_TOKEN` | your GitHub token | only if the repo is private |
   | `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` | from the author, if they choose to share them | optional |

   Switch on **Notebook access** for each secret. The notebooks never print tokens.
   - Without the Modal secrets, everything still runs. The only difference is that the author
     copies results to and from Modal themselves.
6. **Your Drive path.** In the notebook's first code cell (**Parameters**), set
   `DRIVE_ROOT` to your shortcut, e.g. `"/content/drive/MyDrive/acl2027"`. Leave everything
   else alone.

## 2. Start a session

1. **Runtime > Change runtime type**: choose **A100 GPU** (or L4 if no A100 is offered).
   Never T4: the notebook refuses it.
2. **Runtime > Run all.**
3. When asked, allow Google Drive access, signing in with the account that holds the
   shortcut.
4. Wait. The notebook goes through these steps:
   1. GPU check;
   2. Drive mount;
   3. getting the code;
   4. installing packages (about 5 minutes);
   5. **preflight**: GPU type, that it can write to Drive, and that your Hugging Face token can
      read Llama 3.1. If preflight fails, it says what is wrong and nothing runs; fix that and
      Run all again;
   6. queue seed and status;
   7. **the jobs**, which run for hours. Each job is one model, with a line per shard written;
   8. copying the results to Modal, if the Modal secrets are set;
   9. a status report.
5. An **A100 session** takes the jobs that need an A100 first, then the biggest ones. An **L4
   session** takes the smallest. Two sessions (yours and the author's) can run at the same
   time without clashing: each job is *claimed* by one session.
6. **CPU runtime** (cheap): `notebooks/cpu_stage.ipynb`, on **Runtime type: CPU**, Run all. It
   grades the samples and computes the metrics. You can run it any time, even alongside a GPU
   session.

## 3. When a session disconnects

Colab disconnects without warning (idle timeout, 24 h limit, units used up). This is
expected.

- **Just Run all again** in a new session. Nothing is lost except the shard in progress (a few
  minutes of work).
- **The previous session's job** is still claimed by it for up to **20 minutes**. Its claim
  goes stale once its heartbeat stops. The new session takes other jobs meanwhile, or waits
  and then resumes that job from its last shard.
- **If you are sure the old session is dead** and want its job back at once:
  `!python -m homog.jobs unlock JOB_ID` (the job id is shown in the status as "claimed
  by ...").
- **Never** delete files in the Drive folder, edit the YAML files in `queue/`, or run two
  copies of the notebook in the same Colab session.

## 4. Reading `status.py`

The last cell prints `scripts/status.py`. Its parts:

- **Jobs per platform**: `colab` and `modal` rows, with counts of done, pending, claimed and
  failed.
  - **pending-copy** jobs copy results that already exist elsewhere (for example, the decoding
    sweep's T 1.0 cells come from Olmo core). "waiting on Colab (core/generate/...)" is
    normal: they fill in once that Colab job is done. They are not failures.
- **Colab Pro+ (units)**: the units used so far, the projection for the Colab jobs left (low
  to high), the GPU hours, the pace per day and the projected finish date. Send this to the
  author once a day.
- **Modal ($)**: dollars spent, dollars still committed, the projection, and the cap ($100).
- **Warnings**: lines starting with `!!!` are for the author. Send them on, especially:
  - `!!! ... past budget_units`: Colab units are running out;
  - `!!! Modal share unfinished 36 h after its launch`: the author decides whether Colab
    takes over;
  - `!!! lineage ... STOPPED by a sanity check`: see the next section.

## 5. If a sanity check fails

After each model is graded, a sanity check compares its scores with the published ones. If
they are far off (usually a prompt-format problem), it **stops that model family**. Later
jobs of that family wait, and everything else keeps going. You will see
`!!! lineage <name> STOPPED by a sanity check`.

Send the author:

1. the full output of the status cell (copy and paste);
2. the check's report: the file `DRIVE_ROOT/generations/checks/<run>/<model>.json` (attach
   it, or paste its contents);
3. the file `DRIVE_ROOT/generations/queue/stops.yaml`;
4. the end of the check's log, in `DRIVE_ROOT/generations/queue/logs/` (the newest file whose
   name contains `check`).

Do not unstop the lineage yourself. The author fixes the cause first, then runs
`python -m homog.jobs unstop <lineage>`.

For a job that fails for another reason (it shows under "failed" in the status), send the
author the status output and its entry in `queue/jobs_failed.yaml`. That entry holds the
error and the end of the log.

## 6. Where the results live (three copies, D-076)

| Copy | Where | Who writes it |
|---|---|---|
| **Modal Volume** `homog-outputs` | Modal, workspace of the author; the same folder layout as Drive at the Volume's root; the Modal ledger in `modal/`; the test jobs in `modal_test/`, `modal_test_2/` and `modal_test_3/` | Modal jobs, and `sync_results.py --drive-to-modal` for Colab's shards. **Nothing ever deletes or overwrites a file there**; only the author deletes it, by hand. |
| **Google Drive** | `/content/drive/MyDrive/acl2027/generations` on Colab (`DRIVE_ROOT/generations` for you); on the author's laptop, if Drive for desktop is installed: `~/Library/CloudStorage/GoogleDrive-<account>/My Drive/acl2027/generations` | Colab sessions, and `sync_results.py --modal-to-drive` for Modal's shards |
| **The author's laptop** | `./results/<run>/` in the repo, and backups in `./backups/<run>_<date>.zip` with a `.sha256` file | `pull_results.py`, `snapshot.py` |

Runs: `core` (main), `rl_trajectory`, `decoding_sweep`, `think`. Each output root holds
`<run>/`, `verdicts/<run>/`, `metrics/<run>/`, `checks/<run>/` and `reruns/<run>/`, plus
`usage.jsonl` and `queue/`.
- Raw outputs never go into Git (`.gitignore` excludes `results/`, `backups/` and Drive
  paths).
- The model cache Volume `homog-models` is separate and may be cleared after the runs.

**Commands** (from the repo root; the notebooks run the first two for you when the Modal
secrets are set):

```bash
python scripts/sync_results.py --modal-to-drive --drive-root "/content/drive/MyDrive/acl2027/generations"
```

```bash
python scripts/sync_results.py --drive-to-modal --drive-root "/content/drive/MyDrive/acl2027/generations"
```

```bash
python scripts/pull_results.py --run core --from drive --drive-root "$HOME/Library/CloudStorage/GoogleDrive-*/My Drive/acl2027/generations"
```

```bash
python scripts/pull_results.py --run core --from modal
```

```bash
python scripts/check_copies.py --run core --modal --drive "$HOME/Library/CloudStorage/GoogleDrive-*/My Drive/acl2027/generations"
```

```bash
python scripts/snapshot.py --run core
```

- `--modal-to-drive` copies Modal's shards to Drive and then updates the Drive queue: finished
  Modal jobs are marked done, handed-over jobs join the Colab queue, and pending copies are
  filled.
- `--drive-to-modal` copies Colab's shards up. It never overwrites; changed files go up under a
  new versioned name.
- All of these are resumable, skip what is already there, and check every file against its
  manifest's checksum.
- Accessing Modal needs the `modal` CLI from its own environment:
  `python -m venv .modal-cli && .modal-cli/bin/pip install -r requirements-modal.txt`, then
  `export HOMOG_MODAL_BIN=$PWD/.modal-cli/bin/modal`.

**After each platform finishes** (the Modal share, then the Colab share), the author runs, for
every run:

1. `sync_results.py` in both directions;
2. `pull_results.py --run <run>`;
3. `check_copies.py --run <run>`, which must report no differences;
4. `snapshot.py --run <run>`.

## 7. For the author: the Modal share

```bash
modal run modal_app.py::check
```

```bash
modal deploy modal_app.py
```

```bash
modal run modal_app.py::plan
```

```bash
modal run modal_app.py::launch
```

```bash
modal app stop homog
```

- `check` prints the job image's pins and whether the secret `huggingface-secret` holds a
  valid `HF_TOKEN` with Llama 3.1 access (`llama_ok`). `launch` refuses to start without it.
  To replace the token, edit the secret in the Modal dashboard (Secrets), with a token whose
  account has Llama 3.1 access and, for a fine-grained token, read access to gated repos.
- `plan` prints what would be admitted under the $100 cap and spends nothing. `launch` starts
  the admitted jobs, one H100 container per checkpoint; each finished job admits the next.
- Jobs that do not fit, fail twice, or run past their allowance are handed to the Colab queue
  at the next `--modal-to-drive`.
- To hand every unfinished Modal job to Colab (the 36-hour fallback): `modal app stop homog`,
  then `python -m homog.jobs move --all-modal --reason "fallback"`.
