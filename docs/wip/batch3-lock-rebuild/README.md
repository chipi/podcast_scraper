# The batch-3 outcome rebuild driver

The scripts that ran rebuilds 2 to 4 of the batch-3 outcomes on a clone (run sheet
[`../batch3-lock-data-runsheet.md`](../batch3-lock-data-runsheet.md) §2), committed so the next
rebuild does not start from a session's scratch files. Every path, host and name comes from a
config file or the environment; nothing here holds a secret or a URL.

| File | What it does |
| --- | --- |
| `driver.py` | The chain 0068 to 0084, one migration at a time: pre step, gate, `gatecmp.py`, outcome, record line, commit, dry run, apply, verify, post step |
| `dburls.py` | Reads Infra's per-clone URL files at run time and refuses any that does not name exactly the clone |
| `rebuild_psql.py` | Read-only psql on the clone from a separate container (database's client rule, 2026-12-19) |
| `gatecmp.py` | A rebuild's gate report against the committed one |
| `config.example.json` | The config's keys; `driver.py`'s docstring says what each one is |

## Run

Copy `config.example.json` outside the repo and fill it in. Then dry-test first, up to the
comparison, with every file restored afterwards:

```bash
python3 driver.py --config CONFIG.json --image IMAGE --db CLONE --stop-after cmp --no-commit
python3 driver.py --config CONFIG.json --image IMAGE --db CLONE
python3 driver.py --config CONFIG.json --image IMAGE --db CLONE --from 0079
```

The driver refuses the live database's name and every name in `refused_dbs`. Each step prints one
INFO line at its start and one at its end; any failure prints STOP and exits 1.

## The run sheet's rulings it keeps

- Common's migrations (0074, 0076) and the Public ones whose runs need Common's stages (0080,
  0082-0084) run their gate through Common's checkout.
- Every container step mounts the frozen corpus read-only at `/app/output`, and 0079's gate reads
  it (database's 0079 ruling, 2026-12-20).
- 0079's report may differ from the committed one only in the corpus path its `apply_message`
  names (the frozen copy's for the live corpus's).

## Not covered

- It has not run in this form. Rebuild 4 ran the session copy, which had the paths written into
  the code; this copy reads them from the config instead and keeps the same steps. Before the
  next real rebuild, run it once with `--stop-after cmp --no-commit`.
- Building the images (Public, then Common on top of it) and the identity step after the chain
  (§3.12c) are not in it: rebuild 4 ran those by hand.
- `step0.py` and the reply snapshots are read from `snapshot_dir`; they are not in the repo.
