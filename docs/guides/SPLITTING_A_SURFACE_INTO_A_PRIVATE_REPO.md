# Move a surface into a private repository

This guide is for the person who moves a whole surface (infrastructure, operations, a corpus, a research
area) out of this repository into a private one. It gives the rule that decides what moves, the order of
work, the sweeps that find what to move, the changes the repository needs so the private copy can sit inside
it, and the checks that catch what a move breaks silently. At the end the surface lives in the private
repository, this repository still builds and passes its gates, and nothing public points at the private side.

In the commands below, `private-surface/` stands for the folder you mount the private repository in, and
`<private-repo>` for its name.

## Before you start

Write one sentence that says what moves and what stays. Every later argument resolves to it. The shape is
"tradecraft moves, runtime stays": the material that is the surface's own work (datasets, reports, tuned
constants, harness, secrets, topology, live state) moves, and the application code that consumes it stays.

Two corollaries:

- **Both axes of a discipline move together.** If a discipline has a quality axis and a performance axis,
  splitting them leaves half the discipline behind. Move the data, profiles and capture harness of both.
- **A generator can stay while its output moves.** A script that produces the fixtures this repository's
  tests consume stays here. Ask "who authors this?", not "who reads it?"

## Order of work: two stages, never one

1. **Stage 1: copy everything in. Change nothing on the public side.**
2. **Stage 2: delete from this repository and fix every calling site.**

Copying in does not authorise deleting here. Keeping the stages apart means stage 1 can be wrong without
breaking anything, and stage 2 can be reviewed as a pure deletion. It also gives you a window where both
copies exist, which is when you prove equivalence.

While stage 2 is open, `main` keeps moving. Before each rebase, diff what `main` touched against what you
delete:

- A delete/modify conflict is shown by git. It is safe.
- A file added on one side to a directory the other side deletes is shown by git as nothing. It is silently
  lost.
- A bug fix landed in a file you delete is also lost by a clean-looking resolution.

Port first, then rebase.

## Find what to move

Do not grep for one word. A word fails in both directions: it misses documents whose directory moved but
whose text never uses the word, and it matches documents that mention the word and correctly stay.

| Sweep | Basis | What it misses or gets wrong |
| --- | --- | --- |
| 1 | the surface's name | documents under the moved directory that never use the name |
| 2 | the directory's other names | documents built on the moved material but written in other words |
| 3 | do the paths this document cites still exist after the move? | nothing of that class |

Start with sweep 3. Extract every path literal in the repository and test each against the tree as it is
after deletion. This narrows hundreds of candidates to a few dozen.

Then read every candidate. The shortlist is a filter, not a verdict. These kinds of document match every
name-based signal and correctly stay, and only opening them tells you:

- application runtime that happens to carry the surface's name;
- a runtime architecture document that mentions the name many times;
- a document whose own header calls it the driver for a generator that stays;
- scorers that grade a product surface.

A grep for a word is not a test of subject, and neither is a path heuristic.

Audit false positives too. A path can be package-relative and resolve at runtime (for example a data file
under the package directory), and a version template placeholder is not a path. Verify before you "fix"
working code.

## Mount the private repository inside this one

Cloning the private repository into a folder of this one lets one person or agent see both. It needs four
changes before the first clone.

### 1. Ignore the folder in both forms, before the clone exists

```gitignore
/private-surface/
/private-surface
```

The first form matches a directory (a plain clone). The second matches a symlink (a sibling clone linked
in). With only the first, `git status` shows the symlink as untracked, which is the leak the entry exists
to prevent.

The entry must exist before the clone does. Git does not add a nested repository's contents, but it writes
a gitlink that records the private repository's existence and commit in public history. If the nested copy
ever loses its `.git` (a file copy, an rsync, a Docker build context), `git add -A` can add every file in
it.

### 2. Exclude the folder from every tool that walks the tree

| Tool | Exclusion |
| --- | --- |
| black | add `\| private-surface` to the `exclude` regex in `pyproject.toml` |
| isort | add `"private-surface/**"` to `skip_glob` |
| mypy | add `"^private-surface/.*"` to its exclude list |
| markdownlint | `--ignore "private-surface/**" --ignore private-surface` |
| mkdocs | nothing, because the folder is not in `docs_dir`; verify it |

Run each gate once with the folder present and confirm it ignores it.

### 3. Write a setup guide

Someone will be told "check out the other repository too" and needs to know where and why. Write one page
and link it from the guides index. Name the private repository in that page only if your naming rules for
public pages allow it.

### 4. Leave no pointer back from this repository

If the private side lives on a private network, nothing public may point at it: not a URL, not a hostname,
not a comment. Put the rule in the mkdocs nav as a comment so the next contributor does not add the link
back. Sweep for existing links to the private side before you delete.

## Keep citations resolvable

When code cites evidence that now lives elsewhere, the citation rots and nothing notices. Allow three forms
and reject anything else:

```text
<private-repo>:path/to/doc.md   a document in the private repository
docs/path/to/doc.md             a public document: MUST resolve locally
#1234                           an issue
```

The middle form is what catches the regression: a citation left as a bare local path fails as soon as the
file is gone.

- **Do not cite the mount path.** A path such as `private-surface/...` reads like a local directory that is
  present in only some working trees. The check then rarely runs and the citation misleads. Name the
  repository instead.
- **Put the resolving check in the repository that has both halves.** This repository has the citation but
  not the evidence. A developer's checkout has the evidence only if they mounted it. The private repository
  has the documents on disk and the public code through its pinned dependency, so the check runs
  unconditionally there and cannot run here.
- **Publish the claim and withhold the data.** Give every option a headline metric and a measurement date
  next to its citation: the number, its date, the corpus size and what it superseded. A reader sees the
  claim is specific and dated without being handed the raw material. Nothing verifies the published claim
  against the withheld evidence, so decide who does.

## Catch silent failures

The recurring shape is a surface with no assertion over it. After a move, every one of these keeps the
suite green:

| Pattern | What it does |
| --- | --- |
| `pytest.skip` when a file is missing | the test goes vacuous the moment the file moves |
| `if script.exists():` around a feature | a CLI flag silently becomes a no-op |
| an empty leftover directory | `import pkg.sub` still succeeds, because Python treats the directory as a namespace package, so a missed caller passes locally and fails in CI |
| `cmd && lint \|\| echo "not installed"` | swallows the linter's own exit code: findings print, then "skipped", exit 0 |
| a `;`-chained make recipe | prints a success line after every step failed |

The rules that follow:

- Never skip on a missing committed fixture. Absence is a failure.
- Delete empty directories after you move their contents.
- Guard, then run. Never write `a && b || echo`.
- When a check passes, ask what would make it fail. If nothing would, it is not a check.

## Check before you delete

- **Find who writes, not only who reads.** A generator that writes its output into a directory you delete is
  a live break, not a stale comment. Grep for the path as a write target.
- **Prove byte-equality for anything generated.** When a generated artifact moves, regenerate it at the new
  location and hash it against the old. Equal hashes show the move changed location only.
- **Check whether the tooling you plan to build already exists.** Read the existing make targets and CI
  lanes first. A gate you were about to add may already run.

## Prove each new assertion by breaking it

Mutation-test every assertion you add. Several are vacuous until broken: a citation check can pass on
references it never resolved, a rationale check can miss citations written without a file suffix, and an
assertion can look green because the `sed` meant to break it silently failed.

Change the thing the test is about, watch the test go red, then restore. If you cannot make it fail, you
have not written a test. A one-off script that breaks each surface in turn and reports caught or missed is
worth the ten minutes.

## Plan for CI mechanics

- **Pushing cancels runs.** With `cancel-in-progress: true` a new push kills the in-flight run. With
  `false` the run queues, and GitHub keeps only one pending run per concurrency group, so a third push
  cancels the second. Batch your commits, then push once.
- **Heavy lanes may not run on pull requests.** A lane gated on the event name or the branch does not run
  on a pull request. A green pull request is not a green branch: check which lanes ran before you believe
  it.
- **Nightly suites hide stale expectations.** A spec that runs only nightly can sit red after a rename,
  because no pull request exercises it. Run it by hand after a move.

## Checklist

Stage 1

- [ ] Write the "what moves, what stays" sentence for your surface.
- [ ] Sweep by paths, not names, and read every candidate.
- [ ] Copy in, with nothing changed on the public side.
- [ ] Bring the tests and gates, not only the content: they are what make it run.
- [ ] Run the private gate green (`make ci` or its equivalent).

Stage 2

- [ ] Add the `.gitignore` entry in both forms before any clone.
- [ ] Add the tool exclusions: black, isort, mypy, markdownlint, the docs build.
- [ ] Write the setup guide and link it.
- [ ] Port anything `main` added to a directory you delete.
- [ ] Delete the surface and fix every calling site, writers included.
- [ ] Remove emptied directories (the namespace-package trap).
- [ ] Convert citations to the three-form rule.
- [ ] Add the resolving check in the repository that has both halves.
- [ ] Mutation-test every new assertion.
- [ ] Run the full gate chain, then push once.
