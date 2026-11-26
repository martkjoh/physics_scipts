# Working notes for Claude

Physics simulation scripts, mostly Julia, some Python. Each subdirectory is a
self-contained study with its own README.

## Prose: comments, docstrings, commit messages, and chat

Write what the code does. Do not write commentary about it.

- No editorialising, no rhetorical flourishes, no salesmanship. Not "billed
  twice for a bond that was never broken", not "the sharp one", not "this is
  not slightly off". State the fact and stop.
- No bold mini-headers inside a section (`**The two forms.**`). Use a plain
  sentence or a real subheading.
- Neutral and direct. Prefer "the two forms differ by a constant `J̃`" over
  "and the difference matters".
- Do not narrate the reasoning that led to a result, in code or in chat. Give
  the result.
- Keep corrections to one sentence. Do not recount what was wrong before.

## Where explanation goes

- **Docstrings and comments**: what is implemented. The move, the formula, the
  units, the arguments. One or two sentences of why only where the code would
  otherwise look like a mistake — e.g. a term deliberately omitted from a sum.
- **README**: derivations, comparisons with the literature, justification of a
  choice, measured evidence. Anything longer than a couple of sentences belongs
  here, and the code should point at it by section name.
- A file header carries the references and the model definition. It is not the
  place for background, phenomenology, or caveats about what the model does.

## Documentation must stand on its own

- Define every symbol before using it. If a ratio is written in terms of `x`,
  say what `x` is first.
- Do not hang an argument on someone else's equation numbers. State the
  equations in this repo's own notation, label them locally (A), (B), …, and
  argue in terms of those labels. Cite papers once, for provenance, in one
  place — ideally a closing subsection.
- Derive, do not assert. Show the step that makes a claim checkable.

## Claims and verification

This is physics code: a wrong claim in a comment is worse than no comment.

- Verify numerically before asserting, and prefer exact methods over sampling
  where the system is small enough — enumeration, transition matrices, direct
  linear solves. Report what was measured.
- Distinguish claims that are logically separate rather than inferring one
  from the other. Breaking detailed balance does not by itself imply a
  non-Boltzmann steady state; check both.
- Include a positive control, so that a passing test is evidence the machinery
  is right and not merely silent.
- Say plainly when something has not been checked, rather than implying it has.
- When a paper is involved, read what it actually says before characterising
  it. Ask for the PDF rather than inferring from an abstract.

## Julia style

Follow the surrounding file. Observed conventions:

- Prose in comments and docstrings wraps at ~78 columns.
- Code lines may run long — up to ~110 — when that keeps one logical unit on
  one line: a whole formula, a full signature, a ternary chain, a call with all
  its keyword arguments. Do not fold these to satisfy a column limit. Most
  lines are short anyway; the median is around 32.
- Docstrings open with an indented signature line, then a blank line, then the
  description. One-line `"""..."""` docstrings for trivial helpers.
- Unicode identifiers matching the physics are the norm: `σ φ μ β α ∇ Δ χ`,
  `J̃`, `K̃`. Use the paper's symbol rather than transliterating it.
- Short-circuit guards on one line: `s1 == s2 && continue`.
- `;` to group tightly related short statements: `L = 4; N = L^2; β = 1 / T`.
- Aligned assignment blocks for a run of related parameters, and trailing
  comments aligned into a column.
- Section dividers `# ------- name ---` padded to the full width in long files.
- Scripts end with `@isdefined(LOAD_ONLY_FLAG) || main()` so tests can load the
  functions without running the simulation.

## Repo conventions

- `data/` and `fig/` are regenerable and gitignored. Never hand-edit them.
- Long runs write per-run status files rather than a shared progress bar.
- Tests check against exactly known results — enumeration, Onsager, exact
  stationary distributions — not against previously recorded output.
