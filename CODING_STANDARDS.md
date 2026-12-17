# Coding standards

## For reviewers

- **Parametrized seam rationale.** A comment explaining why a parametrized test stubs, fakes or
  bypasses a seam must be true for every variant it covers. Judge whether the reason is accurate
  for each case, not whether it contains the expected keywords.

## Prose review

When reviewing a change to documentation or other prose, read each changed paragraph together with the paragraph after it: an insertion can leave the next paragraph's "it" or "this" pointing at the wrong thing. Keep a command next to the sentence that explains it; never insert unrelated text between them.
