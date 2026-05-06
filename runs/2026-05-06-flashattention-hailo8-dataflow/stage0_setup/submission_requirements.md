# Submission Requirements Notes

Status: partial, based on official venue pages identified on 2026-05-06.

## Primary target

- Venue: DATE 2027
- Track: Main Conference
- Official CFP URL: https://www.date-conference.com/date-2027-call-papers
- Official author guideline URL: https://www.date-conference.com/author-guidelines

## Current gating notes

- Exact page limit still needs to be confirmed from the official author guide before Stage 4.
- Anonymization and artifact expectations must be confirmed from the official author instructions before paper drafting.
- If the official DATE author kit is unavailable during setup, use the IEEE conference LaTeX template only as a logged fallback.

## Backup targets

- CGO 2027: use if the novelty shifts toward compiler transformations and scheduling.
- ASAP: use as a CCF-C fallback if the work is implementation-heavy and less broadly generalizable.

## Packaging implications for this project

- The paper will need a strong architecture figure showing how online softmax state and blockwise aggregation move across Hailo-8-compatible execution stages.
- The evaluation section must separate algorithmic reformulation benefits from backend-specific codegen or deployment optimizations.
- If real-board measurements are limited, the paper must explicitly state which claims come from the board and which come from offline modeling or emulation.
