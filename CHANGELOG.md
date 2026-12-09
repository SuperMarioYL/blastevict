# Changelog

All notable changes to blastevict are documented here. This project follows
[Semantic Versioning](https://semver.org/).

## [v0.4.0] - 2026-12-10

### Fixed

- Live replay now declares the tools the session actually used on every
  Anthropic request. Without a `tools` declaration the messages API cannot
  return `tool_use` blocks, so every sample was an empty action set and every
  candidate received a confident verdict from a comparison the backend could
  never measure.
- A replay verdict is no longer definitive without at least two samples, and an
  empty-vs-empty action comparison no longer reads as `safe-to-evict`; both are
  reported `uncertain` with the reason in `determinism_note`.
- A file with no parseable session events now exits 2 ("No parseable session
  events") instead of reporting a successful zero-output analysis at exit 0.
  A valid session that simply used no tools keeps its exit-0 result.
- `AnthropicBackend` refuses to start when the installed anthropic SDK does not
  declare `messages.create(temperature=...)`, instead of sending a kwarg the SDK
  rejects and silently degrading every verdict. Install `anthropic>=0.40.0,<1.0`
  for temp=0 replay.

### Added

- This changelog, with a lockstep test that pins its head entry to
  `blastevict.__version__`.

## [v0.3.0] - 2026-11-03

### Fixed

- Replay works again on the declared `anthropic<1.0` SDK line: the dependency is
  bounded to the SDK that still exposes `messages.create(temperature=...)`, and
  a signature test guards the request kwargs.
- An unreadable or binary session exits 2 with a clean message instead of a
  Python traceback.
- The report's determinism note names the real reason replay was skipped
  (`--no-replay`, a missing key, or an unusable backend) instead of always
  blaming a missing key.
- Both READMEs document the shipped `--model` flag, and
  `docs/demo-results.json` is regenerated from the real `--json` payload.

### Changed

- Every user-visible version surface is covered by a lockstep test.

## [v0.2.0] - 2026-09-23

### Fixed

- Compaction-aware footprints on real transcripts, and a CJK-aware token
  estimate so CJK-heavy output is not undercounted ~4x.
- Ablation drops orphan `tool_use` / `tool_result` pairs and merges same-role
  neighbours, so hostile transcripts no longer 400 the replay.
- Per-candidate replay failures are isolated: one failing candidate becomes
  `uncertain` with the failure reason instead of aborting the report.

## [v0.1.0] - 2026-09-08

### Added

- Initial release: ingest a Claude Code session JSONL, build blast-radius
  footprints for persisted tool outputs, run one replay ablation, and print a
  ranked eviction report.

[v0.4.0]: https://github.com/SuperMarioYL/blastevict/compare/v0.3.0...v0.4.0
[v0.3.0]: https://github.com/SuperMarioYL/blastevict/compare/v0.2.0...v0.3.0
[v0.2.0]: https://github.com/SuperMarioYL/blastevict/compare/v0.1.0...v0.2.0
[v0.1.0]: https://github.com/SuperMarioYL/blastevict/releases/tag/v0.1.0
