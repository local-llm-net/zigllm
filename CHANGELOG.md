# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

No version has been tagged yet. The layer-by-layer build history (foundation,
linear algebra, neural primitives, transformer components, model architectures,
inference engine) is described in the
[milestone changelog](documentation/docs/references/changelog.md) in the docs.

## [Unreleased]

### Added

- A six-lesson course, "build an LLM in Zig", with exercises checked by
  `zig build course-solutions` and reference solutions.
- `zig build examples` and `zig build course-solutions` build steps.
- CI that builds and tests on Linux and macOS (Apple Silicon) and checks
  `zig fmt`.
- Contributor docs: verified dev setup, code map, first issues, and `AGENTS.md`.

### Changed

- The code builds and its test suite passes on Zig 0.15.2, which is now the
  pinned minimum version (`build.zig.zon`, CI and README).
- The project moved to the local-llm-net organisation; URLs, docs links and
  mkdocs metadata were updated.

[Unreleased]: https://github.com/local-llm-net/zigllm/commits/main
