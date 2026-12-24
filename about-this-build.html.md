# About this build

This documentation was built on **2026-12-24 02:01 UTC** from commit 6281cca on branch master, for **wealth 0.1.6** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.6) is behind the latest release on PyPI (0.1.7): `pip install wealth` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 6281ccaa2d7a5be059961a66aff4f445b4c0a84d |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/wealth     |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/wealth                                                             |
| Run          | 51487275633                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 6281ccaa2d7a5be059961a66aff4f445b4c0a84d (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                           |
|---------------|---------------------------|
| theme         | auto (Sphinx theme furo)  |
| accent        | #006b2f                   |
| api_generator | autosummary               |
| ignore        | tests/, scrap/, examples/ |
| agent_outputs | true                      |
| aggregates    | md                        |
| ai_artifacts  | true                      |

## Package on PyPI

Latest release: 0.1.7, newer than the documented version (0.1.6).

## Reproduce

```bash
git clone https://github.com/thorwhalen/wealth && cd wealth
git checkout 6281ccaa2d7a5be059961a66aff4f445b4c0a84d
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
