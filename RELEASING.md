# Releasing imcombiners

Follow the shared guide: [https://github.com/ysBach/reducers/blob/main/RELEASING.md](https://github.com/ysBach/reducers/blob/main/RELEASING.md).

- There is no `scripts/check_release.py`. Skip the local check steps. The
  `verify` job in `release.yml` checks versions and the tag.
- `Cargo.toml` has a temporary `[patch.crates-io]` path entry for reducers.
  Remove it, and restore the registry entry in `Cargo.lock`, before a release.
- Wheels use the CPython 3.10+ stable ABI. Performance and IRAF tests stay opt-in.
