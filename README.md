# orbit

Can KLHR ideas be mapped to Stan successfully?

orbit is an experimental Hamiltonian Monte Carlo sampler for Stan models,
compared against Stan's NUTS on posteriordb posteriors.

## Build

Needs CMake ≥ 3.14, a C++20 compiler, HDF5, and
[BridgeStan](https://github.com/roualdes/bridgestan) to compile models.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
```

Working notes, results and run instructions are in
[output/notes.md](output/notes.md).

## License

See [LICENSE](LICENSE).
