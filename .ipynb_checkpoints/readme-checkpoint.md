# metal-heat2d
GPU-accelerated **2D heat diffusion** on Apple Silicon using **Metal**, with a CPU baseline, timing, and L2-error check. Zero external deps, clean CMake, portfolio-ready.

## Why this project?
- Real HPC pattern (**5-point stencil**, explicit Euler), not a toy vec-add.
- **Correctness**: compares GPU result to CPU and reports **L2 error**.
- **Performance**: prints CPU vs GPU timings + **speedup**.
- Native **Metal** → works on any M-series Mac; free, local, reproducible.

## Results (example on M2)
```

CPU: 22626.9 ms, GPU(Metal): 146.9 ms, speedup: 154.03x, L2 error: 1.907e-08

```

## Project structure
```

metal-heat2d/
CMakeLists.txt          # Builds Metal library + ObjC++ host
src/
heat2d.metal          # GPU kernel (5-point Laplacian)
main.mm               # Host: buffers, dispatch, CPU baseline, metrics
README.md
.gitignore

````

## Build
> Requirements: macOS with Xcode CLT, Metal 3 support, CMake ≥ 3.20  
> Check: `xcrun -sdk macosx metal -v`, `cmake --version`

```bash
cmake -S . -B build
cmake --build build -j
````

## Run

```bash
./build/metal-heat2d
```

**Output fields**

* **CPU** / **GPU(Metal)**: wall-clock in ms
* **speedup**: CPU/GPU
* **L2 error**: norm between GPU and CPU reference (≈1e-6–1e-8 is expected)

## Method

* PDE: ( u_t = \alpha \nabla^2 u ) on a 2D grid with clamped boundaries.
* Scheme: explicit Euler, **5-point Laplacian**.
* Stability: ( \Delta t = 0.2 \cdot \Delta x^2 ) (safe CFL for demo).
* Initial condition: Gaussian hot spot centered in the domain.

## Metal kernel (overview)

* Each thread updates one cell: reads up, down, left, right, center.
* Buffer bindings:

  * `buffer(0)`: input field `u0`
  * `buffer(1)`: output field `u1`
  * `buffer(2..6)`: scalars `(nx, ny, alpha, dt, dx)`
* Grid rounded up to threadgroup multiples; host swaps `u0`/`u1` each step.

## Tuning tips

* Try other threadgroup shapes: current defaults to `(threadExecutionWidth, 8, 1)`.
* Increase grid size or steps for clearer timing separation.
* Replace clamped boundaries with Dirichlet/Neumann if needed.

## Troubleshooting

* **Binary can’t find `heat2d.metallib`**: ensure you run the built binary from `build/`; CMake copies the `.metallib` next to it post-build.
* **Build errors about `setBytes:&(T){...}`**: you must store scalars in locals and pass their addresses (already fixed in this repo).
* **Metal not supported**: `system_profiler SPDisplaysDataType | grep -i Metal` must say `Metal 3`.

## License

MIT 

## Acknowledgements

Apple Metal docs, and standard explicit-stencil numerics. The implementation is intentionally minimal so you can extend it.



