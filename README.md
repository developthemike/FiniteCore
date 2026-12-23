# FiniteCore

Transient heat conduction in **2D and 3D** with the **finite element method**,
time-stepped on the GPU with **Vulkan compute** and animated live with **Vulkan
graphics** – and **static linear elasticity** in 3D: the deflection and stresses
of beams and other solids, with quadratic elements and an algebraic multigrid
solver – and **antennas**: the time-harmonic electromagnetic field of a
rotationally symmetric wire antenna or a Yagi, its impedance, pattern and field
strength. Written in C++20.

```
rho c dT/dt = div(k grad T) + Q     linear (P1) triangles in 2D, tetrahedra in 3D, theta-scheme in time
-div sigma(u) = rho g               quadratic (P2) tetrahedra, sigma = lambda tr(eps) I + 2 mu eps
curl curl E - k^2 E = -j w mu J     axisymmetric: one complex field H_phi(rho, z), quadratic triangles
E_applied = j w A(I) + grad V(I)    Yagi: the currents I on its elements, quadratic line elements
```

Everything is configured from a small INI file: geometry and mesh density,
materials (with regions), boundary conditions, heat sources or loads, initial
state, time integration, solver, view and outputs. Any value can be an
expression in `x`, `y`, `z`, `t` and your own named constants.

| 2D: `configs/simple_plate.ini` | 2D: `configs/heat_spreader.ini` |
|---|---|
| ![simple plate](docs/simple_plate.png) | ![heat spreader](docs/heat_spreader.png) |
| **3D: `configs/cube_3d.ini`** | **3D: `configs/heat_sink_3d.ini`** |
| ![cube](docs/cube_3d.png) | ![heat sink](docs/heat_sink_3d.png) |
| **3D: `configs/banana.ini`** (curved `tube` mesh) | **3D: `configs/turkey.ini`** (hollow `tube` mesh, °F) |
| ![banana](docs/banana.png) | ![turkey](docs/turkey.png) |
| **Elasticity: `configs/ibeam.ini`** (`ibeam` mesh, von Mises stress) | **Elasticity: `configs/ibeam_cantilever.ini`** (displacement) |
| ![steel I-beam](docs/ibeam.png) | ![I-beam cantilever](docs/ibeam_cantilever.png) |
| **Antenna: `configs/antenna_dipole.ini`** (field strength, V/m) | **Antenna: the same dipole** (electric field lines, animated) |
| ![70 cm dipole, field strength](docs/antenna_dipole.png) | ![70 cm dipole, field lines](docs/antenna_field_lines.png) |
| **Antenna: `configs/antenna_yagi.ini`** (2 m Yagi transmitting on 144.49 MHz, field strength) | **Antenna: the same Yagi** receiving on 145.80 MHz (electric field, animated) |
| ![2 m Yagi transmitting, field strength](docs/antenna_yagi.png) | ![2 m Yagi receiving a wave from the front](docs/antenna_yagi_receive.png) |

## Build

Requirements: CMake ≥ 3.20, a C++20 compiler, Vulkan headers + loader and a
Vulkan **1.3** driver, `glslangValidator`, zlib, and optionally GLFW ≥ 3.3 for
the live window (without GLFW you get a headless build).

```bash
# Debian/Ubuntu
sudo apt install cmake g++ libvulkan-dev glslang-tools zlib1g-dev libglfw3-dev mesa-vulkan-drivers

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

The shaders are compiled to SPIR-V at build time and embedded in the binary.

### Windows

Visual Studio 2026 (Community is fine) with the **Desktop development with
C++** workload has everything else: CMake, Ninja and vcpkg come with it, and on
the first configure vcpkg builds the libraries listed in `vcpkg.json` – the
Vulkan headers and loader, glslang, zlib and GLFW (a few minutes once, cached
after that). The GPU driver provides Vulkan; the Vulkan SDK is not needed.

In a **Developer PowerShell for VS 2026**:

```powershell
cmake --preset windows                 # Release; windows-debug for a Debug build
cmake --build --preset windows
.\build\windows\finitecore.exe configs\simple_plate.ini
```

The DLLs the program needs are copied next to `finitecore.exe`. To work in the
IDE, either open the folder (*File → Open → Folder*) and pick the *Windows x64
Release* configuration, or generate a solution with `cmake --preset vs2026` and
open `build\vs2026\FiniteCore.slnx`; there F5 runs `configs/simple_plate.ini`
(change it under *Project → Properties → Debugging*).

### macOS

Vulkan on a Mac is MoltenVK, which runs it on Metal. Homebrew has it and the
other libraries; the compiler is Apple's clang, from Xcode or its Command Line
Tools:

```bash
brew install cmake ninja molten-vk vulkan-loader vulkan-headers glslang glfw libomp

cmake --preset macos                   # Release; macos-debug for a Debug build
cmake --build --preset macos
./build/macos/finitecore configs/simple_plate.ini
```

`libomp` gives the elasticity solver its threads (Apple's clang has no OpenMP
runtime of its own); without it the build still works, on one thread. For
Xcode, generate a project with `cmake --preset xcode` and open
`build/xcode/FiniteCore.xcodeproj`; there Run (⌘R) runs
`configs/simple_plate.ini` (change it under *Product → Scheme → Edit Scheme →
Arguments*). The Xcode generator needs Xcode as the active developer directory:
if `xcode-select -p` shows `/Library/Developer/CommandLineTools`, switch once
with `sudo xcode-select -s /Applications/Xcode.app`.

## Run

```bash
./build/finitecore configs/simple_plate.ini                 # 2D, live window + files
./build/finitecore configs/cube_3d.ini                      # 3D, live window + files
./build/finitecore configs/cube_3d.ini --headless           # files only (GIF, CSV, ...)
./build/finitecore configs/heat_sink_3d.ini
./build/finitecore configs/banana.ini                       # a curved 3D shape: baking a banana
./build/finitecore configs/turkey.ini                       # a hollow 3D shape: roasting a turkey
./build/finitecore configs/verify_sine_3d.ini --headless    # compare against the exact solution
./build/finitecore configs/ibeam.ini                        # elasticity: a steel I-beam sagging under a floor load
./build/finitecore configs/verify_bending.ini --headless    # elasticity: the exact pure-bending solution
./build/finitecore configs/antenna_dipole.ini               # antenna: a 70 cm band dipole at 10 W
./build/finitecore configs/antenna_yagi.ini                 # antenna: a 2 m Yagi, transmit 144.49 / receive 145.80 MHz
./build/finitecore configs/verify_hertzian.ini --headless   # antenna: the exact field of a point dipole
./build/finitecore configs/verify_yagi_nbs.ini --headless   # antenna: a Yagi whose gain and pattern were measured
```

On Windows the program is `.\build\windows\finitecore.exe` (or
`build\vs2026\Release\finitecore.exe`), on macOS `./build/macos/finitecore`; the
options are the same.

Useful options:

| Option | Meaning |
|---|---|
| `--set section.key=value` | override any config value, e.g. `--set mesh.cells=64,64,64` or `--set view.mode=slices` |
| `--headless` | no window; run as fast as possible and write the outputs |
| `--no-output` | do not write files |
| `--compare-cpu` | also run a double-precision CPU reference; report the GPU/CPU difference and timings |
| `--device N`, `--list-devices` | choose the Vulkan device (default: discrete > integrated > software) |
| `--exit-when-done` | close the window when the simulation ends |
| `--profile` | print GPU submission statistics |
| `--validation` | enable the Khronos validation layer (if installed) |

Window keys: `space` pause · `r` restart · `+`/`-` playback speed · `m` mesh
wireframe · `c` cycle colormap · `s` screenshot · `q`/`Esc` quit.
In 3D also: **drag** to rotate · **scroll** to zoom · `v` cycle view mode
(surface → clip → octant → slices) · `x`/`y`/`z` choose the cut axis · arrow
keys move the cut · `Home` reset the view. Elasticity: `f` cycles the coloured
field (von Mises, displacement, its components, the stress components) and `r`
replays the load steps. Antennas: `f` cycles the field strength (V/m or
dBuV/m), the electric field lines, Ez, Erho and H – for a Yagi the field
strength, E along the elements and H while transmitting, and E while
receiving; the RF cycle plays in `playback` seconds (2) and loops.

### Outputs (in `output/<config name>/` by default)

* `animation.gif` – the animated time series (one frame per `output.interval`)
* `timeseries.csv` – time, min/max/mean temperature, probe values, errors vs. `[verify] exact`
* `frames/frame_NNNNN.png` – lossless frames (`png = true`)
* `field.pvd` + `vtk/*.vtu` – the full FE field over time for ParaView (`vtk = true`; open the `.pvd`)

Elasticity writes the same files: the CSV has, per step, the CG iterations, the
range of each displacement component, the largest |u| and von Mises stress, the
total applied load and support reaction, and ux, uy, uz, von Mises at every
probe (SI units: m, Pa, N); the VTK files carry the displacement vectors, the
stress tensors and von Mises.

Antennas are solved once (no time series) and write `field_strength.png` (V/m)
and `field_strength_db.png` (dBuV/m), `range.png` and `range.csv` (field
strength against distance in miles out to `chart_miles`), `animation.gif` (one RF period of the
electric field lines, or of the animated field `[view]` shows), `pattern.csv`
(directivity and far-field strength against the angle from the wire),
`profile.csv` (field strength along the broadside against the far-field formula),
`current.csv` (the current along the wire) and, with `vtk = true`, `field.vtu`
(the complex fields on the half-plane).

A Yagi has two frequencies, and its files show both: `pattern.png` and
`pattern.csv` (the gain all around, along and across the elements),
`sweep.png` and `sweep.csv` (SWR, gain and front-to-back ratio against
frequency; the CSV also has the impedance), `current.csv` (the currents on the
elements), and one RF period of the electric field in `animation_transmit.gif`
and `animation_receive.gif`. The other files are as above: the field-strength
maps and `field.vtu` in the plane of the elements, `range.*` to the front.

## The simple cases

`configs/simple_plate.ini` (2D): a 10 cm × 10 cm aluminium plate at 20 °C; at
t = 0 the top edge is held at 100 °C while the other edges stay at 20 °C. The
centre probe ends at 39.9996 °C; the exact steady value is 20 + 80/4 = 40 °C
(superpose the four rotated one-hot-edge problems).

`configs/cube_3d.ini` (3D): the same experiment on a 10 cm cube, top face at
100 °C and the other five faces at 20 °C, shown with the octant facing the camera
cut away. The centre probe ends at 33.3333 °C; the exact steady value is
20 + 80/6 = 33.33 °C.

## Roasting a turkey

`configs/turkey.ini` (3D, in °F): a thawed (40 °F), unstuffed ~20 lb turkey roasted
at 325 °F for 4.5 hours, breast side up on a rack in a roasting pan. The body is a
hollow `tube`: a deep breast, a thin back and the thighs around the empty body
cavity, which is open at the neck and the tail. The skin, the skin below the pan's
rim and the cavity wall each get their own effective heat transfer coefficient
(the skin's includes evaporative cooling), chosen so that the timing matches the
USDA chart (4¼–4½ h for an unstuffed 18–20 lb bird).

| at 165 °F (done) | breast, mid-depth | coldest spot in the bird (deep breast, by the cavity) |
|---|---|---|
| reached after | 4.0 h | 4.3 h |

At 4.5 h the breast reads ~178 °F and the inner thigh ~186 °F. Bones, drumsticks,
wings and carry-over cooking during the rest are not modelled.

## Deflection of a steel I-beam

`configs/ibeam.ini` (3D elasticity): an IPE 300 floor beam of S355 steel (the
section without its root fillets) spans 6 m and carries 15 kN/m on its top
flange – a 5 kN/m² floor load on beams 3 m apart – plus its own weight. Each
end is bolted through its web (a simple shear connection): the end face of the
web is held up and sideways but free to rotate, so the beam is simply
supported; a line across the bottom face at midspan, which stays put by
symmetry, keeps it from drifting along its axis. Time is a load factor: the
floor load grows from 0 to its full value over t = 0..1, every step is a static
equilibrium, and the picture shows the beam sagging under the growing load,
drawn 20× exaggerated over the faint outline of its undeformed shape.

| full load, q = 15.40 kN/m | beam theory | 3D solid model |
|---|---|---|
| midspan deflection | 15.47 mm bending + 0.42 mm shear = 15.89 mm (Timoshenko) | 15.90 mm (L/378) |
| bending stress, midspan flange | M c / I = 130.0 MPa | 130.3 MPa (bottom face) |
| support reactions | 46.20 kN each | 46.20 kN each |

The model has 145 k unknowns (quadratic tetrahedra, 120 cells along the beam,
33 in the section) and solves all 26 load steps in 6 s; only two of them need
real work, the others are linear combinations of earlier ones (see below).
Supports deserve care in a solid model: an earlier version held 100 mm bearing
strips flat under the bottom flange, which stops the ends from rotating, and
read 10.9 mm and 770 MPa at their edges – a different structure, not a worse
solver.

## Field strength around a 70 cm dipole

`configs/antenna_dipole.ini` (antenna): a half-wave dipole for the 70 cm amateur
band – a straight 2 mm wire cut to resonance at 435 MHz, 32.6 cm tip to tip
(0.47 λ), fed at its centre across a 2 mm gap with 10 W, in free space (no
ground, mast or feed line). The antenna is rotationally symmetric about its
wire, so Maxwell's equations reduce exactly to one complex field H_φ in the
(ρ, z) half-plane; the pictures show it mirrored about the wire, which is the
thin vertical line in the middle.

| | half-wave dipole theory | this model |
|---|---|---|
| feed impedance at resonance | ≈ 70–73 Ω (thin wire), resonant just short of λ/2 | 72.6 + j1.0 Ω at 0.473 λ |
| directivity, half-power beamwidth | 2.15 dBi, 78° | 2.14 dBi, 78° |
| directivity at 60° / 30° from the wire | 1.093 / 0.287 | 1.095 / 0.289 |
| power | 10 W fed | 10.00 W radiated (far field of the computed current) |
| field strength at 1 m broadside (rms) | far field sqrt(30 P D) / r = 22.2 V/m | 22.2 V/m |

The feed takes 27.0 V and 0.371 A (rms). `limit` reports how far a field
strength reaches; the config uses the ICNIRP general-public reference level at
435 MHz, 1.375 √(f/MHz) = 28.7 V/m, which the field exceeds out to 0.77 m
broadside (the single isoline in the V/m map). That level applies to the
time-averaged exposure – a 50 % transmit duty cycle halves the power that counts
– and to the undisturbed incident field: this is an idealised antenna in free
space, not an RF exposure assessment. The default mesh (53 k unknowns, 2.3 s)
agrees with one twice as fine to 1 Ω in impedance and 1.5 % in field strength.

![field strength vs distance in miles](docs/antenna_range.png)

Farther out, `range.png` follows the field strength in miles: the simulation out
to the edge of its 1.5 m region, beyond it the free-space far field
√(30 P D) / r broadside – 13.8 mV/m (82.8 dBuV/m) at 1 mile and 1.38 mV/m at 10
miles. That is free space only: a real 70 cm path adds the ground reflection,
terrain, buildings and the radio horizon, none of which this model contains.

## A 2 m Yagi: transmit on 144.49 MHz, receive on 145.80 MHz

`configs/antenna_yagi.ini` (antenna): a hand-held 3-element Yagi that transmits
5 W on 144.49 MHz and receives on 145.80 MHz. The pair is the FM voice channel
of the International Space Station
([ARISS](https://ariss.org/contact-the-iss.html): up on 144.49 MHz in the
Americas, the Pacific and southern Asia, on 145.20 MHz elsewhere). The elements
are 1/4 inch (6.35 mm) aluminium rods, in free space:

| | position along the boom | length |
|---|---|---|
| reflector | 0 | 1.020 m (0.492 λ) |
| driven element, fed across a 1 cm gap | 0.460 m | 0.972 m (0.468 λ) |
| director | 0.800 m | 0.874 m (0.421 λ) |

These dimensions were optimised for the two frequencies together: on both, a
50 Ω line connects without a matching network, and little goes to (or comes
from) the back.

| | transmit, 144.49 MHz | receive, 145.80 MHz |
|---|---|---|
| feed impedance | 46.0 − j3.1 Ω | 45.2 + j3.5 Ω |
| SWR on 50 Ω (below 1.5 from 144 to 148 MHz) | 1.11 | 1.13 |
| gain | 7.55 dBi (5.4 dBd) | 7.64 dBi (5.5 dBd) |
| front-to-back ratio | 19.5 dB | 21.4 dB |
| half-power beamwidth, along × across the elements | 66° × 112° | 66° × 111° |

| `pattern.png` | `sweep.png` |
|---|---|
| ![gain around the Yagi in both planes](docs/antenna_yagi_pattern.png) | ![SWR, gain and front-to-back ratio against frequency](docs/antenna_yagi_sweep.png) |

**Transmitting**, 18 mW of the 5 W heat the aluminium and the rest is radiated,
28.5 W EIRP to the front. The field strength there is 19.5 V/m (rms) half a
wavelength (1.04 m) from the director, 18.1 mV/m (85.2 dBuV/m) at 1 mile,
182 µV/m at 100 miles and 12.1 µV/m at 1500 miles, about as far as the space
station is when it rises – in free space, as for the dipole. `limit` is again
the ICNIRP general-public reference level, 27.7 V/m at these frequencies, which
the field exceeds within 0.50 m of the elements and out to 0.47 m in front of
the director; the caveats above apply here too.

**Receiving**, a wave of 12.2 µV/m from the front (`signal`: what 5 W EIRP make
at 1000 km) delivers −91.1 dBm, or 6.2 µV, to a 50 Ω receiver. This is a
solution of its own, not a figure derived from the gain: the wave drives
currents on all three elements, with the receiver connected across the gap. By
reciprocity the gain must predict the same power, and it does. The picture at
the top shows the electric field in units of the arriving wave's, which comes
from the right; a metre behind the reflector 68 % of it is left.

**Not modelled** are the ground, the boom, the feed line and its balun, the
operator, and how well the polarisations of the two stations match. The boom
matters for building one: these lengths are for a non-conducting boom. Metal
next to the rods makes them act shorter, and they then have to be cut longer
(figure 10 of the NBS report [below](#antennas) has the corrections). For
another Yagi, write one `[element.NAME]` section per element, as many as it
has; `configs/verify_yagi_nbs.ini` is one of five.

## Configuration reference

Values are expressions: `+ - * / % ^`, comparisons (`< <= > >= == !=` → 0/1),
`&& || !`, `pi`, `e`, and `sin cos tan asin acos atan sinh cosh tanh exp log
log10 log2 sqrt abs floor ceil round sign step min max pow mod hypot atan2
clamp(v,lo,hi) if(c,a,b)`. Variables `x`, `y`, `z` (m) and `t` (s) are allowed
where noted (`z` only in 3D). `#` starts a comment. Unknown keys are reported
(typo protection).

| Section | Keys (default) |
|---|---|
| global | `title` · `physics` = heat / elasticity / antenna (heat; see the tables below) |
| `[constants]` | `name = expression`, evaluated in order, usable everywhere (case-sensitive) |
| `[mesh]` | `size = Lx, Ly` (2D) or `size = Lx, Ly, Lz` (3D box; z is up) — 2D also accepts `width`, `height` · `origin` (0, …) · `cells = nx, ny[, nz]` or `nx`, `ny`, `nz` (missing counts keep cells cubic; nx defaults to 64 in 2D, 32 in 3D) · `type` = rectangle / box (inferred from `size`) / tube / ibeam · 2D only: `pattern` = alternating / right / left, `thickness` (1 m) · `order` = 1 / 2: linear or quadratic elements (elasticity only; default 2) |
| `[mesh]` `type = tube` | a solid swept along a circular arc in the x-z plane, centred on `origin`: `length` (m, along the centre line) · `bend` (radius of the arc in m; 0 = straight along x) · `radius = expr(s)` (m; `s` = 0…1 from the start to the end) · `section = expr(angle, s)` (relative radius around the centre line, default 1 = round; `angle` 0 points to the centre of the bend, +z for a straight tube, and π/2 to −y) · `cavity = expr(s)` (optional: m, radius of a round hole along the centre line, open at both ends) · `cells = along, across` (hollow: across/2 cells through the wall, 4 × across around). Sides: `start`, `end`, `surface`, and `cavity` when hollow. The radius must stay below `bend`. |
| `[mesh]` `type = ibeam` | a straight I-beam (two flanges and a web, no root fillets) along x; the section is centred on `origin` (the centroid of the start section, default 0, 0, 0) and z is up: `length`, `height` (overall depth), `width` (flange width), `web`, `flange` (thicknesses), all in m · `cells = along, across[, through]`: cells along x, across the flange width (8; sets the cell size in the section), and at least `through` (1) through each plate (along defaults to cells twice as long as wide). Sides: `start`, `end`, `top` (top face of the top flange), `bottom` (bottom face of the bottom flange), `surface` (the rest); aliases `left right xmin xmax zmin zmax`. |
| `[material]` | `conductivity` k [W/(m K)], `density` ρ [kg/m³], `specific_heat` c [J/(kg K)] — required |
| `[material.NAME]` | a region + any of the three properties; later sections win. Regions: `rect = x0,y0,x1,y1` · `circle = cx,cy,r` (in 3D these extend through all z: a prism / cylinder) · `box = x0,y0,z0,x1,y1,z1` · `sphere = cx,cy,cz,r` (3D) · `where = expr(x,y[,z])` |
| `[initial]` | `temperature = expr(x,y[,z])` |
| `[boundary.NAME]` | `side` (default: NAME; a list is allowed) = 2D: left/right/bottom/top, 3D: left/right (x), front/back (y), bottom/top (z), or `all`; aliases `xmin xmax ymin ymax zmin zmax` · optional `where = expr` (facet centroid) · `type` = `dirichlet` (`temperature`) / `neumann` (`flux` W/m² into the body, may use t) / `robin` (`h` W/(m² K); `ambient`, may use t) / `insulated`. Unassigned facets are insulated; later sections win. |
| `[source.NAME]` | optional region (default: everywhere) and either `power` (W, total over the region, may use t) or `power_density` (W/m³, may use x, y, z, t) |
| `[faces]` | 2D plate model only: `h`, `ambient`, `count` (2): convection from the plate's large faces |
| `[time]` | `end` (s, required) · `dt` (s or `auto`) · `scheme` = explicit / backward_euler / crank_nicolson / theta (+ `theta`) · `mass` = auto / consistent / lumped |
| `[solver]` | `tolerance` (1e-6, relative CG residual per step) · `max_iterations` (1000) |
| `[view]` | `window` (true) · `height` (800) · `width` (auto) · `playback` (12 s for the whole run) · `range` = auto / dynamic / `min, max` · `colormap` = inferno / viridis / turbo / gray · `contours` (10) · `mesh` (false) · `unit` (°C). 3D only: `mode` = surface / clip / octant / slices (octant) · `axis` = x / y / z (clip axis) · `cut = x, y, z` (domain centre) · `yaw` (−60°), `pitch` (25°), `zoom` (1) · `spin` (0; degrees of camera turn per second of playback) |
| `[output]` | `directory` (output/NAME) · `interval` (end/120) · `gif` (true) · `csv` (true) · `png` (false) · `vtk` (false) · `height` (600) · `width` (auto) · `gif_fps` (20) |
| `[probes]` | `name = x, y[, z]` — temperature histories in `timeseries.csv` |
| `[verify]` | `exact = expr(x,y[,z],t)` — error vs. an analytical solution at every output |

With `physics = elasticity` (3D meshes) these sections change; `[initial]`,
`[source.*]` and `[faces]` do not apply:

| Section | Keys (default) |
|---|---|
| `[material]` | `youngs_modulus` E [Pa], `poisson_ratio` ν — required · `density` ρ [kg/m³] (0; needed for `[gravity]`) |
| `[material.NAME]` | a region (as above) + any of the three |
| `[boundary.NAME]` | `side`, `where` as above, and `type` = `fixed` (u = 0) / `displacement` (any of `ux`, `uy`, `uz` = expr(x,y,z,t) in m; the others stay free, e.g. `uz = 0` for a roller) / `pressure` (`pressure` = expr(x,y,z,t) in Pa, pushing into the body) / `traction` (`traction = tx, ty, tz`, Pa, may use x,y,z,t) / `force` (`force = Fx, Fy, Fz`, N in total, spread evenly over the selected area, may use t) / `free`. Supports may also set `nodes = expr(x,y,z)`: only the selected faces' nodes where it holds are held (lines, points). Every section acts on all the faces it selects: supports combine per component (a later section overrides only the components it sets) and loads add up. Unassigned faces are free. |
| `[gravity]` | `acceleration = gx, gy, gz` (m/s², may use t), e.g. 0, 0, −9.81 for self-weight |
| `[time]` | optional: `end` (1) · `dt` (= end). Every step is a static equilibrium under the loads at time t, so t can ramp a load up or move it; one step = a single static solve |
| `[solver]` | `tolerance` (1e-8, relative residual) · `max_iterations` (500) |
| `[view]` | as above, plus `field` = von_mises / displacement / ux / uy / uz / sxx / syy / szz / sxy / syz / sxz (von_mises; shown in MPa or mm) · `scale` (auto: the largest displacement drawn at ~8% of the model's size; 1 = true scale). Defaults: `colormap = turbo`, `mode = surface` |
| `[output]` | as above; `interval` defaults to every step |
| `[probes]` | `name = x, y, z` — displacement and von Mises histories in `timeseries.csv`; the final values are also printed |
| `[verify]` | `ux`, `uy`, `uz` = expr(x,y,z,t) — max displacement error vs. an analytical solution (any subset) |

The 2D model is per unit depth (`thickness = 1`), or a plate of given thickness
with in-plane conduction: `power` is then total watts, edge `flux`/`h` act on the
edge face (length × thickness) and `[faces]` adds convection on both large faces.
In 3D everything is volumetric and the faces of the box carry the boundary conditions.

With `physics = antenna` the sections are:

| Section | Keys (default) |
|---|---|
| `[antenna]` | `frequency` [Hz] — required · `source` = `gap` (a centre-fed wire: `power` [W] and `length` [m] required, `radius` (1 mm), `gap` (2 × radius)) / `hertzian` (an ideal point dipole for checking: `moment` = I·dl (1 A m), `radius` = half-size of the box the exact field is imposed on (λ/20)) / `yagi` (see the next table) · `limit` (0; V/m rms: report how far the field strength exceeds it, and draw it as the isoline of the V/m map) |
| `[mesh]` | `size = rho, z` (2 λ, 2 λ): the region shown, out to ρ from the wire and up to ±z from the feed · `pml` (λ/2): the absorbing layer around it · `cells_per_wavelength` (12): refines the whole mesh – the far cells are λ/12, the cells at the wire and the grading follow · `growth` (1.25) |
| `[view]` | as above, plus `field` = strength / strength_db / field_lines / ez / erho / hphi (strength_db); `contours` = auto (every 10 dB, the limit, or 24 field lines) or a count; `playback` = seconds per RF period (2) |
| `[output]` | as above; `png` (true) writes the two field-strength maps and the range chart · `chart_miles` (10; 0 = none): the range chart and `range.csv` reach this far |
| `[probes]` | `name = rho, z` — field strength (rms) printed for each |

With `source = yagi` the boom lies along x, the front towards +x, and the
elements are parallel to y, centred on the boom:

| Section | Keys (default) |
|---|---|
| `[antenna]` | `transmit` [Hz] and `power` [W, into the feed] — required · `receive` [Hz] (= `transmit`) · `radius` [m] of all elements that do not set their own · `gap` [m]: the feed gap at the centre of the driven element (2 × its radius) · `impedance` [Ω] of the feed line and the receiver (50) · `conductivity` [S/m] of the elements (0 = a perfect conductor) · `signal` [V/m rms]: the wave received from the front (1e-6) · `sweep = lowest, highest` [Hz] (from 3 % below to 3 % above the two frequencies) · `limit` as above (0) |
| `[element.NAME]` | one section per element: `position` [m] along the boom and `length` [m, tip to tip] — required · `radius` [m] · `feed = true` on exactly one, the driven element |
| `[mesh]` | the region shown, in the plane of the elements: `size = x, y` (boom + 3 λ, 2 λ), `origin` = its lower left corner (a third of the free length behind the antenna) · `cells_per_wavelength` (20): the longest cells along the elements; the short ones at the tips and the gap follow |
| `[view]` | as above, plus `field` = strength_db / strength / ey / hz (transmitting) / receive (E along the elements while receiving, 1 = the arriving wave) (strength_db) |
| `[output]` | as above; `png` (true) also writes the pattern and the sweep |
| `[probes]` | `name = x, y, z` — E and H (rms) while transmitting, printed for each |

With a consistent mass matrix, a sudden temperature jump on a very coarse mesh
can undershoot slightly (e.g. 19.8 °C next to a 20 °C boundary); `mass = lumped`
keeps the solution strictly within its bounds at the cost of some accuracy.

## How it works

**Meshes (`src/mesh.cpp`).** Rectangles split each cell into two triangles and
boxes split each cube into six tetrahedra around its main diagonal (Kuhn
subdivision, conforming without alternating orientations). A `tube` is a box mesh
mapped onto the curved shape: the square cross-section goes onto a disc with the
concentric (Shirley–Chiu) map, is scaled by `radius(s) · section(angle)` and is
swept along the arc; every mapped tetrahedron is checked to stay positive. A
hollow tube maps the box onto the ring between `cavity(s)` and the skin instead
(along × through the wall × around); the last layer of cells around is joined
to the first, which stays conforming because Kuhn subdivision cuts every such
face along the same diagonal.

**Discretisation (CPU, double precision, `src/fem.cpp`).** The weak form of the
heat equation with linear simplices gives `M dT/dt + A T = F(t)`. One code path
handles triangles and tetrahedra through the general P1 formulas: stiffness
`kᵉ |T| ∇φᵢ·∇φⱼ`, consistent mass `ρc |T| (1+δᵢⱼ)/((d+1)(d+2))` (or lumped),
Robin facets `h |F| (1+δᵢⱼ)/(d(d+1))`, facet loads `q |F|/d` per node. Matrices are
assembled into CSR (pattern from node→element adjacency); `F(t)` is kept as a list
of weighted expression terms so time-dependent loads only re-evaluate what
depends on `t`.

**Time integration.** The θ-scheme (θ = 0 explicit, ½ Crank–Nicolson, 1 backward
Euler) is solved in *increment form*:

```
(M + θ Δt A) ΔT = Δt (θ F(tⁿ⁺¹) + (1-θ) F(tⁿ) − A Tⁿ),     Tⁿ⁺¹ = Tⁿ + ΔT
```

Solving for the increment keeps full fp32 precision on the GPU, and Dirichlet
nodes simply get ΔT = 0 (identity rows/columns keep the matrix symmetric).
`Δt A Tⁿ` is evaluated in difference form, Σⱼ aᵢⱼ(Tⱼ − Tᵢ) + Tᵢ Σⱼ aᵢⱼ, which
avoids cancellation for smooth fields. For θ < ½ the step is limited by a
Gershgorin bound; `dt = auto` picks a stable value and warns otherwise.

**GPU solver (`src/gpu_solver.cpp`, `shaders/*.comp`).** All matrices and vectors
live in device-local storage buffers. An implicit step is a Jacobi-preconditioned
conjugate-gradient solve with **three dispatches per iteration**: the global dot
products are reduced per workgroup, and the *next* kernel finishes the reduction
itself (the number of workgroups is capped at 256), so no separate scalar kernels
or CPU round trips are needed. The convergence test runs on the GPU; the host
records chunks of iterations sized from the previous step's count and reads a
16-byte status per chunk. Iterations recorded past convergence become no-ops.
The explicit scheme batches up to 256 steps per submission. The solver only sees
a sparse matrix, so it is the same for 2D and 3D.

**Rendering (`src/renderer.cpp`).** The solver's temperature buffer feeds the
graphics pipelines directly, without copies. In 2D it is a vertex buffer and
linear interpolation across each triangle is exactly the P1 field. In 3D the
exterior surface is drawn from an index buffer of boundary triangles whose vertex
shader fetches node positions and temperatures from storage buffers; cuts are
computed with marching tetrahedra on the CPU only when the cut moves: every cut
vertex is stored as (edge a–b, parameter s) and the shader interpolates the live
temperatures, so the cut stays exact P1 data. Depth testing, two-sided lighting,
an orbit camera, isotherms, outlines of the cut, an axis triad, a colour bar and a
bitmap font complete the frame (4× MSAA, dynamic rendering). The same offscreen
frame is blitted to the window swapchain or copied back for PNG/GIF export; GIF
frames get their own median-cut palettes so lit 3D surfaces quantise cleanly.

**Elasticity (`src/elasticity.cpp`, `src/amg.cpp`, `src/elastic_app.cpp`).**
The `ibeam` mesh cuts the section with grid lines on every face of the flanges and
the web, extrudes it along x and splits every cell into the same six Kuhn
tetrahedra as the box, so it is conforming. Elements are quadratic (10-node)
tetrahedra by default – the mesh plus one node per edge – because linear
tetrahedra lock in bending (they are far too stiff; see the cantilever below),
while quadratic ones represent the linearly varying strain of a bent beam
exactly. The stiffness `K(a,i)(b,j) = ∫ λ ∂ᵢNₐ ∂ⱼN_b + μ ∂ⱼNₐ ∂ᵢN_b + μ δᵢⱼ ∇Nₐ·∇N_b`
is integrated exactly with a 4-point rule, in parallel, into a CSR matrix of 3×3
blocks. Loads reuse the heat code's weighted expression terms: pressure along
the outward normal (found from the tetrahedron behind each facet), traction and
total force with a 6-point rule on the facets, gravity `ρ g ∫ Nₐ`. Prescribed
displacements are eliminated symmetrically – their couplings move the prescribed
values to the right-hand side, and the original rows give the support reactions,
which are checked against the applied load at every output.

The heat solver's fp32 GPU path does not work here. A slender beam's stiffness
matrix has a condition number around 10⁹, so the rounding error of a
single-precision matrix–vector product is about ε·κ ≈ 6·10⁻⁸ · 10⁹ ≫ 1 times
K u for the bending mode; an fp32 CG in a prototype ended 257× off. Even in
double precision, Jacobi-preconditioned CG needed 51,611 iterations for the
73 k-unknown cantilever. So elasticity is solved on the CPU, in double precision
(OpenMP), by CG with a **smoothed-aggregation algebraic multigrid**
preconditioner (Vaněk, Mandel & Brezina): the first coarsening goes from the
quadratic to the linear elements with the exact interpolation (p-multigrid),
the next ones group strongly coupled nodes into aggregates, orthonormalise the
six rigid-body modes on each and smooth that prolongator with one damped-Jacobi
step; coarse matrices are Galerkin products, the smoother a degree-3 Chebyshev
polynomial (so the V-cycle stays symmetric), and fewer than ~1000 unknowns are
factorised densely. Load steps start from the projection of the new
right-hand side onto a K-orthonormal basis of the earlier solutions (Fischer
1998): loads that are combinations of earlier ones – any load that grows
linearly with t – cost no iterations. (The *true* residual of double-precision
CG stalls at a few 10⁻⁸·|b| for these matrices, so a guess that good is kept
rather than iterated on.)

Stresses are recovered at the vertices as the volume-weighted average of every
element's stress there. The solved steps are kept at the vertices and drawn by
the GPU: the renderer takes a displacement buffer next to the field, the vertex
shaders add `scale · u` to the node positions, and cut-away tests and slices
use the undeformed positions, so a cut stays at the same material section. The
sharp edges of the shape outline the deformed solid, and faintly the undeformed
one.

**Antennas (`src/antenna.cpp`, `src/antenna_app.cpp`).** For a wire along z the
time-harmonic fields (e^{jωt}) have only H_φ, E_ρ and E_z, and Maxwell's equations
reduce to ∂/∂ρ((1/ρ) ∂(ρH)/∂ρ) + ∂²H/∂z² + k²H = 0 for H = H_φ(ρ, z). Its weak
form, ∫ (1/ρ)(ρH)_ρ(ρv)_ρ + ρ H_z v_z − k²ρ H v dA = ∫ ρ v jωε E_t ds, takes the
boundary conditions naturally: the wire, cut out of the mesh as a perfect
conductor, needs nothing (E_t = 0), the feed is a delta gap that imposes
E_t = V/gap across it, H = 0 on the axis, and a perfectly matched layer
(complex stretching of ρ and z, σ ∝ t², 10⁻⁶ round-trip reflection) absorbs the
outgoing waves. The mesh is a graded grid with lines on the wire's surface, the
gap and the tips, quadratic triangles, the diagonals mirrored about the feed.
One lesson in it: the field next to a thin wire goes as 1/ρ, and with a first
cell as wide as the radius the polynomials cannot follow it – the wire's current
dies away within centimetres of the feed and the impedance comes out as 4 − j1315 Ω
instead of 72 Ω. The radial lines are therefore log-uniform from the wire out to
ten radii (every cell the same small ratio), then grow by `growth`. Triangles
touching the axis at one vertex are integrated with a Duffy rule, whose Jacobian
cancels the 1/ρ. The complex symmetric system (not Hermitian, indefinite) is
solved directly: unknowns numbered row by row across the narrow side of the grid,
a banded L D Lᵀ without pivoting (the layer leaves no real resonance). The
solution is scaled so the feed delivers `power`; E comes from the gradient of H
at the vertices. The far field follows from the current on the wire, I = 2πa H,
through the radiation integral – an independent check, since its power must
equal the power fed in – and so does the Poynting flux through the region's
boundary.

**Yagis (`src/yagi.cpp`, `src/yagi_app.cpp`).** Parallel rods have no common
axis, so the half-plane equation does not apply, and a 3D mesh around rods a few
millimetres thin and a good part of a wavelength apart would take millions of
cells. But the only unknown is the current I(y) along the rods: the field it
makes in free space follows exactly from the Green's function G = e^{−jkR}/R.
The finite elements therefore lie on the elements of the antenna alone, as lines
with a quadratic current. The field along a rod must be what drives the current
through its surface impedance Z_s (skin effect; zero for a perfect conductor),
which for every test function v means
(jη/4π) (k ∬ v I G − (1/k) ∬ v′ I′ G) + ∫ Z_s/(2πa) v I = ∫ v E_applied, summed
over all pairs of rods – the electric field integral equation in Galerkin form,
or method of moments. Radiation into infinite space is part of G: there is no
outer boundary and no absorbing layer, and the matrix is dense and symmetric but
small (129 unknowns for three elements), so it is factorised directly. What
needs care is a rod's effect on itself. The usual thin-wire kernel puts the
current on the axis and breaks down once cells are shorter than the radius,
which is just the scale on which charge piles up at the tips and the gap. Here
the current flows on the surface: the mean of 1/R between two rings is exactly
1/agm(R_max, R_min), with the arithmetic–geometric mean, and the cells shrink to
the size of the radius there, and below it when the mesh is refined. As G
depends only on the distance u = s − t along the rods, each pair of cells takes
a single integral over u, on panels that shorten towards its peak at u = 0. One
factorisation then serves both jobs of the antenna: a voltage across the gap,
scaled so the feed delivers `power`, and a plane wave from the front with the
receiver's impedance in the gap. Maps, probes, range and pattern are integrals
over those currents.

## Verification and performance

Measured on an Intel Arc A550M (discrete), Mesa ANV driver.

**Convergence to the exact solution** (decaying sine modes, Crank–Nicolson):
halving h divides the error by 4, i.e. second order, in 2D and in 3D.

| 2D `verify_sine.ini` | 16² | 32² | 64² | 128² | 256² |
|---|---|---|---|---|---|
| max error (amplitude ≈ 22) | 0.369 | 0.0941 | 0.0236 | 0.00592 | 0.00148 |
| ratio | | 3.92 | 3.98 | 3.99 | 3.99 |

| 3D `verify_sine_3d.ini` | 8³ | 16³ | 32³ | 64³ |
|---|---|---|---|---|
| max error (amplitude ≈ 10) | 1.41 | 0.369 | 0.0934 | 0.0234 |
| ratio | | 3.81 | 3.95 | 3.99 |

The curved `tube` mesh is checked by `verify_tube.ini`: a bent rod with its ends
at 100 and 0 °C and an insulated skin, whose exact steady temperature depends only
on the angle along the arc. Probes a quarter of the way along read 75.00 °C on the
centre line, the inside and the outside of the bend (±0.004 °C at 64 × 12 cells),
and the middle reads 50.00 °C.

The hollow `tube` is checked by `verify_hollow_tube.ini`: a thick-walled pipe with
its bore at 100 °C and its skin at 0 °C, against the exact steady radial profile
100 (1 − ln(r/rᵢ)/ln(rₒ/rᵢ)), including a probe on the seam where the ring of
cells closes. Refining in every direction (`cells` = along, across):

| `verify_hollow_tube.ini` | 20, 6 | 40, 12 | 80, 24 | 160, 48 |
|---|---|---|---|---|
| max error (range 100) | 0.462 | 0.131 | 0.0345 | 0.00870 |
| ratio | | 3.54 | 3.79 | 3.96 |

The 2D case gives the same errors (to 4 digits) on the Arc, the integrated
Iris Xe and the llvmpipe software driver.

**GPU vs. the double-precision CPU reference** (`--compare-cpu`; the CPU
reference in this repo is single-threaded):

| 2D simple plate, nodes | 4 k | 17 k | 66 k | 263 k | 1.05 M |
|---|---|---|---|---|---|
| speed-up | 0.4× | 1.9× | 4.2× | 7.2× | 8.4× |
| max \|T_gpu − T_cpu\| (°C) | 1e-5 | 5e-6 | 8e-6 | 9e-6 | 1.3e-5 |

| 3D cube, nodes (tetrahedra) | 36 k (197 k) | 275 k (1.6 M) | 913 k (5.3 M) |
|---|---|---|---|
| speed-up | 2.5× | 5.8× | 6.0× |
| max \|T_gpu − T_cpu\| (°C) | 5e-6 | 1.9e-5 | 4.2e-5 |

Small meshes are latency-bound (one ~80 µs submit/wait per implicit step); the
2D simple case still runs ~2500 steps/s and the 3D cube (69 k nodes, 384 k
tetrahedra) ~800 steps/s, far more than real-time playback needs. On large meshes
the CG kernels reach roughly 35–75 % of the card's memory bandwidth (the longer
rows of 3D matrices are the less efficient end); the remaining cost is the
iteration count of the Jacobi-preconditioned CG.

### Elasticity

Measured on the i7-12700H (20 threads); the elasticity solver runs on the CPU.

**Pure bending** (`verify_bending.ini`): Saint-Venant's exact solution of 3D
elasticity for a prismatic bar under an end moment is quadratic in x, y, z (with
the anticlastic curvature of the section), so quadratic elements must reproduce it
on any mesh. On the 2 m I-beam (40 × 8 cells, 49 k unknowns) the largest nodal
error is 3.6·10⁻¹² m, 10⁻⁹ of the displacement – the level of the solver
tolerance (10⁻¹⁰).
Linear elements, refined in every direction (`cells` = along, across, through),
converge slowly because they lock in bending:

| linear elements, `--set mesh.order=1` | 10, 2, 1 | 20, 4, 2 | 40, 8, 4 | 80, 16, 8 |
|---|---|---|---|---|
| max error / max displacement | 21.7 % | 7.6 % | 2.9 % | 1.3 % |

**Cantilever** (`ibeam_cantilever.ini`): 3 m, 10 kN at the tip; beam theory gives
5.358 mm in bending plus 0.181 mm in shear, 5.539 mm. The solid model also feels
the wall holding the root section flat, so it converges to about 5.53 mm:

| tip deflection (centre line) | coarse (30, 4) | (60, 8) | (120, 16) | (240, 32) |
|---|---|---|---|---|
| quadratic elements | 5.511 mm (19 k unknowns) | 5.521 mm (73 k) | 5.526 mm (280 k) | |
| linear elements | 5.102 mm (3 k) | 5.397 mm (12 k) | 5.484 mm (47 k) | 5.515 mm (269 k) |

Quadratic elements with 19 k unknowns are as accurate as linear ones with 269 k.

**Simply supported beam** (`ibeam.ini`): 15.90 mm at midspan vs. 15.89 mm from
Timoshenko beam theory, 130.3 vs. 130.0 MPa bending stress (see
[above](#deflection-of-a-steel-i-beam)).

**Solver.** For the I-beam (145 k unknowns, 9.9 M nonzeros) the multigrid has 4
levels (145 k → 25 k → 6.8 k → 888 unknowns, operator complexity 1.18) and takes
0.2 s to set up; a solve from scratch needs 150–170 CG iterations (~3 s at
~18 ms each, memory-bandwidth bound), the p-multigrid level halving the count of
aggregation alone. The 280 k-unknown
cantilever takes 128 iterations and ~5 s. Every solve checks equilibrium: the
support reactions match the applied load to ~10⁻⁹.

### Antennas

**Point dipole** (`verify_hertzian.ini`): the exact field of an ideal dipole,
H_φ = jkp/(4πr) (1 + 1/(jkr)) sin θ e^{−jkr}, imposed on a small cylinder around it (5 cm radius, 10 cm tall),
solved everywhere else out to 1.5 λ and through the absorbing layer. Any
reflection from the layer, or error near the axis, would show here:

| `cells_per_wavelength` | 6 | 12 | 24 | 48 |
|---|---|---|---|---|
| max \|H − H_exact\| / \|H_exact\| over the region | 4.8 % | 1.4 % | 0.42 % | 0.11 % |
| rms of the same | 0.89 % | 0.17 % | 0.033 % | 0.0062 % |
| power out of the region vs. η(kp)²/(12π) | +7.9 % | +2.7 % | +0.78 % | +0.19 % |

**Dipole** (`antenna_dipole.ini`): see [above](#field-strength-around-a-70-cm-dipole);
the radiated power equals the fed power to 0.1 % at every mesh, the impedance
moves by 1 Ω from 12 to 24 cells per wavelength (72.6 + j1.0 → 72.7 + j2.0 Ω),
the field strength at 1 m by 1.4 %. The 53 k-unknown solve (band 360) takes 2 s;
202 k unknowns 12 s.

**Yagi solver against the finite-element one** (`verify_yagi_dipole.ini`): a
Yagi of one element is the dipole above, solved in an entirely different way –
for the current on the wire instead of the field on a mesh around it:

| | `antenna_dipole.ini`, 24 cells per wavelength | as a one-element Yagi |
|---|---|---|
| feed impedance | 72.7 + j2.0 Ω | 72.5 + j1.3 Ω |
| directivity | 2.14 dBi | 2.14 dBi |
| field strength at 0.25 / 0.5 / 1 m broadside | 73.1 / 42.0 / 21.9 V/m | 73.2 / 41.9 / 21.8 V/m |
| field strength 0.25 m above the tip | 27.6 V/m | 27.4 V/m |

**Yagis against measurements**: the US National Bureau of Standards measured six
of them at 400 MHz, on a non-conducting boom (P. P. Viezbicke, [*Yagi Antenna
Design*](https://www.nist.gov/publications/yagi-antenna-design), NBS Technical
Note 688, 1976); it believed the gains accurate to 0.5 dB. NEC-2 is the classic
program for wire antennas, here with 21 segments per element:

| gain over a dipole [dBd] | measured | this model | NEC-2 |
|---|---|---|---|
| 0.4 λ long, 3 elements | 7.1 | 6.80 | 6.87 |
| 0.8 λ, 5 elements (`verify_yagi_nbs.ini`) | 9.2 | 9.06 | 9.08 |
| 1.2 λ, 6 elements | 10.2 | 10.24 | 10.29 |
| 2.2 λ, 12 elements | 12.25 | 12.07 | 12.07 |
| 3.2 λ, 17 elements | 13.4 | 13.21 | 13.17 |
| 4.2 λ, 15 elements | 14.2 | 13.94 | 13.94 |

The pattern of the one with five elements was measured as 48° × 56° wide with
15 dB front-to-back; the model gives 48° × 58° and 14.4 dB. The shortest one
does not fit as well: with the director length printed in the report, 0.424 λ,
both programs give 60° × 88° and 15 dB where 57° × 72° and 8 dB were measured.
With 0.442 λ they come close (the model: 55° × 74°, 9 dB, 7.5 dBd), so two
digits were probably swapped in print; the table keeps the printed length.

**The 2 m Yagi** (`antenna_yagi.ini`), against NEC-2 as well:

| | transmit: this model | NEC-2 | receive: this model | NEC-2 |
|---|---|---|---|---|
| feed impedance | 46.0 − j3.1 Ω | 46.0 − j3.0 Ω | 45.2 + j3.5 Ω | 45.1 + j3.6 Ω |
| gain | 7.55 dBi | 7.55 dBi | 7.64 dBi | 7.63 dBi |
| front-to-back ratio | 19.5 dB | 19.4 dB | 21.4 dB | 21.4 dB |

Going from 10 to 80 cells per wavelength moves the impedance by less than 0.4 Ω
and the gain by at most 0.01 dB. The power radiated, integrated over the far
field, plus the loss in the aluminium is the power fed in to 0.01 %. The
distance from the elements within which the field exceeds `limit` agrees to 2 mm
with a search over 4.5 million random points around the antenna. All 104
frequencies of the sweep take 0.05 s on 16 cores, the whole run with its
pictures and animations about a second.

## Layout

```
CMakePresets.json   Windows builds: MSVC with Ninja or a Visual Studio solution
vcpkg.json          the libraries vcpkg builds for Windows
configs/            example problems: simple_plate, heat_spreader, verify_sine (2D)
                    cube_3d, heat_sink_3d, banana, turkey,
                    verify_sine_3d, verify_tube, verify_hollow_tube (3D)
                    ibeam, ibeam_cantilever, verify_bending (3D elasticity)
                    antenna_dipole, verify_hertzian (antennas)
                    antenna_yagi, verify_yagi_dipole, verify_yagi_nbs (Yagi antennas)
shaders/            compute kernels (CG, explicit step) and render shaders
src/
  main.cpp          CLI, heat: window loop, headless loop, summary
  app.*             shared by both front ends: options, window, 3D navigation
  config.*, expr.*  INI parser with expression evaluation
  problem.*         config -> problem definition
  mesh.*            simplex mesh + rectangle / box / tube / ibeam generators
  fem.*             P1 assembly (2D/3D), boundary conditions, theta-scheme, load model
  gpu_solver.*      Vulkan compute time stepper (CG / explicit)
  cpu_solver.*      fp64 reference implementation
  simulation.*      time loop, output scheduling
  elasticity.*      P1/P2 elasticity: assembly, supports, loads, stresses, reactions
  sparse.*, amg.*   CSR kernels (OpenMP), smoothed-aggregation AMG, PCG
  elastic_app.cpp   elasticity front end: load steps, summary, pictures, window
  elastic_output.*  elasticity CSV and VTK writers
  antenna.*         axisymmetric time-harmonic Maxwell: graded mesh, PML, banded complex solver
  antenna_app.cpp   antenna front end: summary, CSV, field maps, animation, window
  yagi.*            Yagis: integral equation for the currents on the elements, near and far field
  yagi_app.cpp      Yagi front end: transmit/receive summary, sweep, charts, CSV, field maps
  antenna_view.*    shared by both: range chart, VTK writer, pictures, animations, window
  renderer.*, presenter.*   Vulkan rendering (2D map, 3D scene with cuts, deformed shapes), swapchain
  output.*, image_io.*      CSV, VTK, PNG, GIF writers
```

## Ideas for next steps

* Unstructured meshes: a Gmsh (`.msh`) reader only needs to fill `Mesh` (nodes,
  triangles or tetrahedra, named boundary facets); everything downstream —
  assembly, solver, cuts, VTK output — is already mesh-agnostic (the curved
  `tube` mesh already exercises that path).
* A stronger preconditioner for the GPU heat solver (Chebyshev polynomial, or
  multigrid like the elasticity solver's) to cut CG iterations on fine meshes.
* Temperature-dependent properties (Picard iterations per step) or quadratic elements.
* Thermal stresses: feed a temperature field from the heat solver into the
  elasticity solver as an initial strain α (T − T₀).
* Elasticity: other profiles (the I-beam generator's grid on the section's
  breakpoints with a solid mask carries over directly to channels, tees and box
  sections), root fillets, compression-only supports, natural frequencies, and a
  mixed-precision GPU V-cycle under the double-precision CG.
* Antennas: a ground plane (a monopole is half of the axisymmetric mesh with
  E_t = 0 on z = 0, a Yagi over ground gets an image of every element), loading
  coils and other rotationally symmetric shapes; rods in any direction in the
  integral equation (folded dipoles, crossed Yagis for circular polarisation);
  a matching network or a metal boom. Antennas made of surfaces or dielectrics
  without symmetry need the 3D vector wave equation (edge elements).

## AI-assisted development

This project was developed with the help of AI-assisted tooling (e.g. AI coding
assistants) for writing code, documentation and configurations. All changes are
reviewed, and results are checked against the verification cases above.
