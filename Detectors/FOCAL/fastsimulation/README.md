# FoCal-H ONNX fast simulation

When enabled, this component generates the entire projected HCAL response once
per original primary, creates `o2::focal::Hit` objects tagged `HCAL`, and stops that primary's
transported cascade when it reaches the actual HCAL geometry subtree. ECAL
transport runs normally. Full simulation remains the default.

When O2 finds ONNX Runtime it builds `O2::FOCALFastSimulation`, links it to
`FOCALSimulation`, and builds `o2-focal-hcal-fastsim-example`. Builds without ONNX
Runtime retain full simulation and fail clearly if fast simulation is requested.

## Running inside Geant4

Build and load the updated O2 libraries, including Geant4's data environment:

```sh
# In your O2 environment, if Geant4 data variables are not already loaded:
source "$GEANT4_ROOT/bin/geant4.sh"

o2-sim-serial -n 1 -e TGeant4 -g boxgen -m FOC \
  --detectorList ALICE2.1 --field 0 --vertexMode kNoVertex --seed 1234 \
  --configKeyValues 'align-geom.mDetectors=none;BoxGun.number=1;BoxGun.pdg=211;BoxGun.eta[0]=4;BoxGun.eta[1]=4;BoxGun.prange[0]=100;BoxGun.prange[1]=100;BoxGun.phirange[0]=0;BoxGun.phirange[1]=0;FOCALSimParam.useHcalFastSim=true;FOCALSimParam.hcalModelPath=/path/to/model.onnx' \
  -o focal-hcal-fast
```

Replace `/path/to/model.onnx` with the path to your external ONNX model. The
model is not bundled with O2 and may be stored outside the source tree.

This is a focused single-pion example using the standard O2 simulation command
line, not a prescribed production configuration. The options are defined in
[`SimConfig.cxx`](../../../Common/SimConfig/src/SimConfig.cxx):

| Option | Meaning in this example |
|---|---|
| `-n 1` | Simulate one event. |
| `-e TGeant4` | Select the Geant4 transport engine. |
| `-g boxgen` | Select O2's configurable box particle generator. |
| `-m FOC` | Select the FoCal module for geometry and, by default, hit readout. `FOC` is O2's detector name for FoCal, covering ECAL and HCAL. Required world geometry is still created. |
| `--detectorList ALICE2.1` | Use the detector configuration that includes FoCal. |
| `--field 0` | Use zero magnetic field for this example. |
| `--vertexMode kNoVertex` | Disable vertex smearing, using the generator's nominal vertex. |
| `--seed 1234` | Set the simulation random seed. The ONNX noise has its own `FOCALSimParam.noiseSeed`. |
| `--configKeyValues ...` | Supply semicolon-separated settings for alignment, the generated particle, and FoCal fast simulation. |
| `-o focal-hcal-fast` | Set the output filename prefix; equivalent to `--outPrefix focal-hcal-fast`. |

The `BoxGun` settings choose one pi+ with momentum 100 GeV/c, eta 4, and phi 0.
`align-geom.mDetectors=none` disables detector-alignment loading for this example.
The `FOCALSimParam` settings are supplied by this implementation; the command-line
options themselves belong to the shared O2 simulation interface.

The ROOT hit-collection branch is named `FOCHit`. In
[`Detector::Register()`](../simulation/src/Detector.cxx), `addNameTo("Hit")`
combines the detector name `FOC` with the suffix `Hit`. Both full simulation and
fast simulation write `o2::focal::Hit` objects into this same collection; the
HCAL subsystem tag identifies the hadronic hits within it.

Omit `FOCALSimParam.useHcalFastSim=true` for full simulation. No particle-type or
training-range selection is applied: the caller is responsible for choosing
appropriate primaries. The model was trained on single-pion events. A response
is generated for each primary if several are supplied.

## Model and dataset conventions

The model contract is float32 `noise[batch,32]`, `conditions[batch,4]`, and
`generated_response[batch,63,71,1]`. The model may declare a variable batch
dimension. The current FoCal wrapper processes one primary per inference call
and supports only batch size 1; there is no runtime option for larger batches.
Increasing the number of events or primaries causes separate inference calls,
not a larger tensor batch. Supporting batches greater than 1 would require
changes to the wrapper and detector integration.

`BeginPrimary()` reads the original particle's
momentum magnitude in GeV/c, pseudorapidity, and azimuth. Conditions are
`[log1p(p), eta, sin(phi), cos(phi)]`, followed by
`x * scale + offset`.

The fitted training `scale_` and `min_` coefficients are stored in
[`HcalScalerParameters.h`](include/FOCALFastSimulation/HcalScalerParameters.h)
and used by default in `fastsim::Config`, including Geant4 and standalone
inference. In condition order `[log1p(p), eta, sin(phi), cos(phi)]`:

```text
scale_ = [ 0.13871178,  0.35698172, 0.5, 0.5 ]
min_   = [-0.01452121, -1.0710329,  0.5, 0.5 ]
```

`min_` is the additive offset in `scaled = input * scale_ + min_`, not a raw
data minimum. No clipping is applied.
The default output conversion is `expm1(output) * 1e7`, producing eV. Invalid
inputs, incompatible tensor contracts, nonfinite or negative responses, and
decoding overflow fail before transport replacement is activated.

The training array uses `[column][row]`, flattened as `column * 71 + row`:

```cpp
x = -50.5   + (column + 0.5) * 1.6; // cm, column = 0..62
y = -50.075 + (row    + 0.5) * 1.4; // cm, row = 0..70
z = 717.801;                        // cm, just above dataset's z > 717.8 cut
```

The array uses a fixed 1.4 cm y spacing and ends at y = 49.325 cm. Deposits at
or above that upper edge were not stored in the training array. No extra
beam-pipe mask, crop, transpose, or resampling is applied. All positive model
bins become hits. Track and primary IDs identify the original primary; initial
energy uses the primary's actual total energy in GeV.

There are three distinct identifiers involved:

| Identifier | Meaning |
|---|---|
| Detector-wide `GetDetId()` (`FOC`) | Identifies FoCal for stack bookkeeping and track references. |
| `Hit::Subsystem_t::HCAL` | Identifies the hadronic subsystem within FoCal. |
| Per-hit `GetDetectorID()` | Stores a module/cell index within the subsystem; this prototype uses `column * NRows + row`. |

The linear model-bin index is a convention of this projected-response prototype,
not a standard O2 fast-simulation numbering scheme or a verified physical
FoCal-H channel ID. It distinguishes the 4473 model bins, but is not guaranteed
to match the geometry-derived IDs used by full simulation. Downstream consumers
that require native FoCal-H cell/module IDs need an explicit geometry mapping
and a policy for merging model bins that map to the same cell. That compatibility
work has not been implemented.

Projected hits are explicitly tagged `HCAL`. They bypass the full-transport
virtual-cell cache: the virtual projection plane may lie in O2's last ECAL layer,
and the model grid differs from the geometry's declared 62x72 grid. The existing
full-simulation hit mapping is unchanged. Consumers of these projected hits must
use the explicit subsystem and model-bin convention rather than infer the
subsystem or reconstruct a detailed shower from z.

All bins of a primary share a straight-flight estimate to the plane:
`t_ns = t_vertex * 1e9 + (z_projection - z_vertex) * E / (pz * c)`, with
`c = 29.9792458 cm/ns`. This includes the particle's actual velocity and direction
but omits shower delays. A synthetic primary track reference records its
straight-line crossing of the projection plane. No longitudinal shower is
predicted. Training assumes production at the origin; alternate vertices have
not been validated.

## Transport and lifecycle

The ONNX session is constructed lazily in the transport worker, and detector
clones start with independent state. A private RNG supplies 32 standard-normal
noise values; `FOCALSimParam.noiseSeed` defaults to 1234. It does not consume the
Geant4 transport RNG. Calls on a session are serialized.

Inference validates the complete projection before creating hits and activating
suppression. `ProcessHits()` then calls `StopTrack()` in volumes below `/HCAL_`
for the current primary and its cascade. FoCal registers HCAL copper as well as
scintillator volumes for these callbacks, so suppression does not wait for an
active-material energy deposit. ECAL processing and geometry are unchanged.
`FinishPrimary()` disables suppression; event reset invalidates the retained
response. `Detector::getHcalFastSimResponse()` exposes the most recent projection.

This first version deliberately omits HCAL leakage/backscatter and correlations
between generated HCAL response and the separately transported ECAL shower.
Random streams and therefore individual ECAL hits can differ from a full run
once HCAL shower transport is removed. Predictions with the fitted scaler still
require physics validation against simulation data. End-to-end acceleration must
be measured on a representative sample.

Logs report original conditions, generated hit count, response energy, time,
and stopped track counts (including stops in absorber volumes).

## Verification and direct inference

`o2-test-focal-hcal-fastsim` checks preprocessing, decoding, asymmetric grid
indices and positions, flight times, and invalid values. Supply a model path
to also test actual ONNX inference and repeated calls with identical inputs.
`o2-test-focal-focal-sim-param` checks runtime configuration.

The integration test runs Geant4 with replacement disabled/enabled and checks
projected hit positions, unique IDs, energy totals, timing, attribution, retained
ECAL deposits, and HCAL absorber suppression:

```sh
FOCAL_TEST_PYTHON=python3 bash fastsimulation/test/runDetectorSmokeTest.sh MODEL.onnx OUTPUT_DIRECTORY
# Optional lifecycle check:
FOCAL_TEST_EVENTS=2 FOCAL_TEST_PRIMARIES=2 FOCAL_TEST_PYTHON=python3 \
  bash fastsimulation/test/runDetectorSmokeTest.sh MODEL.onnx OUTPUT_DIRECTORY
```

The selected Python needs `uproot`, `awkward`, and `numpy`. If using an external
Python environment, avoid inheriting O2's incompatible `PYTHONHOME/PYTHONPATH`
(e.g. use a wrapper executing that interpreter with `-E`).

For standalone inference with the same fitted training scaler:

```sh
o2-focal-hcal-fastsim-example MODEL.onnx
```

