#!/usr/bin/env bash
# Run in an updated O2 environment. Requires Python with uproot and awkward.
set -euo pipefail

if [[ $# != 2 ]]; then
  echo "Usage: $0 MODEL.onnx OUTPUT_DIRECTORY" >&2
  exit 1
fi
model=$(realpath "$1")
mkdir -p "$2"
output=$(realpath "$2")
python=${FOCAL_TEST_PYTHON:-python3}
"$python" -c 'import uproot, awkward'
cd "$output"

events=${FOCAL_TEST_EVENTS:-1}
primaries=${FOCAL_TEST_PRIMARIES:-1}
common="align-geom.mDetectors=none;BoxGun.number=$primaries;BoxGun.pdg=211;BoxGun.eta[0]=4;BoxGun.eta[1]=4;BoxGun.prange[0]=100;BoxGun.prange[1]=100;BoxGun.phirange[0]=0;BoxGun.phirange[1]=0"
for mode in disabled enabled; do
  mkdir -p "$mode"
  (
    cd "$mode"
    parameters="$common;FOCALSimParam.useHcalFastSim=false"
    if [[ "$mode" == enabled ]]; then
      parameters="$common;FOCALSimParam.useHcalFastSim=true;FOCALSimParam.hcalModelPath=$model"
    fi
    o2-sim-serial -n "$events" -e TGeant4 -g boxgen -m FOC \
      --detectorList ALICE2.1 --field 0 --vertexMode kNoVertex --seed 1234 \
      --configKeyValues "$parameters" -o smoke > simulation.log 2>&1
  )
done

"$python" - <<'PY'
from pathlib import Path
import awkward as ak
import numpy as np
import os
import re
import uproot

disabled_log = Path('disabled/simulation.log').read_text()
enabled_log = Path('enabled/simulation.log').read_text()
assert 'FoCal-H ONNX primary=' not in disabled_log
events = int(os.environ.get('FOCAL_TEST_EVENTS', '1'))
primaries = int(os.environ.get('FOCAL_TEST_PRIMARIES', '1'))
assert enabled_log.count('FoCal-H ONNX primary=') == events * primaries, enabled_log[-5000:]
assert 'projection=63x71' in enabled_log
summaries = re.findall(r'FoCal-H replacement primary=\d+ stoppedTracks=(\d+) stoppedInAbsorber=(\d+)', enabled_log)
assert len(summaries) == events * primaries, 'Missing HCAL transport replacement summaries'
assert sum(int(n) for n, _ in summaries) > 0, 'No HCAL tracks stopped'
assert sum(int(n) for _, n in summaries) > 0, 'Absorber transport was not suppressed'
generated = re.findall(r'generatedHits=(\d+) sumEnergyEV=([\d.eE+\-]+) timeNS=([\d.eE+\-]+)', enabled_log)
assert len(generated) == events * primaries
def hit_file(mode):
    # Serial mode writes one FairRoot sink; parallel mode uses detector files.
    return next(Path(mode).glob('*HitsFOC.root'), Path(mode) / 'smoke.root')

def focal_hits(file):
    for key in file.keys(cycle=False):
        tree = file[key]
        if hasattr(tree, 'arrays') and any(name.startswith('FOCHit') for name in tree.keys()):
            return tree.arrays(filter_name='FOCHit*', library='ak')
    raise AssertionError('Missing FoCal hit tree')

paths = [hit_file(mode) for mode in ('disabled', 'enabled')]
with uproot.open(paths[0]) as a, uproot.open(paths[1]) as b:
    left = focal_hits(a)
    right = focal_hits(b)
    assert len(left) == len(right) == events
    assert left.fields, 'Missing FoCal hit branches'
    def field(data, suffix, event):
        key = next(k for k in data.fields if k.endswith(suffix))
        return ak.to_numpy(data[key][event])
    for event in range(events):
        full_hcal = field(left, 'mSubSystem', event) == 2
        hcal = field(right, 'mSubSystem', event) == 2
        assert full_hcal.any(), 'Reference run produced no HCAL hits'
        assert (~hcal).any(), 'ECAL transport produced no hits'
        expected = generated[event * primaries:(event + 1) * primaries]
        assert hcal.sum() == sum(int(n) for n, _, _ in expected), 'Extra transported HCAL hits or missing generated hits'
        energy = field(right, 'mHitValue', event)[hcal]
        assert np.all(np.isfinite(energy)) and np.all(energy > 0)
        assert np.isclose(energy.sum(dtype=float), sum(float(s) for _, s, _ in expected), rtol=1.e-5)
        x = field(right, 'mPos.fCoordinates.fX', event)[hcal]
        y = field(right, 'mPos.fCoordinates.fY', event)[hcal]
        z = field(right, 'mPos.fCoordinates.fZ', event)[hcal]
        ids = field(right, 'mDetectorID', event)[hcal]
        assert np.all((ids >= 0) & (ids < 63 * 71))
        assert np.allclose(x, -50.5 + (ids // 71 + .5) * 1.6, atol=1.e-4)
        assert np.allclose(y, -50.075 + (ids % 71 + .5) * 1.4, atol=1.e-4)
        assert np.all((z > 717.8) & (z < 717.81))
        time = field(right, 'mTime', event)[hcal]
        assert np.allclose(time, float(expected[0][2]), rtol=1.e-5)
        primary = field(right, 'mPrimary', event)[hcal]
        track = field(right, 'mTrackID', event)[hcal]
        assert np.array_equal(primary, track), 'Generated hit attribution changed'
        assert len(np.unique(primary)) == primaries
        for p in np.unique(primary):
            assert len(np.unique(ids[primary == p])) == (primary == p).sum()
print('Geant4 HCAL replacement passed: projected hits, energy, timing, attribution, retained ECAL transport, and absorber suppression.')
PY
