// Copyright 2019-2026 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// Distributed under the GNU General Public License v3 (GPL Version 3).

#include "FOCALSimulation/Detector.h"
#include "FOCALSimulation/FOCALSimParam.h"

#ifdef FOCAL_FASTSIM_ONNX
#include "FOCALFastSimulation/HcalFastSim.h"
#include "DetectorsBase/Stack.h"
#include "SimulationDataFormat/TrackReference.h"
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#endif

using namespace o2::focal;

struct Detector::HcalFastSimState {
#ifdef FOCAL_FASTSIM_ONNX
  fastsim::Model model;
  std::mt19937 rng;
  std::normal_distribution<float> normal{0.f, 1.f};
  fastsim::Projection response;
  bool hasResponse = false;
  bool replacingPrimary = false;
  unsigned int stoppedTracks = 0;
  unsigned int stoppedInAbsorber = 0;

  HcalFastSimState(const FOCALSimParam& config) : model(config.hcalModelPath), rng(config.noiseSeed) {}
#endif
};

void Detector::initializeHcalFastSim()
{
  const auto& fastSimConfig = FOCALSimParam::Instance();
  if (fastSimConfig.useHcalFastSim) {
#ifdef FOCAL_FASTSIM_ONNX
    if (fastSimConfig.hcalModelPath.empty()) {
      LOG(fatal) << "FOCALSimParam.hcalModelPath is required when useHcalFastSim=true";
    }
    LOG(info) << "FoCal-H ONNX HCAL replacement enabled with fitted training scaler; leakage/backscatter and ECAL-HCAL correlations are omitted";
#else
    LOG(fatal) << "FoCal-H fast simulation requested but O2 was built without ONNX Runtime";
#endif
  }
}

void Detector::resetHcalFastSim()
{
#ifdef FOCAL_FASTSIM_ONNX
  if (mHcalFastSim) {
    mHcalFastSim->hasResponse = false;
    mHcalFastSim->replacingPrimary = false;
  }
#endif
}

void Detector::runHcalFastSim()
{
  const auto& config = FOCALSimParam::Instance();
  if (!config.useHcalFastSim) {
    return;
  }
#ifdef FOCAL_FASTSIM_ONNX
  try {
    // Construct lazily in the transport worker, not before workers are forked.
    // The detector copy constructor deliberately leaves this state empty.
    if (!mHcalFastSim) {
      mHcalFastSim = std::make_shared<HcalFastSimState>(config);
    }
    mHcalFastSim->hasResponse = false;
    mHcalFastSim->replacingPrimary = false;
    mHcalFastSim->stoppedTracks = 0;
    mHcalFastSim->stoppedInAbsorber = 0;
    const auto* primary = fMC->GetStack()->GetCurrentTrack();
    if (!primary) {
      throw std::runtime_error("Missing primary for HCAL replacement");
    }
    // Match processTree.C: mPartEnergy was actually |p|, not total energy.
    const fastsim::Particle particle{static_cast<float>(primary->P()), static_cast<float>(primary->Eta()), static_cast<float>(primary->Phi())};
    const double timeNS = fastsim::projectionTimeNS(primary->Energy(), primary->Pz(), primary->Vz(), primary->T());
    fastsim::Noise noise;
    for (auto& value : noise) {
      value = mHcalFastSim->normal(mHcalFastSim->rng);
    }
    mHcalFastSim->response = mHcalFastSim->model.generate(particle, noise);
    // The model grid is independent of virtual geometry (62x72). Projected
    // hits use model-bin IDs and must not enter the full-transport cell cache:
    // the chosen virtual projection plane may map to the last ECAL layer.
    // Model::generate validates every energy before any hits are committed.
    mHits->reserve(mHits->size() + fastsim::NColumns * fastsim::NRows);
    auto* stack = static_cast<o2::data::Stack*>(fMC->GetStack());
    unsigned int generatedHits = 0;
    for (std::size_t col = 0; col < fastsim::NColumns; ++col) {
      for (std::size_t row = 0; row < fastsim::NRows; ++row) {
        const float energy = mHcalFastSim->response.at(col, row);
        if (energy == 0.f) {
          continue;
        }
        const auto pos = fastsim::projectionPosition(col, row);
        mHits->emplace_back(mCurrentPrimaryID, mCurrentPrimaryID, col * fastsim::NRows + row,
                            Hit::Subsystem_t::HCAL, primary->Energy(), math_utils::Point3D<float>(pos[0], pos[1], pos[2]), timeNS, energy);
        // Hit's current constructor does not assign its primary argument.
        mHits->back().setPrimary(mCurrentPrimaryID);
        stack->addHit(GetDetId());
        ++generatedHits;
      }
    }
    if (generatedHits) {
      const auto z = fastsim::projectionPosition(0, 0)[2];
      const auto dz = z - primary->Vz();
      const auto length = dz * primary->P() / primary->Pz();
      // Synthetic reference to the primary's straight-line plane crossing.
      o2::TrackReference ref(primary->Vx() + dz * primary->Px() / primary->Pz(),
                             primary->Vy() + dz * primary->Py() / primary->Pz(), z,
                             primary->Px(), primary->Py(), primary->Pz(), length,
                             timeNS * 1.e-9, mCurrentPrimaryID, GetDetId());
      stack->addTrackReference(ref);
    }
    mHcalFastSim->hasResponse = true;
    mHcalFastSim->replacingPrimary = true;
    LOG(info) << "FoCal-H ONNX primary=" << mCurrentPrimaryID
              << " (p,eta,phi)=(" << particle.momentum << "," << particle.eta << "," << particle.phi
              << ") projection=63x71 generatedHits=" << generatedHits << " sumEnergyEV="
              << std::accumulate(mHcalFastSim->response.energy.begin(), mHcalFastSim->response.energy.end(), 0.)
              << " timeNS=" << timeNS;
  } catch (const std::exception& error) {
    LOG(fatal) << "FoCal-H ONNX inference failed: " << error.what();
  }
#else
  LOG(fatal) << "FoCal-H fast simulation requested but O2 was built without ONNX Runtime";
#endif
}

bool Detector::stopHcalFastSimTrack()
{
#ifdef FOCAL_FASTSIM_ONNX
  if (mHcalFastSim && mHcalFastSim->replacingPrimary) {
    // BeginPrimary/FinishPrimary bracket the primary and its entire cascade.
    // Registered HCAL volumes include copper, not just scintillator. Identify
    // the actual geometry subtree rather than a z cut through the last ECAL.
    const std::string_view path{fMC->CurrentVolPath()};
    if (path.find("/HCAL_") != std::string_view::npos) {
      ++mHcalFastSim->stoppedTracks;
      mHcalFastSim->stoppedInAbsorber += fMC->CurrentMedium() != mMedSensHCal;
      fMC->StopTrack();
      return true;
    }
  }
#endif
  return false;
}

void Detector::finishHcalFastSimPrimary()
{
#ifdef FOCAL_FASTSIM_ONNX
  if (mHcalFastSim && mHcalFastSim->replacingPrimary) {
    LOG(info) << "FoCal-H replacement primary=" << mCurrentPrimaryID
              << " stoppedTracks=" << mHcalFastSim->stoppedTracks
              << " stoppedInAbsorber=" << mHcalFastSim->stoppedInAbsorber;
    mHcalFastSim->replacingPrimary = false;
  }
#endif
}

const fastsim::Projection* Detector::getHcalFastSimResponse() const
{
#ifdef FOCAL_FASTSIM_ONNX
  return mHcalFastSim && mHcalFastSim->hasResponse ? &mHcalFastSim->response : nullptr;
#else
  return nullptr;
#endif
}
