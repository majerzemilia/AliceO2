// Copyright 2019-2026 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// Distributed under the GNU General Public License v3 (GPL Version 3).

#ifndef ALICEO2_FOCAL_HCALFASTSIM_H
#define ALICEO2_FOCAL_HCALFASTSIM_H

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include "FOCALFastSimulation/HcalScalerParameters.h"

namespace o2::focal::fastsim
{
constexpr std::size_t NColumns = 63;
constexpr std::size_t NRows = 71;
constexpr std::size_t NoiseSize = 32;
using Noise = std::array<float, NoiseSize>;

/// Primary starting at (0,0,0); training uses momentum magnitude in GeV/c.
struct Particle {
  float momentum;
  float eta;
  float phi;
};

struct Config {
  std::array<float, ConditionsSize> conditionScale = HcalConditionScale;
  std::array<float, ConditionsSize> conditionOffset = HcalConditionMin;
  float responseMultiplier = 1.e7f;
};

/// Front-face energy projection in eV, in model order [column][row].
/// This is deliberately independent of the configured detector cell grid.
struct Projection {
  std::array<float, NColumns * NRows> energy{};
  float& at(std::size_t column, std::size_t row);
  const float& at(std::size_t column, std::size_t row) const;
};

std::array<float, ConditionsSize> prepareConditions(const Particle& particle, const Config& config);
float decodeResponse(float value, float multiplier);

/// Dataset bin centres in global cm; virtual projection just beyond its z cut.
std::array<float, 3> projectionPosition(std::size_t column, std::size_t row);
/// Straight flight to the projection plane: energy/pz in GeV, vertex in cm/s.
double projectionTimeNS(double totalEnergy, double pz, double vertexZ, double vertexTime);

/// One instance per simulation worker. Calls on an instance must be serialized.
/// Does not generate random numbers, create hits, or modify transport state.
class Model
{
 public:
  explicit Model(const std::string& path, Config config = {});
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  /// Caller supplies 32 standard-normal samples from its simulation RNG.
  Projection generate(const Particle& particle, const Noise& noise);

 private:
  struct Impl;
  std::unique_ptr<Impl> mImpl;
};
} // namespace o2::focal::fastsim

#endif
