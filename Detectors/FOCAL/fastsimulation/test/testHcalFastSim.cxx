// Copyright 2019-2020 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

#include "FOCALFastSimulation/HcalFastSim.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace o2::focal::fastsim;

void require(bool condition)
{
  if (!condition) {
    throw std::runtime_error("HCAL fast simulation check failed");
  }
}

template <typename F>
void requireInvalid(F function)
{
  try {
    function();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("Expected invalid_argument");
}

int main(int argc, char** argv)
{
  try {
    // Reference values from the supplied fitted scaler, not identity scaling.
    const auto fitted = prepareConditions({std::expm1(1.f), 4.f, 0.f}, Config{});
    require(std::abs(fitted[0] - 0.12419057f) < 1.e-6f);
    require(std::abs(fitted[1] - 0.35689398f) < 1.e-6f);
    require(fitted[2] == 0.5f && fitted[3] == 1.f);
    const auto rotated = prepareConditions({std::expm1(1.f), 4.f, -1.57079632679f}, Config{});
    require(std::abs(rotated[2]) < 1.e-6f && std::abs(rotated[3] - 0.5f) < 1.e-6f);
    Config config;
    config.conditionScale = {2.f, 3.f, 4.f, 5.f};
    config.conditionOffset = {1.f, 2.f, 3.f, 4.f};
    auto conditions = prepareConditions({std::expm1(1.f), 2.f, 0.f}, config);
    require(std::abs(conditions[0] - 3.f) < 1.e-5f);
    require(conditions[1] == 8.f && conditions[2] == 3.f && conditions[3] == 9.f);
    requireInvalid([&] { prepareConditions({-1.f, 0.f, 0.f}, config); });
    requireInvalid([&] { prepareConditions({1.f, std::numeric_limits<float>::infinity(), 0.f}, config); });
    config.conditionScale[0] = std::numeric_limits<float>::quiet_NaN();
    requireInvalid([&] { prepareConditions({1.f, 0.f, 0.f}, config); });
    Projection response{};
    response.at(2, 5) = 7.f;
    require(response.energy[2 * 71 + 5] == 7.f);
    require(response.at(5, 2) == 0.f);
    response.at(62, 70) = 9.f;
    require(response.energy.back() == 9.f);
    bool rejectedIndex = false;
    try {
      response.at(63, 0);
    } catch (const std::out_of_range&) {
      rejectedIndex = true;
    }
    require(rejectedIndex);
    require(std::abs(decodeResponse(std::log1p(2.f), 1.e7f) - 2.e7f) < 10.f);
    requireInvalid([] { decodeResponse(1000.f, 1.e7f); });
    requireInvalid([] { decodeResponse(-1.f, 1.e7f); });
    requireInvalid([] { decodeResponse(1.f, -1.f); });
    const auto firstCell = projectionPosition(0, 0);
    const auto lastCell = projectionPosition(62, 70);
    require(std::abs(firstCell[0] + 49.7f) < 1.e-4f);
    require(std::abs(firstCell[1] + 49.375f) < 1.e-4f);
    require(std::abs(lastCell[0] - 49.5f) < 1.e-4f);
    require(std::abs(lastCell[1] - 48.625f) < 1.e-4f);
    require(firstCell[2] > 717.8f && firstCell[2] < 717.81f);
    require(std::abs(projectionPosition(2, 5)[0] - (-46.5f)) < 1.e-4f);
    require(std::abs(projectionPosition(2, 5)[1] - (-42.375f)) < 1.e-4f);
    const double lightTime = projectionTimeNS(100., 100., 0., 0.);
    require(std::abs(lightTime - firstCell[2] / 29.9792458) < 1.e-5);
    require(std::abs(projectionTimeNS(100., 50., 0., 0.) - 2 * lightTime) < 1.e-5);
    require(std::abs(projectionTimeNS(100., 100., 0., 2.e-9) - lightTime - 2.) < 1.e-5);
    requireInvalid([] { projectionTimeNS(100., 0., 0., 0.); });
    if (argc == 2) {
      Model model(argv[1]);
      Noise noise{};
      const Particle particle{100.f, 4.f, 0.f};
      auto first = model.generate(particle, noise);
      auto second = model.generate(particle, noise);
      require(first.energy == second.energy);
      for (auto energy : first.energy) {
        require(std::isfinite(energy) && energy >= 0.f);
      }
      noise[0] = std::numeric_limits<float>::quiet_NaN();
      requireInvalid([&] { model.generate(particle, noise); });
    }
    std::cout << "HCAL fast simulation checks passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
