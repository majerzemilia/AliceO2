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

#include <exception>
#include <iostream>
#include <numeric>
#include <random>

int main(int argc, char** argv)
{
  if (argc != 2) {
    std::cerr << "Usage: o2-focal-hcal-fastsim-example MODEL.onnx\n";
    return 1;
  }
  try {
    o2::focal::fastsim::Model model(argv[1]);
    // Example particle with the default fitted training scaler.
    const o2::focal::fastsim::Particle particle{100.f, 4.f, 0.f};
    std::mt19937 rng(1234);
    std::normal_distribution<float> normal(0.f, 1.f);
    o2::focal::fastsim::Noise noise;
    for (auto& value : noise) {
      value = normal(rng);
    }
    const auto response = model.generate(particle, noise);
    std::cout << "Example inputs and fitted training scaler; no physics validation.\n"
              << "Projection: 63 columns x 71 rows; summed energy: "
              << std::accumulate(response.energy.begin(), response.energy.end(), 0.) << " eV\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
