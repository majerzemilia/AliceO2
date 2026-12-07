// Copyright 2019-2026 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// Distributed under the GNU General Public License v3 (GPL Version 3).

#include "FOCALSimulation/FOCALSimParam.h"
#include <iostream>
#include <stdexcept>

int main()
{
  try {
    const auto& config = o2::focal::FOCALSimParam::Instance();
    if (config.useHcalFastSim || !config.hcalModelPath.empty()) {
      throw std::runtime_error("HCAL replacement must default to disabled");
    }
    o2::conf::ConfigurableParam::updateFromString(
      "FOCALSimParam.useHcalFastSim=true;FOCALSimParam.hcalModelPath=dummy.onnx;"
      "FOCALSimParam.noiseSeed=42");
    if (!config.useHcalFastSim || config.hcalModelPath != "dummy.onnx" ||
        config.noiseSeed != 42) {
      throw std::runtime_error("HCAL replacement configuration was not applied");
    }
    std::cout << "FoCal simulation configuration checks passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
