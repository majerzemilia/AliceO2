// Copyright 2019-2026 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// Distributed under the GNU General Public License v3 (GPL Version 3).

#ifndef ALICEO2_FOCAL_SIMPARAM_H
#define ALICEO2_FOCAL_SIMPARAM_H

#include <string>
#include "CommonUtils/ConfigurableParam.h"
#include "CommonUtils/ConfigurableParamHelper.h"

namespace o2::focal
{
/// Replace HCAL response and transport using the fitted training scaler.
struct FOCALSimParam : public o2::conf::ConfigurableParamHelper<FOCALSimParam> {
  bool useHcalFastSim = false;
  std::string hcalModelPath = "";
  unsigned int noiseSeed = 1234;

  O2ParamDef(FOCALSimParam, "FOCALSimParam");
};
} // namespace o2::focal

#endif
