// Copyright 2019-2026 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// Distributed under the GNU General Public License v3 (GPL Version 3).

#ifndef ALICEO2_FOCAL_HCALSCALERPARAMETERS_H
#define ALICEO2_FOCAL_HCALSCALERPARAMETERS_H

#include <array>
#include <cstddef>

namespace o2::focal::fastsim
{
inline constexpr std::size_t ConditionsSize = 4;

// Fitted training MinMaxScaler coefficients, supplied with the FoCal-H model.
// Order: log1p(momentum [GeV/c]), eta, sin(phi), cos(phi).
// sklearn's min_ is an additive offset, not the minimum of the raw data:
// scaled[i] = input[i] * scale_[i] + min_[i].
inline constexpr std::array<float, ConditionsSize> HcalConditionScale{0.13871178f, 0.35698172f, 0.5f, 0.5f};
inline constexpr std::array<float, ConditionsSize> HcalConditionMin{-0.01452121f, -1.0710329f, 0.5f, 0.5f};
} // namespace o2::focal::fastsim

#endif
