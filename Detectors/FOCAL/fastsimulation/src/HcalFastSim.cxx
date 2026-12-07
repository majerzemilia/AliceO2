// Copyright 2019-2026 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// Distributed under the GNU General Public License v3 (GPL Version 3).

#include "FOCALFastSimulation/HcalFastSim.h"

#if __has_include(<onnxruntime/core/session/onnxruntime_cxx_api.h>)
#include <onnxruntime/core/session/onnxruntime_cxx_api.h>
#elif __has_include(<onnxruntime/onnxruntime_cxx_api.h>)
#include <onnxruntime/onnxruntime_cxx_api.h>
#else
#include <onnxruntime_cxx_api.h>
#endif

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace o2::focal::fastsim
{
namespace
{
std::size_t index(std::size_t column, std::size_t row)
{
  if (column >= NColumns || row >= NRows) {
    throw std::out_of_range("HCAL projection index outside 63 x 71 grid");
  }
  return column * NRows + row;
}

void validateConfig(const Config& config)
{
  if (!std::isfinite(config.responseMultiplier) || config.responseMultiplier <= 0.f) {
    throw std::invalid_argument("HCAL response multiplier must be finite and positive");
  }
  for (std::size_t i = 0; i < ConditionsSize; ++i) {
    if (!std::isfinite(config.conditionScale[i]) || !std::isfinite(config.conditionOffset[i])) {
      throw std::invalid_argument("HCAL scaler coefficients must be finite");
    }
  }
}
} // namespace

float& Projection::at(std::size_t column, std::size_t row) { return energy[index(column, row)]; }
const float& Projection::at(std::size_t column, std::size_t row) const { return energy[index(column, row)]; }

std::array<float, 3> projectionPosition(std::size_t column, std::size_t row)
{
  index(column, row); // validate the training grid, independently of virtual geometry
  return {-50.5f + (column + 0.5f) * 1.6f, -50.075f + (row + 0.5f) * 1.4f, 717.801f};
}

double projectionTimeNS(double totalEnergy, double pz, double vertexZ, double vertexTime)
{
  const double distanceZ = projectionPosition(0, 0)[2] - vertexZ;
  if (!std::isfinite(totalEnergy) || totalEnergy <= 0. || !std::isfinite(pz) || pz == 0. ||
      !std::isfinite(vertexZ) || !std::isfinite(vertexTime) || distanceZ / pz < 0.) {
    throw std::invalid_argument("Cannot estimate primary flight to HCAL projection plane");
  }
  const double time = vertexTime * 1.e9 + distanceZ * (totalEnergy / pz) / 29.9792458;
  if (!std::isfinite(time)) {
    throw std::invalid_argument("Nonfinite HCAL projection time");
  }
  return time;
}

std::array<float, ConditionsSize> prepareConditions(const Particle& particle, const Config& config)
{
  validateConfig(config);
  if (!std::isfinite(particle.momentum) || particle.momentum < 0.f || !std::isfinite(particle.eta) || !std::isfinite(particle.phi)) {
    throw std::invalid_argument("HCAL particle inputs must be finite, with nonnegative momentum");
  }
  std::array<float, ConditionsSize> result{std::log1p(particle.momentum), particle.eta, std::sin(particle.phi), std::cos(particle.phi)};
  for (std::size_t i = 0; i < result.size(); ++i) {
    result[i] = result[i] * config.conditionScale[i] + config.conditionOffset[i];
    if (!std::isfinite(result[i])) {
      throw std::invalid_argument("HCAL scaled condition is not finite");
    }
  }
  return result;
}

float decodeResponse(float value, float multiplier)
{
  if (!std::isfinite(value) || value < 0.f || !std::isfinite(multiplier) || multiplier <= 0.f) {
    throw std::invalid_argument("Invalid HCAL response or multiplier");
  }
  const float result = std::expm1(value) * multiplier;
  if (!std::isfinite(result)) {
    throw std::invalid_argument("Decoded HCAL response overflow");
  }
  return result;
}

struct Model::Impl {
  Config config;
  Ort::Env environment{ORT_LOGGING_LEVEL_WARNING, "FOCALHFastSim"};
  Ort::SessionOptions options;
  Ort::Session session{nullptr};
  Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  Impl(const std::string& path, Config settings) : config(std::move(settings))
  {
    validateConfig(config);
    options.SetIntraOpNumThreads(1);
    session = Ort::Session(environment, path.c_str(), options);
    if (session.GetInputCount() != 2 || session.GetOutputCount() != 1) {
      throw std::invalid_argument("HCAL model must have two inputs and one output");
    }
    Ort::AllocatorWithDefaultOptions allocator;
    bool hasNoise = false, hasConditions = false;
    for (std::size_t i = 0; i < 2; ++i) {
      const std::string name = session.GetInputNameAllocated(i, allocator).get();
      const auto typeInfo = session.GetInputTypeInfo(i);
      const auto tensor = typeInfo.GetTensorTypeAndShapeInfo();
      const auto shape = tensor.GetShape();
      const int64_t width = name == "noise" ? NoiseSize : ConditionsSize;
      if ((name != "noise" && name != "conditions") || tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          shape.size() != 2 || (shape[0] != 1 && shape[0] >= 0) || shape[1] != width) {
        throw std::invalid_argument("HCAL input contract mismatch");
      }
      hasNoise |= name == "noise";
      hasConditions |= name == "conditions";
    }
    const auto outputType = session.GetOutputTypeInfo(0);
    const auto outputTensor = outputType.GetTensorTypeAndShapeInfo();
    const auto shape = outputTensor.GetShape();
    if (!hasNoise || !hasConditions || std::string(session.GetOutputNameAllocated(0, allocator).get()) != "generated_response" ||
        outputTensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || shape.size() != 4 ||
        (shape[0] != 1 && shape[0] >= 0) || shape[1] != NColumns || shape[2] != NRows || shape[3] != 1) {
      throw std::invalid_argument("HCAL output contract mismatch: expected [batch,63,71,1]");
    }
  }
};

Model::Model(const std::string& path, Config config) : mImpl(std::make_unique<Impl>(path, std::move(config))) {}
Model::~Model() = default;

Projection Model::generate(const Particle& particle, const Noise& noise)
{
  auto conditions = prepareConditions(particle, mImpl->config);
  auto noiseBuffer = noise;
  for (auto value : noiseBuffer) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument("HCAL noise must be finite");
    }
  }
  const std::array<int64_t, 2> noiseShape{1, NoiseSize}, conditionShape{1, ConditionsSize};
  std::array<Ort::Value, 2> inputs{
    Ort::Value::CreateTensor<float>(mImpl->memory, noiseBuffer.data(), noiseBuffer.size(), noiseShape.data(), noiseShape.size()),
    Ort::Value::CreateTensor<float>(mImpl->memory, conditions.data(), conditions.size(), conditionShape.data(), conditionShape.size())};
  const char* inputNames[] = {"noise", "conditions"};
  const char* outputNames[] = {"generated_response"};
  auto outputs = mImpl->session.Run(Ort::RunOptions{nullptr}, inputNames, inputs.data(), inputs.size(), outputNames, 1);
  if (!outputs[0].IsTensor() || outputs[0].GetTensorTypeAndShapeInfo().GetShape() != std::vector<int64_t>{1, NColumns, NRows, 1}) {
    throw std::invalid_argument("Unexpected HCAL inference output shape");
  }
  Projection response;
  const auto* values = outputs[0].GetTensorData<float>();
  for (std::size_t i = 0; i < response.energy.size(); ++i) {
    response.energy[i] = decodeResponse(values[i], mImpl->config.responseMultiplier);
  }
  return response;
}
} // namespace o2::focal::fastsim
