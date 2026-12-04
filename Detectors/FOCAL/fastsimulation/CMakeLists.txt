# Copyright 2019-2020 CERN and copyright holders of ALICE O2.
# See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
# All rights not expressly granted are reserved.
#
# This software is distributed under the terms of the GNU General Public
# License v3 (GPL Version 3), copied verbatim in the file "COPYING".
#
# In applying this license CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization
# or submit itself to any jurisdiction.

o2_add_library(FOCALFastSimulation
    SOURCES src/HcalFastSim.cxx
    PUBLIC_LINK_LIBRARIES onnxruntime::onnxruntime)

o2_add_executable(hcal-fastsim-example
    SOURCES examples/runHcalFastSim.cxx
    PUBLIC_LINK_LIBRARIES O2::FOCALFastSimulation
    COMPONENT_NAME focal)

o2_add_test(hcal-fastsim
    SOURCES test/testHcalFastSim.cxx
    PUBLIC_LINK_LIBRARIES O2::FOCALFastSimulation
    COMPONENT_NAME focal
    NO_BOOST_TEST)
