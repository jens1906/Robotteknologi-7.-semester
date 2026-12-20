// Parameters of the lidar steps (pipeline.hpp), declared on a ROS node (copied from lidar_graph); their defaults are
// the configuration in region_lidar.cpp.
#pragma once

#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

#include "rclcpp/rclcpp.hpp"

#include "region_nav/pipeline.hpp"

namespace region_nav
{

// Declares a parameter with the current value as default and writes back the value it gets. Integers go
// through int64 (the ROS parameter integer type).
template<typename Value>
void DeclareNodeParameter(rclcpp::Node & node, const std::string & name, Value & value)
{
  if constexpr (std::is_integral_v<Value> && !std::is_same_v<Value, bool>) {
    value = static_cast<Value>(node.declare_parameter(name, static_cast<int64_t>(value)));
  } else {
    value = node.declare_parameter(name, value);
  }
}

// A parameter given as a [first, second] list. A list that is too short keeps the defaults.
inline void DeclareNodeParameter(rclcpp::Node & node, const std::string & name, double & first, double & second)
{
  const auto values = node.declare_parameter(name, std::vector<double>{first, second});
  if (values.size() >= 2) {
    first = values[0];
    second = values[1];
  }
}

// All parameters of the lidar steps; the view range, farRange etc. are completed by ObstaclePipeline.
// The values given are the defaults (region_lidar.cpp: MakePipelineConfig); a parameter set on the command line or in
// a params file overrides them.
inline PipelineParams DeclarePipelineParameters(rclcpp::Node & node, PipelineParams pipelineParams)
{
  FilterParams & filterParams = pipelineParams.filter;

  // Cloud filter parameters
  // The body box is given as [x, y] lists; a list that is too short keeps the default.
  DeclareNodeParameter(node, "floorZ", filterParams.floorZ);
  DeclareNodeParameter(node, "floorSearch", filterParams.floorSearch);
  DeclareNodeParameter(node, "floorFitRange", filterParams.floorFitRange);
  DeclareNodeParameter(node, "floorMaxTilt", filterParams.floorMaxTiltDeg);
  DeclareNodeParameter(node, "floorInlierBand", filterParams.floorInlierBand);
  DeclareNodeParameter(node, "floorMinimumPoints", filterParams.floorMinimumPoints);
  DeclareNodeParameter(node, "groundHeight", filterParams.groundHeight);
  DeclareNodeParameter(node, "maxHeight", filterParams.maxHeight);
  DeclareNodeParameter(node, "bodyBoxMin", filterParams.bodyMin.x, filterParams.bodyMin.y);
  DeclareNodeParameter(node, "bodyBoxMax", filterParams.bodyMax.x, filterParams.bodyMax.y);
  DeclareNodeParameter(node, "footBoxMin", filterParams.footMin.x, filterParams.footMin.y);
  DeclareNodeParameter(node, "footBoxMax", filterParams.footMax.x, filterParams.footMax.y);
  DeclareNodeParameter(node, "footMaxHeight", filterParams.footMaxHeight);
  DeclareNodeParameter(node, "rangeMin", filterParams.rangeMin);
  DeclareNodeParameter(node, "obstacleMaxRange", filterParams.rangeMax);

  // Rolling bit grid parameters (rolling_grid.hpp)
  RollingGridParams & gridParams = pipelineParams.grid;
  DeclareNodeParameter(node, "gridCellSize", gridParams.cellSize);
  DeclareNodeParameter(node, "gridCells", gridParams.gridCells);
  DeclareNodeParameter(node, "historyWindow", gridParams.historyWindow);
  DeclareNodeParameter(node, "minCellHits", gridParams.minCellHits);
  DeclareNodeParameter(node, "minHold", gridParams.minHold);
  DeclareNodeParameter(node, "holdFactor", gridParams.holdFactor);
  DeclareNodeParameter(node, "maxHold", gridParams.maxHold);
  DeclareNodeParameter(node, "centroidRate", gridParams.centroidRate);
  DeclareNodeParameter(node, "maxUnseenClouds", gridParams.maxUnseenClouds);

  // Object graph parameters (object_graph.hpp)
  GraphParams & graphParams = pipelineParams.graph;
  DeclareNodeParameter(node, "linkDistance", graphParams.linkDistance);
  DeclareNodeParameter(node, "linkAngle", graphParams.linkAngle);
  DeclareNodeParameter(node, "maxReach", graphParams.maxReach);
  DeclareNodeParameter(node, "minObjectCells", graphParams.minObjectCells);
  DeclareNodeParameter(node, "minObjectCellsFar", graphParams.minObjectCellsFar);
  DeclareNodeParameter(node, "steadyCellHits", graphParams.steadyCellHits);
  DeclareNodeParameter(node, "wallEnterRadius", graphParams.wallEnterRadius);
  DeclareNodeParameter(node, "wallExitRadius", graphParams.wallExitRadius);
  DeclareNodeParameter(node, "segmentTolerance", graphParams.segmentTolerance);
  DeclareNodeParameter(node, "maxFillGap", graphParams.maxFillGap);
  DeclareNodeParameter(node, "minLineCells", graphParams.minLineCells);
  DeclareNodeParameter(node, "maxWallLines", graphParams.maxWallLines);
  DeclareNodeParameter(node, "wallChunk", graphParams.chunkSize);

  // Tracking parameters
  TrackerParams & trackerParams = pipelineParams.tracker;
  DeclareNodeParameter(node, "gateChi2", trackerParams.gateChi2);
  DeclareNodeParameter(node, "minimumGate", trackerParams.minimumGate);
  DeclareNodeParameter(node, "maximumGate", trackerParams.maximumGate);
  DeclareNodeParameter(node, "mergeRadius", trackerParams.mergeRadius);
  DeclareNodeParameter(node, "shapeSigmaScale", trackerParams.shapeSigmaScale);
  DeclareNodeParameter(node, "noiseAdaptRate", trackerParams.noiseAdaptRate);
  DeclareNodeParameter(node, "maxNoiseScale", trackerParams.maxNoiseScale);
  DeclareNodeParameter(node, "velocitySightings", trackerParams.velocitySightings);
  DeclareNodeParameter(node, "staticPositionNoise", trackerParams.imm.staticPositionNoise);
  DeclareNodeParameter(node, "cvAccelerationNoise", trackerParams.imm.cvAccelerationNoise);
  DeclareNodeParameter(node, "ctAccelerationNoise", trackerParams.imm.ctAccelerationNoise);
  DeclareNodeParameter(node, "ctTurnNoise", trackerParams.imm.ctTurnNoise);
  DeclareNodeParameter(node, "modeSwitchRate", trackerParams.imm.modeSwitchRate);
  DeclareNodeParameter(node, "minimumSpeed", trackerParams.minimumSpeed);
  DeclareNodeParameter(node, "staticPublishProbability", trackerParams.staticPublishProbability);
  DeclareNodeParameter(node, "unknownVelocitySigma", trackerParams.unknownVelocitySigma);
  DeclareNodeParameter(node, "minimumVelocitySigma", trackerParams.minimumVelocitySigma);
  DeclareNodeParameter(node, "staticVelocitySigma", trackerParams.staticVelocitySigma);
  DeclareNodeParameter(node, "missWindow", trackerParams.missWindow);
  DeclareNodeParameter(node, "birthExistence", trackerParams.birthExistence);
  DeclareNodeParameter(node, "maxExistence", trackerParams.maxExistence);
  DeclareNodeParameter(node, "confirmExistence", trackerParams.confirmExistence);
  DeclareNodeParameter(node, "keepExistence", trackerParams.keepExistence);
  DeclareNodeParameter(node, "deleteExistence", trackerParams.deleteExistence);
  DeclareNodeParameter(node, "detectionProbabilityNear", trackerParams.detectionProbabilityNear);
  DeclareNodeParameter(node, "detectionProbabilityFar", trackerParams.detectionProbabilityFar);
  DeclareNodeParameter(node, "detectionNearRange", trackerParams.detectionNearRange);
  DeclareNodeParameter(node, "detectionFarRange", trackerParams.detectionFarRange);
  DeclareNodeParameter(node, "falseAlarmProbability", trackerParams.falseAlarmProbability);
  DeclareNodeParameter(node, "falseAlarmPoints", trackerParams.falseAlarmPoints);
  DeclareNodeParameter(node, "occludedDetectionFactor", trackerParams.occludedDetectionFactor);
  DeclareNodeParameter(node, "occlusionMargin", trackerParams.occlusionMargin);
  DeclareNodeParameter(node, "trackTimeout", trackerParams.trackTimeout);
  DeclareNodeParameter(node, "occludedTimeout", trackerParams.occludedTimeout);
  DeclareNodeParameter(node, "maxPositionSigma", trackerParams.maxPositionSigma);
  DeclareNodeParameter(node, "lidarRangeStd", trackerParams.lidarRangeStd[0], trackerParams.lidarRangeStd[1]);

  // Cloud gate
  CloudGateParams & gateParams = pipelineParams.gate;
  DeclareNodeParameter(node, "emptyCloudFraction", gateParams.minFraction);
  DeclareNodeParameter(node, "emptyCloudPoints", gateParams.minPoints);
  DeclareNodeParameter(node, "maxSkippedClouds", gateParams.maxSkipped);
  return pipelineParams;
}

}  // namespace region_nav
