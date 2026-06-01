cmake_minimum_required(VERSION 3.8)
project(perception_msgs)

find_package(ament_cmake REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Vec2.msg"
  "msg/SensorTimeStamp.msg"
  "msg/PredictionPoint.msg"
  "msg/DynamicSafetyArea.msg"
  "msg/DynamicObject.msg"
  "msg/DynamicObjects.msg"
  "msg/StaticObject.msg"
  "msg/StaticObjects.msg"
  "msg/VectorLine.msg"
  "msg/TopoNode.msg"
  "msg/TopoEdge.msg"
  "msg/TopoGraph.msg"
  "msg/RoadStructure.msg"
  DEPENDENCIES std_msgs geometry_msgs
)

ament_package()
