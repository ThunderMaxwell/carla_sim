# coordinate 枚举值
uint8 COORDINATE_UNKNOWN=0
uint8 COORDINATE_WORLD=1
uint8 COORDINATE_ODOM=2
uint8 COORDINATE_EGO=3

std_msgs/Header header
uint64 observe_timestamp_ms
SensorTimeStamp[] sensor_timestamps
uint8 coordinate
VectorLine[] vector_lines
TopoGraph topo_graph
