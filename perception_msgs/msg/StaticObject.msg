# coordinate 枚举值
uint8 COORDINATE_UNKNOWN=0
uint8 COORDINATE_WORLD=1
uint8 COORDINATE_ODOM=2
uint8 COORDINATE_EGO=3

# traversability 枚举值
uint8 TRAVERSABLE=0
uint8 NOT_TRAVERSABLE=1

uint32 id
uint32 class_id
float32 confidence
uint8 coordinate
geometry_msgs/Point position
float64 orientation
geometry_msgs/Vector3 scale
Vec2[] polygon
uint8 traversability
