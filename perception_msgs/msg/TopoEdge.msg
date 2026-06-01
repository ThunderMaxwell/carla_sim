# edge_type 枚举值
uint8 EDGE_CURB=0
uint8 EDGE_SIDEWALK=1
uint8 EDGE_CROSSWALK=2
uint8 EDGE_CONNECTION=3

uint32 id
uint32 from_node_id
uint32 to_node_id
uint8 edge_type
float32 length
float32 cost
