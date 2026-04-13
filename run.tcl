open_project -reset u280_4

set_top bert_base_top

add_files top.cpp
add_files embedding_stream.cpp
add_files attention_stream.cpp
add_files add_norm_stream.cpp
add_files ffn_stream.cpp
add_files bert_model.h
open_solution -reset "solution1" -flow_target vitis

set_part {xcu280-fsvh2892-2L-e}
create_clock -period 4 -name default

csynth_design

export_design -format xo -output bert_base_top2.xo

exit
