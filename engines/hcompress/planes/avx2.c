#ifdef __x86_64__
#pragma GCC target("avx2,bmi,bmi2,lzcnt,popcnt")
#define BOXES hcompress_boxes_avx2
#include "decode.h"
#endif
