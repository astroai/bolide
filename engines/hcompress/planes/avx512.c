#ifdef __x86_64__
#pragma GCC target("avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512bitalg,gfni,bmi,bmi2,lzcnt,popcnt")
#define BOXES hcompress_boxes_avx512
#include "decode.h"
#endif
