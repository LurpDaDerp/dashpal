/* The camera's re-aim flag and its severity (aim_flag.h).  Pure C99. */
#include "aim_flag.h"

void aim_flag_init(aim_flag_t *f, int stored)
{
    const int lv = stored & 0x0F;
    f->needed = stored ? 1 : 0;
    if (!stored) f->level = 0;
    else if ((stored & ~0x0F) == AIM_FLAG_STORED_LEVEL && lv >= 1 && lv <= 3) f->level = (uint8_t)lv;
    else f->level = AIM_FLAG_LEVEL_UNKNOWN;   /* 1 from firmware before the levels (or a byte this firmware does not know) */
    f->last_state = 0;
}

uint8_t aim_flag_stored(const aim_flag_t *f)
{
    if (!f->needed) return 0;
    return (uint8_t)(AIM_FLAG_STORED_LEVEL | (f->level >= 1 && f->level <= 3 ? f->level : AIM_FLAG_LEVEL_UNKNOWN));
}

int aim_flag_update(aim_flag_t *f, int engine_state, int engine_level, int stream_ended)
{
    const uint8_t before = f->needed, before_level = f->level;
    const int lv_ok = engine_level >= 1 && engine_level <= 3;
    if (engine_state >= 0) {
        if (engine_state != f->last_state) {
            if (engine_state == 2) {                    /* CAMERA_AIM: the camera needs re-aiming */
                f->needed = 1;
                f->level = (uint8_t)(lv_ok ? engine_level : AIM_FLAG_LEVEL_UNKNOWN);
            } else if (engine_state == 1) {             /* placed well enough */
                f->needed = 0;
            }
        } else if (engine_state == 2 && f->needed && lv_ok) {
            f->level = (uint8_t)engine_level;           /* the watch's severity follows while it stays raised */
        }
        f->last_state = (int8_t)engine_state;
    }
    if (stream_ended) f->needed = 0;   /* the driver has looked at the picture */
    if (!f->needed) f->level = 0;
    return f->needed != before || f->level != before_level;
}
