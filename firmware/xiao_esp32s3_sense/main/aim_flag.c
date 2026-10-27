/* The camera's re-aim flag (aim_flag.h).  Pure C99. */
#include "aim_flag.h"

void aim_flag_init(aim_flag_t *f, int stored)
{
    f->needed = stored ? 1 : 0;
    f->last_state = 0;
}

int aim_flag_update(aim_flag_t *f, int engine_state, int stream_ended)
{
    const uint8_t before = f->needed;
    if (engine_state >= 0) {
        if (engine_state != f->last_state) {
            if (engine_state == 2) f->needed = 1;        /* CAMERA_AIM: the camera needs re-aiming */
            else if (engine_state == 1) f->needed = 0;   /* placed well enough */
        }
        f->last_state = (int8_t)engine_state;
    }
    if (stream_ended) f->needed = 0;   /* the driver has looked at the picture */
    return f->needed != before;
}
