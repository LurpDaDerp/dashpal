/* The aiming picture's source for the Bluetooth view (docs/BLE_PROTOCOL.md section 3.5): the vision board (WE2) makes the
 * grey 4:3 JPEG with its hardware encoder and sends it in VIEW chunks; the link task reassembles it (we2_link.h) and
 * hands it to ble_gatt_view_offer together with the AIM record of the very frame the picture shows. This replaces the
 * old camera-frame encoder (view_jpeg.c): the XIAO has no camera any more.
 *
 * ble_gatt.c uses three calls: view_relay_init at Bluetooth start, view_relay_ready for the view core's encoder gate
 * (the WE2 said it can make pictures), view_relay_wipe at every stop (the link task then wipes the reassembler and the
 * stream decoder; ble_view zeroes its own image buffer).
 *
 * view_relay_aim turns a FRAME's aiming inputs into the AIM record (dms_aim.c, the aim.* settings), in the picture's own
 * coordinates: the FRAME's landmark box, eye distance and head angles are in the WE2's virtual upright image, which is
 * the image the picture is made from (LINK_PROTOCOL.md "FRAME conventions"), so the hint's left / right / top / bottom
 * name the picture as sent. No value of it is logged.
 *
 * Pure C (no ESP-IDF): tests/test_xiao_link.py runs it on the host. */
#ifndef VIEW_RELAY_H
#define VIEW_RELAY_H

#include <stdbool.h>
#include <stdint.h>

#include "ble_view.h"
#include "dms_config_gen.h"
#include "dp_link.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 0 (nothing to allocate: the reassembler lives in the link task) */
int view_relay_init(void);
/* true while the vision board is up and offers pictures (its HELLO capability bit) */
bool view_relay_ready(void);
void view_relay_set_ready(bool ready);
/* the Bluetooth view stopped (any stop): ask the link task to wipe every picture buffer */
void view_relay_wipe(void);
/* the link task: 1 once per wipe request since the last call */
int view_relay_take_wipe(void);

/* The AIM record of a FRAME (seq = frame_id & 0xff). mirrored: vehicle.camera_mirrored or the FRAME's mirrored bit. */
void view_relay_aim(const dp_frame_t *f, const dms_config_t *cfg, ble_view_aim_t *a);

#ifdef __cplusplus
}
#endif
#endif
