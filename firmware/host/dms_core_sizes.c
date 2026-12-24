/* Host-only helper for tests/test_aim.py: the size of the 3.x settings struct that firmware 4.0 keeps (dms_config_gen.h).
 * The 3.x engine source that used to define it is gone; the firmware itself never needs it. */
#include <stddef.h>
#include "dms_config_gen.h"

size_t dms_config_sizeof(void) { return sizeof(dms_config_t); }
