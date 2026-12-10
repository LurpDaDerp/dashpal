/* DASHPAL_DEV_SILENT: the development build in which the buzzer pin is never configured or driven (main/Kconfig.projbuild,
 * CONFIG_DASHPAL_DEV_SILENT; build with sdkconfig.dev_silent, README "Development build without the buzzer").  Every
 * sound is still selected, played by the players and logged (sound_log.h) with outcome=dev-silent.  Host builds pass
 * -DCONFIG_DASHPAL_DEV_SILENT=1 to get the same code. */
#ifndef DEV_SILENT_H
#define DEV_SILENT_H
#if defined(__has_include)
#if __has_include("sdkconfig.h")
#include "sdkconfig.h"
#endif
#endif
#if defined(CONFIG_DASHPAL_DEV_SILENT) && CONFIG_DASHPAL_DEV_SILENT
#define DASHPAL_DEV_SILENT 1
#else
#define DASHPAL_DEV_SILENT 0
#endif
#endif
