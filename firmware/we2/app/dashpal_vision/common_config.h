/*
 * dashpal_vision: flash layout, the one source of the model flash offsets (the firmware track owns the memory map).
 *
 * The firmware image (bootloaders + this app, made by we2_image_gen_local) lives in the first 2 MiB of the 16 MiB QSPI
 * flash (the app itself must stay under 1 MiB, SDK FAQ). Models are flashed separately by xmodem at 4 KiB-aligned offsets
 * from 0x200000 and run in place through the XIP window at BASE_ADDR_FLASH1_R_ALIAS (0x3A000000).
 *
 *   0x000000 - 0x1FFFFF   firmware image (output.img)
 *   0x200000 - 0x27FFFF   face detector, Vela-compiled (slot 512 KiB)
 *   0x280000 - 0x3FFFFF   landmark model, Vela-compiled (slot 1.5 MiB)
 *   0x400000 - 0x4FFFFF   gaze graph A (slot 1 MiB)
 *   0x500000 - 0x5FFFFF   gaze graph B (slot 1 MiB)
 *
 * tools/we2/gen_models_info.py reads these values and writes them into dpv_models_info.h (which the firmware reads) and
 * build/flash_plan.json (which flash.sh reads). The model manifests carry the same values: T1's models_manifest.json
 * copies them ("flash_offset", "flash_slot_bytes"); gen_models_info.py fails the build if a manifest value differs, if a
 * model does not fit its slot, or if slots overlap. To move a model: change it here first, then rebuild the manifest.
 */
#ifndef DASHPAL_VISION_COMMON_CONFIG_H
#define DASHPAL_VISION_COMMON_CONFIG_H

#define DPV_FLASH_OFF_DET 0x200000u
#define DPV_FLASH_OFF_LMK 0x280000u
#define DPV_FLASH_OFF_GAZE_A 0x400000u
#define DPV_FLASH_OFF_GAZE_B 0x500000u

#define DPV_FLASH_SLOT_DET (0x080000u)
#define DPV_FLASH_SLOT_LMK (0x180000u)
#define DPV_FLASH_SLOT_GAZE (0x100000u)

#define DPV_XIP_BASE 0x3A000000u   /* BASE_ADDR_FLASH1_R_ALIAS (WE2_device_addr.h) */

#endif /* DASHPAL_VISION_COMMON_CONFIG_H */
