@echo off
rem Flash the released DashPal 4.0 XIAO firmware onto the Seeed XIAO ESP32-S3 (Windows).
rem   flash.bat COM7
rem One image serves every buzzer: device.buzzer_type picks passive tones (default) or active rhythms.
rem Make the image first with tools/release_firmware.py (README.md). The vision board is flashed
rem separately (firmware/we2/README.md).
rem Needs esptool (pip install esptool).  Hold BOOT while plugging the USB cable if the board
rem does not enter the bootloader by itself; press RESET afterwards if it does not reboot.
setlocal
if "%~1"=="" (echo usage: flash.bat COMx & exit /b 1)
if not "%~2"=="" (echo usage: flash.bat COMx & exit /b 1)
set BIN=%~dp0..\release\dms_xiao_esp32s3_sense_merged.bin
if not exist "%BIN%" (echo missing %BIN% - run tools\release_firmware.py first, see README.md & exit /b 1)
python -m esptool --chip esp32s3 --port %1 --baud 921600 --before default_reset --after hard_reset ^
    write_flash --flash_mode dio --flash_freq 80m --flash_size 8MB 0x0 "%BIN%"
if errorlevel 1 (echo flashing failed & exit /b 1)
echo done: the merged image (bootloader + partition table + app) is flashed
echo the storage partition (settings, trip logs) was left as it was; the image's padding erased NVS, so every phone pairs again
echo and the re-aim flag and the stored mount orientation start fresh.
echo next: python tools\dms_device.py monitor   - boot log, then the live lines; docs\BRINGUP.md
endlocal
