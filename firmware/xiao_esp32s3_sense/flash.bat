@echo off
rem Flash the released driver-monitor firmware onto a Seeed XIAO ESP32S3 Sense (Windows).
rem   flash.bat COM7            the active (KY-012) buzzer firmware
rem   flash.bat COM7 passive    the passive-buzzer variant (PERIPHERALS.md)
rem Needs esptool (pip install esptool).  Hold BOOT while plugging the USB cable if the board
rem does not enter the bootloader by itself; press RESET afterwards if it does not reboot.
setlocal
if "%~1"=="" (echo usage: flash.bat COMx & exit /b 1)
set BIN=%~dp0..\release\dms_xiao_esp32s3_sense_merged.bin
if /i "%~2"=="passive" set BIN=%~dp0..\release\dms_xiao_esp32s3_sense_passive_merged.bin
if not "%~2"=="" if /i not "%~2"=="passive" if /i not "%~2"=="active" (echo usage: flash.bat COMx [active^|passive] & exit /b 1)
if not exist "%BIN%" (echo missing %BIN% & exit /b 1)
python -m esptool --chip esp32s3 --port %1 --baud 921600 --before default_reset --after hard_reset ^
    write_flash --flash_mode dio --flash_freq 80m --flash_size 8MB 0x0 "%BIN%"
if errorlevel 1 (echo flashing failed & exit /b 1)
echo done: the merged image (bootloader + partition table + app + models) is flashed
echo the storage partition (settings, logs, clips) was left as it was.
echo next: python tools\dms_device.py set driver_side RHD   - only if needed, see README.md section 4
endlocal
