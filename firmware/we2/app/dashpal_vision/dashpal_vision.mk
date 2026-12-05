##
# dashpal_vision: DashPal 4.0 WE2 scenario app (built with APP_TYPE=dashpal_vision; see firmware/we2/tools/build.sh).
# Starts from the SDK's tflm_fd_fm app make file: bare metal, TrustZone secure only, 400 MHz PLL, OV5647 in-app driver.
##
override SCENARIO_APP_SUPPORT_LIST := $(APP_TYPE)

APPL_DEFINES += -DDASHPAL_VISION
APPL_DEFINES += -Daudvidpre_ret_pll400_timer1 -DIP_xdma
APPL_DEFINES += -DEVT_DATAPATH

# the SDK camera apps compile the datapath event handler; kept for the sensor datapath library's references
EVENTHANDLER_SUPPORT = event_handler
EVENTHANDLER_SUPPORT_LIST += evt_datapath

##
# libraries (source in ~/library/{name}/, otherwise prebuilt):
#   pwrmgmt (clocks, PMU), sensordp (camera datapath), tpgdp (memory-to-memory JPEG), spi_eeprom (flash XIP),
#   tflmtag2412_u55tag2411 (TFLM + Ethos-U driver 24.11), hxevent (event handler used by evt_datapath)
##
LIB_SEL = pwrmgmt sensordp tpgdp spi_eeprom tflmtag2412_u55tag2411 hxevent
MID_SEL =

override OS_SEL:=
override TRUSTZONE := y
override TRUSTZONE_TYPE := security
override TRUSTZONE_FW_TYPE := 1
override CIS_SEL := HM_COMMON
override EPII_USECASE_SEL := drv_user_defined

CIS_SUPPORT_INAPP = cis_sensor
CIS_SUPPORT_INAPP_MODEL = cis_ov5647

ifeq ($(strip $(TOOLCHAIN)), arm)
$(error dashpal_vision is built with the GNU toolchain only (no .sct scatter file))
else
override LINKER_SCRIPT_FILE := $(SCENARIO_APP_ROOT)/$(APP_TYPE)/dashpal_vision.ld
endif

##
# Shared C libraries that live outside the app folder (the app folder itself is a symlink in the SDK tree):
#   firmware/we2/mpgraph (MediaPipe graph and measurements) and firmware/common/dp_link (link codec).
# They are reached through the symlink with "..", so their paths stay under EPII_ROOT (the SDK's object rules need that)
# and their objects land under the SDK's obj_* folder.
##
DPV_APP_DIR := $(SCENARIO_APP_ROOT)/$(APP_TYPE)
DPV_MPG_DIR := $(DPV_APP_DIR)/../../mpgraph
DPV_DPL_DIR := $(DPV_APP_DIR)/../../../common/dp_link
USE_APP_MAIN_MK = y
APPL_APP_CSRCS = $(wildcard $(DPV_MPG_DIR)/src/*.c) $(DPV_DPL_DIR)/dp_link.c
APPL_APP_INCDIRS = $(DPV_MPG_DIR)/include $(DPV_DPL_DIR)

DRIVERS_IP_LIST		?= 2x2 \
					5x5 \
					uart spi \
					i3c_mst isp \
					iic \
					mb \
					scu \
					timer \
					watchdog \
					rtc	\
					cdm \
					edm \
					jpeg \
					xdma \
					dp \
					inp \
					tpg \
					inp1bitparser \
					sensorctrl \
					gpio \
					i2s \
					pdm \
					i3c_slv \
					vad \
					swreg_aon \
					swreg_lsc \
					dma \
					ppc \
					pmu \
					mpc  \
					hxautoi2c_mst \
					csirx \
					csitx \
					adcc \
					pwm \
					inpovparser \
					adcc_hv  \
					u55

DRIVERS_IP_INSTANCE  ?= RTC0 \
						RTC1 \
						RTC2 \
						TIMER0 \
						TIMER1 \
						TIMER2 \
						TIMER3 \
						TIMER4 \
						TIMER5 \
						WDT0 \
						WDT1 \
						DMA0 \
						DMA1 \
						DMA2 \
						DMA3 \
						UART0 \
						UART1 \
						UART2 \
						IIC_HOST_SENSOR \
						IIC_HOST \
						IIC_HOST_MIPI \
						SSPI_HOST \
						QSPI_HOST \
						OSPI_HOST \
						SSPI_SLAVE \
						GPIO_G0 \
						GPIO_G1 \
						GPIO_G2 \
						GPIO_G3 \
						SB_GPIO \
						AON_GPIO \
						I2S_HOST \
						I2S_SLAVE \
						IIIC_SLAVE0 \
						IIIC_SLAVE1 \
						PWM0 \
						PWM1 \
						PWM2 \
						ADCC \
						ADCC_HV

ifneq ($(IC_VER), 10)
DRIVERS_IP_INSTANCE  += TIMER6 \
						TIMER7 \
						TIMER8
endif

DRIVERS_IP_NS_INSTANCE ?=
