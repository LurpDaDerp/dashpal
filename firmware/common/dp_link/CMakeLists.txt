# ESP-IDF component for the XIAO build (add firmware/common to EXTRA_COMPONENT_DIRS). The WE2 and host builds compile dp_link.c directly.
idf_component_register(SRCS "dp_link.c" INCLUDE_DIRS ".")
