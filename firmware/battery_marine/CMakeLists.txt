cmake_minimum_required(VERSION 3.20.0)

# Varuna Sahasraksha marine battery-eps firmware (heater-free BMS CANopen Node 0x04).
if(DEFINED VARUNA_CANOPEN_MODULES)
  set(ZEPHYR_EXTRA_MODULES "${VARUNA_CANOPEN_MODULES}")
endif()

find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(varuna_battery_marine)

target_include_directories(app PRIVATE include)
target_sources(app PRIVATE src/main.c)
