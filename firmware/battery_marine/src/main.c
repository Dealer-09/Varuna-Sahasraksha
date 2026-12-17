/*
 * Varuna Sahasraksha — Marine Battery-EPS Zephyr Firmware
 * Heater-free BMS CANopen Node 0x04 polling loop (MAX17205/INA226/TMP101).
 */

#include <zephyr/kernel.h>
#include <zephyr/logging/log.h>
#include <canopennode.h>
#include "board_sensors.h"
#include "varuna_bms_node.h"

LOG_MODULE_REGISTER(varuna_battery_marine, CONFIG_LOG_DEFAULT_LEVEL);

#if !IS_ENABLED(CONFIG_VARUNA_MARINE_NO_HEATER)
#error "Varuna marine battery hardware stripped heaters; CONFIG_VARUNA_MARINE_NO_HEATER must stay enabled."
#endif

int main(void)
{
	int err;
	uint8_t node_id = varuna_get_node_id();

#ifndef STM32F091xC
	if (node_id == VARUNA_DEFAULT_NODE_ID) {
		node_id = (uint8_t)CONFIG_VARUNA_BATTERY_NODE_ID;
	}
#endif

	LOG_INF("Varuna marine battery-eps starting (CANopen Node 0x%02x, no-heater mode)", node_id);
	varuna_fix_pdo_cob_ids(node_id);

	err = board_sensors_init();
	if (err) {
		LOG_ERR("board_sensors_init failed (%d)", err);
		return err;
	}

	canopennode_init(node_id);

	while (1) {
		board_sensors_fill_od();
		k_msleep(100);
	}

	return 0;
}
