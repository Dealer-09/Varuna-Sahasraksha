#ifndef VARUNA_BMS_NODE_H
#define VARUNA_BMS_NODE_H

/*
 * Varuna Sahasraksha — Marine Battery-EPS CANopen Node Helpers
 * Target MCU: NXP MCXN947VKLT (100-HLQFP) matching hardware/varuna-battery-eps.
 */

#include <stdint.h>
#include <CANopen.h>
#include <OD.h>

#define VARUNA_DEFAULT_NODE_ID 0x04

static inline uint8_t varuna_get_node_id(void)
{
#ifdef CONFIG_VARUNA_BATTERY_NODE_ID
	return (uint8_t)CONFIG_VARUNA_BATTERY_NODE_ID;
#else
	return (uint8_t)VARUNA_DEFAULT_NODE_ID;
#endif
}

static inline void varuna_fix_pdo_cob_ids(uint8_t node_id)
{
	uint32_t cob_id;
	OD_entry_t *entry;
#if OD_CNT_RPDO > 0
	for (int i = 0; i < OD_CNT_RPDO; i++) {
		entry = OD_find(OD, 0x1400 + i);
		if (!entry) {
			continue;
		}
		OD_get_u32(entry, 1, &cob_id, true);
		if (cob_id == 0x200U + (0x100U * (i % 4))) {
			OD_set_u32(entry, 1, cob_id + node_id + (i / 4), true);
		}
	}
#endif
#if OD_CNT_TPDO > 0
	for (int i = 0; i < OD_CNT_TPDO; i++) {
		entry = OD_find(OD, 0x1800 + i);
		if (!entry) {
			continue;
		}
		OD_get_u32(entry, 1, &cob_id, true);
		if (cob_id == 0x180U + (0x100U * (i % 4))) {
			OD_set_u32(entry, 1, cob_id + node_id + (i / 4), true);
		}
	}
#endif
}

#endif
