#ifndef VARUNA_BMS_NODE_H
#define VARUNA_BMS_NODE_H

#include <CANopen.h>
#include <OD.h>
#ifdef STM32F091xC
#include "stm32f091xc.h"
#endif

#define VARUNA_DEFAULT_NODE_ID 0x7C

static inline uint8_t varuna_get_node_id(void)
{
	uint8_t node_id = VARUNA_DEFAULT_NODE_ID;
#ifdef STM32F091xC
	node_id = (FLASH->OBR & FLASH_OBR_DATA0_Msk) >> FLASH_OBR_DATA0_Pos;
	if (node_id == 0 || node_id > VARUNA_DEFAULT_NODE_ID) {
		node_id = VARUNA_DEFAULT_NODE_ID;
	}
#endif
	return node_id;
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
