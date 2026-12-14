/* Ultrasonic safety stop for the Jetson's speed commands (plan section 8).
 *
 * The forward ultrasonic caps the forward speed the Jetson may ask for:
 * none at ULTRA_STOP_MM or closer, full speed from ULTRA_SLOW_MM up, a straight
 * line in between. Backing away and turning are never limited. It runs on the
 * STM32, so it still works if the Jetson freezes, and it sees glass, which the
 * LiDAR doesn't. It acts only on $V commands (enVELOCITY), not on the
 * Bluetooth app's keys.
 *
 * The decision uses the median of the last 3 echoes, so one bad echo can't
 * stop the robot or let it through. The sensor gives no reading at all when
 * nothing echoes, so a gap in readings usually means open space: after
 * ULTRA_STALE_TICKS without one the guard lets the full speed through and says
 * STALE in the telemetry. With no reading since power-up (sensor unplugged)
 * it is OFF and limits nothing.
 *
 * No HAL in here: `make test` builds it on the Mac (test/test_ultra_guard.c). */
#ifndef ULTRA_GUARD_H
#define ULTRA_GUARD_H

#include <stdint.h>

#define ULTRA_STOP_MM      250   /* no forward speed at or under this */
#define ULTRA_SLOW_MM      490   /* full forward speed at or over this: 2.5 mm/s per mm past
                                  * the stop line, as when full speed was 500 from 450 */
#define ULTRA_FULL_MM_S    600   /* = DRIVE_SPEED_LIMIT */
#define ULTRA_STALE_TICKS  20    /* 0.1 s of 5 ms ticks without an echo */

typedef enum {
	ULTRA_OFF = 0,      /* no echo since power-up: limits nothing */
	ULTRA_CLEAR,        /* nothing within ULTRA_SLOW_MM */
	ULTRA_SLOWING,      /* forward speed capped */
	ULTRA_STOPPED,      /* forward speed refused */
	ULTRA_STALE         /* no echo for ULTRA_STALE_TICKS: limits nothing */
} UltraState;

/* A new echo, in mm, from the TIM6 interrupt (Get_Distane in
 * BSP/Ultrasonic/bsp_ultrasonic.c). 0 is ignored. */
void UltraGuard_OnReading(uint32_t mm);

/* Control loop, every 5 ms tick, before Velocity_PI. */
void UltraGuard_Tick(void);

/* The Jetson's speed (mm/s, forward positive) with the forward cap applied. */
int UltraGuard_Limit(int speed_mm_s);

/* For telemetry and tests. */
UltraState UltraGuard_State(void);
int UltraGuard_CapMmS(void);       /* forward speed allowed now, mm/s */
int UltraGuard_DistanceMm(void);   /* median of the last 3 echoes, 0 before any */

void UltraGuard_Reset(void);

#endif
