/* Speed + turn-rate commands from the Jetson: "$V,<speed mm/s>,<turn deg/s>#".
 * Forward and left (counter-clockwise seen from above) are positive.
 *
 * Protocol() (main loop) posts packets here; the 5 ms control loop (interrupt)
 * calls DriveCmd_Tick() first, then reads the targets. The robot stops by
 * itself 0.3 s after the last packet. A key packet (Bluetooth app, drive.py)
 * while packets are streaming latches: the stream is ignored until it pauses
 * for 0.3 s, so a Bluetooth stop holds even while the Jetson keeps sending.
 *
 * No HAL in here: `make test` builds it on the Mac (test/test_drive_cmd.c),
 * and sim/drive_cmd.py is a line-by-line Python copy for the simulation. */
#ifndef DRIVE_CMD_H
#define DRIVE_CMD_H

#include <stdint.h>

#define DRIVE_TIMEOUT_TICKS   60      /* 0.3 s of 5 ms ticks */
#define DRIVE_SPEED_LIMIT     500     /* mm/s */
#define DRIVE_TURN_LIMIT      120     /* deg/s */
#define DRIVE_TURN_PUSH_LIMIT 850     /* the spin keys' push (Turn_Target 50 x Turn_Kp/100) */
#define DRIVE_MM_S_TO_COUNTS  0.0627f /* encoder counts per 5 ms tick, both wheels, per mm/s */

typedef enum { DRIVE_NO_CHANGE = 0, DRIVE_ENTER, DRIVE_EXIT } DriveEvent;

/* 1 if pkt is "$V,<int>,<int>#" (values clamped to the limits), else 0 and
 * speed/turn untouched. */
int DriveCmd_Parse(const char *pkt, int *speed_mm_s, int *turn_dps);

/* Main loop: a valid $V packet / any key packet arrived. */
void DriveCmd_PostVelocity(int speed_mm_s, int turn_dps);
void DriveCmd_PostKey(void);

/* Control loop, every tick, before Velocity_PI/Turn_PD. ENTER: switch the car
 * to enVELOCITY. EXIT: back to enSTOP (timeout). */
DriveEvent DriveCmd_Tick(void);

/* Speed target for Velocity_PI: encoder counts per tick, both wheels summed. */
float DriveCmd_SpeedCounts(void);

/* Turn_PD's output in enVELOCITY (positive = right, like Turn_PD): the turn-rate
 * loop. gyro_turn_raw = Gyro_Turn; motors_off = Turn_Off() (clears the integral). */
int DriveCmd_TurnPush(float gyro_turn_raw, int motors_off);

/* For telemetry: the targets in use (0 when not driving), the latch. */
int DriveCmd_CmdSpeed(void);
int DriveCmd_CmdTurn(void);
int DriveCmd_Latched(void);
int DriveCmd_Active(void);

void DriveCmd_Reset(void);

#endif
