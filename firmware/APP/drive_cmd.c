#include "drive_cmd.h"

/* ---- Turn-rate loop ---------------------------------------------------------
 * Gyro_Turn reads positive when the robot turns left (the sim's convention, and
 * what Yahboom's Turn_Kd damping in Turn_PD assumes). CHECK ON THE ROBOT before
 * trusting it: docs/2026-11-26-test-day.md, step "turn sign". If it's the other
 * way round, set TURN_GYRO_SIGN to -1 here and in sim/drive_cmd.py. */
#define TURN_GYRO_SIGN    1.0f
#define TURN_GYRO_OFFSET  7.5f    /* raw reading at rest, MEASURED in three logs */
#define GYRO_LSB_PER_DPS  16.4f
/* Gains TUNED in the sim (sim/test_velocity.py): 10..120 deg/s within 10% after
 * 1 s, about 10% overshoot. The real robot's turn response is measured on test
 * day (jetson/step_test.py); retune both copies if it differs. */
#define TURN_FF           3.0f    /* push per deg/s asked for */
#define TURN_KP           8.0f    /* push per deg/s of error */
#define TURN_KI           150.0f  /* push per degree of accumulated error */
#define TURN_I_LIMIT      4.0f    /* degrees: the integral adds at most 600 */
#define TICK_S            0.005f

/* Mailbox from the UART interrupts (priority 0) to the control loop (priority 2,
 * so a UART can interrupt it, never the other way round). The loop takes a
 * velocity packet when its sequence number changed and no writer is halfway
 * through; if a UART interrupts the loop mid-copy, the loop uses one tick of a
 * mixed old/new speed and turn, then the new pair. */
static volatile int mb_speed, mb_turn;
static volatile uint32_t mb_velocity_seq, mb_key_seq;
static volatile uint8_t mb_busy;

/* Interrupt-side state. */
static uint32_t seen_velocity_seq, seen_key_seq;
static int active, latched, countdown;
static int speed, turn;                 /* targets in use, 0 when not driving */
static float integral;

static long clamp(long v, long limit)
{
	return v > limit ? limit : v < -limit ? -limit : v;
}

/* Reads [-]digits at *s; stops counting past 6 digits so it can't overflow. */
static int parse_int(const char **s, long *out)
{
	const char *p = *s;
	long v = 0;
	int neg = 0, digits = 0;
	if (*p == '-') {
		neg = 1;
		p++;
	}
	for (; *p >= '0' && *p <= '9'; p++, digits++)
		if (v < 1000000)
			v = v * 10 + (*p - '0');
	if (digits == 0)
		return 0;
	*out = neg ? -v : v;
	*s = p;
	return 1;
}

int DriveCmd_Parse(const char *pkt, int *speed_mm_s, int *turn_dps)
{
	const char *p = pkt;
	long s, t;
	if (p[0] != '$' || p[1] != 'V' || p[2] != ',')
		return 0;
	p += 3;
	if (!parse_int(&p, &s) || *p++ != ',')
		return 0;
	if (!parse_int(&p, &t) || *p != '#')
		return 0;
	*speed_mm_s = (int)clamp(s, DRIVE_SPEED_LIMIT);
	*turn_dps = (int)clamp(t, DRIVE_TURN_LIMIT);
	return 1;
}

int DriveCmd_OnPacket(const char *pkt, int accept_velocity)
{
	int s, t;
	if (pkt[0] == '$' && pkt[1] == 'V') {
		if (accept_velocity && DriveCmd_Parse(pkt, &s, &t))
			DriveCmd_PostVelocity(s, t);
		return 1;
	}
	DriveCmd_PostKey();
	return 0;
}

void DriveCmd_PostVelocity(int speed_mm_s, int turn_dps)
{
	mb_busy = 1;
	mb_speed = speed_mm_s;
	mb_turn = turn_dps;
	mb_velocity_seq++;
	mb_busy = 0;
}

void DriveCmd_PostKey(void)
{
	mb_key_seq++;
}

static void stop_driving(void)
{
	active = 0;
	speed = turn = 0;
	integral = 0;
}

DriveEvent DriveCmd_Tick(void)
{
	DriveEvent ev = DRIVE_NO_CHANGE;
	int got_velocity = 0;

	/* Velocity first, then keys: whichever order they arrived in since the last
	 * tick, the key wins. */
	if (!mb_busy && mb_velocity_seq != seen_velocity_seq) {
		seen_velocity_seq = mb_velocity_seq;
		got_velocity = 1;
		countdown = DRIVE_TIMEOUT_TICKS;
		if (!latched) {
			speed = mb_speed;
			turn = mb_turn;
			if (!active) {
				active = 1;
				integral = 0;
				ev = DRIVE_ENTER;
			}
		}
	}
	if (mb_key_seq != seen_key_seq) {          /* a key packet: it set the state itself */
		seen_key_seq = mb_key_seq;
		if (active || countdown > 0)
			latched = 1;                       /* stream running: hold the key's command */
		stop_driving();
		ev = DRIVE_NO_CHANGE;
	}
	if (!got_velocity && countdown > 0 && --countdown == 0) {
		latched = 0;                           /* stream paused 0.3 s */
		if (active) {
			stop_driving();
			ev = DRIVE_EXIT;
		}
	}
	return ev;
}

float DriveCmd_SpeedCounts(void)
{
	return active ? speed * DRIVE_MM_S_TO_COUNTS : 0.0f;
}

int DriveCmd_TurnPush(float gyro_turn_raw, int motors_off)
{
	float rate, err, next, left;
	if (!active || motors_off) {
		integral = 0;
		return 0;
	}
	rate = TURN_GYRO_SIGN * (gyro_turn_raw - TURN_GYRO_OFFSET) / GYRO_LSB_PER_DPS;
	err = (float)turn - rate;
	next = integral + err * TICK_S;
	if (next > TURN_I_LIMIT)
		next = TURN_I_LIMIT;
	else if (next < -TURN_I_LIMIT)
		next = -TURN_I_LIMIT;
	left = TURN_FF * turn + TURN_KP * err + TURN_KI * next;
	if ((left > DRIVE_TURN_PUSH_LIMIT && err > 0) || (left < -DRIVE_TURN_PUSH_LIMIT && err < 0))
		left = TURN_FF * turn + TURN_KP * err + TURN_KI * integral;   /* saturated: hold */
	else
		integral = next;
	if (left > DRIVE_TURN_PUSH_LIMIT)
		left = DRIVE_TURN_PUSH_LIMIT;
	else if (left < -DRIVE_TURN_PUSH_LIMIT)
		left = -DRIVE_TURN_PUSH_LIMIT;
	return -(int)left;                         /* Turn_PD: positive turns right */
}

int DriveCmd_CmdSpeed(void) { return speed; }
int DriveCmd_CmdTurn(void) { return turn; }
int DriveCmd_Latched(void) { return latched; }
int DriveCmd_Active(void) { return active; }

void DriveCmd_Reset(void)
{
	seen_velocity_seq = mb_velocity_seq;
	seen_key_seq = mb_key_seq;
	latched = countdown = 0;
	stop_driving();
}
