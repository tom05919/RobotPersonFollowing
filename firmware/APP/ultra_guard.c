#include "ultra_guard.h"

/* Mailbox from the TIM6 interrupt to the control loop: the reading in the low
 * 16 bits and a sequence number in the high 16, in one 32-bit word, so the
 * loop can never see a reading paired with the wrong sequence number. Echoes
 * are under 12 m (65535 us x 0.17 mm/us = 11.1 m), so 16 bits hold them. */
static volatile uint32_t mailbox;

/* Control-loop state. */
static uint16_t seen_seq;
static int have_reading;
static uint16_t history[3];
static int age;                     /* ticks since the last echo */
static int distance, cap = ULTRA_FULL_MM_S;
static UltraState state;

void UltraGuard_OnReading(uint32_t mm)
{
	uint32_t seq;
	if (mm == 0)
		return;
	if (mm > 0xFFFF)
		mm = 0xFFFF;
	seq = ((mailbox >> 16) + 1) & 0xFFFF;
	mailbox = (seq << 16) | mm;
}

static int median3(int a, int b, int c)
{
	if (a > b) { int t = a; a = b; b = t; }
	if (b > c) { int t = b; b = c; c = t; }
	return a > b ? a : b;
}

void UltraGuard_Tick(void)
{
	uint32_t m = mailbox;
	uint16_t seq = (uint16_t)(m >> 16);

	if (seq != seen_seq) {
		seen_seq = seq;
		age = 0;
		if (!have_reading) {        /* first echo: fill the history with it */
			history[0] = history[1] = history[2] = (uint16_t)m;
			have_reading = 1;
		} else {
			history[0] = history[1];
			history[1] = history[2];
			history[2] = (uint16_t)m;
		}
		distance = median3(history[0], history[1], history[2]);
	} else if (age < ULTRA_STALE_TICKS) {
		age++;
	}

	if (!have_reading) {
		state = ULTRA_OFF;
		cap = ULTRA_FULL_MM_S;
	} else if (age >= ULTRA_STALE_TICKS) {
		state = ULTRA_STALE;
		cap = ULTRA_FULL_MM_S;
	} else if (distance <= ULTRA_STOP_MM) {
		state = ULTRA_STOPPED;
		cap = 0;
	} else if (distance < ULTRA_SLOW_MM) {
		state = ULTRA_SLOWING;
		cap = ULTRA_FULL_MM_S * (distance - ULTRA_STOP_MM) / (ULTRA_SLOW_MM - ULTRA_STOP_MM);
	} else {
		state = ULTRA_CLEAR;
		cap = ULTRA_FULL_MM_S;
	}
}

int UltraGuard_Limit(int speed_mm_s)
{
	return speed_mm_s > cap ? cap : speed_mm_s;
}

UltraState UltraGuard_State(void) { return state; }
int UltraGuard_CapMmS(void) { return cap; }
int UltraGuard_DistanceMm(void) { return have_reading ? distance : 0; }

void UltraGuard_Reset(void)
{
	seen_seq = (uint16_t)(mailbox >> 16);
	have_reading = 0;
	history[0] = history[1] = history[2] = 0;
	age = 0;
	distance = 0;
	cap = ULTRA_FULL_MM_S;
	state = ULTRA_OFF;
}
