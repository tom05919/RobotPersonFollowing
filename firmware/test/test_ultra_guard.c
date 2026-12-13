/* Host tests for the ultrasonic safety stop (APP/ultra_guard.c). No HAL, so
 * it builds with the Mac's cc:   cd firmware && make test */
#include <stdio.h>
#include "ultra_guard.h"
#include "drive_cmd.h"

static int failures, checks;
#define CHECK(cond) do { checks++; if (!(cond)) { failures++; \
	printf("  FAIL %s:%d: %s\n", __func__, __LINE__, #cond); } } while (0)

/* One echo, then the control loop's tick that reads it. */
static void echo(int mm) { UltraGuard_OnReading((uint32_t)mm); UltraGuard_Tick(); }
static void ticks(int n) { while (n-- > 0) UltraGuard_Tick(); }

static void test_off_until_first_echo(void)
{
	UltraGuard_Reset();
	CHECK(UltraGuard_Limit(ULTRA_FULL_MM_S) == ULTRA_FULL_MM_S);         /* before any tick, too */
	ticks(100);
	CHECK(UltraGuard_State() == ULTRA_OFF);
	CHECK(UltraGuard_Limit(ULTRA_FULL_MM_S) == ULTRA_FULL_MM_S);
	CHECK(UltraGuard_DistanceMm() == 0);
}

static void test_zero_reading_ignored(void)
{
	UltraGuard_Reset();
	echo(0);
	CHECK(UltraGuard_State() == ULTRA_OFF);
}

static void test_clear_far_away(void)
{
	UltraGuard_Reset();
	echo(1200);
	CHECK(UltraGuard_State() == ULTRA_CLEAR);
	CHECK(UltraGuard_Limit(ULTRA_FULL_MM_S) == ULTRA_FULL_MM_S);
	CHECK(UltraGuard_Limit(320) == 320);
}

static void test_stops_forward_when_close(void)
{
	UltraGuard_Reset();
	echo(200);
	CHECK(UltraGuard_State() == ULTRA_STOPPED);
	CHECK(UltraGuard_Limit(300) == 0);
	CHECK(UltraGuard_Limit(-150) == -150);       /* backing away is allowed */
	CHECK(UltraGuard_Limit(0) == 0);
	echo(ULTRA_STOP_MM);                         /* at the line counts as too close */
	echo(ULTRA_STOP_MM);
	CHECK(UltraGuard_State() == ULTRA_STOPPED);
}

static void test_slows_in_between(void)
{
	UltraGuard_Reset();
	echo(350);                                   /* 100 mm past the stop line */
	CHECK(UltraGuard_State() == ULTRA_SLOWING);
	CHECK(UltraGuard_CapMmS() == 250);
	CHECK(UltraGuard_Limit(ULTRA_FULL_MM_S) == 250);
	CHECK(UltraGuard_Limit(100) == 100);
	echo(ULTRA_SLOW_MM);
	echo(ULTRA_SLOW_MM);
	CHECK(UltraGuard_State() == ULTRA_CLEAR);
	CHECK(UltraGuard_CapMmS() == ULTRA_FULL_MM_S);
}

/* The top speed went from 500 to 800 mm/s (2026-12-13). The cap at each
 * distance is what it was, 2.5 mm/s per mm past the stop line, so the robot
 * brakes no harder for a wall than before; the ramp just runs on to 800. */
static void test_ramp_is_as_gentle_as_at_500(void)
{
	UltraGuard_Reset();
	CHECK(ULTRA_FULL_MM_S == DRIVE_SPEED_LIMIT);
	echo(449); echo(449); echo(449);             /* just short of the old full-speed line */
	CHECK(UltraGuard_State() == ULTRA_SLOWING);
	CHECK(UltraGuard_CapMmS() == 497);
	echo(ULTRA_SLOW_MM - 1); echo(ULTRA_SLOW_MM - 1); echo(ULTRA_SLOW_MM - 1);
	CHECK(UltraGuard_CapMmS() >= ULTRA_FULL_MM_S - 3 && UltraGuard_CapMmS() < ULTRA_FULL_MM_S);
}

static void test_cap_never_rises_as_it_closes_in(void)
{
	int mm, last = ULTRA_FULL_MM_S + 1, ok = 1;
	UltraGuard_Reset();
	for (mm = 900; mm >= 100; mm -= 10) {
		echo(mm);
		if (UltraGuard_CapMmS() > last)
			ok = 0;
		last = UltraGuard_CapMmS();
	}
	CHECK(ok);
	CHECK(last == 0);
}

static void test_one_bad_echo_changes_nothing(void)
{
	UltraGuard_Reset();
	echo(1500); echo(1500); echo(1500);
	echo(60);                                    /* one spurious short echo */
	CHECK(UltraGuard_State() == ULTRA_CLEAR);
	CHECK(UltraGuard_Limit(400) == 400);
	echo(1500);

	UltraGuard_Reset();
	echo(150); echo(150); echo(150);
	echo(3000);                                  /* one spurious long echo */
	CHECK(UltraGuard_State() == ULTRA_STOPPED);
	CHECK(UltraGuard_Limit(400) == 0);
}

static void test_two_close_echoes_stop(void)
{
	UltraGuard_Reset();
	echo(1500); echo(1500); echo(1500);
	echo(180);
	CHECK(UltraGuard_State() == ULTRA_CLEAR);
	echo(180);
	CHECK(UltraGuard_State() == ULTRA_STOPPED);
}

static void test_stale_lets_through(void)
{
	UltraGuard_Reset();
	echo(200);
	ticks(ULTRA_STALE_TICKS - 1);                /* 0.1 s less one tick */
	CHECK(UltraGuard_State() == ULTRA_STOPPED);
	ticks(1);
	CHECK(UltraGuard_State() == ULTRA_STALE);
	CHECK(UltraGuard_Limit(ULTRA_FULL_MM_S) == ULTRA_FULL_MM_S);
	echo(200);                                   /* echoes again: stops again */
	CHECK(UltraGuard_State() == ULTRA_STOPPED);
	CHECK(UltraGuard_Limit(ULTRA_FULL_MM_S) == 0);
}

static void test_several_echoes_between_ticks(void)
{
	UltraGuard_Reset();
	echo(1500);
	UltraGuard_OnReading(100);
	UltraGuard_OnReading(120);                   /* only the newest is taken */
	UltraGuard_Tick();
	CHECK(UltraGuard_DistanceMm() == 1500);      /* median of 1500, 1500, 120 */
	echo(110);
	CHECK(UltraGuard_State() == ULTRA_STOPPED);
}

static void test_huge_reading_clamped(void)
{
	UltraGuard_Reset();
	echo(70000);
	CHECK(UltraGuard_DistanceMm() == 0xFFFF);
	CHECK(UltraGuard_State() == ULTRA_CLEAR);
}

int main(void)
{
	test_off_until_first_echo();
	test_zero_reading_ignored();
	test_clear_far_away();
	test_stops_forward_when_close();
	test_slows_in_between();
	test_ramp_is_as_gentle_as_at_500();
	test_cap_never_rises_as_it_closes_in();
	test_one_bad_echo_changes_nothing();
	test_two_close_echoes_stop();
	test_stale_lets_through();
	test_several_echoes_between_ticks();
	test_huge_reading_clamped();
	printf("ultra_guard: %d/%d checks passed\n", checks - failures, checks);
	return failures != 0;
}
