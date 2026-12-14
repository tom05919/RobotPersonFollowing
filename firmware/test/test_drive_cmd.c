/* Host tests for the Jetson drive command (APP/drive_cmd.c) and the packet
 * parser (APP/packet_parser.c). Neither touches the HAL, so they build with
 * the Mac's cc:   cd firmware && make test */
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "drive_cmd.h"
#include "packet_parser.h"

static int failures, checks;
#define CHECK(cond) do { checks++; if (!(cond)) { failures++; \
	printf("  FAIL %s:%d: %s\n", __func__, __LINE__, #cond); } } while (0)

#define REST_GYRO 7.5f          /* raw turn gyro reading with the robot still */

static void ticks(int n) { while (n-- > 0) DriveCmd_Tick(); }

static void test_parse_ok(void)
{
	int s = 0, t = 0;
	CHECK(DriveCmd_Parse("$V,300,-45#", &s, &t) == 1);
	CHECK(s == 300 && t == -45);
	CHECK(DriveCmd_Parse("$V,-120,0#", &s, &t) == 1);
	CHECK(s == -120 && t == 0);
}

static void test_parse_rejects_malformed(void)
{
	int s = 7, t = 7;
	CHECK(DriveCmd_Parse("$V,abc#", &s, &t) == 0);
	CHECK(DriveCmd_Parse("$V,300#", &s, &t) == 0);
	CHECK(DriveCmd_Parse("$V,300,1x#", &s, &t) == 0);
	CHECK(DriveCmd_Parse("$V,300,10", &s, &t) == 0);        /* no '#' */
	CHECK(DriveCmd_Parse("$V,,10#", &s, &t) == 0);
	CHECK(DriveCmd_Parse("$V,-,10#", &s, &t) == 0);
	CHECK(DriveCmd_Parse("$1,0,0,0,0,0,0,0,0,0#", &s, &t) == 0);
	CHECK(s == 7 && t == 7);                                 /* untouched on failure */
}

static void test_parse_clamps(void)
{
	int s = 0, t = 0;
	CHECK(DriveCmd_Parse("$V,99999,-999#", &s, &t) == 1);
	CHECK(s == DRIVE_SPEED_LIMIT && t == -DRIVE_TURN_LIMIT);
	CHECK(DRIVE_SPEED_LIMIT == 1000);                        /* the ceiling for speed trials; 500 until 2026-12-14 */
	CHECK(DriveCmd_Parse("$V,-9999999999,9999999999#", &s, &t) == 1);   /* no overflow */
	CHECK(s == -DRIVE_SPEED_LIMIT && t == DRIVE_TURN_LIMIT);
}

static void test_enter_on_first_packet(void)
{
	DriveCmd_Reset();
	CHECK(DriveCmd_Tick() == DRIVE_NO_CHANGE);
	DriveCmd_PostVelocity(300, 20);
	CHECK(DriveCmd_Tick() == DRIVE_ENTER);
	CHECK(DriveCmd_Active() == 1);
	CHECK(DriveCmd_CmdSpeed() == 300 && DriveCmd_CmdTurn() == 20);
	DriveCmd_PostVelocity(200, 0);
	CHECK(DriveCmd_Tick() == DRIVE_NO_CHANGE);              /* already in the state */
	CHECK(DriveCmd_CmdSpeed() == 200);
}

static void test_timeout_exits(void)
{
	DriveCmd_Reset();
	DriveCmd_PostVelocity(300, 20);
	DriveCmd_Tick();                                         /* consumes the packet */
	int i, exit_tick = -1;
	for (i = 1; i <= 70 && exit_tick < 0; i++)
		if (DriveCmd_Tick() == DRIVE_EXIT)
			exit_tick = i;
	CHECK(exit_tick == DRIVE_TIMEOUT_TICKS);                 /* 60 ticks = 0.3 s, not 59 */
	CHECK(DriveCmd_Active() == 0);
	CHECK(DriveCmd_CmdSpeed() == 0 && DriveCmd_CmdTurn() == 0);
	CHECK(DriveCmd_SpeedCounts() == 0.0f);
}

static void test_key_latches_and_clears(void)
{
	DriveCmd_Reset();
	DriveCmd_PostVelocity(300, 0);
	DriveCmd_Tick();
	DriveCmd_PostKey();                                      /* Bluetooth stop mid-stream */
	CHECK(DriveCmd_Tick() == DRIVE_NO_CHANGE);              /* the key set the state itself */
	CHECK(DriveCmd_Latched() == 1 && DriveCmd_Active() == 0);
	CHECK(DriveCmd_CmdSpeed() == 0);
	/* Script keeps streaming: still latched for as long as it does. */
	int i;
	for (i = 0; i < 200; i++) {
		if (i % 20 == 0)
			DriveCmd_PostVelocity(300, 0);
		CHECK(DriveCmd_Tick() == DRIVE_NO_CHANGE);
	}
	CHECK(DriveCmd_Latched() == 1 && DriveCmd_Active() == 0);
	/* Script stops: latch clears 60 ticks after the tick that took its last
	 * packet (i = 180; 19 ticks have passed since). */
	ticks(DRIVE_TIMEOUT_TICKS - 19 - 1);
	CHECK(DriveCmd_Latched() == 1);
	ticks(1);
	CHECK(DriveCmd_Latched() == 0);
	DriveCmd_PostVelocity(100, 0);                           /* restarted script drives */
	CHECK(DriveCmd_Tick() == DRIVE_ENTER);
}

static void test_key_without_stream_does_not_latch(void)
{
	DriveCmd_Reset();
	DriveCmd_PostKey();
	DriveCmd_Tick();
	CHECK(DriveCmd_Latched() == 0);
	DriveCmd_PostVelocity(300, 0);
	DriveCmd_Tick();
	ticks(DRIVE_TIMEOUT_TICKS);                              /* stream ended by timeout */
	DriveCmd_PostKey();                                      /* ordinary key driving */
	DriveCmd_Tick();
	CHECK(DriveCmd_Latched() == 0);
}

static void test_key_and_velocity_same_tick(void)
{
	DriveCmd_Reset();
	DriveCmd_PostVelocity(300, 0);
	DriveCmd_Tick();
	DriveCmd_PostKey();
	DriveCmd_PostVelocity(300, 0);                           /* both before the next tick */
	CHECK(DriveCmd_Tick() == DRIVE_NO_CHANGE);
	CHECK(DriveCmd_Latched() == 1 && DriveCmd_Active() == 0);   /* the key wins */
}

static void test_velocity_then_key_same_tick(void)
{
	DriveCmd_Reset();
	DriveCmd_PostVelocity(300, 0);                           /* stream's first packet ... */
	DriveCmd_PostKey();                                      /* ... then a key, same tick */
	CHECK(DriveCmd_Tick() == DRIVE_NO_CHANGE);              /* no ENTER over the key's state */
	CHECK(DriveCmd_Latched() == 1 && DriveCmd_Active() == 0);
}

static void test_latched_ignores_velocity(void)
{
	DriveCmd_Reset();
	DriveCmd_PostVelocity(300, 0);
	DriveCmd_Tick();
	DriveCmd_PostKey();
	DriveCmd_Tick();
	DriveCmd_PostVelocity(400, 50);
	CHECK(DriveCmd_Tick() == DRIVE_NO_CHANGE);
	CHECK(DriveCmd_CmdSpeed() == 0 && DriveCmd_CmdTurn() == 0);
	CHECK(DriveCmd_SpeedCounts() == 0.0f);
}

static void test_speed_counts(void)
{
	DriveCmd_Reset();
	DriveCmd_PostVelocity(300, 0);
	DriveCmd_Tick();
	CHECK(fabsf(DriveCmd_SpeedCounts() - 18.81f) < 0.01f);
	DriveCmd_PostVelocity(-500, 0);
	DriveCmd_Tick();
	CHECK(fabsf(DriveCmd_SpeedCounts() + 31.35f) < 0.01f);
}

static void test_turn_push_sign(void)
{
	DriveCmd_Reset();
	DriveCmd_PostVelocity(0, 60);                            /* turn left */
	DriveCmd_Tick();
	CHECK(DriveCmd_TurnPush(REST_GYRO, 0) < 0);              /* Turn_PD: negative = left */
	DriveCmd_Reset();
	DriveCmd_PostVelocity(0, -60);
	DriveCmd_Tick();
	CHECK(DriveCmd_TurnPush(REST_GYRO, 0) > 0);
}

static void test_turn_push_saturates(void)
{
	float gyros[] = {-40000.0f, -2000.0f, REST_GYRO, 2000.0f, 40000.0f};
	int targets[] = {-120, 0, 120};
	unsigned g, t;
	int i, push;
	for (t = 0; t < 3; t++)
		for (g = 0; g < 5; g++) {
			DriveCmd_Reset();
			DriveCmd_PostVelocity(0, targets[t]);
			DriveCmd_Tick();
			for (i = 0; i < 2000; i++) {                     /* 10 s stuck: integral winds up */
				push = DriveCmd_TurnPush(gyros[g], 0);
				CHECK(push <= DRIVE_TURN_PUSH_LIMIT && push >= -DRIVE_TURN_PUSH_LIMIT);
			}
		}
}

static void test_integral_cleared_when_off(void)
{
	int i, wound, fresh;
	DriveCmd_Reset();
	DriveCmd_PostVelocity(0, 60);
	DriveCmd_Tick();
	fresh = DriveCmd_TurnPush(REST_GYRO, 0);
	for (i = 0; i < 400; i++)
		wound = DriveCmd_TurnPush(REST_GYRO, 0);             /* robot not turning: winds up */
	CHECK(wound < fresh);                                    /* more push the longer it sticks */
	CHECK(DriveCmd_TurnPush(REST_GYRO, 1) == 0);             /* motors off: no push ... */
	CHECK(DriveCmd_TurnPush(REST_GYRO, 0) == fresh);         /* ... and the integral restarts */
}

static void test_turn_push_zero_outside_state(void)
{
	DriveCmd_Reset();
	CHECK(DriveCmd_TurnPush(500.0f, 0) == 0);
}

static void test_on_packet_velocity_consumed(void)
{
	DriveCmd_Reset();
	CHECK(DriveCmd_OnPacket("$V,250,-30#", 1) == 1);         /* handled here, not by Protocol() */
	CHECK(DriveCmd_Tick() == DRIVE_ENTER);
	CHECK(DriveCmd_CmdSpeed() == 250 && DriveCmd_CmdTurn() == -30);
	CHECK(DriveCmd_OnPacket("$V,junk#", 1) == 1);             /* bad $V: dropped, not a key */
	CHECK(DriveCmd_Tick() == DRIVE_NO_CHANGE);
	CHECK(DriveCmd_Latched() == 0 && DriveCmd_CmdSpeed() == 250);
}

static void test_on_packet_key_posts_and_passes_on(void)
{
	DriveCmd_Reset();
	DriveCmd_OnPacket("$V,250,0#", 1);
	DriveCmd_Tick();
	CHECK(DriveCmd_OnPacket("$0,0,0,0,0,0,0,0,0,0#", 1) == 0);   /* Protocol() still sets the state */
	DriveCmd_Tick();
	CHECK(DriveCmd_Latched() == 1);
}

static void test_key_survives_a_following_velocity_packet(void)
{
	/* Main loop slow: stop key, then a $V arrive before Protocol() runs. */
	DriveCmd_Reset();
	DriveCmd_OnPacket("$V,250,0#", 1);
	DriveCmd_Tick();
	DriveCmd_OnPacket("$0,0,0,0,0,0,0,0,0,0#", 1);
	DriveCmd_OnPacket("$V,250,0#", 1);
	DriveCmd_Tick();
	CHECK(DriveCmd_Latched() == 1 && DriveCmd_Active() == 0);
}

static void test_on_packet_velocity_ignored_outside_standard_mode(void)
{
	DriveCmd_Reset();
	CHECK(DriveCmd_OnPacket("$V,250,0#", 0) == 1);
	CHECK(DriveCmd_Tick() == DRIVE_NO_CHANGE);
	CHECK(DriveCmd_Active() == 0);
}

static void feed(PacketParser *p, const char *s, char *out)
{
	for (; *s; s++)
		if (PacketParser_Feed(p, (uint8_t)*s))
			strcpy(out, p->buf);
}

static void test_parser_one_packet(void)
{
	PacketParser p = {0};
	char got[PACKET_MAX + 1] = "";
	feed(&p, "junk$V,100,0#more", got);
	CHECK(strcmp(got, "$V,100,0#") == 0);
	feed(&p, "$V,1,2", got);                                 /* unfinished: not reported */
	CHECK(strcmp(got, "$V,100,0#") == 0);
	feed(&p, "$V,3,4#", got);                                /* '$' restarts */
	CHECK(strcmp(got, "$V,3,4#") == 0);
}

static void test_parser_overflow_resets(void)
{
	PacketParser p = {0};
	char got[PACKET_MAX + 1] = "";
	char longpkt[200];
	memset(longpkt, '1', sizeof(longpkt));
	longpkt[0] = '$';
	longpkt[198] = '#';
	longpkt[199] = 0;
	feed(&p, longpkt, got);
	CHECK(got[0] == 0);
	feed(&p, "$0,0,0,0,0,0,0,0,0,0#", got);
	CHECK(strcmp(got, "$0,0,0,0,0,0,0,0,0,0#") == 0);
}

static void test_two_sources_do_not_mix(void)
{
	PacketParser usb = {0}, bt = {0};
	const char *a = "$V,100,0#", *b = "$0,0,0,0,0,0,0,0,0,0#";
	char got_a[PACKET_MAX + 1] = "", got_b[PACKET_MAX + 1] = "";
	size_t i, n = strlen(b);
	for (i = 0; i < n; i++) {                                /* bytes interleaved */
		if (i < strlen(a) && PacketParser_Feed(&usb, (uint8_t)a[i]))
			strcpy(got_a, usb.buf);
		if (PacketParser_Feed(&bt, (uint8_t)b[i]))
			strcpy(got_b, bt.buf);
	}
	CHECK(strcmp(got_a, a) == 0);
	CHECK(strcmp(got_b, b) == 0);
}

int main(void)
{
	test_parse_ok();
	test_parse_rejects_malformed();
	test_parse_clamps();
	test_enter_on_first_packet();
	test_timeout_exits();
	test_key_latches_and_clears();
	test_key_without_stream_does_not_latch();
	test_key_and_velocity_same_tick();
	test_velocity_then_key_same_tick();
	test_latched_ignores_velocity();
	test_speed_counts();
	test_turn_push_sign();
	test_turn_push_saturates();
	test_integral_cleared_when_off();
	test_turn_push_zero_outside_state();
	test_on_packet_velocity_consumed();
	test_on_packet_key_posts_and_passes_on();
	test_key_survives_a_following_velocity_packet();
	test_on_packet_velocity_ignored_outside_standard_mode();
	test_parser_one_packet();
	test_parser_overflow_resets();
	test_two_sources_do_not_mix();
	printf("%d/%d checks passed\n", checks - failures, checks);
	return failures != 0;
}
