/* Collects "$...#" packets from one serial byte stream. Each UART gets its own
 * parser, so bytes from Bluetooth (UART5) and the USB cable (USART1) arriving
 * at the same time can't mix into one broken packet. No HAL: host-tested. */
#ifndef PACKET_PARSER_H
#define PACKET_PARSER_H

#include <stdint.h>

#define PACKET_MAX 79                 /* like Yahboom's 80-byte buffer */

typedef struct {
	char buf[PACKET_MAX + 1];         /* the packet, '$' to '#', NUL-terminated */
	int len;
	int started;
} PacketParser;

/* Feed one byte. Returns 1 when buf holds a complete packet (valid until the
 * next call). '$' always starts a new packet; a too-long one is dropped. */
int PacketParser_Feed(PacketParser *p, uint8_t byte);

#endif
