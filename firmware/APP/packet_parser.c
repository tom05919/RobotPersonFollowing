#include "packet_parser.h"

int PacketParser_Feed(PacketParser *p, uint8_t byte)
{
	if (byte == '$') {
		p->started = 1;
		p->len = 0;
	}
	if (!p->started)
		return 0;
	if (p->len >= PACKET_MAX) {           /* too long: drop it, wait for the next '$' */
		p->started = 0;
		p->len = 0;
		return 0;
	}
	p->buf[p->len++] = (char)byte;
	p->buf[p->len] = 0;
	if (byte == '#') {
		p->started = 0;
		return 1;
	}
	return 0;
}
