#!/bin/bash
# The robot board's USB chip is a CH340 (1a86:7522). The Jetson's kernel
# (JetPack 7.2, 6.8.12-tegra) ships without its driver (CONFIG_USB_SERIAL_CH341
# is not set), so the board never shows up as /dev/ttyUSB0. This builds the
# mainline driver against the installed kernel headers.
#
#   bash ~/carlab/jetson/setup/ch341.sh build     no sudo; makes ~/carlab/ch341/ch341.ko
#   bash ~/carlab/jetson/setup/ch341.sh install   asks for your password once:
#        installs + loads the driver, loads it at every boot, and adds you to the
#        dialout group (serial ports). Log out and back in (or reboot) after.
set -euo pipefail
KVER=$(uname -r)
DIR=$HOME/carlab/ch341
# Mainline source for this kernel's major.minor (6.8.12 -> v6.8).
TAG=v$(echo "$KVER" | cut -d. -f1,2)

case "${1:-}" in
build)
    mkdir -p "$DIR" && cd "$DIR"
    curl -fsSL -o ch341.c "https://raw.githubusercontent.com/torvalds/linux/$TAG/drivers/usb/serial/ch341.c"
    grep -q "0x7522" ch341.c || { echo "this ch341.c doesn't list the CH340K (7522)"; exit 1; }
    # The board wires DTR/RTS to the STM32's RESET/BOOT0, and Linux raises both
    # whenever a program opens the port: that would reset the robot (or leave
    # it in its bootloader) every time the Jetson connects. Patch: leave them
    # alone on open unless raise_lines_on_open=1. Setting them on purpose
    # (pyserial's dtr/rts, stm32flash) still works.
    python3 - <<'EOF'
from pathlib import Path
p = Path("ch341.c"); s = p.read_text()
head = "static void ch341_dtr_rts(struct usb_serial_port *port, int on)\n{\n"
body = "\tunsigned long flags;\n\n"
assert s.count(head) == 1 and s.count(head + "\tstruct ch341_private *priv = usb_get_serial_port_data(port);\n" + body) == 1
s = s.replace(head, "static bool raise_lines_on_open;\n"
              "module_param(raise_lines_on_open, bool, 0644);\n"
              "MODULE_PARM_DESC(raise_lines_on_open, \"Raise DTR/RTS when the port opens "
              "(off: the Yahboom board wires them to RESET/BOOT0)\");\n\n" + head)
s = s.replace(head + "\tstruct ch341_private *priv = usb_get_serial_port_data(port);\n" + body,
              head + "\tstruct ch341_private *priv = usb_get_serial_port_data(port);\n" + body +
              "\tif (on && !raise_lines_on_open)\n\t\treturn;\n\n")
p.write_text(s)
EOF
    echo 'obj-m := ch341.o' > Makefile
    make -C "/lib/modules/$KVER/build" M="$DIR" modules
    modinfo ./ch341.ko | grep -E "^(vermagic|alias|parm).*(7522|$KVER|raise)" || true
    ;;
install)
    [ -f "$DIR/ch341.ko" ] || { echo "run '$0 build' first"; exit 1; }
    sudo install -D -m 644 "$DIR/ch341.ko" "/lib/modules/$KVER/updates/ch341.ko"
    sudo depmod -a
    sudo modprobe ch341
    echo ch341 | sudo tee /etc/modules-load.d/ch341.conf > /dev/null
    sudo usermod -aG dialout "$USER"
    lsmod | grep ch341
    echo "Done. Log out and back in (or reboot) so the dialout group applies."
    echo "Then plug in the robot: ls /dev/ttyUSB* should show /dev/ttyUSB0."
    ;;
*)
    echo "usage: $0 build|install"; exit 1 ;;
esac
