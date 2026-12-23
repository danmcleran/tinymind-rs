#!/bin/sh
# Flash an ELF file to the board and start it (cargo's runner, see
# .cargo/config.toml). Needs openocd. With more than one ST-LINK plugged in,
# name the board's: STLINK=<serial number> cargo run --release
set -eu
exec openocd -f interface/stlink.cfg ${STLINK:+-c "adapter serial $STLINK"} \
  -f target/stm32f4x.cfg -c "program {$1} verify reset exit"
