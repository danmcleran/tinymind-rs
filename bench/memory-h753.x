/* STM32H753ZI (RM0433). Code and constants in flash (bank 1 and bank 2,
   contiguous, 1 MB each); .data, .bss and the stack in the 128 KB DTCM, the
   core's zero-wait-state data RAM (the 512 KB AXI SRAM at 0x24000000 is not
   used, so the RAM size is the F411's). */
MEMORY
{
  FLASH : ORIGIN = 0x08000000, LENGTH = 2M
  RAM   : ORIGIN = 0x20000000, LENGTH = 128K
}
