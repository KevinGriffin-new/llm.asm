# nettest

A boot image that only tests the network: no model, boots in seconds, output on screen. Use it when a card or adapter does not behave in the kernel, or before trying one there; the machine needs no serial port.

```
make nettest          # build/nettest.elf, build/nettest-serial.elf
```

Copy `build/nettest.elf` to `/boot/` on a GRUB stick and use the entries in `grub.cfg` (BIOS or UEFI).

Boot options: `ip=a.b.c.d` `gw=a.b.c.d` (answer ARP and ping on that address, mask /24), `ip=dhcp` (get the address and gateway from a DHCP server and answer on them), `nic=usb` (skip the PCI cards; only when the USB Ethernet driver is in the build).

It is built from the drivers listed in `NET_DRIVERS` in the Makefile, so it contains exactly the cards the tree supports. The r8169 detail lines and the USB Ethernet counters are compiled in only when those drivers are in the list. It is a development tool: it is not part of any kernel image and never touches a disk.

Every round it sends one broadcast frame (ethertype 0x88B5) and one ARP request, then counts what arrives.

| on screen | meaning |
|---|---|
| `nic=` | the driver that came up: 1 r8169, 2 e1000, 3 RTL8139, 4 virtio-net, 5 USB Ethernet, 6 Intel I217/I218/I219 (only the drivers in the build can come up); the Intel driver also writes `[i219]` step lines on COM1 (`nettest-serial.elf` only) |
| `step= xid= bmsr= adv=`, `physt=`, `r8169 sent=` | r8169 only: where its init got to, chip id, PHY state, its own counters |
| `link=`, `round=`, `tx ok= fail=` | link state, rounds run, frames handed to the card |
| `rx total= arp= ip= other=`, `last type=` | frames received, and the last one |
| `answered: arp= ping=` | replies sent (needs `ip=`) |
| `usb in/out` | USB adapter only: bulk transfer counts and errors |
| lower lists | Ethernet controllers on PCI (also unsupported ones, with their ids) |

For a trusted LAN or a test network: every round it broadcasts a frame and an ARP request, and with `ip=` it answers ARP and ping on that address. Nothing is authenticated.

From another machine: `ping <ip>`, and `tcpdump -e -n -i <interface> ether proto 0x88b5` to see its broadcasts.

On QEMU use `-kernel build/nettest-serial.elf -append "ip=... gw=..."`.

A transcript of a run on QEMU's virtio-net (DHCP lease, frames sent and received) is in [evidence/qemu-virtio.txt](evidence/qemu-virtio.txt).
