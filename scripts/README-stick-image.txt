asm-llm OS stick image (swap a model by copying a file)
=======================================================

Today the usual boot path is a hybrid BIOS+UEFI ISO that *embeds* the
.asmbin next to the kernel (`make os-iso`, scripts/mkiso.sh). A new model
means rebuilding a 0.6-1.8 GB ISO and re-flashing the whole stick.

The stick image is an additive alternative. The kernel is unchanged: GRUB
already loads the model as a Multiboot module, it just reads it from a
FAT32 file instead of from inside an ISO.

  /boot/asm-llm-os.elf      Multiboot 1 kernel
  /boot/grub/grub.cfg       one menu entry per model (serial 115200 8N1)
  /EFI/BOOT/BOOTX64.EFI     UEFI GRUB (OVMF / firmware boot menu)
  /models/*.asmbin          the models

Layout: MBR disk, 1 MiB gap holding BIOS GRUB core.img, one bootable
FAT32 partition. The existing ISO path is not removed or modified.

Build
-----
  make os
  scripts/make_stick_image.sh -o build/asm-llm-os-stick.img \
      --kernel build/asm-llm-os.elf \
      --model models/qwen3-1.7b-q4_k.asmbin \
      --model models/qwen3-0.6b-q8_0.asmbin \
      --model models/qwen3-0.6b-q4_k.asmbin \
      --default qwen3-1.7b-q4_k.asmbin \
      --timeout 8

  # or: make os-stick STICK_MODELS="models/a.asmbin models/b.asmbin"

Update later (no kernel rebuild, no image reformat)
----------------------------------------------------
  scripts/update_stick_model.sh build/asm-llm-os-stick.img \
      --add models/qwen3-0.6b-q4_k.asmbin --default qwen3-0.6b-q4_k.asmbin

  scripts/update_stick_model.sh build/asm-llm-os-stick.img --list
  scripts/update_stick_model.sh build/asm-llm-os-stick.img --kernel build/asm-llm-os.elf

On a real stick after the first flash, the FAT volume mounts as ASMLLMOS
and you can copy .asmbin files into /models yourself, then either edit
grub.cfg's `set default="..."` or re-run update_stick_model.sh against
the image before writing it. Copying onto the mounted volume is the
everyday path.

QEMU
----
  scripts/test_qemu_boot.py banner --disk build/asm-llm-os-stick.img --accel tcg \
      --expect-model Qwen3-0.6B --expect-quant Q8_0
  scripts/test_qemu_boot.py banner --disk build/asm-llm-os-stick.img --uefi --accel tcg

Caveats
-------
- FAT32 file size limit is 4 GiB - 1. 1.7B Q8 (~1.8 GB) is fine; a
  future 8B Q8 would need exFAT (GRUB has an exfat module) or a
  different layout.
- First flash of a 2-3 GB image still uses the usual whole-disk write.
  After that, model swaps are file copies (seconds to a couple of
  minutes), not a 1 GB ISO rebuild + re-flash.
- The M920 today boots the ISO in legacy BIOS. This image boots the
  same way (and also through UEFI/OVMF). Pick the USB disk in the
  one-time boot menu; if both BIOS and UEFI entries appear, either
  works. The image is not Secure Boot signed.
- Multiboot 1 module addresses are still 32-bit; the kernel's 0xF0000000
  RAM cap is unchanged. This work only changes how the model gets into
  memory at boot.
