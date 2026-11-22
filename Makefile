CC      ?= gcc
B       := build
LIMINE  := vendor/limine
COMMON  := -ffreestanding -fno-stack-protector -fno-stack-check -fno-pic -fno-pie -mcmodel=kernel \
           -mno-red-zone -fno-asynchronous-unwind-tables -Wall -Wextra -Isrc
NOSIMD  := $(COMMON) -O2 -mno-sse -mno-sse2 -mno-mmx -mno-avx -mno-avx2 -mgeneral-regs-only \
           -fno-tree-loop-distribute-patterns
SIMD    := $(COMMON) -O3 -mavx2 -mfma -mf16c -fno-builtin
DEBUG   ?= 0
ifeq ($(DEBUG),1)
NOSIMD  += -DDEBUG_UD2
endif
ifeq ($(DEBUG),ap)
NOSIMD  += -DDEBUG_AP_UD2
endif

EARLY   := main cpu idt uart mem smp
EARLY_O := $(EARLY:%=$(B)/%.o)
LATE_O  := $(B)/math.o $(B)/engine_engine.o $(B)/engine_quant.o $(B)/engine_tokenizer.o $(B)/engine_chat.o

# Hosted build of engine/ + math.c: same ISA/opt flags as the kernel's SIMD objects, libc only in tests/ and platform.h
HOSTENG := -O3 -mavx2 -mfma -mf16c -ffreestanding -fno-builtin -fno-stack-protector -DAV3F8_HOSTED -Wall -Wextra -iquote src
HOSTSRC := src/math.c src/engine/engine.c src/engine/quant.c src/engine/tokenizer.c src/engine/chat.c
host: $(B)/host_main
$(B)/host_main: tests/host_main.c $(HOSTSRC) $(wildcard src/*.h src/engine/*.h) | $(B)
	mkdir -p $(B)/host
	for f in $(HOSTSRC); do $(CC) $(HOSTENG) -c $$f -o $(B)/host/$$(basename $$f .c).o || exit 1; done
	@nm -u $(B)/host/*.o | grep -E ' U (sinf|cosf|expf|powf|sqrtf|fabsf)$$' && { echo "FAIL: engine references libm"; exit 1; } || true
	$(CC) -O2 -mavx2 -mfma -Wall -Wextra -iquote src -DAV3F8_HOSTED tests/host_main.c $(B)/host/*.o -lm -o $@

all: $(B)/avx3f8.elf

# QEMU vCPUs: keep equal to the kernel's thread count (parked vCPUs burn host CPU). See THREADS in src/main.c
SMP     ?= 6
MODEL   ?= qwen3
PROMPT  ?= Once upon a time
STEPS   ?= 128
$(B)/cfg: FORCE | $(B)
	@echo '$(PROMPT)|$(STEPS)|$(DEBUG)|$(NOVNNI)|$(NOKV16)|$(TEMP)|$(TOPK)|$(SEED)|$(ONESHOT)|$(CTX)|$(THREADS)|$(HASH)' | cmp -s - $@ || echo '$(PROMPT)|$(STEPS)|$(DEBUG)|$(NOVNNI)|$(NOKV16)|$(TEMP)|$(TOPK)|$(SEED)|$(ONESHOT)|$(CTX)|$(THREADS)|$(HASH)' > $@
FORCE:
# every object depends on the compile flags, so switching DEBUG / flags can never leave a stale object behind
$(B)/flags: FORCE | $(B)
	@echo '$(NOSIMD)|$(SIMD)' | cmp -s - $@ || echo '$(NOSIMD)|$(SIMD)' > $@
$(B)/main.o: src/main.c $(wildcard src/*.h) $(B)/cfg $(B)/flags | $(B)
	$(CC) $(NOSIMD) -DPROMPT='"$(PROMPT)"' -DSTEPS=$(STEPS) $(if $(NOVNNI),-DNOVNNI) $(if $(ONESHOT),-DONESHOT) $(if $(CTX),-DCTX=$(CTX)) $(if $(THREADS),-DTHREADS=$(THREADS)) $(if $(HASH),-DLOGITS_HASH) $(if $(NOKV16),-DNOKV16) $(if $(TEMP),-DTEMP_MILLI=$(TEMP)) $(if $(TOPK),-DTOPK=$(TOPK)) $(if $(SEED),-DSEED=$(SEED)) -c $< -o $@
$(B)/%.o: src/%.c $(wildcard src/*.h) $(B)/flags | $(B)
	$(CC) $(NOSIMD) -c $< -o $@

$(B)/math.o: src/math.c $(wildcard src/*.h) $(B)/flags | $(B)
	$(CC) $(SIMD) -c $< -o $@

$(B)/engine_%.o: src/engine/%.c $(wildcard src/*.h src/engine/*.h src/engine/*.inc) $(B)/flags | $(B)
	$(CC) $(SIMD) -c $< -o $@

$(B):
	mkdir -p $(B)

$(B)/avx3f8.elf: $(EARLY_O) $(LATE_O) linker.ld
	ld -nostdlib -static -z max-page-size=0x1000 --no-warn-rwx-segments -T linker.ld $(EARLY_O) $(LATE_O) -o $@
	@$(MAKE) --no-print-directory check-nosimd

# early objects run before AVX is unlocked and in interrupt context: no vector registers/instructions allowed
check-nosimd:
	@for o in $(EARLY_O); do \
	  if objdump -d $$o | grep -Eq '%[xyz]mm|\bv[a-z0-9]+(ps|pd|ss|sd|dqa|dqu)\b'; then echo "FAIL: SIMD in $$o"; exit 1; fi; \
	done; echo "check-nosimd: ok ($(EARLY_O))"

$(LIMINE)/limine: $(LIMINE)/limine.c
	$(MAKE) -C $(LIMINE) limine

iso: $(B)/avx3f8.iso
$(B)/avx3f8.iso: $(B)/avx3f8.elf boot/limine.conf $(B)/models/$(MODEL).model $(B)/models/$(MODEL).tok $(LIMINE)/limine
	rm -rf $(B)/iso && mkdir -p $(B)/iso/boot/limine $(B)/iso/EFI/BOOT
	cp $(B)/avx3f8.elf $(B)/iso/boot/
	cp $(B)/models/$(MODEL).model $(B)/iso/boot/model.bin
	cp $(B)/models/$(MODEL).tok $(B)/iso/boot/tok.bin
	cp boot/limine.conf $(B)/iso/boot/limine/limine.conf
	cp $(LIMINE)/limine-bios.sys $(LIMINE)/limine-bios-cd.bin $(LIMINE)/limine-uefi-cd.bin $(B)/iso/boot/limine/
	cp $(LIMINE)/BOOTX64.EFI $(B)/iso/EFI/BOOT/
	xorriso -as mkisofs -R -r -J -b boot/limine/limine-bios-cd.bin -no-emul-boot -boot-load-size 4 \
	  -boot-info-table --efi-boot boot/limine/limine-uefi-cd.bin -efi-boot-part \
	  --efi-boot-image --protective-msdos-label $(B)/iso -o $@ -quiet
	$(LIMINE)/limine bios-install $@

QEMU_ACCEL := $(if $(wildcard /dev/kvm),$(if $(shell test -w /dev/kvm && echo y),-enable-kvm -cpu host,-cpu max),-cpu max)
MEM     ?= 2G
QEMU    := qemu-system-x86_64 -M q35 -m $(MEM) $(QEMU_ACCEL) -smp $(SMP) -display none -boot d \
           -d int,cpu_reset -no-reboot -D $(B)/qemu.log -device isa-debug-exit,iobase=0xf4,iosize=0x04

run: $(B)/avx3f8.iso
	$(QEMU) -nographic -serial mon:stdio -cdrom $< || [ $$? -eq 1 ]   # isa-debug-exit reports a clean /quit as status 1

# serial goes to a file; TIMEOUT seconds then kill
ISO ?= $(B)/avx3f8.iso
test: $(ISO)
	-timeout $(or $(TIMEOUT),10) $(QEMU) -serial file:$(B)/serial.log -cdrom $<
	@cat $(B)/serial.log

# keeps build/models: re-exporting the checkpoints takes minutes (`make distclean` removes everything)
clean:
	find $(B) -mindepth 1 -maxdepth 1 ! -name models -exec rm -rf {} + 2>/dev/null || true

distclean:
	rm -rf $(B)

.PHONY: all host iso run test clean distclean check-nosimd
