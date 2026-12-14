# --- Cross-platform toolchain detection ---
# Linux  : GNU binutils (ld, objcopy) supports all ELF and linker-script flags natively.
# macOS  : Apple ld/objcopy only targets Mach-O; use LLVM (ld.lld, llvm-objcopy) or mold.
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

#Default to using kvm if we are running on Linux and the architecture is x86_64.
ifeq ($(UNAME_S),Linux)
	ifeq ($(UNAME_M),x86_64)
		QEMU_ACCEL := -enable-kvm -cpu host
	endif
endif

#For macOS, we use TCG or HVF depending on the architecture.
ifeq ($(UNAME_S),Darwin)
        ifeq ($(UNAME_M),arm64)
                QEMU_ACCEL := -accel tcg,thread=multi -cpu max
        endif
        ifeq ($(UNAME_M),x86_64)
                QEMU_ACCEL := -accel hvf -cpu host
        endif 
endif

ifeq ($(UNAME_S),Darwin)
  LLVM_BIN := $(firstword \
    $(wildcard /opt/homebrew/opt/llvm/bin) \
    $(wildcard /usr/local/opt/llvm/bin) \
    $(wildcard /opt/local/libexec/llvm-devel/bin) \
    $(wildcard /opt/local/libexec/llvm-21/bin) \
    $(wildcard /opt/local/libexec/llvm-19/bin) \
    $(wildcard /opt/local/libexec/llvm-18/bin) \
    $(wildcard /opt/local/libexec/llvm-17/bin) \
    $(patsubst %/,%,$(dir $(shell command -v ld.lld 2>/dev/null))) \
  )
  LLD_BIN := $(firstword \
	$(wildcard /opt/homebrew/opt/lld/bin) \
	$(wildcard /usr/local/opt/lld/bin) \
    $(wildcard $(LLVM_BIN)) \
    $(patsubst %/,%,$(dir $(shell command -v ld.lld 2>/dev/null))) \
  )
  OS_LD   := $(if $(LLD_BIN),$(LLD_BIN)/ld.lld,ld.lld)
  OBJCOPY := $(if $(LLVM_BIN),$(LLVM_BIN)/llvm-objcopy,llvm-objcopy)
  LD      := $(if $(shell command -v mold 2>/dev/null),mold,$(OS_LD))
else
  LD      := ld
  OBJCOPY := objcopy
  OS_LD   := ld
endif

NASM := nasm

LDFLAGS := --gc-sections -s -z noexecstack -z noseparate-code
BUILD   := build

# MODEL_ARCH selects the bare-metal kernel: qwen3 (default, .asmbin v1/v2, Qwen3-0.6B) or
# qwen35 (-DQWEN35=1, .asmbin v3, Qwen3.5-2B: DeltaNet + gated attention). `make os-qwen35` builds the latter.
MODEL_ARCH ?= qwen3
ifeq ($(MODEL_ARCH),qwen35)
OS_SUFFIX := -qwen35
MODEL     ?= models/qwen35-2b-q8_0-v3.asmbin
# the ~2 GB module needs a 4G guest
RAM       ?= 4G
endif

# Portable defaults (override on CLI, e.g. make inference FAST_Q8=0)
FAST_Q8 ?= 1
AVX1    ?= 0
# SSE2=1: x86-64 BASELINE build of Phase 1 (`make inference`) and the bare-metal OS
# (`make os`): no AVX/AVX2/FMA/F16C/SSSE3 at all, so it runs on any x86-64 CPU (Core 2,
# Athlon 64/Phenom, ...). Implies FAST_Q8=1 and uses shared/matmul_sse2.asm. Q8_0 and
# Q4_0 (`make test-q4 SSE2=1`); test-math / test-q8r (AVX2 harnesses) and Phase 3 (train)
# have no SSE2 build:
#   make BUILD=build-sse2 SSE2=1 inference os
SSE2    ?= 0
ifeq ($(SSE2),1)
FAST_Q8 := 1
MATMUL_SRC := matmul_sse2
ifeq ($(AVX1),1)
$(error SSE2=1 and AVX1=1 are different baselines; pick one)
endif
else
MATMUL_SRC := matmul
endif
# the qwen35 kernel's DeltaNet and attention paths are AVX2/FMA only
ifeq ($(MODEL_ARCH),qwen35)
ifneq ($(filter 1,$(SSE2) $(AVX1)),)
$(error MODEL_ARCH=qwen35 needs AVX2: build it without SSE2=1 or AVX1=1)
endif
endif
MODEL   ?= models/qwen3-0.6b-q8_0.asmbin
DATA    ?= data/tinyshakespeare.txt
SMP     ?= 16
RAM     ?= 2G
CMDLINE ?=
CHAT_SESSIONS ?= 1
# Optional bare-metal features, independent of each other, each built in its own directory; with
# all off the kernel has none of their code:
#   TLOG=1  token log and /tlog (tlog= tlog_wrap= boot options)
#   NET=1   network drivers (PCI cards) and /net (ip= gw=)
#   NIC_LOG=1  with NET=1: the Intel driver's step-by-step [i219] log on COM1 (off by default)
#   KVM_IDLE=1  halt idle vCPUs at the console on KVM with xAPIC
TLOG ?= 0
NET ?= 0
NIC_LOG ?= 0
KVM_IDLE ?= 0

ifneq ($(words $(CHAT_SESSIONS)),1)
$(error CHAT_SESSIONS must be one integer from 1 to 4)
endif
ifeq ($(filter 1 2 3 4,$(CHAT_SESSIONS)),)
$(error CHAT_SESSIONS must be an integer from 1 to 4)
endif
ifneq ($(words $(NET)),1)
$(error NET must be 0 or 1)
endif
ifeq ($(filter 0 1,$(NET)),)
$(error NET must be 0 or 1)
endif
ifneq ($(words $(TLOG)),1)
$(error TLOG must be 0 or 1)
endif
ifeq ($(filter 0 1,$(TLOG)),)
$(error TLOG must be 0 or 1)
endif

# Stamp file tracks FAST_Q8 / AVX1 / SSE2 compile-time toggles so toggling rebuilds cleanly
FAST_Q8_STAMP := $(BUILD)/.cfg_q8_$(FAST_Q8)_avx1_$(AVX1)_sse2_$(SSE2)
CHAT_SESSIONS_STAMP := $(BUILD)/.chat_sessions_$(CHAT_SESSIONS)

# --- Shared x86-64 NASM modules ---
SHARED_DIR := shared
AFLAGS     := -f elf64 -DFAST_Q8=$(FAST_Q8) -DAVX1=$(AVX1) -DSSE2=$(SSE2) -I$(SHARED_DIR)/

# --- Phase 1: Qwen3-0.6B Linux Inference Engine (12 KB static ELF) ---
ifeq ($(FAST_Q8):$(AVX1):$(SSE2),1:0:0)
AFLAGS += -DQ1_CPU
GGUF_CHECK_ARGS :=
else
GGUF_CHECK_ARGS := --expect-q1-rejection
endif
ifeq ($(FAST_Q8),0)
GGUF_CHECK_ARGS += --expect-q4-rejection
endif
P1_DIR  := 01-qwen3-inference
TARGET  := $(BUILD)/asm-llm
TEST    := $(BUILD)/test_math
TEST_Q4 := $(BUILD)/test_q4
TEST_Q8R := $(BUILD)/test_q8r

P1_SHARED_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/matmul.o \
	$(BUILD)/threads.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/pretok.o \
	$(BUILD)/transformer.o

P1_OBJS := $(P1_SHARED_OBJS) $(BUILD)/main.o

TEST_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/matmul.o \
	$(BUILD)/test_math.o

TEST_Q4_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/matmul.o \
	$(BUILD)/test_q4.o

TEST_Q8R_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/matmul.o \
	$(BUILD)/test_q8r.o

# --- Phase 2: Bare-Metal Bootable LLM OS (22 KB Multiboot 1 kernel) ---
P2_DIR     := 02-baremetal-os
ifeq ($(TLOG),1)
OS_SUFFIX := $(OS_SUFFIX)-tlog
endif
ifeq ($(NET),1)
OS_SUFFIX := $(OS_SUFFIX)-net
ifeq ($(NIC_LOG),1)
OS_SUFFIX := $(OS_SUFFIX)-niclog
endif
endif
ifeq ($(KVM_IDLE),1)
IDLE_SUFFIX := -idle
OS_SUFFIX := $(OS_SUFFIX)$(IDLE_SUFFIX)
endif
OS_BUILD   := $(BUILD)/os$(OS_SUFFIX)
OS_ELF64   := $(OS_BUILD)/asm-llm-os.elf64
OS_ELF     := $(BUILD)/asm-llm-os$(OS_SUFFIX).elf
OS_ISO     := $(BUILD)/asm-llm-os$(OS_SUFFIX).iso
OS_AFLAGS  := -f elf64 -DBARE_METAL -DFAST_Q8=$(FAST_Q8) -DAVX1=$(AVX1) -DSSE2=$(SSE2) -DMAX_CHAT_SESSIONS=$(CHAT_SESSIONS) -DTLOG=$(TLOG) -DNET=$(NET) -I$(SHARED_DIR)/ -I$(P2_DIR)/
ifeq ($(MODEL_ARCH),qwen35)
OS_AFLAGS  += -DQWEN35=1
endif
ifeq ($(KVM_IDLE),1)
OS_AFLAGS  += -DKVM_IDLE=1
endif
ifeq ($(NIC_LOG),1)
OS_AFLAGS  += -DNIC_LOG=1
endif
OS_LDFLAGS := -m elf_x86_64 -T $(P2_DIR)/linker.ld --gc-sections -s -z max-page-size=0x1000 -z noexecstack

OS_OBJS := \
	$(OS_BUILD)/boot.o \
	$(OS_BUILD)/drivers.o \
	$(OS_BUILD)/fbcon.o \
	$(OS_BUILD)/runtime.o \
	$(OS_BUILD)/smp.o \
	$(OS_BUILD)/cpupm.o \
	$(OS_BUILD)/kernel.o \
	$(OS_BUILD)/math.o \
	$(OS_BUILD)/matmul.o \
	$(OS_BUILD)/tokenizer.o \
	$(OS_BUILD)/transformer.o \
	$(OS_BUILD)/ctxshift.o \
	$(OS_BUILD)/usb2ps2.o \
	$(OS_BUILD)/xhci.o \
	$(OS_BUILD)/xhci_drivers_hid.o \
	$(OS_BUILD)/pci.o
ifeq ($(TLOG),1)
OS_OBJS += $(OS_BUILD)/tlog.o $(OS_BUILD)/tlogcmd.o
ifeq ($(NET),1)
OS_OBJS += $(OS_BUILD)/tlognet.o $(OS_BUILD)/tokxfer.o   # /tlog send, load, host=
endif
endif

# NET=1 adds the network drivers (shared/net/) and /net (02-baremetal-os/net/)
NET_CORE    := nic nicutil netstack dhcp
NET_DRIVERS := virtio_net i219
ifeq ($(NET),1)
OS_OBJS += $(OS_BUILD)/netcmd.o $(foreach m,$(NET_CORE) $(NET_DRIVERS),$(OS_BUILD)/$(m).o)
endif

# --- Phase 3: Pure x86-64 Mini-GPT Training & Inference Engine (32 KB ELF) ---
P3_DIR       := 03-minigpt-train
TRAIN_BUILD  := $(BUILD)/train
TRAIN_TARGET := $(BUILD)/asm-gpt-train
TRAIN_AFLAGS := -f elf64 -I$(SHARED_DIR)/ -I$(P3_DIR)/

TRAIN_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(TRAIN_BUILD)/sgemm.o \
	$(TRAIN_BUILD)/kernels.o \
	$(TRAIN_BUILD)/model.o \
	$(TRAIN_BUILD)/tui.o \
	$(TRAIN_BUILD)/main.o

.PHONY: fuzz-net fuzz-net-run all inference test-math test-q4 test-q8r check os os-qwen35 os-check os-iso os-iso-dual os-run isa-check train train-check check-all export-check qwen3-8b-check pretok-check long-prompt-check bpe-check nettest clean

all: inference $(TEST) os train

# --- Phase 1 Targets ---
inference: $(TARGET)

test-math: $(TEST)

$(BUILD):
	mkdir -p $(BUILD)

$(FAST_Q8_STAMP): | $(BUILD)
	rm -f $(BUILD)/.cfg_* $(BUILD)/.fast_q8_* && touch $@

$(CHAT_SESSIONS_STAMP): | $(BUILD)
	rm -f $(BUILD)/.chat_sessions_* && touch $@

$(BUILD)/%.o: $(SHARED_DIR)/%.asm $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(SHARED_DIR)/sse2_compat.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

# SSE2=1 links the SSE2 kernels (shared/matmul_sse2.asm) under the same object name
$(BUILD)/matmul.o: $(SHARED_DIR)/$(MATMUL_SRC).asm $(SHARED_DIR)/requant_q4k.inc $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/main.o: $(P1_DIR)/main.asm $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(SHARED_DIR)/sse2_compat.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/pretok.o: $(SHARED_DIR)/unicode.inc

$(BUILD)/test_math.o: $(P1_DIR)/test_math.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD) test-math-sse2-guard
	$(NASM) $(AFLAGS) $< -o $@

# test_math.asm drives the kernels through ymm registers (fast_expf_avx2 etc.)
.PHONY: test-math-sse2-guard
test-math-sse2-guard:
	@test "$(SSE2)" != 1 || { echo "test-math has no SSE2 build (its harness calls the AVX2 kernels)" >&2; exit 2; }

$(TARGET): $(P1_OBJS)
	$(LD) $(LDFLAGS) $(P1_OBJS) -o $@

$(TEST): $(TEST_OBJS)
	$(LD) $(LDFLAGS) $(TEST_OBJS) -o $@

$(BUILD)/test_q4.o: $(P1_DIR)/test_q4.asm $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(FAST_Q8_STAMP) | $(BUILD) q4-build-guard
	$(NASM) $(AFLAGS) $< -o $@

$(TEST_Q4): $(TEST_Q4_OBJS) | q4-build-guard
	$(LD) $(LDFLAGS) $(TEST_Q4_OBJS) -o $@

.PHONY: q4-build-guard
q4-build-guard:
	@test "$(FAST_Q8)" = 1 || { echo "test-q4 requires FAST_Q8=1" >&2; exit 2; }

test-q4: q4-build-guard $(TEST_Q4)
	python3 scripts/test_q4.py --bin $(TEST_Q4) $(if $(filter 1,$(AVX1)),--avx1) $(if $(filter 1,$(SSE2)),--sse2)

# Batched Q8_0 matmul vs the 1-token kernel at 15/16/17 rows x tokens
# (q8r_vnni_range's tile edges on AVX-512 VNNI CPUs, AVX2 elsewhere)
$(BUILD)/test_q8r.o: $(P1_DIR)/test_q8r.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD) q8r-avx-guard
	$(NASM) $(AFLAGS) $< -o $@

$(TEST_Q8R): $(TEST_Q8R_OBJS) | q8r-avx-guard
	$(LD) $(LDFLAGS) $(TEST_Q8R_OBJS) -o $@

.PHONY: q8r-avx-guard
q8r-avx-guard:
	@test "$(AVX1)" != 1 -a "$(SSE2)" != 1 -a "$(FAST_Q8)" = 1 || { echo "test-q8r requires the AVX2 FAST_Q8=1 build" >&2; exit 2; }

test-q8r: $(TEST_Q8R)
	python3 scripts/test_q8r.py --bin $(TEST_Q8R)

check: $(TARGET)
	ls -la $(TARGET)
	file $(TARGET)
	readelf -d $(TARGET) || true
	wc -l $(SHARED_DIR)/*.asm $(SHARED_DIR)/*.inc $(P1_DIR)/*.asm

# --- Phase 2 Targets ---
$(OS_BUILD):
	mkdir -p $(OS_BUILD)

$(OS_BUILD)/kernel.o: $(P2_DIR)/headcmd.inc

$(OS_BUILD)/%.o: $(P2_DIR)/%.asm $(P2_DIR)/os_constants.inc $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(SHARED_DIR)/sse2_compat.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/fbcon.o: $(P2_DIR)/font8x8.inc

$(OS_BUILD)/boot.o $(OS_BUILD)/kernel.o: $(P2_DIR)/uefi_handoff.inc
$(OS_BUILD)/kernel.o: $(P2_DIR)/pcicmd.inc

# both are assembled with MAX_CHAT_SESSIONS: tlogcmd.o picks the current session's ring with it
$(OS_BUILD)/kernel.o $(OS_BUILD)/tlogcmd.o: $(CHAT_SESSIONS_STAMP)

$(OS_BUILD)/math.o: $(SHARED_DIR)/math.asm $(SHARED_DIR)/isa.inc $(SHARED_DIR)/sse2_compat.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/matmul.o: $(SHARED_DIR)/$(MATMUL_SRC).asm $(SHARED_DIR)/requant_q4k.inc $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/tokenizer.o: $(SHARED_DIR)/tokenizer.asm $(SHARED_DIR)/constants.inc | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/ctxshift.o: $(SHARED_DIR)/ctxshift.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/tlog.o: $(SHARED_DIR)/tlog/tlog.asm | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/tlogcmd.o: $(P2_DIR)/tlog/tlogcmd.asm $(P2_DIR)/os_constants.inc | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/tlognet.o: $(P2_DIR)/tlog/tlognet.asm | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/netcmd.o: $(P2_DIR)/net/netcmd.asm | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/tokxfer.o: $(SHARED_DIR)/net/tokxfer.asm | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(foreach m,$(NET_CORE),$(OS_BUILD)/$(m).o): $(OS_BUILD)/%.o: $(SHARED_DIR)/net/%.asm | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/pci.o: $(SHARED_DIR)/pci/pci.asm | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(foreach m,$(NET_DRIVERS),$(OS_BUILD)/$(m).o): $(OS_BUILD)/%.o: $(SHARED_DIR)/net/drivers/%.asm | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(foreach m,usb2ps2 xhci xhci_drivers_hid,$(OS_BUILD)/$(m).o): $(OS_BUILD)/%.o: $(SHARED_DIR)/usb/%.asm $(SHARED_DIR)/usb/xhci.inc | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) -I$(SHARED_DIR)/usb/ $< -o $@

$(OS_BUILD)/transformer.o: $(SHARED_DIR)/transformer.asm $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(SHARED_DIR)/sse2_compat.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_ELF64): $(OS_OBJS) $(P2_DIR)/linker.ld
	$(OS_LD) $(OS_LDFLAGS) $(OS_OBJS) -o $@

$(OS_ELF): $(OS_ELF64)
	$(OBJCOPY) -O elf32-i386 $< $@

os: $(OS_ELF)

os-qwen35:
	$(MAKE) os MODEL_ARCH=qwen35

os-check: $(OS_ELF)
	ls -la $(OS_ELF)
	file $(OS_ELF)
	readelf -S $(OS_ELF)
	readelf -l $(OS_ELF)
	readelf -d $(OS_ELF) || true
	wc -l $(P2_DIR)/*.asm $(P2_DIR)/*.inc $(P2_DIR)/linker.ld

os-iso: $(OS_ELF)
	bash scripts/mkiso.sh "$(OS_ELF)" "$(MODEL)" "$(OS_ISO)" '$(CMDLINE)'

# Scan built binaries for instructions outside the selected baseline.
#   AVX1=1: Phase 1 + Phase 2 binaries against the AVX1 (Sandy Bridge) profile
#   SSE2=1: Phase 1 + Phase 2 binaries against the x86-64 SSE2 profile
# need-isa comes first, so a run without AVX1=1 / SSE2=1 stops before it rebuilds anything
ifeq ($(SSE2),1)
isa-check: need-isa $(TARGET) $(OS_ELF)
	python3 scripts/check_isa.py --profile sse2 $(TARGET) $(OS_ELF)
else
isa-check: need-isa $(TARGET) $(OS_ELF)
	python3 scripts/check_isa.py --profile avx1 $(TARGET) $(OS_ELF)
endif

.PHONY: need-isa
need-isa:
	@test "$(AVX1)" = 1 -o "$(SSE2)" = 1 || { echo "isa-check needs AVX1=1 or SSE2=1 (it scans the AVX1 / SSE2 binaries)" >&2; exit 2; }

# One ISO with a GRUB menu: MODEL on the default kernel (Qwen3) and MODEL2 on the qwen35 kernel
# (Qwen3.5-2B); needs a 4G+ VM
MODEL2  ?= models/qwen35-2b-q8_0-v3.asmbin
os-iso-dual:
	$(MAKE) os
	$(MAKE) os-qwen35
	KERNEL2=$(BUILD)/asm-llm-os-qwen35$(IDLE_SUFFIX).elf MODEL2="$(MODEL2)" \
	  bash scripts/mkiso.sh $(BUILD)/asm-llm-os$(IDLE_SUFFIX).elf "$(MODEL)" $(BUILD)/asm-llm-os-dual$(IDLE_SUFFIX).iso '$(CMDLINE)'

os-run: $(OS_ELF)
	qemu-system-x86_64 $(QEMU_ACCEL) -m $(RAM) -smp $(SMP) \
		-kernel $(OS_ELF) -initrd "$(MODEL)" \
		-append '$(CMDLINE)' -nographic

# --- Phase 3 Targets ---
$(TRAIN_BUILD):
	mkdir -p $(TRAIN_BUILD)

$(TRAIN_BUILD)/%.o: $(P3_DIR)/%.asm $(P3_DIR)/train_constants.inc $(SHARED_DIR)/constants.inc | $(TRAIN_BUILD)
	$(NASM) $(TRAIN_AFLAGS) $< -o $@

$(TRAIN_TARGET): $(TRAIN_OBJS)
	$(LD) $(LDFLAGS) $(TRAIN_OBJS) -o $@

train: $(TRAIN_TARGET)

# Phase 3 has its own AVX2 + FMA kernels; an AVX1/SSE2 math.o would make a mixed, untested trainer
$(TRAIN_TARGET): | avx1-guard
.PHONY: avx1-guard
avx1-guard:
	@test "$(AVX1)" != 1 -a "$(SSE2)" != 1 || { echo "Phase 3 (train) has no AVX1/SSE2 build; build it without AVX1=1 / SSE2=1" >&2; exit 2; }

train-check: $(TRAIN_TARGET)
	ls -la $(TRAIN_TARGET)
	file $(TRAIN_TARGET)
	readelf -d $(TRAIN_TARGET) || true
	readelf -S $(TRAIN_TARGET)
	wc -l $(P3_DIR)/*.asm $(P3_DIR)/*.inc

check-all: check os-check train-check

# Compact Qwen3-8B shape/stride/untied-head contract; no large weights needed.
qwen3-8b-check:
	python3 scripts/test_qwen3_8b_geometry.py

# Offline exporters on fabricated checkpoints with Phase 1 loader checks.
export-check: $(TARGET) qwen3-8b-check
	python3 scripts/test_export.py --work $(BUILD)/export-test --engine $(TARGET)
	python3 scripts/test_q4k_head.py --work $(BUILD)/q4khead-test --engine $(TARGET)
	python3 scripts/test_verify_export_qwen35.py --work $(BUILD)/verify-qwen35-test
	python3 scripts/test_export_gguf_qwen3.py --engine $(TARGET) $(GGUF_CHECK_ARGS)

# --pretok against the reference tokenizer (Hugging Face `tokenizers`; skipped
# without it) and the default against plain BPE, on a fabricated model.
pretok-check: $(TARGET)
	python3 scripts/test_pretok.py $(TARGET)

# Prompts of more than 8192 bytes (MAX_PROMPT_TOKENS) against a BPE in Python
# on the model's merge table, with and without --pretok; prompts of more than
# 8192 tokens refused. On a fabricated model.
long-prompt-check: $(TARGET)
	python3 scripts/test_long_prompt.py $(TARGET)

# Export the scan oracle only in the test copies of the real tokenizer objects.
$(BUILD)/test_bpe_bind.o: scripts/test_bpe_bind.asm $(SHARED_DIR)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/test_bpe_host.so: $(BUILD)/tokenizer.o $(BUILD)/test_bpe_bind.o $(BUILD)/pretok.o
	$(OBJCOPY) --globalize-symbol=tok_bpe_scan $< $@.o
	$(LD) -shared -Bsymbolic -z defs -z noexecstack -o $@ $@.o $(filter-out $<,$^)

$(BUILD)/test_bpe_os.so: $(OS_BUILD)/tokenizer.o $(BUILD)/test_bpe_bind.o
	$(OBJCOPY) --globalize-symbol=tok_bpe_scan --globalize-symbol=bpe_os_work $< $@.o
	$(LD) -shared -Bsymbolic -z defs -z noexecstack -o $@ $@.o $(filter-out $<,$^)

bpe-check: $(BUILD)/test_bpe_host.so $(BUILD)/test_bpe_os.so
	python3 scripts/test_bpe.py $^

# Parser fuzzers for the network stack (shared/net/fuzz/): the real netstack.asm, dhcp.asm and
# tokxfer.asm are linked into a shared object with a stand-in for the card, and fuzz_net.py drives
# them through ctypes. `fuzz-net` replays the committed seeds (the CI gate); `fuzz-net-run`
# mutates them for FUZZ_SECONDS. Needs nasm, ld and python3 only.
FUZZ_SECONDS ?= 30
NETFUZZ_DIR  := shared/net/fuzz
NETFUZZ_SO   := $(BUILD)/netfuzz/libnetfuzz.so
NETFUZZ_OBJ  := $(addprefix $(BUILD)/netfuzz/,nicshim.o netstack.o dhcp.o tokxfer.o)

$(BUILD)/netfuzz/nicshim.o: $(NETFUZZ_DIR)/nicshim.asm
	mkdir -p $(BUILD)/netfuzz
	$(NASM) -Werror -f elf64 $< -o $@
$(BUILD)/netfuzz/%.o: shared/net/%.asm
	mkdir -p $(BUILD)/netfuzz
	$(NASM) -Werror -f elf64 $< -o $@
$(NETFUZZ_SO): $(NETFUZZ_OBJ)
	ld -shared -Bsymbolic -z noexecstack -o $@ $^

fuzz-net: $(NETFUZZ_SO)
	NETFUZZ_SO=$(NETFUZZ_SO) python3 $(NETFUZZ_DIR)/fuzz_net.py replay $(NETFUZZ_DIR)/corpus/*

# A failing input is saved in build/netfuzz/.
fuzz-net-run: $(NETFUZZ_SO)
	NETFUZZ_SO=$(NETFUZZ_SO) python3 $(NETFUZZ_DIR)/fuzz_net.py run --seconds $(FUZZ_SECONDS) --dir $(BUILD)/netfuzz $(NETFUZZ_DIR)/corpus/*

# nettest: a boot image that only tests the network (no model), shared/net/nettest/.
# nettest.elf draws on the screen; nettest-serial.elf also writes to COM1 (QEMU -kernel).
# It links the drivers listed in NET_DRIVERS, so a driver that is not in the tree is simply
# not in the image; the r8169 and USB Ethernet detail lines are built only with those drivers.
NT_DIR   := $(SHARED_DIR)/net/nettest
NT_BUILD := $(BUILD)/nettest
NT_USB   := $(filter usb_ecm,$(NET_DRIVERS))
NT_MODS  := $(addprefix $(NT_BUILD)/,pci.o $(addsuffix .o,$(NET_CORE) $(NET_DRIVERS)))
NT_FLAGS := $(if $(filter r8169,$(NET_DRIVERS)),-DNT_R8169) $(if $(NT_USB),-DNT_USB)
ifneq ($(NT_USB),)
NT_MODS  += $(addprefix $(NT_BUILD)/,xhci_drivers_net.o xhci.o usb2ps2.o)
endif
NT_AS     = $(NASM) -f elf64 -DBARE_METAL -I$(SHARED_DIR)/usb/ $< -o $@
NT_DEPS  := $(wildcard $(SHARED_DIR)/usb/xhci.inc)

nettest: $(BUILD)/nettest.elf $(BUILD)/nettest-serial.elf

$(NT_BUILD):
	mkdir -p $@

$(NT_BUILD)/video.o: $(NT_DIR)/nettest.asm $(P2_DIR)/font8x8.inc | $(NT_BUILD)
	$(NASM) -f elf64 $(NT_FLAGS) -I$(P2_DIR)/ $< -o $@

$(NT_BUILD)/serial.o: $(NT_DIR)/nettest.asm $(P2_DIR)/font8x8.inc | $(NT_BUILD)
	$(NASM) -f elf64 -DNOVIDEO $(NT_FLAGS) -I$(P2_DIR)/ $< -o $@

$(NT_BUILD)/%.o: $(SHARED_DIR)/net/%.asm $(NT_DEPS) | $(NT_BUILD)
	$(NT_AS)

$(NT_BUILD)/pci.o: $(SHARED_DIR)/pci/pci.asm | $(NT_BUILD)
	$(NT_AS)

$(NT_BUILD)/%.o: $(SHARED_DIR)/net/drivers/%.asm $(NT_DEPS) | $(NT_BUILD)
	$(NT_AS)

$(NT_BUILD)/%.o: $(SHARED_DIR)/usb/%.asm $(NT_DEPS) | $(NT_BUILD)
	$(NT_AS)

# linked as ELF64, then rewritten as the ELF32 that Multiboot 1 loaders take
$(BUILD)/nettest.elf: $(NT_BUILD)/video.o $(NT_MODS) $(NT_DIR)/linker.ld
$(BUILD)/nettest-serial.elf: $(NT_BUILD)/serial.o $(NT_MODS) $(NT_DIR)/linker.ld
$(BUILD)/nettest.elf $(BUILD)/nettest-serial.elf:
	$(OS_LD) -m elf_x86_64 -T $(NT_DIR)/linker.ld -z max-page-size=0x1000 -z noexecstack $(filter %.o,$^) -o $@.elf64
	$(OBJCOPY) -O elf32-i386 $@.elf64 $@

clean:
	rm -rf $(BUILD)
