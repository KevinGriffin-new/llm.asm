; ============================================================================
; os/kernel.asm â€” asm-llm OS v2.0 Bare-Metal Kernel, Boot Banner & REPL
;
; Boots directly on x86-64 hardware / QEMU KVM via Multiboot 1 (no OS, no libc):
;   - Initializes COM1 Serial + 80x25 Color VGA + PIT/RDTSC Timer + SMP APIC
;   - Parses Multiboot 1 cmdline & binds .asmbin Q8_0 model zero-copy from RAM
;   - Displays color system & model boot banner
;   - Runs batch cmdline prompt (with optional clean QEMU ACPI shutdown) or
;     interactive bare-metal REPL console accepting both Serial and PS/2 input
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "os_constants.inc"
%include "isa.inc"
%include "uefi_handoff.inc"

%ifndef FAST_Q8
%define FAST_Q8 1
%endif
%ifndef SSE2
%define SSE2 0
%endif
%ifdef QWEN35
%define REPORT_MODEL_ERROR
%elif SSE2 || AVX1 || FAST_Q8 == 0
%define REPORT_MODEL_ERROR
%endif

%ifndef MAX_CHAT_SESSIONS
%define MAX_CHAT_SESSIONS 1
%endif
%if MAX_CHAT_SESSIONS < 1
%error "MAX_CHAT_SESSIONS must be at least 1"
%elif MAX_CHAT_SESSIONS > 4
%error "MAX_CHAT_SESSIONS cannot exceed 4"
%endif
%if MAX_CHAT_SESSIONS > 1
%define SESSION_ACTIVE 0
%define SESSION_CHAT_POS 8
%define SESSION_MAX_TOK 16
%define SESSION_RNG 24
%define SESSION_TEMP 32
%define SESSION_TOPP 36
%define SESSION_THINK 40
%define SESSION_RAW 44
%define SESSION_SINGLE_TURN 48
%define SESSION_PRINT_TOKENS 52
%define SESSION_TRUNC_POS 56
%define SESSION_TOPK 64
%define SESSION_SEED 72
%define SESSION_CTX 80
%define SESSION_CS (SESSION_CTX + CTX_SIZE)   ; ctx_shift turn list (cs_state_save)
%define SESSION_SLOT_SIZE (SESSION_CS + CS_STATE_SIZE)
%endif

extern g_ctx
extern g_mb_magic
extern g_mb_info
extern g_has_avx2_fma
extern g_boot_path
extern g_uefi_model_base
extern g_uefi_model_size
extern g_tsc_mhz
extern g_total_ram_mb
extern g_arena_used_mb
extern g_smp_total_cpus
extern g_smp_online_cpus

extern serial_init
extern usb2ps2_init
extern serial_putc
extern vga_clear
extern fb_init
extern vga_set_color
; optional features (make TLOG=1 / NET=1); with both off none of their hooks below exist
%ifndef TLOG
%define TLOG 0
%endif
%ifndef NET
%define NET 0
%endif
%if TLOG
extern tlogcmd
extern tlogcmd_init
extern tlogcmd_opt
extern tlog_append
%endif
%if NET
extern netcmd
extern netcmd_opt
%endif
extern console_write
extern console_write_cstr
extern console_readline
global completion_commands
global msg_repl_prompt
extern timer_init
extern timer_ns
extern qemu_shutdown
extern machine_reboot
extern check_reboot_key

extern mem_init
extern g_heap_base
extern g_heap_end
extern highmem_test
extern sys_mmap_anon
extern highmem_alloc_test
extern smp_init
extern tp_shutdown
extern model_init
%ifdef REPORT_MODEL_ERROR
extern g_model_err
%endif
extern transformer_forward
extern cs_note_turn
extern cs_shift
extern transformer_prefill
extern g_prefill_batch

extern cpu_pm_init
extern cpu_pm_print_clock
extern cpu_pm_print_banner_tail
extern cpu_pm_enable
extern cpu_pm_disable
extern cpu_pm_mark
extern cpu_pm_effective_mhz
extern g_pm_flags

%if MAX_CHAT_SESSIONS > 1
extern cs_state_save
extern cs_state_restore
%endif
extern kv_reserve
extern kv_trim
extern g_kv_pool_blocks
extern g_kv_free_blocks
extern tok_build_chat_prompt
extern tok_build_chat_prompt_sys
extern tok_write_stdout
extern argmax_f32
extern sample_top_p

extern str_len
extern str_eq
extern parse_u64
extern parse_f32
extern sys_write_all
extern write_cstr
extern write_u64
extern write_f64_2dp
extern write_hex64_raw
extern pci_scan_start
extern pci_scan_next
extern pci_class

%if SSE2
%include "sse2_compat.inc"
%endif

; Prefill slice between Ctrl-R / BREAK checks (a multiple of PREFILL_BATCH_MAX)
%define PREFILL_SLICE 128

section .text

global kernel_main
%if TLOG && MAX_CHAT_SESSIONS > 1
global current_session
%endif

; ============================================================================
; void kernel_main(void)
; ============================================================================
kernel_main:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    ; 1. Early hardware init: COM1 Serial + Color VGA + PIT/RDTSC Timer
    call    serial_init
    call    fb_init                     ; UEFI: draw the console on the GOP framebuffer
    mov     dil, VGA_ATTR_GREY
    call    vga_clear

    ; Check AVX2 + FMA before executing any AVX instructions
    cmp     dword [rel g_has_avx2_fma], 0
    je      .err_no_avx2

    call    timer_init
    call    read_cpu_brand
    mov     edi, [rel g_tsc_mhz]        ; calibrated by timer_init
    call    usb2ps2_init                ; USB keyboard (xHCI) through the PS/2 byte path

    ; 2. Validate Multiboot 1 magic & extract module + cmdline
    cmp     dword [rel g_mb_magic], MB_BOOTLOADER_MAGIC
    jne     .err_multiboot

    mov     r12d, [rel g_mb_info]       ; r12 = Multiboot Info struct (phys addr)

    ; Initialize default kernel options
    mov     byte [rel opt_prompt_buf], 0
    mov     dword [rel opt_has_prompt], 0
    mov     qword [rel opt_max_tok], 128
    mov     qword [rel opt_ctx_len], 2048
    mov     qword [rel opt_req_threads], 0 ; 0 = all online SMP cores
    mov     dword [rel opt_think], 0
    mov     dword [rel opt_raw], 0
    mov     qword [rel opt_shift], 0
    mov     dword [rel opt_single_turn], 0
    mov     dword [rel opt_shutdown], 0
    mov     dword [rel opt_print_toks], 0
%ifdef QWEN35
    mov     dword [rel opt_taps], 0
    mov     dword [rel opt_logits], 0
%endif
    mov     qword [rel g_chat_pos], 0
    mov     dword [rel opt_temp], 0     ; 0.0f = greedy argmax
    mov     eax, 0x3F733333             ; 0.95f
    mov     [rel opt_topp], eax
    mov     qword [rel opt_topk], 0
    mov     qword [rel opt_seed], 42
    mov     qword [rel opt_rng], 42
    mov     dword [rel stat_valid], 0
    mov     byte [rel opt_system_buf], 0

    ; Copy & parse Multiboot cmdline if present (flags bit 2 = 0x04)
    mov     eax, [r12 + MBI_FLAGS]
    test    eax, 0x04
    jz      .no_cmdline
    mov     esi, [r12 + MBI_CMDLINE]
    test    esi, esi
    jz      .no_cmdline
    lea     rdi, [rel g_cmdline_buf]
    mov     ecx, CMDLINE_BUF_SIZE - 1
.copy_cmd:
    mov     al, [rsi]
    mov     [rdi], al
    test    al, al
    jz      .cmd_copied
    inc     rsi
    inc     rdi
    dec     ecx
    jnz     .copy_cmd
    mov     byte [rdi], 0
.cmd_copied:
    call    parse_cmdline
.no_cmdline:

    ; Locate .asmbin: UEFI handoff (full 64-bit base/size, may be > 4 GiB)
    ; or the Multiboot 1 module (32-bit mod_start/mod_end, legacy fallback)
    cmp     dword [rel g_boot_path], BOOT_PATH_UEFI
    jne     .mb1_module
    mov     r13, [rel g_uefi_model_base] ; r13 = model base
    mov     r14, [rel g_uefi_model_size]
    test    r14, r14
    jz      .err_no_module
    add     r14, r13                    ; r14 = model end
    jc      .err_no_module
    jmp     .have_module

.mb1_module:
    ; Locate .asmbin Multiboot module (flags bit 3 = 0x08, mods_count >= 1)
    mov     eax, [r12 + MBI_FLAGS]
    test    eax, 0x08
    jz      .err_no_module
    mov     eax, [r12 + MBI_MODS_COUNT]
    test    eax, eax
    jz      .err_no_module

    mov     eax, [r12 + MBI_MODS_ADDR]  ; ptr to first mb_module_t
    mov     r13d, [rax + MB_MOD_START]  ; r13 = mod_start
    mov     r14d, [rax + MB_MOD_END]    ; r14 = mod_end
.have_module:
    cmp     r14, r13
    jbe     .err_no_module
    mov     [rel g_mod_start], r13
    mov     [rel g_mod_end], r14
    mov     r15, r14
    sub     r15, r13                    ; r15 = mod_size
    mov     [rel g_mod_size], r15

    ; Verify ASML magic in physical RAM before anything else
    cmp     dword [r13 + HDR_MAGIC], ASMBIN_MAGIC
    jne     .err_bad_magic

    ; 3. Initialize bare-metal physical memory bump allocator
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    call    mem_init
    test    rax, rax
    js      .err_oom

    ; High-memory diagnostics: UEFI boots only (the path that places the model
    ; and heap above 4 GiB). Multiboot boots go straight on to SMP + model.
    cmp     dword [rel g_boot_path], BOOT_PATH_UEFI
    jne     .alloc_test_done

    ; Diagnostic: display allocator-selected heap boundaries
    mov     edi, 1
    lea     rsi, [rel msg_heap_base]
    call    write_cstr
    mov     rdi, [rel g_heap_base]
    call    write_hex64_raw

    mov     edi, 1
    lea     rsi, [rel msg_heap_end]
    call    write_cstr
    mov     rdi, [rel g_heap_end]
    call    write_hex64_raw

    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr

    ; 3.5 / 3.6 write to RAM and take heap: only with selftest=1 on the cmdline
    cmp     dword [rel opt_selftest], 0
    je      .alloc_test_done

    ; 3.5 Verify read/write access to RAM above 4 GiB (outside the model)
    mov     rdi, r12
    mov     rsi, r13                    ; mod_start
    mov     rdx, r14                    ; mod_end
    call    highmem_test
    test    rax, rax
    js      .highmem_failed

    push    rdx                         ; Preserve tested address
    mov     edi, 1
    lea     rsi, [rel msg_highmem_pass]
    call    write_cstr
    pop     rdi
    call    write_hex64_raw
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
    jmp     .highmem_done

.highmem_failed:
    mov     edi, 1
    lea     rsi, [rel msg_highmem_fail]
    call    write_cstr

.highmem_done:

    ; 3.6 Test real heap allocation above 4 GiB
    call    highmem_alloc_test
    test    rax, rax
    js      .alloc_test_failed

    push    rdx
    mov     edi, 1
    lea     rsi, [rel msg_alloc_test_pass]
    call    write_cstr
    pop     rdi
    call    write_hex64_raw

    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
    jmp     .alloc_test_done

.alloc_test_failed:
    mov     edi, 1
    lea     rsi, [rel msg_alloc_test_fail]
    call    write_cstr

.alloc_test_done:

    ; 4. Boot all SMP AP cores via Local APIC INIT-SIPI-SIPI + 16-bit trampoline
    mov     rdi, [rel opt_req_threads]
    call    smp_init
    mov     [rel g_active_cores], rax
    call    cpu_pm_init                 ; probe turbo/HWP/APERF
    call    cpu_pm_enable               ; default: performance policy. /turbo off still works.

%if TLOG
    ; 4.5 Token log ring (before model_init, which sizes its arena from what is left)
    mov     rdi, [rel opt_max_tok]      ; headroom for the log's "nearly full" notice: one more turn
    add     rdi, rdi
    add     rdi, [rel opt_ctx_len]
    call    tlogcmd_init

%endif
    ; 5. Bind Qwen3 model zero-copy & allocate KV-cache / scratch arena
    mov     rdi, r13                    ; mod_start
    mov     rsi, r15                    ; mod_size
    mov     rdx, [rel opt_ctx_len]      ; max_seq_override
    call    model_init
    test    rax, rax
    js      .err_model
%ifdef QWEN35
    cmp     dword [rel opt_taps], 0
    je      .no_taps
    lea     rax, [rel tap_emit]
    mov     [rel g_ctx + CTX_TAP_FN], rax
.no_taps:
%endif
%if MAX_CHAT_SESSIONS > 1
    mov     qword [rel current_session], 0
    mov     qword [rel session_slots + SESSION_ACTIVE], 1
    call    session_save_current
%endif

    ; Capture boot-ready timestamp (from _start to model+SMP ready)
    call    timer_ns
    mov     [rel tm_boot_ready], rax

    ; 6. Print colored Bare-Metal OS Boot Banner (80-column clean)
    call    print_boot_banner

    ; 7. Batch mode (if prompt= was supplied via kernel cmdline)
    cmp     dword [rel opt_has_prompt], 0
    je      .enter_repl

    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_prompt_lbl]
    call    write_cstr
    mov     dil, VGA_ATTR_WHITE
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel opt_prompt_buf]
    call    write_cstr
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr

    lea     rdi, [rel opt_prompt_buf]
    mov     esi, 1                      ; show boot-to-1st-token timing
    call    run_inference

    cmp     dword [rel opt_shutdown], 0
    je      .enter_repl

    call    tp_shutdown
    call    qemu_shutdown

    ; 8. Interactive Bare-Metal REPL Console (COM1 Serial + PS/2 Keyboard)
.enter_repl:
    mov     dil, VGA_ATTR_GREY
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_repl_help]
    call    write_cstr

.repl_loop:
    mov     dil, VGA_ATTR_GREEN
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_repl_prompt]
    call    write_cstr
    mov     dil, VGA_ATTR_WHITE
    call    vga_set_color

    lea     rdi, [rel g_line_buf]
    mov     rsi, LINE_BUF_SIZE
    call    console_readline
    test    rax, rax
    js      .do_halt                    ; Ctrl-D EOF

    ; Trim leading spaces
    lea     r12, [rel g_line_buf]
.trim_lead:
    mov     al, [r12]
    cmp     al, ' '
    je      .adv_lead
    cmp     al, 9
    je      .adv_lead
    jmp     .trim_tail
.adv_lead:
    inc     r12
    jmp     .trim_lead

.trim_tail:
    mov     rdi, r12
    call    str_len
    test    rax, rax
    jz      .repl_loop                  ; empty line
    lea     rcx, [r12 + rax - 1]
.tt_lp:
    cmp     rcx, r12
    jb      .chk_cmd
    mov     al, [rcx]
    cmp     al, ' '
    je      .tt_chop
    cmp     al, 9
    je      .tt_chop
    jmp     .chk_cmd
.tt_chop:
    mov     byte [rcx], 0
    dec     rcx
    jmp     .tt_lp

.chk_cmd:
    ; /halt, /quit, exit
    mov     rdi, r12
    lea     rsi, [rel cmd_halt]
    call    str_eq
    test    eax, eax
    jnz     .do_halt

    mov     rdi, r12
    lea     rsi, [rel cmd_quit]
    call    str_eq
    test    eax, eax
    jnz     .do_halt

    mov     rdi, r12
    lea     rsi, [rel cmd_exit]
    call    str_eq
    test    eax, eax
    jnz     .do_halt

    ; /reboot â€” hard reset (KBC -> 0xCF9 -> triple fault)
    mov     rdi, r12
    lea     rsi, [rel cmd_reboot]
    call    str_eq
    test    eax, eax
    jnz     .do_reboot

    ; /clear and /reset clear history (/new too with a single session)
    mov     rdi, r12
    lea     rsi, [rel cmd_clear]
    call    str_eq
    test    eax, eax
    jnz     .do_clear

    ; /new: new session in multi-session builds, alias for /clear otherwise
    mov     rdi, r12
    lea     rsi, [rel cmd_new]
    call    str_eq
    test    eax, eax
%if MAX_CHAT_SESSIONS > 1
    jnz     .do_new_session
%else
    jnz     .do_clear
%endif

    mov     rdi, r12
    lea     rsi, [rel cmd_reset]
    call    str_eq
    test    eax, eax
    jnz     .do_clear

    ; /think
    mov     rdi, r12
    lea     rsi, [rel cmd_think]
    call    str_eq
    test    eax, eax
    jz      .chk_nothink
    mov     dword [rel opt_think], 1
    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_think_on]
    call    write_cstr
    jmp     .repl_loop

.do_clear:
    mov     qword [rel g_chat_pos], 0
    mov     qword [rel g_trunc_pos], 0
    xor     edi, edi
    call    kv_trim                     ; return this session's KV blocks to the pool
    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_chat_cleared]
    call    write_cstr
    lea     rax, [rel g_ctx]
    mov     edi, 1
    mov     rsi, [rax + CTX_MAX_SEQ]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_close_nl]
    call    write_cstr
    jmp     .repl_loop

.chk_nothink:
    mov     rdi, r12
    lea     rsi, [rel cmd_nothink]
    call    str_eq
    test    eax, eax
    jz      .chk_bench
    mov     dword [rel opt_think], 0
    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_think_off]
    call    write_cstr
    jmp     .repl_loop

.chk_bench:
    mov     rdi, r12
    lea     rsi, [rel cmd_bench]
    call    str_eq
    test    eax, eax
    jz      .chk_clock
    mov     r13, [rel opt_max_tok]
    mov     r14d, [rel opt_single_turn]
    mov     qword [rel opt_max_tok], 64
    mov     dword [rel opt_single_turn], 1
    mov     qword [rel g_chat_pos], 0
    lea     rdi, [rel bench_prompt]
    xor     esi, esi
    call    run_inference
    mov     [rel opt_max_tok], r13
    mov     [rel opt_single_turn], r14d
    mov     qword [rel g_chat_pos], 0
    jmp     .repl_loop

.chk_clock:
    mov     rdi, r12
    lea     rsi, [rel cmd_clock]
    call    str_eq
    test    eax, eax
    jz      .chk_turbo
    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    call    cpu_pm_print_clock
    jmp     .repl_loop

.chk_turbo:
    mov     rdi, r12
    lea     rsi, [rel cmd_turbo]
    call    cmd_eq_or_args
    test    eax, eax
    jz      .chk_help
    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    test    rdx, rdx
    jz      .turbo_status
    mov     r8, rdx                     ; str_eq clobbers rdx
    mov     rdi, r8
    lea     rsi, [rel cmd_turbo_on]
    call    str_eq
    test    eax, eax
    jnz     .turbo_on
    mov     rdi, r8
    lea     rsi, [rel cmd_turbo_off]
    call    str_eq
    test    eax, eax
    jnz     .turbo_off
    mov     edi, 1
    lea     rsi, [rel msg_turbo_usage]
    call    write_cstr
    jmp     .repl_loop
.turbo_on:
    call    cpu_pm_enable
    mov     edi, 1
    lea     rsi, [rel msg_turbo_enabled]
    call    write_cstr
    call    cpu_pm_print_clock
    jmp     .repl_loop
.turbo_off:
    call    cpu_pm_disable
    mov     edi, 1
    lea     rsi, [rel msg_turbo_disabled]
    call    write_cstr
    call    cpu_pm_print_clock
    jmp     .repl_loop
.turbo_status:
    call    cpu_pm_print_clock
    jmp     .repl_loop

.chk_help:
    mov     rdi, r12
    lea     rsi, [rel cmd_help]
    call    str_eq
    test    eax, eax
    jz      .chk_status
    mov     dil, VGA_ATTR_GREY
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_repl_help]
    call    write_cstr
    jmp     .repl_loop

    ; Read-only readiness query for COM1 clients. This dispatch is reachable
    ; only after model_init has succeeded and the guest is accepting commands.
.chk_status:
    mov     rdi, r12
    lea     rsi, [rel cmd_status]
    call    str_eq
    test    eax, eax
    jz      .chk_ext
    mov     edi, 1
    lea     rsi, [rel msg_status]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_active_cores]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_used]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_chat_pos]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_capacity]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_ctx + CTX_MAX_SEQ]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_status_end]
    call    write_cstr
    jmp     .repl_loop

.chk_ext:                               ; commands of the optional builds
%ifndef QWEN35
    mov     rdi, r12                    ; /head [q8|q4k]: LM head
    call    head_cmd
    test    eax, eax
    jnz     .repl_loop
%endif
%if TLOG
    mov     rdi, r12                    ; /tlog ...
    call    tlogcmd
    test    eax, eax
    jnz     .repl_loop
%endif
%if NET
    mov     rdi, r12                    ; /net ...
    call    netcmd
    test    eax, eax
    jnz     .repl_loop
%endif
    mov     rdi, r12                    ; /pci: list the PCI functions
    call    pci_cmd
    test    eax, eax
    jnz     .repl_loop

    ; /more - continue a reply that was cut at max_tokens
.chk_more:
    mov     rdi, r12
    lea     rsi, [rel cmd_more]
    call    str_eq
    test    eax, eax
    jz      .chk_tokens
    mov     rax, [rel g_chat_pos]
    test    rax, rax
    jz      .more_none
    cmp     rax, [rel g_trunc_pos]
    jne     .more_none
    add     rax, 8
    lea     rdx, [rel g_ctx]
    cmp     rax, [rdx + CTX_MAX_SEQ]
    jae     .more_none
    mov     dword [rel g_continue], 1
    xor     edi, edi
    xor     esi, esi
    call    run_inference
    jmp     .repl_loop
.more_none:
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_more_none]
    call    write_cstr
    jmp     .repl_loop

%if MAX_CHAT_SESSIONS > 1
%define CHK_AFTER_TOKENS .chk_sessions
%else
%define CHK_AFTER_TOKENS .chk_samp
%endif
.chk_tokens:
    mov     rdi, r12
    lea     rsi, [rel cmd_tokens]
    mov     ecx, cmd_tokens_len
    repe cmpsb
    jne     CHK_AFTER_TOKENS
    cmp     byte [rdi], 0
    je      .tokens_usage
    cmp     byte [rdi], ' '
    je      .tokens_skip_space
    cmp     byte [rdi], 9
    jne     CHK_AFTER_TOKENS            ; /tokensXYZ is still ordinary input
.tokens_skip_space:
    inc     rdi
    cmp     byte [rdi], ' '
    je      .tokens_skip_space
    cmp     byte [rdi], 9
    je      .tokens_skip_space
    call    encode_turn_prompt
    mov     r12, rax
    mov     edi, 1
    lea     rsi, [rel msg_token_count]
    call    write_cstr
    mov     edi, 1
    mov     rsi, r12
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
    jmp     .repl_loop
.tokens_usage:
    mov     edi, 1
    lea     rsi, [rel msg_tokens_usage]
    call    write_cstr
    jmp     .repl_loop

%if MAX_CHAT_SESSIONS > 1
.chk_sessions:
    mov     rdi, r12
    lea     rsi, [rel cmd_sessions]
    call    str_eq
    test    eax, eax
    jz      .chk_use_session
    call    session_list
    jmp     .repl_loop

.chk_use_session:
    lea     rsi, [rel cmd_use_prefix]
    mov     rdi, r12
    mov     ecx, 5
.use_prefix_cmp:
    mov     al, [rdi]
    cmp     al, [rsi]
    jne     .chk_samp
    inc     rdi
    inc     rsi
    loop    .use_prefix_cmp
    cmp     byte [rdi], '1'
    jb      .session_not_found
    cmp     byte [rdi], '0' + MAX_CHAT_SESSIONS
    ja      .session_not_found
    movzx   eax, byte [rdi]
    sub     eax, '0'
    inc     rdi
    cmp     byte [rdi], 0
    jne     .session_not_found
    dec     rax
    mov     r13, rax
    lea     rdx, [rel session_slots]
    imul    rax, r13, SESSION_SLOT_SIZE
    cmp     qword [rdx + rax + SESSION_ACTIVE], 0
    je      .session_not_found
    cmp     r13, [rel current_session]
    je      .session_already_active
    call    session_save_current
    mov     rdi, r13
    call    session_restore
    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_session_switched]
    call    write_cstr
    mov     rsi, r13
    inc     rsi
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
    jmp     .repl_loop

.session_already_active:
    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_session_already_active]
    call    write_cstr
    mov     rsi, r13
    inc     rsi
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
    jmp     .repl_loop

.session_not_found:
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_session_not_found]
    call    write_cstr
    jmp     .repl_loop

.do_new_session:
    call    session_create
    mov     r13, rax
    test    rax, rax
    js      .new_session_failed
    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_session_created]
    call    write_cstr
    mov     rsi, r13
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
    jmp     .repl_loop

.new_session_failed:
    cmp     r13, -1
    jne     .new_session_oom
    lea     rsi, [rel msg_session_limit]
    jmp     .new_session_error
.new_session_oom:
    lea     rsi, [rel msg_session_oom]
.new_session_error:
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    call    write_cstr
    jmp     .repl_loop
%endif

    ; Sampling / system prompt / stats commands
.chk_samp:
    mov     rdi, r12
    lea     rsi, [rel cmd_greedy]
    call    str_eq
    test    eax, eax
    jz      .chk_stats
    mov     dword [rel opt_temp], 0
    call    print_samp_cmd
    jmp     .repl_loop

.chk_stats:
    mov     rdi, r12
    lea     rsi, [rel cmd_stats]
    call    str_eq
    test    eax, eax
    jz      .chk_ctx
    call    print_stats_cmd
    jmp     .repl_loop

.chk_ctx:
    mov     rdi, r12
    lea     rsi, [rel cmd_ctx]
    call    str_eq
    test    eax, eax
    jz      .chk_temp
    call    print_ctx_cmd
    jmp     .repl_loop

    ; cmd_eq_or_args: eax = match, rdx = first argument or 0
.chk_temp:
    mov     rdi, r12
    lea     rsi, [rel cmd_temp]
    call    cmd_eq_or_args
    test    eax, eax
    jz      .chk_topp
    test    rdx, rdx
    jz      .show_samp
    mov     rdi, rdx
    call    parse_f32
    vmovss  [rel opt_temp], xmm0
    call    clamp_samp_opts
.show_samp:
    call    print_samp_cmd
    jmp     .repl_loop

.chk_topp:
    mov     rdi, r12
    lea     rsi, [rel cmd_top_p]
    call    cmd_eq_or_args
    test    eax, eax
    jz      .chk_topk
    test    rdx, rdx
    jz      .show_samp
    mov     rdi, rdx
    call    parse_f32
    vmovss  [rel opt_topp], xmm0
    call    clamp_samp_opts
    jmp     .show_samp

.chk_topk:
    mov     rdi, r12
    lea     rsi, [rel cmd_top_k]
    call    cmd_eq_or_args
    test    eax, eax
    jz      .chk_seed
    test    rdx, rdx
    jz      .show_samp
    mov     rdi, rdx
    call    parse_u64
    mov     [rel opt_topk], rax
    jmp     .show_samp

.chk_seed:
    mov     rdi, r12
    lea     rsi, [rel cmd_seed]
    call    cmd_eq_or_args
    test    eax, eax
    jz      .chk_max
    test    rdx, rdx
    jz      .show_samp
    mov     rdi, rdx
    call    parse_u64
    test    rax, rax
    jnz     .seed_ok
    mov     eax, 1                      ; xorshift state must be non-zero
.seed_ok:
    mov     [rel opt_seed], rax
    mov     [rel opt_rng], rax
    jmp     .show_samp

.chk_max:
    mov     rdi, r12
    lea     rsi, [rel cmd_max]
    call    cmd_eq_or_args
    test    eax, eax
    jz      .chk_system
    test    rdx, rdx
    jz      .show_samp
    mov     rdi, rdx
    call    parse_u64
    test    rax, rax
    jnz     .max_lo_ok
    mov     eax, 1
.max_lo_ok:
    cmp     rax, MAX_GEN_TOKENS
    jbe     .max_st
    mov     eax, MAX_GEN_TOKENS
.max_st:
    mov     [rel opt_max_tok], rax
    jmp     .show_samp

.chk_system:
%ifdef QWEN35
    jmp     .run_user_prompt            ; Qwen3 chat template only
%else
    mov     rdi, r12
    lea     rsi, [rel cmd_system]
    call    cmd_eq_or_args
    test    eax, eax
    jz      .run_user_prompt
    test    rdx, rdx
    jz      .show_sys
    mov     rbx, rdx
    mov     rdi, rdx
    lea     rsi, [rel cmd_sys_clear]
    call    str_eq
    test    eax, eax
    jz      .sys_copy
    mov     byte [rel opt_system_buf], 0
    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_sys_cleared]
    call    write_cstr
    jmp     .repl_loop
.sys_copy:
    lea     rdi, [rel opt_system_buf]
    mov     rsi, rbx
    mov     ecx, LINE_BUF_SIZE - 1
.sys_cp:
    mov     al, [rsi]
    mov     [rdi], al
    test    al, al
    jz      .sys_done
    inc     rsi
    inc     rdi
    dec     ecx
    jnz     .sys_cp
    mov     byte [rdi], 0
.sys_done:
    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_sys_set]
    call    write_cstr
    jmp     .repl_loop
.show_sys:
    call    print_system_cmd
    jmp     .repl_loop
%endif

.run_user_prompt:
    mov     rdi, r12
    xor     esi, esi
    call    run_inference
    jmp     .repl_loop

.do_reboot:
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_reboot]
    call    write_cstr
    call    machine_reboot

.do_halt:
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_poweroff]
    call    write_cstr
    call    tp_shutdown
    call    qemu_shutdown

; Error handlers
.err_no_avx2:
    lea     rdi, [rel msg_err_avx2]
    jmp     .fatal
.err_multiboot:
    lea     rdi, [rel msg_err_mb]
    jmp     .fatal
.err_no_module:
    lea     rdi, [rel msg_err_mod]
    jmp     .fatal
.err_bad_magic:
    lea     rdi, [rel msg_err_magic]
    jmp     .fatal
.err_oom:
    lea     rdi, [rel msg_err_oom]
    jmp     .fatal
.err_model:
    lea     rdi, [rel msg_err_model]
%ifdef REPORT_MODEL_ERROR
    cmp     rax, -5                     ; unsupported or damaged model: model_check's own line
    jne     .fatal
    mov     rdi, [rel g_model_err]
%endif
.fatal:
    push    rdi
    mov     dil, VGA_ATTR_RED
    call    vga_set_color
    pop     rdi
    call    console_write_cstr
    call    tp_shutdown
    call    qemu_shutdown

; ============================================================================
; void close_trunc_turn(void)
; If the last reply was cut at max_tokens (KV still holds the open assistant turn),
; feed <|im_end|>\n so the next user turn lines up. No-op otherwise.
; Preserves rdi/rsi (run_inference's prompt pointer).
; ============================================================================
close_trunc_turn:
    push    rbx
    push    rdi                         ; run_inference keeps the user's prompt pointer in rdi
    push    rsi                         ; (and rsi) across this call: preserve both
    mov     rax, [rel g_chat_pos]
    test    rax, rax
    jz      .ct_ret
    cmp     rax, [rel g_trunc_pos]
    jne     .ct_ret
    mov     qword [rel g_trunc_pos], 0
    cmp     dword [rel opt_raw], 0      ; raw mode: upstream never writes <|im_end|>, so neither do we
    jne     .ct_ret
    lea     rcx, [rax + 2]
    lea     rdx, [rel g_ctx]
    cmp     rcx, [rdx + CTX_MAX_SEQ]
    jae     .ct_ret
    mov     rbx, rax
    ; The cut reply's tail was trimmed to g_chat_pos: back the two positions
    ; written below (they may start a new block). Pool empty: leave it open.
    lea     rdi, [rax + 2]
    call    kv_reserve
    test    rax, rax
    js      .ct_ret
    mov     edi, TOK_IM_END
    mov     rsi, rbx
    xor     edx, edx
    call    transformer_forward
    inc     rbx
    mov     edi, TOK_NL
    mov     rsi, rbx
    xor     edx, edx
    call    transformer_forward
    inc     rbx
    mov     [rel g_chat_pos], rbx
.ct_ret:
    pop     rsi
    pop     rdi
    pop     rbx
    ret

; Encode rdi into the reusable prompt buffer without advancing model state.
; The /system prompt is prepended only when a conversation starts (chat_pos 0),
; and never in single-turn runs such as /bench, so their numbers stay comparable.
encode_turn_prompt:
    mov     [rel g_turn_prompt], rdi
    mov     rsi, [rel g_ctx + CTX_BUF_PROMPT]
    mov     edx, MAX_PROMPT_TOKENS
    mov     ecx, [rel opt_raw]
    mov     r8d, [rel opt_think]
    xor     r9d, r9d
    cmp     qword [rel g_chat_pos], 0
    jne     .go
    cmp     dword [rel opt_single_turn], 0
    jne     .go
    cmp     byte [rel opt_system_buf], 0
    je      .go
    lea     r9, [rel opt_system_buf]
.go:
    jmp     tok_build_chat_prompt_sys

; ============================================================================
; void run_inference(const char *prompt in rdi, int show_boot_ttft in esi)
; Exact same Qwen3 BPE + prefill + streaming decode loop as Phase 1!
; ============================================================================
run_inference:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes + 8 + ret(8) = 64 -> 16B aligned

    mov     [rel cur_show_ttft], esi
    lea     rbp, [rel g_ctx]
    mov     rax, [rel opt_seed]
    mov     [rel opt_rng], rax          ; each reply restarts from /seed (reproducible)

    ; /more: keep decoding from the current KV state, no new prompt
    cmp     dword [rel g_continue], 0
    je      .not_continue
    mov     dword [rel g_continue], 0
    xor     r12d, r12d                  ; n_prompt = 0
    jmp     .do_prefill
.not_continue:
    ; a previous reply cut at max_tokens is still open in the KV cache: close it now
    call    close_trunc_turn

    ; Build prompt tokens via pure-asm BPE + Qwen3 chat template
    call    encode_turn_prompt
    mov     r12, rax                    ; r12 = n_prompt
    test    r12, r12
    jz      .done

    ; Multi-turn KV-cache management
    cmp     dword [rel opt_single_turn], 0
    je      .chk_ctx_room
    mov     qword [rel g_chat_pos], 0
    jmp     .ctx_room_ok
.chk_ctx_room:
    mov     rax, [rel g_chat_pos]
    test    rax, rax
    jz      .ctx_room_ok
    lea     rcx, [rax + r12 + 64]
    cmp     rcx, [rbp + CTX_MAX_SEQ]
    jb      .ctx_room_ok
    cmp     qword [rel opt_shift], 0
    je      .ctx_reset
    cmp     dword [rel opt_raw], 0      ; raw mode has no turns
    jne     .ctx_reset
    mov     rdi, rax                    ; chat_pos
    mov     rsi, r12                    ; tokens of the new prompt
    mov     rdx, [rel opt_shift]
    call    cs_shift                    ; drop the oldest turns instead of everything
    test    rax, rax
    jz      .ctx_reset
    mov     [rel g_chat_pos], rax
    mov     r13, rax
    mov     r14, rdx
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_shift1]
    call    write_cstr
    mov     edi, 1
    mov     rsi, r14
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_shift2]
    call    write_cstr
    mov     edi, 1
    mov     rsi, r13
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_shift3]
    call    write_cstr
    jmp     .ctx_room_ok
.ctx_reset:
    mov     qword [rel g_chat_pos], 0
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_ctx_full]
    call    write_cstr
    cmp     byte [rel opt_system_buf], 0
    je      .ctx_room_ok
    mov     rdi, [rel g_turn_prompt]    ; history is gone: put the system turn back
    call    encode_turn_prompt
    mov     r12, rax
.ctx_room_ok:
    mov     rax, [rbp + CTX_MAX_SEQ]
    cmp     r12, rax
    jbe     .prompt_len_ok
    mov     r12, rax
.prompt_len_ok:
    cmp     dword [rel opt_single_turn], 0
    jne     .turn_noted
    mov     rdi, [rel g_chat_pos]
    call    cs_note_turn                ; for ctx_shift
.turn_noted:

    ; Paged KV-cache: give back blocks past the retained history (after a
    ; reset), then map blocks for the whole prompt before prefilling. Mapping
    ; all of [0, chat_pos + n_prompt) up front means a batched prefill chunk
    ; (K/V written for many positions at once) never reaches an unmapped block.
    mov     rdi, [rel g_chat_pos]
    call    kv_trim
    mov     rdi, [rel g_chat_pos]
    add     rdi, r12
    call    kv_reserve
    test    rax, rax
    jns     .kv_prompt_ok
    mov     rdi, [rel g_chat_pos]       ; release the partial reservation
    call    kv_trim
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_kv_full]
    call    write_cstr
    jmp     .done
.kv_prompt_ok:
%if TLOG
    mov     rdi, [rbp + CTX_BUF_PROMPT]  ; token log: the prompt tokens of this turn
    mov     rsi, r12
    call    tlog_append
%endif

    ; Optional PROMPT_TOKENS output for automated exact verification
    cmp     dword [rel opt_print_toks], 0
    je      .do_prefill
    mov     edi, 1
    lea     rsi, [rel msg_ptoks]
    call    write_cstr
    mov     rdi, [rbp + CTX_BUF_PROMPT]
    mov     rsi, r12
    call    write_tok_csv

    ; --- PREFILL (incremental from pos = g_chat_pos, preserving KV-cache!) ---
.do_prefill:
    call    timer_ns
    mov     [rel tm_prefill_start], rax
    xor     edi, edi
    call    cpu_pm_mark                 ; slot 0 = prefill start

    mov     r13, [rel g_chat_pos]       ; pos = g_chat_pos
    mov     r14, [rbp + CTX_BUF_PROMPT]
    ; Batched prefill (chunks of g_prefill_batch tokens, bit-identical to the
    ; per-token path) in slices of PREFILL_SLICE tokens, so Ctrl-R / BREAK
    ; still works mid-prefill; logits of the last prompt token in CTX_BUF_LOGITS.
    xor     ebx, ebx                    ; i = 0
.prefill_lp:
    call    check_reboot_key
    mov     rsi, r12
    sub     rsi, rbx                    ; tokens left
    jz      .prefill_done
    cmp     rsi, PREFILL_SLICE
    jbe     .slice_ok
    mov     esi, PREFILL_SLICE
.slice_ok:
    lea     rdi, [r14 + rbx*4]
    mov     rdx, r13
    push    rsi
    sub     rsp, 8
    call    transformer_prefill
    add     rsp, 8
    pop     rsi
    add     rbx, rsi
    add     r13, rsi
    jmp     .prefill_lp

.prefill_done:
    call    timer_ns
    mov     [rel tm_prefill_end], rax
    mov     edi, 1
    call    cpu_pm_mark                 ; slot 1 = prefill end

    ; Sample first generated token
    call    pick_next_token
    mov     r14, rax                    ; r14 = next_tok

    ; Capture exact boot-to-first-token timestamp
    call    timer_ns
    mov     [rel tm_first_tok], rax

    ; --- DECODE (streaming directly to COM1 UTF-8 + VGA bright white!) ---
    mov     dil, VGA_ATTR_WHITE
    call    vga_set_color

    call    timer_ns
    mov     [rel tm_decode_start], rax
    mov     edi, 2
    call    cpu_pm_mark                 ; slot 2 = decode start

    mov     dword [rsp], 0              ; last_tok_unfed = 0
    mov     dword [rsp + 4], 0          ; kv_pool_exhausted = 0
    xor     r15d, r15d                  ; n_gen = 0
    mov     rbx, [rel opt_max_tok]
    mov     ecx, MAX_GEN_TOKENS         ; capacity of CTX_BUF_GEN
    cmp     rbx, rcx
    cmova   rbx, rcx
.decode_lp:
    call    check_reboot_key            ; Ctrl-R / BREAK works mid-generation
    cmp     r15, rbx
    jae     .decode_done
    cmp     r14, [rbp + CTX_EOS_1]
    je      .decode_done
    cmp     r14, [rbp + CTX_EOS_2]
    je      .decode_done

    mov     rax, [rbp + CTX_BUF_GEN]
    mov     [rax + r15*4], r14d
    inc     r15

    mov     rdi, r14
    call    tok_write_stdout

    cmp     r15, rbx
    jae     .decode_done_unfed
    cmp     r13, [rbp + CTX_MAX_SEQ]
    jae     .decode_done

    lea     rdi, [r13 + 1]              ; back position r13 with a KV block
    call    kv_reserve
    test    rax, rax
    jns     .kv_decode_ok
    mov     dword [rsp + 4], 1
    jmp     .decode_done
.kv_decode_ok:
    mov     rdi, r14
    mov     rsi, r13
    mov     edx, 1
    call    transformer_forward
    inc     r13

    call    pick_next_token
    mov     r14, rax
    jmp     .decode_lp

.decode_done_unfed:
    mov     dword [rsp], 1              ; r14 was emitted on max_tok hit, not yet forwarded
.decode_done:
    call    timer_ns
    mov     [rel tm_decode_end], rax
    mov     edi, 3
    call    cpu_pm_mark                 ; slot 3 = decode end

    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr

    cmp     dword [rsp + 4], 0
    je      .kv_decode_msg_done
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_kv_full]
    call    write_cstr
.kv_decode_msg_done:

    ; Close assistant turn in KV-cache for seamless Qwen3 multi-turn continuity
    cmp     dword [rel opt_single_turn], 0
    jne     .reset_chat_after

    mov     qword [rel g_trunc_pos], 0

    ; Back up to 3 more positions (unfed token, <|im_end|>, \n). If the pool
    ; is exhausted, keep the history as is without closing the turn.
    lea     rdi, [r13 + 3]
    call    kv_reserve
    test    rax, rax
    js      .save_chat_pos

    ; If decode stopped at max_tokens, feed the last emitted token into KV-cache
    cmp     dword [rsp], 0
    je      .close_eot
    cmp     r13, [rbp + CTX_MAX_SEQ]
    jae     .save_chat_pos
    mov     rdi, r14
    mov     rsi, r13
    mov     edx, 1                      ; compute_logits = 1 so /more can sample the next token
    call    transformer_forward
    inc     r13
    ; Leave the assistant turn OPEN: /more continues it, any other input closes it first
    mov     [rel g_trunc_pos], r13
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_cut_hint]
    call    write_cstr
    jmp     .save_chat_pos

.close_eot:
    ; Feed <|im_end|> (151645) and \n (198) so next turn's <|im_start|>user\n aligns exact
    cmp     dword [rel opt_raw], 0
    jne     .save_chat_pos
    lea     rax, [r13 + 2]
    cmp     rax, [rbp + CTX_MAX_SEQ]
    jae     .save_chat_pos
%ifdef QWEN35
    mov     edi, [rbp + CTX_TOK_IM_END]
%else
    mov     edi, TOK_IM_END
%endif
    mov     rsi, r13
    xor     edx, edx
    call    transformer_forward
    inc     r13
%ifdef QWEN35
    mov     edi, [rbp + CTX_TOK_NL]
%else
    mov     edi, TOK_NL
%endif
    mov     rsi, r13
    xor     edx, edx
    call    transformer_forward
    inc     r13
.save_chat_pos:
    mov     [rel g_chat_pos], r13
    jmp     .after_kv_close

.reset_chat_after:
    mov     qword [rel g_chat_pos], 0
.after_kv_close:
    mov     rdi, [rel g_chat_pos]       ; release blocks past the kept history
    call    kv_trim
%if TLOG
    mov     rdi, [rbp + CTX_BUF_GEN]    ; token log: the tokens generated this turn
    mov     rsi, r15
    call    tlog_append
%endif

    ; Optional GEN_TOKENS output for automated exact verification
    cmp     dword [rel opt_print_toks], 0
    je      .print_stats
    mov     edi, 1
    lea     rsi, [rel msg_gtoks]
    call    write_cstr
    mov     rdi, [rbp + CTX_BUF_GEN]
    mov     rsi, r15
    call    write_tok_csv

    ; --- PERFORMANCE SUMMARY (green on VGA) ---
.print_stats:
    mov     [rel stat_n_prompt], r12
    mov     [rel stat_n_gen], r15
    mov     dword [rel stat_valid], 1
    mov     dil, VGA_ATTR_GREEN
    call    vga_set_color

    ; Prefill line
    mov     edi, 1
    lea     rsi, [rel msg_prefill]
    call    write_cstr
    mov     edi, 1
    mov     rsi, r12
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_in]
    call    write_cstr

    mov     rax, [rel tm_prefill_end]
    sub     rax, [rel tm_prefill_start]
    test    rax, rax
    jnz     .pf_nz
    mov     rax, 1
.pf_nz:
    vcvtsi2sd xmm0, xmm0, rax
    vmovsd  [rel tm_tmp], xmm0
    vdivsd  xmm0, xmm0, [rel d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_ms_open]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, r12
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vdivsd  xmm0, xmm0, [rel tm_tmp]
    mov     edi, 1
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_tps_end]
    call    write_cstr

    ; Decode line
    mov     edi, 1
    lea     rsi, [rel msg_decode]
    call    write_cstr
    mov     edi, 1
    mov     rsi, r15
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_in]
    call    write_cstr

    mov     rax, [rel tm_decode_end]
    sub     rax, [rel tm_decode_start]
    test    rax, rax
    jnz     .dec_nz
    mov     rax, 1
.dec_nz:
    vcvtsi2sd xmm0, xmm0, rax
    vmovsd  [rel tm_tmp], xmm0
    vdivsd  xmm0, xmm0, [rel d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_ms_open]
    call    write_cstr

    mov     rax, r15
    cmp     rax, 1
    jbe     .dec_cnt_ok
    dec     rax                         ; exact number of decode forward passes
.dec_cnt_ok:
    vcvtsi2sd xmm0, xmm0, rax
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vdivsd  xmm0, xmm0, [rel tm_tmp]
    mov     edi, 1
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_tps_cores]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_active_cores]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_ctx_lbl]
    call    write_cstr
    mov     edi, 1
    mov     rsi, r13
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_slash]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rbp + CTX_MAX_SEQ]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr

    ; Effective MHz over the prefill and decode windows (0 if APERF missing)
    xor     edi, edi
    mov     esi, 1
    call    cpu_pm_effective_mhz
    mov     [rel tm_pf_mhz], rax
    mov     edi, 2
    mov     esi, 3
    call    cpu_pm_effective_mhz
    mov     [rel tm_dec_mhz], rax
    mov     rax, [rel tm_pf_mhz]
    or      rax, [rel tm_dec_mhz]
    jz      .skip_mhz
    mov     edi, 1
    lea     rsi, [rel msg_clk_line]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_tsc_mhz]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_clk_pf]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel tm_pf_mhz]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_clk_dec]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel tm_dec_mhz]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_mhz_nl]
    call    write_cstr
.skip_mhz:

    ; Optional boot-to-first-token line (batch mode)
    cmp     dword [rel cur_show_ttft], 0
    je      .done
    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_boot_ttft]
    call    write_cstr
    mov     rax, [rel tm_boot_ready]
    vcvtsi2sd xmm0, xmm0, rax
    vdivsd  xmm0, xmm0, [rel d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_ttft_mid]
    call    write_cstr
    mov     rax, [rel tm_first_tok]
    vcvtsi2sd xmm0, xmm0, rax
    vdivsd  xmm0, xmm0, [rel d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_ms_nl]
    call    write_cstr

.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if MAX_CHAT_SESSIONS > 1
; Session switching model (cooperative, like a kernel context switch):
;   - The running session's state lives in the globals (g_ctx, g_chat_pos,
;     opt_*); its slot is only written by session_save_current on switch-out.
;   - INVARIANT: save/restore/create run ONLY from the REPL while no inference
;     is in flight. SMP workers read g_ctx directly (e.g. gqa_attn_range), so
;     swapping g_ctx during a dispatch would race. Never call these from an
;     interrupt handler or mid-decode.
;   - Model weights are shared read-only. Each session owns a private arena
;     (scratch buffers + KV block table) from the bump allocator, which is
;     never freed. KV blocks come from the shared pool in transformer.asm
;     (kv_reserve / kv_trim); the block table pointer and mapped-block count
;     live in g_ctx, so they switch together with the rest of the context.

; Save the active runtime context and per-session chat/generation state.
session_save_current:
    mov     rax, [rel current_session]
    imul    rax, SESSION_SLOT_SIZE
    lea     r8, [rel session_slots]
    add     r8, rax
    mov     qword [r8 + SESSION_ACTIVE], 1
    mov     rax, [rel g_chat_pos]
    mov     [r8 + SESSION_CHAT_POS], rax
    mov     rax, [rel opt_max_tok]
    mov     [r8 + SESSION_MAX_TOK], rax
    mov     rax, [rel opt_rng]
    mov     [r8 + SESSION_RNG], rax
    mov     rax, [rel opt_topk]
    mov     [r8 + SESSION_TOPK], rax
    mov     rax, [rel opt_seed]
    mov     [r8 + SESSION_SEED], rax
    mov     eax, [rel opt_temp]
    mov     [r8 + SESSION_TEMP], eax
    mov     eax, [rel opt_topp]
    mov     [r8 + SESSION_TOPP], eax
    mov     eax, [rel opt_think]
    mov     [r8 + SESSION_THINK], eax
    mov     eax, [rel opt_raw]
    mov     [r8 + SESSION_RAW], eax
    mov     eax, [rel opt_single_turn]
    mov     [r8 + SESSION_SINGLE_TURN], eax
    mov     eax, [rel opt_print_toks]
    mov     [r8 + SESSION_PRINT_TOKENS], eax
    mov     rax, [rel g_trunc_pos]      ; /more state: open, cut reply of this session
    mov     [r8 + SESSION_TRUNC_POS], rax
    lea     rsi, [rel g_ctx]
    lea     rdi, [r8 + SESSION_CTX]
    mov     ecx, CTX_SIZE / 8
    cld
    rep movsq
    lea     rdi, [r8 + SESSION_CS]
    jmp     cs_state_save               ; tail call

; Restore a session slot selected by zero-based index in rdi.
session_restore:
    mov     r8, rdi
    mov     [rel current_session], r8
    imul    r8, SESSION_SLOT_SIZE
    lea     rdx, [rel session_slots]
    add     rdx, r8
    mov     rax, [rdx + SESSION_CHAT_POS]
    mov     [rel g_chat_pos], rax
    mov     rax, [rdx + SESSION_MAX_TOK]
    mov     [rel opt_max_tok], rax
    mov     rax, [rdx + SESSION_RNG]
    mov     [rel opt_rng], rax
    mov     rax, [rdx + SESSION_TOPK]
    mov     [rel opt_topk], rax
    mov     rax, [rdx + SESSION_SEED]
    mov     [rel opt_seed], rax
    mov     eax, [rdx + SESSION_TEMP]
    mov     [rel opt_temp], eax
    mov     eax, [rdx + SESSION_TOPP]
    mov     [rel opt_topp], eax
    mov     eax, [rdx + SESSION_THINK]
    mov     [rel opt_think], eax
    mov     eax, [rdx + SESSION_RAW]
    mov     [rel opt_raw], eax
    mov     eax, [rdx + SESSION_SINGLE_TURN]
    mov     [rel opt_single_turn], eax
    mov     eax, [rdx + SESSION_PRINT_TOKENS]
    mov     [rel opt_print_toks], eax
    mov     rax, [rdx + SESSION_TRUNC_POS]
    mov     [rel g_trunc_pos], rax
    lea     rsi, [rdx + SESSION_CTX]
    lea     rdi, [rel g_ctx]
    mov     ecx, CTX_SIZE / 8
    cld
    rep movsq
    lea     rdi, [rdx + SESSION_CS]
    jmp     cs_state_restore            ; tail call

; Allocate a fresh per-session scratch/KV arena. Model tensor pointers remain
; zero-copy references to the same Multiboot module.
session_create:
    push    rbx
    push    r12
    sub     rsp, 8
    xor     r12d, r12d
    lea     rbx, [rel session_slots]
.find_free:
    cmp     r12, MAX_CHAT_SESSIONS
    jae     .full
    mov     rax, r12
    imul    rax, SESSION_SLOT_SIZE
    cmp     qword [rbx + rax + SESSION_ACTIVE], 0
    je      .free_found
    inc     r12
    jmp     .find_free
.free_found:
    call    session_save_current
    mov     rdi, [rel g_mod_start]
    mov     rsi, [rel g_mod_size]
    mov     rdx, [rel opt_ctx_len]
    call    model_init
    test    rax, rax
    js      .oom
    mov     [rel current_session], r12
    mov     qword [rel g_chat_pos], 0
    mov     qword [rel g_trunc_pos], 0
    mov     rax, r12
    imul    rax, SESSION_SLOT_SIZE
    mov     qword [rbx + rax + SESSION_ACTIVE], 1
    call    session_save_current
    lea     rax, [r12 + 1]
    jmp     .ret
.full:
    mov     rax, -1
    jmp     .ret
.oom:
    mov     rdi, [rel current_session]
    call    session_restore
    mov     rax, -2
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

session_list:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     edi, 1
    lea     rsi, [rel msg_sessions]
    call    write_cstr
    xor     r12d, r12d
.loop:
    cmp     r12, MAX_CHAT_SESSIONS
    jae     .done
    lea     rbx, [rel session_slots]
    mov     rax, r12
    imul    rax, SESSION_SLOT_SIZE
    cmp     qword [rbx + rax + SESSION_ACTIVE], 0
    je      .advance
    mov     edi, 1
    lea     rsi, [rel msg_session_entry]
    call    write_cstr
    mov     rsi, r12
    inc     rsi
    mov     edi, 1
    call    write_u64
    ; Live state of the current session is in the globals; others in the slot.
    mov     rax, r12
    imul    rax, SESSION_SLOT_SIZE
    lea     rdx, [rbx + rax]            ; this session's slot
    mov     rcx, [rdx + SESSION_CHAT_POS]
    lea     rax, [rdx + SESSION_CTX]
    cmp     r12, [rel current_session]
    jne     .have_state
    lea     rax, [rel g_ctx]
    mov     rcx, [rel g_chat_pos]
.have_state:
    push    qword [rax + CTX_KV_NBLK]
    push    rcx
    cmp     r12, [rel current_session]
    jne     .print_state
    mov     edi, 1
    lea     rsi, [rel msg_session_current]
    call    write_cstr
.print_state:
    mov     edi, 1
    lea     rsi, [rel msg_session_pos]
    call    write_cstr
    pop     rsi
    mov     edi, 1
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_session_kv]
    call    write_cstr
    pop     rsi
    mov     edi, 1
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_session_blk]
    call    write_cstr
.next:
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
.advance:
    inc     r12
    jmp     .loop
.done:
    ; Shared pool: "[kv] pool=N blocks (M MiB), F free, block=T tokens"
    mov     edi, 1
    lea     rsi, [rel msg_kv_pool]
    call    write_cstr
    mov     rsi, [rel g_kv_pool_blocks]
    mov     edi, 1
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_kv_pool_mib]
    call    write_cstr
    lea     rax, [rel g_ctx]
    mov     rsi, [rax + CTX_KV_BLOCK_BYTES]
    imul    rsi, [rel g_kv_pool_blocks]
    shr     rsi, 20
    mov     edi, 1
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_kv_pool_free]
    call    write_cstr
    mov     rsi, [rel g_kv_free_blocks]
    mov     edi, 1
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_kv_pool_tail]
    call    write_cstr
    mov     esi, KV_BLOCK_TOKENS
    mov     edi, 1
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_kv_pool_tok]
    call    write_cstr
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
%endif

; ----------------------------------------------------------------------------
; uint64 pick_next_token(void) -> rax
; ----------------------------------------------------------------------------
pick_next_token:
%ifdef QWEN35
    cmp     dword [rel opt_logits], 0
    je      .no_dbg
    call    dbg_logits
.no_dbg:
%endif
    lea     rax, [rel g_ctx]
    vmovss  xmm0, [rel opt_temp]
    vxorps  xmm1, xmm1, xmm1
    vucomiss xmm0, xmm1
    ja      .sample
    mov     rdi, [rax + CTX_BUF_LOGITS]
%ifdef QWEN35
    mov     rsi, [rax + CTX_SAMPLE_N]
%else
    mov     rsi, [rax + CTX_VOCAB_SIZE]
%endif
    jmp     argmax_f32
.sample:
    mov     rdi, [rax + CTX_BUF_LOGITS]
    mov     rsi, [rax + CTX_BUF_PROBS]
%ifdef QWEN35
    mov     rdx, [rax + CTX_SAMPLE_N]
%else
    mov     rdx, [rax + CTX_VOCAB_SIZE]
%endif
    vmovss  xmm1, [rel opt_topp]
    lea     rcx, [rel opt_rng]
    mov     r9, [rel opt_topk]
    jmp     sample_top_p

%ifdef QWEN35
; ----------------------------------------------------------------------------
; void dbg_logits(void)   (cmdline logits=1) -- one line per sampled token:
;   LG id:hex32 x5   = the top-5 logits (descending, first index wins ties) of CTX_BUF_LOGITS[0..CTX_SAMPLE_N)
; hex32 = raw f32 bits. Pure debug; never taken unless logits=1.
; ----------------------------------------------------------------------------
dbg_logits:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    rdi
    push    rsi
    sub     rsp, 56
    and     rsp, -16                    ; [rsp]=vals[5] f32, [rsp+32]=ids[5] u32
    lea     rax, [rel g_ctx]
    mov     r12, [rax + CTX_BUF_LOGITS]
    mov     r13, [rax + CTX_SAMPLE_N]
    mov     eax, 0xFF800000             ; -inf
    xor     ebx, ebx
.init:
    mov     [rsp + rbx*4], eax
    mov     dword [rsp + 32 + rbx*4], 0
    inc     ebx
    cmp     ebx, 5
    jb      .init
    xor     ebx, ebx
.scan:
    cmp     rbx, r13
    jae     .print
    vmovss  xmm0, [r12 + rbx*4]
    vucomiss xmm0, [rsp + 16]
    jbe     .next                       ; not > 5th best
    mov     ecx, 4
.shift:
    test    ecx, ecx
    jz      .put
    vmovss  xmm1, [rsp + rcx*4 - 4]
    vucomiss xmm0, xmm1
    jbe     .put
    vmovss  [rsp + rcx*4], xmm1
    mov     eax, [rsp + 32 + rcx*4 - 4]
    mov     [rsp + 32 + rcx*4], eax
    dec     ecx
    jmp     .shift
.put:
    vmovss  [rsp + rcx*4], xmm0
    mov     [rsp + 32 + rcx*4], ebx
.next:
    inc     rbx
    jmp     .scan
.print:
    mov     edi, 1
    lea     rsi, [rel lg_pre]
    call    write_cstr
    xor     r14d, r14d
.pr:
    mov     edi, 1
    lea     rsi, [rel lg_sp]
    call    write_cstr
    mov     edi, 1
    mov     esi, [rsp + 32 + r14*4]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel lg_col]
    call    write_cstr
    mov     edi, [rsp + r14*4]
    call    write_hex64_raw
    inc     r14d
    cmp     r14d, 5
    jb      .pr
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
    lea     rsp, [rbp - 48]
    pop     rsi
    pop     rdi
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret
%endif

; ----------------------------------------------------------------------------
; void write_tok_csv(const uint32 *toks in rdi, uint64 count in rsi)
; ----------------------------------------------------------------------------
write_tok_csv:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    xor     ebx, ebx
.lp:
    cmp     rbx, r13
    jae     .done
    test    rbx, rbx
    jz      .num
    mov     edi, 1
    lea     rsi, [rel msg_comma]
    mov     edx, 1
    call    sys_write_all
.num:
    mov     edi, 1
    mov     esi, [r12 + rbx*4]
    call    write_u64
    inc     rbx
    jmp     .lp
.done:
%ifdef QWEN35
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void tap_emit(int64 layer /*rdi: -1 embed, -2 final norm*/, u64 pos /*rsi*/, const float *vec /*rdx*/,
;               u64 n /*rcx*/, u64 token /*r8*/)        (installed in g_ctx.tap_fn by taps=1)
; One line per call:  TAP l=<E|F|n> p=<pos> t=<token> sum=<hex f64 bits> abs=<..> sq=<..> f8=<8 hex f32 bits, comma sep>
; sum / sum|x| / sum x^2 accumulated in f64 in index order (same definition as the numpy reference).
; ----------------------------------------------------------------------------
tap_emit:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15                         ; 6 pushes + ret = 56 -> sub 40 gives 16B alignment
    sub     rsp, 40
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    mov     rbp, r8
    vxorpd  xmm4, xmm4, xmm4
    vxorpd  xmm5, xmm5, xmm5
    vxorpd  xmm6, xmm6, xmm6
    xor     ebx, ebx
.sum_lp:
    cmp     rbx, r15
    jae     .sum_done
    vmovss  xmm0, [r14 + rbx*4]
    vcvtss2sd xmm0, xmm0, xmm0
    vaddsd  xmm4, xmm4, xmm0
    vandpd  xmm1, xmm0, [rel d_absmask]
    vaddsd  xmm5, xmm5, xmm1
    vmulsd  xmm1, xmm0, xmm0
    vaddsd  xmm6, xmm6, xmm1
    inc     rbx
    jmp     .sum_lp
.sum_done:
    vmovsd  [rsp + 0], xmm4
    vmovsd  [rsp + 8], xmm5
    vmovsd  [rsp + 16], xmm6

    mov     edi, 1
    lea     rsi, [rel tap_l]
    call    write_cstr
    cmp     r12, -1
    jne     .not_e
    lea     rsi, [rel tap_E]
    jmp     .l_str
.not_e:
    cmp     r12, -2
    jne     .l_num
    lea     rsi, [rel tap_F]
.l_str:
    mov     edi, 1
    call    write_cstr
    jmp     .l_done
.l_num:
    mov     edi, 1
    mov     rsi, r12
    call    write_u64
.l_done:
    mov     edi, 1
    lea     rsi, [rel tap_p]
    call    write_cstr
    mov     edi, 1
    mov     rsi, r13
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel tap_t]
    call    write_cstr
%endif
    mov     edi, 1
%ifdef QWEN35
    mov     rsi, rbp
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel tap_sum]
    call    write_cstr
    mov     rdi, [rsp + 0]
    call    write_hex64_raw
    mov     edi, 1
    lea     rsi, [rel tap_abs]
    call    write_cstr
    mov     rdi, [rsp + 8]
    call    write_hex64_raw
    mov     edi, 1
    lea     rsi, [rel tap_sq]
    call    write_cstr
    mov     rdi, [rsp + 16]
    call    write_hex64_raw
    mov     edi, 1
    lea     rsi, [rel tap_f8]
    call    write_cstr
    xor     ebx, ebx
.f8_lp:
    test    rbx, rbx
    jz      .f8_num
    mov     edi, 1
    lea     rsi, [rel msg_comma]
    mov     edx, 1
    call    sys_write_all
.f8_num:
    mov     edi, [r14 + rbx*4]
    call    write_hex64_raw
    inc     rbx
    cmp     rbx, 8
    jb      .f8_lp
    mov     edi, 1
%endif
    lea     rsi, [rel msg_nl]
    call    write_cstr
%ifdef QWEN35
    add     rsp, 40
    pop     r15
    pop     r14
%endif
    pop     r13
    pop     r12
%ifdef QWEN35
    pop     rbp
%endif
    pop     rbx
    ret

; ============================================================================
; /temp /top_p /top_k /seed /max, /ctx, /system and /stats printers
; ============================================================================
write_f32_2dp:                          ; xmm0 = f32, written with 2 decimals on fd 1
    vcvtss2sd xmm0, xmm0, xmm0
    mov     edi, 1
    jmp     write_f64_2dp

; ----------------------------------------------------------------------------
; clamp_samp_opts: keep opt_temp and opt_topp where sampling stays finite.
; temp below SAMP_TEMP_MIN (also negative, NaN) -> 0 = greedy; above
; SAMP_TEMP_MAX -> SAMP_TEMP_MAX (1/temp would overflow for a tiny temp, and the
; softmax then gives NaN). top_p is clamped to [SAMP_TOPP_MIN, 1], NaN -> 1.
; Clobbers eax, xmm0.
; ----------------------------------------------------------------------------
clamp_samp_opts:
    vmovss  xmm0, [rel opt_temp]
    vucomiss xmm0, [rel f_samp_temp_min]
    jae     .temp_hi                    ; >= min (CF=0; NaN sets CF)
    mov     dword [rel opt_temp], 0
    jmp     .topp
.temp_hi:
    vucomiss xmm0, [rel f_samp_temp_max]
    jbe     .topp
    mov     eax, [rel f_samp_temp_max]
    mov     [rel opt_temp], eax
.topp:
    vmovss  xmm0, [rel opt_topp]
    vucomiss xmm0, [rel f_samp_topp_min]
    jp      .topp_max                   ; NaN -> 1
    jae     .topp_hi
    mov     eax, [rel f_samp_topp_min]
    mov     [rel opt_topp], eax
    ret
.topp_hi:
    vucomiss xmm0, [rel f_samp_topp_max]
    jbe     .ret
.topp_max:
    mov     eax, [rel f_samp_topp_max]
    mov     [rel opt_topp], eax
.ret:
    ret

print_samp_cmd:
    sub     rsp, 8
    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_samp]
    call    write_cstr
    vmovss  xmm0, [rel opt_temp]
    call    write_f32_2dp
    vmovss  xmm0, [rel opt_temp]
    vxorps  xmm1, xmm1, xmm1
    vucomiss xmm0, xmm1
    ja      .not_greedy
    mov     edi, 1
    lea     rsi, [rel msg_samp_greedy]
    call    write_cstr
.not_greedy:
    mov     edi, 1
    lea     rsi, [rel msg_samp_topp]
    call    write_cstr
    vmovss  xmm0, [rel opt_topp]
    call    write_f32_2dp
    mov     edi, 1
    lea     rsi, [rel msg_samp_topk]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel opt_topk]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_samp_max]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel opt_max_tok]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_samp_seed]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel opt_seed]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
    add     rsp, 8
    ret

print_ctx_cmd:
    sub     rsp, 8
    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_ctx_cmd]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_chat_pos]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_slash]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_ctx + CTX_MAX_SEQ]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_ctx_tok]
    call    write_cstr
    add     rsp, 8
    ret

%ifndef QWEN35
print_system_cmd:
    sub     rsp, 8
    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    cmp     byte [rel opt_system_buf], 0
    jne     .has
    mov     edi, 1
    lea     rsi, [rel msg_sys_empty]
    call    write_cstr
    add     rsp, 8
    ret
.has:
    mov     edi, 1
    lea     rsi, [rel msg_sys_cur]
    call    write_cstr
    mov     edi, 1
    lea     rsi, [rel opt_system_buf]
    call    write_cstr
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
    add     rsp, 8
    ret
%endif

print_stats_cmd:
    sub     rsp, 8
    call    print_ctx_cmd
    call    print_samp_cmd
%ifndef QWEN35
    call    print_system_cmd
%endif
    cmp     dword [rel stat_valid], 0
    jne     .have
    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_stats_none]
    call    write_cstr
    add     rsp, 8
    ret
.have:
    mov     dil, VGA_ATTR_GREEN
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_stats_last]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel stat_n_prompt]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_stats_pf]
    call    write_cstr
    mov     rax, [rel tm_prefill_end]   ; prefill tok/s
    sub     rax, [rel tm_prefill_start]
    jnz     .pf_nz
    mov     eax, 1
.pf_nz:
    vcvtsi2sd xmm1, xmm1, rax
    vcvtsi2sd xmm0, xmm0, qword [rel stat_n_prompt]
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vdivsd  xmm0, xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_stats_dec]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel stat_n_gen]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_stats_d2]
    call    write_cstr
    mov     rax, [rel tm_decode_end]    ; decode tok/s over n_gen - 1 steps
    sub     rax, [rel tm_decode_start]
    jnz     .dc_nz
    mov     eax, 1
.dc_nz:
    vcvtsi2sd xmm1, xmm1, rax
    mov     rax, [rel stat_n_gen]
    cmp     rax, 1
    jbe     .dc_cnt
    dec     rax
.dc_cnt:
    vcvtsi2sd xmm0, xmm0, rax
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vdivsd  xmm0, xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_stats_tps]
    call    write_cstr
    add     rsp, 8
    ret

; ============================================================================
; REPL command matching
; ============================================================================
; ----------------------------------------------------------------------------
; int cmd_eq_or_args(const char *line in rdi, const char *cmd in rsi)
; eax = 1 if line equals cmd, or equals cmd followed by whitespace and args.
; rdx = pointer to the first non-space argument, or 0 if there is none.
; ----------------------------------------------------------------------------
cmd_eq_or_args:
    push    rbx
    xor     edx, edx
.cmp:
    mov     al, [rsi]
    test    al, al
    jz      .cmd_end
    cmp     al, [rdi]
    jne     .no
    inc     rsi
    inc     rdi
    jmp     .cmp
.cmd_end:
    mov     al, [rdi]
    test    al, al
    jz      .yes_noarg
    cmp     al, ' '
    je      .skip
    cmp     al, 9
    jne     .no
.skip:
    inc     rdi
    mov     al, [rdi]
    test    al, al
    jz      .yes_noarg
    cmp     al, ' '
    je      .skip
    cmp     al, 9
    je      .skip
    mov     rdx, rdi
    mov     eax, 1
    pop     rbx
    ret
.yes_noarg:
    xor     edx, edx
    mov     eax, 1
    pop     rbx
    ret
.no:
    xor     eax, eax
    xor     edx, edx
    pop     rbx
    ret

; ============================================================================
; Boot Banner Printer (80-column clean, colored on VGA + crisp text on COM1)
; ============================================================================
print_boot_banner:
    push    rbx

    ; Start banner on a clean line on COM1 serial (keep VGA at row 0!)
    mov     al, 10
    call    serial_putc

    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel ban_line]
    call    write_cstr

    mov     dil, VGA_ATTR_WHITE
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel ban_title_pre]
    call    write_cstr
    call    print_model_name
    mov     edi, 1
    lea     rsi, [rel ban_title_post]
    call    write_cstr

    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel ban_line]
    call    write_cstr

    ; CPU line
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel ban_cpu]
    call    write_cstr
    mov     dil, VGA_ATTR_WHITE
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel g_cpu_brand]
    call    write_cstr
    mov     dil, VGA_ATTR_GREY
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel ban_avx_tsc]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_tsc_mhz]
    call    write_u64
    call    cpu_pm_print_banner_tail    ; " MHz, turbo=on/off/n/a, hwp=...)"

    ; SMP line
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel ban_smp]
    call    write_cstr
    mov     dil, VGA_ATTR_GREEN
    call    vga_set_color
    mov     edi, 1
    mov     rsi, [rel g_active_cores]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_slash]
    call    write_cstr
    mov     edi, 1
    mov     esi, [rel g_smp_total_cpus]
    call    write_u64
    mov     dil, VGA_ATTR_GREY
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel ban_smp_tail]
    call    write_cstr

    ; RAM + Boot line
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel ban_ram]
    call    write_cstr
    mov     dil, VGA_ATTR_WHITE
    call    vga_set_color
    mov     edi, 1
    mov     rsi, [rel g_total_ram_mb]
    call    write_u64
    mov     dil, VGA_ATTR_GREY
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel ban_ram_mid]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_arena_used_mb]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel ban_boot_lbl]
    call    write_cstr
    mov     rax, [rel tm_boot_ready]
    vcvtsi2sd xmm0, xmm0, rax
    vdivsd  xmm0, xmm0, [rel d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_ms_nl]
    call    write_cstr

    ; Model line
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel ban_model]
    call    write_cstr
    mov     dil, VGA_ATTR_WHITE
    call    vga_set_color
    call    print_model_name
    ; weight type: Q8_0 (v1/v2); v4: Q4_0 / Q4_K (all projections Q4, embedding
    ; Q8), -mix (some projections Q8), -all (embedding / LM head Q4_0 too)
    lea     rsi, [rel ban_q8]
%ifndef QWEN35
    lea     rax, [rel g_ctx]
    mov     ecx, [rax + CTX_Q4_LAYERS]
    test    ecx, ecx
    jz      .quant_str
    lea     rsi, [rel ban_q4]
    cmp     dword [rax + CTX_Q4_TYPE], 2
    jne     .quant_mix
    lea     rsi, [rel ban_q4k]
.quant_mix:
    cmp     ecx, Q4C_ALL
    je      .quant_emb
    add     rsi, ban_q4_mix - ban_q4    ; "-mix": some projections kept Q8_0
.quant_emb:
    cmp     dword [rax + CTX_Q4_EMBED], 0
    je      .quant_str
    lea     rsi, [rel ban_q4_all]       ; embedding / LM head Q4_0 too
    cmp     dword [rax + CTX_Q4_TYPE], 2
    jne     .quant_str
    lea     rsi, [rel ban_q4k_all]
.quant_str:
%endif
    mov     edi, 1
    call    write_cstr
    mov     rax, [rel g_mod_size]
    add     rax, 524288
    shr     rax, 20                     ; MiB
    mov     edi, 1
    mov     rsi, rax
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel ban_mod_at]
    call    write_cstr
    mov     rdi, [rel g_mod_start]
    call    write_hex64_raw
    mov     dil, VGA_ATTR_GREY
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel ban_mod_lyr]
    call    write_cstr
    lea     rax, [rel g_ctx]
    mov     edi, 1
    mov     rsi, [rax + CTX_N_LAYERS]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel ban_mod_ctx]
    call    write_cstr
    lea     rax, [rel g_ctx]
    mov     edi, 1
    mov     rsi, [rax + CTX_MAX_SEQ]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_close_nl]
    call    write_cstr

    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel ban_line]
    call    write_cstr

    mov     dil, VGA_ATTR_GREY
    call    vga_set_color
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; print_model_name â€” emit "Qwen3-<size>B" from the loaded .asmbin header.
; .asmbin has no GGUF general.name / general.size_label, so the size label is
; computed from vocab, dim, n_layers, head/KV dims and the Qwen3 layout
; (tied embeddings, QK-Norm, SwiGLU) and rounded to tenths of a billion.
; ----------------------------------------------------------------------------
print_model_name:
    push    rbx
    push    r12
    sub     rsp, 8                      ; 16-byte align + 3-byte print buf

    lea     rbx, [rel g_ctx]
%ifdef QWEN35
    cmp     qword [rbx + CTX_TPL_THINK_NL], 0
    je      .not_q35
    mov     edi, 1
    lea     rsi, [rel ban_qwen35]
    call    write_cstr
    jmp     .done_name
.not_q35:
%endif

    ; P_emb = vocab * dim (tied: no separate LM head)
    mov     rax, [rbx + CTX_VOCAB_SIZE]
    imul    rax, [rbx + CTX_DIM]

    ; per layer: Q+O + K+V + SwiGLU + 2x RMSNorm + q_norm/k_norm
    mov     rcx, [rbx + CTX_DIM]
    imul    rcx, [rbx + CTX_Q_DIM]
    add     rcx, rcx                    ; Q proj + O proj

    mov     rdx, [rbx + CTX_DIM]
    imul    rdx, [rbx + CTX_KV_DIM]
    add     rdx, rdx                    ; K proj + V proj
    add     rcx, rdx

    mov     rdx, [rbx + CTX_DIM]
    imul    rdx, [rbx + CTX_HIDDEN_DIM]
    lea     rdx, [rdx + rdx*2]          ; 3 * dim * hidden (gate/up/down)
    add     rcx, rdx

    mov     rdx, [rbx + CTX_DIM]
    add     rdx, rdx                    ; attn + mlp RMSNorm
    add     rcx, rdx

    mov     rdx, [rbx + CTX_HEAD_DIM]
    add     rdx, rdx                    ; q_norm + k_norm
    add     rcx, rdx

    imul    rcx, [rbx + CTX_N_LAYERS]
    add     rax, rcx
    add     rax, [rbx + CTX_DIM]        ; final RMSNorm

    ; tenths of a billion, rounded: (P + 50_000_000) / 100_000_000
    mov     rcx, 100000000
    add     rax, 50000000
    xor     edx, edx
    div     rcx
    mov     r12, rax                    ; tenths

    mov     edi, 1
    lea     rsi, [rel ban_qwen3]
    call    write_cstr

    mov     rax, r12
    xor     edx, edx
    mov     ecx, 10
    div     ecx                         ; rax = integer B, edx = tenths digit
    mov     r12d, edx

    mov     edi, 1
    mov     rsi, rax
    call    write_u64

    test    r12d, r12d
    jz      .unit
    mov     byte [rsp], '.'
    mov     eax, r12d
    add     al, '0'
    mov     [rsp + 1], al
    mov     byte [rsp + 2], 0
    mov     edi, 1
    mov     rsi, rsp
    call    write_cstr
.unit:
    mov     byte [rsp], 'B'
    mov     byte [rsp + 1], 0
    mov     edi, 1
    mov     rsi, rsp
    call    write_cstr
.done_name:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ============================================================================
; CPUID Brand String Reader (leaves 0x80000002..0x80000004 -> g_cpu_brand)
; ============================================================================
read_cpu_brand:
    push    rbx
    push    r12
    mov     eax, 0x80000000
    cpuid
    cmp     eax, 0x80000004
    jb      .fallback

    lea     r12, [rel cpu_brand_raw]
    mov     eax, 0x80000002
    cpuid
    mov     [r12 + 0],  eax
    mov     [r12 + 4],  ebx
    mov     [r12 + 8],  ecx
    mov     [r12 + 12], edx
    mov     eax, 0x80000003
    cpuid
    mov     [r12 + 16], eax
    mov     [r12 + 20], ebx
    mov     [r12 + 24], ecx
    mov     [r12 + 28], edx
    mov     eax, 0x80000004
    cpuid
    mov     [r12 + 32], eax
    mov     [r12 + 36], ebx
    mov     [r12 + 40], ecx
    mov     [r12 + 44], edx
    mov     byte [r12 + 48], 0

    ; Trim leading & trailing spaces into g_cpu_brand (max 38 chars for 80-col VGA)
    mov     rsi, r12
.skip_sp:
    cmp     byte [rsi], ' '
    jne     .copy
    inc     rsi
    jmp     .skip_sp
.copy:
    lea     rdi, [rel g_cpu_brand]
    xor     ecx, ecx
.cpy_lp:
    mov     al, [rsi + rcx]
    test    al, al
    jz      .trim_end
    cmp     ecx, 38
    jae     .trim_end
    mov     [rdi + rcx], al
    inc     ecx
    jmp     .cpy_lp
.trim_end:
    mov     byte [rdi + rcx], 0
.te_lp:
    test    ecx, ecx
    jz      .done
    dec     ecx
    cmp     byte [rdi + rcx], ' '
    jne     .done
    mov     byte [rdi + rcx], 0
    jmp     .te_lp

.fallback:
    lea     rdi, [rel g_cpu_brand]
    lea     rsi, [rel def_cpu_brand]
.fb_lp:
    mov     al, [rsi]
    mov     [rdi], al
    inc     rsi
    inc     rdi
    test    al, al
    jnz     .fb_lp
.done:
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Multiboot Kernel Cmdline Parser
; Supports:
;   prompt="text with spaces" (or prompt='...' or prompt=singleword)
;   max_tokens=N, ctx=N, threads=N, think=0|1, raw=0|1, shutdown=0|1,
%ifdef QWEN35
;   print_tokens=0|1, taps=0|1, logits=0|1 (qwen35 only: top-5 logits per sampled token, see dbg_logits), temp=F, topp=F, seed=N
%else
;   ctx_shift=0..90, print_tokens=0|1, temp=F, topp=F, seed=N, single_turn=0|1,
;   selftest=0|1 (UEFI boots: RAM / heap tests above 4 GiB)
%endif
; ============================================================================
parse_cmdline:
    push    rbx
    push    r12
    push    r13
    lea     rbx, [rel g_cmdline_buf]

.tok_lp:
    ; Skip whitespace
    mov     al, [rbx]
    test    al, al
    jz      .done
    cmp     al, ' '
    je      .skip_ws
    cmp     al, 9
    je      .skip_ws
    jmp     .parse_key
.skip_ws:
    inc     rbx
    jmp     .tok_lp

.parse_key:
    ; Extract key up to '=' or whitespace or NUL
    lea     rdi, [rel cmd_key_buf]
    xor     ecx, ecx
.key_lp:
    mov     al, [rbx]
    test    al, al
    jz      .done
    cmp     al, ' '
    je      .tok_lp                     ; bare word without '=', ignore
    cmp     al, 9
    je      .tok_lp
    cmp     al, '='
    je      .key_eq
    cmp     ecx, 30
    jae     .key_skip
    mov     [rdi + rcx], al
    inc     ecx
.key_skip:
    inc     rbx
    jmp     .key_lp

.key_eq:
    mov     byte [rdi + rcx], 0
    inc     rbx                         ; skip '='

    ; Extract value (supports "..." or '...' quoting, or unquoted word)
    lea     r12, [rel cmd_val_buf]
    xor     ecx, ecx
    mov     dl, 0                       ; quote char (0 = none)
    mov     al, [rbx]
    cmp     al, '"'
    je      .start_quote
    cmp     al, "'"
    je      .start_quote
    jmp     .val_lp
.start_quote:
    mov     dl, al
    inc     rbx

.val_lp:
    mov     al, [rbx]
    test    al, al
    jz      .val_done
    test    dl, dl
    jz      .val_unquoted
    cmp     al, dl
    je      .end_quote
    ; Handle \" inside double quotes
    cmp     al, '\'
    jne     .val_store
    cmp     byte [rbx + 1], 0
    je      .val_store
    inc     rbx
    mov     al, [rbx]
    jmp     .val_store
.val_unquoted:
    cmp     al, ' '
    je      .val_done
    cmp     al, 9
    je      .val_done
.val_store:
    cmp     ecx, CMDLINE_BUF_SIZE - 1
    jae     .val_adv
    mov     [r12 + rcx], al
    inc     ecx
.val_adv:
    inc     rbx
    jmp     .val_lp

.end_quote:
    inc     rbx
.val_done:
    mov     byte [r12 + rcx], 0

    ; Match key against supported options
    lea     rdi, [rel cmd_key_buf]
    lea     rsi, [rel key_prompt]
    call    str_eq
    test    eax, eax
    jz      .chk_max_tok
    ; Copy cmd_val_buf -> opt_prompt_buf
    lea     rsi, [rel cmd_val_buf]
    lea     rdi, [rel opt_prompt_buf]
.cp_p:
    mov     al, [rsi]
    mov     [rdi], al
    inc     rsi
    inc     rdi
    test    al, al
    jnz     .cp_p
    mov     dword [rel opt_has_prompt], 1
    jmp     .tok_lp

.chk_max_tok:
    lea     rdi, [rel cmd_key_buf]
    lea     rsi, [rel key_max_tokens]
    call    str_eq
    test    eax, eax
    jz      .chk_ctx
    lea     rdi, [rel cmd_val_buf]
    call    parse_u64
    test    rax, rax
    jnz     .max_tok_lo_ok
    mov     eax, 1
.max_tok_lo_ok:
    mov     ecx, MAX_GEN_TOKENS         ; capacity of CTX_BUF_GEN
    cmp     rax, rcx
    cmova   rax, rcx
    mov     [rel opt_max_tok], rax
    jmp     .tok_lp

.chk_ctx:
    lea     rdi, [rel cmd_key_buf]
    lea     rsi, [rel key_ctx]
    call    str_eq
    test    eax, eax
    jz      .chk_threads
    lea     rdi, [rel cmd_val_buf]
    call    parse_u64
    mov     [rel opt_ctx_len], rax
    jmp     .tok_lp

.chk_threads:
    lea     rdi, [rel cmd_key_buf]
    lea     rsi, [rel key_threads]
    call    str_eq
    test    eax, eax
    jz      .chk_think
    lea     rdi, [rel cmd_val_buf]
    call    parse_u64
    mov     [rel opt_req_threads], rax
    jmp     .tok_lp

.chk_think:
    lea     rdi, [rel cmd_key_buf]
    lea     rsi, [rel key_think]
    call    str_eq
    test    eax, eax
    jz      .chk_shift
    lea     rdi, [rel cmd_val_buf]
    call    parse_u64
    mov     [rel opt_think], eax
    jmp     .tok_lp

.chk_shift:
    lea     rdi, [rel cmd_key_buf]
    lea     rsi, [rel key_shift]
    call    str_eq
    test    eax, eax
    jz      .chk_raw
    lea     rdi, [rel cmd_val_buf]
    call    parse_u64
    cmp     rax, 90
    jbe     .shift_ok
    mov     eax, 90                     ; keep at most 90 percent
.shift_ok:
    mov     [rel opt_shift], rax
    jmp     .tok_lp

.chk_raw:
    lea     rdi, [rel cmd_key_buf]
    lea     rsi, [rel key_raw]
    call    str_eq
    test    eax, eax
    jz      .chk_shutdown
    lea     rdi, [rel cmd_val_buf]
    call    parse_u64
    mov     [rel opt_raw], eax
    jmp     .tok_lp

.chk_shutdown:
    lea     rdi, [rel cmd_key_buf]
    lea     rsi, [rel key_shutdown]
    call    str_eq
    test    eax, eax
    jz      .chk_batch
    lea     rdi, [rel cmd_val_buf]
    call    parse_u64
    mov     [rel opt_shutdown], eax
    jmp     .tok_lp

.chk_batch:
    lea     rdi, [rel cmd_key_buf]
    lea     rsi, [rel key_batch]
    call    str_eq
    test    eax, eax
    jz      .chk_ptoks
    lea     rdi, [rel cmd_val_buf]
    call    parse_u64
    test    eax, eax
    jnz     .batch_set
    inc     eax                         ; batch=0: per token, like batch=1
.batch_set:
    mov     [rel g_prefill_batch], eax
    jmp     .tok_lp

.chk_ptoks:
    lea     rdi, [rel cmd_key_buf]
    lea     rsi, [rel key_print_tokens]
    call    str_eq
    test    eax, eax
%ifdef QWEN35
    jz      .chk_taps
%else
    jz      .chk_temp
%endif
    lea     rdi, [rel cmd_val_buf]
    call    parse_u64
    mov     [rel opt_print_toks], eax
    jmp     .tok_lp

%ifdef QWEN35
.chk_taps:
    lea     rdi, [rel cmd_key_buf]
    lea     rsi, [rel key_taps]
    call    str_eq
    test    eax, eax
    jz      .chk_logits
    lea     rdi, [rel cmd_val_buf]
    call    parse_u64
    mov     [rel opt_taps], eax
    jmp     .tok_lp

.chk_logits:
    lea     rdi, [rel cmd_key_buf]
    lea     rsi, [rel key_logits]
    call    str_eq
    test    eax, eax
    jz      .chk_temp
    lea     rdi, [rel cmd_val_buf]
    call    parse_u64
    mov     [rel opt_logits], eax
    jmp     .tok_lp

%endif
.chk_temp:
    lea     rdi, [rel cmd_key_buf]
    lea     rsi, [rel key_temp]
    call    str_eq
    test    eax, eax
    jz      .chk_topp
    lea     rdi, [rel cmd_val_buf]
    call    parse_f32
    vmovss  [rel opt_temp], xmm0
    call    clamp_samp_opts
    jmp     .tok_lp

.chk_topp:
    lea     rdi, [rel cmd_key_buf]
    lea     rsi, [rel key_topp]
    call    str_eq
    test    eax, eax
    jz      .chk_seed
    lea     rdi, [rel cmd_val_buf]
    call    parse_f32
    vmovss  [rel opt_topp], xmm0
    call    clamp_samp_opts
    jmp     .tok_lp

.chk_seed:
    lea     rdi, [rel cmd_key_buf]
    lea     rsi, [rel key_seed]
    call    str_eq
    test    eax, eax
    jz      .chk_single_turn
    lea     rdi, [rel cmd_val_buf]
    call    parse_u64
    test    rax, rax
    jnz     .st_seed
    mov     rax, 1
.st_seed:
    mov     [rel opt_seed], rax
    mov     [rel opt_rng], rax
    jmp     .tok_lp

.chk_single_turn:
    lea     rdi, [rel cmd_key_buf]
    lea     rsi, [rel key_single_turn]
    call    str_eq
    test    eax, eax
    jz      .chk_selftest
    lea     rdi, [rel cmd_val_buf]
    call    parse_u64
    mov     [rel opt_single_turn], eax
    jmp     .tok_lp

.chk_selftest:
    lea     rdi, [rel cmd_key_buf]
    lea     rsi, [rel key_selftest]
    call    str_eq
    test    eax, eax
%if TLOG || NET
    jz      .chk_ext_opt
%else
    jz      .tok_lp
%endif
    lea     rdi, [rel cmd_val_buf]
    call    parse_u64
    mov     [rel opt_selftest], eax
    jmp     .tok_lp

%if TLOG || NET
.chk_ext_opt:                           ; options of the optional builds (unknown keys are ignored)
%if TLOG
    lea     rdi, [rel cmd_key_buf]      ; tlog= tlog_wrap= (and tlog_host= tlog_port= with NET)
    lea     rsi, [rel cmd_val_buf]
    call    tlogcmd_opt
%endif
%if NET
    lea     rdi, [rel cmd_key_buf]      ; ip= gw= nic=
    lea     rsi, [rel cmd_val_buf]
    call    netcmd_opt
%endif
    jmp     .tok_lp
%endif

.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

%include "headcmd.inc"

; ============================================================================
; Read-Only Strings & Constants
; ============================================================================
%include "pcicmd.inc"

section .rodata
align 4
f_samp_temp_min: dd 0.01                ; SAMP_TEMP_MIN: lower temps are greedy
f_samp_temp_max: dd 2.0                 ; SAMP_TEMP_MAX
f_samp_topp_min: dd 0.01                ; SAMP_TOPP_MIN
f_samp_topp_max: dd 1.0
align 8
d_1e6:          dq 1000000.0
d_1e9:          dq 1000000000.0

ban_line:       db "==============================================================================", 10, 0
ban_title_pre:  db "  asm-llm OS v2.0 | Bare-Metal ", 0
ban_title_post: db " in 100% Pure x86-64 Assembly", 10, 0
ban_cpu:        db "  CPU   : ", 0
%if AVX1
ban_avx_tsc:    db " (AVX1, TSC ", 0
%elif SSE2
ban_avx_tsc:    db " (SSE2, TSC ", 0
%else
ban_avx_tsc:    db " (AVX2+FMA, TSC ", 0
%endif
ban_mhz_nl:     db " MHz)", 10, 0
ban_smp:        db "  SMP   : ", 0
ban_smp_tail:   db " x86-64 cores online (APIC INIT-SIPI-SIPI, lock-free)", 10, 0
ban_ram:        db "  RAM   : ", 0
ban_ram_mid:    db " MiB | Arena: ", 0
ban_boot_lbl:   db " MiB | Boot: ", 0
ban_model:      db "  Model : ", 0
ban_qwen3:      db "Qwen3-", 0
ban_q8:         db " Q8_0 (", 0
%ifndef QWEN35
; ban_q4k / ban_q4k_mix must sit at the same distance as ban_q4 / ban_q4_mix
ban_q4:         db " Q4_0 (", 0
ban_q4_mix:     db " Q4_0-mix (", 0
ban_q4_all:     db " Q4_0-all (", 0
ban_q4k:        db " Q4_K (", 0
ban_q4k_mix:    db " Q4_K-mix (", 0
ban_q4k_all:    db " Q4_K-all (", 0
%endif
ban_mod_at:     db " MiB @ 0x", 0
ban_mod_lyr:    db ", ", 0
ban_mod_ctx:    db "L, ctx=", 0
%ifdef QWEN35
ban_qwen35:     db "Qwen3.5-2B", 0
%endif

msg_prompt_lbl: db "Prompt: ", 0
%if MAX_CHAT_SESSIONS > 1
msg_repl_help:  db "Chat: /new /sessions /use N /status /tokens"
%if TLOG
                db " /tlog"
%endif
%if NET
                db " /net"
%endif
                db " /more /clear /think /nothink /bench /clock /turbo /halt /reboot /help", 10
%else
msg_repl_help:  db "Interactive Bare-Metal Chat (/status, /tokens"
%if TLOG
                db ", /tlog"
%endif
%if NET
                db ", /net"
%endif
                db ", /more, /clear, /new, /think, /nothink, /bench, /clock, /turbo, /halt, /reboot, /help)", 10
%endif
                db "/clock reports TSC vs effective MHz;  /turbo on|off enables or parks turbo/HWP", 10
                db "Sampling: /temp [F]  /greedy  /top_p [F]  /top_k [N]  /seed [N]  /max [N]", 10
                db "/system [text|clear] (applied when a conversation starts)  /stats  /ctx", 10
                db "/clear asks for confirmation; /reset clears at once. Up/Down recall previous lines.", 10
                db "Ctrl-R or a serial BREAK reboots at any time, even mid-generation", 10
                db "/pci lists the PCI devices (network controllers are marked)", 10
%ifndef QWEN35
                db "/head [q8|q4k] shows or switches the LM head (q4k: Q4_K, rebuilt from the Q8_0 head in RAM)", 10
%endif
                db 0
msg_repl_prompt: db 10, "asm-llm> ", 0
cmd_greedy:     db "/greedy", 0
cmd_stats:      db "/stats", 0
cmd_ctx:        db "/ctx", 0
cmd_temp:       db "/temp", 0
cmd_top_p:      db "/top_p", 0
cmd_top_k:      db "/top_k", 0
cmd_seed:       db "/seed", 0
cmd_max:        db "/max", 0
cmd_system:     db "/system", 0
cmd_sys_clear:  db "clear", 0
msg_samp:          db "[samp] temp=", 0
msg_samp_greedy:   db " (greedy)", 0
msg_samp_topp:     db "  top_p=", 0
msg_samp_topk:     db "  top_k=", 0
msg_samp_max:      db "  max=", 0
msg_samp_seed:     db "  seed=", 0
msg_ctx_cmd:       db "[ctx] ", 0
msg_ctx_tok:       db " tokens", 10, 0
msg_sys_empty:     db "[system] (empty): /system <text> to set, /system clear to wipe", 10, 0
msg_sys_cur:       db "[system] ", 0
msg_sys_set:       db "[system] set (takes effect when a conversation starts, e.g. after /clear)", 10, 0
msg_sys_cleared:   db "[system] cleared", 10, 0
msg_stats_none:    db "[stats] no replies yet", 10, 0
msg_stats_last:    db "[stats] last prefill ", 0
msg_stats_pf:      db " tok, ", 0
msg_stats_dec:     db " tok/s; decode ", 0
msg_stats_d2:      db " tok, ", 0
msg_stats_tps:     db " tok/s", 10, 0
msg_chat_cleared: db "[chat] history cleared (ctx=0/", 0
msg_cut_hint:   db "[cut at max_tokens - type /more to continue this reply]", 10, 0
msg_more_none:  db "[chat] nothing to continue (only a reply cut at max_tokens, as the last turn)", 10, 0
msg_ctx_full:   db "[chat] context full, history reset (system prompt kept). /ctx for usage.", 10, 0
msg_shift1:     db "[chat] context full: dropped the oldest ", 0
msg_shift2:     db " turn(s), ", 0
msg_shift3:     db " tokens kept", 10, 0
msg_kv_full:    db "[kv] out of KV-cache memory; /clear this session or free another", 10, 0
%if MAX_CHAT_SESSIONS > 1
msg_session_created: db "[session] created and switched to #", 0
msg_session_switched: db "[session] switched to #", 0
msg_session_already_active: db "[session] already active: #", 0
msg_session_not_found: db "[session] invalid or inactive; use /sessions", 10, 0
msg_session_limit: db "[session] maximum session slots reached", 10, 0
msg_session_oom: db "[session] could not allocate private context; guest RAM exhausted", 10, 0
msg_sessions:   db "[sessions]", 10, 0
msg_session_current: db " (current)", 0
msg_session_entry: db "  #", 0
msg_session_pos: db "  ctx=", 0
msg_session_kv: db " kv=", 0
msg_session_blk: db " blocks", 0
msg_kv_pool:    db "[kv] pool=", 0
msg_kv_pool_mib: db " blocks (", 0
msg_kv_pool_free: db " MiB), free=", 0
msg_kv_pool_tail: db ", block=", 0
msg_kv_pool_tok: db " tokens", 10, 0
%endif
msg_think_on:   db "[mode] think=1 (Qwen3 reasoning enabled)", 10, 0
msg_think_off:  db "[mode] think=0 (direct answer mode)", 10, 0
msg_poweroff:   db "Powering off bare-metal VM...", 10, 0
msg_reboot:     db "Rebooting...", 10, 0
msg_heap_base:    db "HEAP BASE: 0x", 0
msg_heap_end:     db " | HEAP END: 0x", 0
msg_highmem_pass: db "HIGHMEM TEST: PASS | Address: 0x", 0
msg_highmem_fail: db "HIGHMEM TEST: FAIL (no usable/testable RAM above 4 GiB)", 10, 0
msg_alloc_test_pass: db "ALLOC TEST: PASS | Address: 0x", 0
msg_alloc_test_fail: db "ALLOC TEST: FAIL (allocation/zero/read-write verification)", 10, 0

msg_nl:         db 10, 0
msg_comma:      db ","
msg_slash:      db "/", 0
msg_ptoks:      db "PROMPT_TOKENS:", 0
msg_gtoks:      db "GEN_TOKENS:", 0
msg_prefill:    db "[asm-llm-os] prefill: ", 0
msg_decode:     db "[asm-llm-os] decode : ", 0
msg_in:         db " tok in ", 0
msg_ms_open:    db " ms (", 0
msg_tps_end:    db " tok/s)", 10, 0
msg_tps_cores:  db " tok/s, cores=", 0
msg_ctx_lbl:    db ") ctx=", 0
msg_close_nl:   db ")", 10, 0
msg_boot_ttft:  db "[asm-llm-os] boot   : ready ", 0
msg_clk_line:   db "[asm-llm-os] clock  : TSC ", 0
msg_clk_pf:     db " MHz, prefill ", 0
msg_clk_dec:    db " MHz, decode ", 0
msg_mhz_nl:     db " MHz", 10, 0
msg_turbo_usage:    db "[turbo] usage: /turbo on | /turbo off | /turbo", 10, 0
msg_turbo_enabled:  db "[turbo] performance policy applied (EIST/HWP or PERF_CTL)", 10, 0
msg_turbo_disabled: db "[turbo] turbo parked at the guaranteed/base P-state", 10, 0
msg_ttft_mid:   db " ms | boot->1st-tok ", 0
msg_ms_nl:      db " ms", 10, 0

def_cpu_brand:  db "x86-64 Processor", 0
bench_prompt:   db "Explain how a CPU cache works in 3 concise sentences.", 0

cmd_halt:       db "/halt", 0
cmd_reboot:     db "/reboot", 0
cmd_quit:       db "/quit", 0
cmd_exit:       db "exit", 0
cmd_clear:      db "/clear", 0
cmd_new:        db "/new", 0
cmd_reset:      db "/reset", 0
%if MAX_CHAT_SESSIONS > 1
cmd_sessions:   db "/sessions", 0
cmd_use_prefix: db "/use ", 0
%endif
cmd_think:      db "/think", 0
cmd_nothink:    db "/nothink", 0
cmd_bench:      db "/bench", 0
cmd_tokens:      db "/tokens"
cmd_tokens_len   equ $ - cmd_tokens
msg_token_count: db "Prompt tokens: ", 0
msg_tokens_usage: db "Usage: /tokens <text>", 10, 0
cmd_status:     db "/status", 0
msg_status:     db 'LLM_STATUS {"version":1,"ready":true,"cores":', 0
msg_used:       db ',"context_used":', 0
msg_capacity:   db ',"context_capacity":', 0
msg_status_end: db '}', 10, 0
cmd_clock:      db "/clock", 0
cmd_turbo:      db "/turbo", 0
cmd_turbo_on:   db "on", 0
cmd_turbo_off:  db "off", 0
cmd_help:       db "/help", 0
cmd_more:       db "/more", 0

; Tab completion table: command address, byte length.
; A zero address terminates the table.
align 8
completion_commands:
    dq cmd_bench, 6
    dq cmd_clear, 6
    dq cmd_clock, 6
    dq cmd_ctx, 4
    dq cmd_greedy, 7
    dq cmd_halt, 5
%ifndef QWEN35
    dq cmd_head, 5
%endif
    dq cmd_help, 5
    dq cmd_max, 4
    dq cmd_more, 5
    dq cmd_new, 4
    dq cmd_nothink, 8
    dq cmd_pci, 4
    dq cmd_quit, 5
    dq cmd_reboot, 7
    dq cmd_reset, 6
    dq cmd_seed, 5
%if MAX_CHAT_SESSIONS > 1
    dq cmd_sessions, 9
%endif
    dq cmd_stats, 6
    dq cmd_status, 7
%ifndef QWEN35
    dq cmd_system, 7
%endif
    dq cmd_temp, 5
    dq cmd_think, 6
    dq cmd_tokens, cmd_tokens_len
    dq cmd_top_k, 6
    dq cmd_top_p, 6
    dq cmd_turbo, 6
%if MAX_CHAT_SESSIONS > 1
    dq cmd_use_prefix, 4
%endif
%if NET
    dq completion_net, 4
%endif
%if TLOG
    dq completion_tlog, 5
%endif
    dq 0, 0

%if NET
completion_net:  db "/net"
%endif
%if TLOG
completion_tlog: db "/tlog"
%endif


key_prompt:       db "prompt", 0
key_max_tokens:   db "max_tokens", 0
key_ctx:          db "ctx", 0
key_threads:      db "threads", 0
key_think:        db "think", 0
key_raw:          db "raw", 0
key_shift:        db "ctx_shift", 0
key_shutdown:     db "shutdown", 0
key_batch:        db "batch", 0
key_print_tokens: db "print_tokens", 0
%ifdef QWEN35
key_taps:         db "taps", 0
key_logits:       db "logits", 0
lg_pre:  db 10, "LG", 0
lg_sp:   db " ", 0
lg_col:  db ":", 0
tap_l:   db "TAP l=", 0
tap_E:   db "E", 0
tap_F:   db "F", 0
tap_p:   db " p=", 0
tap_t:   db " t=", 0
tap_sum: db " sum=", 0
tap_abs: db " abs=", 0
tap_sq:  db " sq=", 0
tap_f8:  db " f8=", 0
align 16
d_absmask: dq 0x7FFFFFFFFFFFFFFF, 0
%endif
key_temp:         db "temp", 0
key_topp:         db "topp", 0
key_seed:         db "seed", 0
key_selftest:     db "selftest", 0
key_single_turn:  db "single_turn", 0

%if AVX1
msg_err_avx2:   db "[FATAL] CPU lacks AVX+SSSE3+SSE4.1+XSAVE (use QEMU -cpu host)", 10, 0
%elif SSE2
msg_err_avx2:   db "[FATAL] CPU lacks SSE2/FXSR (not an x86-64 CPU?)", 10, 0
%else
msg_err_avx2:   db "[FATAL] CPU lacks AVX2+FMA+XSAVE (use QEMU -cpu host)", 10, 0
%endif
msg_err_mb:     db "[FATAL] Invalid Multiboot 1 magic", 10, 0
msg_err_mod:    db "[FATAL] Missing .asmbin Multiboot module (pass -initrd model.asmbin)", 10, 0
msg_err_magic:  db "[FATAL] Invalid .asmbin magic (expected ASML)", 10, 0
%ifdef QWEN35
msg_err_oom:    db "[FATAL] Not enough free physical RAM (use -m 2G, or -m 4G for the 2B model)", 10, 0
msg_err_model:  db "[FATAL] model_init failed (arena OOM, or bad header / not .asmbin v3)", 10, 0
%else
msg_err_oom:    db "[FATAL] Not enough free physical RAM (use -m 2G)", 10, 0
msg_err_model:  db "[FATAL] model_init failed (arena OOM or bad header)", 10, 0
%endif

; ============================================================================
; Kernel State (.bss)
; ============================================================================
section .bss
alignb 8
g_mod_start:      resq 1
g_mod_end:        resq 1
g_mod_size:       resq 1
g_active_cores:   resq 1
g_chat_pos:       resq 1
g_trunc_pos:      resq 1
opt_shift:        resq 1
g_continue:       resd 1
%if MAX_CHAT_SESSIONS > 1
current_session:  resq 1
alignb 64
session_slots:    resb MAX_CHAT_SESSIONS * SESSION_SLOT_SIZE
%endif

opt_max_tok:      resq 1
opt_ctx_len:      resq 1
opt_req_threads:  resq 1
opt_rng:          resq 1
opt_seed:         resq 1
opt_topk:         resq 1
g_turn_prompt:    resq 1
stat_n_prompt:    resq 1
stat_n_gen:       resq 1
opt_temp:         resd 1
opt_topp:         resd 1
opt_think:        resd 1
opt_raw:          resd 1
opt_single_turn:  resd 1
opt_shutdown:     resd 1
opt_print_toks:   resd 1
opt_selftest:     resd 1
%ifdef QWEN35
opt_taps:         resd 1
opt_logits:       resd 1
%endif
opt_has_prompt:   resd 1
cur_show_ttft:    resd 1

tm_boot_ready:    resq 1
tm_prefill_start: resq 1
tm_prefill_end:   resq 1
tm_first_tok:     resq 1
tm_decode_start:  resq 1
tm_decode_end:    resq 1
tm_pf_mhz:        resq 1
tm_dec_mhz:       resq 1
tm_tmp:           resq 1

cpu_brand_raw:    resb 64
g_cpu_brand:      resb 64
g_cmdline_buf:    resb CMDLINE_BUF_SIZE
opt_prompt_buf:   resb CMDLINE_BUF_SIZE
cmd_key_buf:      resb 32
cmd_val_buf:      resb CMDLINE_BUF_SIZE
g_line_buf:       resb LINE_BUF_SIZE
opt_system_buf:   resb LINE_BUF_SIZE
stat_valid:       resd 1
