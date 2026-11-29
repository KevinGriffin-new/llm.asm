; ============================================================================
; os/kernel.asm — asm-llm OS v2.0 Bare-Metal Kernel, Boot Banner & REPL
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

extern g_ctx
extern g_mb_magic
extern g_mb_info
extern g_has_avx2_fma
extern g_tsc_mhz
extern g_total_ram_mb
extern g_arena_used_mb
extern g_smp_total_cpus
extern g_smp_online_cpus

extern serial_init
extern serial_putc
extern vga_clear
extern vga_set_color
extern console_write
extern console_write_cstr
extern console_readline
extern timer_init
extern timer_ns
extern qemu_shutdown
extern machine_reboot
extern check_reboot_key
extern hr_save_boot_info
extern hr_print_status
extern hr_reload
extern g_hr_reloaded

extern mem_init
extern smp_init
extern tp_shutdown
extern model_init
extern model_set_ctx
extern transformer_forward
extern transformer_prefill_n
extern transformer_forward_batch
extern g_ctx_draft
extern g_fwd_batch_logits
extern g_fwd_batch_stride
extern g_pf_tile_toks
extern g_pf_tile_draft
extern g_pf_fwd_toks
extern g_in_prefill
extern tok_build_chat_prompt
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

extern cpu_pm_init
extern cpu_pm_print_clock
extern cpu_pm_print_banner_tail
extern cpu_pm_enable
extern cpu_pm_disable
extern cpu_pm_mark
extern cpu_pm_effective_mhz
extern g_pm_flags

section .text

global kernel_main
global g_mod_start
global g_mod_end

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
    call    hr_save_boot_info           ; keep mmap/cmdline for /reload; detect handoff
    mov     dil, VGA_ATTR_GREY
    call    vga_clear

    ; Check AVX2 + FMA before executing any AVX instructions
    cmp     dword [rel g_has_avx2_fma], 0
    je      .err_no_avx2

    call    timer_init
    call    read_cpu_brand

    ; 2. Validate Multiboot 1 magic & extract module + cmdline
    cmp     dword [rel g_mb_magic], MB_BOOTLOADER_MAGIC
    jne     .err_multiboot

    mov     r12d, [rel g_mb_info]       ; r12 = Multiboot Info struct (phys addr)

    ; Initialize default kernel options
    mov     byte [rel opt_prompt_buf], 0
    mov     dword [rel opt_has_prompt], 0
    mov     qword [rel opt_max_tok], 128
    mov     qword [rel opt_ctx_len], 4096
    mov     qword [rel opt_req_threads], 0 ; 0 = all online SMP cores
    mov     dword [rel opt_think], 0
    mov     dword [rel opt_raw], 0
    mov     dword [rel opt_single_turn], 0
    mov     dword [rel opt_shutdown], 0
    mov     dword [rel opt_print_toks], 0
    mov     qword [rel g_chat_pos], 0
    mov     dword [rel opt_temp], 0     ; 0.0f = greedy argmax
    mov     eax, 0x3F733333             ; 0.95f
    mov     [rel opt_topp], eax
    mov     qword [rel opt_topk], 0
    mov     qword [rel opt_seed], 42
    mov     qword [rel opt_rng], 42
    mov     dword [rel clear_pending], 0
    mov     dword [rel stat_valid], 0
    mov     byte [rel opt_system_buf], 0
    mov     dword [rel opt_spec], 2     ; 2 = auto (on if a draft model loads)
    mov     qword [rel opt_spec_k], SPEC_K_DEFAULT
    mov     dword [rel g_draft_loaded], 0
    mov     dword [rel g_draft_stale], 0
    mov     qword [rel g_draft_pos], 0
    mov     qword [rel g_spec_proposed], 0
    mov     qword [rel g_spec_accepted], 0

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
    cmp     r14, r13
    jbe     .err_no_module
    mov     [rel g_mod_start], r13
    mov     [rel g_mod_end], r14
    mov     r15, r14
    sub     r15, r13                    ; r15 = mod_size
    mov     [rel g_mod_size], r15

    ; Optional second Multiboot module = draft model (or reserved with the first)
    mov     qword [rel g_mod2_start], 0
    mov     qword [rel g_mod2_end], 0
    mov     qword [rel g_mod2_size], 0
    mov     eax, [r12 + MBI_MODS_COUNT]
    cmp     eax, 2
    jb      .mod_span
    mov     eax, [r12 + MBI_MODS_ADDR]
    add     rax, 16                     ; second mb_module_t
    mov     r8d, [rax + MB_MOD_START]
    mov     r9d, [rax + MB_MOD_END]
    cmp     r9, r8
    jbe     .mod_span
    cmp     dword [r8 + HDR_MAGIC], ASMBIN_MAGIC
    jne     .mod_span
    mov     [rel g_mod2_start], r8
    mov     [rel g_mod2_end], r9
    sub     r9, r8
    mov     [rel g_mod2_size], r9

.mod_span:
    ; Reserve the closed interval covering every loaded module
    mov     rsi, r13
    mov     rdx, r14
    mov     r8, [rel g_mod2_start]
    test    r8, r8
    jz      .mem_init
    cmp     r8, rsi
    jae     .span_hi
    mov     rsi, r8
.span_hi:
    mov     rax, [rel g_mod2_end]
    cmp     rax, rdx
    jbe     .mem_init
    mov     rdx, rax

.mem_init:
    ; Verify ASML magic in physical RAM before anything else
    cmp     dword [r13 + HDR_MAGIC], ASMBIN_MAGIC
    jne     .err_bad_magic

    ; 3. Initialize bare-metal physical memory bump allocator
    mov     rdi, r12
    call    mem_init
    test    rax, rax
    js      .err_oom

    ; 4. Boot all SMP AP cores via Local APIC INIT-SIPI-SIPI + 16-bit trampoline
    mov     rdi, [rel opt_req_threads]
    call    smp_init
    mov     [rel g_active_cores], rax
    call    cpu_pm_init                 ; probe turbo/HWP/APERF
    call    cpu_pm_enable               ; default: performance policy (HWP/EIST). /turbo off still works.

    ; 5. Bind target Qwen3 model zero-copy & allocate KV-cache / scratch arena
    lea     rdi, [rel g_ctx]
    call    model_set_ctx
    mov     rdi, r13                    ; mod_start
    mov     rsi, r15                    ; mod_size
    mov     rdx, [rel opt_ctx_len]      ; max_seq_override
    call    model_init
    test    rax, rax
    js      .err_model

    ; 5b. Draft model: second module, or the same weights if spec=1 (self-draft)
    mov     rdi, [rel g_mod2_start]
    mov     rsi, [rel g_mod2_size]
    test    rdi, rdi
    jnz     .load_draft
    cmp     dword [rel opt_spec], 1
    jne     .draft_done                 ; auto/off: no self-draft unless requested
    mov     rdi, r13
    mov     rsi, r15
.load_draft:
    call    load_draft_model
    cmp     dword [rel g_draft_loaded], 0
    je      .draft_done
    cmp     dword [rel opt_spec], 2     ; auto -> on
    jne     .draft_done
    mov     dword [rel opt_spec], 1
.draft_done:
    cmp     dword [rel opt_spec], 2
    jne     .spec_resolved
    mov     dword [rel opt_spec], 0
.spec_resolved:

    ; Capture boot-ready timestamp (from _start to model+SMP ready)
    call    timer_ns
    mov     [rel tm_boot_ready], rax

    ; 6. Print colored Bare-Metal OS Boot Banner (80-column clean)
    call    print_boot_banner
    call    hr_print_status             ; build id + "[reload] hot-reload #N" line

    ; 7. Batch mode (if prompt= was supplied via kernel cmdline);
    ;    skipped after a hot reload so a batch cmdline does not re-run
    cmp     dword [rel g_hr_reloaded], 0
    jne     .enter_repl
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

    ; /reboot — hard reset (KBC -> 0xCF9 -> triple fault)
    mov     rdi, r12
    lea     rsi, [rel cmd_reboot]
    call    str_eq
    test    eax, eax
    jnz     .do_reboot

    ; /reload — receive a new kernel over COM1, keep the model in RAM
    mov     rdi, r12
    lea     rsi, [rel cmd_reload]
    call    str_eq
    test    eax, eax
    jnz     .do_reload

    ; Cancel a pending /clear unless this line is exactly /clear
    mov     rdi, r12
    lea     rsi, [rel cmd_clear]
    call    str_eq
    test    eax, eax
    jnz     .chk_clear
    cmp     dword [rel clear_pending], 0
    je      .chk_new
    mov     dword [rel clear_pending], 0
    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_clear_cancel]
    call    write_cstr
    jmp     .chk_new

.chk_clear:
    cmp     dword [rel clear_pending], 0
    jne     .do_clear
    mov     dword [rel clear_pending], 1
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_clear_confirm]
    call    write_cstr
    jmp     .repl_loop

    ; /new, /reset — reset multi-turn KV-cache history immediately
.chk_new:
    mov     rdi, r12
    lea     rsi, [rel cmd_new]
    call    str_eq
    test    eax, eax
    jnz     .do_clear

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
    mov     dword [rel clear_pending], 0
    mov     qword [rel g_chat_pos], 0
    mov     qword [rel g_draft_pos], 0
    mov     dword [rel g_draft_stale], 0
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
    mov     qword [rel g_draft_pos], 0
    lea     rdi, [rel bench_prompt]
    xor     esi, esi
    call    run_inference
    mov     [rel opt_max_tok], r13
    mov     [rel opt_single_turn], r14d
    mov     qword [rel g_chat_pos], 0
    mov     qword [rel g_draft_pos], 0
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
    jz      .chk_spec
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

.chk_spec:
    ; /spec, /spec on, /spec off, /spec k N
    mov     eax, [r12]
    cmp     eax, 0x6570732F             ; '/spe'
    jne     .chk_help
    cmp     byte [r12 + 4], 'c'
    jne     .chk_help
    mov     al, [r12 + 5]
    test    al, al
    jz      .spec_status
    cmp     al, ' '
    je      .spec_args
    cmp     al, 9
    jne     .chk_help
.spec_args:
    lea     r13, [r12 + 6]
.spec_skip:
    mov     al, [r13]
    cmp     al, ' '
    je      .spec_adv
    cmp     al, 9
    je      .spec_adv
    jmp     .spec_arg0
.spec_adv:
    inc     r13
    jmp     .spec_skip
.spec_arg0:
    mov     al, [r13]
    test    al, al
    jz      .spec_status
    ; "on"
    cmp     al, 'o'
    jne     .spec_chk_off
    cmp     byte [r13 + 1], 'n'
    jne     .spec_chk_off
    mov     al, [r13 + 2]
    test    al, al
    jz      .spec_on
    cmp     al, ' '
    je      .spec_on
    jmp     .spec_chk_k
.spec_on:
    cmp     dword [rel g_draft_loaded], 0
    jne     .spec_on_ok
    mov     rdi, [rel g_mod_start]
    mov     rsi, [rel g_mod_size]
    call    load_draft_model
    cmp     dword [rel g_draft_loaded], 0
    je      .spec_no_draft
.spec_on_ok:
    mov     dword [rel opt_spec], 1
    call    sync_draft_kv_if_stale
    jmp     .spec_status
.spec_no_draft:
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_spec_nodraft]
    call    write_cstr
    jmp     .repl_loop
.spec_chk_off:
    cmp     byte [r13], 'o'
    jne     .spec_chk_k
    cmp     byte [r13 + 1], 'f'
    jne     .spec_chk_k
    cmp     byte [r13 + 2], 'f'
    jne     .spec_chk_k
    mov     dword [rel opt_spec], 0
    jmp     .spec_status
.spec_chk_k:
    cmp     byte [r13], 'k'
    jne     .spec_status
    inc     r13
.spec_k_skip:
    mov     al, [r13]
    cmp     al, ' '
    je      .spec_k_adv
    cmp     al, 9
    je      .spec_k_adv
    cmp     al, '='
    je      .spec_k_adv
    jmp     .spec_k_parse
.spec_k_adv:
    inc     r13
    jmp     .spec_k_skip
.spec_k_parse:
    mov     rdi, r13
    call    parse_u64
    cmp     rax, SPEC_K_MIN
    jae     .spec_k_hi
    mov     eax, SPEC_K_MIN
.spec_k_hi:
    cmp     rax, SPEC_K_MAX
    jbe     .spec_k_store
    mov     eax, SPEC_K_MAX
.spec_k_store:
    mov     [rel opt_spec_k], rax
.spec_status:
    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_spec_off]
    cmp     dword [rel opt_spec], 1
    jne     .spec_msg
    cmp     dword [rel g_draft_loaded], 0
    je      .spec_msg
    lea     rsi, [rel msg_spec_on]
.spec_msg:
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel opt_spec_k]
    call    write_u64
    mov     edi, 1
    cmp     dword [rel g_draft_stale], 0
    je      .spec_nl
    mov     edi, 1
    lea     rsi, [rel msg_spec_stale]
    call    write_cstr
.spec_nl:
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
    jmp     .repl_loop

.chk_help:
    mov     rdi, r12
    lea     rsi, [rel cmd_help]
    call    str_eq
    test    eax, eax
    jz      .chk_greedy
    mov     dil, VGA_ATTR_GREY
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_repl_help]
    call    write_cstr
    jmp     .repl_loop

.chk_greedy:
    mov     rdi, r12
    lea     rsi, [rel cmd_greedy]
    call    str_eq
    test    eax, eax
    jz      .chk_stats
    mov     dword [rel opt_temp], 0
    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_greedy_on]
    call    write_cstr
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
    jz      .chk_pref
    call    print_ctx_cmd
    jmp     .repl_loop

.chk_pref:
    mov     rdi, r12
    lea     rsi, [rel cmd_temp]
    call    cmd_match
    test    eax, eax
    jnz     .do_temp
    mov     rdi, r12
    lea     rsi, [rel cmd_top_p]
    call    cmd_match
    test    eax, eax
    jnz     .do_topp
    mov     rdi, r12
    lea     rsi, [rel cmd_topp]
    call    cmd_match
    test    eax, eax
    jnz     .do_topp
    mov     rdi, r12
    lea     rsi, [rel cmd_top_k]
    call    cmd_match
    test    eax, eax
    jnz     .do_topk
    mov     rdi, r12
    lea     rsi, [rel cmd_topk]
    call    cmd_match
    test    eax, eax
    jnz     .do_topk
    mov     rdi, r12
    lea     rsi, [rel cmd_seed]
    call    cmd_match
    test    eax, eax
    jnz     .do_seed
    mov     rdi, r12
    lea     rsi, [rel cmd_system]
    call    cmd_match
    test    eax, eax
    jnz     .do_system
    mov     rdi, r12
    lea     rsi, [rel cmd_max]
    call    cmd_match
    test    eax, eax
    jnz     .do_max
    mov     rdi, r12
    lea     rsi, [rel cmd_max_tokens]
    call    cmd_match
    test    eax, eax
    jnz     .do_max
    jmp     .chk_unknown

.do_temp:
    cmp     byte [r8], 0
    je      .show_temp
    mov     rdi, r8
    call    parse_f32
    vmovss  [rel opt_temp], xmm0
.show_temp:
    call    print_samp_cmd
    jmp     .repl_loop

.do_topp:
    cmp     byte [r8], 0
    je      .show_temp
    mov     rdi, r8
    call    parse_f32
    vmovss  [rel opt_topp], xmm0
    jmp     .show_temp

.do_topk:
    cmp     byte [r8], 0
    je      .show_temp
    mov     rdi, r8
    call    parse_u64
    mov     [rel opt_topk], rax
    jmp     .show_temp

.do_seed:
    cmp     byte [r8], 0
    je      .show_temp
    mov     rdi, r8
    call    parse_u64
    test    rax, rax
    jnz     .st_seed_cmd
    mov     rax, 1
.st_seed_cmd:
    mov     [rel opt_seed], rax
    mov     [rel opt_rng], rax
    jmp     .show_temp

.do_max:
    cmp     byte [r8], 0
    je      .show_temp
    mov     rdi, r8
    call    parse_u64
    test    rax, rax
    jnz     .max_ok
    mov     rax, 1
.max_ok:
    cmp     rax, MAX_GEN_TOKENS
    jbe     .max_st
    mov     rax, MAX_GEN_TOKENS
.max_st:
    mov     [rel opt_max_tok], rax
    jmp     .show_temp

.do_system:
    cmp     byte [r8], 0
    je      .show_sys
    ; "/system clear" wipes the system prompt
    mov     rdi, r8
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
    mov     rsi, r8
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

.chk_unknown:
    cmp     byte [r12], '/'
    jne     .run_user_prompt
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_unknown]
    call    write_cstr
    jmp     .repl_loop

.run_user_prompt:
    mov     rdi, r12
    xor     esi, esi
    call    run_inference
    jmp     .repl_loop

.do_reload:
    call    hr_reload                   ; returns only if the image was rejected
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
.fatal:
    push    rdi
    mov     dil, VGA_ATTR_RED
    call    vga_set_color
    pop     rdi
    call    console_write_cstr
    call    tp_shutdown
    call    qemu_shutdown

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
    mov     qword [rel g_spec_proposed], 0
    mov     qword [rel g_spec_accepted], 0
    mov     rax, [rel opt_seed]
    mov     [rel opt_rng], rax          ; deterministic per /seed for each reply
    lea     rbp, [rel g_ctx]

    ; Build prompt tokens via pure-asm BPE + Qwen3 chat template
    mov     rsi, [rbp + CTX_BUF_PROMPT]
    mov     rdx, MAX_PROMPT_TOKENS
    mov     ecx, [rel opt_raw]
    mov     r8d, [rel opt_think]
    xor     r9, r9
    cmp     qword [rel g_chat_pos], 0
    jne     .tok_go
    cmp     byte [rel opt_system_buf], 0
    je      .tok_go
    lea     r9, [rel opt_system_buf]
.tok_go:
    call    tok_build_chat_prompt
    mov     r12, rax                    ; r12 = n_prompt
    test    r12, r12
    jz      .done

    ; Multi-turn KV-cache management
    cmp     dword [rel opt_single_turn], 0
    je      .chk_ctx_room
    mov     qword [rel g_chat_pos], 0
    mov     qword [rel g_draft_pos], 0
    jmp     .ctx_room_ok
.chk_ctx_room:
    mov     rax, [rel g_chat_pos]
    test    rax, rax
    jz      .ctx_room_ok
    lea     rcx, [rax + r12 + 64]
    cmp     rcx, [rbp + CTX_MAX_SEQ]
    jb      .ctx_room_ok
    mov     qword [rel g_chat_pos], 0
    mov     qword [rel g_draft_pos], 0
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_ctx_full]
    call    write_cstr
.ctx_room_ok:
    mov     rax, [rbp + CTX_MAX_SEQ]
    cmp     r12, rax
    jbe     .prompt_len_ok
    mov     r12, rax
.prompt_len_ok:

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
    mov     qword [rel g_pf_tile_toks], 0
    mov     qword [rel g_pf_tile_draft], 0
    mov     qword [rel g_pf_fwd_toks], 0
    mov     dword [rel g_in_prefill], 1

    mov     r13, [rel g_chat_pos]       ; pos = g_chat_pos
    xor     ebx, ebx                    ; i = 0
    mov     r14, [rbp + CTX_BUF_PROMPT]
.prefill_lp:
    call    check_reboot_key            ; Ctrl-R / BREAK works mid-prefill
    cmp     rbx, r12
    jae     .prefill_done
    lea     rdi, [r14 + rbx*4]          ; tokens + i
    mov     rsi, r13                    ; pos
    mov     rdx, r12
    sub     rdx, rbx                    ; remaining
    cmp     rdx, PREFILL_TILE
    jbe     .pf_n
    mov     edx, PREFILL_TILE
.pf_n:
    mov     r15, rdx                    ; preserve n across the call
    xor     ecx, ecx
    lea     rax, [rbx + r15]
    cmp     rax, r12
    sete    cl                          ; compute_logits if tile includes last prompt tok
    call    transformer_prefill_n
    add     rbx, r15
    add     r13, r15
    jmp     .prefill_lp

.prefill_done:
    mov     rdi, r12                    ; n_prompt
    call    prefill_draft_prompt
    mov     dword [rel g_in_prefill], 0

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
    xor     r15d, r15d                  ; n_gen = 0
    mov     rbx, [rel opt_max_tok]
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
    jae     .decode_ctx_full

    ; Speculative path (greedy only) or a single target forward
    call    spec_try_step
    test    eax, eax
    jnz     .decode_lp                  ; eax=1: produced next token, continue
    jmp     .decode_done                ; eax=0: hit EOS / cap inside a spec cycle

.decode_done_unfed:
    mov     dword [rsp], 1              ; r14 was emitted on max_tok hit, not yet forwarded
    jmp     .decode_done
.decode_ctx_full:
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_gen_ctx_full]
    call    write_cstr
.decode_done:
    call    timer_ns
    mov     [rel tm_decode_end], rax
    mov     edi, 3
    call    cpu_pm_mark                 ; slot 3 = decode end

    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr

    ; Close assistant turn in KV-cache for seamless Qwen3 multi-turn continuity
    cmp     dword [rel opt_single_turn], 0
    jne     .reset_chat_after

    ; If decode stopped at max_tokens, feed the last emitted token into KV-cache
    cmp     dword [rsp], 0
    je      .close_eot
    cmp     r13, [rbp + CTX_MAX_SEQ]
    jae     .save_chat_pos
    mov     rdi, r14
    mov     rsi, r13
    xor     edx, edx                    ; compute_logits = 0
    call    fwd_both
    inc     r13

.close_eot:
    ; Feed <|im_end|> (151645) and \n (198) so next turn's <|im_start|>user\n aligns exact
    cmp     dword [rel opt_raw], 0
    jne     .save_chat_pos
    lea     rax, [r13 + 2]
    cmp     rax, [rbp + CTX_MAX_SEQ]
    jae     .save_chat_pos
    mov     edi, TOK_IM_END
    mov     rsi, r13
    xor     edx, edx
    call    fwd_both
    inc     r13
    mov     edi, TOK_NL
    mov     rsi, r13
    xor     edx, edx
    call    fwd_both
    inc     r13
.save_chat_pos:
    mov     [rel g_chat_pos], r13
    cmp     dword [rel opt_spec], 1
    jne     .save_pos_done
    cmp     dword [rel g_draft_loaded], 0
    je      .save_pos_done
    cmp     dword [rel g_draft_stale], 0
    jne     .save_pos_done
    mov     [rel g_draft_pos], r13
.save_pos_done:
    jmp     .after_kv_close

.reset_chat_after:
    mov     qword [rel g_chat_pos], 0
    mov     qword [rel g_draft_pos], 0
.after_kv_close:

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
    mov     [rel stat_ctx_used], r13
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
    lea     rsi, [rel msg_tps_close]
    call    write_cstr
    call    print_tile_counts
    mov     edi, 1
    lea     rsi, [rel msg_nl]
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

    ; Speculative-decoding acceptance line (only if we drafted any tokens)
    mov     rax, [rel g_spec_proposed]
    test    rax, rax
    jz      .chk_ttft
    mov     edi, 1
    lea     rsi, [rel msg_spec]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_spec_accepted]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_slash]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_spec_proposed]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_spec_mid]
    call    write_cstr
    ; accept % = 100 * accepted / proposed
    vcvtsi2sd xmm0, xmm0, qword [rel g_spec_accepted]
    vmulsd  xmm0, xmm0, [rel d_100]
    vcvtsi2sd xmm1, xmm1, qword [rel g_spec_proposed]
    vdivsd  xmm0, xmm0, xmm1
    mov     edi, 1
    call    write_f64_2dp
    mov     edi, 1
    lea     rsi, [rel msg_spec_pct]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel opt_spec_k]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_close_nl]
    call    write_cstr

.chk_ttft:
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

; ----------------------------------------------------------------------------
; uint64 pick_next_token(void) -> rax
; ----------------------------------------------------------------------------
pick_next_token:
    lea     rax, [rel g_ctx]
    vmovss  xmm0, [rel opt_temp]
    vxorps  xmm1, xmm1, xmm1
    vucomiss xmm0, xmm1
    ja      .sample
    mov     rdi, [rax + CTX_BUF_LOGITS]
    mov     rsi, [rax + CTX_VOCAB_SIZE]
    jmp     argmax_f32
.sample:
    mov     rdi, [rax + CTX_BUF_LOGITS]
    mov     rsi, [rax + CTX_BUF_PROBS]
    mov     rdx, [rax + CTX_VOCAB_SIZE]
    vmovss  xmm1, [rel opt_topp]
    lea     rcx, [rel opt_rng]
    mov     r9, [rel opt_topk]
    jmp     sample_top_p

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
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
    pop     r13
    pop     r12
    pop     rbx
    ret


; ----------------------------------------------------------------------------
; int cmd_match(const char *line in rdi, const char *cmd in rsi)
; Returns eax=1 if line is cmd or cmd followed by space/tab; r8 = args (or "").
; ----------------------------------------------------------------------------
cmd_match:
    push    rdi
    push    rsi
.lp:
    movzx   eax, byte [rsi]
    test    al, al
    jz      .endcmd
    cmp     [rdi], al
    jne     .no
    inc     rdi
    inc     rsi
    jmp     .lp
.endcmd:
    mov     al, [rdi]
    test    al, al
    jz      .yes
    cmp     al, ' '
    je      .skip
    cmp     al, 9
    je      .skip
.no:
    xor     eax, eax
    pop     rsi
    pop     rdi
    ret
.skip:
    inc     rdi
    mov     al, [rdi]
    cmp     al, ' '
    je      .skip
    cmp     al, 9
    je      .skip
.yes:
    mov     r8, rdi
    mov     eax, 1
    pop     rsi
    pop     rdi
    ret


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

; write xmm0 (f32) as 2 decimal places on fd=1
write_f32_2dp:
    vcvtss2sd xmm0, xmm0, xmm0
    mov     edi, 1
    jmp     write_f64_2dp

print_samp_cmd:
    push    rbx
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
    ja      .not_g
    mov     edi, 1
    lea     rsi, [rel msg_samp_greedy]
    call    write_cstr
.not_g:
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
    pop     rbx
    ret

print_ctx_cmd:
    push    rbx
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
    lea     rax, [rel g_ctx]
    mov     edi, 1
    mov     rsi, [rax + CTX_MAX_SEQ]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_ctx_kv]
    call    write_cstr
    mov     edi, 1
%if KV8
    lea     rsi, [rel msg_kv_q8]
%else
    lea     rsi, [rel msg_kv_f32]
%endif
    call    write_cstr
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
    pop     rbx
    ret

print_system_cmd:
    push    rbx
    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    cmp     byte [rel opt_system_buf], 0
    jne     .has
    mov     edi, 1
    lea     rsi, [rel msg_sys_empty]
    call    write_cstr
    pop     rbx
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
    pop     rbx
    ret

print_stats_cmd:
    push    rbx
    call    print_ctx_cmd
    call    print_samp_cmd
    call    print_system_cmd
    cmp     dword [rel stat_valid], 0
    jne     .have
    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_stats_none]
    call    write_cstr
    pop     rbx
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
    ; prefill tok/s
    mov     rax, [rel tm_prefill_end]
    sub     rax, [rel tm_prefill_start]
    test    rax, rax
    jnz     .pf_nz
    mov     rax, 1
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
    mov     rax, [rel tm_decode_end]
    sub     rax, [rel tm_decode_start]
    test    rax, rax
    jnz     .dc_nz
    mov     rax, 1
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
    lea     rsi, [rel msg_tps_unit]
    call    write_cstr
    call    print_tile_counts
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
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
    call    cpu_pm_print_banner_tail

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
    ; weight type: Q8_0 (v1/v2); v3: Q4_0 / Q4_K (all projections Q4, embedding
    ; Q8), -mix (some projections Q8), -all (embedding / LM head Q4_0 too)
    lea     rax, [rel g_ctx]
    lea     rsi, [rel ban_q8]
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

    ; Cache line (does not change the Model: banner regex)
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel ban_cache]
    call    write_cstr
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
%if KV8
    lea     rsi, [rel ban_cache_q8]
%else
    lea     rsi, [rel ban_cache_f32]
%endif
    call    write_cstr

    cmp     dword [rel g_draft_loaded], 0
    je      .ban_end
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel ban_draft]
    call    write_cstr
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel ban_draft_self]
    mov     rax, [rel g_mod2_size]
    test    rax, rax
    jz      .ban_draft_sz
    lea     rsi, [rel ban_draft_mod]
.ban_draft_sz:
    call    write_cstr
    mov     rax, [rel g_mod2_size]
    test    rax, rax
    jnz     .ban_draft_mb
    mov     rax, [rel g_mod_size]
.ban_draft_mb:
    add     rax, 524288
    shr     rax, 20
    mov     edi, 1
    mov     rsi, rax
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel ban_draft_tail]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel opt_spec_k]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_close_nl]
    call    write_cstr

.ban_end:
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
; print_model_name — emit "Qwen3-<size>B" from the loaded .asmbin header.
; .asmbin has no GGUF general.name / general.size_label, so the size label is
; computed from vocab, dim, n_layers, head/KV dims and the Qwen3 layout
; (tied embeddings, QK-Norm, SwiGLU) and rounded to tenths of a billion.
; ----------------------------------------------------------------------------
print_model_name:
    push    rbx
    push    r12
    sub     rsp, 8                      ; 16-byte align + 3-byte print buf

    lea     rbx, [rel g_ctx]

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
; Draft-model load, prefill, and speculative verify
; ============================================================================

; void print_tile_counts(void)
; Appends " tile=<target>+<draft> fwd=<n>" (no trailing newline).
print_tile_counts:
    mov     edi, 1
    lea     rsi, [rel msg_tile_eq]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_pf_tile_toks]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_plus]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_pf_tile_draft]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_fwd_eq]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_pf_fwd_toks]
    call    write_u64
    ret

; void copy_bytes(dst rdi, src rsi, n rcx)
copy_bytes:
    cld
    rep     movsb
    ret

; int sync_draft_kv_if_stale(void)
; If the draft KV is behind g_chat_pos, copy K/V (and Q8 scales) from the
; target when both contexts share the same weights and shape (self-draft).
; Otherwise mark g_draft_stale so speculation stays off until /new.
; Returns 0 if draft pos now matches, -1 if stale.
sync_draft_kv_if_stale:
    push    rbx
    push    r12
    push    r13
    xor     eax, eax
    cmp     dword [rel g_draft_loaded], 0
    je      .ok
    mov     rdx, [rel g_chat_pos]
    cmp     rdx, [rel g_draft_pos]
    je      .ok
    lea     rbx, [rel g_ctx]
    lea     r12, [rel g_ctx_draft]
    mov     rax, [rbx + CTX_MMAP_BASE]
    cmp     rax, [r12 + CTX_MMAP_BASE]
    jne     .stale
    mov     rax, [rbx + CTX_N_LAYERS]
    cmp     rax, [r12 + CTX_N_LAYERS]
    jne     .stale
    mov     rax, [rbx + CTX_MAX_SEQ]
    cmp     rax, [r12 + CTX_MAX_SEQ]
    jne     .stale
    mov     rax, [rbx + CTX_KV_DIM]
    cmp     rax, [r12 + CTX_KV_DIM]
    jne     .stale
    mov     rax, [rbx + CTX_N_KV_HEADS]
    cmp     rax, [r12 + CTX_N_KV_HEADS]
    jne     .stale
    ; K and V: n_layers * max_seq * kv_dim bytes (KV8 int8). FP32 is *4.
    mov     r13, [rbx + CTX_N_LAYERS]
    imul    r13, [rbx + CTX_MAX_SEQ]
    imul    r13, [rbx + CTX_KV_DIM]
%if KV8 && FAST_Q8
    ; int8 KV: size already in bytes
%else
    shl     r13, 2
%endif
    mov     rdi, [r12 + CTX_BUF_K_CACHE]
    mov     rsi, [rbx + CTX_BUF_K_CACHE]
    mov     rcx, r13
    call    copy_bytes
    mov     rdi, [r12 + CTX_BUF_V_CACHE]
    mov     rsi, [rbx + CTX_BUF_V_CACHE]
    mov     rcx, r13
    call    copy_bytes
%if KV8 && FAST_Q8
    mov     r13, [rbx + CTX_N_LAYERS]
    imul    r13, [rbx + CTX_N_KV_HEADS]
    imul    r13, [rbx + CTX_MAX_SEQ]
    shl     r13, 2
    mov     rdi, [r12 + CTX_BUF_K_SCALES]
    mov     rsi, [rbx + CTX_BUF_K_SCALES]
    mov     rcx, r13
    call    copy_bytes
    mov     rdi, [r12 + CTX_BUF_V_SCALES]
    mov     rsi, [rbx + CTX_BUF_V_SCALES]
    mov     rcx, r13
    call    copy_bytes
%endif
    mov     rax, [rel g_chat_pos]
    mov     [rel g_draft_pos], rax
    mov     dword [rel g_draft_stale], 0
    xor     eax, eax
    jmp     .ok
.stale:
    mov     dword [rel g_draft_stale], 1
    mov     eax, -1
.ok:
    pop     r13
    pop     r12
    pop     rbx
    ret


; int64 load_draft_model(const void *base in rdi, uint64 size in rsi)
; Initializes g_ctx_draft from an already-resident .asmbin (second module or
; a second arena sharing the target's weights). Restores g_ctx on every path.
; Returns 0 on success, -1 on failure (and leaves g_draft_loaded = 0).
load_draft_model:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    test    r12, r12
    jz      .fail
    test    r13, r13
    jz      .fail
    cmp     dword [r12 + HDR_MAGIC], ASMBIN_MAGIC
    jne     .fail
    lea     rdi, [rel g_ctx_draft]
    call    model_set_ctx
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, [rel opt_ctx_len]
    call    model_init
    mov     rbx, rax
    lea     rdi, [rel g_ctx]
    call    model_set_ctx
    test    rbx, rbx
    js      .fail
    mov     dword [rel g_draft_loaded], 1
    xor     eax, eax
    jmp     .ret
.fail:
    mov     dword [rel g_draft_loaded], 0
    mov     eax, -1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; void prefill_draft_prompt(void)
; Replays the prompt tokens already prefilled on the target onto the draft
; KV cache, using the same tiled path as the target. Skipped when /spec is
; off (g_draft_loaded stays set so /spec on can resume) or the draft KV is
; stale mid-conversation. rdi = n_prompt, g_chat_pos = start of this turn.
prefill_draft_prompt:
    cmp     dword [rel g_draft_loaded], 0
    je      .ret
    cmp     dword [rel opt_spec], 1
    jne     .ret
    cmp     dword [rel g_draft_stale], 0
    jne     .ret
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    test    r12, r12
    jz      .out
    ; If earlier turns were filled only on the target, try a self-draft KV copy
    mov     rax, [rel g_draft_pos]
    cmp     rax, [rel g_chat_pos]
    je      .pos_ok
    call    sync_draft_kv_if_stale
    cmp     dword [rel g_draft_stale], 0
    jne     .out
.pos_ok:
    lea     rax, [rel g_ctx]
    mov     r14, [rax + CTX_BUF_PROMPT]
    mov     r13, [rel g_chat_pos]
    lea     rdi, [rel g_ctx_draft]
    call    model_set_ctx
    xor     ebx, ebx
.lp:
    cmp     rbx, r12
    jae     .done
    lea     rdi, [r14 + rbx*4]
    mov     rsi, r13
    mov     rdx, r12
    sub     rdx, rbx
    cmp     rdx, PREFILL_TILE
    jbe     .pf_n
    mov     edx, PREFILL_TILE
.pf_n:
    mov     r15, rdx
    xor     ecx, ecx                    ; draft prefill does not need logits
    call    transformer_prefill_n
    add     rbx, r15
    add     r13, r15
    jmp     .lp
.done:
    mov     [rel g_draft_pos], r13
    lea     rdi, [rel g_ctx]
    call    model_set_ctx
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
.ret:
    ret

; void fwd_both(uint32 tok, uint64 pos, int compute_logits)
; Forwards on the target, then (logits=0) on the draft if it is loaded.
fwd_both:
    push    rdi
    push    rsi
    push    rdx
    call    transformer_forward
    cmp     dword [rel g_draft_loaded], 0
    je      .out
    lea     rdi, [rel g_ctx_draft]
    call    model_set_ctx
    mov     rdi, [rsp + 16]             ; wait: 3 pushes, [rsp]=rdx, +8=rsi, +16=rdi
    ; I pushed rdi, rsi, rdx so [rsp]=saved rdx, +8=rsi, +16=rdi
    mov     rdi, [rsp + 16]
    mov     rsi, [rsp + 8]
    xor     edx, edx
    call    transformer_forward
    lea     rdi, [rel g_ctx]
    call    model_set_ctx
.out:
    pop     rdx
    pop     rsi
    pop     rdi
    ret

; uint64 spec_try_step(void)
; In (run_inference registers): r14=y0 already emitted, r13=pos of y0,
;   r15=n_gen, rbx=max_tok, rbp=g_ctx.
; Out: eax=1 and r14/r13/r15 updated to the next token to emit (decode_lp);
;      eax=0 if decoding should stop (EOS / cap handled here).
; Preserves rbx, rbp. Uses greedy argmax only; falls back to one target
; forward if speculation is off, temp!=0, or k cannot be at least 1.
spec_try_step:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; 6*8+40+8=96
    ; [rsp+0] k, [rsp+8] accepted, [rsp+16] orig_pos, [rsp+24] correction

    ; Conditions for speculation
    cmp     dword [rel opt_spec], 1
    jne     .regular
    cmp     dword [rel g_draft_loaded], 0
    je      .regular
    cmp     dword [rel g_draft_stale], 0
    jne     .regular
    vmovss  xmm0, [rel opt_temp]
    vxorps  xmm1, xmm1, xmm1
    vucomiss xmm0, xmm1
    ja      .regular                    ; sampling: not yet supported

    mov     r12, [rel opt_spec_k]       ; k
    ; Clamp so y0 plus k draft tokens stay inside the context and max_tok
    ; Room in context after writing y0: max_seq - (pos+1)
    lea     rax, [rel g_ctx]
    mov     rcx, [rax + CTX_MAX_SEQ]
    sub     rcx, r13
    dec     rcx                         ; remaining after y0
    cmp     rcx, r12
    jae     .k_tok
    mov     r12, rcx
.k_tok:
    mov     rcx, rbx
    sub     rcx, r15                    ; remaining emits after y0 already counted
    cmp     rcx, r12
    jae     .k_ok
    mov     r12, rcx
.k_ok:
    cmp     r12, 1
    jb      .regular
    mov     [rsp + 0], r12
    mov     [rsp + 16], r13

    ; y0
    lea     rax, [rel spec_toks]
    mov     [rax], r14d

    ; Draft y1..yk
    lea     rdi, [rel g_ctx_draft]
    call    model_set_ctx
    mov     r8, r14                     ; current tok
    mov     r9, r13                     ; current pos
    xor     r12d, r12d
    inc     r12                         ; i = 1
.draft_lp:
    cmp     r12, [rsp + 0]
    ja      .draft_done
    mov     rdi, r8
    mov     rsi, r9
    mov     edx, 1
    push    r8
    push    r9
    call    transformer_forward
    pop     r9
    pop     r8
    inc     r9
    lea     rax, [rel g_ctx_draft]
    mov     rdi, [rax + CTX_BUF_LOGITS]
    mov     rsi, [rax + CTX_VOCAB_SIZE]
    push    r8
    push    r9
    call    argmax_f32
    pop     r9
    pop     r8
    mov     r8, rax
    lea     rcx, [rel spec_toks]
    mov     [rcx + r12*4], eax
    inc     r12
    jmp     .draft_lp
.draft_done:
    lea     rdi, [rel g_ctx]
    call    model_set_ctx

    ; Batched target verify of y0..yk (k+1 tokens)
    lea     rdi, [rel spec_toks]
    mov     rsi, [rsp + 0]
    inc     rsi                         ; k+1
    mov     rdx, [rsp + 16]
    mov     ecx, 1
    call    transformer_forward_batch
    mov     rax, [rsp + 0]
    add     [rel g_spec_proposed], rax

    ; Greedy accept the longest matching prefix of y1..yk
    xor     r12d, r12d                  ; i = 0 (compare logits[i] vs y_{i+1})
    mov     qword [rsp + 8], 0          ; accepted
.accept_lp:
    cmp     r12, [rsp + 0]
    jae     .all_match
    mov     rdi, [rel g_fwd_batch_logits]
    mov     rax, r12
    imul    rax, [rel g_fwd_batch_stride]
    add     rdi, rax
    lea     rax, [rel g_ctx]
    mov     rsi, [rax + CTX_VOCAB_SIZE]
    push    r12
    call    argmax_f32
    pop     r12
    lea     rcx, [rel spec_toks]
    inc     r12
    cmp     eax, [rcx + r12*4]
    jne     .mismatch
    inc     qword [rsp + 8]             ; accepted++
    jmp     .accept_lp
.mismatch:
    mov     [rsp + 24], rax             ; correction
    jmp     .emit
.all_match:
    ; bonus token from logits[k]
    mov     rdi, [rel g_fwd_batch_logits]
    mov     rax, [rsp + 0]
    imul    rax, [rel g_fwd_batch_stride]
    add     rdi, rax
    lea     rax, [rel g_ctx]
    mov     rsi, [rax + CTX_VOCAB_SIZE]
    call    argmax_f32
    mov     [rsp + 24], rax
.emit:
    mov     rax, [rsp + 8]
    add     [rel g_spec_accepted], rax

    ; Emit accepted drafts y1..y_accepted (y0 was already written by the caller)
    xor     r12d, r12d
.emit_lp:
    inc     r12
    cmp     r12, [rsp + 8]
    ja      .emitted
    lea     rax, [rel spec_toks]
    mov     r8d, [rax + r12*4]
    ; cap / context
    cmp     r15, rbx
    jae     .stop_unfed_corr
    lea     rax, [rel g_ctx]
    mov     ecx, [rax + CTX_EOS_1]
    cmp     r8d, ecx
    je      .emit_and_stop
    mov     ecx, [rax + CTX_EOS_2]
    cmp     r8d, ecx
    je      .emit_and_stop
    mov     rax, [rbp + CTX_BUF_GEN]
    mov     [rax + r15*4], r8d
    inc     r15
    mov     rdi, r8
    push    r12
    call    tok_write_stdout
    pop     r12
    jmp     .emit_lp
.emit_and_stop:
    mov     rax, [rbp + CTX_BUF_GEN]
    mov     [rax + r15*4], r8d
    inc     r15
    mov     rdi, r8
    call    tok_write_stdout
    ; accepted drafts including this EOS are in target KV
    mov     r13, [rsp + 16]
    add     r13, [rsp + 8]
    inc     r13
    mov     r14, r8
    xor     eax, eax                    ; stop
    jmp     .restore_yes

.stop_unfed_corr:
    ; Should not happen if k was clamped; treat as stop
    mov     r13, [rsp + 16]
    add     r13, [rsp + 8]
    inc     r13
    mov     r14, [rsp + 24]
    xor     eax, eax
    jmp     .restore_yes

.emitted:
    ; Sync draft KV if every draft token was accepted (missing y_k)
    mov     rax, [rsp + 8]
    cmp     rax, [rsp + 0]
    jne     .advance
    lea     rdi, [rel g_ctx_draft]
    call    model_set_ctx
    lea     rax, [rel spec_toks]
    mov     rcx, [rsp + 0]
    mov     edi, [rax + rcx*4]          ; y_k
    mov     rsi, [rsp + 16]
    add     rsi, rcx                    ; orig_pos + k
    xor     edx, edx
    call    transformer_forward
    lea     rdi, [rel g_ctx]
    call    model_set_ctx
.advance:
    mov     r13, [rsp + 16]
    add     r13, [rsp + 8]
    inc     r13                         ; pos of the correction / bonus (not in KV)
    mov     r14, [rsp + 24]
    mov     eax, 1                      ; continue (caller emits r14)
    jmp     .restore_yes

.regular:
    mov     rdi, r14
    mov     rsi, r13
    mov     edx, 1
    call    transformer_forward
    inc     r13
    call    pick_next_token
    mov     r14, rax
    mov     eax, 1
    ; fall through to restore
.restore_yes:
    ; Write updated r13/r14/r15 back over the saved copies so pops get them
    mov     [rsp + 40 + 16], r13        ; saved r13 is the 4th push from the end?
    ; Stack: sub 40, then earlier pushes were rbx,rbp,r12,r13,r14,r15 (last=r15 at lowest after sub? )
    ; After `sub rsp, 40`:
    ; [rsp+0..] locals
    ; [rsp+40] saved r15
    ; [rsp+48] saved r14
    ; [rsp+56] saved r13
    ; [rsp+64] saved r12
    ; [rsp+72] saved rbp
    ; [rsp+80] saved rbx
    ; [rsp+88] ret
    mov     [rsp + 56], r13
    mov     [rsp + 48], r14
    mov     [rsp + 40], r15
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Multiboot Kernel Cmdline Parser
; Supports:
;   prompt="text with spaces" (or prompt='...' or prompt=singleword)
;   max_tokens=N, ctx=N, threads=N, think=0|1, raw=0|1, shutdown=0|1,
;   print_tokens=0|1, temp=F, topp=F, seed=N, spec=0|1, spec_k=N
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
    jz      .chk_raw
    lea     rdi, [rel cmd_val_buf]
    call    parse_u64
    mov     [rel opt_think], eax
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
    jz      .chk_ptoks
    lea     rdi, [rel cmd_val_buf]
    call    parse_u64
    mov     [rel opt_shutdown], eax
    jmp     .tok_lp

.chk_ptoks:
    lea     rdi, [rel cmd_key_buf]
    lea     rsi, [rel key_print_tokens]
    call    str_eq
    test    eax, eax
    jz      .chk_temp
    lea     rdi, [rel cmd_val_buf]
    call    parse_u64
    mov     [rel opt_print_toks], eax
    jmp     .tok_lp

.chk_temp:
    lea     rdi, [rel cmd_key_buf]
    lea     rsi, [rel key_temp]
    call    str_eq
    test    eax, eax
    jz      .chk_topp
    lea     rdi, [rel cmd_val_buf]
    call    parse_f32
    vmovss  [rel opt_temp], xmm0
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
    jz      .chk_spec_key
    lea     rdi, [rel cmd_val_buf]
    call    parse_u64
    mov     [rel opt_single_turn], eax
    jmp     .tok_lp

.chk_spec_key:
    lea     rdi, [rel cmd_key_buf]
    lea     rsi, [rel key_spec]
    call    str_eq
    test    eax, eax
    jz      .chk_spec_k
    lea     rdi, [rel cmd_val_buf]
    call    parse_u64
    mov     [rel opt_spec], eax         ; 0=off, 1=on (disables auto)
    jmp     .tok_lp

.chk_spec_k:
    lea     rdi, [rel cmd_key_buf]
    lea     rsi, [rel key_spec_k]
    call    str_eq
    test    eax, eax
    jz      .tok_lp
    lea     rdi, [rel cmd_val_buf]
    call    parse_u64
    cmp     rax, SPEC_K_MIN
    jae     .cmd_k_hi
    mov     eax, SPEC_K_MIN
.cmd_k_hi:
    cmp     rax, SPEC_K_MAX
    jbe     .cmd_k_store
    mov     eax, SPEC_K_MAX
.cmd_k_store:
    mov     [rel opt_spec_k], rax
    jmp     .tok_lp

.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Read-Only Strings & Constants
; ============================================================================
section .rodata
align 8
d_1e6:          dq 1000000.0
d_1e9:          dq 1000000000.0
d_100:          dq 100.0

ban_line:       db "==============================================================================", 10, 0
ban_title_pre:  db "  asm-llm OS v2.0 | Bare-Metal ", 0
ban_title_post: db " in 100% Pure x86-64 Assembly", 10, 0
ban_cpu:        db "  CPU   : ", 0
ban_avx_tsc:    db " (AVX2+FMA, TSC ", 0
ban_mhz_nl:     db " MHz)", 10, 0
ban_smp:        db "  SMP   : ", 0
ban_smp_tail:   db " x86-64 cores online (APIC INIT-SIPI-SIPI, lock-free)", 10, 0
ban_ram:        db "  RAM   : ", 0
ban_ram_mid:    db " MiB | Arena: ", 0
ban_boot_lbl:   db " MiB | Boot: ", 0
ban_model:      db "  Model : ", 0
ban_qwen3:      db "Qwen3-", 0
ban_q8:         db " Q8_0 (", 0
; ban_q4k / ban_q4k_mix must sit at the same distance as ban_q4 / ban_q4_mix
ban_q4:         db " Q4_0 (", 0
ban_q4_mix:     db " Q4_0-mix (", 0
ban_q4_all:     db " Q4_0-all (", 0
ban_q4k:        db " Q4_K (", 0
ban_q4k_mix:    db " Q4_K-mix (", 0
ban_q4k_all:    db " Q4_K-all (", 0
ban_mod_at:     db " MiB @ 0x", 0
ban_mod_lyr:    db ", ", 0
ban_mod_ctx:    db "L, ctx=", 0

msg_prompt_lbl: db "Prompt: ", 0
msg_repl_help:  db "Interactive Bare-Metal Chat. Type a prompt, or:", 10
                db "  /help                 this list", 10
                db "  /temp [F]  /greedy    sampling temperature (0 = greedy, the default)", 10
                db "  /top_p [F] /top_k [N] nucleus / top-k (top_k=0 disables)", 10
                db "  /seed [N]  /max [N]   RNG seed, max new tokens per reply", 10
                db "  /system [text|clear]  system prompt (applied after /clear)", 10
                db "  /stats  /ctx          last speeds, tokens, context usage", 10
                db "  /clear                reset the conversation (asks for confirmation)", 10
                db "  /new  /reset          reset immediately, no confirmation", 10
                db "  /think  /nothink      Qwen3 reasoning on or off", 10
                db "  /clock  /turbo [on|off]  TSC vs effective MHz; enable or park turbo/HWP", 10
                db "  /spec [on|off|k N]    speculative decoding (auto if a draft model loads)", 10
                db "  /bench                built-in speed test", 10
                db "  /reload               new kernel over COM1, model stays in RAM", 10
                db "  /reboot  /halt        reset or power off", 10
                db "Ctrl-R or a serial BREAK reboots at any time, even mid-generation.", 10
                db "Up/Down arrows recall previous lines; Backspace edits the current one.", 10, 0
msg_repl_prompt: db 10, "asm-llm> ", 0
msg_chat_cleared: db "[chat] history cleared (ctx=0/", 0
msg_ctx_full:   db "[chat] context full, history reset (system prompt kept). /ctx for usage.", 10, 0
msg_think_on:   db "[mode] think=1 (Qwen3 reasoning enabled)", 10, 0
msg_think_off:  db "[mode] think=0 (direct answer mode)", 10, 0
msg_poweroff:   db "Powering off bare-metal VM...", 10, 0
msg_reboot:     db "Rebooting...", 10, 0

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
msg_tps_close:  db " tok/s)", 0
msg_tps_plain:  db " tok/s", 10, 0
msg_tps_unit:   db " tok/s", 0
msg_tile_eq:    db " tile=", 0
msg_plus:       db "+", 0
msg_fwd_eq:     db " fwd=", 0
msg_tps_cores:  db " tok/s, cores=", 0
msg_ctx_lbl:    db ") ctx=", 0
msg_close_nl:   db ")", 10, 0
msg_boot_ttft:  db "[asm-llm-os] boot   : ready ", 0
msg_ttft_mid:   db " ms | boot->1st-tok ", 0
msg_ms_nl:      db " ms", 10, 0
msg_clk_line:   db "[asm-llm-os] clock  : TSC ", 0
msg_clk_pf:     db " MHz, prefill ", 0
msg_clk_dec:    db " MHz, decode ", 0
msg_mhz_nl:     db " MHz", 10, 0
msg_turbo_usage:    db "[turbo] usage: /turbo on | /turbo off | /turbo", 10, 0
msg_turbo_enabled:  db "[turbo] performance policy applied (EIST/HWP or PERF_CTL)", 10, 0
msg_turbo_disabled: db "[turbo] turbo parked at the guaranteed/base P-state", 10, 0
msg_spec:       db "[asm-llm-os] spec   : accepted ", 0
msg_spec_mid:   db " draft toks (", 0
msg_spec_pct:   db "% accept, k=", 0
msg_spec_on:    db "[spec] on, k=", 0
msg_spec_off:   db "[spec] off, k=", 0
msg_spec_nodraft: db "[spec] no draft model (pass a second module, or /spec on to self-draft)", 10, 0
msg_spec_stale: db " (draft KV stale, /new to enable)", 0
ban_draft:      db "  Draft : ", 0
ban_draft_self: db "self (same weights, ", 0
ban_draft_mod:  db "module (", 0
ban_draft_tail: db " MiB, spec k=", 0

def_cpu_brand:  db "x86-64 Processor", 0
bench_prompt:   db "Explain how a CPU cache works in 3 concise sentences.", 0

cmd_halt:       db "/halt", 0
cmd_reboot:     db "/reboot", 0
cmd_reload:     db "/reload", 0
cmd_quit:       db "/quit", 0
cmd_exit:       db "exit", 0
cmd_clear:      db "/clear", 0
cmd_new:        db "/new", 0
cmd_reset:      db "/reset", 0
cmd_think:      db "/think", 0
cmd_nothink:    db "/nothink", 0
cmd_bench:      db "/bench", 0
cmd_clock:      db "/clock", 0
cmd_turbo:      db "/turbo", 0
cmd_turbo_on:   db "on", 0
cmd_turbo_off:  db "off", 0
cmd_help:       db "/help", 0
cmd_greedy:     db "/greedy", 0
cmd_stats:      db "/stats", 0
cmd_ctx:        db "/ctx", 0
cmd_temp:       db "/temp", 0
cmd_top_p:      db "/top_p", 0
cmd_topp:       db "/topp", 0
cmd_top_k:      db "/top_k", 0
cmd_topk:       db "/topk", 0
cmd_seed:       db "/seed", 0
cmd_system:     db "/system", 0
cmd_sys_clear:  db "clear", 0
cmd_max:        db "/max", 0
cmd_max_tokens: db "/max_tokens", 0

ban_cache:      db "  Cache : ", 0
ban_cache_q8:   db "Q8 KV (per-head scale)", 10, 0
ban_cache_f32:  db "FP32 KV", 10, 0

msg_clear_confirm: db "[chat] type /clear again to confirm, or anything else to cancel", 10, 0
msg_clear_cancel:  db "[chat] clear cancelled", 10, 0
msg_gen_ctx_full:  db 10, "[chat] stopped: context is full. /clear to start a new conversation.", 10, 0
msg_greedy_on:     db "[samp] greedy (temp=0)", 10, 0
msg_unknown:       db "[chat] unknown command, try /help", 10, 0
msg_samp:          db "[samp] temp=", 0
msg_samp_greedy:   db " (greedy)", 0
msg_samp_topp:     db "  top_p=", 0
msg_samp_topk:     db "  top_k=", 0
msg_samp_max:      db "  max=", 0
msg_samp_seed:     db "  seed=", 0
msg_ctx_cmd:       db "[ctx] ", 0
msg_ctx_kv:        db "  kv=", 0
msg_kv_q8:         db "q8", 0
msg_kv_f32:        db "f32", 0
msg_sys_empty:     db "[system] (empty)  -- /system <text> to set, /system clear to wipe", 10, 0
msg_sys_cur:       db "[system] ", 0
msg_sys_set:       db "[system] set (takes effect at the start of a conversation / after /clear)", 10, 0
msg_sys_cleared:   db "[system] cleared", 10, 0
msg_stats_none:    db "[stats] no replies yet", 10, 0
msg_stats_last:    db "[stats] last prefill ", 0
msg_stats_pf:      db " tok, ", 0
msg_stats_dec:     db " tok/s; decode ", 0
msg_stats_d2:      db " tok, ", 0

key_prompt:       db "prompt", 0
key_max_tokens:   db "max_tokens", 0
key_ctx:          db "ctx", 0
key_threads:      db "threads", 0
key_think:        db "think", 0
key_raw:          db "raw", 0
key_shutdown:     db "shutdown", 0
key_print_tokens: db "print_tokens", 0
key_temp:         db "temp", 0
key_topp:         db "topp", 0
key_seed:         db "seed", 0
key_single_turn:  db "single_turn", 0
key_spec:         db "spec", 0
key_spec_k:       db "spec_k", 0

msg_err_avx2:   db "[FATAL] CPU lacks AVX2+FMA+XSAVE (use QEMU -cpu host)", 10, 0
msg_err_mb:     db "[FATAL] Invalid Multiboot 1 magic", 10, 0
msg_err_mod:    db "[FATAL] Missing .asmbin Multiboot module (pass -initrd model.asmbin)", 10, 0
msg_err_magic:  db "[FATAL] Invalid .asmbin magic (expected ASML)", 10, 0
msg_err_oom:    db "[FATAL] Not enough free physical RAM (use -m 2G)", 10, 0
msg_err_model:  db "[FATAL] model_init failed (arena OOM or bad header)", 10, 0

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

opt_max_tok:      resq 1
opt_ctx_len:      resq 1
opt_req_threads:  resq 1
opt_seed:         resq 1
opt_rng:          resq 1
opt_temp:         resd 1
opt_topp:         resd 1
opt_topk:         resq 1
opt_think:        resd 1
opt_raw:          resd 1
opt_single_turn:  resd 1
opt_shutdown:     resd 1
opt_print_toks:   resd 1
opt_has_prompt:   resd 1
opt_spec:         resd 1
opt_spec_k:       resq 1
g_draft_loaded:   resd 1
g_draft_stale:    resd 1
alignb 8
g_draft_pos:      resq 1
g_mod2_start:     resq 1
g_mod2_end:       resq 1
g_mod2_size:      resq 1
g_spec_proposed:  resq 1
g_spec_accepted:  resq 1
spec_toks:        resd SPEC_BATCH_MAX
cur_show_ttft:    resd 1
clear_pending:    resd 1
stat_valid:       resd 1
alignb 8
stat_n_prompt:    resq 1
stat_n_gen:       resq 1
stat_ctx_used:    resq 1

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
