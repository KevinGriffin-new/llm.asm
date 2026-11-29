; ============================================================================
; os/hotreload.asm — Serial hot-reload kernel loader (/reload)
;
; The running kernel receives a new kernel image over COM1 into free arena RAM,
; checks it (per-block CRC32 + whole-image CRC32 + Multiboot header), stops the
; APs with an INIT IPI, and jumps to a tiny trampoline in low memory (0x6000)
; that leaves long mode, copies the image over 0x00100000 and enters the new
; kernel's ordinary 32-bit Multiboot entry with EAX=0x2BADB002 and EBX pointing
; at a synthetic Multiboot 1 info block (0x7000) whose single module is the
; .asmbin that is already in RAM. The new kernel therefore boots exactly as if
; GRUB had loaded it, except that the model bytes never move.
;
; Low memory used only at handoff time (never touched by the kernel otherwise):
;   0x6000-0x6FFF  trampoline code, params, GDT, stack
;   0x7000-0x7FFF  synthetic Multiboot info + module + cmdline + mmap + handoff
;   (0x8000-0x8FFF is the AP SIPI trampoline, re-installed by the new kernel)
;
; Wire protocol (all integers little-endian), after the host types "/reload\r":
;   kernel -> "HR:READY max=<n>\n"
;   host   -> header (32 bytes):
;               u32 magic 'HRK1' (0x314B5248)  u32 version (1)
;               u32 load_addr  u32 entry  u32 image_len
;               u32 core_end (highest byte the kernel needs, excluding the
;                             reload slack segment)
;               u32 image_crc32  u32 header_crc32 (of the first 28 bytes)
;   kernel -> "HR:ACK ...\n" or "HR:NAK <reason>\n" (back to the prompt)
;   per 4 KiB block (last one may be short):
;   host   -> u32 seq  u32 len  <len bytes>  u32 crc32(payload)
;   kernel -> "HR:OK <seq>\n" or "HR:NAK <seq>\n" (host resends that block)
;   kernel -> "HR:DONE crc=<hex>\n" then hands off, or "HR:FAIL <reason>\n".
; CRC32 is the zlib/IEEE one (reflected 0xEDB88320, init/xorout 0xFFFFFFFF).
; ============================================================================

bits 64
default rel

%include "os_constants.inc"

extern g_mb_magic
extern g_mb_info
extern g_tsc_hz
extern g_smp_apic_base
extern g_smp_online_cpus
extern g_heap_cur
extern g_heap_end
extern g_mod_start
extern g_mod_end
extern timer_ns
extern pit_delay_us
extern tp_shutdown
extern write_cstr
extern write_u64
extern write_hex64_raw
extern vga_set_color

global hr_save_boot_info
global hr_print_status
global hr_reload
global g_hr_reloaded

; --- Layout constants ---
%define HR_TRAMP_BASE       0x00006000
%define HR_P_SRC            0x00006F00
%define HR_P_DST            0x00006F04
%define HR_P_LEN            0x00006F08
%define HR_P_ZLEN           0x00006F0C
%define HR_P_ENTRY          0x00006F10
%define HR_P_MBI            0x00006F14
%define HR_NULL_IDTR        0x00006F20      ; 10 zero bytes -> any fault = triple fault = reset
%define HR_GDT              0x00006F40
%define HR_GDTR             0x00006F70
%define HR_STACK_TOP        0x00006FF0

%define HR_MBI_BASE         0x00007000
%define HR_MOD              0x00007060
%define HR_NAME             0x00007070
%define HR_MODSTR           0x00007090
%define HR_CMDLINE          0x00007100
%define HR_MMAP             0x00007500
%define HR_MMAP_MAX         2048
%define HR_HANDOFF          0x00007F00      ; u64 magic, u32 gen, u32 ver, u64 tsc

%define HR_MAGIC            0x314B5248      ; "HRK1"
%define HR_HANDOFF_MAGIC    0x444C5248484C5341 ; "ASLHHRLD" little-endian bytes "ASLHHRLD"
%define HR_BLOCK            4096
%define HR_MAX_IMAGE        (4 * 1024 * 1024)
%define HR_KERNEL_MIN       0x00100000
%define HR_MAX_RETRIES      8

section .text

; ----------------------------------------------------------------------------
; void hr_save_boot_info(void)
; Copies the Multiboot fields a later /reload needs (mem, mmap, cmdline) into
; .bss, so the loader-provided MBI may be overwritten afterwards. Also detects
; a hot-reload handoff (EBX == 0x7000 with our boot loader name + magic).
; Must run before anything allocates memory.
; ----------------------------------------------------------------------------
hr_save_boot_info:
    push    rbx
    push    r12
    cmp     dword [rel g_mb_magic], MB_BOOTLOADER_MAGIC
    jne     .ret
    mov     ebx, [rel g_mb_info]
    test    ebx, ebx
    jz      .ret

    mov     eax, [rbx + MBI_FLAGS]
    mov     [rel hr_flags], eax
    mov     eax, [rbx + MBI_MEM_LOWER]
    mov     [rel hr_mem_lower], eax
    mov     eax, [rbx + MBI_MEM_UPPER]
    mov     [rel hr_mem_upper], eax

    ; cmdline (flags bit 2)
    mov     byte [rel hr_cmdline], 0
    test    dword [rel hr_flags], 0x04
    jz      .no_cmd
    mov     esi, [rbx + MBI_CMDLINE]
    test    esi, esi
    jz      .no_cmd
    lea     rdi, [rel hr_cmdline]
    mov     ecx, CMDLINE_BUF_SIZE - 1
.cmd_lp:
    mov     al, [rsi]
    mov     [rdi], al
    test    al, al
    jz      .no_cmd
    inc     rsi
    inc     rdi
    dec     ecx
    jnz     .cmd_lp
    mov     byte [rdi], 0
.no_cmd:

    ; mmap (flags bit 6): copy whole entries that fit in HR_MMAP_MAX
    mov     dword [rel hr_mmap_len], 0
    test    dword [rel hr_flags], 0x40
    jz      .no_mmap
    mov     esi, [rbx + MBI_MMAP_ADDR]
    mov     ecx, [rbx + MBI_MMAP_LENGTH]
    xor     r8d, r8d                    ; bytes accepted
.mm_lp:
    cmp     r8d, ecx
    jae     .mm_copy
    mov     eax, [rsi + r8]             ; entry size (excl. 4-byte size field)
    lea     eax, [rax + 4]
    lea     edx, [r8 + rax]
    cmp     edx, ecx
    ja      .mm_copy
    cmp     edx, HR_MMAP_MAX
    ja      .mm_copy
    mov     r8d, edx
    jmp     .mm_lp
.mm_copy:
    mov     [rel hr_mmap_len], r8d
    lea     rdi, [rel hr_mmap]
    mov     ecx, r8d
    rep     movsb
.no_mmap:

    ; Hot-reload handoff?
    cmp     ebx, HR_MBI_BASE
    jne     .ret
    test    dword [rel hr_flags], 0x200
    jz      .ret
    cmp     dword [rbx + 64], HR_NAME
    jne     .ret
    mov     rax, HR_HANDOFF_MAGIC
    cmp     [abs HR_HANDOFF], rax
    jne     .ret
    mov     dword [rel g_hr_reloaded], 1
    mov     eax, [abs HR_HANDOFF + 8]
    mov     [rel g_hr_gen], eax
    mov     rax, [abs HR_HANDOFF + 16]
    mov     [rel g_hr_tsc], rax
    mov     qword [abs HR_HANDOFF], 0   ; consume: a stale block never re-triggers
.ret:
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void hr_print_status(void) — after the banner: build id + reload info
; ----------------------------------------------------------------------------
hr_print_status:
    push    rbx
%ifdef BUILD_ID
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_build]
    call    write_cstr
    mov     dil, VGA_ATTR_WHITE
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel str_build_id]
    call    write_cstr
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
%endif
    cmp     dword [rel g_hr_reloaded], 0
    je      .ret
    mov     dil, VGA_ATTR_GREEN
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_st_a]
    call    write_cstr
    mov     edi, 1
    mov     esi, [rel g_hr_gen]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_st_b]
    call    write_cstr
    ; ms = (now_tsc - handoff_tsc) * 1000 / tsc_hz
    lfence
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, [rel g_hr_tsc]
    mov     rcx, 1000
    mul     rcx
    mov     rcx, [rel g_tsc_hz]
    test    rcx, rcx
    jz      .ms0
    div     rcx
    jmp     .ms_ok
.ms0:
    xor     eax, eax
.ms_ok:
    mov     edi, 1
    mov     rsi, rax
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_st_c]
    call    write_cstr
    mov     rdi, [rel g_mod_start]
    call    write_hex64_raw
    mov     edi, 1
    lea     rsi, [rel msg_st_d]
    call    write_cstr
.ret:
    mov     dil, VGA_ATTR_GREY
    call    vga_set_color
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void hr_reload(void) — /reload. Returns only if the transfer is rejected;
; on success it never returns (hands off to the new kernel).
; ----------------------------------------------------------------------------
hr_reload:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8

    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel msg_ready]
    call    write_cstr
    mov     edi, 1
    mov     esi, HR_MAX_IMAGE
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_ready2]
    call    write_cstr
    call    hr_drain_tx

    ; --- 1. Find header magic (30 s for the host to start; Ctrl-C aborts) ---
    call    timer_ns
    mov     r15, 30000000000
    add     r15, rax                    ; absolute deadline
    xor     ebx, ebx                    ; 4-byte shift register
.scan:
    mov     rdi, r15
    call    hr_getc_until
    test    eax, eax
    js      .err_timeout_hdr
    cmp     al, 3                       ; Ctrl-C
    je      .err_abort
    shr     ebx, 8
    shl     eax, 24
    or      ebx, eax
    cmp     ebx, HR_MAGIC
    jne     .scan
    mov     [rel hr_hdr], ebx
    lea     rdi, [rel hr_hdr + 4]
    mov     esi, 28
    call    hr_recv_exact
    test    eax, eax
    jnz     .err_timeout_hdr

    ; --- 2. Validate header ---
    lea     rdi, [rel hr_hdr]
    mov     esi, 28
    call    hr_crc32
    cmp     eax, [rel hr_hdr + 28]
    jne     .err_hdr_crc
    cmp     dword [rel hr_hdr + 4], 1
    jne     .err_version
    mov     r12d, [rel hr_hdr + 8]      ; load
    mov     r13d, [rel hr_hdr + 12]     ; entry
    mov     r14d, [rel hr_hdr + 16]     ; len
    mov     ebp,  [rel hr_hdr + 20]     ; core_end
    test    r14d, r14d
    jz      .err_len
    cmp     r14d, HR_MAX_IMAGE
    ja      .err_len
    cmp     r12d, HR_KERNEL_MIN
    jb      .err_layout
    lea     rax, [r12 + r14]            ; load + len
    cmp     rbp, rax
    jb      .err_layout
    cmp     r13, r12
    jb      .err_layout
    cmp     r13, rax
    jae     .err_layout
    mov     rax, [rel g_mod_start]
    cmp     rbp, rax
    ja      .err_overlap
    ; staging = align_up(heap_cur, 4 KiB), must hold align_up(len, 4 KiB)
    mov     rax, [rel g_heap_cur]
    add     rax, 4095
    and     rax, -4096
    cmp     rax, rbp
    jb      .err_nomem
    mov     [rel hr_stage], rax
    lea     rcx, [r14 + 4095]
    and     rcx, -4096
    add     rcx, rax
    cmp     rcx, [rel g_heap_end]
    ja      .err_nomem

    mov     edi, 1
    lea     rsi, [rel msg_ack]
    call    write_cstr
    mov     edi, 1
    mov     rsi, r14
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_ack_load]
    call    write_cstr
    mov     rdi, r12
    call    write_hex64_raw
    mov     edi, 1
    lea     rsi, [rel msg_ack_end]
    call    write_cstr
    mov     rdi, rbp
    call    write_hex64_raw
    mov     edi, 1
    lea     rsi, [rel msg_ack_mod]
    call    write_cstr
    mov     rdi, [rel g_mod_start]
    call    write_hex64_raw
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
    call    hr_drain_tx

    ; --- 3. Blocks ---
    mov     dword [rel hr_seq], 0
    mov     dword [rel hr_retries], 0
.blk:
    mov     eax, [rel hr_seq]
    shl     eax, 12                     ; offset = seq * 4096
    cmp     eax, r14d
    jae     .all_blocks
    mov     ecx, r14d
    sub     ecx, eax
    cmp     ecx, HR_BLOCK
    jbe     .blen_ok
    mov     ecx, HR_BLOCK
.blen_ok:
    mov     [rel hr_blen], ecx
    mov     byte [rel hr_rx_err], 0

    lea     rdi, [rel hr_bhdr]          ; u32 seq, u32 len
    mov     esi, 8
    call    hr_recv_exact
    test    eax, eax
    jnz     .blk_bad
    mov     eax, [rel hr_bhdr]
    cmp     eax, [rel hr_seq]
    jne     .blk_bad
    mov     eax, [rel hr_bhdr + 4]
    cmp     eax, [rel hr_blen]
    jne     .blk_bad
    mov     edi, [rel hr_seq]
    shl     rdi, 12
    add     rdi, [rel hr_stage]
    mov     esi, [rel hr_blen]
    call    hr_recv_exact
    test    eax, eax
    jnz     .blk_bad
    lea     rdi, [rel hr_bcrc]
    mov     esi, 4
    call    hr_recv_exact
    test    eax, eax
    jnz     .blk_bad
    cmp     byte [rel hr_rx_err], 0
    jne     .blk_bad
    mov     edi, [rel hr_seq]
    shl     rdi, 12
    add     rdi, [rel hr_stage]
    mov     esi, [rel hr_blen]
    call    hr_crc32
    cmp     eax, [rel hr_bcrc]
    jne     .blk_bad

    mov     edi, 1
    lea     rsi, [rel msg_ok]
    call    write_cstr
    mov     edi, 1
    mov     esi, [rel hr_seq]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
    call    hr_drain_tx
    inc     dword [rel hr_seq]
    mov     dword [rel hr_retries], 0
    jmp     .blk

.blk_bad:
    call    hr_drain_rx                 ; wait for the line to go quiet
    inc     dword [rel hr_retries]
    cmp     dword [rel hr_retries], HR_MAX_RETRIES
    ja      .err_retries
    mov     edi, 1
    lea     rsi, [rel msg_nakb]
    call    write_cstr
    mov     edi, 1
    mov     esi, [rel hr_seq]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
    call    hr_drain_tx
    jmp     .blk

.all_blocks:
    ; --- 4. Whole-image CRC + Multiboot header sanity ---
    mov     rdi, [rel hr_stage]
    mov     rsi, r14
    call    hr_crc32
    mov     ebx, eax
    cmp     eax, [rel hr_hdr + 24]
    jne     .err_img_crc
    mov     rdi, [rel hr_stage]
    mov     rsi, r14
    call    hr_find_mb_header
    test    eax, eax
    jz      .err_no_mb

    mov     edi, 1
    lea     rsi, [rel msg_done]
    call    write_cstr
    mov     edi, ebx
    call    write_hex64_raw
    mov     edi, 1
    lea     rsi, [rel msg_done2]
    call    write_cstr
    call    hr_drain_tx

    ; --- 5. Handoff (never returns) ---
    mov     rdi, r12                    ; load
    mov     rsi, r13                    ; entry
    mov     rdx, r14                    ; len
    mov     rcx, rbp                    ; core_end
    jmp     hr_handoff

    ; --- Rejections: print reason, return to the REPL with nothing changed ---
.err_timeout_hdr:
    lea     rsi, [rel msg_e_timeout]
    jmp     .reject
.err_abort:
    lea     rsi, [rel msg_e_abort]
    jmp     .reject
.err_hdr_crc:
    lea     rsi, [rel msg_e_hcrc]
    jmp     .reject
.err_version:
    lea     rsi, [rel msg_e_ver]
    jmp     .reject
.err_len:
    lea     rsi, [rel msg_e_len]
    jmp     .reject
.err_layout:
    lea     rsi, [rel msg_e_layout]
    jmp     .reject
.err_overlap:
    lea     rsi, [rel msg_e_overlap]
    jmp     .reject
.err_nomem:
    lea     rsi, [rel msg_e_nomem]
    jmp     .reject
.err_retries:
    lea     rsi, [rel msg_e_retries]
    jmp     .reject
.err_img_crc:
    lea     rsi, [rel msg_e_icrc]
    jmp     .reject
.err_no_mb:
    lea     rsi, [rel msg_e_nomb]
.reject:
    mov     [rsp], rsi
    call    hr_drain_rx
    mov     dil, VGA_ATTR_RED
    call    vga_set_color
    mov     edi, 1
    mov     rsi, [rsp]
    call    write_cstr
    mov     dil, VGA_ATTR_GREY
    call    vga_set_color
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; hr_handoff(load rdi, entry rsi, len rdx, core_end rcx) — never returns
; ----------------------------------------------------------------------------
hr_handoff:
    cli
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx

    ; Synthetic Multiboot 1 info at 0x7000 (zero the page first)
    mov     edi, HR_MBI_BASE
    xor     eax, eax
    mov     ecx, 4096 / 8
    rep     stosq

    mov     eax, 0x04 | 0x08 | 0x200    ; cmdline | mods | boot_loader_name
    mov     ecx, [rel hr_flags]
    and     ecx, 0x01                   ; keep mem_lower/upper if we had them
    or      eax, ecx
    cmp     dword [rel hr_mmap_len], 0
    je      .no_mm
    or      eax, 0x40
.no_mm:
    mov     [abs HR_MBI_BASE + MBI_FLAGS], eax
    mov     eax, [rel hr_mem_lower]
    mov     [abs HR_MBI_BASE + MBI_MEM_LOWER], eax
    mov     eax, [rel hr_mem_upper]
    mov     [abs HR_MBI_BASE + MBI_MEM_UPPER], eax
    mov     dword [abs HR_MBI_BASE + MBI_CMDLINE], HR_CMDLINE
    mov     dword [abs HR_MBI_BASE + MBI_MODS_COUNT], 1
    mov     dword [abs HR_MBI_BASE + MBI_MODS_ADDR], HR_MOD
    mov     eax, [rel hr_mmap_len]
    mov     [abs HR_MBI_BASE + MBI_MMAP_LENGTH], eax
    mov     dword [abs HR_MBI_BASE + MBI_MMAP_ADDR], HR_MMAP
    mov     dword [abs HR_MBI_BASE + 64], HR_NAME

    mov     rax, [rel g_mod_start]
    mov     [abs HR_MOD + MB_MOD_START], eax
    mov     rax, [rel g_mod_end]
    mov     [abs HR_MOD + MB_MOD_END], eax
    mov     dword [abs HR_MOD + MB_MOD_STRING], HR_MODSTR

    lea     rsi, [rel str_hr_name]
    mov     edi, HR_NAME
    mov     ecx, str_hr_name_len
    rep     movsb
    lea     rsi, [rel str_hr_modstr]
    mov     edi, HR_MODSTR
    mov     ecx, str_hr_modstr_len
    rep     movsb
    lea     rsi, [rel hr_cmdline]
    mov     edi, HR_CMDLINE
    mov     ecx, CMDLINE_BUF_SIZE
    rep     movsb
    lea     rsi, [rel hr_mmap]
    mov     edi, HR_MMAP
    mov     ecx, [rel hr_mmap_len]
    rep     movsb

    ; Handoff block: magic, generation, version, TSC at handoff
    mov     rax, HR_HANDOFF_MAGIC
    mov     [abs HR_HANDOFF], rax
    mov     eax, [rel g_hr_gen]
    inc     eax
    mov     [abs HR_HANDOFF + 8], eax
    mov     dword [abs HR_HANDOFF + 12], 1

    ; Trampoline page at 0x6000: code, params, GDT, GDTR, null IDTR
    mov     edi, HR_TRAMP_BASE
    xor     eax, eax
    mov     ecx, 4096 / 8
    rep     stosq
    lea     rsi, [rel hr_tramp_start]
    mov     edi, HR_TRAMP_BASE
    mov     ecx, hr_tramp_end - hr_tramp_start
    rep     movsb
    lea     rsi, [rel hr_gdt_tmpl]
    mov     edi, HR_GDT
    mov     ecx, 5 * 8
    rep     movsb
    mov     word  [abs HR_GDTR], 5 * 8 - 1
    mov     qword [abs HR_GDTR + 2], HR_GDT
    mov     rax, [rel hr_stage]
    mov     [abs HR_P_SRC], eax
    mov     [abs HR_P_DST], r12d
    mov     [abs HR_P_LEN], r14d
    mov     rax, r15
    sub     rax, r12
    sub     rax, r14                    ; zero-fill [load+len, core_end)
    mov     [abs HR_P_ZLEN], eax
    mov     [abs HR_P_ENTRY], r13d
    mov     dword [abs HR_P_MBI], HR_MBI_BASE

    ; Stop the APs: park them (tp_stop -> cli/hlt), then INIT them so they sit
    ; in wait-for-SIPI exactly like after power-on; the new kernel re-SIPIs.
    call    tp_shutdown
    mov     edi, 2000
    call    pit_delay_us
    mov     rbx, [rel g_smp_apic_base]
    test    rbx, rbx
    jz      .no_apic
    mov     dword [rbx + APIC_REG_ESR], 0
    mov     dword [rbx + APIC_REG_ICR_HI], 0
    mov     dword [rbx + APIC_REG_ICR_LO], 0x000C4500 ; all-excl-self, INIT, assert
    call    hr_wait_icr
    mov     edi, 1000
    call    pit_delay_us
    mov     dword [rbx + APIC_REG_ICR_HI], 0
    mov     dword [rbx + APIC_REG_ICR_LO], 0x000C8500 ; all-excl-self, INIT, level deassert
    call    hr_wait_icr
    mov     edi, 10000
    call    pit_delay_us
.no_apic:
    call    hr_drain_tx

    lfence
    rdtsc
    mov     [abs HR_HANDOFF + 16], eax
    mov     [abs HR_HANDOFF + 20], edx
    mfence
    mov     eax, HR_TRAMP_BASE
    jmp     rax

hr_wait_icr:                            ; rbx = Local APIC base
    mov     ecx, 1000000
.lp:
    mov     eax, [rbx + APIC_REG_ICR_LO]
    test    eax, (1 << 12)
    jz      .ok
    pause
    dec     ecx
    jnz     .lp
.ok:
    ret

; ----------------------------------------------------------------------------
; int hr_getc_until(deadline_ns rdi) -> eax = byte, or -1 on timeout.
; Records UART overrun/framing/parity errors in hr_rx_err.
; Preserves rbx, rbp, r12-r15, rsi, rdi.
; ----------------------------------------------------------------------------
hr_getc_until:
    push    rdi
    push    rsi
    mov     rsi, rdi
.lp:
    mov     dx, COM1_LSR
    in      al, dx
    test    al, 0x0E                    ; OE | PE | FE
    jz      .no_err
    mov     byte [rel hr_rx_err], 1
.no_err:
    test    al, 0x01
    jnz     .got
    call    timer_ns
    cmp     rax, rsi
    jb      .lp
    mov     eax, -1
    pop     rsi
    pop     rdi
    ret
.got:
    mov     dx, COM1_PORT
    xor     eax, eax
    in      al, dx
    pop     rsi
    pop     rdi
    ret

; int hr_recv_exact(buf rdi, n esi) -> 0 ok, -1 timeout (2 s max gap per byte)
hr_recv_exact:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13d, esi
    xor     ebx, ebx
.lp:
    cmp     ebx, r13d
    jae     .ok
    call    timer_ns
    lea     rdi, [rax + 2000000000]
    call    hr_getc_until
    test    eax, eax
    js      .to
    mov     [r12 + rbx], al
    inc     ebx
    jmp     .lp
.ok:
    xor     eax, eax
    jmp     .ret
.to:
    mov     eax, -1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; void hr_drain_rx(void) — discard input until the line is idle for 100 ms
hr_drain_rx:
.lp:
    call    timer_ns
    lea     rdi, [rax + 100000000]
    call    hr_getc_until
    test    eax, eax
    jns     .lp
    ret

; void hr_drain_tx(void) — wait until the UART has shifted out every byte
hr_drain_tx:
    mov     dx, COM1_LSR
.lp:
    in      al, dx
    test    al, 0x40                    ; TEMT
    jz      .lp
    ret

; uint32 hr_crc32(buf rdi, len rsi) — zlib CRC32
hr_crc32:
    mov     eax, 0xFFFFFFFF
.lp:
    test    rsi, rsi
    jz      .done
    movzx   ecx, byte [rdi]
    xor     eax, ecx
    mov     ecx, 8
.bit:
    shr     eax, 1
    jnc     .nx
    xor     eax, 0xEDB88320
.nx:
    dec     ecx
    jnz     .bit
    inc     rdi
    dec     rsi
    jmp     .lp
.done:
    not     eax
    ret

; int hr_find_mb_header(buf rdi, len rsi) -> 1 if a valid Multiboot 1 header
; (magic, flags, checksum, 4-byte aligned) is in the first 8 KiB.
hr_find_mb_header:
    mov     rcx, 8192 - 12
    lea     rdx, [rsi - 12]
    cmp     rdx, rcx
    jae     .lim_ok
    mov     rcx, rdx
.lim_ok:
    xor     edx, edx
.lp:
    cmp     rdx, rcx
    jg      .no
    cmp     dword [rdi + rdx], MB_HEADER_MAGIC
    jne     .nx
    mov     eax, [rdi + rdx]
    add     eax, [rdi + rdx + 4]
    add     eax, [rdi + rdx + 8]
    jz      .yes
.nx:
    add     rdx, 4
    jmp     .lp
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; ============================================================================
; Trampoline (copied to 0x6000 and run there; absolute addresses only)
; Leaves long mode, copies the new image over the old kernel and enters it
; through its 32-bit Multiboot entry, in the machine state Multiboot 1 defines.
; ============================================================================
section .rodata
align 16
hr_tramp_start:
bits 64
default abs
    cli
    lgdt    [abs HR_GDTR]
    lidt    [abs HR_NULL_IDTR]
    mov     esp, HR_STACK_TOP
    push    qword 0x18
    push    qword HR_TRAMP_BASE + (hr_tramp_pm32 - hr_tramp_start)
    retfq
bits 32
hr_tramp_pm32:
    mov     ax, 0x20
    mov     ds, ax
    mov     es, ax
    mov     ss, ax
    mov     fs, ax
    mov     gs, ax
    mov     eax, cr0
    and     eax, 0x7FFFFFFF             ; CR0.PG = 0 -> long mode off
    mov     cr0, eax
    mov     ecx, 0xC0000080
    rdmsr
    and     eax, ~(1 << 8)              ; EFER.LME = 0
    wrmsr
    mov     eax, cr4
    and     eax, ~((1 << 5) | (1 << 7)) ; PAE, PGE off
    mov     cr4, eax
    xor     eax, eax
    mov     cr3, eax
    cld
    mov     esi, [HR_P_SRC]
    mov     edi, [HR_P_DST]
    mov     ecx, [HR_P_LEN]
    rep     movsb
    mov     ecx, [HR_P_ZLEN]
    xor     eax, eax
    rep     stosb
    mov     ebx, [HR_P_MBI]
    mov     edx, [HR_P_ENTRY]
    mov     eax, MB_BOOTLOADER_MAGIC
    jmp     edx
hr_tramp_end:
bits 64
default rel

align 8
hr_gdt_tmpl:
    dq 0x0000000000000000               ; 0x00 null
    dq 0x00AF9A000000FFFF               ; 0x08 64-bit code
    dq 0x00CF92000000FFFF               ; 0x10 data
    dq 0x00CF9A000000FFFF               ; 0x18 32-bit code
    dq 0x00CF92000000FFFF               ; 0x20 32-bit data

str_hr_name:    db "asm-llm-os hot-reload", 0
str_hr_name_len equ $ - str_hr_name
str_hr_modstr:  db "model.asmbin", 0
str_hr_modstr_len equ $ - str_hr_modstr
%ifdef BUILD_ID
msg_build:      db "  Build : ", 0
str_build_id:   db BUILD_ID, 0
%endif
msg_nl:         db 10, 0
msg_st_a:       db "[reload] hot-reload #", 0
msg_st_b:       db ": handoff->ready ", 0
msg_st_c:       db " ms, model kept in RAM @ 0x", 0
msg_st_d:       db " (no USB/model reload)", 10, 0
msg_ready:      db "[reload] waiting for a kernel image on COM1 (scripts/send_kernel.py; Ctrl-C aborts)", 10
                db "HR:READY max=", 0
msg_ready2:     db 10, 0
msg_ack:        db "HR:ACK len=", 0
msg_ack_load:   db " load=0x", 0
msg_ack_end:    db " end=0x", 0
msg_ack_mod:    db " model=0x", 0
msg_ok:         db "HR:OK ", 0
msg_nakb:       db "HR:NAK ", 0
msg_done:       db "HR:DONE crc=", 0
msg_done2:      db 10, "[reload] image verified, stopping cores and jumping to the new kernel...", 10, 0
msg_e_timeout:  db "HR:NAK timeout (no image received; still running the old kernel)", 10, 0
msg_e_abort:    db "HR:NAK aborted", 10, 0
msg_e_hcrc:     db "HR:NAK header crc mismatch", 10, 0
msg_e_ver:      db "HR:NAK unsupported protocol version", 10, 0
msg_e_len:      db "HR:NAK bad image length", 10, 0
msg_e_layout:   db "HR:NAK bad load/entry/end layout", 10, 0
msg_e_overlap:  db "HR:NAK new kernel would overlap the model (too big for this boot; re-flash once)", 10, 0
msg_e_nomem:    db "HR:NAK no free RAM for the staging buffer", 10, 0
msg_e_retries:  db "HR:FAIL too many bad blocks; old kernel keeps running", 10, 0
msg_e_icrc:     db "HR:FAIL image crc mismatch; old kernel keeps running", 10, 0
msg_e_nomb:     db "HR:FAIL no Multiboot header in image; old kernel keeps running", 10, 0

section .bss
alignb 8
g_hr_tsc:       resq 1
hr_stage:       resq 1
g_hr_reloaded:  resd 1
g_hr_gen:       resd 1
hr_flags:       resd 1
hr_mem_lower:   resd 1
hr_mem_upper:   resd 1
hr_mmap_len:    resd 1
hr_seq:         resd 1
hr_retries:     resd 1
hr_blen:        resd 1
hr_bcrc:        resd 1
hr_bhdr:        resd 2
hr_hdr:         resd 8
hr_rx_err:      resb 1
alignb 8
hr_cmdline:     resb CMDLINE_BUF_SIZE
hr_mmap:        resb HR_MMAP_MAX
