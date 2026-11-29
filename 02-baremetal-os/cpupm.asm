; ============================================================================
; os/cpupm.asm — CPU clock measurement and turbo / HWP / EIST control
;
; The boot banner's "MHz" figure is the PIT-calibrated TSC frequency
; (g_tsc_mhz). On Intel CPUs with an invariant TSC (Haswell and later,
; including the i5-8500) that is the *base* crystal-derived rate, not the
; core's running frequency. Turbo, EIST and HWP change the core clock
; independently of the TSC; tok/s timing is still correct because it uses
; the TSC, but the number on the banner cannot tell us whether turbo is on.
;
; This module:
;   - Probes CPUID + MSRs with #GP-safe helpers (see boot.asm). Under a
;     hypervisor (CPUID.1:ECX.31) MSRs may still be tried; a #GP is reported
;     as "unavailable" rather than panicking.
;   - Measures effective MHz via IA32_APERF / IA32_MPERF over a window:
;         eff_hz = tsc_hz * delta_APERF / delta_MPERF
;   - Optionally enables EIST, clears the turbo-disable bit (IA32_MISC_ENABLE
;     bit 38), and programmes HWP (or IA32_PERF_CTL) with a performance bias.
;     Enable/disable is a runtime command so a /bench with turbo off can be
;     compared against one with turbo on, without rebuilding.
; ============================================================================

bits 64
default rel

%include "os_constants.inc"

%define MSR_MPERF               0x000000E7
%define MSR_APERF               0x000000E8
%define MSR_PLATFORM_INFO       0x000000CE
%define MSR_PERF_STATUS         0x00000198
%define MSR_PERF_CTL            0x00000199
%define MSR_MISC_ENABLE         0x000001A0
%define MSR_TURBO_RATIO_LIMIT   0x000001AD
%define MSR_PM_ENABLE           0x00000770
%define MSR_HWP_CAPABILITIES    0x00000771
%define MSR_HWP_REQUEST_PKG     0x00000772
%define MSR_HWP_REQUEST         0x00000774

%define MISC_EIST               (1 << 16)
%define MISC_TURBO_DIS          (1 << 38)

; g_pm_flags bits
%define PM_HYPERVISOR           (1 << 0)
%define PM_INVARIANT_TSC        (1 << 1)
%define PM_APERF_CPUID          (1 << 2)
%define PM_APERF_OK             (1 << 3)
%define PM_TURBO_CPUID          (1 << 4)
%define PM_TURBO_DISABLED       (1 << 5)
%define PM_EIST_ON              (1 << 6)
%define PM_MISC_OK              (1 << 7)
%define PM_HWP_CPUID            (1 << 8)
%define PM_HWP_ON               (1 << 9)
%define PM_HWP_PKG              (1 << 10)
%define PM_PERF_OK              (1 << 11)
%define PM_ENABLED_BY_US        (1 << 12)

extern msr_rd_safe
extern msr_wr_safe
extern g_tsc_hz
extern g_tsc_mhz
extern timer_ns
extern write_cstr
extern write_u64
extern pit_delay_us
extern tp_on_all_cores

global cpu_pm_init
global cpu_pm_init_core
global cpu_pm_probe
global cpu_pm_enable
global cpu_pm_disable
global cpu_pm_measure_mhz
global cpu_pm_mark
global cpu_pm_effective_mhz
global cpu_pm_print_clock
global cpu_pm_print_banner_tail
global cpu_pm_busy_spin
global g_pm_flags
global g_pm_base_mhz
global g_pm_max_mhz

section .text

; ----------------------------------------------------------------------------
; void cpu_pm_init(void)  — BSP: probe features, do not change policy.
; ----------------------------------------------------------------------------
cpu_pm_init:
    push    rbx
    call    cpu_pm_probe
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void cpu_pm_init_core(void)  — per-core hook (BSP and each AP).
; Applies the last /turbo policy if the BSP has already requested it, so a
; late-online AP does not stay at the BIOS P-state after `/turbo on`.
; ----------------------------------------------------------------------------
cpu_pm_init_core:
    cmp     dword [rel g_pm_want], 1
    je      cpu_pm_apply_on
    cmp     dword [rel g_pm_want], -1
    je      cpu_pm_apply_off
    ret

; ----------------------------------------------------------------------------
; void cpu_pm_probe(void)
; Fills g_pm_flags and the cached CPUID / MSR snapshots. Safe on QEMU.
; ----------------------------------------------------------------------------
cpu_pm_probe:
    push    rbx
    push    r12
    xor     r12d, r12d                  ; flags accumulator

    ; CPUID.1:ECX.31 = hypervisor
    mov     eax, 1
    xor     ecx, ecx
    cpuid
    test    ecx, (1 << 31)
    jz      .no_hv
    or      r12d, PM_HYPERVISOR
.no_hv:

    ; CPUID.80000007:EDX.8 = invariant TSC (leaf may be missing)
    mov     eax, 0x80000000
    cpuid
    cmp     eax, 0x80000007
    jb      .no_inv
    mov     eax, 0x80000007
    cpuid
    test    edx, (1 << 8)
    jz      .no_inv
    or      r12d, PM_INVARIANT_TSC
.no_inv:

    ; CPUID.0x16: base / max / bus MHz (Skylake+, often zero in QEMU)
    xor     eax, eax
    cpuid
    cmp     eax, 0x16
    jb      .no_16
    mov     eax, 0x16
    xor     ecx, ecx
    cpuid
    movzx   edx, ax
    mov     [rel g_pm_base_mhz], edx
    movzx   edx, bx
    mov     [rel g_pm_max_mhz], edx
    movzx   edx, cx
    mov     [rel g_pm_bus_mhz], edx
.no_16:

    ; CPUID.6: turbo, HWP, APERF/MPERF
    xor     eax, eax
    cpuid
    cmp     eax, 6
    jb      .no_6
    mov     eax, 6
    xor     ecx, ecx
    cpuid
    test    eax, (1 << 1)
    jz      .no_turbo_cpuid
    or      r12d, PM_TURBO_CPUID
.no_turbo_cpuid:
    test    eax, (1 << 7)
    jz      .no_hwp_cpuid
    or      r12d, PM_HWP_CPUID
.no_hwp_cpuid:
    test    eax, (1 << 11)
    jz      .no_hwp_pkg
    or      r12d, PM_HWP_PKG
.no_hwp_pkg:
    test    ecx, (1 << 0)
    jz      .no_6
    or      r12d, PM_APERF_CPUID
.no_6:

    ; IA32_MISC_ENABLE
    mov     ecx, MSR_MISC_ENABLE
    call    msr_rd_safe
    jc      .no_misc
    mov     [rel g_pm_misc], rax
    or      r12d, PM_MISC_OK
    test    rax, MISC_EIST
    jz      .no_eist
    or      r12d, PM_EIST_ON
.no_eist:
    mov     rcx, MISC_TURBO_DIS
    test    rax, rcx
    jz      .no_tdis
    or      r12d, PM_TURBO_DISABLED
.no_tdis:
.no_misc:

    ; IA32_PERF_STATUS / PERF_CTL
    mov     ecx, MSR_PERF_STATUS
    call    msr_rd_safe
    jc      .no_perf
    mov     [rel g_pm_perf_status], rax
    or      r12d, PM_PERF_OK
    mov     ecx, MSR_PERF_CTL
    call    msr_rd_safe
    jc      .no_perf
    mov     [rel g_pm_perf_ctl], rax
.no_perf:

    mov     ecx, MSR_PLATFORM_INFO
    call    msr_rd_safe
    jc      .no_plat
    mov     [rel g_pm_platinfo], rax
.no_plat:

    mov     ecx, MSR_TURBO_RATIO_LIMIT
    call    msr_rd_safe
    jc      .no_tr
    mov     [rel g_pm_turbo_ratios], rax
.no_tr:

    ; HWP MSRs, only if CPUID advertised them
    test    r12d, PM_HWP_CPUID
    jz      .no_hwp
    mov     ecx, MSR_PM_ENABLE
    call    msr_rd_safe
    jc      .no_hwp
    mov     [rel g_pm_pm_enable], rax
    test    rax, 1
    jz      .hwp_caps
    or      r12d, PM_HWP_ON
.hwp_caps:
    mov     ecx, MSR_HWP_CAPABILITIES
    call    msr_rd_safe
    jc      .no_hwp
    mov     [rel g_pm_hwp_caps], rax
    mov     ecx, MSR_HWP_REQUEST
    call    msr_rd_safe
    jc      .no_hwp
    mov     [rel g_pm_hwp_req], rax
.no_hwp:

    ; APERF/MPERF usability: a short read pair (even if CPUID didn't advertise)
    test    r12d, PM_APERF_CPUID
    jnz     .try_aperf
    ; still try; some hypervisors forget the CPUID bit
.try_aperf:
    mov     ecx, MSR_MPERF
    call    msr_rd_safe
    jc      .no_aperf
    mov     ecx, MSR_APERF
    call    msr_rd_safe
    jc      .no_aperf
    or      r12d, PM_APERF_OK
.no_aperf:

    mov     [rel g_pm_flags], r12d
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Apply "max performance" policy on *this* core (EIST + clear turbo-disable
; + HWP request, or PERF_CTL if HWP is absent).
; ----------------------------------------------------------------------------
cpu_pm_apply_on:
    push    rbx

    ; EIST on, turbo-disable off
    mov     ecx, MSR_MISC_ENABLE
    call    msr_rd_safe
    jc      .try_hwp
    or      rax, MISC_EIST
    mov     rcx, MISC_TURBO_DIS
    not     rcx
    and     rax, rcx
    mov     rdi, rax
    mov     ecx, MSR_MISC_ENABLE
    call    msr_wr_safe

.try_hwp:
    test    dword [rel g_pm_flags], PM_HWP_CPUID
    jz      .try_perfctl

    ; Enable HWP if it is not already on (PM_ENABLE is often write-once)
    mov     ecx, MSR_PM_ENABLE
    call    msr_rd_safe
    jc      .try_perfctl
    test    rax, 1
    jnz     .hwp_req
    mov     edi, 1
    mov     ecx, MSR_PM_ENABLE
    call    msr_wr_safe

.hwp_req:
    mov     ecx, MSR_HWP_CAPABILITIES
    call    msr_rd_safe
    jc      .pop
    ; rax: [7:0]=highest [15:8]=guaranteed [23:16]=most_eff [31:24]=lowest
    movzx   ecx, al                     ; highest
    movzx   edx, ah                     ; guaranteed (unused here)
    ; request: min=highest, max=highest, desired=highest, EPP=0 (perf)
    mov     eax, ecx
    mov     edx, ecx
    shl     edx, 8
    or      eax, edx                    ; max
    mov     edx, ecx
    shl     edx, 16
    or      eax, edx                    ; desired
    ; EPP bits 31:24 stay 0
    mov     rdi, rax
    mov     ecx, MSR_HWP_REQUEST
    call    msr_wr_safe
    ; Package-level too, if advertised (one write covers the socket)
    test    dword [rel g_pm_flags], PM_HWP_PKG
    jz      .pop
    mov     ecx, MSR_HWP_REQUEST_PKG
    call    msr_wr_safe
    jmp     .pop

.try_perfctl:
    ; Target ratio: 1-core turbo from 0x1AD if we have it, else CPUID max/100,
    ; else PLATFORM_INFO max non-turbo (at least we enable EIST).
    mov     ecx, MSR_TURBO_RATIO_LIMIT
    call    msr_rd_safe
    jnc     .have_ratio
    mov     eax, [rel g_pm_max_mhz]
    test    eax, eax
    jz      .from_plat
    xor     edx, edx
    mov     ecx, 100
    div     ecx
    jmp     .have_ratio_eax
.from_plat:
    mov     ecx, MSR_PLATFORM_INFO
    call    msr_rd_safe
    jc      .pop
    shr     rax, 8
    and     eax, 0xFF
.have_ratio_eax:
    ; rax = ratio in low 8
    and     eax, 0xFF
    jmp     .write_ctl
.have_ratio:
    and     eax, 0xFF                   ; 1-core turbo ratio
.write_ctl:
    shl     eax, 8                      ; IA32_PERF_CTL[15:8]
    mov     rdi, rax
    mov     ecx, MSR_PERF_CTL
    call    msr_wr_safe

.pop:
    pop     rbx
    ret

; Apply "base / no turbo" policy on this core.
cpu_pm_apply_off:
    push    rbx

    test    dword [rel g_pm_flags], PM_HWP_CPUID
    jz      .off_perfctl

    mov     ecx, MSR_HWP_CAPABILITIES
    call    msr_rd_safe
    jc      .off_misc
    ; min=lowest, max=guaranteed, desired=guaranteed, EPP=0x80 (balanced)
    ; rax: [7:0]=highest [15:8]=guaranteed [23:16]=most_eff [31:24]=lowest
    mov     edx, eax
    shr     edx, 8
    and     edx, 0xFF                   ; guaranteed
    mov     ecx, eax
    shr     ecx, 24
    and     ecx, 0xFF                   ; lowest (min)
    mov     eax, ecx                    ; min
    mov     ecx, edx
    shl     ecx, 8
    or      eax, ecx                    ; max
    shl     edx, 16
    or      eax, edx                    ; desired
    or      eax, 0x80000000             ; EPP = 0x80
    mov     rdi, rax
    mov     ecx, MSR_HWP_REQUEST
    call    msr_wr_safe
    test    dword [rel g_pm_flags], PM_HWP_PKG
    jz      .off_misc
    mov     ecx, MSR_HWP_REQUEST_PKG
    call    msr_wr_safe
    jmp     .off_misc

.off_perfctl:
    mov     ecx, MSR_PLATFORM_INFO
    call    msr_rd_safe
    jc      .off_misc
    shr     rax, 8
    and     eax, 0xFF                   ; max non-turbo ratio
    shl     eax, 8
    mov     rdi, rax
    mov     ecx, MSR_PERF_CTL
    call    msr_wr_safe

.off_misc:
    ; Set turbo-disable so IDA cannot engage even if PERF_CTL is ignored
    mov     ecx, MSR_MISC_ENABLE
    call    msr_rd_safe
    jc      .off_done
    mov     rcx, MISC_TURBO_DIS
    or      rax, rcx
    mov     rdi, rax
    mov     ecx, MSR_MISC_ENABLE
    call    msr_wr_safe
.off_done:
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void cpu_pm_enable(void) / void cpu_pm_disable(void)
; Broadcast the policy to every online core, then re-probe so /clock is fresh.
; ----------------------------------------------------------------------------
cpu_pm_enable:
    mov     dword [rel g_pm_want], 1
    lea     rdi, [rel cpu_pm_apply_on]
    call    tp_on_all_cores
    or      dword [rel g_pm_flags], PM_ENABLED_BY_US
    call    cpu_pm_probe
    ret

cpu_pm_disable:
    mov     dword [rel g_pm_want], -1
    lea     rdi, [rel cpu_pm_apply_off]
    call    tp_on_all_cores
    and     dword [rel g_pm_flags], ~PM_ENABLED_BY_US
    call    cpu_pm_probe
    ret

; ----------------------------------------------------------------------------
; uint64 cpu_pm_measure_mhz(uint32 busy in edi)
; 20 ms window. busy=0: just wait. busy=1: AVX FMA spin on this core.
; Returns 0 if APERF/MPERF is unavailable.
; ----------------------------------------------------------------------------
cpu_pm_measure_mhz:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12d, edi                   ; busy flag

    test    dword [rel g_pm_flags], PM_APERF_OK
    jz      .none

    lfence
    mov     ecx, MSR_MPERF
    call    msr_rd_safe
    jc      .none
    mov     r13, rax                    ; m0
    mov     ecx, MSR_APERF
    call    msr_rd_safe
    jc      .none
    mov     r14, rax                    ; a0

    test    r12d, r12d
    jnz     .busy
    mov     rdi, 20000                  ; 20 ms
    call    pit_delay_us
    jmp     .sample
.busy:
    ; Spin for ~20 ms of TSC (independent of core frequency)
    mov     rax, [rel g_tsc_hz]
    mov     rcx, 20
    mul     rcx
    mov     rcx, 1000
    xor     edx, edx
    div     rcx                         ; rax = tsc ticks in 20 ms
    mov     r12, rax
    lfence
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     rbx, rax
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vmovss  xmm2, [rel f_one]
    vbroadcastss ymm2, xmm2
    mov     ecx, 20000000              ; hard cap (TCG-safe)
.spin:
    vfmadd231ps ymm0, ymm2, ymm2
    vfmadd231ps ymm1, ymm2, ymm2
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, rbx
    cmp     rax, r12
    jae     .spin_done
    dec     ecx
    jnz     .spin
.spin_done:
    vzeroupper

.sample:
    lfence
    mov     ecx, MSR_MPERF
    call    msr_rd_safe
    jc      .none
    sub     rax, r13
    mov     r13, rax                    ; dM
    mov     ecx, MSR_APERF
    call    msr_rd_safe
    jc      .none
    sub     rax, r14                    ; dA
    test    r13, r13
    jz      .none
    ; eff_mhz = (tsc_hz * dA / dM + 500000) / 1e6
    mov     rcx, [rel g_tsc_hz]
    mul     rcx                         ; rdx:rax = dA * tsc_hz
    div     r13                         ; rax = eff_hz
    add     rax, 500000
    xor     edx, edx
    mov     rcx, 1000000
    div     rcx
    jmp     .out

.none:
    xor     eax, eax
.out:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void cpu_pm_mark(uint32 slot in edi)  — slot 0..3, snapshot TSC+APERF+MPERF
; ----------------------------------------------------------------------------
cpu_pm_mark:
    cmp     edi, 3
    ja      .ret
    push    rbx
    mov     ebx, edi
    lfence
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    lea     rcx, [rel g_mark_tsc]
    mov     [rcx + rbx*8], rax
    test    dword [rel g_pm_flags], PM_APERF_OK
    jz      .noap
    mov     ecx, MSR_MPERF
    call    msr_rd_safe
    jc      .noap
    lea     rcx, [rel g_mark_mperf]
    mov     [rcx + rbx*8], rax
    mov     ecx, MSR_APERF
    call    msr_rd_safe
    jc      .noap
    lea     rcx, [rel g_mark_aperf]
    mov     [rcx + rbx*8], rax
    pop     rbx
    ret
.noap:
    lea     rcx, [rel g_mark_mperf]
    mov     qword [rcx + rbx*8], 0
    lea     rcx, [rel g_mark_aperf]
    mov     qword [rcx + rbx*8], 0
    pop     rbx
.ret:
    ret

; ----------------------------------------------------------------------------
; uint64 cpu_pm_effective_mhz(uint32 slot0 in edi, uint32 slot1 in esi)
; ----------------------------------------------------------------------------
cpu_pm_effective_mhz:
    cmp     edi, 3
    ja      .none
    cmp     esi, 3
    ja      .none
    test    dword [rel g_pm_flags], PM_APERF_OK
    jz      .none
    lea     rcx, [rel g_mark_mperf]
    mov     rax, [rcx + rsi*8]
    sub     rax, [rcx + rdi*8]
    jbe     .none
    mov     r8, rax                     ; dM
    lea     rcx, [rel g_mark_aperf]
    mov     rax, [rcx + rsi*8]
    sub     rax, [rcx + rdi*8]
    jbe     .none
    mov     rcx, [rel g_tsc_hz]
    mul     rcx
    div     r8
    add     rax, 500000
    xor     edx, edx
    mov     rcx, 1000000
    div     rcx
    ret
.none:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; void cpu_pm_print_banner_tail(void)
; After "TSC NNN MHz", print ", turbo=on/off/n/a, hwp=on/off/n/a)" + newline.
; The caller has already printed the opening " (AVX2+FMA, TSC " and the number.
; ----------------------------------------------------------------------------
cpu_pm_print_banner_tail:
    mov     edi, 1
    lea     rsi, [rel msg_mhz_unit]
    call    write_cstr

    mov     edi, 1
    lea     rsi, [rel msg_turbo_eq]
    call    write_cstr
    mov     eax, [rel g_pm_flags]
    test    eax, PM_TURBO_CPUID | PM_MISC_OK
    jz      .t_na
    test    eax, PM_TURBO_DISABLED
    jnz     .t_off
    lea     rsi, [rel msg_on]
    jmp     .t_w
.t_off:
    lea     rsi, [rel msg_off]
    jmp     .t_w
.t_na:
    lea     rsi, [rel msg_na]
.t_w:
    mov     edi, 1
    call    write_cstr

    mov     edi, 1
    lea     rsi, [rel msg_hwp_eq]
    call    write_cstr
    mov     eax, [rel g_pm_flags]
    test    eax, PM_HWP_CPUID
    jz      .h_na
    test    eax, PM_HWP_ON
    jnz     .h_on
    lea     rsi, [rel msg_off]
    jmp     .h_w
.h_on:
    lea     rsi, [rel msg_on]
    jmp     .h_w
.h_na:
    lea     rsi, [rel msg_na]
.h_w:
    mov     edi, 1
    call    write_cstr
    mov     edi, 1
    lea     rsi, [rel msg_paren_nl]
    call    write_cstr
    ret

; ----------------------------------------------------------------------------
; void cpu_pm_print_clock(void)  — full /clock report
; ----------------------------------------------------------------------------
cpu_pm_print_clock:
    push    rbx
    push    r12
    call    cpu_pm_probe

    mov     edi, 1
    lea     rsi, [rel msg_clk_tsc]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [rel g_tsc_mhz]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_mhz_sp]
    call    write_cstr
    mov     eax, [rel g_pm_flags]
    test    eax, PM_INVARIANT_TSC
    jz      .noinv
    mov     edi, 1
    lea     rsi, [rel msg_invariant]
    call    write_cstr
.noinv:
    test    dword [rel g_pm_flags], PM_HYPERVISOR
    jz      .nohv
    mov     edi, 1
    lea     rsi, [rel msg_hypervisor]
    call    write_cstr
.nohv:
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr

    mov     eax, [rel g_pm_base_mhz]
    or      eax, [rel g_pm_max_mhz]
    jz      .no_cpuid16
    mov     edi, 1
    lea     rsi, [rel msg_clk_cpuid]
    call    write_cstr
    mov     edi, 1
    mov     esi, [rel g_pm_base_mhz]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_slash]
    call    write_cstr
    mov     edi, 1
    mov     esi, [rel g_pm_max_mhz]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_mhz_nl]
    call    write_cstr
.no_cpuid16:

    mov     edi, 1
    lea     rsi, [rel msg_clk_misc]
    call    write_cstr
    test    dword [rel g_pm_flags], PM_MISC_OK
    jnz     .misc_ok
    mov     edi, 1
    lea     rsi, [rel msg_unavail]
    call    write_cstr
    jmp     .misc_done
.misc_ok:
    mov     edi, 1
    lea     rsi, [rel msg_eist]
    call    write_cstr
    test    dword [rel g_pm_flags], PM_EIST_ON
    lea     rsi, [rel msg_on]
    jnz     .eist_w
    lea     rsi, [rel msg_off]
.eist_w:
    mov     edi, 1
    call    write_cstr
    mov     edi, 1
    lea     rsi, [rel msg_turbo2]
    call    write_cstr
    test    dword [rel g_pm_flags], PM_TURBO_DISABLED
    lea     rsi, [rel msg_off]
    jnz     .td_w
    lea     rsi, [rel msg_on]
.td_w:
    mov     edi, 1
    call    write_cstr
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
.misc_done:

    mov     edi, 1
    lea     rsi, [rel msg_clk_hwp]
    call    write_cstr
    test    dword [rel g_pm_flags], PM_HWP_CPUID
    jnz     .hwp_yes
    mov     edi, 1
    lea     rsi, [rel msg_unavail]
    call    write_cstr
    jmp     .hwp_done
.hwp_yes:
    test    dword [rel g_pm_flags], PM_HWP_ON
    lea     rsi, [rel msg_on]
    jnz     .hwp_w
    lea     rsi, [rel msg_off]
.hwp_w:
    mov     edi, 1
    call    write_cstr
    mov     edi, 1
    lea     rsi, [rel msg_hwp_caps]
    call    write_cstr
    mov     eax, [rel g_pm_hwp_caps]
    movzx   esi, al                     ; highest
    mov     edi, 1
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_slash]
    call    write_cstr
    mov     eax, [rel g_pm_hwp_caps]
    movzx   esi, ah                     ; guaranteed
    mov     edi, 1
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_hwp_low]
    call    write_cstr
    mov     eax, [rel g_pm_hwp_caps]
    shr     eax, 24
    movzx   esi, al
    mov     edi, 1
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_hwp_end]
    call    write_cstr
.hwp_done:

    test    dword [rel g_pm_flags], PM_PERF_OK
    jz      .no_ratio
    mov     edi, 1
    lea     rsi, [rel msg_clk_ratio]
    call    write_cstr
    mov     rax, [rel g_pm_perf_status]
    shr     rax, 8
    and     eax, 0xFF
    mov     edi, 1
    mov     esi, eax
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
.no_ratio:

    ; Idle + busy effective MHz
    test    dword [rel g_pm_flags], PM_APERF_OK
    jnz     .meas
    mov     edi, 1
    lea     rsi, [rel msg_clk_noaperf]
    call    write_cstr
    jmp     .done
.meas:
    xor     edi, edi
    call    cpu_pm_measure_mhz
    mov     ebx, eax
    mov     edi, 1
    call    cpu_pm_measure_mhz
    mov     r12d, eax

    mov     eax, ebx
    or      eax, r12d
    jnz     .show_eff
    mov     edi, 1
    lea     rsi, [rel msg_clk_noinc]
    call    write_cstr
    jmp     .done
.show_eff:
    mov     edi, 1
    lea     rsi, [rel msg_clk_idle]
    call    write_cstr
    mov     edi, 1
    mov     esi, ebx
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_mhz_sp]
    call    write_cstr
    mov     edi, 1
    lea     rsi, [rel msg_clk_busy]
    call    write_cstr
    mov     edi, 1
    mov     esi, r12d
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_mhz_nl]
    call    write_cstr

.done:
    pop     r12
    pop     rbx
    ret

; Dummy used only so the busy-spin symbols stay grouped
cpu_pm_busy_spin:
    ret

section .rodata
align 4
f_one:              dd 1.0

msg_mhz_unit:       db " MHz", 0
msg_turbo_eq:       db ", turbo=", 0
msg_hwp_eq:         db ", hwp=", 0
msg_on:             db "on", 0
msg_off:            db "off", 0
msg_na:             db "n/a", 0
msg_paren_nl:       db ")", 10, 0
msg_nl:             db 10, 0
msg_slash:          db "/", 0
msg_mhz_sp:         db " MHz", 0
msg_mhz_nl:         db " MHz", 10, 0
msg_invariant:      db " (invariant TSC)", 0
msg_hypervisor:     db " [hypervisor]", 0
msg_unavail:        db "n/a", 10, 0

msg_clk_tsc:        db "[clock] TSC      : ", 0
msg_clk_cpuid:      db "[clock] CPUID.16 : base ", 0
msg_clk_misc:       db "[clock] MISC     : ", 0
msg_eist:           db "EIST=", 0
msg_turbo2:         db " turbo=", 0
msg_clk_hwp:        db "[clock] HWP      : ", 0
msg_hwp_caps:       db "  (highest/guaranteed ", 0
msg_hwp_low:        db ", lowest ", 0
msg_hwp_end:        db ")", 10, 0
msg_clk_ratio:      db "[clock] P-state  : current ratio ", 0
msg_clk_idle:       db "[clock] effective: idle ", 0
msg_clk_busy:       db " busy ", 0
msg_clk_noaperf:    db "[clock] APERF/MPERF not available (cannot measure effective MHz)", 10, 0
msg_clk_noinc:      db "[clock] APERF/MPERF readable but did not increment (typical in QEMU)", 10, 0

section .bss
alignb 8
g_pm_flags:         resd 1
g_pm_want:          resd 1              ; 0 = BIOS, 1 = on, -1 = off
g_pm_base_mhz:      resd 1
g_pm_max_mhz:       resd 1
g_pm_bus_mhz:       resd 1
alignb 8
g_pm_misc:          resq 1
g_pm_perf_status:   resq 1
g_pm_perf_ctl:      resq 1
g_pm_platinfo:      resq 1
g_pm_turbo_ratios:  resq 1
g_pm_pm_enable:     resq 1
g_pm_hwp_caps:      resq 1
g_pm_hwp_req:       resq 1
g_mark_tsc:         resq 4
g_mark_aperf:       resq 4
g_mark_mperf:       resq 4
