; ============================================================================
; test_q4.asm — Zero-libc unit test driver for the Q4_0 kernels
; (quantize_x_q8_0 + matmul_q4_0_range via matmul_q8_0_range dispatch, and
; dequant_row_q4_0). Driven by scripts/test_q4.py against a NumPy reference.
;
; stdin : u64 M, u64 K, u64 split (row where a 2nd partition starts),
;         u64 wtype (1 = Q4_0, 2 = Q4_K),
;         K f32 x, M * (K/2 + K/16) bytes of Q4_0 / Q4_K rows
; stdout: M f32 out (one call, rows 0..M)
;         M f32 out (two calls: rows 0..split, split..M)
;         K/32 f32 activation scales, K/32 f32 xsum, K int8 activation codes
;         M*K f32 dequantized rows (Q4_0 only)
; Limits: K <= 16384, M*K <= 2^22.
; ============================================================================

bits 64
default rel

%include "constants.inc"

%define MAX_ELEMS (1 << 22)

extern sys_write_all
extern sys_exit_group
extern quantize_x_q8_0
extern matmul_set_fp16
extern matmul_set_wq4
extern matmul_q8_0_range
extern dequant_row_q4_0
extern q8_xq_ptr
extern q8_xs_ptr
extern q8_xsum_ptr

section .text
global _start

; read_all(buf=rdi, len=rsi) from stdin
read_all:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
.lp:
    test    r12, r12
    jz      .done
    xor     edi, edi
    mov     rsi, rbx
    mov     rdx, r12
    mov     eax, SYS_read
    syscall
    cmp     rax, -4
    je      .lp
    test    rax, rax
    jle     .done
    add     rbx, rax
    sub     r12, rax
    jmp     .lp
.done:
    pop     r12
    pop     rbx
    ret

_start:
    and     rsp, -16
    lea     rdi, [rel hdr]
    mov     esi, 32
    call    read_all
    mov     r12, [rel hdr]              ; M
    mov     r13, [rel hdr + 8]          ; K
    mov     r14, [rel hdr + 16]         ; split

    lea     rdi, [rel xbuf]
    lea     rsi, [r13 * 4]
    call    read_all

    mov     rax, r13
    shr     rax, 1
    mov     r15, r13
    shr     r15, 4
    add     r15, rax                    ; row stride
    mov     rsi, r15
    imul    rsi, r12
    lea     rdi, [rel wbuf]
    call    read_all

    mov     edi, 1
    call    matmul_set_fp16
    mov     rdi, [rel hdr + 24]         ; wtype
    call    matmul_set_wq4

    lea     rdi, [rel xbuf]
    mov     rsi, r13
    call    quantize_x_q8_0

    ; full range
    lea     rdi, [rel wbuf]
    lea     rsi, [rel xbuf]
    lea     rdx, [rel out1]
    mov     rcx, r13
    xor     r8d, r8d
    mov     r9, r12
    call    matmul_q8_0_range

    ; split ranges
    lea     rdi, [rel wbuf]
    lea     rsi, [rel xbuf]
    lea     rdx, [rel out2]
    mov     rcx, r13
    xor     r8d, r8d
    mov     r9, r14
    call    matmul_q8_0_range
    lea     rdi, [rel wbuf]
    lea     rsi, [rel xbuf]
    lea     rdx, [rel out2]
    mov     rcx, r13
    mov     r8, r14
    mov     r9, r12
    call    matmul_q8_0_range

    ; dequant every row (Q4_0 only)
    xor     ebx, ebx
    cmp     qword [rel hdr + 24], 1
    jne     .write
.dq:
    cmp     rbx, r12
    jae     .write
    mov     rdi, rbx
    imul    rdi, r15
    lea     rax, [rel wbuf]
    add     rdi, rax
    mov     rsi, rbx
    imul    rsi, r13
    lea     rax, [rel dqbuf]
    lea     rsi, [rax + rsi * 4]
    mov     rdx, r13
    call    dequant_row_q4_0
    inc     rbx
    jmp     .dq

.write:
    mov     edi, 1
    lea     rsi, [rel out1]
    lea     rdx, [r12 * 4]
    call    sys_write_all
    mov     edi, 1
    lea     rsi, [rel out2]
    lea     rdx, [r12 * 4]
    call    sys_write_all
    mov     edi, 1
    mov     rsi, [rel q8_xs_ptr]
    mov     rdx, r13
    shr     rdx, 3                      ; K/32 * 4
    call    sys_write_all
    mov     edi, 1
    mov     rsi, [rel q8_xsum_ptr]
    mov     rdx, r13
    shr     rdx, 3
    call    sys_write_all
    mov     edi, 1
    mov     rsi, [rel q8_xq_ptr]
    mov     rdx, r13
    call    sys_write_all
    cmp     qword [rel hdr + 24], 1
    jne     .exit
    mov     edi, 1
    lea     rsi, [rel dqbuf]
    mov     rdx, r12
    imul    rdx, r13
    shl     rdx, 2
    call    sys_write_all

.exit:
    xor     edi, edi
    call    sys_exit_group

section .bss
alignb 64
hdr:    resq 4
alignb 64
xbuf:   resd 16384
alignb 64
out1:   resd 65536
out2:   resd 65536
alignb 64
wbuf:   resb (MAX_ELEMS / 16) * 9
alignb 64
dqbuf:  resd MAX_ELEMS
