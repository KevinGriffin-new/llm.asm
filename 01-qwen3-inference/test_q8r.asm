; ============================================================================
; test_q8r.asm — Zero-libc driver for scripts/test_q8r.py: the batched Q8_0 /
; Q4_0 / Q4_K matmul (matmul_q8_0_range_any with q8b_n set: q8r_vnni_range on
; AVX-512 VNNI CPUs, matmul_q4_0_batch_range, matmul_q4k_batch_tiled)
; against the 1-token kernel (matmul_q8_0_range) per token, for row and
; token counts around the VNNI kernel's 16 x 16 tiles.
;
; stdin : u64 M, u64 K, u64 n (tokens, 1..Q8B_MAX_N), u64 format (1: v2 fp16
;         scales, 0: v1 fp32, 2: Q4_0, 3: Q4_K), n * K f32 x, M rows (row
;         stride K + K/16, K + K/8 or K/2 + K/16)
; stdout: (n + 16) * M f32 of the batched kernel (the 16 * M after the n
;         tokens must stay the sentinel 0x7fc00001), then n * M f32 of the
;         1-token kernel
; Limits: K <= 16384, (n + 16) * M <= 2^18, M * row stride <= 2^24.
; ============================================================================

bits 64
default rel

%include "constants.inc"

%define MAX_OUT  (1 << 18)
%define MAX_W    (1 << 24)
%define SENTINEL 0x7fc00001

extern sys_write_all
extern sys_exit_group
extern matmul_set_fp16
extern quantize_x_q8_0
extern quantize_x_q8_0_to_xs
extern matmul_q8_0_range
extern matmul_q8_0_range_any
extern matmul_set_wq4
extern q8b_xq
extern q8b_xs
extern q8b_xc
extern q8b_xsum
extern q8b_n
extern q8b_out_stride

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
    mov     r14, [rel hdr + 16]         ; n
    lea     rdi, [rel xbuf]
    mov     rsi, r13
    imul    rsi, r14
    shl     rsi, 2
    call    read_all
    mov     rax, r13
    shr     rax, 3
    cmp     qword [rel hdr + 24], 0
    je      .rs
    shr     rax, 1
.rs:
    mov     rcx, r13
    cmp     qword [rel hdr + 24], 2
    jb      .stride                     ; Q4_0 / Q4_K: K/2 packed bytes
    shr     rcx, 1
.stride:
    add     rax, rcx
    imul    rax, r12
    mov     rsi, rax
    lea     rdi, [rel wbuf]
    call    read_all

    mov     rdi, [rel hdr + 24]         ; wtype: 2 -> 1 (Q4_0), 3 -> 2 (Q4_K)
    dec     rdi
    xor     eax, eax
    cmp     qword [rel hdr + 24], 2
    cmovb   rdi, rax                    ; Q8_0: 0
    call    matmul_set_wq4
    mov     rdi, [rel hdr + 24]
    call    matmul_set_fp16

    ; sentinel over the batched output and the 16 token rows after it
    lea     rcx, [r14 + 16]
    imul    rcx, r12
    lea     rdi, [rel outa]
    mov     eax, SENTINEL
    rep     stosd

    ; every token into its batch slot (as transformer.asm's bb_quant)
    xor     ebx, ebx
.q:
    cmp     rbx, r14
    jae     .q_done
    mov     rdi, rbx
    imul    rdi, r13
    lea     rax, [rel xbuf]
    lea     rdi, [rax + rdi*4]
    mov     rsi, r13
    imul    rdx, rbx, Q8B_XQ_STRIDE
    lea     rax, [rel q8b_xq]
    add     rdx, rax
    imul    rcx, rbx, Q8B_XS_STRIDE
    lea     rax, [rel q8b_xc]
    lea     r8, [rcx + rax]
    lea     rax, [rel q8b_xs]
    add     rcx, rax
    imul    r9, rbx, Q8B_XS_STRIDE
    lea     rax, [rel q8b_xsum]
    add     r9, rax                     ; Q4_K min term
    call    quantize_x_q8_0_to_xs
    inc     rbx
    jmp     .q
.q_done:

    ; batched kernel over all M rows, n tokens
    mov     [rel q8b_n], r14
    lea     rax, [r12 * 4]
    mov     [rel q8b_out_stride], rax
    lea     rdi, [rel wbuf]
    xor     esi, esi
    lea     rdx, [rel outa]
    mov     rcx, r13
    xor     r8d, r8d
    mov     r9, r12
    call    matmul_q8_0_range_any
    mov     qword [rel q8b_n], 0

    ; 1-token kernel per token
    xor     ebx, ebx
.tok:
    cmp     rbx, r14
    jae     .tok_done
    mov     rdi, rbx
    imul    rdi, r13
    lea     rax, [rel xbuf]
    lea     rdi, [rax + rdi*4]
    mov     rsi, r13
    call    quantize_x_q8_0
    lea     rdi, [rel wbuf]
    xor     esi, esi
    mov     rdx, rbx
    imul    rdx, r12
    lea     rax, [rel outc]
    lea     rdx, [rax + rdx*4]
    mov     rcx, r13
    xor     r8d, r8d
    mov     r9, r12
    call    matmul_q8_0_range
    inc     rbx
    jmp     .tok
.tok_done:

    mov     edi, 1
    lea     rsi, [rel outa]
    lea     rdx, [r14 + 16]
    imul    rdx, r12
    shl     rdx, 2
    call    sys_write_all
    mov     edi, 1
    lea     rsi, [rel outc]
    mov     rdx, r14
    imul    rdx, r12
    shl     rdx, 2
    call    sys_write_all
    xor     edi, edi
    call    sys_exit_group

section .bss
alignb 64
hdr:     resq 4
alignb 64
xbuf:    resd 32 * 16384
alignb 64
outa:    resd MAX_OUT
outc:    resd MAX_OUT
alignb 64
wbuf:    resb MAX_W
