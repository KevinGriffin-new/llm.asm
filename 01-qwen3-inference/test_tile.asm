; ============================================================================
; test_tile.asm — Compare tiled matmul (n = 2 or 4) against n single calls.
;
; stdin : u64 M, u64 K, u64 n, u64 wtype (0=Q8_0 fp16, 1=Q4_0, 2=Q4_K)
;         n * K f32 activations (token-major)
;         M * row_stride weight bytes
; stdout: n * M f32 from n single matmul_*_range calls
;         n * M f32 from one matmul_q8_0_range_tile call
; Limits: K <= 16384, n in {2,4}, M*K <= 2^22.
; ============================================================================

bits 64
default rel

%include "constants.inc"

%define MAX_ELEMS (1 << 22)
%define MAX_N 4

extern sys_write_all
extern sys_exit_group
extern quantize_x_q8_0
extern quantize_x_q8_0_slot
extern matmul_set_fp16
extern matmul_set_wq4
extern matmul_set_tile
extern matmul_q8_0_range
extern matmul_q8_0_range_tile

section .text
global _start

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
    mov     r15, [rel hdr + 24]         ; wtype

    ; read n * K floats
    mov     rsi, r14
    imul    rsi, r13
    shl     rsi, 2
    lea     rdi, [rel xbuf]
    call    read_all

    ; row stride
    mov     rax, r13
    cmp     r15, 0
    jne     .q4_stride
    ; Q8_0 fp16: K + K/16
    mov     rbx, r13
    shr     rbx, 4
    add     rbx, r13
    jmp     .have_stride
.q4_stride:
    ; Q4_0 / Q4_K: K/2 + K/16
    mov     rbx, r13
    shr     rbx, 1
    mov     rcx, r13
    shr     rcx, 4
    add     rbx, rcx
.have_stride:
    mov     rsi, rbx
    imul    rsi, r12
    lea     rdi, [rel wbuf]
    call    read_all

    mov     edi, 1
    call    matmul_set_fp16
    mov     rdi, r15
    call    matmul_set_wq4

    ; ---- single-path: for t in 0..n-1, quantize slot 0, matmul into out1[t] ----
    xor     ebp, ebp
.single:
    cmp     rbp, r14
    jae     .tiled
    mov     rdi, rbp
    imul    rdi, r13
    shl     rdi, 2
    lea     rax, [rel xbuf]
    add     rdi, rax
    mov     rsi, r13
    xor     edx, edx
    call    quantize_x_q8_0

    lea     rdi, [rel wbuf]
    lea     rsi, [rel xbuf]
    mov     rdx, rbp
    imul    rdx, r12
    shl     rdx, 2
    lea     rax, [rel out1]
    add     rdx, rax
    mov     rcx, r13
    xor     r8d, r8d
    mov     r9, r12
    call    matmul_q8_0_range
    inc     ebp
    jmp     .single

.tiled:
    ; quantize each token into its slot
    xor     ebp, ebp
.qslot:
    cmp     rbp, r14
    jae     .do_tile
    mov     rdi, rbp
    imul    rdi, r13
    shl     rdi, 2
    lea     rax, [rel xbuf]
    add     rdi, rax
    mov     rsi, r13
    mov     edx, ebp
    call    quantize_x_q8_0_slot
    inc     ebp
    jmp     .qslot

.do_tile:
    mov     rdi, r14                    ; n
    mov     rsi, r12
    shl     rsi, 2                      ; out_stride = M * 4
    xor     edx, edx
    call    matmul_set_tile

    lea     rdi, [rel wbuf]
    lea     rsi, [rel xbuf]
    lea     rdx, [rel out2]
    mov     rcx, r13
    xor     r8d, r8d
    mov     r9, r12
    call    matmul_q8_0_range_tile

    ; clear tile mode
    xor     edi, edi
    xor     esi, esi
    xor     edx, edx
    call    matmul_set_tile

    mov     edx, r14d
    imul    rdx, r12
    shl     rdx, 2
    mov     edi, 1
    lea     rsi, [rel out1]
    call    sys_write_all
    mov     edi, 1
    lea     rsi, [rel out2]
    mov     edx, r14d
    imul    rdx, r12
    shl     rdx, 2
    call    sys_write_all

    xor     edi, edi
    call    sys_exit_group

section .bss
alignb 64
hdr:    resq 4
alignb 64
xbuf:   resd 16384 * MAX_N
alignb 64
out1:   resd 65536 * MAX_N
out2:   resd 65536 * MAX_N
alignb 64
wbuf:   resb (MAX_ELEMS / 16) * 9
