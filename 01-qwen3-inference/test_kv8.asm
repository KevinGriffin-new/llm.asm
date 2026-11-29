; ============================================================================
; test_kv8.asm — Unit-test Q8 per-vector KV kernels against Python/NumPy.
;
; stdin  (raw): 128 f32 x, 128 f32 q, 128 f32 v, 1 f32 alpha, 128 f32 y0
; stdout (raw): 128 i8 qx, f32 scale_x, 128 f32 dequant_x,
;               f32 dot_unscaled, f32 dot_scaled,
;               128 i8 qv, f32 scale_v, 128 f32 y_out  (y0 + (alpha*scale_v)*qv)
; ============================================================================

bits 64
default rel

%include "constants.inc"

%define N 128
%define IN_BYTES  (128*4 + 128*4 + 128*4 + 4 + 128*4)

extern sys_write_all
extern sys_exit_group
extern quantize_vec_q8
extern dot_f32_i8_avx2
extern saxpy_i8_f32_avx2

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
    lea     rdi, [rel in_x]
    mov     rsi, IN_BYTES
    call    read_all

    ; quantize x
    lea     rdi, [rel in_x]
    lea     rsi, [rel out_qx]
    lea     rdx, [rel out_sx]
    mov     rcx, N
    call    quantize_vec_q8

    ; dequant x into out_dx[i] = qx[i] * sx
    vmovss  xmm0, [rel out_sx]
    vbroadcastss ymm0, xmm0
    xor     eax, eax
.deq:
    cmp     eax, N
    jae     .deq_done
    vpmovsxbd ymm1, qword [rel out_qx + rax]
    vcvtdq2ps ymm1, ymm1
    vmulps  ymm1, ymm1, ymm0
    vmovups [rel out_dx + rax*4], ymm1
    add     eax, 8
    jmp     .deq
.deq_done:

    ; dot(q, qx) and scaled
    lea     rdi, [rel in_q]
    lea     rsi, [rel out_qx]
    mov     rdx, N
    call    dot_f32_i8_avx2
    vmovss  [rel out_dot_u], xmm0
    vmulss  xmm0, xmm0, [rel out_sx]
    vmovss  [rel out_dot_s], xmm0

    ; quantize v
    lea     rdi, [rel in_v]
    lea     rsi, [rel out_qv]
    lea     rdx, [rel out_sv]
    mov     rcx, N
    call    quantize_vec_q8

    ; y_out = y0 + (alpha * scale_v) * qv
    lea     rsi, [rel in_y0]
    lea     rdi, [rel out_y]
    mov     ecx, N
.copy_y:
    vmovups ymm0, [rsi]
    vmovups [rdi], ymm0
    add     rsi, 32
    add     rdi, 32
    sub     ecx, 8
    jnz     .copy_y

    vmovss  xmm0, [rel in_alpha]
    vmulss  xmm0, xmm0, [rel out_sv]
    lea     rdi, [rel out_y]
    lea     rsi, [rel out_qv]
    mov     rdx, N
    call    saxpy_i8_f32_avx2

    ; write outputs
    mov     edi, 1
    lea     rsi, [rel out_qx]
    mov     rdx, out_end - out_qx
    call    sys_write_all

    xor     edi, edi
    call    sys_exit_group

section .bss
alignb 64
in_x:       resd N
in_q:       resd N
in_v:       resd N
in_alpha:   resd 1
in_y0:      resd N

alignb 64
out_qx:     resb N
            resb 0
out_sx:     resd 1
out_dx:     resd N
out_dot_u:  resd 1
out_dot_s:  resd 1
out_qv:     resb N
out_sv:     resd 1
out_y:      resd N
out_end:
