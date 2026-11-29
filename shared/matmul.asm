; ============================================================================
; matmul.asm — High-throughput AVX2 + FMA + F16C Q8_0 matmul kernels (zero libc)
;
; Weight layout (per-row split Q8_0, block size = 32, int8 in [-127, 127]):
;   v2 (FP16 scales, HDR_FLAG_FP16_SCALES):
;     row_stride = K + (K / 32) * 2 = K + (K >> 4) bytes
;     [row + 0 .. row + K - 1]         : K int8 weights
;     [row + K .. row + row_stride - 1]: K/32 IEEE-754 fp16 block scales
;   v1 (FP32 scales, legacy):
;     row_stride = K + (K / 32) * 4 = K + (K >> 3) bytes
;     [row + 0 .. row + K - 1]         : K int8 weights
;     [row + K .. row + row_stride - 1]: K/32 fp32 block scales
;
; Compile-time modes:
;   FAST_Q8=1 (default): Q8_0 x Q8_0 INT8xINT8 AVX2 (vpabsb + vpsignb +
;                        vpmaddubsw + vpmaddwd + vcvtdq2ps + vfmadd231ps),
;                        1-row sequential 4-block (128B) unrolled with
;                        next-row software prefetch for max DRAM streaming BW.
;                        Auto-detects v1 (fp32) and v2 (fp16) scales.
;   FAST_Q8=0 (legacy) : Q8_0 x FP32 AVX2+FMA exact FP32-activation matmul,
;                        auto-detects v1 (fp32) and v2 (fp16) scales.
;
; Q4_0 weights (.asmbin v3, FAST_Q8=1 only), block size = 32, fp16 scales:
;     row_stride = K/2 + (K / 32) * 2 = (K >> 1) + (K >> 4) bytes
;     [row + 0 .. row + K/2 - 1]       : packed 4-bit codes, 64-weight groups
;     [row + K/2 .. row + row_stride-1]: K/32 fp16 block scales
;   Group g (32 bytes) holds weights 64g .. 64g+63: byte j has weight 64g+j in
;   its low nibble and weight 64g+32+j in its high nibble, so ONE 32-byte load
;   + vpand / vpsrlw+vpand yields two whole Q8-ordered blocks (no shuffles).
;   Code c in [0, 15] decodes to w = (c - 8) * d (symmetric, like llama.cpp
;   Q4_0). K must be a multiple of 64.
;   Q4_K (asm layout, wtype 2): same packed codes, unsigned q in [0, 15] with
;   256-weight super-blocks (fp16 d/dmin + 6-bit per-32 scales/mins), see
;   matmul_q4k_range. Same row stride. K must be a multiple of 256. matmul_q8_0_range dispatches to
;   matmul_q4_0_range while matmul_set_wq4(1) is in effect; the BSP sets it
;   before waking workers, so every core sees the same weight type.
;
; Functions:
;   matmul_set_fp16   : (uint64 is_fp16)
;   matmul_set_wq4    : (uint64 is_q4)            [FAST_Q8=1]
;   dequant_row_q4_0  : (const void *row_ptr, float *out, uint64 K) [FAST_Q8=1]
;   matmul_q4_0_range : same args as matmul_q8_0_range [FAST_Q8=1]
;   quantize_x_q8_0   : (const float *x, uint64 K)  [FAST_Q8=1]
;   dequant_row_q8_0  : (const void *row_ptr, float *out, uint64 K)
;   matmul_q8_0_range : (const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
;   dot_f32_avx2      : (const float *a, const float *b, uint64 n) -> xmm0
;   saxpy_f32_avx2    : (float *dst, const float *src, uint64 n, float alpha)
;   quantize_vec_q8   : (const float *x, int8 *q, float *scale, uint64 n)
;   dot_f32_i8_avx2   : (const float *a, const int8 *b, uint64 n) -> xmm0
;   saxpy_i8_f32_avx2 : (float *dst, const int8 *src, uint64 n, float alpha)
; ============================================================================

bits 64
default rel

%ifndef FAST_Q8
%define FAST_Q8 1
%endif

%ifndef Q8_PREFETCH
%define Q8_PREFETCH prefetcht0
%endif

%define Q8_MAX_K 16384
%define MATMUL_TILE_MAX 4
%define Q8_XS_STRIDE ((Q8_MAX_K / 32) * 4)

section .text

global matmul_set_fp16
%if FAST_Q8
global quantize_x_q8_0
global quantize_x_q8_0_slot
global matmul_set_tile
global matmul_q8_0_range_tile
global g_tile_n
global g_tile_ostride
global g_tile_xstride
global matmul_set_wq4
global dequant_row_q4_0
global matmul_q4_0_range
global q8_xq_ptr
global q8_xs_ptr
global q8_xsum_ptr
global matmul_q4k_range
global g_batch_n
global q8_xq_batch
global q8_xs_batch
global q8_xsum_batch
global g_batch_out_stride
global g_batch_xq_base
global g_batch_xs_base
global g_batch_xsum_base
global g_batch_xq_stride
global g_batch_xs_stride
global matmul_prepare_batch
global matmul_batch_end
%endif
global dequant_row_q8_0
global matmul_q8_0_range
global dot_f32_avx2
global saxpy_f32_avx2
global quantize_vec_q8
global dot_f32_i8_avx2
global saxpy_i8_f32_avx2

; ----------------------------------------------------------------------------
; void matmul_set_fp16(uint64 is_fp16)
; rdi = 0 for v1 FP32 scales, non-zero for v2 FP16 scales
; ----------------------------------------------------------------------------
matmul_set_fp16:
    xor     eax, eax
    test    rdi, rdi
    setnz   al
    mov     [rel g_fp16_scales], eax
    ret

%if FAST_Q8
; ----------------------------------------------------------------------------
; void matmul_set_wq4(uint64 wtype)
; rdi = 0 for Q8_0, 1 for Q4_0, 2 for Q4_K weights (applies to all following
; matmul_q8_0_range calls on every core)
; ----------------------------------------------------------------------------
matmul_set_wq4:
    mov     [rel g_wq4], edi
    ret
%endif

; ----------------------------------------------------------------------------
; void dequant_row_q8_0(const void *row_ptr, float *out, uint64 K)
; rdi = row_ptr, rsi = out, rdx = K (multiple of 32)
; Auto-detects v1 FP32 vs v2 FP16 scales via g_fp16_scales.
; ----------------------------------------------------------------------------
; ----------------------------------------------------------------------------
; void matmul_prepare_batch(const float *x_batch, uint64 K, uint64 n,
;                           uint64 x_stride, uint64 out_stride)
; rdi=x_batch, rsi=K, rdx=n, rcx=x_stride (bytes), r8=out_stride (bytes)
; Quantizes n activation rows into q8_*_batch and arms the batched matmul path.
; ----------------------------------------------------------------------------
%if FAST_Q8
matmul_prepare_batch:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                    ; x_batch
    mov     r13, rsi                    ; K
    mov     r14, rdx                    ; n
    mov     r15, rcx                    ; x_stride
    mov     [rel g_batch_out_stride], r8

    test    r14, r14
    jz      .disarm
    cmp     r14, 8
    jbe     .n_ok
    mov     r14, 8
.n_ok:
    cmp     r14, 1
    jbe     .disarm

    lea     rax, [rel q8_xq_batch]
    mov     [rel g_batch_xq_base], rax
    lea     rax, [rel q8_xs_batch]
    mov     [rel g_batch_xs_base], rax
    lea     rax, [rel q8_xsum_batch]
    mov     [rel g_batch_xsum_base], rax
    mov     qword [rel g_batch_xq_stride], Q8_MAX_K
    mov     qword [rel g_batch_xs_stride], (Q8_MAX_K / 32) * 4

    cld
    xor     ebx, ebx                    ; j = 0
.qlp:
    cmp     rbx, r14
    jae     .arm
    mov     rax, rbx
    imul    rax, r15
    lea     rdi, [r12 + rax]            ; x[j]
    mov     rsi, r13                    ; K
    call    quantize_x_q8_0
    ; copy q8_xq, q8_xs, q8_xsum into slot j
    lea     rsi, [rel q8_xq]
    lea     rdi, [rel q8_xq_batch]
    mov     rax, rbx
    imul    rax, rax, Q8_MAX_K
    add     rdi, rax
    mov     rcx, r13                    ; K bytes
    shr     rcx, 3                      ; qwords (K%8==0; actually K%32==0)
    ; K is bytes of int8 = K, copy K bytes. Use rep movsb after aligning
    push    rcx
    mov     rcx, r13
    rep     movsb
    pop     rcx
    lea     rsi, [rel q8_xs]
    lea     rdi, [rel q8_xs_batch]
    mov     rax, rbx
    imul    rax, rax, (Q8_MAX_K / 32) * 4
    add     rdi, rax
    mov     rcx, r13
    shr     rcx, 3                      ; (K/32)*4 = K/8 bytes
    rep     movsb
    lea     rsi, [rel q8_xsum]
    lea     rdi, [rel q8_xsum_batch]
    mov     rax, rbx
    imul    rax, rax, (Q8_MAX_K / 32) * 4
    add     rdi, rax
    mov     rcx, r13
    shr     rcx, 3
    rep     movsb
    inc     ebx
    jmp     .qlp

.arm:
    mov     [rel g_batch_n], r14d
    jmp     .ret

.disarm:
    mov     dword [rel g_batch_n], 0
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; void matmul_batch_end(void) — restore single-vector matmul state
matmul_batch_end:
    mov     dword [rel g_batch_n], 0
    lea     rax, [rel q8_xq]
    mov     [rel q8_xq_ptr], rax
    lea     rax, [rel q8_xs]
    mov     [rel q8_xs_ptr], rax
    lea     rax, [rel q8_xsum]
    mov     [rel q8_xsum_ptr], rax
    ret
%endif

dequant_row_q8_0:
    lea     r8, [rdi + rdx]             ; scales_ptr = row_ptr + K
    mov     rcx, rdx
    shr     rcx, 5                      ; nb = K / 32
    mov     r11d, [rel g_fp16_scales]
    xor     eax, eax                    ; b = 0
.lp:
    cmp     rax, rcx
    jae     .done
    test    r11d, r11d
    jnz     .sc_f16
    vbroadcastss ymm4, [r8 + rax*4]     ; v1 fp32 scale[b]
    jmp     .sc_ok
.sc_f16:
    movzx   r10d, word [r8 + rax*2]     ; v2 fp16 scale[b]
    vmovd   xmm4, r10d
    vcvtph2ps xmm4, xmm4
    vbroadcastss ymm4, xmm4
.sc_ok:
    mov     r9, rax
    shl     r9, 5                       ; b * 32 (q offset)
    mov     r10, rax
    shl     r10, 7                      ; b * 128 (out offset)

    vpmovsxbd ymm0, qword [rdi + r9]
    vpmovsxbd ymm1, qword [rdi + r9 + 8]
    vpmovsxbd ymm2, qword [rdi + r9 + 16]
    vpmovsxbd ymm3, qword [rdi + r9 + 24]
    vcvtdq2ps ymm0, ymm0
    vcvtdq2ps ymm1, ymm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vmulps  ymm0, ymm0, ymm4
    vmulps  ymm1, ymm1, ymm4
    vmulps  ymm2, ymm2, ymm4
    vmulps  ymm3, ymm3, ymm4
    vmovups [rsi + r10], ymm0
    vmovups [rsi + r10 + 32], ymm1
    vmovups [rsi + r10 + 64], ymm2
    vmovups [rsi + r10 + 96], ymm3

    inc     rax
    jmp     .lp
.done:
    ret

%if FAST_Q8
; ----------------------------------------------------------------------------
; void quantize_x_q8_0(const float *x, uint64 K)
; rdi = x (f32), rsi = K (multiple of 32, <= Q8_MAX_K)
; Quantizes x into Q8_0 blocks of 32 ONCE before matmul dispatch:
;   q8_xq[0..K-1]  : int8 in [-127, 127] (32-byte aligned, fits in L1D!)
;   q8_xs[0..K/32] : float32 scale = max_abs / 127.0f
; ----------------------------------------------------------------------------
quantize_x_q8_0:
    xor     edx, edx                    ; slot 0
quantize_x_q8_0_slot:
    ; rdi = x, rsi = K, edx = slot (0..3)
    mov     rcx, rsi
    shr     rcx, 5                      ; nb = K / 32
    mov     r8d, edx
    imul    r9, r8, Q8_MAX_K
    lea     rax, [rel q8_xq]
    add     r9, rax
    imul    r10, r8, Q8_XS_STRIDE
    lea     rax, [rel q8_xs]
    add     r10, rax
    ; r11 (xsum) is set below after the constants are loaded — see next patch

    vpbroadcastd ymm12, [rel q8_abs_mask]
    vmovss  xmm13, [rel q8_inv_127]
    vmovss  xmm14, [rel q8_f127]
    vxorps  xmm15, xmm15, xmm15
    vmovdqa ymm11, [rel q8_pack_perm]
    vpbroadcastb ymm10, [rel q8_min_i8]
    vpbroadcastb ymm9, [rel q8_one8]
    vpbroadcastw ymm8, [rel q8_one16]
    imul    r11, r8, Q8_XS_STRIDE
    lea     rax, [rel q8_xsum]
    add     r11, rax

    xor     eax, eax                    ; b = 0
    xor     r8d, r8d                    ; x byte offset (b * 128)
    xor     edx, edx                    ; xq byte offset (b * 32)
.qlp:
    cmp     rax, rcx
    jae     .qdone

    vmovups ymm0, [rdi + r8]
    vmovups ymm1, [rdi + r8 + 32]
    vmovups ymm2, [rdi + r8 + 64]
    vmovups ymm3, [rdi + r8 + 96]

    vandps  ymm4, ymm0, ymm12
    vandps  ymm5, ymm1, ymm12
    vandps  ymm6, ymm2, ymm12
    vandps  ymm7, ymm3, ymm12
    vmaxps  ymm4, ymm4, ymm5
    vmaxps  ymm6, ymm6, ymm7
    vmaxps  ymm4, ymm4, ymm6

    vextractf128 xmm5, ymm4, 1
    vmaxps  xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 0x0E
    vmaxps  xmm4, xmm4, xmm5
    vshufps xmm5, xmm4, xmm4, 0x01
    vmaxss  xmm4, xmm4, xmm5            ; xmm4 = max_abs

    vmulss  xmm5, xmm4, xmm13           ; scale_x = max_abs / 127.0f
    vmovss  [r10 + rax*4], xmm5

    vxorps  xmm6, xmm6, xmm6            ; inv_scale = 0.0f if max_abs == 0
    vucomiss xmm4, xmm15
    jbe     .qinv_ok
    vdivss  xmm6, xmm14, xmm4           ; inv_scale = 127.0f / max_abs
.qinv_ok:
    vbroadcastss ymm6, xmm6

    vmulps  ymm0, ymm0, ymm6
    vmulps  ymm1, ymm1, ymm6
    vmulps  ymm2, ymm2, ymm6
    vmulps  ymm3, ymm3, ymm6

    vcvtps2dq ymm0, ymm0
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3

    vpackssdw ymm0, ymm0, ymm1
    vpackssdw ymm2, ymm2, ymm3
    vpacksswb ymm0, ymm0, ymm2
    vpermd  ymm0, ymm11, ymm0           ; restore exact linear [0..31] byte order
    vpmaxsb ymm0, ymm0, ymm10           ; clamp >= -127 (prevents -128 overflow)

    vmovdqa [r9 + rdx], ymm0            ; q8_xq[b*32 .. b*32+31]

    ; q8_xsum[b] = scale_x * sum(q8_xq[b*32 .. b*32+31])  (Q4_K min term)
    vpmaddubsw ymm1, ymm9, ymm0         ; u8 ones x s8 codes -> 16 x s16
    vpmaddwd   ymm1, ymm1, ymm8         ; -> 8 x s32
    vextracti128 xmm2, ymm1, 1
    vpaddd     xmm1, xmm1, xmm2
    vphaddd    xmm1, xmm1, xmm1
    vphaddd    xmm1, xmm1, xmm1
    vcvtdq2ps  xmm1, xmm1
    vmulss     xmm1, xmm1, xmm5
    vmovss     [r11 + rax*4], xmm1

    add     r8, 128
    add     rdx, 32
    inc     rax
    jmp     .qlp
.qdone:
    ret

; Macro: 1-row x 4-block (128 bytes = 2 cache lines) INT8xINT8 AVX2 body.
; Preconditions:
;   rax = w (current row), r8 = s_cur = w + K (scales of current row)
;   r11 = q8_xq, rbx = byte offset into weights (multiple of 128)
;   ymm0..ymm3 = 4 independent f32 accumulators (hides FMA latency!)
;   ymm12 = [s0*xs0, s1*xs1, s2*xs2, s3*xs3] duplicated in both 128b lanes
;   ymm15 = 16x int16(1)
; Prefetching [r8 + rbx] (= [w + K + rbx]) streams monotonically across both
; the current row's scales and the entire next row without jumping pages or
; resetting the CPU's L1/L2 hardware stream prefetcher.
%macro INT8_1ROW_4BLK 0
    Q8_PREFETCH [r8 + rbx]
    Q8_PREFETCH [r8 + rbx + 64]

    ; Blocks 0 & 1 (+0, +32)
    vmovdqa    ymm4,  [r11 + rbx]
    vmovdqa    ymm10, [r11 + rbx + 32]
    vpabsb     ymm5,  ymm4
    vpabsb     ymm11, ymm10
    vmovdqu    ymm6,  [rax + rbx]
    vmovdqu    ymm7,  [rax + rbx + 32]
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm8,  ymm12, 0x00
    vpermilps  ymm9,  ymm12, 0x55
    vfmadd231ps ymm0, ymm6, ymm8
    vfmadd231ps ymm1, ymm7, ymm9

    ; Blocks 2 & 3 (+64, +96)
    vmovdqa    ymm4,  [r11 + rbx + 64]
    vmovdqa    ymm10, [r11 + rbx + 96]
    vpabsb     ymm5,  ymm4
    vpabsb     ymm11, ymm10
    vmovdqu    ymm6,  [rax + rbx + 64]
    vmovdqu    ymm7,  [rax + rbx + 96]
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm8,  ymm12, 0xAA
    vpermilps  ymm9,  ymm12, 0xFF
    vfmadd231ps ymm2, ymm6, ymm8
    vfmadd231ps ymm3, ymm7, ymm9
%endmacro

; ----------------------------------------------------------------------------
; void matmul_q8_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; FAST_Q8=1: 1-row sequential 4-block (128B) unrolled AVX2 + FMA + F16C
; INT8xINT8 kernel with monotonic next-row software prefetch.
;   - Linear row-by-row memory traversal maximizes DRAM/L2 streaming BW
;   - 4 independent FP32 accumulators saturate Zen2/Haswell FMA & int pipes
;   - Zero stack accesses inside row/block loops
;   - 100% bit-for-bit identical per row for ANY partitioning (1T..64T)
; ----------------------------------------------------------------------------
matmul_q8_0_range:
    cmp     dword [rel g_tile_n], 2
    jae     matmul_q8_0_range_tile      ; prefill weight-reuse (n = 2..4)
    cmp     dword [rel g_batch_n], 1
    jg      matmul_range_batch          ; n>1: reuse each weight row across xs
    cmp     dword [rel g_wq4], 0
    jne     matmul_q4_dispatch          ; Q4_0 / Q4_K weights (.asmbin v3)
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     rsi, r9
    sub     rsi, r8                     ; rsi = rows_left = r1 - r0
    jle     .exit

    lea     rdx, [rdx + r8 * 4]         ; rdx = out_ptr = out + r0 * 4
    vpbroadcastw ymm15, [rel q8_one16]  ; 16x int16(1)
    mov     r11, [rel q8_xq_ptr]
    mov     rbp, [rel q8_xs_ptr]
    mov     r15, rcx                    ; r15 = K
    mov     r13, rcx
    and     r13, -128                   ; r13 = K_128 = K & ~127

    cmp     dword [rel g_fp16_scales], 0
    jne     .fast_fp16

    ; ========================================================================
    ; FAST_Q8=1, v1 FP32 scales: row_stride = K + (K >> 3)
    ; ========================================================================
    mov     r14, rcx
    shr     r14, 3
    add     r14, rcx                    ; r14 = row_stride
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; rax = w_cur = W + r0 * row_stride

align 16
.row_f32:
    lea     r12, [rax + r14]            ; r12 = w_next
    lea     r8,  [rax + r15]            ; r8  = s_cur (fp32)

    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx                    ; b_q: 0, 128, ...
    xor     r9d, r9d                    ; b_s: 0, 16, ... (fp32 scale & xs offset)
    test    r13, r13
    jz      .tail_f32

align 16
.blk4_f32:
    vmovups    xmm12, [r8 + r9]         ; 4x fp32 scale_w
    vmulps     xmm12, xmm12, [rbp + r9] ; * 4x fp32 scale_x
    vinsertf128 ymm12, ymm12, xmm12, 1

    INT8_1ROW_4BLK

    add     rbx, 128
    add     r9, 16
    cmp     rbx, r13
    jb      .blk4_f32

.tail_f32:
    cmp     rbx, r15
    jae     .red_f32
    vmovdqa    ymm4, [r11 + rbx]
    vpabsb     ymm5, ymm4
    vmovdqu    ymm6, [rax + rbx]
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    vmovss     xmm8, [r8 + r9]
    vmulss     xmm8, xmm8, [rbp + r9]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm0, ymm6, ymm8
    add     rbx, 32
    add     r9, 4
    jmp     .tail_f32

.red_f32:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row_f32
    jmp     .exit

    ; ========================================================================
    ; FAST_Q8=1, v2 FP16 scales: row_stride = K + (K >> 4)
    ; ========================================================================
.fast_fp16:
    mov     r14, rcx
    shr     r14, 4
    add     r14, rcx                    ; r14 = row_stride
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; rax = w_cur = W + r0 * row_stride

align 16
.row_f16:
    lea     r12, [rax + r14]            ; r12 = w_next
    lea     r8,  [rax + r15]            ; r8  = s_cur (fp16)

    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx                    ; b_q: 0, 128, ...
    xor     r9d, r9d                    ; b_s: 0, 8, ... (fp16 scale offset; xs = r9*2)
    test    r13, r13
    jz      .tail_f16

align 16
.blk4_f16:
    vmovq      xmm12, qword [r8 + r9]   ; 4x fp16 scale_w
    vcvtph2ps  xmm12, xmm12             ; -> 4x fp32
    vmulps     xmm12, xmm12, [rbp + r9*2] ; * 4x fp32 scale_x
    vinsertf128 ymm12, ymm12, xmm12, 1

    INT8_1ROW_4BLK

    add     rbx, 128
    add     r9, 8
    cmp     rbx, r13
    jb      .blk4_f16

.tail_f16:
    cmp     rbx, r15
    jae     .red_f16
    vmovdqa    ymm4, [r11 + rbx]
    vpabsb     ymm5, ymm4
    vmovdqu    ymm6, [rax + rbx]
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    movzx      ecx, word [r8 + r9]
    vmovd      xmm8, ecx
    vcvtph2ps  xmm8, xmm8
    vmulss     xmm8, xmm8, [rbp + r9*2]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm0, ymm6, ymm8
    add     rbx, 32
    add     r9, 2
    jmp     .tail_f16

.red_f16:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row_f16

.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void dequant_row_q4_0(const void *row_ptr, float *out, uint64 K)
; rdi = row_ptr, rsi = out, rdx = K (multiple of 64). Q4_0 layout: see header.
; Used for the embedding lookup when the tied embedding is Q4_0.
; ----------------------------------------------------------------------------
%macro Q4_DQ_BLOCK 4                    ; %1 = xmmN, %2 = ymmN (32 int8 codes),
                                        ; %3 = scale ymm, %4 = out byte offset reg
    vextracti128 xmm3, %2, 1
    vpmovsxbd ymm6, %1
    vpsrldq   xmm7, %1, 8
    vpmovsxbd ymm7, xmm7
    vpmovsxbd ymm8, xmm3
    vpsrldq   xmm9, xmm3, 8
    vpmovsxbd ymm9, xmm9
    vcvtdq2ps ymm6, ymm6
    vcvtdq2ps ymm7, ymm7
    vcvtdq2ps ymm8, ymm8
    vcvtdq2ps ymm9, ymm9
    vmulps    ymm6, ymm6, %3
    vmulps    ymm7, ymm7, %3
    vmulps    ymm8, ymm8, %3
    vmulps    ymm9, ymm9, %3
    vmovups   [rsi + %4], ymm6
    vmovups   [rsi + %4 + 32], ymm7
    vmovups   [rsi + %4 + 64], ymm8
    vmovups   [rsi + %4 + 96], ymm9
%endmacro

dequant_row_q4_0:
    mov     r8, rdx
    shr     r8, 1
    add     r8, rdi                     ; scales_ptr = row_ptr + K/2
    mov     rcx, rdx
    shr     rcx, 6                      ; groups = K / 64
    vpbroadcastb ymm15, [rel q4_mask0f]
    vpbroadcastb ymm14, [rel q4_eight]
    xor     eax, eax                    ; g = 0
.lp:
    cmp     rax, rcx
    jae     .done
    mov     r9, rax
    shl     r9, 5                       ; g * 32 (packed offset)
    vmovdqu ymm0, [rdi + r9]
    vpsrlw  ymm1, ymm0, 4
    vpand   ymm0, ymm0, ymm15
    vpand   ymm1, ymm1, ymm15
    vpsubb  ymm0, ymm0, ymm14           ; block 2g   codes - 8
    vpsubb  ymm1, ymm1, ymm14           ; block 2g+1 codes - 8
    movzx   r10d, word [r8 + rax*4]
    vmovd   xmm4, r10d
    vcvtph2ps xmm4, xmm4
    vbroadcastss ymm4, xmm4
    movzx   r10d, word [r8 + rax*4 + 2]
    vmovd   xmm5, r10d
    vcvtph2ps xmm5, xmm5
    vbroadcastss ymm5, xmm5
    mov     r10, rax
    shl     r10, 8                      ; g * 256 (out byte offset, 64 floats)
    Q4_DQ_BLOCK xmm0, ymm0, ymm4, r10
    add     r10, 128
    Q4_DQ_BLOCK xmm1, ymm1, ymm5, r10
    inc     rax
    jmp     .lp
.done:
    ret

; Macro: one Q4_0 64-weight group (32 packed bytes = 2 blocks) x Q8_0 activations.
;   %1 = packed byte offset expr (from rax), %2 = activation byte offset expr
;   (from r11), %3/%4 = vpermilps selectors for the two block scales in ymm12,
;   %5/%6 = accumulators.
; Needs ymm13 = 8 (bytes), ymm14 = 0x0F (bytes), ymm15 = 1 (words).
%macro Q4_GROUP 6
    vmovdqu    ymm6,  [rax + %1]
    vpsrlw     ymm7,  ymm6, 4
    vpand      ymm6,  ymm6, ymm14       ; low nibbles : weights +0 .. +31
    vpand      ymm7,  ymm7, ymm14       ; high nibbles: weights +32 .. +63
    vpsubb     ymm6,  ymm6, ymm13       ; -> signed [-8, 7]
    vpsubb     ymm7,  ymm7, ymm13
    vmovdqa    ymm4,  [r11 + %2]
    vmovdqa    ymm10, [r11 + %2 + 32]
    vpabsb     ymm5,  ymm4
    vpabsb     ymm11, ymm10
    vpsignb    ymm6,  ymm6, ymm4
    vpsignb    ymm7,  ymm7, ymm10
    vpmaddubsw ymm6,  ymm5, ymm6
    vpmaddubsw ymm7,  ymm11, ymm7
    vpmaddwd   ymm6,  ymm6, ymm15
    vpmaddwd   ymm7,  ymm7, ymm15
    vcvtdq2ps  ymm6,  ymm6
    vcvtdq2ps  ymm7,  ymm7
    vpermilps  ymm8,  ymm12, %3
    vpermilps  ymm9,  ymm12, %4
    vfmadd231ps %5, ymm6, ymm8
    vfmadd231ps %6, ymm7, ymm9
%endmacro

; ----------------------------------------------------------------------------
; void matmul_q4_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; Q4_0 weights x Q8_0 activations (q8_xq / q8_xs from quantize_x_q8_0).
; Same structure as the FAST_Q8 kernel: 1 row at a time, 128 weights (64 B of
; packed codes = 1 cache line) per step, 4 accumulators, next-row prefetch.
; Per-row results do not depend on the row partitioning.
; ----------------------------------------------------------------------------
matmul_q4_0_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     rsi, r9
    sub     rsi, r8                     ; rows_left = r1 - r0
    jle     .exit

    lea     rdx, [rdx + r8 * 4]         ; out_ptr = out + r0 * 4
    vpbroadcastw ymm15, [rel q8_one16]
    vpbroadcastb ymm14, [rel q4_mask0f]
    vpbroadcastb ymm13, [rel q4_eight]
    mov     r11, [rel q8_xq_ptr]
    mov     rbp, [rel q8_xs_ptr]
    mov     r15, rcx                    ; K
    mov     r13, rcx
    and     r13, -128                   ; K_128
    mov     r14, rcx
    shr     r14, 4
    mov     rax, rcx
    shr     rax, 1
    add     r14, rax                    ; row_stride = K/2 + K/16
    mov     rcx, rax                    ; rcx = K/2 (scales start inside a row)
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; w_cur = W + r0 * row_stride

align 16
.row:
    lea     r12, [rax + r14]            ; w_next
    lea     r8,  [rax + rcx]            ; s_cur (fp16)
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx                    ; activation offset: 0, 128, ...
    xor     r9d, r9d                    ; fp16 scale offset: 0, 8, ... (xs = r9*2)
    xor     r10d, r10d                  ; packed offset: 0, 64, ...
    test    r13, r13
    jz      .tail

align 16
.blk4:
    Q8_PREFETCH [r8 + r10]              ; ~one row ahead (stream continues)
    vmovq      xmm12, qword [r8 + r9]   ; 4x fp16 scale_w
    vcvtph2ps  xmm12, xmm12
    vmulps     xmm12, xmm12, [rbp + r9*2] ; * 4x fp32 scale_x
    vinsertf128 ymm12, ymm12, xmm12, 1

    Q4_GROUP r10, rbx, 0x00, 0x55, ymm0, ymm1
    Q4_GROUP r10 + 32, rbx + 64, 0xAA, 0xFF, ymm2, ymm3

    add     rbx, 128
    add     r9, 8
    add     r10, 64
    cmp     rbx, r13
    jb      .blk4

.tail:                                  ; K % 128 == 64: one group left
    cmp     rbx, r15
    jae     .red
    vmovd      xmm12, dword [r8 + r9]   ; 2x fp16 scale_w
    vcvtph2ps  xmm12, xmm12
    vmovsd     xmm9, qword [rbp + r9*2] ; 2x fp32 scale_x
    vmulps     xmm12, xmm12, xmm9
    vinsertf128 ymm12, ymm12, xmm12, 1
    Q4_GROUP r10, rbx, 0x00, 0x55, ymm0, ymm1
    add     rbx, 64
    add     r9, 4
    add     r10, 32
    jmp     .tail

.red:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row

.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret


; Macro: one Q4_K 64-weight group (2 sub-blocks) x Q8_0 activations.
;   %1 = packed offset (from rax + r10), %2 = activation offset (from r11 + rbx),
;   %3 = ymm with 4 sub-block scales in both lanes, %4/%5 = vpermilps selectors,
;   %6/%7 = accumulators. Codes are unsigned [0, 15]: vpmaddubsw(codes, x) directly.
%macro Q4K_GROUP 7
    vmovdqu    ymm6, [rax + r10 + %1]
    vpsrlw     ymm7, ymm6, 4
    vpand      ymm6, ymm6, ymm14
    vpand      ymm7, ymm7, ymm14
    vpmaddubsw ymm6, ymm6, [r11 + rbx + %2]
    vpmaddubsw ymm7, ymm7, [r11 + rbx + %2 + 32]
    vpmaddwd   ymm6, ymm6, ymm15
    vpmaddwd   ymm7, ymm7, ymm15
    vcvtdq2ps  ymm6, ymm6
    vcvtdq2ps  ymm7, ymm7
    vpermilps  ymm8, %3, %4
    vpermilps  ymm9, %3, %5
    vfmadd231ps %6, ymm6, ymm8
    vfmadd231ps %7, ymm7, ymm9
%endmacro

; ----------------------------------------------------------------------------
; void matmul_q4k_range(const void *W, const float *x, float *out,
;                       uint64 K, uint64 r0, uint64 r1)
; Q4_K (asm layout, see export_weights.py) x Q8_0 activations. K % 256 == 0.
; Row: [K/2 packed codes (Q4_0 group order)][K/256 x 16 B super-block header:
;      fp16 d, fp16 dmin, 8 x (sc_lo | m_lo << 4), u32 high bits].
;   w = d*sc_j*q - dmin*m_j  =>  dot = sum_j d*sc_j*xs_j*isum_j(q*xq)
;                                     - sum_j dmin*m_j*(xs_j*sum(xq_j))
; The second term uses q8_xsum (xs * sum of the block's int8 codes), filled by
; quantize_x_q8_0, and is accumulated in its own register.
; ----------------------------------------------------------------------------
matmul_q4k_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     rsi, r9
    sub     rsi, r8                     ; rows_left
    jle     .exit

    lea     rdx, [rdx + r8 * 4]         ; out_ptr
    vpbroadcastw ymm15, [rel q8_one16]
    vpbroadcastb ymm14, [rel q4_mask0f]
    mov     r11, [rel q8_xq_ptr]
    mov     rbp, [rel q8_xs_ptr]
    mov     r13, [rel q8_xsum_ptr]
    mov     r15, rcx                    ; K
    mov     r14, rcx
    shr     r14, 4
    mov     rax, rcx
    shr     rax, 1
    add     r14, rax                    ; row_stride = K/2 + K/16
    mov     rcx, rax                    ; K/2 = header area offset
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; w_cur

align 16
.row:
    lea     r12, [rax + r14]            ; w_next
    lea     r8,  [rax + rcx]            ; super-block headers
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    vxorps  ymm12, ymm12, ymm12         ; min-term accumulator
    xor     ebx, ebx                    ; activation offset: 0, 256, ...
    xor     r10d, r10d                  ; packed offset: 0, 128, ...
    xor     r9d, r9d                    ; header offset: 0, 16, ...
    xor     edi, edi                    ; xs / xsum offset: 0, 32, ...

align 16
.sb:
    Q8_PREFETCH [r8 + r10]
    Q8_PREFETCH [r8 + r10 + 64]
    vmovd      xmm8, dword [r8 + r9]            ; d, dmin (fp16)
    vcvtph2ps  xmm8, xmm8
    vpmovzxbd  ymm9, qword [r8 + r9 + 4]        ; 8 x (sc_lo | m_lo << 4)
    vpbroadcastd ymm10, dword [r8 + r9 + 12]    ; high bits
    vpsrlvd    ymm11, ymm10, [rel q4k_sh_sc]
    vpsrlvd    ymm10, ymm10, [rel q4k_sh_m]
    vpand      ymm11, ymm11, [rel q4k_dw3]
    vpand      ymm10, ymm10, [rel q4k_dw3]
    vpslld     ymm11, ymm11, 4
    vpslld     ymm10, ymm10, 4
    vpand      ymm6, ymm9, ymm14                ; sc_lo
    vpsrld     ymm7, ymm9, 4                    ; m_lo
    vpor       ymm6, ymm6, ymm11                ; sc_j (0..63)
    vpor       ymm7, ymm7, ymm10                ; m_j  (0..63)
    vcvtdq2ps  ymm6, ymm6
    vcvtdq2ps  ymm7, ymm7
    vbroadcastss ymm9, xmm8                     ; d
    vmovshdup  xmm10, xmm8
    vbroadcastss ymm10, xmm10                   ; dmin
    vmulps     ymm6, ymm6, ymm9
    vmulps     ymm6, ymm6, [rbp + rdi]          ; S_j = d*sc_j*xs_j
    vmulps     ymm7, ymm7, ymm10
    vfmadd231ps ymm12, ymm7, [r13 + rdi]        ; += dmin*m_j * xsum_j
    vperm2f128 ymm4, ymm6, ymm6, 0x00           ; S0..S3 | S0..S3
    vperm2f128 ymm5, ymm6, ymm6, 0x11           ; S4..S7 | S4..S7

    Q4K_GROUP 0,  0,   ymm4, 0x00, 0x55, ymm0, ymm1
    Q4K_GROUP 32, 64,  ymm4, 0xAA, 0xFF, ymm2, ymm3
    Q4K_GROUP 64, 128, ymm5, 0x00, 0x55, ymm0, ymm1
    Q4K_GROUP 96, 192, ymm5, 0xAA, 0xFF, ymm2, ymm3

    add     rbx, 256
    add     r10, 128
    add     r9, 16
    add     rdi, 32
    cmp     rbx, r15
    jb      .sb

    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vsubps  ymm0, ymm0, ymm12
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
    vmovss  [rdx], xmm0
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row

.exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; matmul_range_batch — parallel-safe batched matmul.
; Each thread already owns [r0, r1). For every row, all n x's are evaluated
; so the weight row stays in L1. g_batch_* are read-only here; workers never
; store to q8_xq_ptr / q8_xs_ptr / q8_xsum_ptr / g_batch_n.
; Same ABI as matmul_q8_0_range: rdi=W, rdx=out, rcx=K, r8=r0, r9=r1.
; ----------------------------------------------------------------------------
matmul_range_batch:
    cmp     dword [rel g_wq4], 2
    je      matmul_q4k_range_batch
    cmp     dword [rel g_wq4], 1
    je      matmul_q4_0_range_batch
    jmp     matmul_q8_range_batch

; Shared prelude: rows_left, out0 = out+r0*4. ZF if no rows.
; Stack: 6 pushes (48) + 56 + ret (8) = 112, 16-aligned for AVX.
;   [rsp+0]  out_row   (vector 0, current row)
;   [rsp+8]  n
;   [rsp+16] w_cur
;   [rsp+24] j
;   [rsp+32] kernel scratch (K/2 or is_fp16)
;   [rsp+40] rows_left
%macro BATCH_PRELUDE 0
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    mov     rsi, r9
    sub     rsi, r8
    jle     .batch_empty
    lea     rdx, [rdx + r8 * 4]
    mov     [rsp + 0], rdx
    mov     eax, [rel g_batch_n]
    mov     [rsp + 8], rax
    mov     [rsp + 40], rsi
%endmacro

%macro BATCH_EPILOGUE 0
.batch_empty:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endmacro

; Load xq / xs / out for activation j into r11 / rbp / rdx. Does not touch r13
; (Q8 and Q4_0 keep K_128 there).
%macro BATCH_SELECT_J_QX 0
    mov     eax, [rsp + 24]
    mov     r11, rax
    imul    r11, [rel g_batch_xq_stride]
    add     r11, [rel g_batch_xq_base]
    mov     rbp, rax
    imul    rbp, [rel g_batch_xs_stride]
    add     rbp, [rel g_batch_xs_base]
    imul    rax, [rel g_batch_out_stride]
    add     rax, [rsp + 0]
    mov     rdx, rax
%endmacro

; Same, and also r13 = xsum (Q4_K min-term).
%macro BATCH_SELECT_J_Q4K 0
    mov     eax, [rsp + 24]
    mov     r11, rax
    imul    r11, [rel g_batch_xq_stride]
    add     r11, [rel g_batch_xq_base]
    mov     rbp, rax
    imul    rbp, [rel g_batch_xs_stride]
    mov     r13, rbp
    add     rbp, [rel g_batch_xs_base]
    add     r13, [rel g_batch_xsum_base]
    imul    rax, [rel g_batch_out_stride]
    add     rax, [rsp + 0]
    mov     rdx, rax
%endmacro

; ============================================================================
; Q4_K batched range
; ============================================================================
matmul_q4k_range_batch:
    BATCH_PRELUDE
    vpbroadcastw ymm15, [rel q8_one16]
    vpbroadcastb ymm14, [rel q4_mask0f]
    mov     r15, rcx                    ; K
    mov     r14, rcx
    shr     r14, 4
    mov     rax, rcx
    shr     rax, 1
    add     r14, rax                    ; row_stride
    mov     [rsp + 32], rax             ; K/2 header offset
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi                    ; w_cur
    mov     [rsp + 16], rax

.row:
    mov     rax, [rsp + 16]
    lea     r12, [rax + r14]            ; w_next
    mov     qword [rsp + 24], 0         ; j = 0
.jlp:
    mov     eax, [rsp + 24]
    cmp     rax, [rsp + 8]
    jae     .next_row
    BATCH_SELECT_J_Q4K
    mov     rax, [rsp + 16]             ; w_cur
    mov     rcx, [rsp + 32]             ; K/2
    lea     r8,  [rax + rcx]            ; headers
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    vxorps  ymm12, ymm12, ymm12
    xor     ebx, ebx
    xor     r10d, r10d
    xor     r9d, r9d
    xor     edi, edi
.sb:
    Q8_PREFETCH [r8 + r10]
    Q8_PREFETCH [r8 + r10 + 64]
    vmovd      xmm8, dword [r8 + r9]
    vcvtph2ps  xmm8, xmm8
    vpmovzxbd  ymm9, qword [r8 + r9 + 4]
    vpbroadcastd ymm10, dword [r8 + r9 + 12]
    vpsrlvd    ymm11, ymm10, [rel q4k_sh_sc]
    vpsrlvd    ymm10, ymm10, [rel q4k_sh_m]
    vpand      ymm11, ymm11, [rel q4k_dw3]
    vpand      ymm10, ymm10, [rel q4k_dw3]
    vpslld     ymm11, ymm11, 4
    vpslld     ymm10, ymm10, 4
    vpand      ymm6, ymm9, ymm14
    vpsrld     ymm7, ymm9, 4
    vpor       ymm6, ymm6, ymm11
    vpor       ymm7, ymm7, ymm10
    vcvtdq2ps  ymm6, ymm6
    vcvtdq2ps  ymm7, ymm7
    vbroadcastss ymm9, xmm8
    vmovshdup  xmm10, xmm8
    vbroadcastss ymm10, xmm10
    vmulps     ymm6, ymm6, ymm9
    vmulps     ymm6, ymm6, [rbp + rdi]
    vmulps     ymm7, ymm7, ymm10
    vfmadd231ps ymm12, ymm7, [r13 + rdi]
    vperm2f128 ymm4, ymm6, ymm6, 0x00
    vperm2f128 ymm5, ymm6, ymm6, 0x11
    Q4K_GROUP 0,  0,   ymm4, 0x00, 0x55, ymm0, ymm1
    Q4K_GROUP 32, 64,  ymm4, 0xAA, 0xFF, ymm2, ymm3
    Q4K_GROUP 64, 128, ymm5, 0x00, 0x55, ymm0, ymm1
    Q4K_GROUP 96, 192, ymm5, 0xAA, 0xFF, ymm2, ymm3
    add     rbx, 256
    add     r10, 128
    add     r9, 16
    add     rdi, 32
    cmp     rbx, r15
    jb      .sb
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vsubps  ymm0, ymm0, ymm12
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
    vmovss  [rdx], xmm0
    inc     qword [rsp + 24]
    jmp     .jlp
.next_row:
    add     qword [rsp + 0], 4
    mov     [rsp + 16], r12
    dec     qword [rsp + 40]
    jnz     .row
    BATCH_EPILOGUE

; ============================================================================
; Q8_0 batched range (v1 fp32 scales or v2 fp16 scales)
; ============================================================================
matmul_q8_range_batch:
    BATCH_PRELUDE
    vpbroadcastw ymm15, [rel q8_one16]
    mov     r15, rcx                    ; K
    mov     r13, rcx
    and     r13, -128                   ; K_128
    cmp     dword [rel g_fp16_scales], 0
    jne     .f16_stride
    mov     r14, rcx
    shr     r14, 3
    add     r14, rcx                    ; row_stride fp32
    jmp     .w_setup
.f16_stride:
    mov     r14, rcx
    shr     r14, 4
    add     r14, rcx                    ; row_stride fp16
.w_setup:
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi
    mov     [rsp + 16], rax
    mov     eax, [rel g_fp16_scales]
    mov     [rsp + 32], rax             ; is_fp16

.row:
    mov     rax, [rsp + 16]
    lea     r12, [rax + r14]
    mov     qword [rsp + 24], 0
.jlp:
    mov     eax, [rsp + 24]
    cmp     rax, [rsp + 8]
    jae     .next_row
    BATCH_SELECT_J_QX
    mov     rax, [rsp + 16]
    lea     r8, [rax + r15]             ; s_cur
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx
    xor     r9d, r9d
    test    r13, r13
    jz      .chk_tail
    cmp     qword [rsp + 32], 0
    jne     .blk4_f16
.blk4_f32:
    vmovups    xmm12, [r8 + r9]
    vmulps     xmm12, xmm12, [rbp + r9]
    vinsertf128 ymm12, ymm12, xmm12, 1
    INT8_1ROW_4BLK
    add     rbx, 128
    add     r9, 16
    cmp     rbx, r13
    jb      .blk4_f32
    jmp     .chk_tail
.blk4_f16:
    vmovq      xmm12, qword [r8 + r9]
    vcvtph2ps  xmm12, xmm12
    vmulps     xmm12, xmm12, [rbp + r9*2]
    vinsertf128 ymm12, ymm12, xmm12, 1
    INT8_1ROW_4BLK
    add     rbx, 128
    add     r9, 8
    cmp     rbx, r13
    jb      .blk4_f16
.chk_tail:
    cmp     qword [rsp + 32], 0
    jne     .tail_f16
.tail_f32:
    cmp     rbx, r15
    jae     .red
    vmovdqa    ymm4, [r11 + rbx]
    vpabsb     ymm5, ymm4
    vmovdqu    ymm6, [rax + rbx]
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    vmovss     xmm8, [r8 + r9]
    vmulss     xmm8, xmm8, [rbp + r9]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm0, ymm6, ymm8
    add     rbx, 32
    add     r9, 4
    jmp     .tail_f32
.tail_f16:
    cmp     rbx, r15
    jae     .red
    vmovdqa    ymm4, [r11 + rbx]
    vpabsb     ymm5, ymm4
    vmovdqu    ymm6, [rax + rbx]
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    movzx      ecx, word [r8 + r9]
    vmovd      xmm8, ecx
    vcvtph2ps  xmm8, xmm8
    vmulss     xmm8, xmm8, [rbp + r9*2]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm0, ymm6, ymm8
    add     rbx, 32
    add     r9, 2
    jmp     .tail_f16
.red:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
    vmovss  [rdx], xmm0
    inc     qword [rsp + 24]
    jmp     .jlp
.next_row:
    add     qword [rsp + 0], 4
    mov     [rsp + 16], r12
    dec     qword [rsp + 40]
    jnz     .row
    BATCH_EPILOGUE

; ============================================================================
; Q4_0 batched range
; ============================================================================
matmul_q4_0_range_batch:
    BATCH_PRELUDE
    vpbroadcastw ymm15, [rel q8_one16]
    vpbroadcastb ymm14, [rel q4_mask0f]
    vpbroadcastb ymm13, [rel q4_eight]
    mov     r15, rcx                    ; K
    mov     r13, rcx
    and     r13, -128                   ; K_128
    mov     r14, rcx
    shr     r14, 4
    mov     rax, rcx
    shr     rax, 1
    add     r14, rax                    ; row_stride = K/2 + K/16
    mov     [rsp + 32], rax             ; K/2
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi
    mov     [rsp + 16], rax

.row:
    mov     rax, [rsp + 16]
    lea     r12, [rax + r14]
    mov     qword [rsp + 24], 0
.jlp:
    mov     eax, [rsp + 24]
    cmp     rax, [rsp + 8]
    jae     .next_row
    BATCH_SELECT_J_QX
    mov     rax, [rsp + 16]
    mov     rcx, [rsp + 32]             ; K/2
    lea     r8,  [rax + rcx]
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx
    xor     r9d, r9d
    xor     r10d, r10d
    test    r13, r13
    jz      .tail
.blk4:
    Q8_PREFETCH [r8 + r10]
    vmovq      xmm12, qword [r8 + r9]
    vcvtph2ps  xmm12, xmm12
    vmulps     xmm12, xmm12, [rbp + r9*2]
    vinsertf128 ymm12, ymm12, xmm12, 1
    Q4_GROUP r10, rbx, 0x00, 0x55, ymm0, ymm1
    Q4_GROUP r10 + 32, rbx + 64, 0xAA, 0xFF, ymm2, ymm3
    add     rbx, 128
    add     r9, 8
    add     r10, 64
    cmp     rbx, r13
    jb      .blk4
.tail:
    cmp     rbx, r15
    jae     .red
    vmovd      xmm12, dword [r8 + r9]
    vcvtph2ps  xmm12, xmm12
    vmovsd     xmm9, qword [rbp + r9*2]
    vmulps     xmm12, xmm12, xmm9
    vinsertf128 ymm12, ymm12, xmm12, 1
    Q4_GROUP r10, rbx, 0x00, 0x55, ymm0, ymm1
    add     rbx, 64
    add     r9, 4
    add     r10, 32
    jmp     .tail
.red:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
    vmovss  [rdx], xmm0
    inc     qword [rsp + 24]
    jmp     .jlp
.next_row:
    add     qword [rsp + 0], 4
    mov     [rsp + 16], r12
    dec     qword [rsp + 40]
    jnz     .row
    BATCH_EPILOGUE


; Dispatch for matmul_q8_0_range when g_wq4 != 0: 1 = Q4_0, 2 = Q4_K
matmul_q4_dispatch:
    cmp     dword [rel g_wq4], 2
    je      matmul_q4k_range
    jmp     matmul_q4_0_range

%include "matmul_tile.asm"

%else
; ----------------------------------------------------------------------------
; void matmul_q8_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; FAST_Q8=0 (legacy): 4-row unrolled AVX2 + FMA Q8_0 x FP32 matmul.
; Full FP32 activations (zero activation quantization noise).
; Auto-detects v1 FP32 scales vs v2 FP16 scales via g_fp16_scales.
; ----------------------------------------------------------------------------
matmul_q8_0_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 48
    ; [rsp + 0]  = out_ptr
    ; [rsp + 8]  = rows_left (r1 - r0)
    ; [rsp + 16] = row_stride
    ; [rsp + 24] = stride4
    ; [rsp + 32] = base_w_cur
    ; [rsp + 40] = is_fp16 (0 or 1)

    mov     rax, r9
    sub     rax, r8                     ; rows_left = r1 - r0
    jle     .exit
    mov     [rsp + 8], rax

    mov     ebp, [rel g_fp16_scales]
    mov     [rsp + 40], rbp

    ; row_stride = K + (K >> (is_fp16 ? 4 : 3))
    mov     rbx, rcx
    test    ebp, ebp
    jnz     .stride_f16
    shr     rbx, 3
    jmp     .stride_done
.stride_f16:
    shr     rbx, 4
.stride_done:
    add     rbx, rcx
    mov     [rsp + 16], rbx
    lea     rax, [rbx * 4]
    mov     [rsp + 24], rax

    lea     rdx, [rdx + r8 * 4]
    mov     [rsp + 0], rdx

    mov     rax, r8
    imul    rax, rbx
    add     rdi, rax
    mov     [rsp + 32], rdi

    mov     r11, rsi                    ; x_ptr (float*)
    mov     r15, rcx                    ; K

.row4_lp:
    cmp     qword [rsp + 8], 4
    jb      .row1_check

    mov     rax, [rsp + 32]             ; w0
    mov     rbx, [rsp + 16]             ; row_stride
    lea     rcx, [rax + rbx]            ; w1
    lea     rdx, [rcx + rbx]            ; w2
    lea     rsi, [rdx + rbx]            ; w3

    lea     rdi, [rax + r15]            ; s0
    lea     r8,  [rcx + r15]            ; s1
    lea     r9,  [rdx + r15]            ; s2
    lea     r10, [rsi + r15]            ; s3

    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3

    xor     r12d, r12d                  ; b_x = 0, 128, ...
    xor     r13d, r13d                  ; b_q = 0, 32,  ...
    xor     r14d, r14d                  ; b_idx = 0, 1, 2, ... (block index)
    mov     ebp, [rsp + 40]             ; is_fp16

.blk4_lp:
    vmovups ymm4, [r11 + r12]
    vmovups ymm5, [r11 + r12 + 32]
    vmovups ymm6, [r11 + r12 + 64]
    vmovups ymm7, [r11 + r12 + 96]

    ; --- Interleaved Rows 0 & 1 ---
    vpmovsxbd ymm8,  qword [rax + r13]
    vpmovsxbd ymm12, qword [rcx + r13]
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm12, ymm12
    vmulps    ymm8,  ymm8,  ymm4
    vmulps    ymm12, ymm12, ymm4

    vpmovsxbd ymm9,  qword [rax + r13 + 8]
    vpmovsxbd ymm13, qword [rcx + r13 + 8]
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm13, ymm13
    vfmadd231ps ymm8,  ymm9,  ymm5
    vfmadd231ps ymm12, ymm13, ymm5

    vpmovsxbd ymm10, qword [rax + r13 + 16]
    vpmovsxbd ymm14, qword [rcx + r13 + 16]
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm14, ymm14
    vfmadd231ps ymm8,  ymm10, ymm6
    vfmadd231ps ymm12, ymm14, ymm6

    vpmovsxbd ymm11, qword [rax + r13 + 24]
    vpmovsxbd ymm15, qword [rcx + r13 + 24]
    vcvtdq2ps ymm11, ymm11
    vcvtdq2ps ymm15, ymm15
    vfmadd231ps ymm8,  ymm11, ymm7
    vfmadd231ps ymm12, ymm15, ymm7

    test    ebp, ebp
    jnz     .s01_f16
    vbroadcastss ymm9,  dword [rdi + r14*4]
    vbroadcastss ymm13, dword [r8 + r14*4]
    jmp     .s01_ok
.s01_f16:
    movzx   ebx, word [rdi + r14*2]
    vmovd   xmm9, ebx
    vcvtph2ps xmm9, xmm9
    vbroadcastss ymm9, xmm9
    movzx   ebx, word [r8 + r14*2]
    vmovd   xmm13, ebx
    vcvtph2ps xmm13, xmm13
    vbroadcastss ymm13, xmm13
.s01_ok:
    vfmadd231ps ymm0, ymm8,  ymm9
    vfmadd231ps ymm1, ymm12, ymm13

    ; --- Interleaved Rows 2 & 3 ---
    vpmovsxbd ymm8,  qword [rdx + r13]
    vpmovsxbd ymm12, qword [rsi + r13]
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm12, ymm12
    vmulps    ymm8,  ymm8,  ymm4
    vmulps    ymm12, ymm12, ymm4

    vpmovsxbd ymm9,  qword [rdx + r13 + 8]
    vpmovsxbd ymm13, qword [rsi + r13 + 8]
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm13, ymm13
    vfmadd231ps ymm8,  ymm9,  ymm5
    vfmadd231ps ymm12, ymm13, ymm5

    vpmovsxbd ymm10, qword [rdx + r13 + 16]
    vpmovsxbd ymm14, qword [rsi + r13 + 16]
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm14, ymm14
    vfmadd231ps ymm8,  ymm10, ymm6
    vfmadd231ps ymm12, ymm14, ymm6

    vpmovsxbd ymm11, qword [rdx + r13 + 24]
    vpmovsxbd ymm15, qword [rsi + r13 + 24]
    vcvtdq2ps ymm11, ymm11
    vcvtdq2ps ymm15, ymm15
    vfmadd231ps ymm8,  ymm11, ymm7
    vfmadd231ps ymm12, ymm15, ymm7

    test    ebp, ebp
    jnz     .s23_f16
    vbroadcastss ymm9,  dword [r9 + r14*4]
    vbroadcastss ymm13, dword [r10 + r14*4]
    jmp     .s23_ok
.s23_f16:
    movzx   ebx, word [r9 + r14*2]
    vmovd   xmm9, ebx
    vcvtph2ps xmm9, xmm9
    vbroadcastss ymm9, xmm9
    movzx   ebx, word [r10 + r14*2]
    vmovd   xmm13, ebx
    vcvtph2ps xmm13, xmm13
    vbroadcastss ymm13, xmm13
.s23_ok:
    vfmadd231ps ymm2, ymm8,  ymm9
    vfmadd231ps ymm3, ymm12, ymm13

    add     r12, 128
    add     r13, 32
    inc     r14
    cmp     r13, r15
    jb      .blk4_lp

    vhaddps ymm0, ymm0, ymm1
    vhaddps ymm2, ymm2, ymm3
    vhaddps ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1

    mov     rax, [rsp + 0]
    vmovups [rax], xmm0
    add     rax, 16
    mov     [rsp + 0], rax

    mov     rax, [rsp + 24]
    add     [rsp + 32], rax
    sub     qword [rsp + 8], 4
    jmp     .row4_lp

.row1_check:
    cmp     qword [rsp + 8], 0
    je      .exit
.row1_lp:
    mov     rax, [rsp + 32]
    lea     rdi, [rax + r15]
    vxorps  ymm0, ymm0, ymm0
    xor     r12d, r12d
    xor     r13d, r13d
    xor     r14d, r14d
    mov     ebp, [rsp + 40]
.blk1_lp:
    vpmovsxbd ymm8,  qword [rax + r13]
    vpmovsxbd ymm9,  qword [rax + r13 + 8]
    vpmovsxbd ymm10, qword [rax + r13 + 16]
    vpmovsxbd ymm11, qword [rax + r13 + 24]
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm11, ymm11
    vmulps    ymm8,  ymm8,  [r11 + r12]
    vfmadd231ps ymm8, ymm9,  [r11 + r12 + 32]
    vfmadd231ps ymm8, ymm10, [r11 + r12 + 64]
    vfmadd231ps ymm8, ymm11, [r11 + r12 + 96]
    test    ebp, ebp
    jnz     .s1_f16
    vbroadcastss ymm12, dword [rdi + r14*4]
    jmp     .s1_ok
.s1_f16:
    movzx   ebx, word [rdi + r14*2]
    vmovd   xmm12, ebx
    vcvtph2ps xmm12, xmm12
    vbroadcastss ymm12, xmm12
.s1_ok:
    vfmadd231ps ymm0, ymm8, ymm12

    add     r12, 128
    add     r13, 32
    inc     r14
    cmp     r13, r15
    jb      .blk1_lp

    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
    mov     rax, [rsp + 0]
    vmovss  [rax], xmm0
    add     rax, 4
    mov     [rsp + 0], rax
    mov     rax, [rsp + 16]
    add     [rsp + 32], rax
    dec     qword [rsp + 8]
    jnz     .row1_lp

.exit:
    add     rsp, 48
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; ----------------------------------------------------------------------------
; float dot_f32_avx2(const float *a, const float *b, uint64 n) -> xmm0
; rdi = a, rsi = b, rdx = n (multiple of 32, e.g. head_dim = 128)
; ----------------------------------------------------------------------------
dot_f32_avx2:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    shl     rdx, 2
    xor     eax, eax
.lp:
    cmp     rax, rdx
    jae     .red
    vmovups ymm4, [rdi + rax]
    vmovups ymm5, [rdi + rax + 32]
    vmovups ymm6, [rdi + rax + 64]
    vmovups ymm7, [rdi + rax + 96]
    vfmadd231ps ymm0, ymm4, [rsi + rax]
    vfmadd231ps ymm1, ymm5, [rsi + rax + 32]
    vfmadd231ps ymm2, ymm6, [rsi + rax + 64]
    vfmadd231ps ymm3, ymm7, [rsi + rax + 96]
    add     rax, 128
    jmp     .lp
.red:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    ret

; ----------------------------------------------------------------------------
; void saxpy_f32_avx2(float *dst, const float *src, uint64 n, float alpha)
; rdi = dst, rsi = src, rdx = n (multiple of 32, e.g. head_dim = 128), xmm0 = alpha
; dst[i] += alpha * src[i]
; ----------------------------------------------------------------------------
saxpy_f32_avx2:
    vbroadcastss ymm0, xmm0
    shl     rdx, 2
    xor     eax, eax
.lp:
    cmp     rax, rdx
    jae     .done
    vmovups ymm1, [rdi + rax]
    vmovups ymm2, [rdi + rax + 32]
    vmovups ymm3, [rdi + rax + 64]
    vmovups ymm4, [rdi + rax + 96]
    vfmadd231ps ymm1, ymm0, [rsi + rax]
    vfmadd231ps ymm2, ymm0, [rsi + rax + 32]
    vfmadd231ps ymm3, ymm0, [rsi + rax + 64]
    vfmadd231ps ymm4, ymm0, [rsi + rax + 96]
    vmovups [rdi + rax], ymm1
    vmovups [rdi + rax + 32], ymm2
    vmovups [rdi + rax + 64], ymm3
    vmovups [rdi + rax + 96], ymm4
    add     rax, 128
    jmp     .lp
.done:
    ret


; ----------------------------------------------------------------------------
; void quantize_vec_q8(const float *x, int8 *q, float *scale, uint64 n)
; rdi = x, rsi = q, rdx = &scale, rcx = n (multiple of 32, typically head_dim=128)
; One fp32 scale for the whole vector: scale = max_abs / 127, q[i] = round(x[i]/scale)
; clamped to [-127, 127]. A zero vector stores scale=0 and all-zero codes.
; ----------------------------------------------------------------------------
quantize_vec_q8:
    push    rbx
    mov     r8, rdx                     ; &scale
    mov     r9, rcx                     ; n
    vpbroadcastd ymm15, [rel kv8_abs_mask]

    ; ymm0 = element-wise max_abs
    vxorps  ymm0, ymm0, ymm0
    xor     eax, eax
    lea     rdx, [r9 * 4]
.amax_lp:
    cmp     rax, rdx
    jae     .amax_red
    vmovups ymm1, [rdi + rax]
    vandps  ymm1, ymm1, ymm15
    vmaxps  ymm0, ymm0, ymm1
    add     rax, 32
    jmp     .amax_lp

.amax_red:
    vextractf128 xmm1, ymm0, 1
    vmaxps  xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 0x0E
    vmaxps  xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 0x01
    vmaxss  xmm0, xmm0, xmm1            ; xmm0 = max_abs

    vmulss  xmm2, xmm0, [rel kv8_inv_127] ; scale
    vmovss  [r8], xmm2

    vxorps  xmm3, xmm3, xmm3
    vucomiss xmm0, xmm3
    jbe     .zero_all
    vmovss  xmm3, [rel kv8_f127]
    vdivss  xmm3, xmm3, xmm0            ; inv_scale
    vbroadcastss ymm3, xmm3
    vmovdqa ymm14, [rel kv8_pack_perm]
    vpbroadcastb ymm13, [rel kv8_min_i8]

    xor     eax, eax                    ; float byte offset
    xor     ebx, ebx                    ; int8 offset
    shl     r9, 2                       ; n * 4
.q_lp:
    cmp     rax, r9
    jae     .done
    vmovups ymm0, [rdi + rax]
    vmovups ymm1, [rdi + rax + 32]
    vmovups ymm2, [rdi + rax + 64]
    vmovups ymm4, [rdi + rax + 96]
    vmulps  ymm0, ymm0, ymm3
    vmulps  ymm1, ymm1, ymm3
    vmulps  ymm2, ymm2, ymm3
    vmulps  ymm4, ymm4, ymm3
    vcvtps2dq ymm0, ymm0
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm4, ymm4
    vpackssdw ymm0, ymm0, ymm1
    vpackssdw ymm2, ymm2, ymm4
    vpacksswb ymm0, ymm0, ymm2
    vpermd  ymm0, ymm14, ymm0
    vpmaxsb ymm0, ymm0, ymm13
    vmovdqu [rsi + rbx], ymm0
    add     rax, 128
    add     rbx, 32
    jmp     .q_lp

.zero_all:
    vxorps  ymm0, ymm0, ymm0
    xor     eax, eax
.z_lp:
    cmp     rax, r9
    jae     .done
    vmovdqu [rsi + rax], ymm0
    add     rax, 32
    jmp     .z_lp

.done:
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; float dot_f32_i8_avx2(const float *a, const int8 *b, uint64 n) -> xmm0
; rdi = a (f32), rsi = b (i8), rdx = n (multiple of 32)
; Returns sum_i a[i] * (float)b[i].  Caller multiplies by the Q8 scale.
; ----------------------------------------------------------------------------
dot_f32_i8_avx2:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     eax, eax
    xor     ecx, ecx                    ; i8 offset
.lp:
    cmp     rax, rdx
    jae     .red
    vpmovsxbd ymm4, qword [rsi + rcx]
    vpmovsxbd ymm5, qword [rsi + rcx + 8]
    vpmovsxbd ymm6, qword [rsi + rcx + 16]
    vpmovsxbd ymm7, qword [rsi + rcx + 24]
    vcvtdq2ps ymm4, ymm4
    vcvtdq2ps ymm5, ymm5
    vcvtdq2ps ymm6, ymm6
    vcvtdq2ps ymm7, ymm7
    vfmadd231ps ymm0, ymm4, [rdi + rax*4]
    vfmadd231ps ymm1, ymm5, [rdi + rax*4 + 32]
    vfmadd231ps ymm2, ymm6, [rdi + rax*4 + 64]
    vfmadd231ps ymm3, ymm7, [rdi + rax*4 + 96]
    add     rax, 32
    add     rcx, 32
    jmp     .lp
.red:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    ret

; ----------------------------------------------------------------------------
; void saxpy_i8_f32_avx2(float *dst, const int8 *src, uint64 n, float alpha)
; rdi = dst, rsi = src (i8), rdx = n (multiple of 32), xmm0 = alpha
; dst[i] += alpha * (float)src[i]
; ----------------------------------------------------------------------------
saxpy_i8_f32_avx2:
    vbroadcastss ymm0, xmm0
    xor     eax, eax
    xor     ecx, ecx
.lp:
    cmp     rax, rdx
    jae     .done
    vpmovsxbd ymm1, qword [rsi + rcx]
    vpmovsxbd ymm2, qword [rsi + rcx + 8]
    vpmovsxbd ymm3, qword [rsi + rcx + 16]
    vpmovsxbd ymm4, qword [rsi + rcx + 24]
    vcvtdq2ps ymm1, ymm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vcvtdq2ps ymm4, ymm4
    vmulps  ymm1, ymm1, ymm0
    vmulps  ymm2, ymm2, ymm0
    vmulps  ymm3, ymm3, ymm0
    vmulps  ymm4, ymm4, ymm0
    vaddps  ymm1, ymm1, [rdi + rax*4]
    vaddps  ymm2, ymm2, [rdi + rax*4 + 32]
    vaddps  ymm3, ymm3, [rdi + rax*4 + 64]
    vaddps  ymm4, ymm4, [rdi + rax*4 + 96]
    vmovups [rdi + rax*4], ymm1
    vmovups [rdi + rax*4 + 32], ymm2
    vmovups [rdi + rax*4 + 64], ymm3
    vmovups [rdi + rax*4 + 96], ymm4
    add     rax, 32
    add     rcx, 32
    jmp     .lp
.done:
    ret


section .rodata
align 32
kv8_pack_perm: dd 0, 4, 1, 5, 2, 6, 3, 7
kv8_abs_mask:  dd 0x7FFFFFFF
kv8_f127:      dd 127.0
kv8_inv_127:   dd 0.007874015748031496       ; 1.0f / 127.0f
kv8_min_i8:    db -127

%if FAST_Q8
section .rodata
align 32
q8_pack_perm: dd 0, 4, 1, 5, 2, 6, 3, 7
q8_abs_mask:  dd 0x7FFFFFFF
q8_f127:      dd 127.0
q8_inv_127:   dd 0.007874015748031496       ; 1.0f / 127.0f
q8_one16:     dw 1
q8_min_i8:    db -127
q4_mask0f:    db 0x0F
q4_eight:     db 8
q8_one8:      db 1
align 32
q4k_sh_sc:    dd 0, 2, 4, 6, 8, 10, 12, 14
q4k_sh_m:     dd 16, 18, 20, 22, 24, 26, 28, 30
q4k_dw3:      times 8 dd 3
%endif

section .data
align 8
%if FAST_Q8
q8_xq_ptr:    dq q8_xq                  ; writable; tests and batch kernels
q8_xs_ptr:    dq q8_xs
q8_xsum_ptr:  dq q8_xsum
%endif
g_batch_n:          dd 0                ; 0 or 1 = single-x path
g_batch_pad:        dd 0
g_batch_out_stride: dq 0
g_batch_xq_base:    dq 0
g_batch_xs_base:    dq 0
g_batch_xsum_base:  dq 0
g_batch_xq_stride:  dq 0
g_batch_xs_stride:  dq 0

section .bss
alignb 64
g_fp16_scales: resd 1
g_wq4:        resd 1                    ; 0 = Q8_0, 1 = Q4_0, 2 = Q4_K (FAST_Q8 only)
%if FAST_Q8
alignb 64
q8_xq:        resb Q8_MAX_K * MATMUL_TILE_MAX
alignb 64
q8_xs:        resb Q8_XS_STRIDE * MATMUL_TILE_MAX
alignb 64
q8_xsum:      resb Q8_XS_STRIDE * MATMUL_TILE_MAX
alignb 8
g_tile_n:         resd 1
                  resd 1
g_tile_ostride:   resq 1
g_tile_xstride:   resq 1
; Packed quantized activations for a speculative verify tile (n <= 8)
alignb 64
q8_xq_batch:   resb 8 * Q8_MAX_K
alignb 64
q8_xs_batch:   resb 8 * (Q8_MAX_K / 32) * 4
alignb 64
q8_xsum_batch: resb 8 * (Q8_MAX_K / 32) * 4
%endif
