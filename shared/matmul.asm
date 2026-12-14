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
;                        Batched prefill runs q8r_vnni_range instead on CPUs
;                        with AVX-512 VNNI (detected at run time, same bytes).
;   FAST_Q8=0 (legacy) : Q8_0 x FP32 AVX2+FMA exact FP32-activation matmul,
;                        auto-detects v1 (fp32) and v2 (fp16) scales.
;   AVX1=1             : FAST_Q8=1 kernel on AVX + VEX-128 SSSE3/SSE4.1 only
;                        (Sandy/Ivy Bridge): two 16-byte halves per Q8_0
;                        block, separate mul+add, software fp16 scales.
;
; Q4_0 weights (.asmbin v4, FAST_Q8=1 only), block size = 32, fp16 scales:
;     row_stride = K/2 + (K / 32) * 2 = (K >> 1) + (K >> 4) bytes
;     [row + 0 .. row + K/2 - 1]       : packed 4-bit codes, 64-weight groups
;     [row + K/2 .. row + row_stride-1]: K/32 fp16 block scales
;   Group g (32 bytes) holds weights 64g .. 64g+63: byte j has weight 64g+j in
;   its low nibble and weight 64g+32+j in its high nibble, so ONE 32-byte load
;   + vpand / vpsrlw+vpand yields two whole Q8-ordered blocks (no shuffles).
;   Code c in [0, 15] decodes to w = (c - 8) * d (symmetric, like llama.cpp
;   Q4_0). K must be a multiple of 64.
;   Q4_K (asm layout, wtype 2): same packed codes, unsigned q in [0, 15] with
;   256-weight super-blocks (fp16 d/dmin + 6-bit per-32 scales/mins). Same row
;   stride, K must be a multiple of 256. Q4_K is only available with AVX2.
;   matmul_q8_0_range dispatches by matmul_set_wq4, set before waking workers.
;
; Q1_0 weights (.asmbin v4, Phase 1 AVX2 FAST_Q8=1):
;   Each 128-weight block is [FP16 d][16 sign bytes], in GGML order. Bit j
;   (LSB first) selects +d if set or -d otherwise. No padding between blocks.
;
; Functions:
;   matmul_set_fp16   : (uint64 is_fp16)
;   matmul_set_wq4    : (uint64 wtype)            [FAST_Q8=1]
;   dequant_row_q4_0  : (const void *row_ptr, float *out, uint64 K) [FAST_Q8=1]
;   matmul_q4_0_range : same args as matmul_q8_0_range [FAST_Q8=1]
;   quantize_x_q8_0   : (const float *x, uint64 K)  [FAST_Q8=1]
;   dequant_row_q8_0  : (const void *row_ptr, float *out, uint64 K)
;   matmul_q8_0_range : (const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
;   dot_f32_avx2      : (const float *a, const float *b, uint64 n) -> xmm0
;   saxpy_f32_avx2    : (float *dst, const float *src, uint64 n, float alpha)
; ============================================================================

bits 64
default rel

%ifndef FAST_Q8
%define FAST_Q8 1
%endif

%include "isa.inc"


%ifndef Q8_VNNI
%define Q8_VNNI 1                       ; 0: never the AVX-512 VNNI batched kernel
%endif

%ifndef Q8_PREFETCH
%define Q8_PREFETCH prefetcht0
%endif

%define Q8_MAX_K MODEL_MAX_K           ; constants.inc (included below)

; Batched prefill activations: PREFILL_BATCH_MAX tokens x K <= PREFILL_MAX_K,
; slot strides Q8B_XQ_STRIDE / Q8B_XS_STRIDE (constants.inc).
%include "constants.inc"
%define Q8B_MAX_N     PREFILL_BATCH_MAX
%if (Q8B_MAX_N % 16) != 0
%error "q8r_vnni_range loads 16 token slots at a time: Q8B_MAX_N must be a multiple of 16"
%endif

section .text

global matmul_set_fp16
%if FAST_Q8
global quantize_x_q8_0
global matmul_set_wq4
global dequant_row_q4_0
global matmul_q4_0_range
global q8_xq_ptr
global q8_xs_ptr
%if !AVX1
global q8_xsum_ptr
global matmul_q4k_range
%endif
%ifdef Q1_CPU
global dequant_row_q1_0
%endif
global quantize_x_q8_0_to
global quantize_x_q8_0_to_xs
%ifndef QWEN35
global matmul_q8_0_batch_range
global q8b_xq
global q8b_xs
global q8b_xc
%if !AVX1
global q8b_xsum
%endif
%endif
%endif
global dequant_row_q8_0
global matmul_q8_0_range
global matmul_q8_0_range_any
global q8b_n
global q8b_out_stride
global dot_f32_avx2
global saxpy_f32_avx2

; ----------------------------------------------------------------------------
; void matmul_set_fp16(uint64 is_fp16)
; rdi = 0 for v1 FP32 scales, non-zero for v2 FP16 scales
; ----------------------------------------------------------------------------
matmul_set_fp16:
    xor     eax, eax
    test    rdi, rdi
    setnz   al
    mov     [rel g_fp16_scales], eax
%if FAST_Q8 && !AVX1
%ifndef QWEN35
    ; g_q8vnni = 1 when the CPU and OS give AVX-512 F/DQ/BW/VL + VNNI
    push    rbx
    xor     r8d, r8d
    xor     eax, eax
    cpuid
    cmp     eax, 7
    jb      .vnni_set
    mov     eax, 1
    cpuid
    test    ecx, 1 << 27                ; OSXSAVE
    jz      .vnni_set
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    and     ebx, 0xC0030000             ; AVX512F(16) DQ(17) BW(30) VL(31)
    cmp     ebx, 0xC0030000
    jne     .vnni_set
    test    ecx, 1 << 11                ; AVX512_VNNI
    jz      .vnni_set
    xor     ecx, ecx
    xgetbv
    and     eax, 0xE6                   ; SSE, AVX, opmask, ZMM_Hi256, Hi16_ZMM
    cmp     eax, 0xE6
    jne     .vnni_set
    mov     r8d, Q8_VNNI
.vnni_set:
    mov     [rel g_q8vnni], r8d
    pop     rbx
%endif
%endif
    ret

%if FAST_Q8
; ----------------------------------------------------------------------------
; void matmul_set_wq4(uint64 wtype)
; rdi = 0 for Q8_0, 1 for Q4_0, 2 for Q4_K (AVX2), 3 for Q1_0 (Q1_CPU).
; Applies to the following matmul_q8_0_range calls on every core.
; ----------------------------------------------------------------------------
matmul_set_wq4:
    mov     [rel g_wtype], edi
    ret
%endif

; ----------------------------------------------------------------------------
; void dequant_row_q8_0(const void *row_ptr, float *out, uint64 K)
; rdi = row_ptr, rsi = out, rdx = K (multiple of 32)
; Auto-detects v1 FP32 vs v2 FP16 scales via g_fp16_scales.
; ----------------------------------------------------------------------------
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
    CVTPH2PS4 xmm4, xmm5
    VBROADCASTSS_R ymm4, xmm4
.sc_ok:
    mov     r9, rax
    shl     r9, 5                       ; b * 32 (q offset)
    mov     r10, rax
    shl     r10, 7                      ; b * 128 (out offset)

%if AVX1
%assign i 0
%rep 4
    vpmovsxbd xmm %+ i, dword [rdi + r9 + i*8]
    vpmovsxbd xmm5, dword [rdi + r9 + i*8 + 4]
    vinsertf128 ymm %+ i, ymm %+ i, xmm5, 1
%assign i i+1
%endrep
%else
    vpmovsxbd ymm0, qword [rdi + r9]
    vpmovsxbd ymm1, qword [rdi + r9 + 8]
    vpmovsxbd ymm2, qword [rdi + r9 + 16]
    vpmovsxbd ymm3, qword [rdi + r9 + 24]
%endif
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
    lea     rdx, [rel q8_xq]
    lea     rcx, [rel q8_xs]
    xor     r8d, r8d
    ; fall through
; void quantize_x_q8_0_to(const float *x, uint64 K, int8 *dst_q, float *dst_s,
;                         int32 *dst_c)
; Same as quantize_x_q8_0 but into caller-provided buffers (dst_q 32B aligned).
; dst_c (may be 0): per block -128 * the sum of its codes (q8r_vnni_range).
; The Q4_K min-term sums go to the 1-token q8_xsum (AVX2).
; void quantize_x_q8_0_to_xs(..., int32 *dst_c, float *dst_xsum)
; The same, with the Q4_K sums (per block xs * the sum of its codes) in
; dst_xsum: one slot per batch token for matmul_q4k_batch_tiled. On AVX1
; builds dst_xsum is ignored.
quantize_x_q8_0_to:
%if !AVX1
    lea     r11, [rel q8_xsum]
    jmp     ..@q8q_body
%endif
quantize_x_q8_0_to_xs:
%if !AVX1
    mov     r11, r9                     ; dst_xsum
%endif
..@q8q_body:
    mov     r9, rdx
    mov     r10, rcx
    mov     rcx, rsi
    shr     rcx, 5                      ; nb = K / 32
    mov     rsi, r8                     ; dst_c

%if AVX1
    vbroadcastss ymm12, [rel q8_abs_mask]
%else
    vpbroadcastd ymm12, [rel q8_abs_mask]
%endif
    vmovss  xmm13, [rel q8_inv_127]
    vmovss  xmm14, [rel q8_f127]
    vxorps  xmm15, xmm15, xmm15
%if AVX1
    vmovdqa xmm10, [rel q8_min_i8x16]
%else
    vmovdqa ymm11, [rel q8_pack_perm]
    vpbroadcastb ymm10, [rel q8_min_i8]
    vpbroadcastb ymm9, [rel q8_one8]
    vpbroadcastw ymm8, [rel q8_one16]  ; r11 = xsum destination (set above)
%endif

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
    VBROADCASTSS_R ymm6, xmm6

    vmulps  ymm0, ymm0, ymm6
    vmulps  ymm1, ymm1, ymm6
    vmulps  ymm2, ymm2, ymm6
    vmulps  ymm3, ymm3, ymm6

    vcvtps2dq ymm0, ymm0
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3

%if AVX1
    ; 128-bit packs keep linear order, no cross-lane permute needed
    vextractf128 xmm4, ymm0, 1
    vextractf128 xmm5, ymm1, 1
    vextractf128 xmm6, ymm2, 1
    vextractf128 xmm7, ymm3, 1
    vpackssdw xmm0, xmm0, xmm4          ; [0..7]
    vpackssdw xmm1, xmm1, xmm5          ; [8..15]
    vpackssdw xmm2, xmm2, xmm6          ; [16..23]
    vpackssdw xmm3, xmm3, xmm7          ; [24..31]
    vpacksswb xmm0, xmm0, xmm1          ; [0..15]
    vpacksswb xmm2, xmm2, xmm3          ; [16..31]
    vpmaxsb xmm0, xmm0, xmm10           ; clamp >= -127
    vpmaxsb xmm2, xmm2, xmm10
    vmovdqa [r9 + rdx], xmm0
    vmovdqa [r9 + rdx + 16], xmm2
%else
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
    test       rsi, rsi
    jz         .qnoc
    vpslld     xmm2, xmm1, 7
    vpxor      xmm3, xmm3, xmm3
    vpsubd     xmm2, xmm3, xmm2
    vmovd      [rsi + rax*4], xmm2      ; dst_c[b] = -128 * sum
.qnoc:
    vcvtdq2ps  xmm1, xmm1
    vmulss     xmm1, xmm1, xmm5
    vmovss     [r11 + rax*4], xmm1
%endif

    add     r8, 128
    add     rdx, 32
    inc     rax
    jmp     .qlp
.qdone:
    ret

;   AVX1 variant: one Q8_0 block (32 B) as two 16-byte halves.
;   %1 = byte offset of the block, %2 = vpermilps imm selecting its scale
;   from xmm12, %3 = xmm accumulator, %4..%7 = xmm scratch.
;   Both halves are summed in int32 (exact) before the single fp32 scale.
%macro INT8_BLK_AVX1 7
    vmovdqa    %4, [r11 + rbx + %1]          ; x int8 [0..15]
    vmovdqa    %5, [r11 + rbx + %1 + 16]     ; x int8 [16..31]
    vmovdqu    %6, [rax + rbx + %1]          ; w int8 [0..15]
    vmovdqu    %7, [rax + rbx + %1 + 16]     ; w int8 [16..31]
    vpsignb    %6, %6, %4                    ; w * sign(x)
    vpsignb    %7, %7, %5
    vpabsb     %4, %4                        ; |x|
    vpabsb     %5, %5
    vpmaddubsw %6, %4, %6
    vpmaddubsw %7, %5, %7
    vpmaddwd   %6, %6, xmm15
    vpmaddwd   %7, %7, xmm15
    vpaddd     %6, %6, %7
    vcvtdq2ps  %6, %6
    vpermilps  %4, xmm12, %2
    vmulps     %6, %6, %4
    vaddps     %3, %3, %6
%endmacro

%macro INT8_1ROW_4BLK_AVX1 0
    Q8_PREFETCH [r8 + rbx]
    Q8_PREFETCH [r8 + rbx + 64]
    INT8_BLK_AVX1 0,  0x00, xmm0, xmm4, xmm5, xmm6, xmm7
    INT8_BLK_AVX1 32, 0x55, xmm1, xmm8, xmm9, xmm10, xmm11
    INT8_BLK_AVX1 64, 0xAA, xmm2, xmm4, xmm5, xmm6, xmm7
    INT8_BLK_AVX1 96, 0xFF, xmm3, xmm8, xmm9, xmm10, xmm11
%endmacro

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

; Macros: full dot product of one weight row with one quantized activation
; vector -> xmm0 (scalar). Shared by matmul_q8_0_range (1 token) and
; matmul_q8_0_batch_range (B tokens), so both execute the exact same FP
; operation sequence per (row, token) -> bit-identical results.
; In: rax = row weights, r8 = row scales, r11 = xq, rbp = xs, r13 = K & ~127,
;     r15 = K, ymm15 = 16x int16(1) (AVX1: xmm15 = 8x int16(1)).
;     Clobbers rbx, r9, ecx, ymm0..ymm13.
%macro ROWDOT_F32 0
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx                    ; b_q: 0, 128, ...
    xor     r9d, r9d                    ; b_s: 0, 16, ... (fp32 scale & xs offset)
    test    r13, r13
    jz      %%tail

align 16
%%blk4:
    vmovups    xmm12, [r8 + r9]         ; 4x fp32 scale_w
    vmulps     xmm12, xmm12, [rbp + r9] ; * 4x fp32 scale_x
%if AVX1
    INT8_1ROW_4BLK_AVX1
%else
    vinsertf128 ymm12, ymm12, xmm12, 1

    INT8_1ROW_4BLK
%endif

    add     rbx, 128
    add     r9, 16
    cmp     rbx, r13
    jb      %%blk4

%%tail:
    cmp     rbx, r15
    jae     %%red
%if AVX1
    vmovss     xmm12, [r8 + r9]
    vmulss     xmm12, xmm12, [rbp + r9]
    INT8_BLK_AVX1 0, 0x00, xmm0, xmm4, xmm5, xmm6, xmm7
%else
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
%endif
    add     rbx, 32
    add     r9, 4
    jmp     %%tail

%%red:
%if AVX1
    vaddps  xmm0, xmm0, xmm1
    vaddps  xmm2, xmm2, xmm3
    vaddps  xmm0, xmm0, xmm2
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
%else
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
%endif
%endmacro

%macro ROWDOT_F16 0
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx                    ; b_q: 0, 128, ...
    xor     r9d, r9d                    ; b_s: 0, 8, ... (fp16 scale offset; xs = r9*2)
    test    r13, r13
    jz      %%tail

align 16
%%blk4:
    vmovq      xmm12, qword [r8 + r9]   ; 4x fp16 scale_w
    CVTPH2PS4  xmm12, xmm13             ; -> 4x fp32
    vmulps     xmm12, xmm12, [rbp + r9*2] ; * 4x fp32 scale_x
%if AVX1
    INT8_1ROW_4BLK_AVX1
%else
    vinsertf128 ymm12, ymm12, xmm12, 1

    INT8_1ROW_4BLK
%endif

    add     rbx, 128
    add     r9, 8
    cmp     rbx, r13
    jb      %%blk4

%%tail:
    cmp     rbx, r15
    jae     %%red
%if AVX1
    movzx      ecx, word [r8 + r9]
    vmovd      xmm12, ecx
    CVTPH2PS4  xmm12, xmm13
    vmulss     xmm12, xmm12, [rbp + r9*2]
    INT8_BLK_AVX1 0, 0x00, xmm0, xmm4, xmm5, xmm6, xmm7
%else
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
%endif
    add     rbx, 32
    add     r9, 2
    jmp     %%tail

%%red:
%if AVX1
    vaddps  xmm0, xmm0, xmm1
    vaddps  xmm2, xmm2, xmm3
    vaddps  xmm0, xmm0, xmm2
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
%else
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vhaddps ymm0, ymm0, ymm0
    vhaddps ymm0, ymm0, ymm0
    vextractf128 xmm1, ymm0, 1
    vaddss  xmm0, xmm0, xmm1
%endif
%endmacro

; Four blocks' integer lanes in registers 0..3 -> xmm0 = [T0 T1 T2 T3].
%macro A5_SUM4 0
%if AVX1
    vphaddd xmm0, xmm0, xmm1
    vphaddd xmm2, xmm2, xmm3
    vphaddd xmm0, xmm0, xmm2
%else
    vphaddd ymm0, ymm0, ymm1
    vphaddd ymm2, ymm2, ymm3
    vphaddd ymm0, ymm0, ymm2
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm0, xmm0, xmm1
%endif
%endmacro

%macro A5_T4 0
    A5_SUM4
    vcvtdq2ps xmm0, xmm0
%endmacro

%if !AVX1
; ----------------------------------------------------------------------------
; Exact arithmetic (A5; docs/VERIFICATION.md "What exact means"): per row and
; token, one fixed sequence, so every Q8_0 kernel gives the same bytes at any
; thread count and on any machine:
;   T_b   = sum of the block's 32 products w * x, exact (integer)
;   s_b   = fl(ws_b * xs_b)
;   F[q] += float(T_b) * s_b   (fused), b = 4g + q, for whole 128-byte groups
;   t    += float(T_b) * s_b   (fused), the tail blocks in order
;   out   = ((F0 + F1) + (F2 + F3)) + t
; T_b with AVX2: |w| (u8; 128 for a weight byte -128) times x * sign(w)
; (x is never -128), vpmaddubsw (pairs <= 2 * 128 * 127, no saturation),
; vpmaddwd, then the lanes added in integer. ROWDOT_F32 / ROWDOT_F16 below
; (the 1-token and batched kernels, bare metal, Qwen3.5) are this.
; In/out as ROWDOT_*: rax = row weights, r8 = row scales, r11 = xq, rbp = xs,
; r13 = K & ~127, r15 = K, ymm15 = 16x int16(1); xmm0 = result.
; Clobbers rbx, r9, ecx, ymm0..ymm3, ymm8..ymm11.
; ----------------------------------------------------------------------------
%macro A5_BLK 2                         ; %1 = ymm acc number, %2 = byte offset
    vmovdqu    ymm9, [rax + %2]         ; w
    vpabsb     ymm8, ymm9               ; |w|
    vmovdqa    ymm%1, [r11 + %2]        ; x
    vpsignb    ymm%1, ymm%1, ymm9       ; x * sign(w)
    vpmaddubsw ymm%1, ymm8, ymm%1
    vpmaddwd   ymm%1, ymm%1, ymm15      ; 8 x int32
%endmacro

%macro ROWDOT_A5 1                      ; %1 = 1: fp16 scales, 0: fp32
    vxorps  xmm10, xmm10, xmm10         ; F0..F3
    vxorps  xmm11, xmm11, xmm11         ; t
    xor     ebx, ebx                    ; byte offset
    xor     r9d, r9d                    ; block index
%%grp:
    cmp     rbx, r13
    jae     %%tail
    Q8_PREFETCH [r8 + rbx]
    Q8_PREFETCH [r8 + rbx + 64]
    A5_BLK  0, rbx
    A5_BLK  1, rbx + 32
    A5_BLK  2, rbx + 64
    A5_BLK  3, rbx + 96
    A5_T4
%if %1
    vcvtph2ps xmm2, qword [r8 + r9*2]
%else
    vmovups xmm2, [r8 + r9*4]
%endif
    vmulps  xmm2, xmm2, [rbp + r9*4]    ; ws * xs
    vfmadd231ps xmm10, xmm0, xmm2
    add     rbx, 128
    add     r9, 4
    jmp     %%grp
%%tail:
    cmp     rbx, r15
    jae     %%red
    A5_BLK  0, rbx
    vextracti128 xmm1, ymm0, 1
    vpaddd  xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0x4E
    vpaddd  xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0xB1
    vpaddd  xmm0, xmm0, xmm1
    vcvtdq2ps xmm0, xmm0
%if %1
    movzx   ecx, word [r8 + r9*2]
    vmovd   xmm2, ecx
    vcvtph2ps xmm2, xmm2
%else
    vmovss  xmm2, [r8 + r9*4]
%endif
    vmulss  xmm2, xmm2, [rbp + r9*4]
    vfmadd231ss xmm11, xmm0, xmm2
    add     rbx, 32
    inc     r9
    jmp     %%tail
%%red:
    vhaddps xmm0, xmm10, xmm10          ; F0+F1, F2+F3
    vhaddps xmm0, xmm0, xmm0            ; (F0+F1)+(F2+F3)
    vaddss  xmm0, xmm0, xmm11           ; + t
%endmacro

%unmacro ROWDOT_F32 0
%unmacro ROWDOT_F16 0
%macro ROWDOT_F32 0
    ROWDOT_A5 0
%endmacro
%macro ROWDOT_F16 0
    ROWDOT_A5 1
%endmacro
%endif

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
%if AVX1
    cmp     dword [rel g_wtype], 1
    je      matmul_q4_0_range
%else
    cmp     dword [rel g_wtype], 0
    jne     matmul_weight_dispatch     ; Q4_0 / Q4_K / Q1_0 weights (.asmbin v4)
%endif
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
%if AVX1
    vmovdqa xmm15, [rel q8_one16x8]     ; 8x int16(1)
%else
    vpbroadcastw ymm15, [rel q8_one16]  ; 16x int16(1)
%endif
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]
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

    ROWDOT_F32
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

    ROWDOT_F16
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

; Split low and high nibbles in Q8 activation order; Q4_UNPACK also debiases.
; %1/%2 = output vectors, %3 = packed memory, %4 = mask 15, %5 = bias 8.
%macro Q4_NIBBLES 4
    vmovdqu %1, %3
    vpsrlw  %2, %1, 4
    vpand   %1, %1, %4
    vpand   %2, %2, %4
%endmacro

%macro Q4_UNPACK 5
    Q4_NIBBLES %1, %2, %3, %4
    vpsubb  %1, %1, %5
    vpsubb  %2, %2, %5
%endmacro

%ifdef Q1_CPU
; void dequant_row_q1_0(const void *row, float *out, uint64 K)
; Used for embedding lookup. K is a positive multiple of 128.
dequant_row_q1_0:
.block:
    movzx   eax, word [rdi]
    vmovd   xmm0, eax
    vcvtph2ps xmm0, xmm0
    vmovd   r9d, xmm0                  ; +d (FP32 bits)
    mov     r10d, r9d
    xor     r10d, 0x80000000           ; -d
    lea     r8, [rdi + 2]
    add     rdi, Q1_BLOCK_BYTES
.byte:
    movzx   eax, byte [r8]
    inc     r8
    mov     ecx, 8
.bit:
    shr     eax, 1
    mov     r11d, r10d
    cmovc   r11d, r9d
    mov     [rsi], r11d
    add     rsi, 4
    dec     ecx
    jnz     .bit
    cmp     r8, rdi
    jb      .byte
    sub     rdx, Q1_BLOCK_WEIGHTS
    jnz     .block
    ret

; Four packed bytes -> one block of exact integer partial sums. Expand each
; sign byte to eight lanes and apply the weight signs to the Q8 activations.
%macro Q1_DOT_32 3                    ; packed offset, activation offset, result YMM
    vpbroadcastd ymm4, [rax + 2 + %1]
    vpshufb ymm4, ymm4, ymm13
    vpand   ymm4, ymm4, ymm14
    vpcmpeqb ymm4, ymm4, ymm12          ; 0 for a set bit, -1 otherwise
    vpor    ymm4, ymm4, ymm11          ; +1 or -1
    vmovdqa ymm5, [r10 + %2]
    vpsignb ymm4, ymm5, ymm4
    vpmaddubsw ymm4, ymm11, ymm4        ; abs <= 254 per pair, no saturation
    vpmaddwd %3, ymm4, ymm15
%endmacro

; Same range ABI and arithmetic order as ROWDOT_A5, with one FP16 weight
; scale shared by the four blocks and no tail (K is a multiple of 128).
matmul_q1_0_range:
    mov     rsi, r9
    sub     rsi, r8                    ; rows left = r1 - r0
    jle     .done
    lea     rdx, [rdx + r8*4]
    mov     r9, rcx
    Q1_ROW_BYTES r9
    imul    r8, r9
    add     rdi, r8                    ; W + r0 * row bytes
    vpbroadcastb ymm11, [rel q8_one8]
    vpxor   ymm12, ymm12, ymm12
    vmovdqa ymm13, [rel q1_byte_lanes]
    vmovdqa ymm14, [rel q1_bit_lanes]
    vpbroadcastw ymm15, [rel q8_one16]
.row:
    vxorps  xmm10, xmm10, xmm10        ; F0..F3, as in the Q8_0 kernel
    mov     rax, rdi
    add     rdi, r9                    ; end of this row / start of next row
    lea     r10, [rel q8_xq]
    lea     r11, [rel q8_xs]
.block:
    Q1_DOT_32  0,  0, ymm0
    Q1_DOT_32  4, 32, ymm1
    Q1_DOT_32  8, 64, ymm2
    Q1_DOT_32 12, 96, ymm3
    A5_T4
    movzx   ecx, word [rax]
    vmovd   xmm9, ecx
    vcvtph2ps xmm9, xmm9
    vshufps xmm9, xmm9, xmm9, 0
    vmulps  xmm9, xmm9, [r11]
    vfmadd231ps xmm10, xmm0, xmm9
    add     rax, Q1_BLOCK_BYTES
    add     r10, Q1_BLOCK_WEIGHTS
    add     r11, 16                    ; four FP32 activation scales
    cmp     rax, rdi
    jb      .block

    vhaddps xmm0, xmm10, xmm10
    vhaddps xmm0, xmm0, xmm0
    vaddss  xmm0, xmm0, xmm12           ; +0, matching ROWDOT_A5 without tail blocks
    vmovss  [rdx], xmm0
    add     rdx, 4
    dec     rsi
    jnz     .row
.done:
    ret
%endif

; ----------------------------------------------------------------------------
; void dequant_row_q4_0(const void *row_ptr, float *out, uint64 K)
; rdi = row_ptr, rsi = out, rdx = K (multiple of 64). Q4_0 layout: see header.
; Used for the embedding lookup when the tied embedding is Q4_0.
; ----------------------------------------------------------------------------
%if AVX1
%macro Q4_DQ16 3                        ; codes, scale xmm, output address
%assign i 0
%rep 4
    vpmovsxbd xmm6, %1
    vcvtdq2ps xmm6, xmm6
    vmulps    xmm6, xmm6, %2
    vmovups   [%3 + i*16], xmm6
%if i < 3
    vpsrldq   %1, %1, 4
%endif
%assign i i+1
%endrep
%endmacro
%else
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
%endif

dequant_row_q4_0:
    mov     r8, rdx
    shr     r8, 1
    add     r8, rdi                     ; scales_ptr = row_ptr + K/2
    mov     rcx, rdx
    shr     rcx, 6                      ; groups = K / 64
%if AVX1
    vmovdqa xmm15, [rel q4_mask0f]
    vmovdqa xmm14, [rel q4_eight]
%else
    vpbroadcastb ymm15, [rel q4_mask0f]
    vpbroadcastb ymm14, [rel q4_eight]
%endif
    xor     eax, eax                    ; g = 0
.lp:
    cmp     rax, rcx
    jae     .done
    mov     r9, rax
    shl     r9, 5                       ; g * 32 (packed offset)
%if AVX1
    Q4_UNPACK xmm0, xmm1, [rdi + r9], xmm15, xmm14
    Q4_UNPACK xmm10, xmm11, [rdi + r9 + 16], xmm15, xmm14
    vmovd   xmm4, dword [r8 + rax*4]    ; block 2g and 2g+1 fp16 scales
    CVTPH2PS4 xmm4, xmm6
    vshufps xmm5, xmm4, xmm4, 0x55
    vshufps xmm4, xmm4, xmm4, 0
%else
    Q4_UNPACK ymm0, ymm1, [rdi + r9], ymm15, ymm14
    movzx   r10d, word [r8 + rax*4]
    vmovd   xmm4, r10d
    CVTPH2PS4 xmm4, xmm6
    vbroadcastss ymm4, xmm4
    movzx   r10d, word [r8 + rax*4 + 2]
    vmovd   xmm5, r10d
    CVTPH2PS4 xmm5, xmm6
    vbroadcastss ymm5, xmm5
%endif
    mov     r10, rax
    shl     r10, 8                      ; g * 256 (out byte offset, 64 floats)
%if AVX1
    Q4_DQ16 xmm0, xmm4, rsi + r10
    Q4_DQ16 xmm10, xmm4, rsi + r10 + 64
    Q4_DQ16 xmm1, xmm5, rsi + r10 + 128
    Q4_DQ16 xmm11, xmm5, rsi + r10 + 192
%else
    Q4_DQ_BLOCK xmm0, ymm0, ymm4, r10
    add     r10, 128
    Q4_DQ_BLOCK xmm1, ymm1, ymm5, r10
%endif
    inc     rax
    jmp     .lp
.done:
    ret

%if AVX1
%macro Q4_DOT16 2                       ; signed codes in, int32 partial sums out
    vmovdqa    xmm4, [r11 + %2]
    vpabsb     xmm5, xmm4
    vpsignb    %1, %1, xmm4
    vpmaddubsw %1, xmm5, %1
    vpmaddwd   %1, %1, xmm15
%endmacro
%endif

; Q4-A5: one 64-weight Q4_0 group (packed at rax + %1, activations at r11 + %2).
; Blocks +0..+31 and +32..+63 yield int32 partial sums in registers %3 and %4.
; AVX1 adds the two halves of each block in XMM; AVX2 keeps all eight YMM lanes.
%macro Q4A5_GROUP 4
%if AVX1
    Q4_UNPACK  xmm6, xmm7, [rax + %1], xmm14, xmm13
    Q4_UNPACK  xmm8, xmm9, [rax + %1 + 16], xmm14, xmm13
    Q4_DOT16   xmm6, %2
    Q4_DOT16   xmm8, %2 + 16
    Q4_DOT16   xmm7, %2 + 32
    Q4_DOT16   xmm9, %2 + 48
    vpaddd     xmm%3, xmm6, xmm8
    vpaddd     xmm%4, xmm7, xmm9
%else
    Q4_UNPACK  ymm6, ymm7, [rax + %1], ymm14, ymm13
    vmovdqa    ymm4, [r11 + %2]
    vmovdqa    ymm5, [r11 + %2 + 32]
    vpabsb     ymm8, ymm4
    vpabsb     ymm9, ymm5
    vpsignb    ymm6, ymm6, ymm4
    vpsignb    ymm7, ymm7, ymm5
    vpmaddubsw ymm%3, ymm8, ymm6
    vpmaddubsw ymm%4, ymm9, ymm7
    vpmaddwd   ymm%3, ymm%3, ymm15
    vpmaddwd   ymm%4, ymm%4, ymm15
%endif
%endmacro

; Q4-A5 tail block: sum the integer lanes, then scale and add to t.
; AVX1 reads the two converted weight scales from xmm12.
%macro Q4A5_T 2
%if AVX1
    vpshufd xmm9, xmm%1, 0x4E
    vpaddd  xmm8, xmm%1, xmm9
%else
    vextracti128 xmm8, ymm%1, 1
    vpaddd  xmm8, xmm8, xmm%1
    vpshufd xmm9, xmm8, 0x4E
    vpaddd  xmm8, xmm8, xmm9
%endif
    vpshufd xmm9, xmm8, 0xB1
    vpaddd  xmm8, xmm8, xmm9
    vcvtdq2ps xmm8, xmm8
%if AVX1
    vshufps xmm9, xmm12, xmm12, (0x55 * %2)
    vmulss  xmm9, xmm9, [rbp + r9*4 + 4*%2]
    vmulss  xmm8, xmm8, xmm9
    vaddss  xmm11, xmm11, xmm8
%else
    vpbroadcastw xmm9, word [r8 + r9*2 + 2*%2]
    vcvtph2ps xmm9, xmm9
    vmulss  xmm9, xmm9, [rbp + r9*4 + 4*%2]
    vfmadd231ss xmm11, xmm8, xmm9
%endif
%endmacro

%if !AVX1
; Q4-A5: one 64-weight Q4_K group (32 packed bytes at rax + r10 + %1,
; activations at r11 + rbx + %2), unsigned codes -> int32 lanes per block in
; ymm%3 and ymm%4: x * q, exact.
%macro Q4KA5_GROUP 4
    Q4_NIBBLES ymm6, ymm7, [rax + r10 + %1], ymm14
    vpmaddubsw ymm%3, ymm6, [r11 + rbx + %2]
    vpmaddubsw ymm%4, ymm7, [r11 + rbx + %2 + 32]
    vpmaddwd   ymm%3, ymm%3, ymm15
    vpmaddwd   ymm%4, ymm%4, ymm15
%endmacro
%endif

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
%if AVX1
    vmovdqa xmm15, [rel q8_one16x8]
    vmovdqa xmm14, [rel q4_mask0f]
    vmovdqa xmm13, [rel q4_eight]
%else
    vpbroadcastw ymm15, [rel q8_one16]
    vpbroadcastb ymm14, [rel q4_mask0f]
    vpbroadcastb ymm13, [rel q4_eight]
%endif
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]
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
.row:                                   ; Q4-A5, the exact arithmetic
    lea     r12, [rax + r14]            ; w_next
    lea     r8,  [rax + rcx]            ; s_cur (fp16)
    vxorps  xmm10, xmm10, xmm10         ; F0..F3
    vxorps  xmm11, xmm11, xmm11         ; t
    xor     ebx, ebx                    ; activation offset: 0, 128, ...
    xor     r9d, r9d                    ; block index
    xor     r10d, r10d                  ; packed offset: 0, 64, ...
    test    r13, r13
    jz      .tail

align 16
.blk4:
    Q8_PREFETCH [r8 + r10]              ; ~one row ahead (stream continues)
    Q4A5_GROUP r10, rbx, 0, 1
    Q4A5_GROUP r10 + 32, rbx + 64, 2, 3
    A5_T4
%if AVX1
    vmovq   xmm2, qword [r8 + r9*2]
    CVTPH2PS4 xmm2, xmm9
%else
    vcvtph2ps xmm2, qword [r8 + r9*2]
%endif
    vmulps  xmm2, xmm2, [rbp + r9*4]    ; ws * xs
    VFMADD231PS xmm10, xmm0, xmm2, xmm0
    add     rbx, 128
    add     r9, 4
    add     r10, 64
    cmp     rbx, r13
    jb      .blk4

.tail:                                  ; K % 128 == 64: its two blocks into t
    cmp     rbx, r15
    jae     .red
    Q4A5_GROUP r10, rbx, 0, 1
%if AVX1
    vmovd   xmm12, dword [r8 + r9*2]
    CVTPH2PS4 xmm12, xmm9
%endif
    Q4A5_T  0, 0
    Q4A5_T  1, 1
    add     rbx, 64
    add     r9, 2
    add     r10, 32
    jmp     .tail

.red:
    vhaddps xmm0, xmm10, xmm10          ; F0+F1, F2+F3
    vhaddps xmm0, xmm0, xmm0            ; (F0+F1)+(F2+F3)
    vaddss  xmm0, xmm0, xmm11           ; + t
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

%if !AVX1

; Macro: one Q4_K 64-weight group (2 sub-blocks) x Q8_0 activations.
;   %1 = packed offset (from rax + r10), %2 = activation offset (from r11 + rbx),
;   %3 = ymm with 4 sub-block scales in both lanes, %4/%5 = vpermilps selectors,
;   %6/%7 = accumulators. Codes are unsigned [0, 15]: vpmaddubsw(codes, x) directly.
%macro Q4K_GROUP 7
    Q4_NIBBLES ymm6, ymm7, [rax + r10 + %1], ymm14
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
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]
    lea     r13, [rel q8_xsum]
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
.row:                                   ; Q4-A5, the exact arithmetic
    lea     r12, [rax + r14]            ; w_next
    lea     r8,  [rax + rcx]            ; super-block headers
    vxorps  xmm4, xmm4, xmm4            ; F0..F3
    vxorps  xmm12, xmm12, xmm12         ; G0..G3 (min term)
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
    vmulps     ymm13, ymm6, [rbp + rdi]         ; S_j = fl(fl(sc_j*d)*xs_j)
    vmulps     ymm7, ymm7, ymm10                ; M_j = fl(m_j*dmin)
    vfmadd231ps xmm12, xmm7, [r13 + rdi]        ; G += M_j * xsum_j, j = 0..3
    vextractf128 xmm7, ymm7, 1
    vfmadd231ps xmm12, xmm7, [r13 + rdi + 16]   ; j = 4..7

    Q4KA5_GROUP 0,  0,   0, 1
    Q4KA5_GROUP 32, 64,  2, 3
    A5_T4                                       ; T0..T3
    vfmadd231ps xmm4, xmm0, xmm13
    Q4KA5_GROUP 64, 128, 0, 1
    Q4KA5_GROUP 96, 192, 2, 3
    A5_T4                                       ; T4..T7
    vextractf128 xmm1, ymm13, 1
    vfmadd231ps xmm4, xmm0, xmm1

    add     rbx, 256
    add     r10, 128
    add     r9, 16
    add     rdi, 32
    cmp     rbx, r15
    jb      .sb

    vhaddps xmm0, xmm4, xmm4
    vhaddps xmm0, xmm0, xmm0            ; (F0+F1)+(F2+F3)
    vhaddps xmm1, xmm12, xmm12
    vhaddps xmm1, xmm1, xmm1            ; (G0+G1)+(G2+G3)
    vsubss  xmm0, xmm0, xmm1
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

; Dispatch for matmul_q8_0_range when g_wtype != 0.
matmul_weight_dispatch:
%ifdef Q1_CPU
    cmp     dword [rel g_wtype], WTYPE_Q1_0
    je      matmul_q1_0_range
%endif
    cmp     dword [rel g_wtype], 2
    je      matmul_q4k_range
    jmp     matmul_q4_0_range


%endif

%ifndef QWEN35
%if !AVX1
; ----------------------------------------------------------------------------
; matmul_q4k_batch_tiled(W rdi, out rdx, K rcx, r0 r8, r1 r9)
; Batched Q4_K x q8b_n tokens (batched prefill), weight-reuse tiled:
; per row and super-block the header is decoded and the 256 nibbles unpacked
; ONCE into an L1 scratch, then every token of the batch runs the remaining
; Q4-A5 steps on it. Per (row, token) this is exactly matmul_q4k_range's
; sequence (S_j = fl(fl(sc_j*d)*xs_j), G += M_j*xsum_j, F += T*S in super-block
; order, ((F0+F1)+(F2+F3)) - ((G0+G1)+(G2+G3))), so results are bit-identical;
; only the per-token header decode, nibble unpack and call overhead are gone.
; Activations: q8b_xq / q8b_xs / q8b_xsum slot b; out + b*q8b_out_stride + r*4.
; ----------------------------------------------------------------------------
%define Q4KB_CODES   0
%define Q4KB_F       256
%define Q4KB_G       (256 + Q8B_MAX_N * 16)
%define Q4KB_LOC     (256 + Q8B_MAX_N * 32)
%define Q4KB_SAVE    (Q4KB_LOC + 0)
%define Q4KB_OUT     (Q4KB_LOC + 8)
%define Q4KB_R1      (Q4KB_LOC + 16)
%define Q4KB_STRIDE  (Q4KB_LOC + 24)
%define Q4KB_HOFF    (Q4KB_LOC + 32)
%define Q4KB_FRAME   (Q4KB_LOC + 64)
matmul_q4k_batch_tiled:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rax, rsp
    sub     rsp, Q4KB_FRAME + 32
    and     rsp, -32
    mov     [rsp + Q4KB_SAVE], rax
    mov     [rsp + Q4KB_OUT], rdx
    mov     [rsp + Q4KB_R1], r9
    mov     r15, rcx                    ; K
    mov     rax, rcx
    shr     rax, 1                      ; K/2: header area offset
    mov     [rsp + Q4KB_HOFF], rax
    mov     r14, rcx
    shr     r14, 4
    add     r14, rax                    ; row_stride = K/2 + K/16
    mov     [rsp + Q4KB_STRIDE], r14
    mov     r12, r8                     ; r
    mov     r13, r8
    imul    r13, r14
    add     r13, rdi                    ; row pointer
    vpbroadcastw ymm15, [rel q8_one16]
    vpbroadcastb ymm5, [rel q4_mask0f]
    mov     r10, [rel q8b_n]

.row:
    cmp     r12, [rsp + Q4KB_R1]
    jae     .exit
    vxorps  xmm0, xmm0, xmm0
    xor     ecx, ecx
.zero:
    mov     rax, rcx
    shl     rax, 4
    vmovaps [rsp + Q4KB_F + rax], xmm0
    vmovaps [rsp + Q4KB_G + rax], xmm0
    inc     ecx
    cmp     rcx, r10
    jb      .zero

    xor     r9d, r9d                    ; activation byte offset j * 256
.sb:
    mov     rax, r9
    shr     rax, 4
    add     rax, [rsp + Q4KB_HOFF]
    add     rax, r13                    ; super-block header
    vmovd      xmm8, dword [rax]                ; d, dmin (fp16)
    vcvtph2ps  xmm8, xmm8
    vpmovzxbd  ymm9, qword [rax + 4]            ; 8 x (sc_lo | m_lo << 4)
    vpbroadcastd ymm10, dword [rax + 12]        ; high bits
    vpsrlvd    ymm11, ymm10, [rel q4k_sh_sc]
    vpsrlvd    ymm10, ymm10, [rel q4k_sh_m]
    vpand      ymm11, ymm11, [rel q4k_dw3]
    vpand      ymm10, ymm10, [rel q4k_dw3]
    vpslld     ymm11, ymm11, 4
    vpslld     ymm10, ymm10, 4
    vpand      ymm6, ymm9, ymm5                 ; sc_lo
    vpsrld     ymm7, ymm9, 4                    ; m_lo
    vpor       ymm6, ymm6, ymm11                ; sc_j
    vpor       ymm7, ymm7, ymm10                ; m_j
    vcvtdq2ps  ymm6, ymm6
    vcvtdq2ps  ymm7, ymm7
    vbroadcastss ymm9, xmm8                     ; d
    vmovshdup  xmm10, xmm8
    vbroadcastss ymm10, xmm10                   ; dmin
    vmulps     ymm14, ymm6, ymm9                ; fl(sc_j * d)
    vmulps     ymm11, ymm7, ymm10               ; M_j = fl(m_j * dmin)
    vextractf128 xmm10, ymm11, 1                ; M_4..7

    mov     rcx, r9
    shr     rcx, 1
    add     rcx, r13                    ; packed codes of this super-block
    mov     rax, [rsp + Q4KB_STRIDE]
    prefetcht0 [rcx + rax]              ; the next row's codes (same super-block)
    prefetcht0 [rcx + rax + 64]
%assign g 0
%rep 4
    vmovdqu ymm6, [rcx + 32 * g]
    vpsrlw  ymm7, ymm6, 4
    vpand   ymm6, ymm6, ymm5
    vpand   ymm7, ymm7, ymm5
    vmovdqa [rsp + Q4KB_CODES + 64 * g], ymm6       ; codes of x[64g .. 64g+31]
    vmovdqa [rsp + Q4KB_CODES + 64 * g + 32], ymm7  ; codes of x[64g+32 .. 64g+63]
%assign g g + 1
%endrep

    lea     rbx, [rel q8b_xq]
    add     rbx, r9
    mov     rax, r9
    shr     rax, 3                      ; xs / xsum offset j * 32
    lea     rbp, [rel q8b_xs]
    add     rbp, rax
    lea     r11, [rel q8b_xsum]
    add     r11, rax
    lea     rsi, [rsp + Q4KB_F]
    lea     rdi, [rsp + Q4KB_G]
    xor     r14d, r14d
align 16
.tok:
    vmulps      ymm13, ymm14, [rbp]             ; S_j = fl(fl(sc_j*d) * xs_j)
    vmovaps     xmm12, [rdi]
    vfmadd231ps xmm12, xmm11, [r11]             ; G += M_j * xsum_j, j = 0..3
    vfmadd231ps xmm12, xmm10, [r11 + 16]        ; j = 4..7
    vmovaps     [rdi], xmm12
    vmovaps     xmm4, [rsi]
    vmovdqa     ymm6, [rsp + Q4KB_CODES + 0]
    vmovdqa     ymm7, [rsp + Q4KB_CODES + 32]
    vmovdqa     ymm8, [rsp + Q4KB_CODES + 64]
    vmovdqa     ymm9, [rsp + Q4KB_CODES + 96]
    vpmaddubsw  ymm0, ymm6, [rbx + 0]
    vpmaddubsw  ymm1, ymm7, [rbx + 32]
    vpmaddubsw  ymm2, ymm8, [rbx + 64]
    vpmaddubsw  ymm3, ymm9, [rbx + 96]
    vpmaddwd    ymm0, ymm0, ymm15
    vpmaddwd    ymm1, ymm1, ymm15
    vpmaddwd    ymm2, ymm2, ymm15
    vpmaddwd    ymm3, ymm3, ymm15
    A5_T4                                       ; T0..T3
    vfmadd231ps xmm4, xmm0, xmm13
    vmovdqa     ymm6, [rsp + Q4KB_CODES + 128]
    vmovdqa     ymm7, [rsp + Q4KB_CODES + 160]
    vmovdqa     ymm8, [rsp + Q4KB_CODES + 192]
    vmovdqa     ymm9, [rsp + Q4KB_CODES + 224]
    vpmaddubsw  ymm0, ymm6, [rbx + 128]
    vpmaddubsw  ymm1, ymm7, [rbx + 160]
    vpmaddubsw  ymm2, ymm8, [rbx + 192]
    vpmaddubsw  ymm3, ymm9, [rbx + 224]
    vpmaddwd    ymm0, ymm0, ymm15
    vpmaddwd    ymm1, ymm1, ymm15
    vpmaddwd    ymm2, ymm2, ymm15
    vpmaddwd    ymm3, ymm3, ymm15
    A5_T4                                       ; T4..T7
    vextractf128 xmm1, ymm13, 1
    vfmadd231ps xmm4, xmm0, xmm1
    vmovaps     [rsi], xmm4
    add     rbx, Q8B_XQ_STRIDE
    add     rbp, Q8B_XS_STRIDE
    add     r11, Q8B_XS_STRIDE
    add     rsi, 16
    add     rdi, 16
    inc     r14
    cmp     r14, r10
    jb      .tok

    add     r9, 256
    cmp     r9, r15
    jb      .sb

    mov     rdx, [rsp + Q4KB_OUT]
    lea     rdx, [rdx + r12 * 4]
    lea     rsi, [rsp + Q4KB_F]
    lea     rdi, [rsp + Q4KB_G]
    xor     r14d, r14d
.st:
    vmovaps xmm4, [rsi]
    vmovaps xmm12, [rdi]
    vhaddps xmm0, xmm4, xmm4
    vhaddps xmm0, xmm0, xmm0            ; (F0+F1)+(F2+F3)
    vhaddps xmm1, xmm12, xmm12
    vhaddps xmm1, xmm1, xmm1            ; (G0+G1)+(G2+G3)
    vsubss  xmm0, xmm0, xmm1
    vmovss  [rdx], xmm0
    add     rdx, [rel q8b_out_stride]
    add     rsi, 16
    add     rdi, 16
    inc     r14
    cmp     r14, r10
    jb      .st

    add     r13, [rsp + Q4KB_STRIDE]
    inc     r12
    jmp     .row

.exit:
    mov     rsp, [rsp + Q4KB_SAVE]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; Batched prefill only (transformer.asm prefills per token in the qwen35 kernel)
; ----------------------------------------------------------------------------
; void matmul_q8_0_batch_range(const void *W, (unused), float *out,
;                              uint64 K, uint64 r0, uint64 r1)
; Batched prefill: for each weight row r in [r0, r1), for each token b in
; [0, q8b_n): out[b * q8b_out_stride + r * 4] = dot(W[r], xq_b).
; Row-outer / token-inner: each weight row is streamed from DRAM once and
; reused from L1 for the other tokens (DRAM traffic / q8b_n). Activations:
; q8b_xq + b * Q8B_XQ_STRIDE, q8b_xs + b * Q8B_XS_STRIDE.
; ----------------------------------------------------------------------------
matmul_q8_0_batch_range:
%if !AVX1
    cmp     dword [rel g_q8vnni], 0
    je      .bavx2
    test    ecx, 127                    ; whole 128-byte groups only
    jnz     .bavx2
    test    rcx, rcx
    jnz     q8r_vnni_range
.bavx2:
%endif
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     rsi, r9
    sub     rsi, r8                     ; rows_left
    jle     .bexit

    lea     rdx, [rdx + r8 * 4]         ; rdx = &out[token 0][r0]
%if AVX1
    vmovdqa xmm15, [rel q8_one16x8]     ; 8x int16(1)
%else
    vpbroadcastw ymm15, [rel q8_one16]
%endif
    mov     r15, rcx                    ; K
    mov     r13, rcx
    and     r13, -128                   ; K_128

    cmp     dword [rel g_fp16_scales], 0
    jne     .bfast_fp16

    mov     r14, rcx
    shr     r14, 3
    add     r14, rcx                    ; row_stride (fp32 scales)
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi
align 16
.brow_f32:
    lea     r12, [rax + r14]            ; next row
    lea     r8,  [rax + r15]            ; row scales
    lea     r11, [rel q8b_xq]
    lea     rbp, [rel q8b_xs]
    mov     rdi, rdx                    ; &out[0][r]
    xor     r10d, r10d                  ; b = 0
.btok_f32:
    ROWDOT_F32
    vmovss  [rdi], xmm0
    add     rdi, [rel q8b_out_stride]
    add     r11, Q8B_XQ_STRIDE
    add     rbp, Q8B_XS_STRIDE
    inc     r10
    cmp     r10, [rel q8b_n]
    jb      .btok_f32
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .brow_f32
    jmp     .bexit

.bfast_fp16:
    mov     r14, rcx
    shr     r14, 4
    add     r14, rcx                    ; row_stride (fp16 scales)
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi
align 16
.brow_f16:
    lea     r12, [rax + r14]
    lea     r8,  [rax + r15]
    lea     r11, [rel q8b_xq]
    lea     rbp, [rel q8b_xs]
    mov     rdi, rdx
    xor     r10d, r10d
.btok_f16:
    ROWDOT_F16
    vmovss  [rdi], xmm0
    add     rdi, [rel q8b_out_stride]
    add     r11, Q8B_XQ_STRIDE
    add     rbp, Q8B_XS_STRIDE
    inc     r10
    cmp     r10, [rel q8b_n]
    jb      .btok_f16
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .brow_f16

.bexit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if !AVX1
; ----------------------------------------------------------------------------
; q8r_vnni_range: matmul_q8_0_batch_range on AVX-512 VNNI, K a multiple of
; 128. 16 rows (one per dword lane) against 16 tokens at a time: per 32-byte
; block the rows' bytes are transposed once so that lane r holds row r's 4
; bytes at k .. k+3; per token the accumulator starts at the block's
; q8b_xc (-128 times the sum of its 32 codes, from quantize_x_q8_0_to), and
; 8 vpdpbusd of (w + 128) as u8 against the token's codes broadcast give T_b
; of all 16 rows, exact. Then F[b % 4] += float(T_b) * fl(ws_b * xs_b)
; (fused) per row and token, and out = ((F0 + F1) + (F2 + F3)) + 0: the
; sequence of ROWDOT_A5, so the same bytes as the AVX2 kernel.
; In: rdi = W, rdx = out (token 0), rcx = K, r8 = r0, r9 = r1.
; ----------------------------------------------------------------------------
%define Q8R_F       0                   ; F[q][t]: + (16 q + t) * 64
%define Q8R_WS      4096                ; 4 x 64: ws of the group's blocks
%define Q8R_OFF     4352                ; 16 x 8: row i's offset, min(i, rows - 1) * stride
%define Q8R_W       4480
%define Q8R_OUT     4488
%define Q8R_K       4496
%define Q8R_STRIDE  4504
%define Q8R_R1      4512
%define Q8R_ROW     4520
%define Q8R_T0      4528
%define Q8R_GN      4536                ; groups left
%define Q8R_SP      4544
%define Q8R_FRAME   (4544 + 8 + 64)

; Q8R_BLK q: block q of the group (codes at r13 + 32 q) against 16 tokens
%macro Q8R_BLK 1
%assign qr_i 0
%rep 8
    mov         r8, [rsp + Q8R_OFF + 8 * qr_i]
    mov         r9, [rsp + Q8R_OFF + 8 * qr_i + 64]
    vmovdqu     ymm%[qr_i], [r13 + r8 + 32 * %1]
    vinserti64x4 zmm%[qr_i], zmm%[qr_i], [r13 + r9 + 32 * %1], 1
%assign qr_i qr_i + 1
%endrep
%assign qr_i 0
%rep 4
%assign qr_a 2 * qr_i
%assign qr_b 2 * qr_i + 1
%assign qr_c 8 + 2 * qr_i
%assign qr_d 9 + 2 * qr_i
    vpunpckldq  zmm%[qr_c], zmm%[qr_a], zmm%[qr_b]
    vpunpckhdq  zmm%[qr_d], zmm%[qr_a], zmm%[qr_b]
%assign qr_i qr_i + 1
%endrep
    vpunpcklqdq zmm0, zmm8, zmm10
    vpunpckhqdq zmm1, zmm8, zmm10
    vpunpcklqdq zmm2, zmm9, zmm11
    vpunpckhqdq zmm3, zmm9, zmm11
    vpunpcklqdq zmm4, zmm12, zmm14
    vpunpckhqdq zmm5, zmm12, zmm14
    vpunpcklqdq zmm6, zmm13, zmm15
    vpunpckhqdq zmm7, zmm13, zmm15
%assign qr_i 0
%rep 4
%assign qr_b 4 + qr_i
%assign qr_c 16 + qr_i
%assign qr_d 20 + qr_i
    vmovdqa64   zmm%[qr_c], zmm%[qr_i]
    vpermt2q    zmm%[qr_c], zmm25, zmm%[qr_b]
    vpermt2q    zmm%[qr_i], zmm26, zmm%[qr_b]
    vpxord      zmm%[qr_c], zmm%[qr_c], zmm24  ; w + 128 as u8
    vpxord      zmm%[qr_d], zmm%[qr_i], zmm24
%assign qr_i qr_i + 1
%endrep
%assign qr_t 0
%rep 16
    vpbroadcastd zmm%[qr_t], [r15 + qr_t * Q8B_XS_STRIDE + 4 * %1]
%assign qr_t qr_t + 1
%endrep
%assign qr_j 0
%rep 8
%assign qr_w 16 + qr_j
%assign qr_t 0
%rep 16
    vpdpbusd    zmm%[qr_t], zmm%[qr_w], [rsi + qr_t * Q8B_XQ_STRIDE + 32 * %1 + 4 * qr_j]{1to16}
%assign qr_t qr_t + 1
%endrep
%assign qr_j qr_j + 1
%endrep
    vmovaps     zmm30, [rsp + Q8R_WS + 64 * %1]
%assign qr_t 0
%rep 16
    vcvtdq2ps   zmm%[qr_t], zmm%[qr_t]
    vmulps      zmm28, zmm30, [r14 + qr_t * Q8B_XS_STRIDE + 4 * %1]{1to16}   ; ws * xs
    vmovaps     zmm29, [rsp + Q8R_F + (16 * %1 + qr_t) * 64]
    vfmadd231ps zmm29, zmm%[qr_t], zmm28
    vmovaps     [rsp + Q8R_F + (16 * %1 + qr_t) * 64], zmm29
%assign qr_t qr_t + 1
%endrep
%endmacro

q8r_vnni_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rax, rsp
    sub     rsp, Q8R_FRAME
    and     rsp, -64
    mov     [rsp + Q8R_SP], rax
    mov     [rsp + Q8R_W], rdi
    mov     [rsp + Q8R_OUT], rdx
    mov     [rsp + Q8R_K], rcx
    mov     rax, rcx
    shr     rax, 3
    cmp     dword [rel g_fp16_scales], 0
    je      .st
    shr     rax, 1
.st:
    add     rax, rcx
    mov     [rsp + Q8R_STRIDE], rax     ; K + K/8 (fp32 scales) or K + K/16 (fp16)
    mov     [rsp + Q8R_R1], r9
    mov     [rsp + Q8R_ROW], r8
    vpbroadcastb zmm24, [rel q8r_x80]
    vmovdqu64   zmm25, [rel q8r_plo]
    vmovdqu64   zmm26, [rel q8r_phi]
    vpbroadcastd zmm27, eax
    vpmulld     zmm27, zmm27, [rel q8r_iota]   ; gather index of row r: r * stride

.block:
    mov     rax, [rsp + Q8R_ROW]
    mov     rcx, [rsp + Q8R_R1]
    sub     rcx, rax
    jbe     .done
    cmp     rcx, 16
    jbe     .rows
    mov     ecx, 16
.rows:
    mov     edx, 1
    shl     edx, cl
    dec     edx
    kmovw   k1, edx                     ; the block's rows
    mov     r8, [rsp + Q8R_STRIDE]
    xor     edx, edx
    xor     r9d, r9d
.off:
    mov     [rsp + Q8R_OFF + 8 * r9], rdx
    inc     r9
    cmp     r9, rcx
    jae     .off_last
    add     rdx, r8
.off_last:
    cmp     r9, 16
    jb      .off
    imul    rax, r8
    add     rax, [rsp + Q8R_W]
    mov     rbx, rax                    ; the block's first row
    mov     qword [rsp + Q8R_T0], 0

.pass:
    mov     rax, [rsp + Q8R_T0]
    cmp     rax, [rel q8b_n]
    jae     .block_next
    vpxord  zmm0, zmm0, zmm0
%assign qr_t 0
%rep 64
    vmovaps [rsp + Q8R_F + 64 * qr_t], zmm0
%assign qr_t qr_t + 1
%endrep
    mov     r13, rbx                    ; codes of group 0
    mov     r12, [rsp + Q8R_K]
    mov     rcx, r12
    shr     rcx, 7
    mov     [rsp + Q8R_GN], rcx
    add     r12, rbx                    ; the rows' scales
    imul    rsi, rax, Q8B_XQ_STRIDE
    lea     rcx, [rel q8b_xq]
    add     rsi, rcx                    ; token t0's codes
    imul    r14, rax, Q8B_XS_STRIDE
    lea     r15, [rel q8b_xc]
    add     r15, r14                    ; its block xc totals
    lea     rcx, [rel q8b_xs]
    add     r14, rcx                    ; its block scales

.group:
    ; ws of the group's 4 blocks for the 16 rows
    cmp     dword [rel g_fp16_scales], 0
    je      .ws32
    vpxord      zmm0, zmm0, zmm0
    vpxord      zmm1, zmm1, zmm1
    kmovw       k2, k1
    vpgatherdd  zmm0{k2}, [r12 + zmm27]         ; fp16 ws of blocks 0, 1
    kmovw       k2, k1
    vpgatherdd  zmm1{k2}, [r12 + zmm27 + 4]     ; 2, 3
    vpmovdw     ymm2, zmm0
    vcvtph2ps   zmm2, ymm2
    vmovaps     [rsp + Q8R_WS], zmm2
    vpsrld      zmm0, zmm0, 16
    vpmovdw     ymm2, zmm0
    vcvtph2ps   zmm2, ymm2
    vmovaps     [rsp + Q8R_WS + 64], zmm2
    vpmovdw     ymm2, zmm1
    vcvtph2ps   zmm2, ymm2
    vmovaps     [rsp + Q8R_WS + 128], zmm2
    vpsrld      zmm1, zmm1, 16
    vpmovdw     ymm2, zmm1
    vcvtph2ps   zmm2, ymm2
    vmovaps     [rsp + Q8R_WS + 192], zmm2
    add     r12, 8
    jmp     .blocks
.ws32:
%assign qr_q 0
%rep 4
    vpxord      zmm0, zmm0, zmm0
    kmovw       k2, k1
    vpgatherdd  zmm0{k2}, [r12 + zmm27 + 4 * qr_q]
    vmovaps     [rsp + Q8R_WS + 64 * qr_q], zmm0
%assign qr_q qr_q + 1
%endrep
    add     r12, 16
.blocks:
    Q8R_BLK 0
    Q8R_BLK 1
    Q8R_BLK 2
    Q8R_BLK 3
    add     r13, 128
    add     rsi, 128
    add     r14, 16
    add     r15, 16
    dec     qword [rsp + Q8R_GN]
    jnz     .group

    ; out = ((F0 + F1) + (F2 + F3)) + 0 for tokens t0 .. min(t0 + 16, n) - 1
    mov     rcx, [rel q8b_n]
    mov     rax, [rsp + Q8R_T0]
    sub     rcx, rax
    cmp     rcx, 16
    jbe     .ntok
    mov     ecx, 16
.ntok:
    imul    rax, [rel q8b_out_stride]
    add     rax, [rsp + Q8R_OUT]
    mov     rdx, [rsp + Q8R_ROW]
    lea     rax, [rax + rdx * 4]
    lea     rdx, [rsp + Q8R_F]
    vpxord  zmm3, zmm3, zmm3
.st_tok:
    vmovaps     zmm0, [rdx]
    vaddps      zmm0, zmm0, [rdx + 1024]
    vmovaps     zmm1, [rdx + 2048]
    vaddps      zmm1, zmm1, [rdx + 3072]
    vaddps      zmm0, zmm0, zmm1
    vaddps      zmm0, zmm0, zmm3
    vmovups     [rax]{k1}, zmm0
    add     rax, [rel q8b_out_stride]
    add     rdx, 64
    dec     ecx
    jnz     .st_tok
    add     qword [rsp + Q8R_T0], 16
    jmp     .pass
.block_next:
    add     qword [rsp + Q8R_ROW], 16
    jmp     .block
.done:
    vzeroupper
    mov     rsp, [rsp + Q8R_SP]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Q4_0: unpack each group once for up to four tokens. Use unsigned
; nibbles directly (pair sums <= 2*15*127); undo their +8 bias with
; q8b_xc = -128*sum(x) before converting the exact block sums to float.
; %1 = token in tile, %2 = F0..F3 accumulator, %3 = blocks (4 or 2).
%macro Q4B_DOT 3
    vpmaddubsw ymm0, ymm4, [r11 + r10*2 + %1*Q8B_XQ_STRIDE]
    vpmaddubsw ymm1, ymm5, [r11 + r10*2 + %1*Q8B_XQ_STRIDE + 32]
%if %3 == 4
    vpmaddubsw ymm2, ymm6, [r11 + r10*2 + %1*Q8B_XQ_STRIDE + 64]
    vpmaddubsw ymm3, ymm7, [r11 + r10*2 + %1*Q8B_XQ_STRIDE + 96]
    vpmaddwd   ymm2, ymm2, ymm15
    vpmaddwd   ymm3, ymm3, ymm15
%else
    vpxor      xmm2, xmm2, xmm2
    vpxor      xmm3, xmm3, xmm3
%endif
    vpmaddwd   ymm0, ymm0, ymm15
    vpmaddwd   ymm1, ymm1, ymm15
    A5_SUM4
%if %3 == 4
    vmovdqa    xmm1, [rbp + r9*4 + %1*Q8B_XS_STRIDE + (q8b_xc - q8b_xs)]
    vmulps     xmm2, xmm8, [rbp + r9*4 + %1*Q8B_XS_STRIDE]
%else
    vmovq      xmm1, [rbp + r9*4 + %1*Q8B_XS_STRIDE + (q8b_xc - q8b_xs)]
    vmovq      xmm2, [rbp + r9*4 + %1*Q8B_XS_STRIDE]
    vmulps     xmm2, xmm8, xmm2
%endif
    vpsrad     xmm1, xmm1, 4            ; -8 * sum(x)
    vpaddd     xmm0, xmm0, xmm1
    vcvtdq2ps  xmm0, xmm0
%if %3 == 4
    vfmadd231ps %2, xmm0, xmm2
%else
    ; A5 adds the final two blocks serially into t, then adds t to sum(F).
    vxorps     xmm9, xmm9, xmm9
    vfmadd231ss xmm9, xmm0, xmm2
    vmovshdup  xmm0, xmm0
    vmovshdup  xmm2, xmm2
    vfmadd231ss xmm9, xmm0, xmm2
    vaddss     %2, %2, xmm9
%endif
%endmacro

%macro Q4B_TILE 1
    Q4B_DOT 0, xmm10, %1
    cmp     r12, 2
    jb      %%done
    Q4B_DOT 1, xmm11, %1
    cmp     r12, 3
    jb      %%done
    Q4B_DOT 2, xmm12, %1
    cmp     r12, 4
    jb      %%done
    Q4B_DOT 3, xmm13, %1
%%done:
%endmacro

matmul_q4_0_batch_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rsi, r9
    sub     rsi, r8
    jle     .exit
    lea     rdx, [rdx + r8*4]
    mov     rbx, [rel q8b_out_stride]
    mov     r14, rcx
    shr     r14, 4
    shr     rcx, 1
    mov     r15, rcx                    ; K/2 packed bytes
    add     r14, rcx                    ; stride = K/2 + K/16
    mov     r13, rcx
    and     r13, -64                    ; full groups of four blocks
    imul    r8, r14
    lea     rax, [rdi + r8]
    vpbroadcastw ymm15, [rel q8_one16]
    vpbroadcastb ymm14, [rel q4_mask0f]
.row:
    lea     r8, [rax + r15]
    lea     r11, [rel q8b_xq]
    lea     rbp, [rel q8b_xs]
    mov     rdi, rdx
    mov     r12, [rel q8b_n]
.tile:
    vxorps  xmm10, xmm10, xmm10
    vxorps  xmm11, xmm11, xmm11
    vxorps  xmm12, xmm12, xmm12
    vxorps  xmm13, xmm13, xmm13
    xor     r9d, r9d
    xor     r10d, r10d
    test    r13, r13
    jz      .reduce
align 16
.group:
    Q4_NIBBLES ymm4, ymm5, [rax + r10], ymm14
    Q4_NIBBLES ymm6, ymm7, [rax + r10 + 32], ymm14
    vcvtph2ps xmm8, qword [r8 + r9*2]
    Q4B_TILE 4
    add     r9, 4
    add     r10, 64
    cmp     r10, r13
    jb      .group
.reduce:
    vhaddps xmm0, xmm10, xmm11
    vhaddps xmm1, xmm12, xmm13
    vhaddps xmm0, xmm0, xmm1
    cmp     r10, r15
    jne     .split
    vxorps  xmm9, xmm9, xmm9
    vaddps  xmm0, xmm0, xmm9            ; A5: t = +0 when there is no tail
.split:
    vmovaps xmm10, xmm0
    vshufps xmm11, xmm0, xmm0, 0x55
    vshufps xmm12, xmm0, xmm0, 0xAA
    vshufps xmm13, xmm0, xmm0, 0xFF
    cmp     r10, r15
    je      .store
    Q4_NIBBLES ymm4, ymm5, [rax + r10], ymm14
    vmovd   xmm8, [r8 + r9*2]
    vcvtph2ps xmm8, xmm8
    Q4B_TILE 2
.store:
    vmovss  [rdi], xmm10
    cmp     r12, 2
    jb      .next_row
    vmovss  [rdi + rbx], xmm11
    je      .next_row
    vmovss  [rdi + rbx*2], xmm12
    cmp     r12, 4
    jb      .next_row
    lea     rdi, [rdi + rbx*2]
    vmovss  [rdi + rbx], xmm13
    lea     rdi, [rdi + rbx*2]
    add     r11, 4*Q8B_XQ_STRIDE
    add     rbp, 4*Q8B_XS_STRIDE
    sub     r12, 4
    jnz     .tile
.next_row:
    add     rdx, 4
    add     rax, r14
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
%endif

; Thread-pool entry: batched kernel while q8b_n != 0, else the 1-token kernel.
matmul_q8_0_range_any:
    cmp     qword [rel q8b_n], 0
%if !AVX1
    je      matmul_q8_0_range
    cmp     dword [rel g_wtype], 1
    je      matmul_q4_0_batch_range
    cmp     dword [rel g_wtype], 2
    je      matmul_q4k_batch_tiled
    jmp     matmul_q8_0_batch_range
%else
    jne     matmul_q8_0_batch_range
    jmp     matmul_q8_0_range
%endif
%else
matmul_q8_0_range_any:
    jmp     matmul_q8_0_range
%endif

%else
; ----------------------------------------------------------------------------
; void matmul_q8_0_range(const void *W, const float *x, float *out,
;                        uint64 K, uint64 r0, uint64 r1)
; FAST_Q8=0 (legacy): 4-row unrolled AVX2 + FMA Q8_0 x FP32 matmul
; (AVX1=1: the same structure through the isa.inc macros).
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
    PMOVSXBD8 ymm8, xmm8, rax + r13, xmm9
    PMOVSXBD8 ymm12, xmm12, rcx + r13, xmm13
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm12, ymm12
    vmulps    ymm8,  ymm8,  ymm4
    vmulps    ymm12, ymm12, ymm4

    PMOVSXBD8 ymm9, xmm9, rax + r13 + 8, xmm10
    PMOVSXBD8 ymm13, xmm13, rcx + r13 + 8, xmm14
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm13, ymm13
    VFMADD231PS ymm8, ymm9, ymm5, ymm9
    VFMADD231PS ymm12, ymm13, ymm5, ymm13

    PMOVSXBD8 ymm10, xmm10, rax + r13 + 16, xmm11
    PMOVSXBD8 ymm14, xmm14, rcx + r13 + 16, xmm15
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm14, ymm14
    VFMADD231PS ymm8, ymm10, ymm6, ymm10
    VFMADD231PS ymm12, ymm14, ymm6, ymm14

    PMOVSXBD8 ymm11, xmm11, rax + r13 + 24, xmm9
    PMOVSXBD8 ymm15, xmm15, rcx + r13 + 24, xmm13
    vcvtdq2ps ymm11, ymm11
    vcvtdq2ps ymm15, ymm15
    VFMADD231PS ymm8, ymm11, ymm7, ymm11
    VFMADD231PS ymm12, ymm15, ymm7, ymm15

    test    ebp, ebp
    jnz     .s01_f16
    vbroadcastss ymm9,  dword [rdi + r14*4]
    vbroadcastss ymm13, dword [r8 + r14*4]
    jmp     .s01_ok
.s01_f16:
    movzx   ebx, word [rdi + r14*2]
    vmovd   xmm9, ebx
    CVTPH2PS4 xmm9, xmm10
    VBROADCASTSS_R ymm9, xmm9
    movzx   ebx, word [r8 + r14*2]
    vmovd   xmm13, ebx
    CVTPH2PS4 xmm13, xmm14
    VBROADCASTSS_R ymm13, xmm13
.s01_ok:
    VFMADD231PS ymm0, ymm8, ymm9, ymm8
    VFMADD231PS ymm1, ymm12, ymm13, ymm12

    ; --- Interleaved Rows 2 & 3 ---
    PMOVSXBD8 ymm8, xmm8, rdx + r13, xmm9
    PMOVSXBD8 ymm12, xmm12, rsi + r13, xmm13
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm12, ymm12
    vmulps    ymm8,  ymm8,  ymm4
    vmulps    ymm12, ymm12, ymm4

    PMOVSXBD8 ymm9, xmm9, rdx + r13 + 8, xmm10
    PMOVSXBD8 ymm13, xmm13, rsi + r13 + 8, xmm14
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm13, ymm13
    VFMADD231PS ymm8, ymm9, ymm5, ymm9
    VFMADD231PS ymm12, ymm13, ymm5, ymm13

    PMOVSXBD8 ymm10, xmm10, rdx + r13 + 16, xmm11
    PMOVSXBD8 ymm14, xmm14, rsi + r13 + 16, xmm15
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm14, ymm14
    VFMADD231PS ymm8, ymm10, ymm6, ymm10
    VFMADD231PS ymm12, ymm14, ymm6, ymm14

    PMOVSXBD8 ymm11, xmm11, rdx + r13 + 24, xmm9
    PMOVSXBD8 ymm15, xmm15, rsi + r13 + 24, xmm13
    vcvtdq2ps ymm11, ymm11
    vcvtdq2ps ymm15, ymm15
    VFMADD231PS ymm8, ymm11, ymm7, ymm11
    VFMADD231PS ymm12, ymm15, ymm7, ymm15

    test    ebp, ebp
    jnz     .s23_f16
    vbroadcastss ymm9,  dword [r9 + r14*4]
    vbroadcastss ymm13, dword [r10 + r14*4]
    jmp     .s23_ok
.s23_f16:
    movzx   ebx, word [r9 + r14*2]
    vmovd   xmm9, ebx
    CVTPH2PS4 xmm9, xmm10
    VBROADCASTSS_R ymm9, xmm9
    movzx   ebx, word [r10 + r14*2]
    vmovd   xmm13, ebx
    CVTPH2PS4 xmm13, xmm14
    VBROADCASTSS_R ymm13, xmm13
.s23_ok:
    VFMADD231PS ymm2, ymm8, ymm9, ymm8
    VFMADD231PS ymm3, ymm12, ymm13, ymm12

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
    PMOVSXBD8 ymm8, xmm8, rax + r13, xmm12
    PMOVSXBD8 ymm9, xmm9, rax + r13 + 8, xmm12
    PMOVSXBD8 ymm10, xmm10, rax + r13 + 16, xmm12
    PMOVSXBD8 ymm11, xmm11, rax + r13 + 24, xmm12
    vcvtdq2ps ymm8,  ymm8
    vcvtdq2ps ymm9,  ymm9
    vcvtdq2ps ymm10, ymm10
    vcvtdq2ps ymm11, ymm11
    vmulps    ymm8,  ymm8,  [r11 + r12]
    VFMADD231PS ymm8, ymm9, [r11 + r12 + 32], ymm9
    VFMADD231PS ymm8, ymm10, [r11 + r12 + 64], ymm10
    VFMADD231PS ymm8, ymm11, [r11 + r12 + 96], ymm11
    test    ebp, ebp
    jnz     .s1_f16
    vbroadcastss ymm12, dword [rdi + r14*4]
    jmp     .s1_ok
.s1_f16:
    movzx   ebx, word [rdi + r14*2]
    vmovd   xmm12, ebx
    CVTPH2PS4 xmm12, xmm13
    VBROADCASTSS_R ymm12, xmm12
.s1_ok:
    VFMADD231PS ymm0, ymm8, ymm12, ymm8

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

%if FAST_Q8 == 0
matmul_q8_0_range_any:
    jmp     matmul_q8_0_range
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
    VFMADD231PS ymm0, ymm4, [rsi + rax], ymm4
    VFMADD231PS ymm1, ymm5, [rsi + rax + 32], ymm5
    VFMADD231PS ymm2, ymm6, [rsi + rax + 64], ymm6
    VFMADD231PS ymm3, ymm7, [rsi + rax + 96], ymm7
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
    VBROADCASTSS_R ymm0, xmm0
    shl     rdx, 2
    xor     eax, eax
.lp:
    cmp     rax, rdx
    jae     .done
    vmovups ymm1, [rdi + rax]
    vmovups ymm2, [rdi + rax + 32]
    vmovups ymm3, [rdi + rax + 64]
    vmovups ymm4, [rdi + rax + 96]
    VFMADD231PS ymm1, ymm0, [rsi + rax], ymm5
    VFMADD231PS ymm2, ymm0, [rsi + rax + 32], ymm6
    VFMADD231PS ymm3, ymm0, [rsi + rax + 64], ymm7
    VFMADD231PS ymm4, ymm0, [rsi + rax + 96], ymm8
    vmovups [rdi + rax], ymm1
    vmovups [rdi + rax + 32], ymm2
    vmovups [rdi + rax + 64], ymm3
    vmovups [rdi + rax + 96], ymm4
    add     rax, 128
    jmp     .lp
.done:
    ret

%if FAST_Q8
section .rodata
align 32
q8_pack_perm: dd 0, 4, 1, 5, 2, 6, 3, 7
q8_abs_mask:  dd 0x7FFFFFFF
q8_f127:      dd 127.0
q8_inv_127:   dd 0.007874015748031496       ; 1.0f / 127.0f
q8_one16:     dw 1
q8_min_i8:    db -127
%if AVX1
align 16
q8_one16x8:   times 8 dw 1
q8_min_i8x16: times 16 db -127
q4_mask0f:    times 16 db 0x0F
q4_eight:     times 16 db 8
%else
q4_mask0f:    db 0x0F
q4_eight:     db 8
q8_one8:      db 1
align 32
q4k_sh_sc:    dd 0, 2, 4, 6, 8, 10, 12, 14
q4k_sh_m:     dd 16, 18, 20, 22, 24, 26, 28, 30
q4k_dw3:      times 8 dd 3
%ifndef QWEN35
align 64
q8r_iota:     dd 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
q8r_plo:      dq 0, 1, 8, 9, 4, 5, 12, 13      ; q8r_vnni_range transpose:
q8r_phi:      dq 2, 3, 10, 11, 6, 7, 14, 15    ; chunks of two registers
q8r_x80:      db 0x80
%endif
%endif
%ifdef Q1_CPU
align 32
q1_byte_lanes:
    times 8 db 0
    times 8 db 1
    times 8 db 2
    times 8 db 3
q1_bit_lanes: times 4 db 1, 2, 4, 8, 16, 32, 64, 128
%endif
align 8
q8_xq_ptr:    dq q8_xq                  ; for unit tests (test_q4)
q8_xs_ptr:    dq q8_xs
%if !AVX1
q8_xsum_ptr:  dq q8_xsum
%endif
%endif

%if AVX1
section .rodata
align 16
f16_sign_mask: times 4 dd 0x00008000
f16_magic:     times 4 dd 0x77800000    ; 2^112
%endif

section .bss
alignb 64
g_fp16_scales: resd 1
g_wtype:      resd 1                    ; 0 = Q8_0, 1 = Q4_0, 2 = Q4_K, 3 = Q1_0
%if FAST_Q8
alignb 64
q8_xq:        resb Q8_MAX_K
alignb 64
q8_xs:        resb (Q8_MAX_K / 32) * 4
%if !AVX1
alignb 64
q8_xsum:      resb (Q8_MAX_K / 32) * 4
%endif
%ifndef QWEN35
alignb 64
q8b_xq:       resb Q8B_MAX_N * Q8B_XQ_STRIDE
alignb 64
q8b_xs:       resb Q8B_MAX_N * Q8B_XS_STRIDE
alignb 64
q8b_xc:       resb Q8B_MAX_N * Q8B_XS_STRIDE    ; per token: -128 * block code sums
%if !AVX1
alignb 64
q8b_xsum:     resb Q8B_MAX_N * Q8B_XS_STRIDE    ; per token: xs * block code sums (Q4_K)
%endif
g_q8vnni:     resd 1                    ; 1: q8r_vnni_range (matmul_set_fp16)
%endif
%endif
alignb 8
q8b_n:          resq 1                  ; 0 = 1-token matmul, else batch size
q8b_out_stride: resq 1                  ; bytes between tokens' output vectors
