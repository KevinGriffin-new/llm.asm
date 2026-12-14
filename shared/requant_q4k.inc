; ============================================================================
; requant_q4k.inc -- Q8_0 rows -> Q4_K rows (asm layout), AVX2 + FMA + F16C.
; Included by matmul.asm (FAST_Q8=1, !AVX1). Used to build a Q4_K LM head in
; RAM from a model's Q8_0 head (tied embedding or untied lm_head) at run time
; ("/head q4k" on the OS, "--lm-head q4k" on Linux), with no new model file.
;
; void requant_q4k_range(const void *W /*rdi*/, (rsi unused), void *dst /*rdx*/,
;                        uint64 K /*rcx*/, uint64 r0 /*r8*/, uint64 r1 /*r9*/)
;   Rows r0 .. r1-1 of the per-row split Q8_0 matrix W (fp16 scales, stride
;   K + K/16) are dequantized and re-quantized to Q4_K, stride K/2 + K/16,
;   into dst. K must be a multiple of 256. Runs as a thread-pool job:
;   matmul_set_wq4(WTYPE_REQ_Q4K), then tp_matmul_q8_0(W, any x, dst, M, K).
;
; Per row, the same algorithm as scripts/export_weights.py _quantize_q4k_rows
; (llama.cpp make_qkx2_quants: a 21-step scale search per 32-weight
; sub-block minimizing the weighted squared error, then 6-bit sub-block
; scales/mins against fp16 super-block d/dmin):
;   weights w = imp[k] * sqrt(sigma2 + x^2)   when g_rq_impT != 0
;               (sigma2 = mean x^2 of the row; imp transposed per super-block)
;             = sqrt(mean_32 x^2) + |x|        otherwise.
; Provenance: the algorithm (make_qkx2_quants and the Q4_K 6-bit scale/min
; packing) is the one of ggml / llama.cpp (MIT, Copyright (c) 2023-2024 The ggml
; authors, https://github.com/ggml-org/llama.cpp), which scripts/export_weights.py
; already implements for the Q4_K layers. This assembly follows that Python
; code; the 8-lane layout and the thread-pool job are this project's own.
;
; The float summation order differs from NumPy's (pairwise), so a few scale
; choices can differ from the Python reference at ties; the format is exact.
;
; The 8 sub-blocks of a super-block are processed in the 8 lanes of a ymm:
; the super-block is dequantized and transposed to T[i][j] (i = weight
; 0..31 of sub-block j), so every per-sub-block sum is a plain vector add.
; ============================================================================

; WTYPE_REQ_Q4K (4) is defined in constants.inc

%define RQ_T     0                      ; [32][8] f32  x
%define RQ_CT    1024                   ; [32][8] f32  x - xmin
%define RQ_WT    2048                   ; [32][8] f32  w
%define RQ_WXT   3072                   ; [32][8] f32  w * x
%define RQ_LT    4096                   ; [32][8] f32  l (codes of the current step)
%define RQ_SW    5120                   ; ymm  sum w
%define RQ_SX    5152                   ; ymm  sum w x
%define RQ_BS    5184                   ; ymm  best scale
%define RQ_BM    5216                   ; ymm  best min (<= 0)
%define RQ_BE    5248                   ; ymm  best error
%define RQ_RNG   5280                   ; ymm  xmax - xmin (1 if 0)
%define RQ_SC    5312                   ; 8 x i32 6-bit scales
%define RQ_MN    5344                   ; 8 x i32 6-bit mins
%define RQ_OK    5376                   ; ymm  D > 0 mask of the current step
%define RQ_SAVE  5408
%define RQ_SRC   5416
%define RQ_DST   5424
%define RQ_LEFT  5432
%define RQ_SB    5440
%define RQ_SIG   5448
%define RQ_IMPT  5456
%define RQ_FRAME 5504

; One row j of an 8x8 tile: ymm%1 = x[sub-block j][c*8 .. c*8+7]
%macro RQ_LOADROW 1
    movzx      eax, word [r9 + 2 * %1]
    vmovd      xmm8, eax
    vcvtph2ps  xmm8, xmm8
    vbroadcastss ymm8, xmm8
    vpmovsxbd  ymm%1, qword [r10 + r11 + 32 * %1]
    vcvtdq2ps  ymm%1, ymm%1
    vmulps     ymm%1, ymm%1, ymm8
%endmacro

requant_q4k_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rax, rsp
    sub     rsp, RQ_FRAME + 32
    and     rsp, -32
    mov     [rsp + RQ_SAVE], rax

    mov     rsi, r9
    sub     rsi, r8
    jle     .exit
    mov     [rsp + RQ_LEFT], rsi
    mov     r15, rcx                    ; K
    mov     r12, rcx
    shr     r12, 4                      ; K/16
    lea     r13, [rcx + r12]            ; Q8_0 row stride
    mov     r14, rcx
    shr     r14, 1
    add     r14, r12                    ; Q4_K row stride
    mov     rax, r8
    imul    rax, r13
    add     rdi, rax
    mov     [rsp + RQ_SRC], rdi
    mov     rax, r8
    imul    rax, r14
    add     rdx, rax
    mov     [rsp + RQ_DST], rdx

.row:
    ; ---- sigma2 = sum(x^2) / K over the row
    mov     rdi, [rsp + RQ_SRC]
    lea     r12, [rdi + r15]            ; fp16 scales
    vxorps  xmm4, xmm4, xmm4
    xor     ecx, ecx
.sig_lp:
    movzx   eax, word [r12 + rcx * 2]
    vmovd   xmm5, eax
    vcvtph2ps xmm5, xmm5
    vbroadcastss ymm5, xmm5
    mov     rax, rcx
    shl     rax, 5
    vpmovsxbd ymm0, qword [rdi + rax]
    vpmovsxbd ymm1, qword [rdi + rax + 8]
    vpmovsxbd ymm2, qword [rdi + rax + 16]
    vpmovsxbd ymm3, qword [rdi + rax + 24]
    vcvtdq2ps ymm0, ymm0
    vcvtdq2ps ymm1, ymm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vmulps  ymm0, ymm0, ymm5
    vmulps  ymm1, ymm1, ymm5
    vmulps  ymm2, ymm2, ymm5
    vmulps  ymm3, ymm3, ymm5
    vfmadd231ps ymm4, ymm0, ymm0
    vfmadd231ps ymm4, ymm1, ymm1
    vfmadd231ps ymm4, ymm2, ymm2
    vfmadd231ps ymm4, ymm3, ymm3
    inc     rcx
    mov     rax, rcx
    shl     rax, 5
    cmp     rax, r15
    jb      .sig_lp
    vextractf128 xmm5, ymm4, 1
    vaddps  xmm4, xmm4, xmm5
    vhaddps xmm4, xmm4, xmm4
    vhaddps xmm4, xmm4, xmm4
    vcvtsi2ss xmm5, xmm5, r15
    vdivss  xmm4, xmm4, xmm5
    vmovss  [rsp + RQ_SIG], xmm4
    mov     qword [rsp + RQ_SB], 0

.sb:
    ; ---- dequantize + transpose the super-block: T[i][j]
    mov     rdi, [rsp + RQ_SRC]
    mov     rbx, [rsp + RQ_SB]
    lea     r10, [rbx * 8]
    shl     r10, 5                      ; sb * 256
    add     r10, rdi                    ; super-block int8 weights
    lea     r9, [rdi + r15]
    mov     rax, rbx
    shl     rax, 4
    add     r9, rax                     ; its 8 fp16 scales
    xor     r11d, r11d                  ; c * 8
.tc:
    RQ_LOADROW 0
    RQ_LOADROW 1
    RQ_LOADROW 2
    RQ_LOADROW 3
    RQ_LOADROW 4
    RQ_LOADROW 5
    RQ_LOADROW 6
    RQ_LOADROW 7
    vunpcklps ymm8, ymm0, ymm1
    vunpckhps ymm9, ymm0, ymm1
    vunpcklps ymm10, ymm2, ymm3
    vunpckhps ymm11, ymm2, ymm3
    vunpcklps ymm12, ymm4, ymm5
    vunpckhps ymm13, ymm4, ymm5
    vunpcklps ymm14, ymm6, ymm7
    vunpckhps ymm15, ymm6, ymm7
    vshufps ymm0, ymm8, ymm10, 0x44
    vshufps ymm1, ymm8, ymm10, 0xEE
    vshufps ymm2, ymm9, ymm11, 0x44
    vshufps ymm3, ymm9, ymm11, 0xEE
    vshufps ymm4, ymm12, ymm14, 0x44
    vshufps ymm5, ymm12, ymm14, 0xEE
    vshufps ymm6, ymm13, ymm15, 0x44
    vshufps ymm7, ymm13, ymm15, 0xEE
    vperm2f128 ymm8,  ymm0, ymm4, 0x20
    vperm2f128 ymm9,  ymm1, ymm5, 0x20
    vperm2f128 ymm10, ymm2, ymm6, 0x20
    vperm2f128 ymm11, ymm3, ymm7, 0x20
    vperm2f128 ymm12, ymm0, ymm4, 0x31
    vperm2f128 ymm13, ymm1, ymm5, 0x31
    vperm2f128 ymm14, ymm2, ymm6, 0x31
    vperm2f128 ymm15, ymm3, ymm7, 0x31
    mov     rax, r11
    shl     rax, 5
    vmovaps [rsp + rax + RQ_T + 0],   ymm8
    vmovaps [rsp + rax + RQ_T + 32],  ymm9
    vmovaps [rsp + rax + RQ_T + 64],  ymm10
    vmovaps [rsp + rax + RQ_T + 96],  ymm11
    vmovaps [rsp + rax + RQ_T + 128], ymm12
    vmovaps [rsp + rax + RQ_T + 160], ymm13
    vmovaps [rsp + rax + RQ_T + 192], ymm14
    vmovaps [rsp + rax + RQ_T + 224], ymm15
    add     r11, 8
    cmp     r11, 32
    jb      .tc

    ; ---- per sub-block (lane) xmin, xmax, sum x^2
    vmovaps ymm0, [rsp + RQ_T]          ; min
    vmovaps ymm1, ymm0                  ; max
    vmulps  ymm2, ymm0, ymm0            ; sum x^2
    mov     eax, 32
.mm_lp:
    vmovaps ymm3, [rsp + rax + RQ_T]
    vminps  ymm0, ymm0, ymm3
    vmaxps  ymm1, ymm1, ymm3
    vfmadd231ps ymm2, ymm3, ymm3
    add     eax, 32
    cmp     eax, 1024
    jb      .mm_lp
    vxorps  ymm15, ymm15, ymm15
    vminps  ymm0, ymm0, ymm15           ; xmin = min(min x, 0)
    vsubps  ymm3, ymm1, ymm0            ; xmax - xmin
    vcmpps  ymm4, ymm3, ymm15, 0x1E     ; > 0
    vbroadcastss ymm5, [rel rq_one]
    vblendvps ymm3, ymm5, ymm3, ymm4    ; rng
    vmovaps [rsp + RQ_RNG], ymm3
    vmovaps [rsp + RQ_BM], ymm0         ; best_m = xmin
    vbroadcastss ymm5, [rel rq_f15]
    vdivps  ymm6, ymm3, ymm5
    vmovaps [rsp + RQ_BS], ymm6         ; best_s = rng / 15
    vdivps  ymm13, ymm5, ymm3           ; 15 / rng (initial codes)
    vmovaps ymm9, ymm0                  ; xmin
    ; weights: imp mode or sqrt(mean x^2) + |x|
    mov     rax, [rel g_rq_impT]
    test    rax, rax
    jz      .w_av
    mov     rcx, rbx
    shl     rcx, 10                     ; sb * 256 * 4
    add     rax, rcx
    vbroadcastss ymm10, [rsp + RQ_SIG]
    jmp     .w_go
.w_av:
    vbroadcastss ymm5, [rel rq_f32]
    vdivps  ymm2, ymm2, ymm5
    vsqrtps ymm10, ymm2                 ; av per lane
.w_go:
    mov     [rsp + RQ_IMPT], rax
    vbroadcastss ymm14, [rel q8_abs_mask]
    vxorps  ymm11, ymm11, ymm11         ; sw
    vxorps  ymm12, ymm12, ymm12         ; sx
    xor     ecx, ecx
.w_lp:
    vmovaps ymm0, [rsp + rcx + RQ_T]
    test    rax, rax
    jz      .w_lp_av
    vmulps  ymm1, ymm0, ymm0
    vaddps  ymm1, ymm1, ymm10           ; sigma2 + x^2
    vsqrtps ymm1, ymm1
    vmulps  ymm1, ymm1, [rax + rcx]     ; imp * sqrt(...)
    jmp     .w_have
.w_lp_av:
    vandps  ymm1, ymm0, ymm14
    vaddps  ymm1, ymm1, ymm10           ; av + |x|
.w_have:
    vmovaps [rsp + rcx + RQ_WT], ymm1
    vmulps  ymm2, ymm1, ymm0
    vmovaps [rsp + rcx + RQ_WXT], ymm2
    vsubps  ymm3, ymm0, ymm9
    vmovaps [rsp + rcx + RQ_CT], ymm3
    vaddps  ymm11, ymm11, ymm1
    vaddps  ymm12, ymm12, ymm2
    add     ecx, 32
    cmp     ecx, 1024
    jb      .w_lp
    vmovaps [rsp + RQ_SW], ymm11
    vmovaps [rsp + RQ_SX], ymm12

    ; ---- initial error: l = clip(rint(c * 15/rng)), s = rng/15, m = xmin
    vbroadcastss ymm14, [rel rq_f15]
    vmovaps ymm9, [rsp + RQ_BS]
    vmovaps ymm8, [rsp + RQ_BM]
    vxorps  ymm7, ymm7, ymm7
    xor     ecx, ecx
.e0_lp:
    vmulps  ymm0, ymm13, [rsp + rcx + RQ_CT]
    vroundps ymm0, ymm0, 0
    vmaxps  ymm0, ymm0, ymm15
    vminps  ymm0, ymm0, ymm14
    vmulps  ymm0, ymm0, ymm9
    vaddps  ymm0, ymm0, ymm8
    vsubps  ymm0, ymm0, [rsp + rcx + RQ_T]
    vmulps  ymm0, ymm0, ymm0
    vmulps  ymm0, ymm0, [rsp + rcx + RQ_WT]
    vaddps  ymm7, ymm7, ymm0
    add     ecx, 32
    cmp     ecx, 1024
    jb      .e0_lp
    vmovaps [rsp + RQ_BE], ymm7

    ; ---- 21-step search: iscale = (14 + 0.1 k) / rng
    xor     ebx, ebx
.it:
    lea     rax, [rel rq_iscale]
    vbroadcastss ymm13, [rax + rbx * 4]
    vdivps  ymm13, ymm13, [rsp + RQ_RNG]
    vxorps  ymm12, ymm12, ymm12         ; sl
    vxorps  ymm11, ymm11, ymm11         ; sl2
    vxorps  ymm10, ymm10, ymm10         ; sxl
    xor     ecx, ecx
.p1:
    vmulps  ymm0, ymm13, [rsp + rcx + RQ_CT]
    vroundps ymm0, ymm0, 0
    vmaxps  ymm0, ymm0, ymm15
    vminps  ymm0, ymm0, ymm14
    vmovaps [rsp + rcx + RQ_LT], ymm0
    vmulps  ymm1, ymm0, [rsp + rcx + RQ_WT]     ; w l
    vaddps  ymm12, ymm12, ymm1
    vmulps  ymm2, ymm1, ymm0
    vaddps  ymm11, ymm11, ymm2
    vmulps  ymm3, ymm0, [rsp + rcx + RQ_WXT]    ; w x l
    vaddps  ymm10, ymm10, ymm3
    add     ecx, 32
    cmp     ecx, 1024
    jb      .p1
    vbroadcastss ymm7, [rel rq_one]
    vmulps  ymm0, ymm11, [rsp + RQ_SW]          ; sw * sl2
    vmulps  ymm1, ymm12, ymm12                  ; sl * sl
    vsubps  ymm0, ymm0, ymm1                    ; D
    vcmpps  ymm2, ymm0, ymm15, 0x1E             ; ok = D > 0
    vmovaps [rsp + RQ_OK], ymm2
    vblendvps ymm0, ymm7, ymm0, ymm2            ; Ds
    vmulps  ymm3, ymm10, [rsp + RQ_SW]          ; sw * sxl
    vmulps  ymm4, ymm12, [rsp + RQ_SX]          ; sx * sl
    vsubps  ymm3, ymm3, ymm4
    vdivps  ymm3, ymm3, ymm0                    ; s
    vmulps  ymm4, ymm11, [rsp + RQ_SX]          ; sl2 * sx
    vmulps  ymm5, ymm12, ymm10                  ; sl * sxl
    vsubps  ymm4, ymm4, ymm5
    vdivps  ymm4, ymm4, ymm0                    ; m
    vcmpps  ymm5, ymm4, ymm15, 0x1E             ; m > 0
    vcmpps  ymm6, ymm11, ymm15, 0x1E
    vblendvps ymm6, ymm7, ymm11, ymm6           ; sl2 > 0 ? sl2 : 1
    vdivps  ymm6, ymm10, ymm6                   ; sxl / sl2
    vblendvps ymm9, ymm3, ymm6, ymm5            ; s
    vblendvps ymm8, ymm4, ymm15, ymm5           ; m (0 when it was > 0)
    vxorps  ymm7, ymm7, ymm7
    xor     ecx, ecx
.p2:
    vmulps  ymm0, ymm9, [rsp + rcx + RQ_LT]
    vaddps  ymm0, ymm0, ymm8
    vsubps  ymm0, ymm0, [rsp + rcx + RQ_T]
    vmulps  ymm0, ymm0, ymm0
    vmulps  ymm0, ymm0, [rsp + rcx + RQ_WT]
    vaddps  ymm7, ymm7, ymm0
    add     ecx, 32
    cmp     ecx, 1024
    jb      .p2
    vcmpps  ymm1, ymm7, [rsp + RQ_BE], 0x11     ; err < best (LT_OQ)
    vandps  ymm1, ymm1, [rsp + RQ_OK]
    vmovaps ymm2, [rsp + RQ_BS]
    vblendvps ymm2, ymm2, ymm9, ymm1
    vmovaps [rsp + RQ_BS], ymm2
    vmovaps ymm2, [rsp + RQ_BM]
    vblendvps ymm2, ymm2, ymm8, ymm1
    vmovaps [rsp + RQ_BM], ymm2
    vmovaps ymm2, [rsp + RQ_BE]
    vblendvps ymm2, ymm2, ymm7, ymm1
    vmovaps [rsp + RQ_BE], ymm2
    inc     ebx
    cmp     ebx, 21
    jb      .it

    ; ---- sc = max(s, 0), mn = max(-m, 0); fp16 d = max sc / 63, dmin = max mn / 63
    mov     rdx, [rsp + RQ_DST]
    mov     rbx, [rsp + RQ_SB]
    mov     r12, r15
    shr     r12, 1
    add     r12, rdx
    mov     rax, rbx
    shl     rax, 4
    add     r12, rax                    ; super-block header
    vmaxps  ymm10, ymm15, [rsp + RQ_BS]         ; sc
    vsubps  ymm11, ymm15, [rsp + RQ_BM]
    vmaxps  ymm11, ymm11, ymm15                 ; mn
    vbroadcastss ymm7, [rel rq_one]
    vbroadcastss ymm6, [rel rq_f63]
%macro RQ_SUPER 4                       ; %1/%2 = lane values (ymm/xmm), %3 = header byte offset, %4 = out ymm (d broadcast)
    vextractf128 xmm0, %1, 1
    vmaxps  xmm0, xmm0, %2
    vshufps xmm1, xmm0, xmm0, 0x4E
    vmaxps  xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 0xB1
    vmaxps  xmm0, xmm0, xmm1
    vdivss  xmm0, xmm0, xmm6            ; max / 63
    vcvtps2ph xmm0, xmm0, 0
    vmovd   eax, xmm0
    mov     [r12 + %3], ax
    vcvtph2ps xmm0, xmm0
    vbroadcastss %4, xmm0               ; d (as fp32)
%endmacro
    RQ_SUPER ymm10, xmm10, 0, ymm12            ; d
    RQ_SUPER ymm11, xmm11, 2, ymm13            ; dmin
    vbroadcastss ymm14, [rel rq_f63]
    ; scq = clip(rint(sc / (d > 0 ? d : 1)), 0, 63)
    vcmpps  ymm0, ymm12, ymm15, 0x1E
    vblendvps ymm0, ymm7, ymm12, ymm0
    vdivps  ymm0, ymm10, ymm0
    vroundps ymm0, ymm0, 0
    vmaxps  ymm0, ymm0, ymm15
    vminps  ymm0, ymm0, ymm14
    vmulps  ymm8, ymm12, ymm0           ; s_eff = d * scq
    vcvttps2dq ymm0, ymm0
    vmovdqa [rsp + RQ_SC], ymm0
    vcmpps  ymm0, ymm13, ymm15, 0x1E
    vblendvps ymm0, ymm7, ymm13, ymm0
    vdivps  ymm0, ymm11, ymm0
    vroundps ymm0, ymm0, 0
    vmaxps  ymm0, ymm0, ymm15
    vminps  ymm0, ymm0, ymm14
    vmulps  ymm9, ymm13, ymm0           ; m_eff = dmin * mnq
    vcvttps2dq ymm0, ymm0
    vmovdqa [rsp + RQ_MN], ymm0
    ; header bytes 4..11 and the high-bit dword at 12
    xor     r8d, r8d                    ; hi
    xor     ecx, ecx
.hb:
    mov     eax, [rsp + RQ_SC + rcx * 4]
    mov     r9d, [rsp + RQ_MN + rcx * 4]
    mov     r10d, eax
    and     r10d, 15
    mov     r11d, r9d
    and     r11d, 15
    shl     r11d, 4
    or      r10d, r11d
    mov     [r12 + 4 + rcx], r10b
    mov     r10d, ecx
    add     r10d, r10d                  ; 2j
    shr     eax, 4
    and     eax, 3
    shr     r9d, 4
    and     r9d, 3
    shl     r9d, 16
    or      eax, r9d
    xchg    ecx, r10d
    shl     eax, cl
    xchg    ecx, r10d
    or      r8d, eax
    inc     ecx
    cmp     ecx, 8
    jb      .hb
    mov     [r12 + 12], r8d

    ; ---- codes q = clip(rint((x + m_eff) / s_eff), 0, 15), 0 where s_eff == 0
    vcmpps  ymm10, ymm8, ymm15, 0x1E    ; s_eff > 0
    vblendvps ymm11, ymm7, ymm8, ymm10  ; divisor
    vbroadcastss ymm14, [rel rq_f15]
    vmovdqu ymm12, [rel rq_sh4]
    mov     r9, rbx
    shl     r9, 7
    add     r9, rdx                     ; packed codes of the super-block
    xor     ecx, ecx                    ; i
.q_lp:
    mov     eax, ecx
    shl     eax, 5
    vaddps  ymm0, ymm9, [rsp + rax + RQ_T]
    vdivps  ymm0, ymm0, ymm11
    vroundps ymm0, ymm0, 0
    vmaxps  ymm0, ymm0, ymm15
    vminps  ymm0, ymm0, ymm14
    vandps  ymm0, ymm0, ymm10
    vcvttps2dq ymm0, ymm0
    vpsllvd ymm0, ymm0, ymm12           ; odd sub-blocks -> high nibble
    vphaddd ymm0, ymm0, ymm0            ; [b0 b1 b0 b1 | b2 b3 b2 b3]
    vmovd   eax, xmm0
    mov     [r9 + rcx], al
    vpextrd eax, xmm0, 1
    mov     [r9 + rcx + 32], al
    vextracti128 xmm1, ymm0, 1
    vmovd   eax, xmm1
    mov     [r9 + rcx + 64], al
    vpextrd eax, xmm1, 1
    mov     [r9 + rcx + 96], al
    inc     ecx
    cmp     ecx, 32
    jb      .q_lp

    ; ---- next super-block / row
    mov     rax, [rsp + RQ_SB]
    inc     rax
    mov     [rsp + RQ_SB], rax
    shl     rax, 8
    cmp     rax, r15
    jb      .sb
    add     [rsp + RQ_SRC], r13
    add     [rsp + RQ_DST], r14
    dec     qword [rsp + RQ_LEFT]
    jnz     .row

.exit:
    vzeroupper
    mov     rsp, [rsp + RQ_SAVE]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .rodata
align 32
rq_sh4:    dd 0, 4, 0, 4, 0, 4, 0, 4
rq_iscale: dd 0x41600000, 0x4161999A, 0x41633333, 0x4164CCCD, 0x41666666, 0x41680000, 0x4169999A
           dd 0x416B3333, 0x416CCCCD, 0x416E6666, 0x41700000, 0x4171999A, 0x41733333, 0x4174CCCD
           dd 0x41766666, 0x41780000, 0x4179999A, 0x417B3333, 0x417CCCCD, 0x417E6666, 0x41800000
rq_one:    dd 1.0
rq_f15:    dd 15.0
rq_f32:    dd 32.0
rq_f63:    dd 63.0

section .bss
alignb 8
g_rq_impT: resq 1                       ; transposed importance (K floats) or 0

section .text
