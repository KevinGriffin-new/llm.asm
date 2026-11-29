; ============================================================================
; matmul_tile.asm — included from matmul.asm (FAST_Q8=1 only)
;
; Weight-reuse tiling: one weight-row / weight-block load is applied to
; g_tile_n (2..4) already-quantized activation vectors in q8_xq/q8_xs/q8_xsum
; slots. Decode keeps using matmul_q8_0_range (g_tile_n = 0 or 1).
;
; out[t][row] is stored at out_base + t * g_tile_ostride + row * 4, with
; out_base already advanced by r0*4. Per-token arithmetic follows the same
; block order as the single-vector kernels, so results should be bit-identical
; to n separate matmul_*_range calls.
; ============================================================================

matmul_set_tile:
    mov     [rel g_tile_n], edi
    mov     [rel g_tile_ostride], rsi
    mov     [rel g_tile_xstride], rdx
    ret

matmul_q8_0_range_tile:
    cmp     dword [rel g_tile_n], 2
    jb      matmul_q8_0_range
    cmp     dword [rel g_wq4], 2
    je      matmul_q4k_range_tile
    cmp     dword [rel g_wq4], 1
    je      matmul_q4_0_range_tile
    cmp     dword [rel g_fp16_scales], 0
    jne     matmul_q8_fp16_range_tile
    jmp     matmul_q8_fp32_range_tile

; horizontal sum of ymm4 (8 floats) -> dword [rbp]. Clobbers xmm4, xmm5.
tile_hsum_store:
    vhaddps ymm4, ymm4, ymm4
    vhaddps ymm4, ymm4, ymm4
    vextractf128 xmm5, ymm4, 1
    vaddss  xmm4, xmm4, xmm5
    vmovss  [rbp], xmm4
    ret

; ============================================================================
; Q8_0, v2 fp16 scales
; ============================================================================
matmul_q8_fp16_range_tile:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8

    mov     rsi, r9
    sub     rsi, r8
    jle     .exit
    lea     rdx, [rdx + r8 * 4]
    vpbroadcastw ymm15, [rel q8_one16]
    mov     r15, rcx
    mov     r13, rcx
    and     r13, -32
    mov     r14, rcx
    shr     r14, 4
    add     r14, rcx
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi
    mov     r10d, [rel g_tile_n]
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]

align 16
.row:
    lea     r12, [rax + r14]
    lea     r8,  [rax + r15]
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx
    xor     r9d, r9d

align 16
.blk:
    cmp     rbx, r13
    jae     .red
    Q8_PREFETCH [r8 + rbx]
    movzx   ecx, word [r8 + r9]
    vmovd   xmm14, ecx
    vcvtph2ps xmm14, xmm14

    vmovdqa    ymm4, [r11 + rbx]
    vpabsb     ymm5, ymm4
    vmovdqu    ymm6, [rax + rbx]
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    vmulss     xmm8, xmm14, [rbp + r9*2]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm0, ymm6, ymm8

    vmovdqa    ymm4, [r11 + Q8_MAX_K + rbx]
    vpabsb     ymm5, ymm4
    vmovdqu    ymm6, [rax + rbx]
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    vmulss     xmm8, xmm14, [rbp + Q8_XS_STRIDE + r9*2]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm1, ymm6, ymm8

    cmp     r10d, 3
    jb      .blk_next

    vmovdqa    ymm4, [r11 + 2*Q8_MAX_K + rbx]
    vpabsb     ymm5, ymm4
    vmovdqu    ymm6, [rax + rbx]
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    vmulss     xmm8, xmm14, [rbp + 2*Q8_XS_STRIDE + r9*2]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm2, ymm6, ymm8

    cmp     r10d, 4
    jb      .blk_next

    vmovdqa    ymm4, [r11 + 3*Q8_MAX_K + rbx]
    vpabsb     ymm5, ymm4
    vmovdqu    ymm6, [rax + rbx]
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    vmulss     xmm8, xmm14, [rbp + 3*Q8_XS_STRIDE + r9*2]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm3, ymm6, ymm8

.blk_next:
    add     rbx, 32
    add     r9, 2
    jmp     .blk

.red:
    mov     rdi, rdx
    vmovaps ymm4, ymm0
    mov     rbp, rdi
    call    tile_hsum_store
    add     rdi, [rel g_tile_ostride]
    vmovaps ymm4, ymm1
    mov     rbp, rdi
    call    tile_hsum_store
    cmp     r10d, 3
    jb      .row_next
    add     rdi, [rel g_tile_ostride]
    vmovaps ymm4, ymm2
    mov     rbp, rdi
    call    tile_hsum_store
    cmp     r10d, 4
    jb      .row_next
    add     rdi, [rel g_tile_ostride]
    vmovaps ymm4, ymm3
    mov     rbp, rdi
    call    tile_hsum_store
.row_next:
    lea     rbp, [rel q8_xs]            ; restore xs base (clobbered by hsum)
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row

.exit:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Q8_0, v1 fp32 scales
; ============================================================================
matmul_q8_fp32_range_tile:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8

    mov     rsi, r9
    sub     rsi, r8
    jle     .exit
    lea     rdx, [rdx + r8 * 4]
    vpbroadcastw ymm15, [rel q8_one16]
    mov     r15, rcx
    mov     r13, rcx
    and     r13, -32
    mov     r14, rcx
    shr     r14, 3
    add     r14, rcx
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi
    mov     r10d, [rel g_tile_n]
    lea     r11, [rel q8_xq]
    lea     rbp, [rel q8_xs]

align 16
.row:
    lea     r12, [rax + r14]
    lea     r8,  [rax + r15]
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx
    xor     r9d, r9d

align 16
.blk:
    cmp     rbx, r13
    jae     .red
    vmovss  xmm14, [r8 + r9]

    vmovdqa    ymm4, [r11 + rbx]
    vpabsb     ymm5, ymm4
    vmovdqu    ymm6, [rax + rbx]
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    vmulss     xmm8, xmm14, [rbp + r9]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm0, ymm6, ymm8

    vmovdqa    ymm4, [r11 + Q8_MAX_K + rbx]
    vpabsb     ymm5, ymm4
    vmovdqu    ymm6, [rax + rbx]
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    vmulss     xmm8, xmm14, [rbp + Q8_XS_STRIDE + r9]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm1, ymm6, ymm8

    cmp     r10d, 3
    jb      .blk_next
    vmovdqa    ymm4, [r11 + 2*Q8_MAX_K + rbx]
    vpabsb     ymm5, ymm4
    vmovdqu    ymm6, [rax + rbx]
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    vmulss     xmm8, xmm14, [rbp + 2*Q8_XS_STRIDE + r9]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm2, ymm6, ymm8

    cmp     r10d, 4
    jb      .blk_next
    vmovdqa    ymm4, [r11 + 3*Q8_MAX_K + rbx]
    vpabsb     ymm5, ymm4
    vmovdqu    ymm6, [rax + rbx]
    vpsignb    ymm6, ymm6, ymm4
    vpmaddubsw ymm6, ymm5, ymm6
    vpmaddwd   ymm6, ymm6, ymm15
    vcvtdq2ps  ymm6, ymm6
    vmulss     xmm8, xmm14, [rbp + 3*Q8_XS_STRIDE + r9]
    vbroadcastss ymm8, xmm8
    vfmadd231ps ymm3, ymm6, ymm8

.blk_next:
    add     rbx, 32
    add     r9, 4
    jmp     .blk

.red:
    mov     rdi, rdx
    vmovaps ymm4, ymm0
    mov     rbp, rdi
    call    tile_hsum_store
    add     rdi, [rel g_tile_ostride]
    vmovaps ymm4, ymm1
    mov     rbp, rdi
    call    tile_hsum_store
    cmp     r10d, 3
    jb      .row_next
    add     rdi, [rel g_tile_ostride]
    vmovaps ymm4, ymm2
    mov     rbp, rdi
    call    tile_hsum_store
    cmp     r10d, 4
    jb      .row_next
    add     rdi, [rel g_tile_ostride]
    vmovaps ymm4, ymm3
    mov     rbp, rdi
    call    tile_hsum_store
.row_next:
    lea     rbp, [rel q8_xs]
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row

.exit:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Q4_0: unpack signed codes once per 32-weight block, reuse across tokens.
; ============================================================================
matmul_q4_0_range_tile:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8

    mov     rsi, r9
    sub     rsi, r8
    jle     .exit
    lea     rdx, [rdx + r8 * 4]
    vpbroadcastw ymm15, [rel q8_one16]
    vpbroadcastb ymm14, [rel q4_mask0f]
    vpbroadcastb ymm13, [rel q4_eight]
    mov     r15, rcx
    mov     r14, rcx
    shr     r14, 4
    mov     rax, rcx
    shr     rax, 1
    add     r14, rax
    mov     rcx, rax                    ; K/2
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi
    mov     r10d, [rel g_tile_n]
    lea     rdi, [rel q8_xq]
    lea     rbp, [rel q8_xs]

align 16
.row:
    lea     r12, [rax + r14]
    lea     r8,  [rax + rcx]
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    xor     ebx, ebx
    xor     r9d, r9d
    xor     r11d, r11d                  ; packed offset

align 16
.blk:
    cmp     rbx, r15
    jae     .red
    Q8_PREFETCH [r8 + r11]
    movzx   r13d, word [r8 + r9]
    vmovd   xmm12, r13d
    vcvtph2ps xmm12, xmm12

    ; Low nibble block (32 weights) from this 32-byte packed group
    vmovdqu    ymm6, [rax + r11]
    vpand      ymm6, ymm6, ymm14
    vpsubb     ymm6, ymm6, ymm13
    call    .dot_codes

    ; High nibble block
    add     rbx, 32
    add     r9, 2
    cmp     rbx, r15
    jae     .red
    movzx   r13d, word [r8 + r9]
    vmovd   xmm12, r13d
    vcvtph2ps xmm12, xmm12
    vmovdqu    ymm6, [rax + r11]
    vpsrlw     ymm6, ymm6, 4
    vpand      ymm6, ymm6, ymm14
    vpsubb     ymm6, ymm6, ymm13
    call    .dot_codes

    add     rbx, 32
    add     r9, 2
    add     r11, 32
    jmp     .blk

.red:
    mov     r13, rdx
    vmovaps ymm4, ymm0
    mov     rbp, r13
    call    tile_hsum_store
    add     r13, [rel g_tile_ostride]
    vmovaps ymm4, ymm1
    mov     rbp, r13
    call    tile_hsum_store
    cmp     r10d, 3
    jb      .row_next
    add     r13, [rel g_tile_ostride]
    vmovaps ymm4, ymm2
    mov     rbp, r13
    call    tile_hsum_store
    cmp     r10d, 4
    jb      .row_next
    add     r13, [rel g_tile_ostride]
    vmovaps ymm4, ymm3
    mov     rbp, r13
    call    tile_hsum_store
.row_next:
    lea     rbp, [rel q8_xs]
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row

.exit:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ymm6 = signed codes, xmm12 = scale_w, rbx = x offset, r9 = fp16 scale off
; rdi = q8_xq base, rbp = q8_xs base, r10d = n. Preserves ymm6, ymm13-15.
.dot_codes:
    vmovdqa    ymm4, [rdi + rbx]
    vpabsb     ymm5, ymm4
    vpsignb    ymm8, ymm6, ymm4
    vpmaddubsw ymm8, ymm5, ymm8
    vpmaddwd   ymm8, ymm8, ymm15
    vcvtdq2ps  ymm8, ymm8
    vmulss     xmm9, xmm12, [rbp + r9*2]
    vbroadcastss ymm9, xmm9
    vfmadd231ps ymm0, ymm8, ymm9

    vmovdqa    ymm4, [rdi + Q8_MAX_K + rbx]
    vpabsb     ymm5, ymm4
    vpsignb    ymm8, ymm6, ymm4
    vpmaddubsw ymm8, ymm5, ymm8
    vpmaddwd   ymm8, ymm8, ymm15
    vcvtdq2ps  ymm8, ymm8
    vmulss     xmm9, xmm12, [rbp + Q8_XS_STRIDE + r9*2]
    vbroadcastss ymm9, xmm9
    vfmadd231ps ymm1, ymm8, ymm9

    cmp     r10d, 3
    jb      .dot_ret
    vmovdqa    ymm4, [rdi + 2*Q8_MAX_K + rbx]
    vpabsb     ymm5, ymm4
    vpsignb    ymm8, ymm6, ymm4
    vpmaddubsw ymm8, ymm5, ymm8
    vpmaddwd   ymm8, ymm8, ymm15
    vcvtdq2ps  ymm8, ymm8
    vmulss     xmm9, xmm12, [rbp + 2*Q8_XS_STRIDE + r9*2]
    vbroadcastss ymm9, xmm9
    vfmadd231ps ymm2, ymm8, ymm9

    cmp     r10d, 4
    jb      .dot_ret
    vmovdqa    ymm4, [rdi + 3*Q8_MAX_K + rbx]
    vpabsb     ymm5, ymm4
    vpsignb    ymm8, ymm6, ymm4
    vpmaddubsw ymm8, ymm5, ymm8
    vpmaddwd   ymm8, ymm8, ymm15
    vcvtdq2ps  ymm8, ymm8
    vmulss     xmm9, xmm12, [rbp + 3*Q8_XS_STRIDE + r9*2]
    vbroadcastss ymm9, xmm9
    vfmadd231ps ymm3, ymm8, ymm9
.dot_ret:
    ret


; ============================================================================
; Q4_K: decode d/dmin/sc/m once per 256-weight super-block, reuse across tokens.
;
; Stack (200 bytes; 6 pushes + 200 + ret = 256, 16-byte aligned):
;   [rsp+0]    ymm S[0]
;   [rsp+32]   ymm S[1]
;   [rsp+64]   ymm S[2]
;   [rsp+96]   ymm S[3]
;   [rsp+128]  ymm dmin*m_j
;   [rsp+160]  dd min0, min1, min2, min3
;   [rsp+176]  qword K/2
; ============================================================================
matmul_q4k_range_tile:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 200

    mov     rsi, r9
    sub     rsi, r8
    jle     .exit
    lea     rdx, [rdx + r8 * 4]
    vpbroadcastw ymm15, [rel q8_one16]
    vpbroadcastb ymm14, [rel q4_mask0f]
    mov     r15, rcx
    mov     r14, rcx
    shr     r14, 4
    mov     rax, rcx
    shr     rax, 1
    add     r14, rax
    mov     [rsp + 176], rax            ; K/2
    mov     rax, r8
    imul    rax, r14
    add     rax, rdi
    mov     r10d, [rel g_tile_n]
    lea     r13, [rel q8_xq]

align 16
.row:
    lea     r12, [rax + r14]            ; w_next
    mov     r8, rax
    add     r8, [rsp + 176]             ; headers
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    vxorps  xmm4, xmm4, xmm4
    vmovups [rsp + 160], xmm4
    xor     ebx, ebx
    xor     r11d, r11d
    xor     r9d, r9d
    xor     edi, edi

align 16
.sb:
    cmp     rbx, r15
    jae     .red
    Q8_PREFETCH [r8 + r11]
    vmovd      xmm8, dword [r8 + r9]
    vcvtph2ps  xmm8, xmm8
    vpmovzxbd  ymm9, qword [r8 + r9 + 4]
    vpbroadcastd ymm4, dword [r8 + r9 + 12]
    vpsrlvd    ymm5, ymm4, [rel q4k_sh_sc]
    vpsrlvd    ymm4, ymm4, [rel q4k_sh_m]
    vpand      ymm5, ymm5, [rel q4k_dw3]
    vpand      ymm4, ymm4, [rel q4k_dw3]
    vpslld     ymm5, ymm5, 4
    vpslld     ymm4, ymm4, 4
    vpand      ymm6, ymm9, ymm14
    vpsrld     ymm7, ymm9, 4
    vpor       ymm6, ymm6, ymm5
    vpor       ymm7, ymm7, ymm4
    vcvtdq2ps  ymm6, ymm6
    vcvtdq2ps  ymm7, ymm7
    vbroadcastss ymm9, xmm8
    vmovshdup  xmm4, xmm8
    vbroadcastss ymm4, xmm4
    vmulps     ymm6, ymm6, ymm9         ; d*sc_j
    vmulps     ymm7, ymm7, ymm4         ; dmin*m_j
    vmovups    [rsp + 128], ymm7

    ; S[t] and min[t] for each token
    lea     rbp, [rel q8_xs]
    lea     rcx, [rel q8_xsum]
    vmovaps ymm4, ymm6
    vmulps  ymm4, ymm4, [rbp + rdi]
    vmovups [rsp + 0], ymm4
    vmovaps ymm5, ymm7
    vmulps  ymm5, ymm5, [rcx + rdi]
    call    .hsum_add_min0

    vmovaps ymm4, ymm6
    vmulps  ymm4, ymm4, [rbp + Q8_XS_STRIDE + rdi]
    vmovups [rsp + 32], ymm4
    vmovaps ymm5, ymm7
    vmulps  ymm5, ymm5, [rcx + Q8_XS_STRIDE + rdi]
    call    .hsum_add_min1

    cmp     r10d, 3
    jb      .groups
    vmovaps ymm4, ymm6
    vmulps  ymm4, ymm4, [rbp + 2*Q8_XS_STRIDE + rdi]
    vmovups [rsp + 64], ymm4
    vmovaps ymm5, ymm7
    vmulps  ymm5, ymm5, [rcx + 2*Q8_XS_STRIDE + rdi]
    call    .hsum_add_min2

    cmp     r10d, 4
    jb      .groups
    vmovaps ymm4, ymm6
    vmulps  ymm4, ymm4, [rbp + 3*Q8_XS_STRIDE + rdi]
    vmovups [rsp + 96], ymm4
    vmovaps ymm5, ymm7
    vmulps  ymm5, ymm5, [rcx + 3*Q8_XS_STRIDE + rdi]
    call    .hsum_add_min3

.groups:
    ; ---- group 0: +0 / +0, S lo, 0x00/0x55 ----
    vmovdqu    ymm6, [rax + r11]
    vpsrlw     ymm7, ymm6, 4
    vpand      ymm6, ymm6, ymm14
    vpand      ymm7, ymm7, ymm14
    vmovups    ymm8, [rsp + 0]
    vperm2f128 ymm8, ymm8, ymm8, 0x00
    call       .apply_lo55
    ; t1
    vmovups    ymm8, [rsp + 32]
    vperm2f128 ymm8, ymm8, ymm8, 0x00
    call       .apply_lo55_t1
    cmp        r10d, 3
    jb         .g1
    vmovups    ymm8, [rsp + 64]
    vperm2f128 ymm8, ymm8, ymm8, 0x00
    call       .apply_lo55_t2
    cmp        r10d, 4
    jb         .g1
    vmovups    ymm8, [rsp + 96]
    vperm2f128 ymm8, ymm8, ymm8, 0x00
    call       .apply_lo55_t3

.g1:
    vmovdqu    ymm6, [rax + r11 + 32]
    vpsrlw     ymm7, ymm6, 4
    vpand      ymm6, ymm6, ymm14
    vpand      ymm7, ymm7, ymm14
    vmovups    ymm8, [rsp + 0]
    vperm2f128 ymm8, ymm8, ymm8, 0x00
    call       .apply_aaff_t0
    vmovups    ymm8, [rsp + 32]
    vperm2f128 ymm8, ymm8, ymm8, 0x00
    call       .apply_aaff_t1
    cmp        r10d, 3
    jb         .g2
    vmovups    ymm8, [rsp + 64]
    vperm2f128 ymm8, ymm8, ymm8, 0x00
    call       .apply_aaff_t2
    cmp        r10d, 4
    jb         .g2
    vmovups    ymm8, [rsp + 96]
    vperm2f128 ymm8, ymm8, ymm8, 0x00
    call       .apply_aaff_t3

.g2:
    vmovdqu    ymm6, [rax + r11 + 64]
    vpsrlw     ymm7, ymm6, 4
    vpand      ymm6, ymm6, ymm14
    vpand      ymm7, ymm7, ymm14
    vmovups    ymm8, [rsp + 0]
    vperm2f128 ymm8, ymm8, ymm8, 0x11
    call       .apply_lo55_a128_t0
    vmovups    ymm8, [rsp + 32]
    vperm2f128 ymm8, ymm8, ymm8, 0x11
    call       .apply_lo55_a128_t1
    cmp        r10d, 3
    jb         .g3
    vmovups    ymm8, [rsp + 64]
    vperm2f128 ymm8, ymm8, ymm8, 0x11
    call       .apply_lo55_a128_t2
    cmp        r10d, 4
    jb         .g3
    vmovups    ymm8, [rsp + 96]
    vperm2f128 ymm8, ymm8, ymm8, 0x11
    call       .apply_lo55_a128_t3

.g3:
    vmovdqu    ymm6, [rax + r11 + 96]
    vpsrlw     ymm7, ymm6, 4
    vpand      ymm6, ymm6, ymm14
    vpand      ymm7, ymm7, ymm14
    vmovups    ymm8, [rsp + 0]
    vperm2f128 ymm8, ymm8, ymm8, 0x11
    call       .apply_aaff_a192_t0
    vmovups    ymm8, [rsp + 32]
    vperm2f128 ymm8, ymm8, ymm8, 0x11
    call       .apply_aaff_a192_t1
    cmp        r10d, 3
    jb         .sb_next
    vmovups    ymm8, [rsp + 64]
    vperm2f128 ymm8, ymm8, ymm8, 0x11
    call       .apply_aaff_a192_t2
    cmp        r10d, 4
    jb         .sb_next
    vmovups    ymm8, [rsp + 96]
    vperm2f128 ymm8, ymm8, ymm8, 0x11
    call       .apply_aaff_a192_t3

.sb_next:
    add     rbx, 256
    add     r11, 128
    add     r9, 16
    add     rdi, 32
    jmp     .sb

.red:
    mov     rbp, rdx
    vmovaps ymm4, ymm0
    call    tile_hsum_store_into_xmm4
    vsubss  xmm4, xmm4, [rsp + 160]
    vmovss  [rbp], xmm4
    add     rbp, [rel g_tile_ostride]
    vmovaps ymm4, ymm1
    call    tile_hsum_store_into_xmm4
    vsubss  xmm4, xmm4, [rsp + 164]
    vmovss  [rbp], xmm4
    cmp     r10d, 3
    jb      .row_next
    add     rbp, [rel g_tile_ostride]
    vmovaps ymm4, ymm2
    call    tile_hsum_store_into_xmm4
    vsubss  xmm4, xmm4, [rsp + 168]
    vmovss  [rbp], xmm4
    cmp     r10d, 4
    jb      .row_next
    add     rbp, [rel g_tile_ostride]
    vmovaps ymm4, ymm3
    call    tile_hsum_store_into_xmm4
    vsubss  xmm4, xmm4, [rsp + 172]
    vmovss  [rbp], xmm4
.row_next:
    add     rdx, 4
    mov     rax, r12
    dec     rsi
    jnz     .row

.exit:
    add     rsp, 200
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ymm5 = 8-lane min increment, add hsum to min[k]
.hsum_add_min0:
    vhaddps ymm5, ymm5, ymm5
    vhaddps ymm5, ymm5, ymm5
    vextractf128 xmm4, ymm5, 1
    vaddss  xmm5, xmm5, xmm4
    vaddss  xmm5, xmm5, [rsp + 168]
    vmovss  [rsp + 168], xmm5
    ret
.hsum_add_min1:
    vhaddps ymm5, ymm5, ymm5
    vhaddps ymm5, ymm5, ymm5
    vextractf128 xmm4, ymm5, 1
    vaddss  xmm5, xmm5, xmm4
    vaddss  xmm5, xmm5, [rsp + 172]
    vmovss  [rsp + 172], xmm5
    ret
.hsum_add_min2:
    vhaddps ymm5, ymm5, ymm5
    vhaddps ymm5, ymm5, ymm5
    vextractf128 xmm4, ymm5, 1
    vaddss  xmm5, xmm5, xmm4
    vaddss  xmm5, xmm5, [rsp + 176]
    vmovss  [rsp + 176], xmm5
    ret
.hsum_add_min3:
    vhaddps ymm5, ymm5, ymm5
    vhaddps ymm5, ymm5, ymm5
    vextractf128 xmm4, ymm5, 1
    vaddss  xmm5, xmm5, xmm4
    vaddss  xmm5, xmm5, [rsp + 180]
    vmovss  [rsp + 180], xmm5
    ret

; Apply codes ymm6/ymm7 * x[t] at (r13+t*Q8_MAX_K+rbx+A) into acc[t],
; scales in ymm8 (4 values, both lanes). A and perm baked into the label.
%macro TILE_Q4K_APPLY 5
    ; %1=token, %2=acc ymm, %3=act extra, %4=perm0, %5=perm1
    vpmaddubsw ymm4, ymm6, [r13 + %1*Q8_MAX_K + rbx + %3]
    vpmaddubsw ymm5, ymm7, [r13 + %1*Q8_MAX_K + rbx + %3 + 32]
    vpmaddwd   ymm4, ymm4, ymm15
    vpmaddwd   ymm5, ymm5, ymm15
    vcvtdq2ps  ymm4, ymm4
    vcvtdq2ps  ymm5, ymm5
    vpermilps  ymm9, ymm8, %4
    vfmadd231ps %2, ymm4, ymm9
    vpermilps  ymm9, ymm8, %5
    vfmadd231ps %2, ymm5, ymm9
    ret
%endmacro

.apply_lo55:
    TILE_Q4K_APPLY 0, ymm0, 0,   0x00, 0x55
.apply_lo55_t1:
    TILE_Q4K_APPLY 1, ymm1, 0,   0x00, 0x55
.apply_lo55_t2:
    TILE_Q4K_APPLY 2, ymm2, 0,   0x00, 0x55
.apply_lo55_t3:
    TILE_Q4K_APPLY 3, ymm3, 0,   0x00, 0x55
.apply_aaff_t0:
    TILE_Q4K_APPLY 0, ymm0, 64,  0xAA, 0xFF
.apply_aaff_t1:
    TILE_Q4K_APPLY 1, ymm1, 64,  0xAA, 0xFF
.apply_aaff_t2:
    TILE_Q4K_APPLY 2, ymm2, 64,  0xAA, 0xFF
.apply_aaff_t3:
    TILE_Q4K_APPLY 3, ymm3, 64,  0xAA, 0xFF
.apply_lo55_a128_t0:
    TILE_Q4K_APPLY 0, ymm0, 128, 0x00, 0x55
.apply_lo55_a128_t1:
    TILE_Q4K_APPLY 1, ymm1, 128, 0x00, 0x55
.apply_lo55_a128_t2:
    TILE_Q4K_APPLY 2, ymm2, 128, 0x00, 0x55
.apply_lo55_a128_t3:
    TILE_Q4K_APPLY 3, ymm3, 128, 0x00, 0x55
.apply_aaff_a192_t0:
    TILE_Q4K_APPLY 0, ymm0, 192, 0xAA, 0xFF
.apply_aaff_a192_t1:
    TILE_Q4K_APPLY 1, ymm1, 192, 0xAA, 0xFF
.apply_aaff_a192_t2:
    TILE_Q4K_APPLY 2, ymm2, 192, 0xAA, 0xFF
.apply_aaff_a192_t3:
    TILE_Q4K_APPLY 3, ymm3, 192, 0xAA, 0xFF

; ymm4 -> hsum in xmm4. Clobbers xmm5 (and the upper of ymm4).
tile_hsum_store_into_xmm4:
    vhaddps ymm4, ymm4, ymm4
    vhaddps ymm4, ymm4, ymm4
    vextractf128 xmm5, ymm4, 1
    vaddss  xmm4, xmm4, xmm5
    ret
