; ============================================================================
; transformer.asm — Full Qwen3-0.6B Transformer Forward Pass & Model Loader
;
; Implements exact Qwen3 architecture:
;   - Q8_0 tied embeddings + LM head
;   - 28 layers: RMSNorm -> Q/K/V (shared Q8_0 activation quant) -> per-head
;     QK-Norm -> split-half NeoX RoPE -> KV-cache -> GQA Attention (16Q/8KV)
;     -> O-proj + residual -> RMSNorm -> SwiGLU MLP + residual
;   - Final RMSNorm -> tied LM head logits
; ============================================================================

bits 64
default rel

%include "constants.inc"

%ifndef FAST_Q8
%define FAST_Q8 1
%endif

%ifndef KV8
%define KV8 1
%endif

%ifndef BARE_METAL
extern sys_openat_ro
extern sys_close
extern sys_fstat
extern sys_mmap_file
%endif
extern sys_mmap_anon
extern sys_munmap

extern init_rope_freqs
extern compute_rope_cs
extern rope_apply_avx2
extern rmsnorm_avx2
extern softmax_avx2
extern silu_mul_avx2
extern vec_add_avx2

extern matmul_set_fp16
extern dequant_row_q8_0
%if FAST_Q8
extern dequant_row_q4_0
extern matmul_set_wq4
%endif
extern dot_f32_avx2
extern saxpy_f32_avx2
%if KV8 && FAST_Q8
extern quantize_vec_q8
extern dot_f32_i8_avx2
extern saxpy_i8_f32_avx2
%endif

extern tp_matmul_q8_0
%if FAST_Q8
extern tp_gqa_attn
extern tp_matmul_q8_0_tile
extern matmul_set_tile
extern matmul_prepare_batch
extern matmul_batch_end
%endif

section .text

global g_ctx
global g_ctx_draft
global g_active_ctx
global model_init
global model_free
global model_set_ctx
global transformer_forward
global transformer_prefill_n
global transformer_forward_batch
global g_fwd_batch_logits
global g_fwd_batch_stride
global g_pf_tile_toks
global g_pf_tile_draft
global g_pf_fwd_toks
global g_in_prefill
%if FAST_Q8
global gqa_attn_range
%endif

; Select the weight type (Q4_0 / Q8_0) of the next layer matmul from CTX_Q4_LAYERS
%macro SET_WQ4 1
%if FAST_Q8
    xor     edi, edi                    ; 0 = Q8_0
    test    dword [rbx + CTX_Q4_LAYERS], %1
    jz      %%set
    mov     edi, [rbx + CTX_Q4_TYPE]    ; 1 = Q4_0, 2 = Q4_K
%%set:
    call    matmul_set_wq4
%endif
%endmacro

; %1 = dst (not rcx/rdx) = row_stride(K = %2) for projection group %3 (Q4C_*)
; Clobbers rcx, rdx. Needs rbx = g_ctx.
%macro ROW_STRIDE 3
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     %1, %2
    mov     rdx, %1
    shr     rdx, cl
    xor     ecx, ecx
    test    dword [rbx + CTX_Q4_LAYERS], %3
    setnz   cl
    shr     %1, cl
    add     %1, rdx
%endmacro

; Helper macro: align reg up to 64 bytes
%macro ALIGN64 1
    add     %1, 63
    and     %1, -64
%endmacro

; Load the active model context into %1 (defaults to g_ctx)
%macro LOAD_CTX 1
    mov     %1, [rel g_active_ctx]
    test    %1, %1
    jnz     %%ok
    lea     %1, [rel g_ctx]
    mov     [rel g_active_ctx], %1
%%ok:
%endmacro

; ----------------------------------------------------------------------------
; Linux:      int64 model_init(const char *path, uint64 max_seq_override)
; Bare-Metal: int64 model_init(const void *base, uint64 size, uint64 max_seq_override)
; Returns 0 on success, negative error code on failure.
; ----------------------------------------------------------------------------
model_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, STAT_SIZE + 8          ; 6 pushes (48) + 152 + 8(ret) = 208 (16B aligned)

    LOAD_CTX rbx
%ifdef BARE_METAL
    mov     r15, rdi                    ; base ptr in physical RAM
    mov     r14, rsi                    ; size
    mov     r12, rdx                    ; max_seq_override
%else
    mov     r12, rsi                    ; max_seq_override

    ; Open .asmbin read-only
    call    sys_openat_ro
    test    rax, rax
    js      .err
    mov     r13, rax                    ; fd

    ; fstat to get file size
    mov     rdi, r13
    mov     rsi, rsp
    call    sys_fstat
    test    rax, rax
    js      .err_close
    mov     r14, [rsp + STAT_ST_SIZE]   ; file size

    ; mmap entire .asmbin read-only
    mov     rdi, r14
    mov     rsi, r13
    call    sys_mmap_file
    mov     r15, rax                    ; mmap_base

    ; Close fd (mmap keeps mapping alive)
    mov     rdi, r13
    call    sys_close

    test    r15, r15
    js      .err_mmap
%endif

    ; Verify header magic and version:
    ;   v1 = Q8_0 + fp32 scales, v2 = Q8_0 + fp16 scales,
    ;   v3 = v2 + Q4_0 tensors (HDR_FLAG_Q4_LAYERS / HDR_FLAG_Q4_EMBED; FAST_Q8=1 only)
    cmp     dword [r15 + HDR_MAGIC], ASMBIN_MAGIC
    jne     .err_bad_hdr
    xor     r8d, r8d                    ; q4_layers = 0
    xor     r9d, r9d                    ; q4_embed  = 0
    mov     eax, [r15 + HDR_VERSION]
    cmp     eax, ASMBIN_VERSION
    je      .ver_ok
    cmp     eax, ASMBIN_VERSION_V2
    je      .ver_ok
%if FAST_Q8
    cmp     eax, ASMBIN_VERSION_V3
    jne     .err_bad_hdr
    mov     edx, [r15 + HDR_FLAGS]
    test    edx, HDR_FLAG_FP16_SCALES
    jz      .err_bad_hdr                ; Q4_0 always uses fp16 block scales
    test    edx, HDR_FLAG_Q4_EMBED
    setnz   r9b
    mov     r11d, 1                     ; Q4 layer type: 1 = Q4_0
    test    edx, HDR_FLAG_Q4K
    jz      .q4_type
    mov     r11d, 2                     ;                2 = Q4_K
.q4_type:
    mov     [rbx + CTX_Q4_TYPE], r11d
    test    edx, HDR_FLAG_Q4_LAYERS
    jz      .ver_ok
    mov     ecx, [r15 + HDR_Q4_MASK]    ; per-projection Q4_0 mask (q,k,v,o,gate,up,down)
    and     ecx, 0x7F
    jnz     .q4_mask_ok
    mov     ecx, 0x7F                   ; 0 = all seven
.q4_mask_ok:
    mov     r10d, ecx
    and     r10d, 0x07                  ; q|k|v run as one fused matmul: all or none
    jz      .q4_o
    cmp     r10d, 0x07
    jne     .err_bad_hdr
    or      r8d, Q4C_QKV
.q4_o:
    test    ecx, 0x08
    jz      .q4_gu
    or      r8d, Q4C_O
.q4_gu:
    mov     r10d, ecx
    and     r10d, 0x30                  ; gate|up fused as well
    jz      .q4_down
    cmp     r10d, 0x30
    jne     .err_bad_hdr
    or      r8d, Q4C_GU
.q4_down:
    test    ecx, 0x40
    jz      .ver_ok
    or      r8d, Q4C_DOWN
%else
    jmp     .err_bad_hdr                ; legacy FP32-activation path has no Q4_0 kernel
%endif
.ver_ok:
    mov     [rbx + CTX_Q4_LAYERS], r8d
    mov     [rbx + CTX_Q4_EMBED], r9d
    xor     ecx, ecx
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_FP16_SCALES
    setnz   cl
    cmp     eax, ASMBIN_VERSION_V2
    jb      .store_scale_mode
    mov     ecx, 1
.store_scale_mode:
    mov     [rbx + CTX_FP16_SCALES], ecx
    mov     edx, 3
    add     edx, ecx                    ; 3 for fp32 (K>>3), 4 for fp16 (K>>4)
    mov     [rbx + CTX_SCALE_SHIFT], edx
    mov     edi, ecx
    call    matmul_set_fp16
%if FAST_Q8
    xor     edi, edi
    call    matmul_set_wq4              ; until transformer_forward selects per tensor
%endif

    mov     [rbx + CTX_MMAP_BASE], r15
    mov     [rbx + CTX_MMAP_SIZE], r14

    ; Load scalar dimensions from header
    mov     eax, [r15 + HDR_DIM]
    mov     [rbx + CTX_DIM], rax
    mov     eax, [r15 + HDR_HIDDEN_DIM]
    mov     [rbx + CTX_HIDDEN_DIM], rax
    mov     eax, [r15 + HDR_N_LAYERS]
    mov     [rbx + CTX_N_LAYERS], rax
    mov     eax, [r15 + HDR_N_HEADS]
    mov     [rbx + CTX_N_HEADS], rax
    mov     eax, [r15 + HDR_N_KV_HEADS]
    mov     [rbx + CTX_N_KV_HEADS], rax
    mov     eax, [r15 + HDR_HEAD_DIM]
    mov     [rbx + CTX_HEAD_DIM], rax

    ; q_dim = n_heads * head_dim; kv_dim = n_kv_heads * head_dim
    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, [rbx + CTX_HEAD_DIM]
    mov     [rbx + CTX_Q_DIM], rax
    mov     rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, [rbx + CTX_HEAD_DIM]
    mov     [rbx + CTX_KV_DIM], rax

    mov     eax, [r15 + HDR_VOCAB_SIZE]
    mov     [rbx + CTX_VOCAB_SIZE], rax
    mov     eax, [r15 + HDR_MAX_SEQ_LEN]
    test    r12, r12
    jz      .clamp_seq
    mov     rax, r12                    ; allow override above the header (RoPE is computed per pos)
.clamp_seq:
    cmp     rax, 1
    jae     .seq_lo_ok
    mov     rax, 1
.seq_lo_ok:
    mov     rcx, MAX_CTX_LEN
    cmp     rax, rcx
    jbe     .seq_ok
    mov     rax, rcx
.seq_ok:
    mov     [rbx + CTX_MAX_SEQ], rax

    mov     rax, [r15 + HDR_LAYER_STRIDE]
    mov     [rbx + CTX_LAYER_STRIDE], rax
    mov     eax, [r15 + HDR_HT_MASK]
    mov     [rbx + CTX_HT_MASK], rax
    mov     eax, [r15 + HDR_EOS_1]
    mov     [rbx + CTX_EOS_1], rax
    mov     eax, [r15 + HDR_EOS_2]
    mov     [rbx + CTX_EOS_2], rax
    mov     eax, [r15 + HDR_RMS_EPS]
    mov     [rbx + CTX_RMS_EPS], eax
    mov     eax, [r15 + HDR_ROPE_THETA]
    mov     [rbx + CTX_ROPE_THETA], eax

    ; Resolve pointers into mmap'd .asmbin
    mov     rax, [r15 + HDR_OFF_TOKENIZER]
    add     rax, r15                    ; tok_base
    mov     rcx, [rax + TOKH_OFF_B2T]
    add     rcx, rax
    mov     [rbx + CTX_B2T_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_OFFSETS]
    add     rcx, rax
    mov     [rbx + CTX_TOK_OFFS_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_BYTES]
    add     rcx, rax
    mov     [rbx + CTX_TOK_BYTES_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_HT]
    add     rcx, rax
    mov     [rbx + CTX_HT_PTR], rcx

    mov     rax, [r15 + HDR_OFF_EMBED]
    add     rax, r15
    mov     [rbx + CTX_EMB_PTR], rax
    mov     rax, [r15 + HDR_OFF_LAYERS]
    add     rax, r15
    mov     [rbx + CTX_LAYERS_PTR], rax
    mov     rax, [r15 + HDR_OFF_FINAL_NORM]
    add     rax, r15
    mov     [rbx + CTX_FINAL_NORM_PTR], rax

    ; Compute single anonymous mmap arena size for all activation buffers + KV cache
    ; First pass: compute exact aligned offsets (stored temporarily as relative offsets!)
    xor     rbp, rbp                    ; running offset = 0

    %macro ALLOC_BUF 2
        ALIGN64 rbp
        mov     [rbx + %1], rbp
        add     rbp, %2
    %endmacro

    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2                      ; dim * 4
    ALLOC_BUF CTX_BUF_X, rax
    ALLOC_BUF CTX_BUF_XB, rax

    ; Place buf_q, buf_k, buf_v CONTIGUOUSLY so Q+K+V execute in ONE fused matmul!
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2                      ; q_dim * 4
    ALLOC_BUF CTX_BUF_Q, rax
    mov     rax, [rbx + CTX_KV_DIM]
    shl     rax, 2                      ; kv_dim * 4
    ALLOC_BUF CTX_BUF_K, rax
    ALLOC_BUF CTX_BUF_V, rax

    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2                      ; q_dim * 4
    ALLOC_BUF CTX_BUF_ATT_OUT, rax

    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, [rbx + CTX_MAX_SEQ]
    shl     rax, 2                      ; n_heads * max_seq * 4 (private per-head scores)
    ALLOC_BUF CTX_BUF_ATT_SCR, rax

    ; Place buf_gate and buf_up CONTIGUOUSLY so gate+up execute in ONE fused matmul!
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 2                      ; hidden_dim * 4
    ALLOC_BUF CTX_BUF_GATE, rax
    ALLOC_BUF CTX_BUF_UP, rax

    mov     rax, [rbx + CTX_VOCAB_SIZE]
    shl     rax, 2                      ; vocab_size * 4
    ALLOC_BUF CTX_BUF_LOGITS, rax
    ALLOC_BUF CTX_BUF_PROBS, rax

    ; Activation Q8_0 buffers (max K = max(dim, q_dim, hidden_dim) <= hidden_dim + 4096)
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    cmp     rax, [rbx + CTX_Q_DIM]
    jae     .kmax_ok
    mov     rax, [rbx + CTX_Q_DIM]
.kmax_ok:
    ALLOC_BUF CTX_BUF_XQ, rax           ; max_K int8
    mov     rcx, rax
    shr     rcx, 3                      ; (max_K / 32) * 4
    ALLOC_BUF CTX_BUF_XS, rcx

    ; RoPE buffers: inv_freq (head_dim/2 * 8), cos (head_dim/2 * 4), sin (head_dim/2 * 4)
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2                      ; (head_dim/2) * 8 = head_dim * 4
    ALLOC_BUF CTX_BUF_INV_FREQ, rax
    shr     rax, 1                      ; (head_dim/2) * 4
    ALLOC_BUF CTX_BUF_COS, rax
    ALLOC_BUF CTX_BUF_SIN, rax

    ; Prompt & gen token buffers
    ALLOC_BUF CTX_BUF_PROMPT, MAX_PROMPT_TOKENS * 4
    ALLOC_BUF CTX_BUF_GEN,    MAX_GEN_TOKENS * 4

%if KV8 && FAST_Q8
    ; Q8 KV-cache: n_layers * max_seq * kv_dim int8 bytes each (head-major)
    mov     rax, [rbx + CTX_N_LAYERS]
    imul    rax, [rbx + CTX_MAX_SEQ]
    imul    rax, [rbx + CTX_KV_DIM]
    ALLOC_BUF CTX_BUF_K_CACHE, rax
    ALLOC_BUF CTX_BUF_V_CACHE, rax
    ; Per-head per-position fp32 scales
    mov     rax, [rbx + CTX_N_LAYERS]
    imul    rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, [rbx + CTX_MAX_SEQ]
    shl     rax, 2
    ALLOC_BUF CTX_BUF_K_SCALES, rax
    ALLOC_BUF CTX_BUF_V_SCALES, rax
%else
    ; FP32 KV-cache: each is n_layers * max_seq * kv_dim * 4 bytes
    mov     rax, [rbx + CTX_N_LAYERS]
    imul    rax, [rbx + CTX_MAX_SEQ]
    imul    rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    ALLOC_BUF CTX_BUF_K_CACHE, rax
    ALLOC_BUF CTX_BUF_V_CACHE, rax
    mov     qword [rbx + CTX_BUF_K_SCALES], 0
    mov     qword [rbx + CTX_BUF_V_SCALES], 0
%endif

    ; Prefill-tile workspace: T slots of x, xb, qkv, att, gate+up, cos, sin
    ALIGN64 rbp
    mov     [rbx + CTX_BUF_TILE], rbp
    mov     ecx, PREFILL_TILE
    ; x + xb
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 3                      ; 2 * dim * 4
    imul    rax, rcx
    add     rbp, rax
    ; qkv
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    imul    rax, rcx
    add     rbp, rax
    ; att
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    imul    rax, rcx
    add     rbp, rax
    ; gate+up
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 3                      ; 2 * hidden * 4
    imul    rax, rcx
    add     rbp, rax
    ; cos + sin
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2                      ; (head_dim/2)*4 * 2 = head_dim*4
    imul    rax, rcx
    add     rbp, rax

    ; Batched verify / prefill-tile scratch (SPEC_BATCH_MAX positions)
    mov     r8d, SPEC_BATCH_MAX
    mov     [rbx + CTX_BATCH_CAP], r8
    mov     rax, [rbx + CTX_DIM]
    imul    rax, r8
    shl     rax, 3                      ; x + xb
    mov     rcx, [rbx + CTX_Q_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
    add     rcx, [rbx + CTX_KV_DIM]     ; q + 2*kv
    imul    rcx, r8
    shl     rcx, 2
    add     rax, rcx                    ; qkv
    mov     rcx, [rbx + CTX_Q_DIM]
    imul    rcx, r8
    shl     rcx, 2
    add     rax, rcx                    ; att_out
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    add     rcx, rcx
    imul    rcx, r8
    shl     rcx, 2
    add     rax, rcx                    ; gate + up
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    imul    rcx, r8
    shl     rcx, 2
    add     rax, rcx                    ; logits
    mov     rcx, [rbx + CTX_HEAD_DIM]
    imul    rcx, r8
    shl     rcx, 2                      ; cos + sin (see comment in forward_batch)
    add     rax, rcx
    add     rax, 256                    ; padding / alignment slop
    ALIGN64 rax
    ALLOC_BUF CTX_BUF_BATCH, rax

    ALIGN64 rbp
    mov     [rbx + CTX_ARENA_SIZE], rbp

    ; Allocate arena via anonymous mmap
    mov     rdi, rbp
    call    sys_mmap_anon
    test    rax, rax
    js      .err_arena
    mov     [rbx + CTX_ARENA_BASE], rax

    ; Relocate all 20 CTX_BUF_* offsets -> absolute pointers
    lea     rcx, [rbx + CTX_BUF_X]
    mov     edx, 20
.reloc_lp:
    add     [rcx], rax
    add     rcx, 8
    dec     edx
    jnz     .reloc_lp
%if KV8 && FAST_Q8
    add     [rbx + CTX_BUF_K_SCALES], rax
    add     [rbx + CTX_BUF_V_SCALES], rax
%endif
    add     [rbx + CTX_BUF_TILE], rax
    add     [rbx + CTX_BUF_BATCH], rax

    ; Precompute exact FP64 RoPE inverse frequencies
    mov     rdi, [rbx + CTX_BUF_INV_FREQ]
    mov     rsi, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_ROPE_THETA]
    call    init_rope_freqs

    xor     eax, eax                    ; success!
    jmp     .ret

.err_arena:
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     rax, -4
    jmp     .ret
.err_bad_hdr:
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     rax, -3
    jmp     .ret
%ifndef BARE_METAL
.err_mmap:
    mov     rax, -2
    jmp     .ret
.err_close:
    mov     rdi, r13
    call    sys_close
.err:
    mov     rax, -1
%endif
.ret:
    add     rsp, STAT_SIZE + 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void model_free(void)
; Unmaps arena and .asmbin file cleanly.
; ----------------------------------------------------------------------------
model_free:
    push    rbx
    LOAD_CTX rbx
    mov     rdi, [rbx + CTX_ARENA_BASE]
    test    rdi, rdi
    jz      .unmap_model
    mov     rsi, [rbx + CTX_ARENA_SIZE]
    call    sys_munmap
.unmap_model:
    mov     rdi, [rbx + CTX_MMAP_BASE]
    test    rdi, rdi
    jz      .done
    mov     rsi, [rbx + CTX_MMAP_SIZE]
    call    sys_munmap
.done:
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void transformer_forward(uint32 token_id, uint64 pos, int compute_logits)
; rdi = token_id, rsi = pos, rdx = compute_logits (0 during non-final prefill)
; ----------------------------------------------------------------------------
transformer_forward:
    cmp     dword [rel g_in_prefill], 0
    je      .pf_fwd_skip
    inc     qword [rel g_pf_fwd_toks]
.pf_fwd_skip:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Reserve 128 bytes of stack locals (6 pushes=48 + 128 + 8(ret)=184 -> use 136 for 16B align!)
    sub     rsp, 136
    ; Stack locals:
    ;   [rsp + 0]  = pos
    ;   [rsp + 8]  = compute_logits
    ;   [rsp + 16] = layer_idx l
    ;   [rsp + 24] = p_in_norm
    ;   [rsp + 32] = p_q_norm
    ;   [rsp + 40] = p_k_norm
    ;   [rsp + 48] = p_post_norm
    ;   [rsp + 56] = p_q_proj
    ;   [rsp + 64] = p_k_proj
    ;   [rsp + 72] = p_v_proj
    ;   [rsp + 80] = p_o_proj
    ;   [rsp + 88] = p_gate_proj
    ;   [rsp + 96] = p_up_proj
    ;   [rsp + 104]= p_down_proj
    ;   [rsp + 112]= att_scale (float32)
    ;   [rsp + 116]= gqa_ratio (uint32)
    ;   [rsp + 120]= layer_kv_base_bytes (l * max_seq * kv_dim * 4)

    mov     [rsp + 0], rsi              ; pos
    mov     [rsp + 8], rdx              ; compute_logits
    LOAD_CTX rbx

    ; Precompute att_scale = 1.0f / sqrt(head_dim) and gqa_ratio = n_heads / n_kv_heads
    mov     rax, [rbx + CTX_HEAD_DIM]
    vcvtsi2ss xmm0, xmm0, rax
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel t_one]
    vdivss  xmm1, xmm1, xmm0
    vmovss  [rsp + 112], xmm1

    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     [rsp + 116], eax

    ; 1. Embedding lookup: dequantize row token_id of embed_tokens into buf_x
    ;    emb_row_stride = (dim >> q4_embed) + (dim >> scale_shift)
    mov     rax, [rbx + CTX_DIM]
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     rdx, rax
    shr     rdx, cl
    mov     ecx, [rbx + CTX_Q4_EMBED]
    mov     r8, rax
    shr     r8, cl
    add     rdx, r8
    imul    rdi, rdx
    add     rdi, [rbx + CTX_EMB_PTR]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, rax                    ; dim
%if FAST_Q8
    test    ecx, ecx
    jz      .emb_q8
    call    dequant_row_q4_0
    jmp     .emb_done
.emb_q8:
%endif
    call    dequant_row_q8_0
.emb_done:

    ; 2. Compute RoPE cos/sin tables ONCE for this position (reused by all 28 layers!)
    mov     rdi, [rbx + CTX_BUF_COS]
    mov     rsi, [rbx + CTX_BUF_SIN]
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shr     rcx, 1                      ; half_dim
    mov     r8,  [rsp + 0]              ; pos
    call    compute_rope_cs

    ; 3. Transformer Layer Loop (l = 0 .. n_layers - 1)
    mov     qword [rsp + 16], 0

.layer_lp:
    mov     rax, [rsp + 16]
    cmp     rax, [rbx + CTX_N_LAYERS]
    jae     .layers_done

    ; Compute all 11 tensor pointers for layer l (matching export_weights.py layout)
    imul    rax, [rbx + CTX_LAYER_STRIDE]
    add     rax, [rbx + CTX_LAYERS_PTR]

    mov     [rsp + 24], rax             ; in_norm
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 32], rax             ; q_norm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 40], rax             ; k_norm
    add     rax, rcx
    mov     [rsp + 48], rax             ; post_norm
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx

    ; row_stride(K) = (K >> q4) + (K >> scale_shift)
    ;   [scale_shift 3 for v1 fp32, 4 for fp16; q4 = 1 if that projection group is Q4_0]
    ROW_STRIDE r12, [rbx + CTX_DIM], Q4C_QKV   ; 1152 v1 / 1088 v2 / 576 Q4_0 (0.6B)

    ALIGN64 rax
    mov     [rsp + 56], rax             ; q_proj [q_dim, dim]
    mov     rcx, [rbx + CTX_Q_DIM]
    imul    rcx, r12
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 64], rax             ; k_proj [kv_dim, dim]
    mov     rcx, [rbx + CTX_KV_DIM]
    imul    rcx, r12
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 72], rax             ; v_proj [kv_dim, dim]
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 80], rax             ; o_proj [dim, q_dim]
    ROW_STRIDE r13, [rbx + CTX_Q_DIM], Q4C_O   ; 2304 v1 / 2176 v2 / 1152 Q4_0
    imul    r13, [rbx + CTX_DIM]
    add     rax, r13

    ALIGN64 rax
    mov     [rsp + 88], rax             ; gate_proj [hidden_dim, dim]
    ROW_STRIDE r12, [rbx + CTX_DIM], Q4C_GU
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    imul    rcx, r12
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 96], rax             ; up_proj [hidden_dim, dim]
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 104], rax            ; down_proj [dim, hidden_dim]

    ; --- 3a. Input RMSNorm: buf_xb = rmsnorm(buf_x, in_norm) ---
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rsp + 24]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

    ; --- 3b. Fused Q + K + V projection in ONE parallel matmul (zero padding between q/k/v!) ---
    SET_WQ4 Q4C_QKV
    mov     rdi, [rsp + 56]             ; q_proj (contiguous with k_proj, v_proj)
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_Q]      ; buf_q (contiguous with buf_k, buf_v)
    mov     rcx, [rbx + CTX_Q_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
    add     rcx, [rbx + CTX_KV_DIM]     ; M = q_dim + 2*kv_dim (4096)
    mov     r8,  [rbx + CTX_DIM]        ; K = dim (1024)
    call    tp_matmul_q8_0

    ; --- 3c. Qwen3 QK-Norm (RMSNorm per head over head_dim, in-place) ---
    mov     r12, [rbx + CTX_BUF_Q]
    mov     r13, [rbx + CTX_N_HEADS]
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2                      ; head_bytes
.qnorm_lp:
    mov     rdi, r12
    mov     rsi, r12
    mov     rdx, [rsp + 32]             ; q_norm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r12, r14
    dec     r13
    jnz     .qnorm_lp

    mov     r12, [rbx + CTX_BUF_K]
    mov     r13, [rbx + CTX_N_KV_HEADS]
.knorm_lp:
    mov     rdi, r12
    mov     rsi, r12
    mov     rdx, [rsp + 40]             ; k_norm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r12, r14
    dec     r13
    jnz     .knorm_lp

    ; --- 3d. Split-half RoPE on Q and K ---
    mov     rdi, [rbx + CTX_BUF_Q]
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
    mov     rcx, [rbx + CTX_N_HEADS]
    mov     r8,  [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2

    mov     rdi, [rbx + CTX_BUF_K]
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
    mov     rcx, [rbx + CTX_N_KV_HEADS]
    mov     r8,  [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2

    ; --- 3e. Store K, V at contiguous cache[l, kv_h, pos, head_dim] ---
    ; layer_kv_base = l * max_seq * kv_dim [* 4 if FP32]
    mov     rax, [rsp + 16]             ; l
    imul    rax, [rbx + CTX_MAX_SEQ]
    imul    rax, [rbx + CTX_KV_DIM]
%if !(KV8 && FAST_Q8)
    shl     rax, 2
%endif
    mov     [rsp + 120], rax

%if FAST_Q8
%if KV8
    ; Head-major Q8 KV: int8 cache[l, kv_h, pos, head_dim] + fp32 scale[l, kv_h, pos]
    mov     r14, [rbx + CTX_HEAD_DIM]   ; head_dim (int8 bytes per vector)
    mov     r15, [rbx + CTX_MAX_SEQ]
    imul    r15, r14                    ; kv_head_data_stride
    mov     rcx, [rsp + 0]              ; pos
    imul    rcx, r14
    add     rax, rcx                    ; data offset of this pos in head 0
    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    add     rdi, rax                    ; dest K
    mov     r8,  [rbx + CTX_BUF_V_CACHE]
    add     r8,  rax                    ; dest V
    ; scale offset = (l * n_kv_heads * max_seq + pos) * 4, then + kv_h * max_seq * 4
    mov     rax, [rsp + 16]
    imul    rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, [rbx + CTX_MAX_SEQ]
    add     rax, [rsp + 0]
    shl     rax, 2
    mov     r11, [rbx + CTX_BUF_K_SCALES]
    add     r11, rax
    mov     r10, [rbx + CTX_BUF_V_SCALES]
    add     r10, rax
    mov     rsi, [rbx + CTX_BUF_K]      ; src K (fp32)
    mov     r9,  [rbx + CTX_BUF_V]      ; src V (fp32)
    mov     r12, [rbx + CTX_N_KV_HEADS]
    mov     r13, [rbx + CTX_MAX_SEQ]
    shl     r13, 2                      ; scale_head_stride
.kv_head_lp:
    push    rdi
    push    r8
    push    rsi
    push    r9
    push    r11
    push    r10                         ; 6 pushes, 16B aligned
    mov     rdi, [rsp + 24]             ; src K
    mov     rsi, [rsp + 40]             ; dest K
    mov     rdx, [rsp + 8]              ; scale K
    mov     rcx, r14
    call    quantize_vec_q8
    mov     rdi, [rsp + 16]             ; src V
    mov     rsi, [rsp + 32]             ; dest V
    mov     rdx, [rsp]                  ; scale V
    mov     rcx, r14
    call    quantize_vec_q8
    pop     r10
    pop     r11
    pop     r9
    pop     rsi
    pop     r8
    pop     rdi
    lea     rsi, [rsi + r14*4]          ; next fp32 K head
    lea     r9,  [r9  + r14*4]
    add     rdi, r15
    add     r8,  r15
    add     r11, r13
    add     r10, r13
    dec     r12
    jnz     .kv_head_lp
%else
    ; Head-major contiguous FP32 KV layout: cache[l, kv_h, pos, head_dim]
    ; Eliminates 4KB L1D set aliasing & TLB thrashing across timesteps!
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2                      ; head_bytes (512)
    mov     r15, [rbx + CTX_MAX_SEQ]
    imul    r15, r14                    ; kv_head_stride = max_seq * head_bytes
    mov     rcx, [rsp + 0]              ; pos
    imul    rcx, r14                    ; pos_off = pos * head_bytes
    add     rax, rcx                    ; layer_kv_base + pos_off

    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    add     rdi, rax
    mov     rdx, [rbx + CTX_BUF_V_CACHE]
    add     rdx, rax
    mov     rsi, [rbx + CTX_BUF_K]
    mov     r8,  [rbx + CTX_BUF_V]
    mov     r12, [rbx + CTX_N_KV_HEADS]
.kv_head_lp:
    xor     r9d, r9d
.kv_copy_lp:
    cmp     r9, r14
    jae     .kv_head_next
    vmovups ymm0, [rsi + r9]
    vmovups ymm1, [r8 + r9]
    vmovups [rdi + r9], ymm0
    vmovups [rdx + r9], ymm1
    add     r9, 32
    jmp     .kv_copy_lp
.kv_head_next:
    add     rsi, r14
    add     r8,  r14
    add     rdi, r15
    add     rdx, r15
    dec     r12
    jnz     .kv_head_lp
%endif

    ; --- 3f. Parallel GQA Attention over heads h = 0 .. n_heads - 1 ---
    mov     rdi, [rsp + 120]            ; layer_kv_base
    mov     rsi, [rsp + 0]              ; pos
    mov     edx, [rsp + 116]            ; gqa_ratio (upper 32 bits)
    shl     rdx, 32
    mov     eax, [rsp + 112]            ; att_scale float32 bits (lower 32 bits)
    or      rdx, rax
    mov     rcx, [rbx + CTX_N_HEADS]
    call    tp_gqa_attn
%else
    ; Legacy layout: cache[l, pos, kv_h, head_dim]
    mov     rcx, [rsp + 0]              ; pos
    imul    rcx, [rbx + CTX_KV_DIM]
    shl     rcx, 2
    add     rax, rcx                    ; total byte offset into k_cache / v_cache

    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    add     rdi, rax
    mov     rsi, [rbx + CTX_BUF_K]
    mov     rdx, [rbx + CTX_BUF_V_CACHE]
    add     rdx, rax
    mov     r8,  [rbx + CTX_BUF_V]
    mov     rcx, [rbx + CTX_KV_DIM]
    shl     rcx, 2                      ; kv_bytes
    xor     r9d, r9d
.kv_copy_lp:
    cmp     r9, rcx
    jae     .kv_copy_done
    vmovups ymm0, [rsi + r9]
    vmovups ymm1, [r8 + r9]
    vmovups [rdi + r9], ymm0
    vmovups [rdx + r9], ymm1
    add     r9, 32
    jmp     .kv_copy_lp
.kv_copy_done:

    ; --- 3f. GQA Attention over all heads h = 0 .. n_heads - 1 ---
    xor     r12d, r12d                  ; h = 0
.head_lp:
    cmp     r12, [rbx + CTX_N_HEADS]
    jae     .att_done

    ; kv_h = h / gqa_ratio
    mov     eax, r12d
    xor     edx, edx
    div     dword [rsp + 116]           ; eax = kv_h
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2                      ; kv_h_bytes = kv_h * head_dim * 4
    mov     r13, rax                    ; r13 = kv_h_bytes

    ; q_head = buf_q + h * head_dim * 4
    mov     rax, r12
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    mov     r14, [rbx + CTX_BUF_Q]
    add     r14, rax                    ; r14 = q_head

    ; Compute attention scores[0..pos]: dot(q_head, k_cache[l, t, kv_h]) * att_scale
    mov     r15, [rbx + CTX_BUF_K_CACHE]
    add     r15, [rsp + 120]            ; layer_k_base
    add     r15, r13                    ; k_ptr for t = 0
    mov     rbp, [rbx + CTX_KV_DIM]
    shl     rbp, 2                      ; step per timestep t = kv_dim * 4

    xor     ecx, ecx                    ; t = 0
    mov     r11, [rbx + CTX_BUF_ATT_SCR]
.score_lp:
    cmp     rcx, [rsp + 0]
    ja      .scores_done
    push    rcx
    push    r11                         ; 2 pushes -> 16B aligned
    mov     rdi, r14                    ; q_head
    mov     rsi, r15                    ; k_vec
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    dot_f32_avx2                ; xmm0 = dot
    pop     r11
    pop     rcx
    vmulss  xmm0, xmm0, [rsp + 112]     ; * att_scale
    vmovss  [r11 + rcx*4], xmm0
    add     r15, rbp
    inc     rcx
    jmp     .score_lp

.scores_done:
    ; Softmax scores[0..pos] (length = pos + 1)
    mov     rdi, [rbx + CTX_BUF_ATT_SCR]
    mov     rsi, [rsp + 0]
    inc     rsi
    call    softmax_avx2

    ; Zero att_head = buf_att_out + h * head_dim * 4
    mov     rax, r12
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    mov     r14, [rbx + CTX_BUF_ATT_OUT]
    add     r14, rax                    ; r14 = att_head

    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
    vxorps  ymm0, ymm0, ymm0
    xor     eax, eax
.zero_att:
    cmp     rax, rcx
    jae     .val_accum
    vmovups [r14 + rax], ymm0
    add     rax, 32
    jmp     .zero_att

.val_accum:
    ; Weighted sum of V vectors: att_head += probs[t] * v_cache[l, t, kv_h]
    mov     r15, [rbx + CTX_BUF_V_CACHE]
    add     r15, [rsp + 120]
    add     r15, r13                    ; v_ptr for t = 0
    xor     ecx, ecx
    mov     r11, [rbx + CTX_BUF_ATT_SCR]
.val_lp:
    cmp     rcx, [rsp + 0]
    ja      .head_next
    vmovss  xmm0, [r11 + rcx*4]         ; prob[t]
    push    rcx
    push    r11
    mov     rdi, r14                    ; att_head
    mov     rsi, r15                    ; v_vec
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    saxpy_f32_avx2
    pop     r11
    pop     rcx
    add     r15, rbp
    inc     rcx
    jmp     .val_lp

.head_next:
    inc     r12
    jmp     .head_lp
%endif

.att_done:
    ; --- 3g. Output projection + residual: buf_x += o_proj @ buf_att_out ---
    SET_WQ4 Q4C_O
    mov     rdi, [rsp + 80]             ; o_proj
    mov     rsi, [rbx + CTX_BUF_ATT_OUT]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_Q_DIM]
    call    tp_matmul_q8_0

    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2

    ; --- 3h. Post-attention RMSNorm + SwiGLU MLP + residual ---
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rsp + 48]             ; post_norm
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

    ; Fused gate_proj + up_proj in ONE parallel matmul (contiguous in weights & arena!)
    SET_WQ4 Q4C_GU
    mov     rdi, [rsp + 88]             ; gate_proj (contiguous with up_proj)
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_GATE]   ; buf_gate (contiguous with buf_up)
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    add     rcx, rcx                    ; M = 2 * hidden_dim (6144)
    mov     r8,  [rbx + CTX_DIM]        ; K = dim (1024)
    call    tp_matmul_q8_0

    ; SwiGLU: buf_gate = silu(buf_gate) * buf_up
    mov     rdi, [rbx + CTX_BUF_GATE]
    mov     rsi, [rbx + CTX_BUF_UP]
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    call    silu_mul_avx2

    ; down_proj + residual
    SET_WQ4 Q4C_DOWN
    mov     rdi, [rsp + 104]            ; down_proj
    mov     rsi, [rbx + CTX_BUF_GATE]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_HIDDEN_DIM]
    call    tp_matmul_q8_0

    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2

    inc     qword [rsp + 16]
    jmp     .layer_lp

.layers_done:
    cmp     qword [rsp + 8], 0
    je      .done

    ; 4. Final RMSNorm + tied LM-head projection -> buf_logits
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_FINAL_NORM_PTR]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

%if FAST_Q8
    mov     edi, [rbx + CTX_Q4_EMBED]   ; LM head uses the embedding weight type
    call    matmul_set_wq4
%endif
    mov     rdi, [rbx + CTX_EMB_PTR]    ; tied embeddings!
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_BUF_LOGITS]
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     r8,  [rbx + CTX_DIM]
    call    tp_matmul_q8_0

.done:
    add     rsp, 136
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if FAST_Q8
; ----------------------------------------------------------------------------
; void gqa_attn_range(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
;                     uint64 h0, uint64 h1)
; rdi = layer_kv_base, rsi = pos, rdx = (gqa_ratio << 32) | att_scale_bits,
; rcx = h0, r8 = h1
; Thread-safe parallel GQA attention over contiguous cache[l, kv_h, pos, hd].
; ----------------------------------------------------------------------------
gqa_attn_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
%if KV8
    sub     rsp, 72                     ; 6 pushes(48) + 72 + ret(8) = 128 (16B aligned)
    ; [rsp + 0]  = layer_kv_base (int8 bytes)
    ; [rsp + 8]  = pos
    ; [rsp + 16] = att_scale (f32)
    ; [rsp + 20] = gqa_ratio (u32)
    ; [rsp + 24] = h1
    ; [rsp + 32] = kv_head_stride (max_seq * head_dim) int8
    ; [rsp + 40] = scale_head_stride (max_seq * 4)
    ; [rsp + 48] = layer_scale_base
    ; [rsp + 56] = kv_h (u64)   ; must not overlap layer_scale_base
%else
    sub     rsp, 40                     ; 6 pushes(48) + 40 + ret(8) = 96 (16B aligned)
    ; [rsp + 0]  = layer_kv_base
    ; [rsp + 8]  = pos
    ; [rsp + 16] = att_scale (f32)
    ; [rsp + 20] = gqa_ratio (u32)
    ; [rsp + 24] = h1
    ; [rsp + 32] = kv_head_stride (max_seq * head_dim * 4)
%endif

    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], edx             ; att_scale bits
    shr     rdx, 32
    mov     [rsp + 20], edx             ; gqa_ratio
    mov     [rsp + 24], r8              ; h1

    LOAD_CTX rbx
%if KV8
    mov     rbp, [rbx + CTX_HEAD_DIM]   ; int8 step per timestep
    mov     rax, [rbx + CTX_MAX_SEQ]
    imul    rax, rbp
    mov     [rsp + 32], rax             ; kv_head_stride
    mov     rax, [rbx + CTX_MAX_SEQ]
    shl     rax, 2
    mov     [rsp + 40], rax             ; scale_head_stride
    ; layer_scale_base = (layer_kv_base / kv_dim) * n_kv_heads * 4
    mov     rax, [rsp + 0]
    xor     edx, edx
    div     qword [rbx + CTX_KV_DIM]
    imul    rax, [rbx + CTX_N_KV_HEADS]
    shl     rax, 2
    mov     [rsp + 48], rax
%else
    mov     rbp, [rbx + CTX_HEAD_DIM]
    shl     rbp, 2                      ; rbp = head_bytes (step per t = 512B contiguous!)
    mov     rax, [rbx + CTX_MAX_SEQ]
    imul    rax, rbp
    mov     [rsp + 32], rax             ; kv_head_stride
%endif

    mov     r12, rcx                    ; h = h0
.h_lp:
    cmp     r12, [rsp + 24]
    jae     .h_done

    ; kv_h = h / gqa_ratio; r13 = layer_kv_base + kv_h * kv_head_stride
    mov     eax, r12d
    xor     edx, edx
    div     dword [rsp + 20]
%if KV8
    mov     [rsp + 56], rax
%endif
    imul    rax, [rsp + 32]
    add     rax, [rsp + 0]
    mov     r13, rax

%if KV8
    ; r8 = K scales for this head, r9 = V scales
    mov     rax, [rsp + 56]
    imul    rax, [rsp + 40]
    add     rax, [rsp + 48]
    mov     r8, [rbx + CTX_BUF_K_SCALES]
    add     r8, rax
    mov     r9, [rbx + CTX_BUF_V_SCALES]
    add     r9, rax

    ; q_head = buf_q + h * head_dim * 4  (Q stays fp32)
    mov     rax, r12
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    mov     r14, [rbx + CTX_BUF_Q]
    add     r14, rax
%else
    ; q_head = buf_q + h * head_bytes
    mov     rax, r12
    imul    rax, rbp
    mov     r14, [rbx + CTX_BUF_Q]
    add     r14, rax
%endif

    ; Private score buffer scr_h = buf_att_scr + h * max_seq * 4
    mov     r11, r12
    imul    r11, [rbx + CTX_MAX_SEQ]
    shl     r11, 2
    add     r11, [rbx + CTX_BUF_ATT_SCR]

    ; Scores[0..pos]: dot(q_head, k_cache[l, kv_h, t]) * att_scale [* k_scale]
    mov     r15, [rbx + CTX_BUF_K_CACHE]
    add     r15, r13
    xor     ecx, ecx
.sc_lp:
    cmp     rcx, [rsp + 8]
    ja      .sc_done
    push    rcx
    push    r11
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, [rbx + CTX_HEAD_DIM]
%if KV8
    call    dot_f32_i8_avx2
    pop     r11
    pop     rcx
    vmulss  xmm0, xmm0, [r8 + rcx*4]    ; * k_scale
    vmulss  xmm0, xmm0, [rsp + 16]      ; * att_scale
%else
    call    dot_f32_avx2
    pop     r11
    pop     rcx
    vmulss  xmm0, xmm0, [rsp + 16]
%endif
    vmovss  [r11 + rcx*4], xmm0
    add     r15, rbp
    inc     rcx
    jmp     .sc_lp

.sc_done:
    push    r11
    sub     rsp, 8                      ; 16B align
    mov     rdi, r11
    mov     rsi, [rsp + 24]             ; pos (rsp+8 + 16 = rsp+24)
    inc     rsi
    call    softmax_avx2
    add     rsp, 8
    pop     r11

    ; Zero att_head = buf_att_out + h * head_dim * 4
    mov     rax, r12
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    mov     r14, [rbx + CTX_BUF_ATT_OUT]
    add     r14, rax
    mov     rdx, [rbx + CTX_HEAD_DIM]
    shl     rdx, 2
    vxorps  ymm0, ymm0, ymm0
    xor     eax, eax
.z_lp:
    cmp     rax, rdx
    jae     .v_acc
    vmovups [r14 + rax], ymm0
    add     rax, 32
    jmp     .z_lp

.v_acc:
    mov     r15, [rbx + CTX_BUF_V_CACHE]
    add     r15, r13
    xor     ecx, ecx
.v_lp:
    cmp     rcx, [rsp + 8]
    ja      .h_next
    vmovss  xmm0, [r11 + rcx*4]
%if KV8
    vmulss  xmm0, xmm0, [r9 + rcx*4]    ; alpha = prob * v_scale
%endif
    push    rcx
    push    r11
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, [rbx + CTX_HEAD_DIM]
%if KV8
    call    saxpy_i8_f32_avx2
%else
    call    saxpy_f32_avx2
%endif
    pop     r11
    pop     rcx
    add     r15, rbp
    inc     rcx
    jmp     .v_lp

.h_next:
    inc     r12
    jmp     .h_lp

.h_done:
%if KV8
    add     rsp, 72
%else
    add     rsp, 40
%endif
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%endif


; ----------------------------------------------------------------------------
; void model_set_ctx(void *ctx)
; rdi = context (NULL -> g_ctx). Also reapplies matmul scale / weight-type flags.
; ----------------------------------------------------------------------------
model_set_ctx:
    test    rdi, rdi
    jnz     .set
    lea     rdi, [rel g_ctx]
.set:
    mov     [rel g_active_ctx], rdi
    push    rdi
    mov     edi, [rdi + CTX_FP16_SCALES]
    call    matmul_set_fp16
%if FAST_Q8
    xor     edi, edi
    call    matmul_set_wq4
%endif
    pop     rdi
    ret

; ----------------------------------------------------------------------------
; void transformer_forward_batch(const uint32 *tokens, uint64 n, uint64 start_pos,
;                                int compute_logits)
; rdi = tokens, rsi = n, rdx = start_pos, rcx = compute_logits
;
; For n>1, each weight matrix is streamed once and applied to all n activations
; (matmul_prepare_batch). KV is written at start_pos .. start_pos+n-1. When
; compute_logits != 0, n * vocab logits are stored in the batch logits area
; and the last row is copied to CTX_BUF_LOGITS for pick_next_token.
; n is clamped to CTX_BATCH_CAP. n<=1 falls back to transformer_forward.
; ----------------------------------------------------------------------------
transformer_forward_batch:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 312                    ; 48+312+8=368 (16B aligned)
    ; [rsp+0]   tokens
    ; [rsp+8]   n
    ; [rsp+16]  start_pos
    ; [rsp+24]  compute_logits
    ; [rsp+32]  layer
    ; [rsp+40..120] layer tensor pointers (see transformer_forward)
    ; [rsp+128] att_scale (f32), [rsp+132] gqa_ratio (u32)
    ; [rsp+136] layer_kv_base
    ; [rsp+144] p_x
    ; [rsp+152] p_xb
    ; [rsp+160] p_qkv
    ; [rsp+168] p_att
    ; [rsp+176] p_gu
    ; [rsp+184] p_logits
    ; [rsp+192] p_cos
    ; [rsp+200] p_sin
    ; [rsp+208] stride_x
    ; [rsp+216] stride_qkv
    ; [rsp+224] stride_att
    ; [rsp+232] stride_gu
    ; [rsp+240] stride_logits
    ; [rsp+248] stride_cs
    ; [rsp+256] saved_q
    ; [rsp+264] saved_k
    ; [rsp+272] saved_v
    ; [rsp+280] saved_att
    ; [rsp+288] saved_cos
    ; [rsp+296] saved_sin

    cmp     rsi, 1
    ja      .batch
    test    rsi, rsi
    jz      .leave
    mov     edi, [rdi]
    mov     rsi, rdx
    mov     rdx, rcx
    call    transformer_forward
    jmp     .leave

.batch:
    LOAD_CTX rbx
    cmp     rsi, [rbx + CTX_BATCH_CAP]
    jbe     .n_ok
    mov     rsi, [rbx + CTX_BATCH_CAP]
.n_ok:
    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rcx

    ; Carve CTX_BUF_BATCH into per-tensor regions
    mov     rax, [rbx + CTX_BUF_BATCH]
    mov     [rsp + 144], rax            ; p_x
    mov     r8, [rsp + 8]               ; n
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    mov     [rsp + 208], rcx            ; stride_x
    imul    rcx, r8
    add     rax, rcx
    mov     [rsp + 152], rax            ; p_xb
    add     rax, rcx

    mov     rcx, [rbx + CTX_Q_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
    shl     rcx, 2
    mov     [rsp + 216], rcx            ; stride_qkv
    mov     [rsp + 160], rax            ; p_qkv
    imul    rcx, r8
    add     rax, rcx

    mov     rcx, [rbx + CTX_Q_DIM]
    shl     rcx, 2
    mov     [rsp + 224], rcx            ; stride_att
    mov     [rsp + 168], rax            ; p_att
    imul    rcx, r8
    add     rax, rcx

    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    add     rcx, rcx
    shl     rcx, 2
    mov     [rsp + 232], rcx            ; stride_gu
    mov     [rsp + 176], rax            ; p_gu
    imul    rcx, r8
    add     rax, rcx

    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    shl     rcx, 2
    mov     [rsp + 240], rcx            ; stride_logits
    mov     [rsp + 184], rax            ; p_logits
    imul    rcx, r8
    add     rax, rcx

    mov     rcx, [rbx + CTX_HEAD_DIM]
    shr     rcx, 1
    shl     rcx, 2
    mov     [rsp + 248], rcx            ; stride_cs
    mov     [rsp + 192], rax            ; p_cos
    imul    rcx, r8
    add     rax, rcx
    mov     [rsp + 200], rax            ; p_sin

    mov     rax, [rbx + CTX_HEAD_DIM]
    vcvtsi2ss xmm0, xmm0, rax
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel t_one]
    vdivss  xmm1, xmm1, xmm0
    vmovss  [rsp + 128], xmm1
    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     [rsp + 132], eax

    mov     rax, [rbx + CTX_BUF_Q]
    mov     [rsp + 256], rax
    mov     rax, [rbx + CTX_BUF_K]
    mov     [rsp + 264], rax
    mov     rax, [rbx + CTX_BUF_V]
    mov     [rsp + 272], rax
    mov     rax, [rbx + CTX_BUF_ATT_OUT]
    mov     [rsp + 280], rax
    mov     rax, [rbx + CTX_BUF_COS]
    mov     [rsp + 288], rax
    mov     rax, [rbx + CTX_BUF_SIN]
    mov     [rsp + 296], rax

    ; --- Embed + RoPE tables for every position ---
    xor     r12d, r12d
.emb_lp:
    cmp     r12, [rsp + 8]
    jae     .emb_done
    mov     rax, [rsp + 0]
    mov     edi, [rax + r12*4]
    mov     rax, [rbx + CTX_DIM]
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     rdx, rax
    shr     rdx, cl
    mov     ecx, [rbx + CTX_Q4_EMBED]
    mov     r8, rax
    shr     r8, cl
    add     rdx, r8
    imul    rdi, rdx
    add     rdi, [rbx + CTX_EMB_PTR]
    mov     rsi, r12
    imul    rsi, [rsp + 208]
    add     rsi, [rsp + 144]
    mov     rdx, rax
%if FAST_Q8
    test    ecx, ecx
    jz      .emb_q8
    call    dequant_row_q4_0
    jmp     .emb_row_done
.emb_q8:
%endif
    call    dequant_row_q8_0
.emb_row_done:
    mov     rax, r12
    imul    rax, [rsp + 248]
    mov     rdi, [rsp + 192]
    add     rdi, rax
    mov     rsi, [rsp + 200]
    add     rsi, rax
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shr     rcx, 1
    mov     r8, [rsp + 16]
    add     r8, r12
    call    compute_rope_cs
    inc     r12
    jmp     .emb_lp
.emb_done:

    ; --- Layer loop ---
    mov     qword [rsp + 32], 0
.layer_lp:
    mov     rax, [rsp + 32]
    cmp     rax, [rbx + CTX_N_LAYERS]
    jae     .layers_done

    imul    rax, [rbx + CTX_LAYER_STRIDE]
    add     rax, [rbx + CTX_LAYERS_PTR]
    mov     [rsp + 40], rax             ; in_norm
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 48], rax             ; q_norm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 56], rax             ; k_norm
    add     rax, rcx
    mov     [rsp + 64], rax             ; post_norm
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx

    ROW_STRIDE r12, [rbx + CTX_DIM], Q4C_QKV
    ALIGN64 rax
    mov     [rsp + 72], rax             ; q_proj
    mov     rcx, [rbx + CTX_Q_DIM]
    imul    rcx, r12
    add     rax, rcx
    ALIGN64 rax
    mov     [rsp + 80], rax             ; k_proj
    mov     rcx, [rbx + CTX_KV_DIM]
    imul    rcx, r12
    add     rax, rcx
    ALIGN64 rax
    mov     [rsp + 88], rax             ; v_proj
    add     rax, rcx
    ALIGN64 rax
    mov     [rsp + 96], rax             ; o_proj
    ROW_STRIDE r13, [rbx + CTX_Q_DIM], Q4C_O
    imul    r13, [rbx + CTX_DIM]
    add     rax, r13
    ALIGN64 rax
    mov     [rsp + 104], rax            ; gate_proj
    ROW_STRIDE r12, [rbx + CTX_DIM], Q4C_GU
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    imul    rcx, r12
    add     rax, rcx
    ALIGN64 rax
    mov     [rsp + 112], rax            ; up_proj
    add     rax, rcx
    ALIGN64 rax
    mov     [rsp + 120], rax            ; down_proj

    ; Input RMSNorm for every j: p_xb[j] = rmsnorm(p_x[j], in_norm)
    xor     r12d, r12d
.rms_in_lp:
    cmp     r12, [rsp + 8]
    jae     .rms_in_done
    mov     rax, r12
    imul    rax, [rsp + 208]
    mov     rdi, [rsp + 152]
    add     rdi, rax
    mov     rsi, [rsp + 144]
    add     rsi, rax
    mov     rdx, [rsp + 40]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    inc     r12
    jmp     .rms_in_lp
.rms_in_done:

    ; Fused QKV matmul, batched
    SET_WQ4 Q4C_QKV
    mov     rdi, [rsp + 152]            ; x = p_xb
    mov     rsi, [rbx + CTX_DIM]
    mov     rdx, [rsp + 8]
    mov     rcx, [rsp + 208]
    mov     r8, [rsp + 216]
    call    matmul_prepare_batch
    mov     rdi, [rsp + 72]             ; q_proj (contiguous k,v)
    mov     rsi, [rsp + 152]
    mov     rdx, [rsp + 160]
    mov     rcx, [rbx + CTX_Q_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
    mov     r8, [rbx + CTX_DIM]
    call    tp_matmul_q8_0
    call    matmul_batch_end

    ; Per-position: QK-norm, RoPE, KV store, GQA attention
    xor     r12d, r12d
.pos_lp:
    cmp     r12, [rsp + 8]
    jae     .pos_done

    ; Point ctx single-token buffers at this position's slices
    mov     rax, r12
    imul    rax, [rsp + 216]
    add     rax, [rsp + 160]            ; qkv[j]
    mov     [rbx + CTX_BUF_Q], rax
    mov     rcx, [rbx + CTX_Q_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rbx + CTX_BUF_K], rax
    mov     rcx, [rbx + CTX_KV_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rbx + CTX_BUF_V], rax
    mov     rax, r12
    imul    rax, [rsp + 224]
    add     rax, [rsp + 168]
    mov     [rbx + CTX_BUF_ATT_OUT], rax
    mov     rax, r12
    imul    rax, [rsp + 248]
    mov     rcx, [rsp + 192]
    add     rcx, rax
    mov     [rbx + CTX_BUF_COS], rcx
    mov     rcx, [rsp + 200]
    add     rcx, rax
    mov     [rbx + CTX_BUF_SIN], rcx

    ; QK-Norm
    mov     r13, [rbx + CTX_BUF_Q]
    mov     r14, [rbx + CTX_N_HEADS]
    mov     r15, [rbx + CTX_HEAD_DIM]
    shl     r15, 2
.qnorm_lp:
    mov     rdi, r13
    mov     rsi, r13
    mov     rdx, [rsp + 48]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r13, r15
    dec     r14
    jnz     .qnorm_lp
    mov     r13, [rbx + CTX_BUF_K]
    mov     r14, [rbx + CTX_N_KV_HEADS]
.knorm_lp:
    mov     rdi, r13
    mov     rsi, r13
    mov     rdx, [rsp + 56]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r13, r15
    dec     r14
    jnz     .knorm_lp

    mov     rdi, [rbx + CTX_BUF_Q]
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
    mov     rcx, [rbx + CTX_N_HEADS]
    mov     r8, [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2
    mov     rdi, [rbx + CTX_BUF_K]
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
    mov     rcx, [rbx + CTX_N_KV_HEADS]
    mov     r8, [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2

    ; Store K,V at cache[l, kv_h, pos+j, hd]
    mov     rax, [rsp + 32]             ; l
    imul    rax, [rbx + CTX_MAX_SEQ]
    imul    rax, [rbx + CTX_KV_DIM]
%if !(KV8 && FAST_Q8)
    shl     rax, 2
%endif
    mov     [rsp + 136], rax
%if KV8
    ; Head-major Q8 KV: int8 cache + fp32 scale. r12 = j must be preserved.
    push    r12
    mov     r14, [rbx + CTX_HEAD_DIM]   ; int8 bytes per head
    mov     r15, [rbx + CTX_MAX_SEQ]
    imul    r15, r14                    ; kv_head_data_stride
    mov     rcx, [rsp + 24]             ; pos (rsp+16, +8 for the push)
    add     rcx, [rsp]                  ; + j
    imul    rcx, r14
    add     rax, rcx
    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    add     rdi, rax
    mov     r8,  [rbx + CTX_BUF_V_CACHE]
    add     r8,  rax
    mov     rax, [rsp + 40]             ; l (rsp+32+8)
    imul    rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, [rbx + CTX_MAX_SEQ]
    add     rax, [rsp + 24]             ; pos
    add     rax, [rsp]                  ; + j
    shl     rax, 2
    mov     r11, [rbx + CTX_BUF_K_SCALES]
    add     r11, rax
    mov     r10, [rbx + CTX_BUF_V_SCALES]
    add     r10, rax
    mov     rsi, [rbx + CTX_BUF_K]
    mov     r9,  [rbx + CTX_BUF_V]
    mov     rbp, [rbx + CTX_N_KV_HEADS]
    mov     r13, [rbx + CTX_MAX_SEQ]
    shl     r13, 2                      ; scale_head_stride
.kv_head_lp:
    push    rdi
    push    r8
    push    rsi
    push    r9
    push    r11
    push    r10
    mov     rdi, [rsp + 24]             ; src K
    mov     rsi, [rsp + 40]             ; dest K
    mov     rdx, [rsp + 8]              ; scale K
    mov     rcx, r14
    call    quantize_vec_q8
    mov     rdi, [rsp + 16]             ; src V
    mov     rsi, [rsp + 32]             ; dest V
    mov     rdx, [rsp]                  ; scale V
    mov     rcx, r14
    call    quantize_vec_q8
    pop     r10
    pop     r11
    pop     r9
    pop     rsi
    pop     r8
    pop     rdi
    lea     rsi, [rsi + r14*4]
    lea     r9,  [r9  + r14*4]
    add     rdi, r15
    add     r8,  r15
    add     r11, r13
    add     r10, r13
    dec     rbp
    jnz     .kv_head_lp
    pop     r12
%else
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2                      ; head_bytes
    mov     r15, [rbx + CTX_MAX_SEQ]
    imul    r15, r14                    ; kv_head_stride
    mov     rcx, [rsp + 16]
    add     rcx, r12                    ; pos + j
    imul    rcx, r14
    add     rax, rcx
    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    add     rdi, rax
    mov     rdx, [rbx + CTX_BUF_V_CACHE]
    add     rdx, rax
    mov     rsi, [rbx + CTX_BUF_K]
    mov     r8, [rbx + CTX_BUF_V]
    mov     rbp, [rbx + CTX_N_KV_HEADS]
.kv_head_lp:
    xor     r9d, r9d
.kv_copy_lp:
    cmp     r9, r14
    jae     .kv_head_next
    vmovups ymm0, [rsi + r9]
    vmovups ymm1, [r8 + r9]
    vmovups [rdi + r9], ymm0
    vmovups [rdx + r9], ymm1
    add     r9, 32
    jmp     .kv_copy_lp
.kv_head_next:
    add     rsi, r14
    add     r8, r14
    add     rdi, r15
    add     rdx, r15
    dec     rbp
    jnz     .kv_head_lp
%endif

    ; GQA attention at pos+j
    mov     rdi, [rsp + 136]
    mov     rsi, [rsp + 16]
    add     rsi, r12
    mov     edx, [rsp + 132]
    shl     rdx, 32
    mov     eax, [rsp + 128]
    or      rdx, rax
    mov     rcx, [rbx + CTX_N_HEADS]
    call    tp_gqa_attn

    inc     r12
    jmp     .pos_lp
.pos_done:

    ; Restore att_out pointer base for the O matmul (batch of att rows)
    ; O-proj: p_xb[j] = o_proj @ p_att[j]; residual into p_x[j]
    SET_WQ4 Q4C_O
    mov     rdi, [rsp + 168]            ; x = p_att
    mov     rsi, [rbx + CTX_Q_DIM]
    mov     rdx, [rsp + 8]
    mov     rcx, [rsp + 224]
    mov     r8, [rsp + 208]
    call    matmul_prepare_batch
    mov     rdi, [rsp + 96]
    mov     rsi, [rsp + 168]
    mov     rdx, [rsp + 152]            ; p_xb
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rbx + CTX_Q_DIM]
    call    tp_matmul_q8_0
    call    matmul_batch_end

    xor     r12d, r12d
.ores_lp:
    cmp     r12, [rsp + 8]
    jae     .ores_done
    mov     rax, r12
    imul    rax, [rsp + 208]
    mov     rdi, [rsp + 144]
    add     rdi, rax
    mov     rsi, [rsp + 152]
    add     rsi, rax
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
    inc     r12
    jmp     .ores_lp
.ores_done:

    ; Post-attn RMSNorm
    xor     r12d, r12d
.rms_p_lp:
    cmp     r12, [rsp + 8]
    jae     .rms_p_done
    mov     rax, r12
    imul    rax, [rsp + 208]
    mov     rdi, [rsp + 152]
    add     rdi, rax
    mov     rsi, [rsp + 144]
    add     rsi, rax
    mov     rdx, [rsp + 64]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    inc     r12
    jmp     .rms_p_lp
.rms_p_done:

    ; Fused gate+up
    SET_WQ4 Q4C_GU
    mov     rdi, [rsp + 152]
    mov     rsi, [rbx + CTX_DIM]
    mov     rdx, [rsp + 8]
    mov     rcx, [rsp + 208]
    mov     r8, [rsp + 232]
    call    matmul_prepare_batch
    mov     rdi, [rsp + 104]
    mov     rsi, [rsp + 152]
    mov     rdx, [rsp + 176]
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    add     rcx, rcx
    mov     r8, [rbx + CTX_DIM]
    call    tp_matmul_q8_0
    call    matmul_batch_end

    xor     r12d, r12d
.silu_lp:
    cmp     r12, [rsp + 8]
    jae     .silu_done
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 2                      ; hidden bytes
    mov     rdi, r12
    imul    rdi, [rsp + 232]
    add     rdi, [rsp + 176]            ; gate[j]
    lea     rsi, [rdi + rax]            ; up[j] (gate and up are contiguous in a GU row)
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    call    silu_mul_avx2
    inc     r12
    jmp     .silu_lp
.silu_done:

    ; down_proj + residual
    SET_WQ4 Q4C_DOWN
    ; x is gate[j] (first half of GU row), stride_gu = 2*hidden*4
    mov     rdi, [rsp + 176]
    mov     rsi, [rbx + CTX_HIDDEN_DIM]
    mov     rdx, [rsp + 8]
    mov     rcx, [rsp + 232]
    mov     r8, [rsp + 208]
    call    matmul_prepare_batch
    mov     rdi, [rsp + 120]
    mov     rsi, [rsp + 176]
    mov     rdx, [rsp + 152]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rbx + CTX_HIDDEN_DIM]
    call    tp_matmul_q8_0
    call    matmul_batch_end

    xor     r12d, r12d
.dres_lp:
    cmp     r12, [rsp + 8]
    jae     .dres_done
    mov     rax, r12
    imul    rax, [rsp + 208]
    mov     rdi, [rsp + 144]
    add     rdi, rax
    mov     rsi, [rsp + 152]
    add     rsi, rax
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
    inc     r12
    jmp     .dres_lp
.dres_done:

    inc     qword [rsp + 32]
    jmp     .layer_lp

.layers_done:
    ; Restore ctx single-token buffer pointers
    mov     rax, [rsp + 256]
    mov     [rbx + CTX_BUF_Q], rax
    mov     rax, [rsp + 264]
    mov     [rbx + CTX_BUF_K], rax
    mov     rax, [rsp + 272]
    mov     [rbx + CTX_BUF_V], rax
    mov     rax, [rsp + 280]
    mov     [rbx + CTX_BUF_ATT_OUT], rax
    mov     rax, [rsp + 288]
    mov     [rbx + CTX_BUF_COS], rax
    mov     rax, [rsp + 296]
    mov     [rbx + CTX_BUF_SIN], rax

    cmp     qword [rsp + 24], 0
    je      .leave

    ; Final RMSNorm + tied LM head, batched
    xor     r12d, r12d
.fnorm_lp:
    cmp     r12, [rsp + 8]
    jae     .fnorm_done
    mov     rax, r12
    imul    rax, [rsp + 208]
    mov     rdi, [rsp + 144]
    add     rdi, rax
    mov     rsi, rdi
    mov     rdx, [rbx + CTX_FINAL_NORM_PTR]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    inc     r12
    jmp     .fnorm_lp
.fnorm_done:

%if FAST_Q8
    mov     edi, [rbx + CTX_Q4_EMBED]
    call    matmul_set_wq4
%endif
    mov     rdi, [rsp + 144]
    mov     rsi, [rbx + CTX_DIM]
    mov     rdx, [rsp + 8]
    mov     rcx, [rsp + 208]
    mov     r8, [rsp + 240]
    call    matmul_prepare_batch
    mov     rdi, [rbx + CTX_EMB_PTR]
    mov     rsi, [rsp + 144]
    mov     rdx, [rsp + 184]
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     r8, [rbx + CTX_DIM]
    call    tp_matmul_q8_0
    call    matmul_batch_end

    ; Publish batch logits and copy the last row into CTX_BUF_LOGITS
    mov     rax, [rsp + 184]
    mov     [rel g_fwd_batch_logits], rax
    mov     rax, [rsp + 240]
    mov     [rel g_fwd_batch_stride], rax
    cld
    mov     rax, [rsp + 8]
    dec     rax
    imul    rax, [rsp + 240]
    add     rax, [rsp + 184]
    mov     rsi, rax
    mov     rdi, [rbx + CTX_BUF_LOGITS]
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    shl     rcx, 2
    rep     movsb

.leave:
    vzeroupper
    add     rsp, 312
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if FAST_Q8
; ----------------------------------------------------------------------------
; void transformer_prefill_n(const uint32 *tokens, uint64 pos0, uint64 n,
;                            int compute_logits)
; rdi = tokens, rsi = pos0, rdx = n (1..PREFILL_TILE), rcx = compute_logits
; for the last token of the tile (only used if this tile finishes the prompt).
; n == 1 falls through to transformer_forward so decode can share a caller.
; ----------------------------------------------------------------------------
transformer_prefill_n:
    cmp     rdx, 1
    ja      .batch
    mov     eax, [rdi]
    mov     rdi, rax
    mov     rdx, rcx
    jmp     transformer_forward

.batch:
    ; Count tokens that actually take the weight-reuse tile kernels (n >= 2).
    lea     rax, [rel g_ctx_draft]
    cmp     rax, [rel g_active_ctx]
    je      .tile_draft
    add     [rel g_pf_tile_toks], rdx
    jmp     .tile_counted
.tile_draft:
    add     [rel g_pf_tile_draft], rdx
.tile_counted:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 264
    ; [0] tokens [8] pos0 [16] n [24] logits [32] l
    ; [40] in_norm [48] q_norm [56] k_norm [64] post_norm
    ; [72] q_proj [80] k_proj [88] v_proj [96] o_proj
    ; [104] gate_proj [112] up_proj [120] down_proj
    ; [128] att_scale f32  [132] gqa_ratio u32
    ; [136] layer_kv_base
    ; [144] tile_x  [152] tile_xb  [160] tile_qkv  [168] qkv_stride
    ; [176] tile_att [184] att_stride [192] tile_gu [200] gu_stride
    ; [208] tile_cos [216] tile_sin [224] cs_stride [232] x_stride
    ; [240] saved_Q  [248] saved_ATT [256] t

    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rcx
    LOAD_CTX rbx                        ; target or draft (g_active_ctx)

    ; att_scale, gqa_ratio
    mov     rax, [rbx + CTX_HEAD_DIM]
    vcvtsi2ss xmm0, xmm0, rax
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel t_one]
    vdivss  xmm1, xmm1, xmm0
    vmovss  [rsp + 128], xmm1
    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     [rsp + 132], eax

    ; Layout tile workspace
    mov     r12, [rbx + CTX_BUF_TILE]
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    mov     [rsp + 232], rax            ; x_stride
    mov     [rsp + 144], r12            ; tile_x
    mov     rcx, [rsp + 16]
    imul    rcx, rax
    add     r12, rcx
    mov     [rsp + 152], r12            ; tile_xb
    add     r12, rcx                    ; skip T * x_stride

    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    mov     [rsp + 168], rax            ; qkv_stride
    mov     [rsp + 160], r12            ; tile_qkv
    mov     rcx, [rsp + 16]
    imul    rcx, rax
    add     r12, rcx

    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    mov     [rsp + 184], rax            ; att_stride
    mov     [rsp + 176], r12            ; tile_att
    mov     rcx, [rsp + 16]
    imul    rcx, rax
    add     r12, rcx

    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 3                      ; 2 * hidden * 4
    mov     [rsp + 200], rax            ; gu_stride
    mov     [rsp + 192], r12            ; tile_gu
    mov     rcx, [rsp + 16]
    imul    rcx, rax
    add     r12, rcx

    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 1                      ; (head_dim/2) * 4
    mov     [rsp + 224], rax            ; cs_stride
    mov     [rsp + 208], r12            ; tile_cos
    mov     rcx, [rsp + 16]
    imul    rcx, rax
    add     r12, rcx
    mov     [rsp + 216], r12            ; tile_sin

    ; 1. Embed each token and precompute RoPE tables
    xor     r13, r13
.emb:
    cmp     r13, [rsp + 16]
    jae     .layers
    mov     rax, [rsp + 0]
    mov     edi, [rax + r13*4]          ; token id
    mov     rax, [rbx + CTX_DIM]
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     rdx, rax
    shr     rdx, cl
    mov     ecx, [rbx + CTX_Q4_EMBED]
    mov     r8, rax
    shr     r8, cl
    add     rdx, r8
    imul    rdi, rdx
    add     rdi, [rbx + CTX_EMB_PTR]
    mov     rsi, r13
    imul    rsi, [rsp + 232]
    add     rsi, [rsp + 144]            ; tile_x[t]
    mov     rdx, rax
    test    ecx, ecx
    jz      .emb_q8
    call    dequant_row_q4_0
    jmp     .rope_t
.emb_q8:
    call    dequant_row_q8_0
.rope_t:
    mov     rdi, r13
    imul    rdi, [rsp + 224]
    add     rdi, [rsp + 208]
    mov     rsi, r13
    imul    rsi, [rsp + 224]
    add     rsi, [rsp + 216]
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shr     rcx, 1
    mov     r8, [rsp + 8]
    add     r8, r13
    call    compute_rope_cs
    inc     r13
    jmp     .emb

    ; 2. Layers
.layers:
    mov     qword [rsp + 32], 0
.layer_lp:
    mov     rax, [rsp + 32]
    cmp     rax, [rbx + CTX_N_LAYERS]
    jae     .layers_done

    imul    rax, [rbx + CTX_LAYER_STRIDE]
    add     rax, [rbx + CTX_LAYERS_PTR]
    mov     [rsp + 40], rax             ; in_norm
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 48], rax             ; q_norm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 56], rax             ; k_norm
    add     rax, rcx
    mov     [rsp + 64], rax             ; post_norm
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx
    ROW_STRIDE r12, [rbx + CTX_DIM], Q4C_QKV
    ALIGN64 rax
    mov     [rsp + 72], rax             ; q_proj
    mov     rcx, [rbx + CTX_Q_DIM]
    imul    rcx, r12
    add     rax, rcx
    ALIGN64 rax
    mov     [rsp + 80], rax             ; k_proj (unused, contiguous)
    mov     rcx, [rbx + CTX_KV_DIM]
    imul    rcx, r12
    add     rax, rcx
    ALIGN64 rax
    mov     [rsp + 88], rax             ; v_proj
    add     rax, rcx
    ALIGN64 rax
    mov     [rsp + 96], rax             ; o_proj
    ROW_STRIDE r13, [rbx + CTX_Q_DIM], Q4C_O
    imul    r13, [rbx + CTX_DIM]
    add     rax, r13
    ALIGN64 rax
    mov     [rsp + 104], rax            ; gate_proj
    ROW_STRIDE r12, [rbx + CTX_DIM], Q4C_GU
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    imul    rcx, r12
    add     rax, rcx
    ALIGN64 rax
    mov     [rsp + 112], rax            ; up_proj
    add     rax, rcx                    ; rcx = hidden * row_stride_gu
    ALIGN64 rax
    mov     [rsp + 120], rax            ; down_proj

    ; -- input RMSNorm for each token --
    xor     r13, r13
.n1:
    cmp     r13, [rsp + 16]
    jae     .qkv
    mov     rdi, r13
    imul    rdi, [rsp + 232]
    add     rdi, [rsp + 152]            ; xb[t]
    mov     rsi, r13
    imul    rsi, [rsp + 232]
    add     rsi, [rsp + 144]            ; x[t]
    mov     rdx, [rsp + 40]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    inc     r13
    jmp     .n1

.qkv:
    SET_WQ4 Q4C_QKV
    mov     edi, [rsp + 16]
    mov     rsi, [rsp + 168]            ; out_stride = qkv
    mov     rdx, [rsp + 232]            ; x_stride
    call    matmul_set_tile
    mov     rdi, [rsp + 72]
    mov     rsi, [rsp + 152]
    mov     rdx, [rsp + 160]
    mov     rcx, [rbx + CTX_Q_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
    mov     r8,  [rbx + CTX_DIM]
    call    tp_matmul_q8_0_tile
    xor     edi, edi
    xor     esi, esi
    xor     edx, edx
    call    matmul_set_tile

    ; -- per-token QK-norm, RoPE, KV write, attention --
    xor     r13, r13
.tok_attn:
    cmp     r13, [rsp + 16]
    jae     .o_proj

    ; QK-norm
    mov     r12, r13
    imul    r12, [rsp + 168]
    add     r12, [rsp + 160]            ; qkv[t] = Q
    mov     r14, [rbx + CTX_N_HEADS]
    mov     r15, [rbx + CTX_HEAD_DIM]
    shl     r15, 2
.qnorm:
    mov     rdi, r12
    mov     rsi, r12
    mov     rdx, [rsp + 48]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r12, r15
    dec     r14
    jnz     .qnorm

    mov     r12, r13
    imul    r12, [rsp + 168]
    add     r12, [rsp + 160]
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    add     r12, rax                    ; K
    mov     r14, [rbx + CTX_N_KV_HEADS]
.knorm:
    mov     rdi, r12
    mov     rsi, r12
    mov     rdx, [rsp + 56]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r12, r15
    dec     r14
    jnz     .knorm

    ; RoPE
    mov     rdi, r13
    imul    rdi, [rsp + 168]
    add     rdi, [rsp + 160]            ; Q
    mov     rsi, r13
    imul    rsi, [rsp + 224]
    add     rsi, [rsp + 208]
    mov     rdx, r13
    imul    rdx, [rsp + 224]
    add     rdx, [rsp + 216]
    mov     rcx, [rbx + CTX_N_HEADS]
    mov     r8,  [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2

    mov     rdi, r13
    imul    rdi, [rsp + 168]
    add     rdi, [rsp + 160]
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    add     rdi, rax                    ; K
    mov     rsi, r13
    imul    rsi, [rsp + 224]
    add     rsi, [rsp + 208]
    mov     rdx, r13
    imul    rdx, [rsp + 224]
    add     rdx, [rsp + 216]
    mov     rcx, [rbx + CTX_N_KV_HEADS]
    mov     r8,  [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2

    ; KV cache write at pos0+t (same FAST_Q8 head-major layout)
    mov     rax, [rsp + 32]             ; l
    imul    rax, [rbx + CTX_MAX_SEQ]
    imul    rax, [rbx + CTX_KV_DIM]
%if !(KV8 && FAST_Q8)
    shl     rax, 2
%endif
    mov     [rsp + 136], rax            ; layer_kv_base
    ; Compute src K and V in the tile workspace (r13 = t, must be preserved)
    mov     rsi, r13
    imul    rsi, [rsp + 168]
    add     rsi, [rsp + 160]
    mov     r8, [rbx + CTX_Q_DIM]
    shl     r8, 2
    add     rsi, r8                     ; src K
    mov     r8, r13
    imul    r8, [rsp + 168]
    add     r8, [rsp + 160]
    mov     r9, [rbx + CTX_Q_DIM]
    add     r9, [rbx + CTX_KV_DIM]
    shl     r9, 2
    add     r8, r9                      ; src V
%if KV8
    push    r13
    mov     r14, [rbx + CTX_HEAD_DIM]
    mov     r15, [rbx + CTX_MAX_SEQ]
    imul    r15, r14
    mov     rcx, [rsp + 16]             ; pos0 (rsp+8 + 8)
    add     rcx, [rsp]                  ; + t
    imul    rcx, r14
    add     rax, rcx
    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    add     rdi, rax
    mov     r9,  [rbx + CTX_BUF_V_CACHE]
    add     r9,  rax
    ; r8 is still src V, rsi src K
    mov     rax, [rsp + 40]             ; l (rsp+32+8)
    imul    rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, [rbx + CTX_MAX_SEQ]
    add     rax, [rsp + 16]             ; pos0
    add     rax, [rsp]                  ; + t
    shl     rax, 2
    mov     r11, [rbx + CTX_BUF_K_SCALES]
    add     r11, rax
    mov     r10, [rbx + CTX_BUF_V_SCALES]
    add     r10, rax
    mov     r12, [rbx + CTX_N_KV_HEADS]
    mov     r13, [rbx + CTX_MAX_SEQ]
    shl     r13, 2
.kv_head_lp:
    push    rdi
    push    r9
    push    rsi
    push    r8
    push    r11
    push    r10
    mov     rdi, [rsp + 24]             ; src K
    mov     rsi, [rsp + 40]             ; dest K
    mov     rdx, [rsp + 8]              ; scale K
    mov     rcx, r14
    call    quantize_vec_q8
    mov     rdi, [rsp + 16]             ; src V
    mov     rsi, [rsp + 32]             ; dest V
    mov     rdx, [rsp]                  ; scale V
    mov     rcx, r14
    call    quantize_vec_q8
    pop     r10
    pop     r11
    pop     r8
    pop     rsi
    pop     r9
    pop     rdi
    lea     rsi, [rsi + r14*4]
    lea     r8,  [r8  + r14*4]
    add     rdi, r15
    add     r9,  r15
    add     r11, r13
    add     r10, r13
    dec     r12
    jnz     .kv_head_lp
    pop     r13
%else
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2
    mov     r15, [rbx + CTX_MAX_SEQ]
    imul    r15, r14
    mov     rcx, [rsp + 8]
    add     rcx, r13                    ; pos
    imul    rcx, r14
    add     rax, rcx
    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    add     rdi, rax
    mov     rdx, [rbx + CTX_BUF_V_CACHE]
    add     rdx, rax
    ; rsi, r8 already src K/V
    mov     r12, [rbx + CTX_N_KV_HEADS]
.kv_copy:
    xor     r9d, r9d
.kv_b:
    cmp     r9, r14
    jae     .kv_next
    vmovups ymm0, [rsi + r9]
    vmovups ymm1, [r8 + r9]
    vmovups [rdi + r9], ymm0
    vmovups [rdx + r9], ymm1
    add     r9, 32
    jmp     .kv_b
.kv_next:
    add     rsi, r14
    add     r8,  r14
    add     rdi, r15
    add     rdx, r15
    dec     r12
    jnz     .kv_copy
%endif

    ; Attention: temporarily retarget CTX_BUF_Q and CTX_BUF_ATT_OUT
    mov     rax, [rbx + CTX_BUF_Q]
    mov     [rsp + 240], rax
    mov     rax, [rbx + CTX_BUF_ATT_OUT]
    mov     [rsp + 248], rax
    mov     rax, r13
    imul    rax, [rsp + 168]
    add     rax, [rsp + 160]            ; Q[t]
    mov     [rbx + CTX_BUF_Q], rax
    mov     rax, r13
    imul    rax, [rsp + 184]
    add     rax, [rsp + 176]
    mov     [rbx + CTX_BUF_ATT_OUT], rax
    mov     rdi, [rsp + 136]
    mov     rsi, [rsp + 8]
    add     rsi, r13                    ; pos
    mov     edx, [rsp + 132]
    shl     rdx, 32
    mov     eax, [rsp + 128]
    or      rdx, rax
    mov     rcx, [rbx + CTX_N_HEADS]
    call    tp_gqa_attn
    mov     rax, [rsp + 240]
    mov     [rbx + CTX_BUF_Q], rax
    mov     rax, [rsp + 248]
    mov     [rbx + CTX_BUF_ATT_OUT], rax

    inc     r13
    jmp     .tok_attn

.o_proj:
    SET_WQ4 Q4C_O
    mov     edi, [rsp + 16]
    mov     rsi, [rsp + 232]            ; out_stride = x_stride (into xb)
    mov     rdx, [rsp + 184]            ; x_stride = att
    call    matmul_set_tile
    mov     rdi, [rsp + 96]
    mov     rsi, [rsp + 176]
    mov     rdx, [rsp + 152]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_Q_DIM]
    call    tp_matmul_q8_0_tile
    xor     edi, edi
    xor     esi, esi
    xor     edx, edx
    call    matmul_set_tile

    xor     r13, r13
.add1:
    cmp     r13, [rsp + 16]
    jae     .n2
    mov     rdi, r13
    imul    rdi, [rsp + 232]
    add     rdi, [rsp + 144]
    mov     rsi, r13
    imul    rsi, [rsp + 232]
    add     rsi, [rsp + 152]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
    inc     r13
    jmp     .add1

.n2:
    xor     r13, r13
.n2lp:
    cmp     r13, [rsp + 16]
    jae     .gu
    mov     rdi, r13
    imul    rdi, [rsp + 232]
    add     rdi, [rsp + 152]
    mov     rsi, r13
    imul    rsi, [rsp + 232]
    add     rsi, [rsp + 144]
    mov     rdx, [rsp + 64]             ; post_norm
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    inc     r13
    jmp     .n2lp

.gu:
    SET_WQ4 Q4C_GU
    mov     edi, [rsp + 16]
    mov     rsi, [rsp + 200]
    mov     rdx, [rsp + 232]
    call    matmul_set_tile
    mov     rdi, [rsp + 104]
    mov     rsi, [rsp + 152]
    mov     rdx, [rsp + 192]
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    add     rcx, rcx
    mov     r8,  [rbx + CTX_DIM]
    call    tp_matmul_q8_0_tile
    xor     edi, edi
    xor     esi, esi
    xor     edx, edx
    call    matmul_set_tile

    xor     r13, r13
.silu:
    cmp     r13, [rsp + 16]
    jae     .down
    mov     rdi, r13
    imul    rdi, [rsp + 200]
    add     rdi, [rsp + 192]            ; gate[t]
    mov     rsi, rdi
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 2
    add     rsi, rax                    ; up[t]
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    call    silu_mul_avx2
    inc     r13
    jmp     .silu

.down:
    SET_WQ4 Q4C_DOWN
    mov     edi, [rsp + 16]
    mov     rsi, [rsp + 232]
    mov     rdx, [rsp + 200]
    call    matmul_set_tile
    mov     rdi, [rsp + 120]
    mov     rsi, [rsp + 192]
    mov     rdx, [rsp + 152]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_HIDDEN_DIM]
    call    tp_matmul_q8_0_tile
    xor     edi, edi
    xor     esi, esi
    xor     edx, edx
    call    matmul_set_tile

    xor     r13, r13
.add2:
    cmp     r13, [rsp + 16]
    jae     .layer_next
    mov     rdi, r13
    imul    rdi, [rsp + 232]
    add     rdi, [rsp + 144]
    mov     rsi, r13
    imul    rsi, [rsp + 232]
    add     rsi, [rsp + 152]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
    inc     r13
    jmp     .add2

.layer_next:
    inc     qword [rsp + 32]
    jmp     .layer_lp

.layers_done:
    cmp     qword [rsp + 24], 0
    je      .done
    ; Final RMSNorm + LM head on the last token of the tile
    mov     r13, [rsp + 16]
    dec     r13
    mov     rdi, r13
    imul    rdi, [rsp + 232]
    add     rdi, [rsp + 144]
    mov     rsi, rdi
    mov     rdx, [rbx + CTX_FINAL_NORM_PTR]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    mov     edi, [rbx + CTX_Q4_EMBED]
    call    matmul_set_wq4
    mov     rdi, [rbx + CTX_EMB_PTR]
    mov     rsi, r13
    imul    rsi, [rsp + 232]
    add     rsi, [rsp + 144]
    mov     rdx, [rbx + CTX_BUF_LOGITS]
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     r8,  [rbx + CTX_DIM]
    call    tp_matmul_q8_0

.done:
    add     rsp, 264
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%else
transformer_prefill_n:
    ; FAST_Q8=0: run n single forwards (no weight-reuse tile kernels)
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    xor     ebx, ebx
.lp:
    cmp     rbx, r14
    jae     .out
    mov     edi, [r12 + rbx*4]
    mov     rsi, r13
    add     rsi, rbx
    xor     edx, edx
    inc     rbx
    cmp     rbx, r14
    jne     .fwd
    mov     rdx, r15
.fwd:
    call    transformer_forward
    jmp     .lp
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
%endif



section .rodata
align 4
t_one: dd 1.0

section .bss
alignb 64
g_ctx: resb CTX_SIZE
alignb 64
g_ctx_draft: resb CTX_SIZE
g_active_ctx: resq 1
g_fwd_batch_logits: resq 1
g_fwd_batch_stride: resq 1
g_pf_tile_toks: resq 1
g_pf_tile_draft: resq 1
g_pf_fwd_toks: resq 1
g_in_prefill: resd 1
