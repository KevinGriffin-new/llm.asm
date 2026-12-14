; ============================================================================
%ifdef QWEN35
; transformer.asm: Qwen3 / Qwen3.5 Transformer Forward Pass & Model Loader
%else
; transformer.asm — Full Qwen3-0.6B Transformer Forward Pass & Model Loader
%endif
;
%ifdef QWEN35
; Qwen3.5 (hybrid) additions, all selected by the .asmbin v3 header / per-layer descriptor:
;   - layer type 1 = Gated DeltaNet (deltanet_layer), full-attn layers with output gate and partial RoPE
;   - KV cache only for full-attention layers; DeltaNet S + conv state zeroed when pos == 0
;   - optional per-layer debug taps (CTX_TAP_FN)
;
; Qwen3 architecture (all-full-attention path, unchanged math):
%else
; Implements exact Qwen3 architecture:
%endif
;   - Q8_0 tied embeddings + LM head
;   - 28 layers: RMSNorm -> Q/K/V (shared Q8_0 activation quant) -> per-head
;     QK-Norm -> split-half NeoX RoPE -> KV-cache -> GQA Attention (16Q/8KV)
;     -> O-proj + residual -> RMSNorm -> SwiGLU MLP + residual
;   - Final RMSNorm -> tied LM head logits
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "isa.inc"
%ifndef SSE2
%define SSE2 0
%endif
%if SSE2
%include "sse2_compat.inc"
%endif

%ifndef FAST_Q8
%define FAST_Q8 1
%endif
%ifndef AVX1
%define AVX1 0
%endif

; Batched prefill needs the Q8_0 INT8 kernels of matmul.asm (FAST_Q8=1, not SSE2=1)
; and Qwen3 layers (QWEN35: descriptor-table layers, recurrent DeltaNet: per token)
%ifdef QWEN35
%define PREFILL_BATCHED 0
%elif FAST_Q8 && SSE2 == 0
%define PREFILL_BATCHED 1
%else
%define PREFILL_BATCHED 0
%endif

; Qwen3 Q4_0 / Q4_K weights (.asmbin v4) need FAST_Q8=1; SSE2=1 runs Q4_0 through
; matmul_sse2.asm. The qwen35 descriptor slots stay AVX1 / AVX2 only.
%ifdef QWEN35
%define Q4_CPU (FAST_Q8 && !SSE2)
%else
%define Q4_CPU FAST_Q8
%endif
; Run-time Q8_0 -> Q4_K LM-head rebuild (lmhead_select): matmul.asm requant_q4k.inc
%ifndef QWEN35
%define LMH_REQUANT (FAST_Q8 && !SSE2 && !AVX1)
%if LMH_REQUANT
extern g_rq_impT
%endif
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
%ifdef QWEN35
extern sigmoid_mul_avx2
extern scale_f32_avx2
extern conv4_step_avx2
extern deltanet_head_avx2
extern exp_f64
extern log_f64
%endif

extern matmul_set_fp16
extern dequant_row_q8_0
%ifdef Q1_CPU
extern dequant_row_q1_0
%endif
%if Q4_CPU
extern matmul_set_wq4
%ifndef QWEN35
extern dequant_row_q4_0
%endif
%endif
extern dot_f32_avx2
extern saxpy_f32_avx2

extern tp_matmul_q8_0
%ifdef QWEN35
%ifdef BARE_METAL
extern tp_deltanet
%endif
%endif
%if PREFILL_BATCHED
extern quantize_x_q8_0_to
extern q8b_xq
extern q8b_xs
extern q8b_xc
extern q8b_n
extern q8b_out_stride
%endif
%if FAST_Q8
extern tp_gqa_attn
%endif

section .text

global g_ctx
global g_model_err
global model_init
global model_free
global transformer_forward
%ifdef QWEN35
global deltanet_heads_range
%endif
%if PREFILL_BATCHED
global transformer_forward_batch
%endif
global transformer_prefill
global g_prefill_batch
global kv_reserve
global kv_trim
global g_kv_pool_blocks
global g_kv_free_blocks
%if FAST_Q8
global gqa_attn_range
%endif

; rdi = token ID, destination in rsi or supplied as an operand.
%macro EMBED_TOKEN 0-1
    mov     rax, [rbx + CTX_DIM]
    mov     rdx, rax
%ifdef Q1_CPU
    mov     ecx, [rbx + CTX_Q1_TYPE]
    test    ecx, ecx
    jnz     %%emb_q1_stride
%endif
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    shr     rdx, cl
%ifndef QWEN35
    mov     ecx, [rbx + CTX_Q4_EMBED]
    mov     r8, rax
    shr     r8, cl
    add     rdx, r8
%else
    add     rdx, rax
%endif
%ifdef Q1_CPU
    jmp     %%emb_ptr
%%emb_q1_stride:
    Q1_ROW_BYTES rdx
%%emb_ptr:
%endif
    imul    rdi, rdx
    add     rdi, [rbx + CTX_EMB_PTR]
%if %0
    mov     rsi, %1
%endif
    mov     rdx, rax                    ; dim
%ifdef Q1_CPU
    cmp     ecx, WTYPE_Q1_0
    jne     %%emb_split
    call    dequant_row_q1_0
    jmp     %%emb_done
%%emb_split:
%endif
%ifndef QWEN35
%if Q4_CPU
    test    ecx, ecx
    jz      %%emb_q8
    call    dequant_row_q4_0
    jmp     %%emb_done
%%emb_q8:
%endif
%endif
    call    dequant_row_q8_0
%%emb_done:
%endmacro

; Select the weight type of the next layer matmul before waking workers.
%macro SET_WTYPE 1
%ifndef QWEN35
%if Q4_CPU
    xor     edi, edi                    ; 0 = Q8_0
    test    dword [rbx + CTX_Q4_LAYERS], %1
    jz      %%set
    mov     edi, [rbx + CTX_Q4_TYPE]    ; 1 = Q4_0, 2 = Q4_K
%%set:
%ifdef Q1_CPU
    or      edi, [rbx + CTX_Q1_TYPE]    ; mutually exclusive with Q4
%endif
    call    matmul_set_wq4
%endif
%endif
%endmacro

; %1 = dst (not rcx/rdx) = row_stride(K = %2) for projection group %3 (Q4C_*)
; Clobbers rcx, rdx. Needs rbx = g_ctx.
%macro ROW_STRIDE 3
    mov     %1, %2
%ifdef Q1_CPU
    cmp     dword [rbx + CTX_Q1_TYPE], 0
    je      %%split
    Q1_ROW_BYTES %1
    jmp     %%done
%%split:
%endif
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     rdx, %1
    shr     rdx, cl
    xor     ecx, ecx
    test    dword [rbx + CTX_Q4_LAYERS], %3
    setnz   cl
    shr     %1, cl
    add     %1, rdx
%%done:
%endmacro

; Helper macro: align reg up to 64 bytes
%macro ALIGN64 1
    add     %1, 63
    and     %1, -64
%endmacro

%ifdef QWEN35
; Debug tap: if CTX_TAP_FN != 0 call it as tap(layer=%1 (-1 embed, -2 final norm), pos, buf_x, dim, token)
%macro TAP_CALL 1
    cmp     qword [rbx + CTX_TAP_FN], 0
    je      %%skip
    mov     rdi, %1
    mov     rsi, [rsp + 0]
    mov     rdx, [rbx + CTX_BUF_X]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rsp + 128]
    call    [rbx + CTX_TAP_FN]
%%skip:
%endmacro

; Select the weight type of descriptor slot %2 (2..5) for the next matmul.
; %1 = the layer's DESC_QTYPES (all Q8_0 unless HDR_FLAG2_EXT_QUANT). Clobbers rdi.
%macro SET_WQ4_SLOT 2
%if FAST_Q8 && !SSE2
    mov     edi, %1
    shr     edi, 2*%2
    and     edi, 3
    call    matmul_set_wq4
%endif
%endmacro

; ctx[%2] = header[%1] if non-zero else the legacy Qwen3 constant %3
%macro LOAD_TOK 3
    mov     eax, [r15 + %1]
    test    eax, eax
    jnz     %%ok
    mov     eax, %3
%%ok:
    mov     [rbx + %2], rax
%endmacro

%endif
%ifndef QWEN35
; LAYER_PTRS: rax = layer index l -> the 11 tensor pointers of layer l at
; [rsp + 24 .. rsp + 104] (layout of export_weights.py). rbx = &g_ctx.
; Clobbers rax, rcx, rdx, r12, r13. Shared by the 1-token and batched forward.
%macro LAYER_PTRS 0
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
%endmacro
%endif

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

    lea     rbx, [rel g_ctx]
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

    ; The whole fixed header must be there before any field is read
%ifdef QWEN35
    lea     rax, [rel me_short3]
    cmp     r14, ASMBIN_V3_HEADER_BYTES
%else
    lea     rax, [rel me_short]
    cmp     r14, ASMBIN_HEADER_BYTES
%endif
    jb      .err_shape

%ifdef QWEN35
    ; Verify header magic and version (v3 only; fp16 vs fp32 scales from HDR_FLAGS)
%else
    ; Verify header magic and version:
    ;   v1 = Q8_0 + fp32 scales, v2 = Q8_0 + fp16 scales,
    ;   v4 = v2 + Q4_0 / Q4_K tensors (FAST_Q8=1, also SSE2=1; Q4_K needs AVX2).
    ;   v4 can also hold packed Q1_0 (Phase 1 AVX2 FAST_Q8=1).
    ;   v3 is reserved for Qwen3.5 hybrid and is rejected here.
%endif
    cmp     dword [r15 + HDR_MAGIC], ASMBIN_MAGIC
    jne     .err_bad_hdr
%ifdef QWEN35
    cmp     dword [r15 + HDR_VERSION], ASMBIN_VERSION_V3
    jne     .err_bad_hdr
%else
    xor     r8d, r8d                    ; q4_layers = 0
    xor     r9d, r9d                    ; q4_embed  = 0
    mov     dword [rbx + CTX_Q4_TYPE], 0
    mov     eax, [r15 + HDR_VERSION]
    cmp     eax, ASMBIN_VERSION
    je      .ver_ok
    cmp     eax, ASMBIN_VERSION_V2
    je      .ver_ok
    cmp     eax, ASMBIN_VERSION_V4
    jne     .err_bad_hdr
    mov     edx, [r15 + HDR_FLAGS]
    test    edx, HDR_FLAG_Q1
    jnz     .ver_ok                    ; model_check validates Q1 flags, build and geometry
%if Q4_CPU
    test    edx, HDR_FLAG_FP16_SCALES
    jz      .err_bad_hdr                ; Q4 always uses fp16 block scales
    test    edx, HDR_FLAG_Q4_EMBED
    setnz   r9b
    mov     r11d, 1                     ; Q4 layer type: 1 = Q4_0
%if AVX1 || SSE2
    test    edx, HDR_FLAG_Q4K_HEAD
    lea     rax, [rel me_q4k_isa]
    jnz     .err_shape
%endif
    test    edx, HDR_FLAG_Q4K
%if AVX1 || SSE2
    lea     rax, [rel me_q4k_isa]
    jnz     .err_shape
%else
    jz      .q4_type
    mov     r11d, 2                     ;                2 = Q4_K
.q4_type:
%endif
    mov     [rbx + CTX_Q4_TYPE], r11d
    test    edx, HDR_FLAG_Q4_LAYERS
    jz      .ver_ok
    mov     ecx, [r15 + HDR_Q4_MASK]    ; per-projection Q4 mask (q,k,v,o,gate,up,down)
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
    lea     rax, [rel me_q4_fast]
    jmp     .err_shape
%endif
.ver_ok:
    mov     [rbx + CTX_Q4_LAYERS], r8d
    ; CTX_Q4_EMBED only applies when the head is tied (untied head is Q8_0)
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_TIED_EMB
    jnz     .q4e_store
    xor     r9d, r9d
.q4e_store:
    mov     [rbx + CTX_Q4_EMBED], r9d
%endif
    ; Shape / layout checks
    mov     rdi, r15
    mov     rsi, r14
    call    model_check
    test    rax, rax
    jnz     .err_shape
%ifdef Q1_CPU
    xor     edx, edx
    mov     ecx, WTYPE_Q1_0
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_Q1
    cmovnz  edx, ecx
    mov     [rbx + CTX_Q1_TYPE], edx
%endif
%ifndef QWEN35
    mov     eax, [r15 + HDR_VERSION]
%endif
    xor     ecx, ecx
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_FP16_SCALES
    setnz   cl
%ifndef QWEN35
    cmp     eax, ASMBIN_VERSION_V2
    jb      .store_scale_mode
    mov     ecx, 1
.store_scale_mode:
%endif
    mov     [rbx + CTX_FP16_SCALES], ecx
    mov     edx, 3
    add     edx, ecx                    ; 3 for fp32 (K>>3), 4 for fp16 (K>>4)
    mov     [rbx + CTX_SCALE_SHIFT], edx
    mov     edi, ecx
    call    matmul_set_fp16
%ifndef QWEN35
%if Q4_CPU
    xor     edi, edi
    call    matmul_set_wq4              ; until transformer_forward selects per tensor
%endif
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
    jz      .use_hdr_seq
    cmp     r12, rax
    ja      .use_hdr_seq
    mov     rax, r12
.use_hdr_seq:
    mov     [rbx + CTX_MAX_SEQ], rax

%ifndef QWEN35
    mov     rax, [r15 + HDR_LAYER_STRIDE]
    mov     [rbx + CTX_LAYER_STRIDE], rax
%endif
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
%ifdef QWEN35

    ; Qwen3.5 header extras (0 in Qwen3 files -> legacy defaults)
    mov     eax, [r15 + HDR_ROT_DIM]
    test    eax, eax
    jnz     .rot_ok
    mov     eax, [r15 + HDR_HEAD_DIM]
.rot_ok:
    mov     [rbx + CTX_ROT_DIM], rax
    mov     eax, [r15 + HDR_FLAGS2]
    mov     [rbx + CTX_FLAGS2], rax
    xor     eax, eax
    test    dword [r15 + HDR_FLAGS2], HDR_FLAG2_ATTN_OUT_GATE
    jz      .no_gate_dim
    mov     rax, [rbx + CTX_Q_DIM]
.no_gate_dim:
    mov     [rbx + CTX_GATE_DIM], rax
    mov     eax, [r15 + HDR_N_LIN_V_HEADS]
    mov     [rbx + CTX_LIN_HEADS], rax
    mov     ecx, [r15 + HDR_LIN_V_DIM]
    mov     [rbx + CTX_LIN_DIM], rcx
    imul    rax, rcx
    mov     [rbx + CTX_VAL_DIM], rax            ; Hv * Dv
    mov     edx, [r15 + HDR_N_LIN_K_HEADS]
    imul    edx, [r15 + HDR_LIN_K_DIM]          ; Hk * Dk
    mov     [rbx + CTX_KEY_DIM], rdx
    lea     rdx, [rax + rdx*2]
    mov     [rbx + CTX_CONV_DIM], rdx           ; 2*Hk*Dk + Hv*Dv
    mov     eax, [r15 + HDR_ARGMAX_LIMIT]
    test    eax, eax
    jnz     .samp_ok
    mov     eax, [r15 + HDR_VOCAB_SIZE]
.samp_ok:
    mov     [rbx + CTX_SAMPLE_N], rax
    xor     eax, eax
    cmp     dword [r15 + HDR_TOK_IM_START], 0
    setnz   al
    mov     [rbx + CTX_TPL_THINK_NL], rax
    LOAD_TOK HDR_TOK_IM_START,    CTX_TOK_IM_START,    TOK_IM_START
    LOAD_TOK HDR_TOK_IM_END,      CTX_TOK_IM_END,      TOK_IM_END
    LOAD_TOK HDR_TOK_THINK_START, CTX_TOK_THINK_START, TOK_THINK_START
    LOAD_TOK HDR_TOK_THINK_END,   CTX_TOK_THINK_END,   TOK_THINK_END
    LOAD_TOK HDR_TOK_USER,        CTX_TOK_USER,        TOK_USER
    LOAD_TOK HDR_TOK_ASSISTANT,   CTX_TOK_ASSISTANT,   TOK_ASSISTANT
    LOAD_TOK HDR_TOK_NL,          CTX_TOK_NL,          TOK_NL
    LOAD_TOK HDR_TOK_NL2,         CTX_TOK_NL2,         TOK_NL2
%endif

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
%ifdef QWEN35
    mov     rax, [r15 + HDR_OFF_LAYER_TABLE]
%else
    mov     rax, [r15 + HDR_OFF_LAYERS]
%endif
    add     rax, r15
%ifdef QWEN35
    mov     [rbx + CTX_LAYER_TABLE], rax
%else
    mov     [rbx + CTX_LAYERS_PTR], rax
%endif
    mov     rax, [r15 + HDR_OFF_FINAL_NORM]
    add     rax, r15
    mov     [rbx + CTX_FINAL_NORM_PTR], rax

    ; LM head: embed_tokens when tied, else the untied lm_head at header
    ; off_lm_head (alignment and bounds already checked by model_check).
    mov     rax, [rbx + CTX_EMB_PTR]
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_TIED_EMB
    jnz     .lmh_set
    mov     rax, [r15 + HDR_OFF_LM_HEAD]
    add     rax, r15                    ; absolute 64-bit pointer
.lmh_set:
    mov     [rbx + CTX_LMHEAD_PTR], rax
%ifndef QWEN35
    ; LM head selection: Q8_0 (the default), Q4_0 when the tied embedding is
    ; Q4_0, Q4_K when the file carries a separate Q4_K head (HDR_FLAG_Q4K_HEAD).
    ; CTX_HEAD_Q8_PTR keeps the Q8_0 head for lmhead_select ("/head q8").
    mov     [rbx + CTX_HEAD_Q8_PTR], rax
    mov     qword [rbx + CTX_HEAD_Q4K_PTR], 0
    mov     dword [rbx + CTX_HEAD_WTYPE], 0
    cmp     dword [rbx + CTX_Q4_EMBED], 0
    je      .hd_q8
    mov     dword [rbx + CTX_HEAD_WTYPE], 1
    mov     qword [rbx + CTX_HEAD_Q8_PTR], 0
.hd_q8:
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_Q1
    jz      .hd_q1
    mov     qword [rbx + CTX_HEAD_Q8_PTR], 0
.hd_q1:
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_Q4K_HEAD
    jz      .hd_done
    mov     rax, [r15 + HDR_OFF_LM_HEAD]
    add     rax, r15
    mov     [rbx + CTX_LMHEAD_PTR], rax
    mov     [rbx + CTX_HEAD_Q4K_PTR], rax
    mov     dword [rbx + CTX_HEAD_WTYPE], 2
    mov     rax, [rbx + CTX_EMB_PTR]    ; tied: the Q8_0 embedding is still a Q8_0 head
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_TIED_EMB
    jnz     .hd_q8set
    xor     eax, eax                    ; untied: the file has no Q8_0 head
.hd_q8set:
    mov     [rbx + CTX_HEAD_Q8_PTR], rax
.hd_done:
%endif

%ifdef QWEN35
    ; Count full-attention / DeltaNet layers (model_check accepted every type and the DeltaNet shape)
    mov     rcx, [rbx + CTX_N_LAYERS]
    mov     rdx, [rbx + CTX_LAYER_TABLE]
    xor     r12d, r12d                  ; n_full
    xor     r13d, r13d                  ; n_lin
.type_chk_lp:
    test    rcx, rcx
    jz      .type_chk_done
    mov     eax, [rdx + DESC_TYPE]
    cmp     eax, LAYER_TYPE_FULL_ATTN
    jne     .t_not_full
    inc     r12
    jmp     .t_next
.t_not_full:
    inc     r13
.t_next:
    add     rdx, DESC_STRIDE
    dec     rcx
    jmp     .type_chk_lp
.type_chk_done:
    mov     [rbx + CTX_N_FULL], r12
    mov     [rbx + CTX_N_LIN], r13

%endif
    ; Compute single anonymous mmap arena size for all activation buffers + KV cache
    ; No sum or product below can wrap: model_check bounds dim, hidden_dim, q_dim
    ; and kv_dim by MODEL_MAX_K (2^14, or 2^15 with QWEN35) and n_layers by 255, and vocab_size and
    ; max_seq are 32-bit, so the largest term (one KV cache) is below 2^56 bytes.
    ; An arena the machine cannot provide fails in sys_mmap_anon (-4).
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

%ifdef QWEN35
    ; One projection region, contiguous so each layer's projections run as ONE fused matmul:
    ;   full attn: [q | k | v | gate]    DeltaNet: [qkv | z]   (sized for the larger)
%else
    ; Place buf_q, buf_k, buf_v CONTIGUOUSLY so Q+K+V execute in ONE fused matmul!
%endif
    mov     rax, [rbx + CTX_Q_DIM]
%ifdef QWEN35
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_GATE_DIM]
    mov     rcx, [rbx + CTX_CONV_DIM]
    add     rcx, [rbx + CTX_VAL_DIM]
    cmp     rax, rcx
    jae     .proj_sz
    mov     rax, rcx
.proj_sz:
    shl     rax, 2
%else
    shl     rax, 2                      ; q_dim * 4
%endif
    ALLOC_BUF CTX_BUF_Q, rax
%ifdef QWEN35
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    add     rax, [rbx + CTX_BUF_Q]
    mov     [rbx + CTX_BUF_K], rax      ; (still an arena-relative offset here)
%endif
    mov     rax, [rbx + CTX_KV_DIM]
%ifdef QWEN35
    shl     rax, 2
    add     rax, [rbx + CTX_BUF_K]
    mov     [rbx + CTX_BUF_V], rax
%else
    shl     rax, 2                      ; kv_dim * 4
    ALLOC_BUF CTX_BUF_K, rax
    ALLOC_BUF CTX_BUF_V, rax
%endif

    mov     rax, [rbx + CTX_Q_DIM]
%ifdef QWEN35
    cmp     rax, [rbx + CTX_VAL_DIM]
    jae     .att_out_sz
    mov     rax, [rbx + CTX_VAL_DIM]
.att_out_sz:
    shl     rax, 2                      ; max(q_dim, Hv*Dv) * 4
%else
    shl     rax, 2                      ; q_dim * 4
%endif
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

    ; Paged KV-cache geometry. Only the block table lives in this arena; the
    ; blocks themselves come from the global pool on demand (kv_reserve).
    ; Linux lays the whole context out as one mapping instead (see
    ; kv_reserve): there the stride between kv heads is a full context of
    ; positions, so a head's positions stay contiguous across blocks.
    mov     rax, [rbx + CTX_MAX_SEQ]
    add     rax, KV_BLOCK_MASK
    shr     rax, KV_BLOCK_SHIFT
    mov     [rbx + CTX_KV_MAX_BLOCKS], rax
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, KV_BLOCK_SHIFT + 2     ; head_dim * 4 * KV_BLOCK_TOKENS
%ifndef BARE_METAL
    imul    rax, [rbx + CTX_KV_MAX_BLOCKS]
%endif
    mov     [rbx + CTX_KV_HEAD_BYTES], rax
    imul    rax, [rbx + CTX_N_KV_HEADS]
    mov     [rbx + CTX_KV_LAYER_BYTES], rax
%ifdef QWEN35
    imul    rax, [rbx + CTX_N_FULL]     ; only full-attention layers have a KV-cache
%else
    imul    rax, [rbx + CTX_N_LAYERS]
%endif
    mov     [rbx + CTX_KV_V_OFF], rax
    shl     rax, 1
%ifndef BARE_METAL
    xor     edx, edx
    div     qword [rbx + CTX_KV_MAX_BLOCKS] ; bytes one block of positions holds
%endif
    mov     [rbx + CTX_KV_BLOCK_BYTES], rax
    mov     rax, [rbx + CTX_KV_MAX_BLOCKS]
    mov     qword [rbx + CTX_KV_NBLK], 0
    shl     rax, 3                      ; max_blocks * 8
    ALLOC_BUF CTX_KV_TABLE, rax

%ifdef QWEN35
    ; DeltaNet recurrent state S [n_lin][Hv][128][128] f32 + conv state [n_lin][3][conv_dim] f32,
    ; adjacent so ONE memset at pos == 0 clears both
    mov     rax, [rbx + CTX_LIN_HEADS]
    shl     rax, 16                     ; Hv * 128*128*4
    imul    rax, [rbx + CTX_N_LIN]
    ALLOC_BUF CTX_BUF_DN_STATE, rax
    mov     rax, [rbx + CTX_CONV_DIM]
    imul    rax, [rbx + CTX_N_LIN]
    imul    rax, 12                     ; 3 rows * 4 B
    ALLOC_BUF CTX_BUF_DN_CONV, rax
%endif
    ALIGN64 rbp
%ifdef QWEN35
    mov     rax, rbp
    sub     rax, [rbx + CTX_BUF_DN_STATE]
    mov     [rbx + CTX_DN_ZERO_BYTES], rax
    mov     eax, 1024
    ALLOC_BUF CTX_BUF_MISC, rax
    mov     rax, [rbx + CTX_CONV_DIM]
    shl     rax, 2
    ALLOC_BUF CTX_BUF_ONES, rax

    ALIGN64 rbp
%endif
    mov     [rbx + CTX_ARENA_SIZE], rbp

    ; Allocate arena via anonymous mmap
    mov     rdi, rbp
    call    sys_mmap_anon
    test    rax, rax
    js      .err_arena
    mov     [rbx + CTX_ARENA_BASE], rax

    ; Relocate arena offsets -> absolute pointers: CTX_BUF_X .. CTX_KV_TABLE
    ; (16 fields), then CTX_BUF_PROMPT .. CTX_BUF_PROBS (3 fields). CTX_KV_NBLK
    ; sits between them and is a count, not a pointer.
    lea     rcx, [rbx + CTX_BUF_X]
    mov     edx, (CTX_KV_TABLE - CTX_BUF_X) / 8 + 1
.reloc_lp:
    add     [rcx], rax
    add     rcx, 8
    dec     edx
    jnz     .reloc_lp
    lea     rcx, [rbx + CTX_BUF_PROMPT]
    mov     edx, (CTX_BUF_PROBS - CTX_BUF_PROMPT) / 8 + 1
.reloc_lp2:
    add     [rcx], rax
    add     rcx, 8
    dec     edx
    jnz     .reloc_lp2
%ifdef QWEN35
    lea     rcx, [rbx + CTX_BUF_DN_STATE]
    mov     edx, CTX_N_RELOC2
.reloc2_lp:
    add     [rcx], rax
    add     rcx, 8
    dec     edx
    jnz     .reloc2_lp
%endif

%ifdef QWEN35
    ; ones[conv_dim] = 1.0f (silu(x) == silu_mul(x, ones))
    cld
    mov     rdi, [rbx + CTX_BUF_ONES]
    mov     rcx, [rbx + CTX_CONV_DIM]
    mov     eax, 0x3F800000
    rep stosd

    ; Precompute exact FP64 RoPE inverse frequencies (over the rotary dims only)
%else
    ; Precompute exact FP64 RoPE inverse frequencies
%endif
    mov     rdi, [rbx + CTX_BUF_INV_FREQ]
%ifdef QWEN35
    mov     rsi, [rbx + CTX_ROT_DIM]
%else
    mov     rsi, [rbx + CTX_HEAD_DIM]
%endif
    vmovss  xmm0, [rbx + CTX_ROPE_THETA]
    call    init_rope_freqs

%if PREFILL_BATCHED
    ; Batched-prefill activation buffers (PREFILL_BATCH_MAX tokens), separate
    ; allocation; on failure CTX_BB_X stays 0 and prefill runs per token.
    mov     qword [rbx + CTX_BB_X], 0
%ifdef Q1_CPU
    cmp     dword [rbx + CTX_Q1_TYPE], 0  ; no batched Q1_0 kernel
    jne     .bb_skip
%endif
    mov     rdi, [rbx + CTX_DIM]
    shl     rdi, 3                      ; 2 x dim x 4 (X, XB)
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    add     rdi, rax                    ; + (q + 2kv) x 4
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    add     rdi, rax                    ; + q x 4
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 3
    add     rdi, rax                    ; + 2 x hidden x 4
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    add     rdi, rax                    ; + 2 x (head_dim / 2) x 4
    imul    rdi, rdi, PREFILL_BATCH_MAX
    call    sys_mmap_anon
    test    rax, rax
    js      .bb_skip
    mov     [rbx + CTX_BB_X], rax
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    imul    rcx, rcx, PREFILL_BATCH_MAX
    add     rax, rcx
    mov     [rbx + CTX_BB_XB], rax
    add     rax, rcx
    mov     [rbx + CTX_BB_QKV], rax
    mov     rcx, [rbx + CTX_Q_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
    shl     rcx, 2
    imul    rcx, rcx, PREFILL_BATCH_MAX
    add     rax, rcx
    mov     [rbx + CTX_BB_ATT], rax
    mov     rcx, [rbx + CTX_Q_DIM]
    shl     rcx, 2
    imul    rcx, rcx, PREFILL_BATCH_MAX
    add     rax, rcx
    mov     [rbx + CTX_BB_GU], rax
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    shl     rcx, 3
    imul    rcx, rcx, PREFILL_BATCH_MAX
    add     rax, rcx
    mov     [rbx + CTX_BB_COS], rax
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 1                      ; (head_dim / 2) x 4
    imul    rcx, rcx, PREFILL_BATCH_MAX
    add     rax, rcx
    mov     [rbx + CTX_BB_SIN], rax
.bb_skip:
%endif

%ifndef BARE_METAL
    ; Linux keeps the old behaviour: map the whole context up front (the
    ; kernel faults pages in lazily). Bare metal reserves blocks on demand.
    mov     rdi, [rbx + CTX_MAX_SEQ]
    call    kv_reserve
    test    rax, rax
    js      .err_arena
%endif

    xor     eax, eax                    ; success!
    jmp     .ret

.err_arena:
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     rax, -4
    jmp     .ret
.err_shape:
    mov     [rel g_model_err], rax
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     rax, -5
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
; const char *model_check(const void *base, uint64 size)
; rdi = mapped .asmbin (magic and version already checked), rsi = file size.
%ifdef QWEN35
; v3: instead of the uniform layer stride, the per-layer descriptor table and
; every tensor extent it references are checked, plus the v3 header fields the
; kernel uses (flags, flags2, rotary dims, token ids, DeltaNet shape).
%endif
; Returns 0 if the engine supports the header's shape and every tensor and
; tokenizer table lies inside the file, else a NUL-terminated "error: ...\n"
; line (model_init then returns -5 and main prints it). All arithmetic is
; 64-bit. Offsets and lengths read from the file are never added before they
; are checked: a length is compared with what is left after its offset.
; ----------------------------------------------------------------------------
model_check:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r14, rsi                    ; file size

    lea     rax, [rel me_trunc]
    cmp     [rdi + HDR_FILE_SIZE], r14
    ja      .mc_ret
    mov     edx, [rdi + HDR_FLAGS]
    ; Output projection. Tied: the embedding matrix is the LM head and
    ; off_lm_head must be 0. Untied: off_lm_head locates a [vocab, dim]
    ; lm_head with the embedding's row layout, 64-byte aligned and past the
    ; header; its extent is checked with the other tensors below.
    mov     rcx, [rdi + HDR_OFF_LM_HEAD]
    test    edx, HDR_FLAG_TIED_EMB
    jz      .mc_untied
%ifndef QWEN35
    test    edx, HDR_FLAG_Q4K_HEAD      ; tied embedding + separate Q4_K head
    jnz     .mc_untied
%endif
    lea     rax, [rel me_tiedhead]
    test    rcx, rcx
    jnz     .mc_ret
    jmp     .mc_head
.mc_untied:
    lea     rax, [rel me_nohead]
    test    rcx, rcx
    jz      .mc_ret
    lea     rax, [rel me_lmhead]
    test    ecx, 63
    jnz     .mc_ret
    cmp     rcx, ASMBIN_HEADER_BYTES
    jb      .mc_ret
.mc_head:
    lea     rax, [rel me_qknorm]
    test    edx, HDR_FLAG_QK_NORM
    jz      .mc_ret
    lea     rax, [rel me_ht]
    cmp     dword [rdi + HDR_HT_MASK], MODEL_HT_MASK
    jne     .mc_ret
    ; dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim, vocab, max_seq
    lea     rax, [rel me_zero]
    xor     ecx, ecx
.mc_zero:
    cmp     dword [rdi + HDR_DIM + rcx*4], 0
    je      .mc_ret
    inc     ecx
    cmp     ecx, 8
    jb      .mc_zero

    mov     r9d, [rdi + HDR_DIM]
    mov     r10d, [rdi + HDR_HIDDEN_DIM]
    mov     r11d, [rdi + HDR_HEAD_DIM]
    mov     r12d, [rdi + HDR_N_LAYERS]
    lea     rax, [rel me_layers]
    cmp     r12, MODEL_MAX_LAYERS
    ja      .mc_ret
    lea     rax, [rel me_mul32]
    test    r9d, 31
    jnz     .mc_ret
    test    r10d, 31
    jnz     .mc_ret
    lea     rax, [rel me_hd]
    test    r11d, 31
    jnz     .mc_ret
    mov     eax, [rdi + HDR_N_HEADS]
    xor     edx, edx
    div     dword [rdi + HDR_N_KV_HEADS]
    lea     rax, [rel me_gqa]
    test    edx, edx
    jnz     .mc_ret
    mov     ebx, [rdi + HDR_N_HEADS]
    imul    rbx, r11                    ; q_dim (64-bit)
    mov     r13d, [rdi + HDR_N_KV_HEADS]
    imul    r13, r11                    ; kv_dim
    lea     rax, [rel me_maxk]
    cmp     r9, MODEL_MAX_K
    ja      .mc_ret
    cmp     r10, MODEL_MAX_K
    ja      .mc_ret
    cmp     rbx, MODEL_MAX_K
    ja      .mc_ret
    lea     rax, [rel me_vocab]
    mov     edx, [rdi + HDR_VOCAB_SIZE]
    cmp     edx, TOK_THINK_END
    jbe     .mc_ret
    cmp     [rdi + HDR_EOS_1], edx
    jae     .mc_ret
    cmp     [rdi + HDR_EOS_2], edx
    jae     .mc_ret

%ifndef QWEN35
    ; v1/v2 cannot carry Q4 flags (those would lie about row sizes). v4 must
    ; have at least one Q4 flag, fp16 scales, a valid per-projection mask at
    ; offset 120, and Q4 K multiples (64 for Q4_0, 256 for Q4_K; embed Q4 is
    ; always Q4_0). r15d holds the 7-bit mask for the layer-stride walk (0 = all Q8).
    xor     r15d, r15d
    mov     edx, [rdi + HDR_FLAGS]
    test    edx, HDR_FLAG_Q1
    jnz     .mc_q1
    cmp     dword [rdi + HDR_VERSION], ASMBIN_VERSION_V4
    je      .mc_v4
    lea     rax, [rel me_q4flag]
    test    edx, HDR_FLAG_Q4_LAYERS | HDR_FLAG_Q4_EMBED | HDR_FLAG_Q4K | HDR_FLAG_Q4K_HEAD
    jnz     .mc_ret
    jmp     .mc_scale
.mc_v4:
    lea     rax, [rel me_q4]
    test    edx, HDR_FLAG_FP16_SCALES
    jz      .mc_ret
    test    edx, HDR_FLAG_Q4_LAYERS | HDR_FLAG_Q4_EMBED | HDR_FLAG_Q4K_HEAD
    jz      .mc_ret
    test    edx, HDR_FLAG_Q4K
    jz      .mc_v4mask
    test    edx, HDR_FLAG_Q4_LAYERS
    jz      .mc_ret                     ; Q4_K with no Q4 layers
.mc_v4mask:
    test    edx, HDR_FLAG_Q4_LAYERS
    jz      .mc_v4k
    mov     r15d, [rdi + HDR_Q4_MASK]
    and     r15d, 0x7F
    jnz     .mc_v4grp
    mov     r15d, 0x7F
.mc_v4grp:
    mov     ecx, r15d
    and     ecx, 0x07
    jz      .mc_v4o
    cmp     ecx, 0x07
    jne     .mc_ret
.mc_v4o:
    mov     ecx, r15d
    and     ecx, 0x30
    jz      .mc_v4k
    cmp     ecx, 0x30
    jne     .mc_ret
.mc_v4k:
    ; Q4 inner dimensions must match the block size (power-of-two, so AND)
    mov     esi, 63                     ; K % 64 == 0
    test    edx, HDR_FLAG_Q4K
    jz      .mc_v4kchk
    mov     esi, 255                    ; K % 256 == 0
.mc_v4kchk:
    test    r15d, 0x37                  ; q,k,v,gate,up share K=dim
    jz      .mc_v4ko
    test    r9d, esi
    jnz     .mc_ret
.mc_v4ko:
    test    r15d, 0x08                  ; o_proj K = q_dim
    jz      .mc_v4kd
    test    ebx, esi
    jnz     .mc_ret
.mc_v4kd:
    test    r15d, 0x40                  ; down_proj K = hidden_dim
    jz      .mc_v4ke
    test    r10d, esi
    jnz     .mc_ret
.mc_v4ke:
    test    edx, HDR_FLAG_Q4K_HEAD      ; Q4_K head: K = dim % 256, Q8_0 embedding
    jz      .mc_v4kq
    lea     rax, [rel me_q4khead]
    test    edx, HDR_FLAG_Q4_EMBED
    jnz     .mc_ret
    test    r9d, 255
    jnz     .mc_ret
    lea     rax, [rel me_q4]
.mc_v4kq:
    test    edx, HDR_FLAG_Q4_EMBED      ; embedding Q4 is always Q4_0 (K % 64)
    jz      .mc_scale
    test    r9d, 63
    jnz     .mc_ret
    ; CTX_Q4_EMBED only applies when the head is tied; an untied head is Q8_0
    test    edx, HDR_FLAG_TIED_EMB
    jnz     .mc_scale
    lea     rax, [rel me_q4embed]
    jmp     .mc_ret

.mc_q1:
    lea     rax, [rel me_q1flags]
    cmp     dword [rdi + HDR_VERSION], ASMBIN_VERSION_V4
    jne     .mc_ret
%ifdef Q1_CPU
    mov     esi, edx
    and     esi, ~HDR_FLAG_TIED_EMB
    cmp     esi, HDR_FLAG_QK_NORM | HDR_FLAG_FP16_SCALES | HDR_FLAG_Q1
    jne     .mc_ret
    cmp     dword [rdi + HDR_Q4_MASK], 0
    jne     .mc_ret
    lea     rax, [rel me_q1k]
    mov     esi, r9d                   ; K is dim, q_dim (o_proj), or hidden_dim (down_proj)
    or      esi, ebx
    or      esi, r10d
    test    esi, Q1_BLOCK_WEIGHTS - 1
    jnz     .mc_ret
    ; The forward pass aligns absolute tensor pointers within each layer.
    lea     rax, [rel me_q1align]
    mov     esi, [rdi + HDR_OFF_LAYERS]
    or      esi, [rdi + HDR_LAYER_STRIDE]
    test    esi, 63
    jnz     .mc_ret
%else
    lea     rax, [rel me_q1build]
    jmp     .mc_ret
%endif
%endif

    ; scale shift: v2 or the fp16 flag -> 4, else 3 (as model_init). v4 is fp16.
.mc_scale:
    mov     ecx, 3
%ifndef QWEN35
    cmp     dword [rdi + HDR_VERSION], ASMBIN_VERSION_V2
    je      .mc_sh4
%endif
    test    dword [rdi + HDR_FLAGS], HDR_FLAG_FP16_SCALES
    jz      .mc_sh
.mc_sh4:
    mov     ecx, 4
.mc_sh:
%ifdef QWEN35
    mov     r8, r9
    shr     r8, cl
    add     r8, r9                      ; r8 = row_stride(dim)
    ; v3 header fields: no unknown flag bits
    lea     rax, [rel me_flags]
    test    dword [rdi + HDR_FLAGS], ~(HDR_FLAG_TIED_EMB | HDR_FLAG_QK_NORM | HDR_FLAG_FP16_SCALES)
    jnz     .mc_ret
%if FAST_Q8 && !SSE2
    test    dword [rdi + HDR_FLAGS2], ~(HDR_FLAG2_ATTN_OUT_GATE | HDR_FLAG2_NORMS_1PW_BAKED | HDR_FLAG2_EXT_QUANT)
%else
    test    dword [rdi + HDR_FLAGS2], ~(HDR_FLAG2_ATTN_OUT_GATE | HDR_FLAG2_NORMS_1PW_BAKED)  ; no Q4 kernel
%endif
    jnz     .mc_ret
    ; rotary dims: 0 (= head_dim) or a multiple of 16 up to head_dim
    lea     rax, [rel me_rot]
    mov     edx, [rdi + HDR_ROT_DIM]
    test    edx, 15
    jnz     .mc_ret
    cmp     rdx, r11
    ja      .mc_ret
    ; chat token ids (0 = built-in Qwen3 id) and the argmax limit within the vocabulary
    lea     rax, [rel me_tokid]
    mov     edx, [rdi + HDR_VOCAB_SIZE]
    cmp     [rdi + HDR_ARGMAX_LIMIT], edx
    ja      .mc_ret
    mov     esi, HDR_TOK_ENDOFTEXT
.mc_tokid:
    cmp     [rdi + rsi], edx
    jae     .mc_ret
    add     esi, 4
    cmp     esi, HDR_TOK_NL2
    jbe     .mc_tokid
    ; DeltaNet dims: all zero (then no DeltaNet layer may appear), or the one
    ; shape the kernel runs: Hv = r * Hk <= 64, Dk == Dv == 128, conv kernel 4
    lea     rax, [rel me_lin]
    mov     edx, [rdi + HDR_N_LIN_K_HEADS]
    or      edx, [rdi + HDR_N_LIN_V_HEADS]
    or      edx, [rdi + HDR_LIN_K_DIM]
    or      edx, [rdi + HDR_LIN_V_DIM]
    or      edx, [rdi + HDR_CONV_K]
    jz      .mc_lin_ok
    mov     ecx, [rdi + HDR_N_LIN_K_HEADS]
    test    ecx, ecx
    jz      .mc_ret
    mov     esi, [rdi + HDR_N_LIN_V_HEADS]
    cmp     esi, 64
    ja      .mc_ret
    mov     eax, esi
    xor     edx, edx
    div     ecx
    lea     rax, [rel me_lin]
    test    edx, edx
    jnz     .mc_ret
    cmp     esi, ecx
    jb      .mc_ret
    cmp     dword [rdi + HDR_LIN_K_DIM], 128
    jne     .mc_ret
    cmp     dword [rdi + HDR_LIN_V_DIM], 128
    jne     .mc_ret
    cmp     dword [rdi + HDR_CONV_K], 4
    jne     .mc_ret
.mc_lin_ok:
%else
    ; one layer, same pointer walk as transformer_forward. r15d bits select
    ; Q4 vs Q8 row stride per projection, unless all are Q1. The sum stays below 2^33.
    lea     rax, [r9 + r11]
    shl     rax, 3                      ; 4 norms: (2*dim + 2*head_dim) * 4
    ALIGN64 rax
    mov     rsi, r9                     ; q_proj [q_dim, dim]
    mov     edx, 1
    call    .mc_rs
    imul    r8, rbx
    add     rax, r8
    ALIGN64 rax
    mov     rsi, r9                     ; k_proj [kv_dim, dim]
    mov     edx, 2
    call    .mc_rs
    imul    r8, r13
    add     rax, r8
    ALIGN64 rax
    mov     rsi, r9                     ; v_proj [kv_dim, dim]
    mov     edx, 4
    call    .mc_rs
    imul    r8, r13
    add     rax, r8
    ALIGN64 rax
    mov     rsi, rbx                    ; o_proj [dim, q_dim]
    mov     edx, 8
    call    .mc_rs
    imul    r8, r9
    add     rax, r8
    ALIGN64 rax
    mov     rsi, r9                     ; gate_proj [hidden, dim]
    mov     edx, 16
    call    .mc_rs
    imul    r8, r10
    add     rax, r8
    ALIGN64 rax
    mov     rsi, r9                     ; up_proj [hidden, dim]
    mov     edx, 32
    call    .mc_rs
    imul    r8, r10
    add     rax, r8
    ALIGN64 rax
    mov     rsi, r10                    ; down_proj [dim, hidden]
    mov     edx, 64
    call    .mc_rs
    imul    r8, r9
    add     rax, r8
    cmp     rax, [rdi + HDR_LAYER_STRIDE]
    lea     rax, [rel me_stride]
    ja      .mc_ret

    ; embed row stride: Q1 for a Q1 model, or Q8 unless HDR_FLAG_Q4_EMBED (tied only)
    mov     rsi, r9
    xor     edx, edx                    ; bit 0 in a zero mask -> Q8 path
    test    dword [rdi + HDR_FLAGS], HDR_FLAG_Q4_EMBED
    jz      .mc_emb_rs
    mov     edx, 1
    push    r15
    mov     r15d, 1                     ; force Q4 stride for the embed row
    call    .mc_rs
    pop     r15
    jmp     .mc_emb_done
.mc_emb_rs:
    call    .mc_rs
.mc_emb_done:
    ; r8 = row_stride(dim) for the embedding / LM head
%endif

    ; every section inside the file: off <= size && len <= size - off
    mov     r15, r14                    ; .mc_in bound = file size
%ifdef QWEN35
    ; The layer descriptor table, then every tensor each descriptor references.
    ; A Q8 matrix [M, K] takes M * row_stride(K) bytes, which equals
    ; K * row_stride(dim) when M == dim (dim and K are multiples of 32), so every
    ; size below is (rows or K) * r8 (.mc_mat: the Q4_0 stride for Q4_0 slots).
    ; All products stay below 2^31.
    lea     rax, [rel me_ltab]
    imul    rsi, r12, DESC_STRIDE       ; n_layers <= 255
    mov     rdx, [rdi + HDR_OFF_LAYER_TABLE]
    call    .mc_in
    xor     r12d, r12d                  ; layer index
.mc_layer:
    cmp     r12d, [rdi + HDR_N_LAYERS]
    jae     .mc_layers_ok
    imul    r14, r12, DESC_STRIDE
    add     r14, [rdi + HDR_OFF_LAYER_TABLE]
    add     r14, rdi                    ; descriptor (inside the file, checked above)
    ; weight types: 0 without HDR_FLAG2_EXT_QUANT, else Q8_0 (0) or Q4_0 (1) on slots 2..5,
    ; and Q4_0 needs every K (dim, hidden_dim, q_dim; Hv*Dv is 128-aligned) % 64 == 0
    lea     rax, [rel me_qtype]
    mov     edx, [r14 + DESC_QTYPES]
    test    edx, edx
    jz      .mc_qt_ok
    test    dword [rdi + HDR_FLAGS2], HDR_FLAG2_EXT_QUANT
    jz      .mc_ret
    test    edx, ~0x550                 ; value 1 at bits 4, 6, 8, 10
    jnz     .mc_ret
    mov     ecx, r9d
    or      ecx, r10d
    or      ecx, ebx
    test    ecx, 63
    jnz     .mc_ret
.mc_qt_ok:
    lea     rax, [rel me_lrange]
    lea     rsi, [r9 * 4]               ; in_norm, post_norm f32[dim]
    mov     rdx, [r14 + DSLOT_IN_NORM]
    call    .mc_in
    mov     rdx, [r14 + DSLOT_POST_NORM]
    call    .mc_in
    lea     rsi, [r10 + r10]            ; gate | up: 2 * hidden_dim rows
    mov     edx, 2*4
    call    .mc_mat
    mov     rdx, [r14 + DSLOT_W_GATEUP]
    call    .mc_in
    mov     rsi, r10                    ; down [dim, hidden_dim]
    mov     edx, 2*5
    call    .mc_mat
    mov     rdx, [r14 + DSLOT_W_DOWN]
    call    .mc_in
    mov     edx, [r14 + DESC_TYPE]
    cmp     edx, LAYER_TYPE_FULL_ATTN
    je      .mc_full
    lea     rax, [rel me_ltype]
    cmp     edx, LAYER_TYPE_LINEAR_ATTN
    jne     .mc_ret
    ; DeltaNet: the header's shape was checked above; Hv == 0 means it has none
    lea     rax, [rel me_lin]
    mov     esi, [rdi + HDR_N_LIN_V_HEADS]
    test    esi, esi
    jz      .mc_ret
    lea     rax, [rel me_lrange]
    add     esi, [rdi + HDR_N_LIN_K_HEADS]
    shl     rsi, 8                      ; [qkv | z]: 2*Hk*Dk + 2*Hv*Dv = 256*(Hk+Hv) rows
    mov     edx, 2*2
    call    .mc_mat
    mov     rdx, [r14 + DSLOT_W_PROJ]
    call    .mc_in
    mov     esi, [rdi + HDR_N_LIN_V_HEADS]
    shl     rsi, 7                      ; out_proj [dim, Hv*Dv]
    mov     edx, 2*3
    call    .mc_mat
    mov     rdx, [r14 + DSLOT_W_OUT]
    call    .mc_in
    mov     esi, [rdi + HDR_N_LIN_K_HEADS]
    add     esi, esi
    add     esi, [rdi + HDR_N_LIN_V_HEADS]
    shl     esi, 11                     ; conv_w f32 [4][2*Hk*Dk + Hv*Dv]
    mov     rdx, [r14 + DESC_OFFS + 6*8]
    call    .mc_in
    mov     esi, [rdi + HDR_N_LIN_V_HEADS]
    shl     esi, 2                      ; negExpA, dt_bias f32[Hv]
    mov     rdx, [r14 + DESC_OFFS + 7*8]
    call    .mc_in
    mov     rdx, [r14 + DESC_OFFS + 8*8]
    call    .mc_in
    mov     esi, 128 * 4                ; gnorm_w f32[Dv]
    mov     rdx, [r14 + DESC_OFFS + 9*8]
    call    .mc_in
    mov     esi, [rdi + HDR_N_LIN_V_HEADS]
    imul    rsi, r9
    shl     rsi, 2                      ; W_b, W_a f32 [Hv][dim]
    mov     rdx, [r14 + DESC_OFFS + 10*8]
    call    .mc_in
    mov     rdx, [r14 + DESC_OFFS + 11*8]
    call    .mc_in
    jmp     .mc_next
.mc_full:
    lea     rsi, [rbx + r13*2]          ; q | k | v rows
    test    dword [rdi + HDR_FLAGS2], HDR_FLAG2_ATTN_OUT_GATE
    jz      .mc_nogate
    add     rsi, rbx                    ; + output gate rows
.mc_nogate:
    mov     edx, 2*2
    call    .mc_mat
    mov     rdx, [r14 + DSLOT_W_PROJ]
    call    .mc_in
    mov     rsi, rbx                    ; o_proj [dim, q_dim]
    mov     edx, 2*3
    call    .mc_mat
    mov     rdx, [r14 + DSLOT_W_OUT]
    call    .mc_in
    lea     rsi, [r11 * 4]              ; q_norm, k_norm f32[head_dim]
    mov     rdx, [r14 + DSLOT_Q_NORM]
    call    .mc_in
    mov     rdx, [r14 + DSLOT_K_NORM]
    call    .mc_in
.mc_next:
    inc     r12d
    jmp     .mc_layer
.mc_layers_ok:
    lea     rax, [rel me_range]
%else
    lea     rax, [rel me_range]
    test    qword [rdi + HDR_OFF_LAYERS], 63
    jnz     .mc_ret
    test    qword [rdi + HDR_LAYER_STRIDE], 63
    jnz     .mc_ret
    xor     esi, esi
    mov     rdx, [rdi + HDR_OFF_LAYERS]
    call    .mc_in                      ; rcx = size - off_layers
    mov     rax, rcx
    xor     edx, edx
    div     r12                         ; room per layer (n_layers != 0)
    cmp     [rdi + HDR_LAYER_STRIDE], rax
    lea     rax, [rel me_range]
    ja      .mc_ret
%endif
    mov     esi, [rdi + HDR_VOCAB_SIZE]
    imul    rsi, r8                     ; vocab * row_stride(dim) < 2^32 * 2^15
    mov     rdx, [rdi + HDR_OFF_EMBED]
    call    .mc_in
    mov     rdx, [rdi + HDR_OFF_LM_HEAD]   ; untied lm_head: same size as embed
    test    rdx, rdx                    ; (rsi unchanged by .mc_in)
    jz      .mc_no_lmh
%ifndef QWEN35
    test    dword [rdi + HDR_FLAGS], HDR_FLAG_Q4K_HEAD
    jz      .mc_lmh_in
    mov     rsi, r9                     ; Q4_K head: vocab * (dim/2 + dim/16)
    shr     rsi, 1
    mov     rcx, r9
    shr     rcx, 4
    add     rsi, rcx
    mov     ecx, [rdi + HDR_VOCAB_SIZE]
    imul    rsi, rcx
.mc_lmh_in:
%endif
    call    .mc_in
.mc_no_lmh:
    lea     rsi, [r9 * 4]
    mov     rdx, [rdi + HDR_OFF_FINAL_NORM]
    call    .mc_in

    ; Tokenizer section: its fixed header first, then the four tables the
    ; header points to (offsets relative to the section start), bounded by
    ; what is left of the file after the section start.
    lea     rax, [rel me_tokhdr]
    mov     esi, TOK_HEADER_BYTES
    mov     rdx, [rdi + HDR_OFF_TOKENIZER]
    call    .mc_in
    mov     r15, rcx                    ; .mc_in bound = size - off_tokenizer
    lea     r12, [rdi + rdx]            ; tok_base
    lea     rax, [rel me_tok]
    mov     ebx, [rdi + HDR_VOCAB_SIZE]
    mov     esi, TOK_B2T_BYTES
    mov     rdx, [r12 + TOKH_OFF_B2T]
    call    .mc_in
    lea     r13, [r12 + rdx]            ; byte_to_tok[256]
    xor     esi, esi
.mc_b2t:
    cmp     [r13 + rsi*4], ebx
    jae     .mc_ret
    inc     esi
    cmp     esi, 256
    jb      .mc_b2t
    mov     esi, TOK_HT_BYTES
    mov     rdx, [r12 + TOKH_OFF_HT]
    call    .mc_in
    lea     r13, [r12 + rdx]            ; merge hash table
    mov     esi, MODEL_HT_MASK + 1
.mc_ht:
    cmp     dword [r13 + HT_RANK], HT_EMPTY_RANK
    je      .mc_ht_next
    cmp     [r13 + HT_MERGED], ebx
    jae     .mc_ret
.mc_ht_next:
    add     r13, 16
    dec     esi
    jnz     .mc_ht
    lea     rsi, [rbx*4 + 4]            ; uint32 tok_offsets[vocab + 1]
    mov     rdx, [r12 + TOKH_OFF_OFFSETS]
    call    .mc_in
    lea     r13, [r12 + rdx]            ; tok_offsets
    xor     esi, esi
    mov     rdx, [r12 + TOKH_OFF_BYTES]
    call    .mc_in                      ; rcx = room for tok_bytes
    ; tok_offsets must not descend, and the last one (the length of
    ; tok_bytes) must fit: then every token's bytes lie inside the file
    lea     rax, [rel me_tokoffs]
    mov     edx, [r13]
    xor     esi, esi
.mc_offs:
    inc     rsi
    mov     r8d, [r13 + rsi*4]
    cmp     r8d, edx
    jb      .mc_ret
    mov     edx, r8d
    cmp     rsi, rbx
    jb      .mc_offs
    cmp     rdx, rcx
    ja      .mc_ret
    xor     eax, eax
.mc_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; rsi = K, edx = one-hot mask bit, r15d = Q4 projection mask, cl = Q8 scale
; shift. Returns r8 = row_stride(K); Q1_0 is selected by the header flag.
.mc_rs:
%ifdef Q1_CPU
    test    dword [rdi + HDR_FLAGS], HDR_FLAG_Q1
    jnz     .mc_rs_q1
%endif
    test    r15d, edx
    jnz     .mc_rs_q4
    mov     r8, rsi
    shr     r8, cl
    add     r8, rsi
    ret
%ifdef Q1_CPU
.mc_rs_q1:
    mov     r8, rsi
    Q1_ROW_BYTES r8
    ret
%endif
.mc_rs_q4:
    mov     r8, rsi
    shr     r8, 1
    shr     rsi, 4
    add     r8, rsi
    ret

%ifdef QWEN35
; rsi = rows (or K when M == dim), edx = 2 * slot, r14 = descriptor. Returns
; rsi = matrix bytes: rsi * row_stride(dim) of the slot's weight type (r8 for
; Q8_0; Q4_0: dim/2 + dim/16). Clobbers rcx, rdx.
.mc_mat:
    mov     ecx, edx
    mov     edx, [r14 + DESC_QTYPES]
    shr     edx, cl
    test    edx, 3
    jnz     .mc_mat4
    imul    rsi, r8
    ret
.mc_mat4:
    mov     rcx, r9
    shr     rcx, 4
    imul    rcx, rcx, 9
    imul    rsi, rcx
    ret
%endif

; rdx = offset, rsi = length, r15 = bound, rax = error message. Returns with
; rcx = bound - offset if offset <= bound and length <= bound - offset;
; otherwise drops its return address and leaves model_check through .mc_ret
; with rax unchanged.
.mc_in:
    cmp     rdx, r15
    ja      .mc_out
    mov     rcx, r15
    sub     rcx, rdx
    cmp     rsi, rcx
    ja      .mc_out
    ret
.mc_out:
    add     rsp, 8
    jmp     .mc_ret

; ----------------------------------------------------------------------------
; void model_free(void)
; Unmaps arena and .asmbin file cleanly.
; ----------------------------------------------------------------------------
model_free:
    push    rbx
    lea     rbx, [rel g_ctx]
    mov     rdi, [rbx + CTX_ARENA_BASE]
    test    rdi, rdi
    jz      .unmap_model
%ifndef BARE_METAL
    mov     rax, [rbx + CTX_KV_TABLE]   ; Linux: the KV mapping (kv_reserve)
    mov     rdi, [rax]
    test    rdi, rdi
    jz      .no_kv
    mov     qword [rax], 0
    mov     qword [rbx + CTX_KV_NBLK], 0
    mov     rsi, [rbx + CTX_KV_V_OFF]
    shl     rsi, 1
    call    sys_munmap
.no_kv:
    mov     rdi, [rbx + CTX_ARENA_BASE]
%endif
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
; Paged KV-cache block pool (bare metal).
;
; All contexts share one pool of fixed-size blocks (CTX_KV_BLOCK_BYTES each).
; Blocks are carved from the arena allocator on first use and recycled
; through an intrusive free list (the first qword of a free block links to
; the next one). The arena allocator never frees, so blocks returned by
; kv_trim are kept on the free list for any context to reuse.
;
; Like a kernel handing out pages, recycled blocks are zeroed before reuse so
; one session can never observe another session's KV data. (Fresh arena
; memory is already zeroed by sys_mmap_anon.)
;
; NOT thread-safe: call only from the main thread while no forward pass runs.
; ----------------------------------------------------------------------------
%ifdef BARE_METAL

; int64 kv_reserve(uint64 n_tokens) -> 0 on success, -1 if the pool is empty.
; Maps blocks into g_ctx's table until positions [0, n_tokens) are backed.
; Callers must cover every position a forward pass will write before it runs
; (for a batched prefill: the whole chunk, not just its first token).
; n_tokens is clamped to max_seq. On failure, blocks mapped so far are kept.
kv_reserve:
    push    rbx
    push    r12
    push    r13
    lea     rbx, [rel g_ctx]
    mov     rax, [rbx + CTX_MAX_SEQ]
    cmp     rdi, rax
    jbe     .n_ok
    mov     rdi, rax
.n_ok:
    lea     r12, [rdi + KV_BLOCK_MASK]
    shr     r12, KV_BLOCK_SHIFT          ; blocks needed
.lp:
    mov     r13, [rbx + CTX_KV_NBLK]
    cmp     r13, r12
    jae     .ok
    mov     rax, [rel g_kv_free_head]
    test    rax, rax
    jz      .fresh
    ; Pop from the free list and scrub the previous owner's data.
    mov     rdx, [rax]
    mov     [rel g_kv_free_head], rdx
    dec     qword [rel g_kv_free_blocks]
    mov     rdx, rax                     ; keep block ptr
    mov     rdi, rax
    mov     rcx, [rbx + CTX_KV_BLOCK_BYTES]
    shr     rcx, 3
    xor     eax, eax
    cld
    rep stosq
    mov     rax, rdx
    jmp     .map
.fresh:
    mov     rdi, [rbx + CTX_KV_BLOCK_BYTES]
    call    sys_mmap_anon
    test    rax, rax
    js      .oom
    inc     qword [rel g_kv_pool_blocks]
.map:
    mov     rcx, [rbx + CTX_KV_TABLE]
    mov     [rcx + r13*8], rax
    inc     qword [rbx + CTX_KV_NBLK]
    jmp     .lp
.ok:
    xor     eax, eax
    jmp     .ret
.oom:
    mov     rax, -1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; void kv_trim(uint64 n_tokens)
; Unmaps g_ctx's blocks beyond those needed for positions [0, n_tokens) and
; returns them to the shared free list.
kv_trim:
    lea     rdx, [rel g_ctx]
    lea     r8, [rdi + KV_BLOCK_MASK]
    shr     r8, KV_BLOCK_SHIFT           ; blocks to keep
    mov     r9, [rdx + CTX_KV_TABLE]
.lp:
    mov     rcx, [rdx + CTX_KV_NBLK]
    cmp     rcx, r8
    jbe     .done
    dec     rcx
    mov     [rdx + CTX_KV_NBLK], rcx
    mov     rax, [r9 + rcx*8]
    mov     qword [r9 + rcx*8], 0
    mov     rcx, [rel g_kv_free_head]
    mov     [rax], rcx
    mov     [rel g_kv_free_head], rax
    inc     qword [rel g_kv_free_blocks]
    jmp     .lp
.done:
    ret
%else
; ----------------------------------------------------------------------------
; Paged KV-cache on Linux.
;
; Linux has one context and virtual memory, so g_ctx's block table gets one
; anonymous mapping for the whole context, laid out
; [K|V][layer][kv_head][pos][head_dim] f32. Entry i of the table points at
; position i * KV_BLOCK_TOKENS of the first strip, and the usual in-block
; offsets (layer_off, kv_h * CTX_KV_HEAD_BYTES, CTX_KV_V_OFF) reach every
; other strip, so the code that walks the table is the same as on bare metal
; while each head's positions stay contiguous across blocks. The kernel backs
; pages on first write, so memory still grows with the conversation; kv_trim
; hands it back. The table keeps every entry once mapped (entry 0 is the
; mapping's address); CTX_KV_NBLK counts the blocks in use.
; ----------------------------------------------------------------------------

; int64 kv_reserve(uint64 n_tokens) -> 0 on success, -1 if the mapping fails.
; Maps blocks into g_ctx's table until positions [0, n_tokens) are backed.
; n_tokens is clamped to max_seq.
kv_reserve:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [rel g_ctx]
    mov     rax, [rbx + CTX_MAX_SEQ]
    cmp     rdi, rax
    jbe     .n_ok
    mov     rdi, rax
.n_ok:
    lea     r12, [rdi + KV_BLOCK_MASK]
    shr     r12, KV_BLOCK_SHIFT          ; blocks needed
    mov     rdx, [rbx + CTX_KV_TABLE]
    cmp     qword [rdx], 0
    jne     .mapped
    mov     rdi, [rbx + CTX_KV_V_OFF]
    shl     rdi, 1                       ; K and V of the whole context
    call    sys_mmap_anon
    test    rax, rax
    js      .oom
    mov     rcx, [rbx + CTX_KV_MAX_BLOCKS]
    add     [rel g_kv_pool_blocks], rcx
    mov     rdx, [rbx + CTX_KV_TABLE]
    mov     r8, [rbx + CTX_HEAD_DIM]
    shl     r8, KV_BLOCK_SHIFT + 2       ; bytes of one block inside a strip
    xor     ecx, ecx
.fill:
    mov     [rdx + rcx*8], rax
    add     rax, r8
    inc     rcx
    cmp     rcx, [rbx + CTX_KV_MAX_BLOCKS]
    jb      .fill
.mapped:
    cmp     [rbx + CTX_KV_NBLK], r12
    jae     .ok
    mov     [rbx + CTX_KV_NBLK], r12
.ok:
    xor     eax, eax
    jmp     .ret
.oom:
    mov     rax, -1
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; void kv_trim(uint64 n_tokens)
; Drops g_ctx's blocks beyond those needed for positions [0, n_tokens) and
; gives their pages in every strip back to the kernel (madvise
; MADV_DONTNEED: they read back as zeros). The mapping and the table stay.
kv_trim:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbx, [rel g_ctx]
    lea     r12, [rdi + KV_BLOCK_MASK]
    shr     r12, KV_BLOCK_SHIFT          ; blocks to keep
    mov     r13, [rbx + CTX_KV_NBLK]
    cmp     r13, r12
    jbe     .done
    mov     [rbx + CTX_KV_NBLK], r12
    mov     rbp, [rbx + CTX_KV_TABLE]
    mov     rbp, [rbp]                   ; the mapping
    test    rbp, rbp
    jz      .done
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, KV_BLOCK_SHIFT + 2      ; bytes of one block inside a strip
    mov     r14, r13
    sub     r14, r12
    imul    r14, rax                     ; bytes to drop per strip
    mov     r15, [rbx + CTX_KV_V_OFF]
    shl     r15, 1
    add     r15, rbp                     ; end of the mapping
    imul    rax, r12
    add     rbp, rax                     ; first dropped byte of strip 0
    mov     r13, [rbx + CTX_KV_HEAD_BYTES]
.strip:
    cmp     rbp, r15
    jae     .done
    mov     rdi, rbp
    mov     rsi, r14
    mov     edx, MADV_DONTNEED
    mov     eax, SYS_madvise
    syscall
    add     rbp, r13
    jmp     .strip
.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; ----------------------------------------------------------------------------
; void transformer_forward(uint32 token_id, uint64 pos, int compute_logits)
; rdi = token_id, rsi = pos, rdx = compute_logits (0 during non-final prefill)
; ----------------------------------------------------------------------------
transformer_forward:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
%ifdef QWEN35
    ; 6 pushes (48) + 264 + 8 (ret) = 320 -> 16B aligned
    sub     rsp, 264
%else
    ; Reserve 128 bytes of stack locals (6 pushes=48 + 128 + 8(ret)=184 -> use 136 for 16B align!)
    sub     rsp, 136
%endif
    ; Stack locals:
    ;   [rsp + 0]  = pos
    ;   [rsp + 8]  = compute_logits
    ;   [rsp + 16] = layer_idx l
%ifdef QWEN35
    ;   [rsp + 24] = full-attention layer ordinal (KV cache index)
    ;   [rsp + 32] = DeltaNet layer ordinal (state index)
    ;   [rsp + 40] = current layer type
%else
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
%endif
    ;   [rsp + 112]= att_scale (float32)
    ;   [rsp + 116]= gqa_ratio (uint32)
%ifdef QWEN35
    ;   [rsp + 120]= layer_off (full_ord * kv_layer_bytes, offset inside a KV block)
    ;   [rsp + 128]= token id (for taps)
    ;   [rsp + SLOT(i)] = absolute pointer of descriptor slot i (0..11), see constants.inc DSLOT_*
    ;   [rsp + SLOT(N_DESC_SLOTS)] = the layer's DESC_QTYPES (deltanet_layer reads it after the slots)
%define SLOT(i) (136 + 8*(i))
%else
    ;   [rsp + 120]= layer_off (l * kv_layer_bytes, offset inside a KV block)
%endif

    mov     [rsp + 0], rsi              ; pos
    mov     [rsp + 8], rdx              ; compute_logits
%ifdef QWEN35
    mov     [rsp + 128], rdi            ; token
%endif
    lea     rbx, [rel g_ctx]

%ifdef QWEN35
    ; Start of a sequence: clear the DeltaNet state + conv history (covers /clear, ctx-full, bench)
    test    rsi, rsi
    jnz     .no_state_zero
    mov     rcx, [rbx + CTX_DN_ZERO_BYTES]
    shr     rcx, 3
    jz      .no_state_zero
    cld
    mov     rdi, [rbx + CTX_BUF_DN_STATE]
    xor     eax, eax
    rep stosq
    mov     rdi, [rsp + 128]
.no_state_zero:

%endif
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
    EMBED_TOKEN [rbx + CTX_BUF_X]
%ifdef QWEN35
    TAP_CALL -1
%endif

%ifdef QWEN35
    ; 2. Compute RoPE cos/sin tables ONCE for this position (reused by all layers!)
%else
    ; 2. Compute RoPE cos/sin tables ONCE for this position (reused by all 28 layers!)
%endif
    mov     rdi, [rbx + CTX_BUF_COS]
    mov     rsi, [rbx + CTX_BUF_SIN]
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
%ifdef QWEN35
    mov     rcx, [rbx + CTX_ROT_DIM]
    shr     rcx, 1                      ; half_dim of the rotary part
%else
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shr     rcx, 1                      ; half_dim
%endif
    mov     r8,  [rsp + 0]              ; pos
    call    compute_rope_cs

    ; 3. Transformer Layer Loop (l = 0 .. n_layers - 1)
    mov     qword [rsp + 16], 0
%ifdef QWEN35
    mov     qword [rsp + 24], 0
    mov     qword [rsp + 32], 0
%endif

.layer_lp:
    mov     rax, [rsp + 16]
    cmp     rax, [rbx + CTX_N_LAYERS]
    jae     .layers_done

%ifdef QWEN35
    ; Load the layer's tensor pointers from its v3 descriptor (absolute = file base + offset)
    imul    rax, rax, DESC_STRIDE
    add     rax, [rbx + CTX_LAYER_TABLE]
    mov     rdx, [rbx + CTX_MMAP_BASE]
    mov     ecx, [rax + DESC_TYPE]
    mov     [rsp + 40], rcx
    mov     ecx, [rax + DESC_QTYPES]
    mov     [rsp + SLOT(N_DESC_SLOTS)], rcx
%assign i 0
%rep N_DESC_SLOTS
    mov     rcx, [rax + DESC_OFFS + 8*i]
    add     rcx, rdx
    mov     [rsp + SLOT(i)], rcx
%assign i i+1
%endrep
%else
    LAYER_PTRS

%endif
    ; --- 3a. Input RMSNorm: buf_xb = rmsnorm(buf_x, in_norm) ---
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rbx + CTX_BUF_X]
%ifdef QWEN35
    mov     rdx, [rsp + SLOT(0)]
%else
    mov     rdx, [rsp + 24]
%endif
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

%ifdef QWEN35
    cmp     qword [rsp + 40], LAYER_TYPE_LINEAR_ATTN
    jne     .full_attn
    ; --- Gated DeltaNet mixer: BUF_XB (normed) -> BUF_XB (out_proj result) ---
    lea     rdi, [rsp + SLOT(0)]
    mov     rsi, [rsp + 32]
    call    deltanet_layer
    inc     qword [rsp + 32]
    jmp     .attn_residual

.full_attn:
    ; --- 3b. Fused Q + K + V (+ output gate) projection in ONE parallel matmul ---
    SET_WQ4_SLOT [rsp + SLOT(N_DESC_SLOTS)], 2
    mov     rdi, [rsp + SLOT(2)]        ; W_proj rows [q | k | v | gate?]
%else
    ; --- 3b. Fused Q + K + V projection in ONE parallel matmul (zero padding between q/k/v!) ---
    SET_WTYPE Q4C_QKV
    mov     rdi, [rsp + 56]             ; q_proj (contiguous with k_proj, v_proj)
%endif
    mov     rsi, [rbx + CTX_BUF_XB]
%ifdef QWEN35
    mov     rdx, [rbx + CTX_BUF_Q]      ; buf_q (contiguous with buf_k, buf_v, gate)
%else
    mov     rdx, [rbx + CTX_BUF_Q]      ; buf_q (contiguous with buf_k, buf_v)
%endif
    mov     rcx, [rbx + CTX_Q_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
%ifdef QWEN35
    add     rcx, [rbx + CTX_KV_DIM]
    add     rcx, [rbx + CTX_GATE_DIM]   ; M = q_dim + 2*kv_dim (+ q_dim if output gate)
%else
    add     rcx, [rbx + CTX_KV_DIM]     ; M = q_dim + 2*kv_dim (4096)
%endif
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
%ifdef QWEN35
    mov     rdx, [rsp + SLOT(6)]        ; q_norm
%else
    mov     rdx, [rsp + 32]             ; q_norm
%endif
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
%ifdef QWEN35
    mov     rdx, [rsp + SLOT(7)]        ; k_norm
%else
    mov     rdx, [rsp + 40]             ; k_norm
%endif
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r12, r14
    dec     r13
    jnz     .knorm_lp

%ifdef QWEN35
    ; --- 3d. Split-half RoPE on the first rot_dim dims of every Q and K head ---
%else
    ; --- 3d. Split-half RoPE on Q and K ---
%endif
    mov     rdi, [rbx + CTX_BUF_Q]
%ifndef QWEN35
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
%endif
    mov     rcx, [rbx + CTX_N_HEADS]
%ifdef QWEN35
    call    rope_heads
%else
    mov     r8,  [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2

%endif
    mov     rdi, [rbx + CTX_BUF_K]
%ifndef QWEN35
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
%endif
    mov     rcx, [rbx + CTX_N_KV_HEADS]
%ifdef QWEN35
    call    rope_heads
%else
    mov     r8,  [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2
%endif

    ; --- 3e. Store K, V into the paged cache ---
    ; layer_off = l * kv_layer_bytes (offset inside every block); stored in
    ; [rsp + 120] and passed to attention, which walks the block table itself.
%ifdef QWEN35
    ; Qwen3.5: l is the full-attention layer ordinal (DeltaNet layers have no KV).
    mov     rax, [rsp + 24]             ; full-attention layer ordinal
    inc     qword [rsp + 24]
%else
    mov     rax, [rsp + 16]             ; l
%endif
    imul    rax, [rbx + CTX_KV_LAYER_BYTES]
    mov     [rsp + 120], rax

    ; dst = table[pos >> SHIFT] + layer_off + (pos & MASK) * head_bytes
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2                      ; head_bytes (512)
    mov     r15, [rbx + CTX_KV_HEAD_BYTES] ; per-kv-head stride inside a block
    mov     rcx, [rsp + 0]              ; pos
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     rdi, [rbx + CTX_KV_TABLE]
    mov     rdi, [rdi + rdx*8]          ; physical block
    add     rdi, rax
    and     ecx, KV_BLOCK_MASK
    imul    rcx, r14
    add     rdi, rcx                    ; K dst for kv_h = 0
    mov     rdx, rdi
    add     rdx, [rbx + CTX_KV_V_OFF]   ; V dst for kv_h = 0
    mov     rsi, [rbx + CTX_BUF_K]
    mov     r8,  [rbx + CTX_BUF_V]
    mov     r12, [rbx + CTX_N_KV_HEADS]
.kv_head_lp:
    xor     r9d, r9d
.kv_copy_lp:
    cmp     r9, r14
    jae     .kv_head_next
%if SSE2
    movups  xmm0, [rsi + r9]
    movups  xmm2, [rsi + r9 + 16]
    movups  xmm1, [r8 + r9]
    movups  xmm3, [r8 + r9 + 16]
    movups  [rdi + r9], xmm0
    movups  [rdi + r9 + 16], xmm2
    movups  [rdx + r9], xmm1
    movups  [rdx + r9 + 16], xmm3
%else
    vmovups ymm0, [rsi + r9]
    vmovups ymm1, [r8 + r9]
    vmovups [rdi + r9], ymm0
    vmovups [rdx + r9], ymm1
%endif
    add     r9, 32
    jmp     .kv_copy_lp
.kv_head_next:
    add     rsi, r14
    add     r8,  r14
    add     rdi, r15
    add     rdx, r15
    dec     r12
    jnz     .kv_head_lp

%if FAST_Q8
    ; --- 3f. Parallel GQA Attention over heads h = 0 .. n_heads - 1 ---
    mov     rdi, [rsp + 120]            ; layer_off
    mov     rsi, [rsp + 0]              ; pos
    mov     edx, [rsp + 116]            ; gqa_ratio (upper 32 bits)
    shl     rdx, 32
    mov     eax, [rsp + 112]            ; att_scale float32 bits (lower 32 bits)
    or      rdx, rax
    mov     rcx, [rbx + CTX_N_HEADS]
%if SSE2 == 0
    ; an even GQA ratio: each item is two query heads of one KV head
    mov     eax, [rsp + 116]
    not     eax
    and     eax, 1                      ; 1: pairs
    mov     [rel ga_pair], rax
    jz      .ga_single
    shr     rcx, 1
.ga_single:
%endif
    call    tp_gqa_attn
%if SSE2 == 0
    mov     qword [rel ga_pair], 0
%endif
%else
    ; --- 3f. GQA Attention over all heads h = 0 .. n_heads - 1 ---
    xor     r12d, r12d                  ; h = 0
.head_lp:
    cmp     r12, [rbx + CTX_N_HEADS]
    jae     .att_done

    ; kv_h = h / gqa_ratio; r13 = offset of this (layer, kv_h) inside a block
    mov     eax, r12d
    xor     edx, edx
    div     dword [rsp + 116]           ; eax = kv_h
    imul    rax, [rbx + CTX_KV_HEAD_BYTES]
    add     rax, [rsp + 120]            ; + layer_off
    mov     r13, rax

    ; q_head = buf_q + h * head_dim * 4
    mov     rax, r12
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    mov     r14, [rbx + CTX_BUF_Q]
    add     r14, rax                    ; r14 = q_head

    ; Compute attention scores[0..pos]: dot(q_head, K[t]) * att_scale.
    ; Tokens of one head are contiguous inside a block; at every block
    ; boundary the next physical block is looked up in the block table.
    mov     rbp, [rbx + CTX_HEAD_DIM]
    shl     rbp, 2                      ; step per timestep t = head_bytes

    xor     ecx, ecx                    ; t = 0
    mov     r11, [rbx + CTX_BUF_ATT_SCR]
.score_lp:
    cmp     rcx, [rsp + 0]
    ja      .scores_done
    test    ecx, KV_BLOCK_MASK
    jnz     .score_same_blk
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     r15, [rax + rdx*8]
    add     r15, r13                    ; K ptr for first token of this block
.score_same_blk:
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
%if SSE2
    xorps   xmm0, xmm0
%else
    vxorps  ymm0, ymm0, ymm0
%endif
    xor     eax, eax
.zero_att:
    cmp     rax, rcx
    jae     .val_accum
%if SSE2
    movups  [r14 + rax], xmm0
    movups  [r14 + rax + 16], xmm0
%else
    vmovups [r14 + rax], ymm0
%endif
    add     rax, 32
    jmp     .zero_att

.val_accum:
    ; Weighted sum of V vectors: att_head += probs[t] * V[t]
    xor     ecx, ecx
    mov     r11, [rbx + CTX_BUF_ATT_SCR]
.val_lp:
    cmp     rcx, [rsp + 0]
    ja      .head_next
    test    ecx, KV_BLOCK_MASK
    jnz     .val_same_blk
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     r15, [rax + rdx*8]
    add     r15, r13
    add     r15, [rbx + CTX_KV_V_OFF]   ; V ptr for first token of this block
.val_same_blk:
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
%ifdef QWEN35
    ; --- 3f'. Output gate (Qwen3.5): att_out *= sigmoid(gate), gate rows follow v in the proj region ---
    cmp     qword [rbx + CTX_GATE_DIM], 0
    je      .no_out_gate
    mov     rdi, [rbx + CTX_BUF_ATT_OUT]
    mov     rsi, [rbx + CTX_KV_DIM]
    shl     rsi, 2
    add     rsi, [rbx + CTX_BUF_V]
    mov     rdx, [rbx + CTX_Q_DIM]
    call    sigmoid_mul_avx2
.no_out_gate:
%endif
    ; --- 3g. Output projection + residual: buf_x += o_proj @ buf_att_out ---
%ifdef QWEN35
    SET_WQ4_SLOT [rsp + SLOT(N_DESC_SLOTS)], 3
    mov     rdi, [rsp + SLOT(3)]        ; o_proj
%else
    SET_WTYPE Q4C_O
    mov     rdi, [rsp + 80]             ; o_proj
%endif
    mov     rsi, [rbx + CTX_BUF_ATT_OUT]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_Q_DIM]
    call    tp_matmul_q8_0

%ifdef QWEN35
.attn_residual:
%endif
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2

    ; --- 3h. Post-attention RMSNorm + SwiGLU MLP + residual ---
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rbx + CTX_BUF_X]
%ifdef QWEN35
    mov     rdx, [rsp + SLOT(1)]        ; post_norm
%else
    mov     rdx, [rsp + 48]             ; post_norm
%endif
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

    ; Fused gate_proj + up_proj in ONE parallel matmul (contiguous in weights & arena!)
%ifdef QWEN35
    SET_WQ4_SLOT [rsp + SLOT(N_DESC_SLOTS)], 4
    mov     rdi, [rsp + SLOT(4)]        ; gate_proj (contiguous with up_proj)
%else
    SET_WTYPE Q4C_GU
    mov     rdi, [rsp + 88]             ; gate_proj (contiguous with up_proj)
%endif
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
%ifdef QWEN35
    SET_WQ4_SLOT [rsp + SLOT(N_DESC_SLOTS)], 5
    mov     rdi, [rsp + SLOT(5)]        ; down_proj
%else
    SET_WTYPE Q4C_DOWN
    mov     rdi, [rsp + 104]            ; down_proj
%endif
    mov     rsi, [rbx + CTX_BUF_GATE]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_HIDDEN_DIM]
    call    tp_matmul_q8_0

    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2

%ifdef QWEN35
    TAP_CALL [rsp + 16]
%endif
    inc     qword [rsp + 16]
    jmp     .layer_lp

.layers_done:
%ifdef QWEN35
%if FAST_Q8 && !SSE2
    xor     edi, edi                    ; back to Q8_0 for the LM head and other callers
    call    matmul_set_wq4
%endif
%endif
    cmp     qword [rsp + 8], 0
    je      .done

    ; 4. Final RMSNorm + LM-head projection -> buf_logits
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_FINAL_NORM_PTR]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
%ifdef QWEN35
    TAP_CALL -2
%endif

%ifndef QWEN35
%if Q4_CPU
    mov     edi, [rbx + CTX_HEAD_WTYPE] ; 0 Q8_0, 1 Q4_0 (tied Q4 embedding), 2 Q4_K
%ifdef Q1_CPU
    or      edi, [rbx + CTX_Q1_TYPE]
%endif
    call    matmul_set_wq4
%endif
%endif
    mov     rdi, [rbx + CTX_LMHEAD_PTR] ; lm_head (== embed when tied)
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_BUF_LOGITS]
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     r8,  [rbx + CTX_DIM]
    call    tp_matmul_q8_0

.done:
%ifdef QWEN35
    add     rsp, 264
%else
    add     rsp, 136
%endif
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
%ifdef QWEN35
    pop     rbx
    ret


; ----------------------------------------------------------------------------
; void rope_heads(float *vec /*rdi*/, uint64 n_heads /*rcx*/)
; Split-half RoPE on the first rot_dim dims of each head (stride head_dim); cos/sin from g_ctx.
; ----------------------------------------------------------------------------
rope_heads:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes + ret = 48 -> 16B aligned
    lea     rbx, [rel g_ctx]
    mov     r12, rdi
    mov     r13, rcx
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2
.lp:
    test    r13, r13
    jz      .done
    mov     rdi, r12
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
    mov     ecx, 1
    mov     r8,  [rbx + CTX_ROT_DIM]
    call    rope_apply_avx2
    add     r12, r14
    dec     r13
    jmp     .lp
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
%endif
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void transformer_prefill(const uint32 *tokens, uint64 n, uint64 pos0)
; Prefills n prompt tokens at positions pos0 .. pos0+n-1 and computes the
; logits of the last one. Uses transformer_forward_batch in chunks of
; g_prefill_batch tokens (bit-identical to the per-token path), or the
; per-token transformer_forward when batching is off (g_prefill_batch == 1),
; unsupported (FAST_Q8=0, SSE2=1, QWEN35, Q4_K, Q1_0, AVX1 with Q4_0)
; or its buffers are missing. Every K fits: PREFILL_MAX_K =
; MODEL_MAX_K, which model_init enforces (me_maxk).
; ----------------------------------------------------------------------------
transformer_prefill:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                    ; tokens
    mov     r13, rsi                    ; remaining
    mov     r14, rdx                    ; pos
    lea     rbx, [rel g_ctx]
%if PREFILL_BATCHED
    mov     r15d, [rel g_prefill_batch]
    test    r15, r15
    jz      .bsz_max                    ; 0 = default
    cmp     r15, PREFILL_BATCH_MAX
    jbe     .bsz_ok
.bsz_max:
    mov     r15, PREFILL_BATCH_MAX
.bsz_ok:
    cmp     r15, 2
    jb      .per_token
    cmp     qword [rbx + CTX_BB_X], 0
    je      .per_token
%if AVX1
    cmp     dword [rbx + CTX_Q4_LAYERS], 0  ; Q4_0 / Q4_K projections (.asmbin v4)
    jne     .per_token
    cmp     dword [rbx + CTX_Q4_EMBED], 0   ; Q4_0 embedding / LM head
    jne     .per_token
%else
    cmp     dword [rbx + CTX_Q4_TYPE], 2    ; Q4_K needs per-token activation sums
    je      .per_token
%endif

.chunk_lp:
    test    r13, r13
    jz      .done
    mov     rdx, r15                    ; c = min(remaining, batch)
    cmp     r13, rdx
    jae     .c_ok
    mov     rdx, r13
.c_ok:
    xor     ecx, ecx
    cmp     r13, rdx
    sete    cl                          ; logits only for the last chunk
    mov     rdi, r12
    mov     rsi, r14
    push    rdx
    sub     rsp, 8
    call    transformer_forward_batch
    add     rsp, 8
    pop     rdx
    lea     r12, [r12 + rdx * 4]
    add     r14, rdx
    sub     r13, rdx
    jmp     .chunk_lp
%endif

.per_token:
    test    r13, r13
    jz      .done
    mov     edi, [r12]
    mov     rsi, r14
    xor     edx, edx
    cmp     r13, 1
    sete    dl                          ; compute_logits for the last token
    call    transformer_forward
    add     r12, 4
    inc     r14
    dec     r13
    jmp     .per_token

.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

%ifndef QWEN35
; ----------------------------------------------------------------------------
; int64 lmhead_select(uint64 wtype /*rdi*/) -> rax
; Switches the LM head of g_ctx: wtype 0 = the model's Q8_0 head, 2 = a Q4_K
; head. Without a Q4_K head in the file, the first Q4_K selection rebuilds
; one in RAM from the Q8_0 head (vocab * (dim/2 + dim/16) bytes, kept for
; later switches): requant_q4k_range on the thread pool (tp_init done), with
; the final RMSNorm weight squared as the per-channel importance (the LM-head
; inputs are rmsnorm(x) * g, so g^2 tracks their mean square).
; Returns 0, or LMH_ERR_NONE (no such head / unsupported build or geometry),
; LMH_ERR_OOM (no memory for the rebuilt head). The embedding is unchanged.
; Call only from the REPL / CLI with no inference in flight.
; ----------------------------------------------------------------------------
global lmhead_select
lmhead_select:
    push    rbx
    push    r12
    push    r13
    lea     rbx, [rel g_ctx]
    test    rdi, rdi
    jnz     .q4k
    mov     rax, [rbx + CTX_HEAD_Q8_PTR]
    test    rax, rax
    jz      .err_none
    mov     [rbx + CTX_LMHEAD_PTR], rax
    mov     dword [rbx + CTX_HEAD_WTYPE], 0
    xor     eax, eax
    jmp     .ret
.q4k:
%if LMH_REQUANT
    cmp     rdi, 2
    jne     .err_none
    mov     rax, [rbx + CTX_HEAD_Q4K_PTR]
    test    rax, rax
    jnz     .use
    mov     r12, [rbx + CTX_HEAD_Q8_PTR]
    test    r12, r12
    jz      .err_none
    cmp     dword [rbx + CTX_SCALE_SHIFT], 4    ; fp16 block scales only
    jne     .err_none
    mov     rax, [rbx + CTX_DIM]
    test    eax, 255
    jnz     .err_none
    cmp     rax, MODEL_MAX_K
    ja      .err_none
    ; importance, transposed per super-block: imp[sb][i][j] = max(g[sb*256 + 32j + i]^2, 1e-10)
    mov     rsi, [rbx + CTX_FINAL_NORM_PTR]
    lea     rdi, [rel g_lmh_imp]
    vmovss  xmm2, [rel lmh_imp_min]
    xor     ecx, ecx
.imp_lp:
    vmovss  xmm0, [rsi + rcx * 4]
    vmulss  xmm0, xmm0, xmm0
    vmaxss  xmm0, xmm0, xmm2
    mov     rdx, rcx
    and     rdx, -256                   ; sb * 256
    mov     r8, rcx
    and     r8, 31                      ; i
    lea     rdx, [rdx + r8 * 8]
    mov     r8, rcx
    shr     r8, 5
    and     r8, 7                       ; j
    add     rdx, r8
    vmovss  [rdi + rdx * 4], xmm0
    inc     rcx
    cmp     rcx, [rbx + CTX_DIM]
    jb      .imp_lp
    ; buffer: vocab * (dim/2 + dim/16)
    mov     rax, [rbx + CTX_DIM]
    mov     rcx, rax
    shr     rax, 1
    shr     rcx, 4
    add     rax, rcx
    imul    rax, [rbx + CTX_VOCAB_SIZE]
    mov     rdi, rax
    call    sys_mmap_anon
    test    rax, rax
    jle     .err_oom
    mov     r13, rax
    lea     rax, [rel g_lmh_imp]
    mov     [rel g_rq_impT], rax
    mov     edi, WTYPE_REQ_Q4K
    call    matmul_set_wq4
    mov     rdi, r12                    ; Q8_0 rows
    mov     rsi, [rbx + CTX_BUF_X]      ; (quantized and ignored)
    mov     rdx, r13                    ; Q4_K rows
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     r8,  [rbx + CTX_DIM]
    call    tp_matmul_q8_0
    xor     edi, edi
    call    matmul_set_wq4
    mov     qword [rel g_rq_impT], 0
    mov     [rbx + CTX_HEAD_Q4K_PTR], r13
    mov     rax, r13
.use:
    mov     [rbx + CTX_LMHEAD_PTR], rax
    mov     dword [rbx + CTX_HEAD_WTYPE], 2
    xor     eax, eax
    jmp     .ret
.err_oom:
    mov     rax, LMH_ERR_OOM
    jmp     .ret
%else
    mov     rax, [rbx + CTX_HEAD_Q4K_PTR]   ; a build without the rebuild: file head only
    test    rax, rax
    jz      .err_none
    cmp     rdi, 2
    jne     .err_none
    mov     [rbx + CTX_LMHEAD_PTR], rax
    mov     dword [rbx + CTX_HEAD_WTYPE], 2
    xor     eax, eax
    jmp     .ret
%endif
.err_none:
    mov     rax, LMH_ERR_NONE
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret
%endif

%if PREFILL_BATCHED
; ----------------------------------------------------------------------------
; Internal: bb_matmul(W rdi, src rsi, src_stride rdx, K rcx, out r8,
;                     out_stride r9, M rax)
; For b in [0, bb_n): quantize src + b*src_stride into batch slot b, then one
; thread-pool matmul over all rows for all bb_n tokens:
;   out + b*out_stride = W[M x K] @ src_b
; ----------------------------------------------------------------------------
bb_matmul:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi                    ; W
    mov     r13, rsi                    ; src
    mov     r14, rdx                    ; src_stride
    mov     r15, rcx                    ; K
    mov     rbp, r8                     ; out
    mov     [rel q8b_out_stride], r9
    mov     [rsp], rax                  ; M

    xor     ebx, ebx
.q_lp:
    cmp     rbx, [rel bb_n]
    jae     .q_done
    mov     rdi, rbx
    imul    rdi, r14
    add     rdi, r13                    ; src_b
    mov     rsi, r15                    ; K
    imul    rdx, rbx, Q8B_XQ_STRIDE
    lea     rax, [rel q8b_xq]
    add     rdx, rax
    imul    rcx, rbx, Q8B_XS_STRIDE
    lea     rax, [rel q8b_xc]
    lea     r8, [rcx + rax]             ; its block code sums (VNNI kernel)
    lea     rax, [rel q8b_xs]
    add     rcx, rax
    call    quantize_x_q8_0_to
    inc     rbx
    jmp     .q_lp
.q_done:
    mov     rax, [rel bb_n]
    mov     [rel q8b_n], rax            ; workers now run the batched kernel
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, rbp
    mov     rcx, [rsp]
    mov     r8,  r15
    call    tp_matmul_q8_0
    mov     qword [rel q8b_n], 0

    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void transformer_forward_batch(const uint32 *tokens, uint64 pos0, uint64 B,
;                                int compute_logits)
; Forward pass for B (<= PREFILL_BATCH_MAX) consecutive tokens at positions
; pos0 .. pos0+B-1, layer by layer: the 7 weight matrices of each layer are
; streamed once for all B tokens (bb_matmul), per-token ops (norms, RoPE,
; KV store, causal attention over 0..pos0+b) reuse the 1-token routines, so
; every token's result is bit-identical to transformer_forward. Logits are
; computed only for the last token (into CTX_BUF_LOGITS), when requested.
; ----------------------------------------------------------------------------
transformer_forward_batch:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 216
    ; [rsp + 0]   = pos0             [rsp + 128] = tokens
    ; [rsp + 8]   = compute_logits   [rsp + 136] = B
    ; [rsp + 16]  = layer l          [rsp + 144] = b (token loop)
    ; [rsp + 24 .. 104] = layer ptrs [rsp + 152] = SX   (dim * 4)
    ; [rsp + 112] = att_scale (f32)  [rsp + 160] = SQKV ((q + 2kv) * 4)
    ; [rsp + 116] = gqa_ratio (u32)  [rsp + 168] = SATT (q_dim * 4)
    ; [rsp + 120] = layer_off        [rsp + 176] = SGU  (2 * hidden * 4)
    ;                                [rsp + 184] = SCS  ((head_dim / 2) * 4)
    ;                                [rsp + 192] = saved CTX_BUF_Q
    ;                                [rsp + 200] = saved CTX_BUF_ATT_OUT
    mov     [rsp + 0], rsi
    mov     [rsp + 8], rcx
    mov     [rsp + 128], rdi
    mov     [rsp + 136], rdx
    mov     [rel bb_n], rdx
    lea     rbx, [rel g_ctx]

    mov     rax, [rbx + CTX_HEAD_DIM]
    vcvtsi2ss xmm0, xmm0, rax
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel t_one]
    vdivss  xmm1, xmm1, xmm0
    vmovss  [rsp + 112], xmm1           ; att_scale = 1 / sqrt(head_dim)
    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     [rsp + 116], eax            ; gqa_ratio

    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    mov     [rsp + 152], rax
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    mov     [rsp + 160], rax
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    mov     [rsp + 168], rax
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 3
    mov     [rsp + 176], rax
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 1
    mov     [rsp + 184], rax
    mov     rax, [rbx + CTX_BUF_Q]
    mov     [rsp + 192], rax
    mov     rax, [rbx + CTX_BUF_ATT_OUT]
    mov     [rsp + 200], rax

    ; 1. Per token: embedding row -> BX[b], RoPE cos/sin for pos0 + b
    xor     r12d, r12d
.emb_lp:
    cmp     r12, [rsp + 136]
    jae     .emb_done
    mov     rax, [rsp + 128]
    mov     edi, [rax + r12 * 4]        ; token id
%if AVX1
    mov     rax, [rbx + CTX_DIM]
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     rdx, rax
    shr     rdx, cl
    add     rdx, rax                    ; emb_row_stride
    imul    rdi, rdx
    add     rdi, [rbx + CTX_EMB_PTR]
%endif
    mov     rsi, r12
    imul    rsi, [rsp + 152]
    add     rsi, [rbx + CTX_BB_X]
%if AVX1
    mov     rdx, rax
    call    dequant_row_q8_0
%else
    EMBED_TOKEN
%endif

    mov     rdi, r12
    imul    rdi, [rsp + 184]
    mov     rsi, rdi
    add     rdi, [rbx + CTX_BB_COS]
    add     rsi, [rbx + CTX_BB_SIN]
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shr     rcx, 1
    mov     r8,  [rsp + 0]
    add     r8,  r12                    ; pos0 + b
    call    compute_rope_cs
    inc     r12
    jmp     .emb_lp
.emb_done:

    ; 2. Layers
    mov     qword [rsp + 16], 0
.layer_lp:
    mov     rax, [rsp + 16]
    cmp     rax, [rbx + CTX_N_LAYERS]
    jae     .layers_done
    LAYER_PTRS
    mov     rax, [rsp + 16]
    imul    rax, [rbx + CTX_KV_LAYER_BYTES]
    mov     [rsp + 120], rax            ; layer_off (offset of layer l inside a KV block)

    ; 2a. BXB[b] = rmsnorm(BX[b], in_norm)
    xor     r12d, r12d
.n1_lp:
    cmp     r12, [rsp + 136]
    jae     .n1_done
    mov     rsi, r12
    imul    rsi, [rsp + 152]
    mov     rdi, rsi
    add     rdi, [rbx + CTX_BB_XB]
    add     rsi, [rbx + CTX_BB_X]
    mov     rdx, [rsp + 24]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    inc     r12
    jmp     .n1_lp
.n1_done:

    ; 2b. Fused Q|K|V for all tokens: BQKV[b] = Wqkv @ BXB[b]
%if !AVX1
    SET_WTYPE Q4C_QKV
%endif
    mov     rdi, [rsp + 56]
    mov     rsi, [rbx + CTX_BB_XB]
    mov     rdx, [rsp + 152]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_BB_QKV]
    mov     r9,  [rsp + 160]
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    call    bb_matmul

    ; 2c. Per token: QK-norm, RoPE, KV store at pos0 + b, causal attention
    mov     qword [rsp + 144], 0
.att_tok_lp:
    mov     rax, [rsp + 144]
    cmp     rax, [rsp + 136]
    jae     .att_tok_done
    imul    rax, [rsp + 160]
    add     rax, [rbx + CTX_BB_QKV]
    mov     rbp, rax                    ; rbp = q_b (k_b, v_b follow)

    mov     r12, rbp
    mov     r13, [rbx + CTX_N_HEADS]
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2                      ; head_bytes
.qn_lp:
    mov     rdi, r12
    mov     rsi, r12
    mov     rdx, [rsp + 32]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r12, r14
    dec     r13
    jnz     .qn_lp

    mov     r12, [rbx + CTX_Q_DIM]
    shl     r12, 2
    add     r12, rbp                    ; k_b
    mov     r13, [rbx + CTX_N_KV_HEADS]
.kn_lp:
    mov     rdi, r12
    mov     rsi, r12
    mov     rdx, [rsp + 40]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    add     r12, r14
    dec     r13
    jnz     .kn_lp

    mov     rsi, [rsp + 144]
    imul    rsi, [rsp + 184]
    mov     rdx, rsi
    add     rsi, [rbx + CTX_BB_COS]
    add     rdx, [rbx + CTX_BB_SIN]
    mov     rdi, rbp
    mov     rcx, [rbx + CTX_N_HEADS]
    mov     r8,  [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2

    mov     rsi, [rsp + 144]
    imul    rsi, [rsp + 184]
    mov     rdx, rsi
    add     rsi, [rbx + CTX_BB_COS]
    add     rdx, [rbx + CTX_BB_SIN]
    mov     rdi, [rbx + CTX_Q_DIM]
    shl     rdi, 2
    add     rdi, rbp                    ; k_b
    mov     rcx, [rbx + CTX_N_KV_HEADS]
    mov     r8,  [rbx + CTX_HEAD_DIM]
    call    rope_apply_avx2

    ; KV store into the paged cache (the caller mapped every position of the
    ; chunk, see kv_reserve): dst = table[pos >> SHIFT] + layer_off
    ;                               + (pos & MASK) * head_bytes, pos = pos0 + b
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2                      ; head_bytes
    mov     r15, [rbx + CTX_KV_HEAD_BYTES] ; per-kv-head stride inside a block
    mov     rcx, [rsp + 0]
    add     rcx, [rsp + 144]            ; pos
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     rdi, [rbx + CTX_KV_TABLE]
    mov     rdi, [rdi + rdx*8]          ; physical block
    add     rdi, [rsp + 120]
    and     ecx, KV_BLOCK_MASK
    imul    rcx, r14
    add     rdi, rcx                    ; K dst for kv_h = 0
    mov     rdx, rdi
    add     rdx, [rbx + CTX_KV_V_OFF]   ; V dst for kv_h = 0
    mov     rsi, [rbx + CTX_Q_DIM]
    shl     rsi, 2
    add     rsi, rbp                    ; k_b
    mov     r8,  [rbx + CTX_KV_DIM]
    shl     r8,  2
    add     r8,  rsi                    ; v_b
    mov     r12, [rbx + CTX_N_KV_HEADS]
.kvh_lp:
    xor     r9d, r9d
.kvc_lp:
    cmp     r9, r14
    jae     .kvh_next
    vmovups ymm0, [rsi + r9]
    vmovups ymm1, [r8 + r9]
    vmovups [rdi + r9], ymm0
    vmovups [rdx + r9], ymm1
    add     r9, 32
    jmp     .kvc_lp
.kvh_next:
    add     rsi, r14
    add     r8,  r14
    add     rdi, r15
    add     rdx, r15
    dec     r12
    jnz     .kvh_lp

    ; Attention reads q from CTX_BUF_Q and writes CTX_BUF_ATT_OUT: point
    ; both at this token's slots (restored after the token loop).
    mov     [rbx + CTX_BUF_Q], rbp
    mov     rax, [rsp + 144]
    imul    rax, [rsp + 168]
    add     rax, [rbx + CTX_BB_ATT]
    mov     [rbx + CTX_BUF_ATT_OUT], rax
    mov     rdi, [rsp + 120]
    mov     rsi, [rsp + 0]
    add     rsi, [rsp + 144]            ; pos0 + b
    mov     edx, [rsp + 116]
    shl     rdx, 32
    mov     eax, [rsp + 112]
    or      rdx, rax
    mov     rcx, [rbx + CTX_N_HEADS]
    ; an even GQA ratio: each item is two query heads of one KV head, as
    ; transformer_forward (the same bytes as one head at a time)
    mov     eax, [rsp + 116]
    not     eax
    and     eax, 1                      ; 1: pairs
    mov     [rel ga_pair], rax
    jz      .att_single
    shr     rcx, 1
.att_single:
    call    tp_gqa_attn
    mov     qword [rel ga_pair], 0

    inc     qword [rsp + 144]
    jmp     .att_tok_lp
.att_tok_done:
    mov     rax, [rsp + 192]
    mov     [rbx + CTX_BUF_Q], rax
    mov     rax, [rsp + 200]
    mov     [rbx + CTX_BUF_ATT_OUT], rax

    ; 2d. Output projection BXB[b] = Wo @ BATT[b]; BX[b] += BXB[b]
%if !AVX1
    SET_WTYPE Q4C_O
%endif
    mov     rdi, [rsp + 80]
    mov     rsi, [rbx + CTX_BB_ATT]
    mov     rdx, [rsp + 168]
    mov     rcx, [rbx + CTX_Q_DIM]
    mov     r8,  [rbx + CTX_BB_XB]
    mov     r9,  [rsp + 152]
    mov     rax, [rbx + CTX_DIM]
    call    bb_matmul
    call    bb_residual

    ; 2e. BXB[b] = rmsnorm(BX[b], post_norm)
    xor     r12d, r12d
.n2_lp:
    cmp     r12, [rsp + 136]
    jae     .n2_done
    mov     rsi, r12
    imul    rsi, [rsp + 152]
    mov     rdi, rsi
    add     rdi, [rbx + CTX_BB_XB]
    add     rsi, [rbx + CTX_BB_X]
    mov     rdx, [rsp + 48]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    inc     r12
    jmp     .n2_lp
.n2_done:

    ; 2f. Fused gate|up: BGU[b] = Wgu @ BXB[b]; SwiGLU in place per token
%if !AVX1
    SET_WTYPE Q4C_GU
%endif
    mov     rdi, [rsp + 88]
    mov     rsi, [rbx + CTX_BB_XB]
    mov     rdx, [rsp + 152]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_BB_GU]
    mov     r9,  [rsp + 176]
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    add     rax, rax
    call    bb_matmul

    xor     r12d, r12d
.silu_lp:
    cmp     r12, [rsp + 136]
    jae     .silu_done
    mov     rdi, r12
    imul    rdi, [rsp + 176]
    add     rdi, [rbx + CTX_BB_GU]      ; gate_b
    mov     rsi, [rbx + CTX_HIDDEN_DIM]
    shl     rsi, 2
    add     rsi, rdi                    ; up_b
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    call    silu_mul_avx2
    inc     r12
    jmp     .silu_lp
.silu_done:

    ; 2g. Down projection BXB[b] = Wdown @ gate_b; BX[b] += BXB[b]
%if !AVX1
    SET_WTYPE Q4C_DOWN
%endif
    mov     rdi, [rsp + 104]
    mov     rsi, [rbx + CTX_BB_GU]
    mov     rdx, [rsp + 176]
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    mov     r8,  [rbx + CTX_BB_XB]
    mov     r9,  [rsp + 152]
    mov     rax, [rbx + CTX_DIM]
    call    bb_matmul
    call    bb_residual

    inc     qword [rsp + 16]
    jmp     .layer_lp

.layers_done:
    cmp     qword [rsp + 8], 0
    je      .done

    ; 3. Last token only: BX[B-1] -> CTX_BUF_X, final RMSNorm + LM head
    mov     rsi, [rsp + 136]
    dec     rsi
    imul    rsi, [rsp + 152]
    add     rsi, [rbx + CTX_BB_X]
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rcx, [rbx + CTX_DIM]
    rep     movsd

    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_FINAL_NORM_PTR]
    mov     rcx, [rbx + CTX_DIM]
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2

%if !AVX1
%ifdef QWEN35
    mov     edi, [rbx + CTX_Q4_EMBED]
%else
    mov     edi, [rbx + CTX_HEAD_WTYPE] ; 0 Q8_0, 1 Q4_0 (tied Q4 embedding), 2 Q4_K
%endif
    call    matmul_set_wq4
%endif
    mov     rdi, [rbx + CTX_LMHEAD_PTR] ; lm_head (== embed when tied)
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_BUF_LOGITS]
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     r8,  [rbx + CTX_DIM]
    call    tp_matmul_q8_0

.done:
    add     rsp, 216
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: for b in [0, bb_n): BX[b] += BXB[b]  (rbx = &g_ctx)
bb_residual:
    push    r12
    push    r13
    sub     rsp, 8
    mov     r13, [rbx + CTX_DIM]
    shl     r13, 2                      ; SX
    xor     r12d, r12d
.r_lp:
    cmp     r12, [rel bb_n]
    jae     .r_done
    mov     rdi, r12
    imul    rdi, r13
    mov     rsi, rdi
    add     rdi, [rbx + CTX_BB_X]
    add     rsi, [rbx + CTX_BB_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    vec_add_avx2
    inc     r12
    jmp     .r_lp
.r_done:
    add     rsp, 8
    pop     r13
    pop     r12
    ret
%endif

%ifdef QWEN35
; ----------------------------------------------------------------------------
; void l2norm128(float *x /*rdi*/):  x *= 1/sqrt(sum(x^2) + 1e-6)   (n = 128)
; ----------------------------------------------------------------------------
l2norm128:
    push    rbx
    mov     rbx, rdi
    mov     rsi, rdi
    mov     edx, 128
    call    dot_f32_avx2                ; xmm0 = sum(x^2)
    vaddss  xmm0, xmm0, [rel t_l2eps]
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel t_one]
    vdivss  xmm0, xmm1, xmm0
    mov     rdi, rbx
    mov     esi, 128
    call    scale_f32_avx2
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void deltanet_layer(const u64 *slots /*rdi: 12 absolute descriptor-slot pointers, then DESC_QTYPES*/, u64 lin_ord /*rsi*/)
; Gated DeltaNet mixer, BSP only. In: BUF_XB = normed input. Out: BUF_XB = out_proj result
; (residual not added). Slots: 2 W_proj[qkv|z] 3 W_out 6 conv_w 7 negExpA 8 dt_bias 9 gnorm_w 10 W_b 11 W_a.
; ----------------------------------------------------------------------------
deltanet_layer:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56                     ; 6 pushes + 56 + ret = 112 -> 16B aligned
    ; [rsp + 24] dec f32, [rsp + 28] beta f32, [rsp + 32] sp f64, [rsp + 40] qscale f32, [rsp + 48] row bytes
    lea     rbx, [rel g_ctx]
    mov     rbp, rdi
    mov     r13, rsi                    ; lin_ord

    ; q scale = (float)(1.0 / sqrt(Dk))   (f64 math, as in the numpy reference)
    vcvtsi2sd xmm0, xmm0, qword [rbx + CTX_LIN_DIM]
    vsqrtsd xmm0, xmm0, xmm0
    vmovsd  xmm1, [rel d_one]
    vdivsd  xmm1, xmm1, xmm0
    vcvtsd2ss xmm1, xmm1, xmm1
    vmovss  [rsp + 40], xmm1

    ; [qkv | z] = W_proj @ xb  (one fused matmul)
    SET_WQ4_SLOT [rbp + 8*N_DESC_SLOTS], 2
    mov     rdi, [rbp + 8*2]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_Q]
    mov     rcx, [rbx + CTX_CONV_DIM]
    add     rcx, [rbx + CTX_VAL_DIM]
    mov     r8,  [rbx + CTX_DIM]
    call    tp_matmul_q8_0

    ; a[h] = W_a[h] . xb, b[h] = W_b[h] . xb  (fp32 weights, fp32 dots) -> MISC[0..], MISC[128..]
    mov     r14, [rbp + 8*11]           ; W_a row ptr
    mov     r15, [rbp + 8*10]           ; W_b row ptr
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    mov     [rsp + 48], rax             ; row bytes
    xor     r12d, r12d
.ab_lp:
    cmp     r12, [rbx + CTX_LIN_HEADS]
    jae     .ab_done
    mov     rdi, r14
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    dot_f32_avx2
    mov     rax, [rbx + CTX_BUF_MISC]
    vmovss  [rax + r12*4], xmm0
    mov     rdi, r15
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    dot_f32_avx2
    mov     rax, [rbx + CTX_BUF_MISC]
    vmovss  [rax + 256 + r12*4], xmm0
    add     r14, [rsp + 48]
    add     r15, [rsp + 48]
    inc     r12
    jmp     .ab_lp
.ab_done:

    ; causal depthwise conv (k=4) over the 6144 qkv channels, then SiLU
    mov     rsi, [rbx + CTX_CONV_DIM]
    imul    rsi, r13
    imul    rsi, 12                     ; lin_ord * conv_dim * 3 rows * 4 B
    add     rsi, [rbx + CTX_BUF_DN_CONV]
    mov     rdi, [rbx + CTX_BUF_Q]
    mov     rdx, [rbp + 8*6]
    mov     rcx, [rbx + CTX_CONV_DIM]
    call    conv4_step_avx2
    mov     rdi, [rbx + CTX_BUF_Q]
    mov     rsi, [rbx + CTX_BUF_ONES]
    mov     rdx, [rbx + CTX_CONV_DIM]
    call    silu_mul_avx2

    ; l2norm q (then scale) and k once per key head: Hv / Hk value heads share each
    mov     r12, [rbx + CTX_BUF_Q]
    mov     r15, [rbx + CTX_KEY_DIM]
    lea     r15, [r12 + r15*4]          ; k region = end of the q region
.qk_lp:
    mov     rdi, r12
    call    l2norm128
    mov     rdi, r12
    mov     esi, 128
    vmovss  xmm0, [rsp + 40]
    call    scale_f32_avx2
    mov     rax, [rbx + CTX_KEY_DIM]
    lea     rdi, [r12 + rax*4]
    call    l2norm128
    add     r12, 512
    cmp     r12, r15
    jb      .qk_lp

    ; heads are independent: g/beta, recurrence, gated rmsnorm -> BUF_ATT_OUT (SMP job kind K=1)
    lea     rax, [rel g_dn_job]
    mov     [rax + 0], r13              ; lin_ord
    mov     rcx, [rbp + 8*7]
    mov     [rax + 8], rcx              ; negExpA
    mov     rcx, [rbp + 8*8]
    mov     [rax + 16], rcx             ; dt_bias
    mov     rcx, [rbp + 8*9]
    mov     [rax + 24], rcx             ; gnorm_w
    mov     rdi, [rbx + CTX_LIN_HEADS]
%ifdef BARE_METAL
    call    tp_deltanet
%else
    mov     rsi, rdi
    xor     edi, edi
    call    deltanet_heads_range
%endif
    mov     r14, [rbx + CTX_CONV_DIM]
    shl     r14, 2
    add     r14, [rbx + CTX_BUF_Q]      ; z region
    mov     rdi, r14
    mov     rsi, [rbx + CTX_BUF_ATT_OUT]
    mov     rdx, [rbx + CTX_VAL_DIM]
    call    silu_mul_avx2               ; z = silu(z) * on

    SET_WQ4_SLOT [rbp + 8*N_DESC_SLOTS], 3
    mov     rdi, [rbp + 8*3]            ; out_proj
    mov     rsi, r14
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_VAL_DIM]
    call    tp_matmul_q8_0

    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret


; ----------------------------------------------------------------------------
; void deltanet_heads_range(uint64 h0 /*rdi*/, uint64 h1 /*rsi*/)   (thread-safe, heads are independent)
; Per value head h in [h0,h1): g, beta ; state recurrence with key head h*Hk/Hv (q, k l2-normed by
; deltanet_layer) ; gated-norm rmsnorm -> BUF_ATT_OUT[h*128].
; Job parameters from g_dn_job (written by deltanet_layer), the rest from g_ctx.
; ----------------------------------------------------------------------------
deltanet_heads_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 584                    ; 6 pushes + 584 + ret = 640 -> 16B aligned
    ; [rsp + 0] dec f32, [rsp + 4] beta f32, [rsp + 64..575] delta scratch
    lea     rbx, [rel g_ctx]
    lea     rbp, [rel g_dn_job]
    mov     r12, rdi                    ; h
    mov     [rsp + 8], rsi              ; h1
    mov     r13, [rbp + 0]              ; lin_ord
.hd_lp:
    cmp     r12, [rsp + 8]
    jae     .hd_done
    mov     rax, r12
    imul    rax, [rbx + CTX_KEY_DIM]
    xor     edx, edx
    div     qword [rbx + CTX_VAL_DIM]   ; key head = h * Hk / Hv
    mov     r14, rax
    shl     r14, 9
    add     r14, [rbx + CTX_BUF_Q]      ; q of the key head
    mov     r15, [rbx + CTX_KEY_DIM]
    shl     r15, 2
    add     r15, r14                    ; k of the key head

    ; sp = a + dt_bias ; softplus = sp > 20 ? sp : log(1 + exp(sp))  (f64)
    mov     rax, [rbx + CTX_BUF_MISC]
    vmovss  xmm0, [rax + r12*4]
    vcvtss2sd xmm0, xmm0, xmm0
    mov     rax, [rbp + 16]
    vmovss  xmm1, [rax + r12*4]
    vcvtss2sd xmm1, xmm1, xmm1
    vaddsd  xmm0, xmm0, xmm1
    vucomisd xmm0, [rel d_twenty]
    ja      .sp_done                    ; softplus(sp) = sp
    call    exp_f64
    vaddsd  xmm0, xmm0, [rel d_one]
    call    log_f64
.sp_done:
    mov     rax, [rbp + 8]
    vmovss  xmm1, [rax + r12*4]
    vcvtss2sd xmm1, xmm1, xmm1          ; negExpA[h] = -exp(A_log)
    vmulsd  xmm0, xmm0, xmm1            ; g
    call    exp_f64
    vcvtsd2ss xmm0, xmm0, xmm0
    vmovss  [rsp + 0], xmm0             ; dec = exp(g)
    mov     rax, [rbx + CTX_BUF_MISC]
    vmovss  xmm0, [rax + 256 + r12*4]
    vcvtss2sd xmm0, xmm0, xmm0
    vxorpd  xmm0, xmm0, [rel d_signmask]
    call    exp_f64                     ; exp(-b)
    vaddsd  xmm0, xmm0, [rel d_one]
    vmovsd  xmm1, [rel d_one]
    vdivsd  xmm1, xmm1, xmm0
    vcvtsd2ss xmm1, xmm1, xmm1
    vmovss  [rsp + 4], xmm1             ; beta = sigmoid(b)

    mov     rdi, r13
    imul    rdi, [rbx + CTX_LIN_HEADS]
    add     rdi, r12
    shl     rdi, 16                     ; (lin_ord*H + h) * 64 KiB
    add     rdi, [rbx + CTX_BUF_DN_STATE]
    mov     rsi, r14                    ; q
    mov     rdx, r15                    ; k
    mov     rcx, [rbx + CTX_KEY_DIM]
    shl     rcx, 3
    add     rcx, [rbx + CTX_BUF_Q]
    mov     rax, r12
    shl     rax, 9
    add     rcx, rax                    ; v_h (after q | k)
    mov     r8, r12
    shl     r8, 9
    add     r8, [rbx + CTX_BUF_ATT_OUT]
    mov     r14, r8                     ; o_h
    lea     r9, [rsp + 64]
    vmovss  xmm0, [rsp + 0]
    vmovss  xmm1, [rsp + 4]
    call    deltanet_head_avx2

    ; gated norm part 1: o_h = rmsnorm(o_h) * w  (the silu(z) factor is applied after the join)
    mov     rdi, r14
    mov     rsi, r14
    mov     rdx, [rbp + 24]
    mov     ecx, 128
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    call    rmsnorm_avx2
    inc     r12
    jmp     .hd_lp
.hd_done:
    add     rsp, 584
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%endif
%if FAST_Q8
; ----------------------------------------------------------------------------
; KV_PF_ADDR skip[, extra]: rsi = the cached row t + KV_PF_ROWS (t = rcx) of
; the strip at block offset r13 (+ extra), looked up in the block table; jumps
; to skip when that row lies past the item's last position [rsp + 8]. The
; hardware prefetchers cannot follow the table from one block to the next, so
; attention asks for each row a few rows before it reads it (see KV_PF_ROWS).
; Clobbers rax, rdx.
; ----------------------------------------------------------------------------
%macro KV_PF_ADDR 1-2
    lea     rdx, [rcx + KV_PF_ROWS]
    cmp     rdx, [rsp + 8]
    ja      %1
    mov     eax, edx
    and     eax, KV_BLOCK_MASK
    imul    rax, rbp
    shr     rdx, KV_BLOCK_SHIFT
    mov     rsi, [rbx + CTX_KV_TABLE]
    mov     rsi, [rsi + rdx*8]
    add     rsi, r13
    add     rsi, rax
%if %0 == 2
    add     rsi, %2
%endif
%endmacro

; KV_PF_ROW: prefetch the whole row at rsi (rbp bytes, a multiple of 128).
; Clobbers rsi, rdi.
%macro KV_PF_ROW 0
    lea     rdi, [rsi + rbp]
%%lp:
    prefetcht0 [rsi]
    prefetcht0 [rsi + 64]
    add     rsi, 128
    cmp     rsi, rdi
    jb      %%lp
%endmacro

; ----------------------------------------------------------------------------
; void gqa_attn_range(uint64 layer_off, uint64 pos, uint64 scale_gqa_packed,
;                     uint64 h0, uint64 h1)
; rdi = layer_off (byte offset of layer l inside a KV block), rsi = pos, rdx = (gqa_ratio << 32) | att_scale_bits,
; rcx = h0, r8 = h1
; Thread-safe parallel GQA attention over the paged cache (see KV_BLOCK_* in
; constants.inc). Reads the block table from g_ctx.
; ----------------------------------------------------------------------------
gqa_attn_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
%if SSE2
    sub     rsp, 40                     ; 6 pushes(48) + 40 + ret(8) = 96 (16B aligned)
%else
    sub     rsp, 72                     ; 6 pushes(48) + 72 + ret(8) = 128 (16B aligned)
%endif
    ; [rsp + 0]  = layer_off
    ; [rsp + 8]  = pos
    ; [rsp + 16] = att_scale (f32)
    ; [rsp + 20] = gqa_ratio (u32)
    ; [rsp + 24] = h1
    ; [rsp + 32] = kv_head_stride inside a KV block (CTX_KV_HEAD_BYTES)
    ; [rsp + 40] = head (pair items), [rsp + 48] / [rsp + 56] = scores of h + 1 / h

    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], edx             ; att_scale bits
    shr     rdx, 32
    mov     [rsp + 20], edx             ; gqa_ratio
    mov     [rsp + 24], r8              ; h1

    lea     rbx, [rel g_ctx]
    mov     rbp, [rbx + CTX_HEAD_DIM]
    shl     rbp, 2                      ; rbp = head_bytes (step per t = 512B contiguous!)
    mov     rax, [rbx + CTX_KV_HEAD_BYTES]
    mov     [rsp + 32], rax             ; kv_head_stride inside a block

    mov     r12, rcx                    ; h = h0
.h_lp:
    cmp     r12, [rsp + 24]
    jae     .h_done
%if SSE2 == 0
    cmp     qword [rel ga_pair], 0
    jne     .p_item
%endif

    ; kv_h = h / gqa_ratio; r13 = layer_off + kv_h * kv_head_stride (offset inside a block)
    mov     eax, r12d
    xor     edx, edx
    div     dword [rsp + 20]
    imul    rax, [rsp + 32]
    add     rax, [rsp + 0]
    mov     r13, rax

    ; q_head = buf_q + h * head_bytes
    mov     rax, r12
    imul    rax, rbp
    mov     r14, [rbx + CTX_BUF_Q]
    add     r14, rax

    ; Private score buffer scr_h = buf_att_scr + h * max_seq * 4
    mov     r11, r12
    imul    r11, [rbx + CTX_MAX_SEQ]
    shl     r11, 2
    add     r11, [rbx + CTX_BUF_ATT_SCR]

    ; Scores[0..pos]: dot(q_head, k_cache[l, kv_h, t]) * att_scale
    xor     ecx, ecx
.sc_lp:
    cmp     rcx, [rsp + 8]
    ja      .sc_done
    test    ecx, KV_BLOCK_MASK
    jnz     .sc_same_blk
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     r15, [rax + rdx*8]
    add     r15, r13                    ; K ptr for first token of this block
.sc_same_blk:
    KV_PF_ADDR .sc_pf
    KV_PF_ROW
.sc_pf:
    push    rcx
    push    r11
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    dot_f32_avx2
    pop     r11
    pop     rcx
    vmulss  xmm0, xmm0, [rsp + 16]
    vmovss  [r11 + rcx*4], xmm0
    add     r15, rbp                    ; contiguous +512B!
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

    ; Zero att_head = buf_att_out + h * head_bytes
    mov     rax, r12
    imul    rax, rbp
    mov     r14, [rbx + CTX_BUF_ATT_OUT]
    add     r14, rax
%if SSE2
    xorps   xmm0, xmm0
%else
    vxorps  ymm0, ymm0, ymm0
%endif
    xor     eax, eax
.z_lp:
    cmp     rax, rbp
    jae     .v_acc
%if SSE2
    movups  [r14 + rax], xmm0
    movups  [r14 + rax + 16], xmm0
%else
    vmovups [r14 + rax], ymm0
%endif
    add     rax, 32
    jmp     .z_lp

.v_acc:
    xor     ecx, ecx
.v_lp:
    cmp     rcx, [rsp + 8]
    ja      .h_next
    test    ecx, KV_BLOCK_MASK
    jnz     .v_same_blk
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     r15, [rax + rdx*8]
    add     r15, r13
    add     r15, [rbx + CTX_KV_V_OFF]   ; V ptr for first token of this block
.v_same_blk:
    KV_PF_ADDR .v_pf, [rbx + CTX_KV_V_OFF]
    KV_PF_ROW
.v_pf:
    vmovss  xmm0, [r11 + rcx*4]
    push    rcx
    push    r11
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    saxpy_f32_avx2
    pop     r11
    pop     rcx
    add     r15, rbp                    ; contiguous +512B!
    inc     rcx
    jmp     .v_lp

.h_next:
    inc     r12
    jmp     .h_lp


%if SSE2 == 0
    ; Item r12 = query heads h = 2 * r12 and h + 1 of one KV head: one pass
    ; over the cached K for both heads' scores and one over V for both
    ; outputs; per head the operations and their order are dot_f32_avx2's,
    ; softmax_avx2's and saxpy_f32_avx2's.
.p_item:
    lea     rax, [r12 + r12]
    mov     [rsp + 40], rax
    xor     edx, edx
    div     dword [rsp + 20]            ; kv_h = h / gqa_ratio
    imul    rax, [rsp + 32]
    add     rax, [rsp + 0]
    mov     r13, rax
    mov     rax, [rsp + 40]
    imul    rax, rbp
    mov     r14, [rbx + CTX_BUF_Q]
    add     r14, rax                    ; q of h
    mov     r11, [rsp + 40]
    imul    r11, [rbx + CTX_MAX_SEQ]
    shl     r11, 2
    add     r11, [rbx + CTX_BUF_ATT_SCR] ; scores of h
    mov     [rsp + 56], r11
    mov     rax, [rbx + CTX_MAX_SEQ]
    lea     rax, [r11 + rax*4]
    mov     [rsp + 48], rax             ; scores of h + 1
    lea     r10, [r14 + rbp]            ; q of h + 1
    xor     ecx, ecx
.p_sc:
    cmp     rcx, [rsp + 8]
    ja      .p_soft
    test    ecx, KV_BLOCK_MASK
    jnz     .p_sc_same_blk
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     r15, [rax + rdx*8]
    add     r15, r13                    ; K ptr for first token of this block
.p_sc_same_blk:
    mov     rsi, r15                    ; no row ahead: touch the current one
    KV_PF_ADDR .p_sc_pf
.p_sc_pf:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    vxorps  ymm4, ymm4, ymm4
    vxorps  ymm5, ymm5, ymm5
    vxorps  ymm6, ymm6, ymm6
    vxorps  ymm7, ymm7, ymm7
    xor     eax, eax
.p_c:
    prefetcht0 [rsi + rax]
    prefetcht0 [rsi + rax + 64]
    vmovups ymm12, [r15 + rax]
    vmovups ymm13, [r15 + rax + 32]
    vmovups ymm14, [r15 + rax + 64]
    vmovups ymm15, [r15 + rax + 96]
    VFMADD231PS ymm0, ymm12, [r14 + rax], ymm8
    VFMADD231PS ymm1, ymm13, [r14 + rax + 32], ymm8
    VFMADD231PS ymm2, ymm14, [r14 + rax + 64], ymm8
    VFMADD231PS ymm3, ymm15, [r14 + rax + 96], ymm8
    VFMADD231PS ymm4, ymm12, [r10 + rax], ymm8
    VFMADD231PS ymm5, ymm13, [r10 + rax + 32], ymm8
    VFMADD231PS ymm6, ymm14, [r10 + rax + 64], ymm8
    VFMADD231PS ymm7, ymm15, [r10 + rax + 96], ymm8
    add     rax, 128
    cmp     rax, rbp
    jb      .p_c
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmulss  xmm0, xmm0, [rsp + 16]
    vmovss  [r11 + rcx*4], xmm0
    vaddps  ymm4, ymm4, ymm5
    vaddps  ymm6, ymm6, ymm7
    vaddps  ymm4, ymm4, ymm6
    vextractf128 xmm5, ymm4, 1
    vaddps  xmm4, xmm4, xmm5
    vhaddps xmm4, xmm4, xmm4
    vhaddps xmm4, xmm4, xmm4
    vmulss  xmm4, xmm4, [rsp + 16]
    mov     rdx, [rsp + 48]
    vmovss  [rdx + rcx*4], xmm4
    add     r15, rbp
    inc     rcx
    jmp     .p_sc
.p_soft:
    mov     rdi, [rsp + 56]
    mov     rsi, [rsp + 8]
    inc     rsi
    call    softmax_avx2
    mov     rdi, [rsp + 48]
    mov     rsi, [rsp + 8]
    inc     rsi
    call    softmax_avx2
    mov     rax, [rsp + 40]
    imul    rax, rbp
    mov     r14, [rbx + CTX_BUF_ATT_OUT]
    add     r14, rax                    ; out of h; out of h + 1 = r14 + rbp
    mov     r11, [rsp + 56]
    mov     r10, [rsp + 48]
    add     r13, [rbx + CTX_KV_V_OFF]   ; offset of this V strip inside a block
    xor     r8d, r8d                    ; column byte offset
.p_vc:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    vxorps  ymm4, ymm4, ymm4
    vxorps  ymm5, ymm5, ymm5
    vxorps  ymm6, ymm6, ymm6
    vxorps  ymm7, ymm7, ymm7
    xor     ecx, ecx
.p_vt:
    test    ecx, KV_BLOCK_MASK
    jnz     .p_vt_same_blk
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     rdx, rcx
    shr     rdx, KV_BLOCK_SHIFT
    mov     r9, [rax + rdx*8]
    add     r9, r13
    add     r9, r8                      ; V ptr (this column) for first token of this block
.p_vt_same_blk:
    KV_PF_ADDR .p_vt_pf
    prefetcht0 [rsi + r8]
    prefetcht0 [rsi + r8 + 64]
.p_vt_pf:
    vbroadcastss ymm8, [r11 + rcx*4]
    vbroadcastss ymm9, [r10 + rcx*4]
    VFMADD231PS ymm0, ymm8, [r9], ymm10
    VFMADD231PS ymm1, ymm8, [r9 + 32], ymm10
    VFMADD231PS ymm2, ymm8, [r9 + 64], ymm10
    VFMADD231PS ymm3, ymm8, [r9 + 96], ymm10
    VFMADD231PS ymm4, ymm9, [r9], ymm10
    VFMADD231PS ymm5, ymm9, [r9 + 32], ymm10
    VFMADD231PS ymm6, ymm9, [r9 + 64], ymm10
    VFMADD231PS ymm7, ymm9, [r9 + 96], ymm10
    add     r9, rbp
    inc     rcx
    cmp     rcx, [rsp + 8]
    jbe     .p_vt
    vmovups [r14 + r8], ymm0
    vmovups [r14 + r8 + 32], ymm1
    vmovups [r14 + r8 + 64], ymm2
    vmovups [r14 + r8 + 96], ymm3
    lea     rdx, [r14 + rbp]
    vmovups [rdx + r8], ymm4
    vmovups [rdx + r8 + 32], ymm5
    vmovups [rdx + r8 + 64], ymm6
    vmovups [rdx + r8 + 96], ymm7
    add     r8, 128
    cmp     r8, rbp
    jb      .p_vc
    inc     r12
    jmp     .h_lp
%endif

.h_done:
%if SSE2
    add     rsp, 40
%else
    add     rsp, 72
%endif
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

section .rodata
%ifdef QWEN35
align 16
t_one:      dd 1.0
t_l2eps:    dd 1.0e-6
align 16
d_one:      dq 1.0
d_twenty:   dq 20.0
d_signmask: dq 0x8000000000000000, 0
%else
align 4
t_one: dd 1.0
%endif

; model_check messages
me_trunc:  db "error: model file is shorter than its header says (truncated or incomplete copy)", 10, 0
me_short:  db "error: model file is shorter than the 128-byte .asmbin header", 10, 0
me_tiedhead: db "error: model header sets both tied embeddings and an lm_head offset", 10, 0
me_lmhead: db "error: lm_head offset (header off_lm_head) is not 64-byte aligned or points into the header", 10, 0
me_nohead: db "error: model header has neither tied embeddings nor an lm_head", 10, 0
me_qknorm: db "error: model header lacks the QK-norm flag: not a Qwen3 .asmbin", 10, 0
me_ht:     db "error: tokenizer merge table is not 2^19 slots", 10, 0
me_zero:   db "error: model header has a zero dimension", 10, 0
me_layers: db "error: model has more than 255 layers", 10, 0
me_mul32:  db "error: dim and hidden_dim must be multiples of 32", 10, 0
me_hd:     db "error: head_dim must be a multiple of 32", 10, 0
me_gqa:    db "error: n_heads must be a multiple of n_kv_heads", 10, 0
%ifdef QWEN35
me_maxk:   db "error: dim, hidden_dim and n_heads*head_dim must be at most 32768", 10, 0
%else
me_maxk:   db "error: dim, hidden_dim and n_heads*head_dim must be at most 16384", 10, 0
%endif
me_vocab:  db "error: vocab_size is too small for the Qwen3 special tokens", 10, 0
me_stride: db "error: layer_stride is smaller than one layer's tensors", 10, 0
me_range:  db "error: a tensor in the model header lies outside the file", 10, 0
me_tokhdr: db "error: tokenizer section header lies outside the file", 10, 0
me_tok:    db "error: a tokenizer table lies outside the file", 10, 0
me_tokoffs: db "error: tokenizer token offsets descend or run past the token bytes", 10, 0
%ifdef QWEN35
me_short3: db "error: model file is shorter than the 256-byte .asmbin v3 header", 10, 0
me_flags:  db "error: model header has unknown bits in flags or flags2", 10, 0
me_rot:    db "error: rot_dim must be 0 or a multiple of 16 up to head_dim", 10, 0
me_tokid:  db "error: a chat token id or the argmax limit in the v3 header is outside the vocabulary", 10, 0
me_lin:    db "error: DeltaNet layers need Hv = r * Hk <= 64, Dk == Dv == 128 and conv kernel 4", 10, 0
me_ltab:   db "error: layer descriptor table lies outside the file", 10, 0
me_ltype:  db "error: unknown layer type in the descriptor table", 10, 0
me_lrange: db "error: a layer tensor in the descriptor table lies outside the file", 10, 0
me_qtype:  db "error: descriptor weight types need flags2 EXT_QUANT, Q8_0 or Q4_0 on slots 2..5, and K a multiple of 64", 10, 0
%else
me_q4flag: db "error: Q4 flags are not valid on a v1/v2 .asmbin", 10, 0
me_q4:     db "error: Q4 version, mask or block size is invalid", 10, 0
lmh_imp_min: dd 0x2EDBE6FF            ; 1e-10f
me_q4khead: db "error: Q4_K LM head needs a Q8_0 embedding and dim % 256 == 0", 10, 0
me_q4embed: db "error: Q4 embedding / LM head flag is only valid when embeddings are tied", 10, 0
%if FAST_Q8 == 0
me_q4_fast: db "error: v4 Q4 models require FAST_Q8=1", 10, 0
%elif SSE2
me_q4k_isa: db "error: Q4_K requires the AVX2 build; SSE2 supports Q4_0", 10, 0
%elif AVX1
me_q4k_isa: db "error: Q4_K requires the AVX2 build; AVX1 supports Q4_0", 10, 0
%endif
me_q1flags: db "error: invalid Q1_0 version, flags or Q4 mask (requires v4 with FP16 scales)", 10, 0
%ifdef Q1_CPU
me_q1k:     db "error: Q1_0 requires dim, hidden_dim and n_heads*head_dim to be multiples of 128", 10, 0
me_q1align: db "error: Q1_0 layer offset and stride must be 64-byte aligned", 10, 0
%else
me_q1build: db "error: Q1_0 requires the Linux AVX2 FAST_Q8=1 build", 10, 0
%endif
%endif

section .bss
%ifndef QWEN35
%if LMH_REQUANT
alignb 32
g_lmh_imp:   resd MODEL_MAX_K           ; LM-head importance, transposed (lmhead_select)
%endif
%endif
alignb 64
g_ctx: resb CTX_SIZE
alignb 8
g_model_err: resq 1                    ; message of the last model_init -5
g_kv_free_head:   resq 1               ; free-list head (0 = empty)
g_kv_pool_blocks: resq 1               ; blocks ever carved from the arena
g_kv_free_blocks: resq 1               ; blocks currently on the free list
bb_n:  resq 1                           ; tokens in the current batched forward
g_prefill_batch: resd 1                 ; prefill chunk size: 0 = PREFILL_BATCH_MAX, 1 = per token
%if SSE2 == 0
ga_pair: resq 1                        ; gqa_attn_range items are pairs of heads
%endif
%ifdef QWEN35
alignb 64
g_dn_job: resq 8                  ; deltanet_layer -> deltanet_heads_range job parameters
%endif
