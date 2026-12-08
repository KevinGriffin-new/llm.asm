; ============================================================================
; tokenizer.asm — Pure x86-64 BPE Encoder, UTF-8 Decoder & Qwen3 Chat Template
;
; Uses the pre-built Fibonacci-hashed open-addressing merge table directly
; from the mmap'd .asmbin file (zero heap allocations, zero libc).
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern g_ctx
extern sys_write_all
extern str_len

section .text

global tok_encode_bpe
global tok_build_chat_prompt
global tok_build_chat_prompt_sys
global tok_write_stdout
%ifndef BARE_METAL
global g_tok_pretok
extern pretok_next
%endif

; ----------------------------------------------------------------------------
; uint64 tok_encode_bpe(const uint8 *text, uint64 len, uint32 *out_toks, uint64 max_toks)
; rdi = text, rsi = len, rdx = out_toks, rcx = max_toks -> rax = n_tokens
; Default: the whole text is one piece. With --pretok (g_tok_pretok != 0) the
; text is first cut into the pieces of the reference tokenizer's regex
; pre-tokenizer (pretok.asm) and each piece is encoded by itself, so merges do
; not cross a piece. The bare-metal kernel has no pre-tokenizer.
; All of the text or nothing: rax = TOK_TOO_LONG (-1) when its tokens do not
; fit in max_toks.
; ----------------------------------------------------------------------------
tok_encode_bpe:
%ifndef BARE_METAL
    cmp     qword [rel g_tok_pretok], 0
    je      tok_bpe_piece
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi                    ; text
    mov     rbp, rsi                    ; bytes left
    mov     r12, rdx                    ; out_toks
    mov     r13, rcx                    ; max_toks
    xor     r14d, r14d                  ; tokens so far
.pt_lp:
    test    rbp, rbp
    jz      .pt_done
    mov     rdi, rbx
    mov     rsi, rbp
    call    pretok_next
    mov     r15, rax                    ; bytes of the piece
    mov     rdi, rbx
    mov     rsi, r15
    lea     rdx, [r12 + r14*4]
    mov     rcx, r13
    sub     rcx, r14                    ; room left (0 when full: any piece is too long)
    call    tok_bpe_piece
    test    rax, rax
    js      .pt_long
    add     r14, rax
    add     rbx, r15
    sub     rbp, r15
    jmp     .pt_lp
.pt_long:
    mov     r14, rax                    ; TOK_TOO_LONG
.pt_done:
    mov     rax, r14
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; Byte-level BPE of one piece: same arguments and result as tok_encode_bpe.
; The merges start from one token per byte, in out_toks when the piece has no
; more bytes than max_toks. A longer piece is merged by the same loop in an
; anonymous mapping with a slot per byte, and its tokens are copied to out_toks
; if they fit: the same ids as with room for every byte, since the merges never
; look at the room. TOK_TOO_LONG when they do not fit, when the piece has more
; than TOK_WORK_SLOTS bytes or when the mapping fails. Raw syscalls, because
; tokenizer.o is also linked into hosts without syscalls.o; none of those
; passes less room than bytes.
tok_bpe_piece:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    mov     qword [rsp], 0              ; the mapping, 0: merged in out_toks
    mov     [rsp + 8], rdx              ; out_toks
    mov     [rsp + 16], rcx             ; max_toks
    mov     [rsp + 24], rdi             ; text
    mov     [rsp + 32], rsi             ; len

    test    rsi, rsi
    jz      .ret_zero
    mov     r15, rdx                    ; tokens: out_toks
    cmp     rsi, rcx
    jbe     .len_ok
%ifdef BARE_METAL
    mov     rsi, rcx                    ; the kernel's lines (1 KiB) never get here
    test    rsi, rsi
    jz      .ret_zero
%else
    cmp     rsi, TOK_WORK_SLOTS
    ja      .too_long
    xor     edi, edi                    ; mmap(0, len * 4, RW, PRIVATE | ANON, -1, 0)
    shl     rsi, 2
    mov     edx, 3
    mov     r10d, 0x22
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, 9
    syscall
    cmp     rax, -4095
    jae     .too_long
    mov     [rsp], rax
    mov     r15, rax                    ; tokens: the mapping
    mov     rdi, [rsp + 24]
    mov     rsi, [rsp + 32]
%endif
.len_ok:
    lea     r12, [rel g_ctx]
    mov     r8,  [r12 + CTX_B2T_PTR]    ; uint32 byte_to_tok[256]
    mov     r13, [r12 + CTX_HT_PTR]     ; MergeEntry[524288]
    mov     r14, [r12 + CTX_HT_MASK]    ; 524287
    mov     rbx, rsi                    ; n = len

    ; Step 1: map each raw UTF-8 byte -> single-byte base token ID
    xor     eax, eax
.map_lp:
    cmp     rax, rbx
    jae     .bpe_loop
    movzx   ecx, byte [rdi + rax]
    mov     ecx, [r8 + rcx*4]
    mov     [r15 + rax*4], ecx
    inc     rax
    jmp     .map_lp

    ; Step 2: Greedy lowest-rank BPE merge loop
.bpe_loop:
    cmp     rbx, 2
    jb      .done

    mov     ebp, HT_EMPTY_RANK          ; best_rank = 0xFFFFFFFF
    mov     r9, -1                      ; best_idx = -1
    xor     r10d, r10d                  ; best_merged = 0

    lea     r11, [rbx - 1]              ; limit = n - 1
    xor     ecx, ecx                    ; i = 0
    mov     rsi, FIB_MULT_64            ; Fibonacci multiplier
.scan_lp:
    cmp     rcx, r11
    jae     .scan_done

    ; key = ((uint64)toks[i] << 32) | toks[i + 1]
    mov     eax, [r15 + rcx*4]
    shl     rax, 32
    mov     edx, [r15 + rcx*4 + 4]
    or      rax, rdx                    ; rax = key

    ; slot = (key * FIB_MULT_64) >> 45
    mov     rdx, rax
    imul    rdx, rsi
    shr     rdx, HT_SHIFT

.probe_lp:
    mov     rdi, rdx
    shl     rdi, 4                      ; slot * 16 bytes
    mov     r8d, [r13 + rdi + HT_RANK]
    cmp     r8d, HT_EMPTY_RANK
    je      .scan_next                  ; empty slot -> pair not in merge table
    cmp     [r13 + rdi + HT_KEY], rax
    je      .found_pair
    inc     rdx
    and     rdx, r14                    ; (slot + 1) & ht_mask
    jmp     .probe_lp

.found_pair:
    cmp     r8d, ebp                    ; rank < best_rank?
    jae     .scan_next
    mov     ebp, r8d
    mov     r9, rcx
    mov     r10d, [r13 + rdi + HT_MERGED]

.scan_next:
    inc     rcx
    jmp     .scan_lp

.scan_done:
    cmp     r9, 0
    jl      .done                       ; no mergeable pair found!

    ; Apply best merge: toks[best_idx] = best_merged, shift tail left by 1
    mov     [r15 + r9*4], r10d
    lea     rcx, [r9 + 1]
    lea     rdx, [rbx - 1]
.shift_lp:
    cmp     rcx, rdx
    jae     .shift_done
    mov     eax, [r15 + rcx*4 + 4]
    mov     [r15 + rcx*4], eax
    inc     rcx
    jmp     .shift_lp
.shift_done:
    dec     rbx
    jmp     .bpe_loop

.ret_zero:
    xor     eax, eax
    jmp     .exit
.done:
    mov     rax, rbx
%ifndef BARE_METAL
    cmp     qword [rsp], 0
    je      .exit
    mov     r12, TOK_TOO_LONG
    cmp     rax, [rsp + 16]
    ja      .unmap
    mov     r12, rax
    mov     rdi, [rsp + 8]              ; the mapping -> out_toks
    mov     rsi, r15
    mov     rcx, rax
    rep     movsd
.unmap:
    mov     rdi, [rsp]                  ; munmap(mapping, len * 4)
    mov     rsi, [rsp + 32]
    shl     rsi, 2
    mov     eax, 11
    syscall
    mov     rax, r12
    jmp     .exit
.too_long:
    mov     rax, TOK_TOO_LONG
%endif
.exit:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 tok_build_chat_prompt(const char *prompt, uint32 *out_toks,
;                              uint64 max_toks, int raw_mode, int think_mode)
; rdi = prompt, rsi = out_toks, rdx = max_toks, rcx = raw_mode, r8 = think_mode
; Returns total number of tokens written to out_toks, or TOK_TOO_LONG (-1)
; when the prompt does not fit.
;
; tok_build_chat_prompt_sys: same, plus r9 = system prompt (0 or "" = none) for
; a leading <|im_start|>system turn. Ignored in QWEN35 builds. TOK_TOO_LONG
; also when the system prompt does not fit.
; ----------------------------------------------------------------------------
tok_build_chat_prompt:
    xor     r9d, r9d                    ; no system prompt; fall through
tok_build_chat_prompt_sys:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes -> 16B aligned
    sub     rsp, 32                     ; [rsp]=system [rsp+8]=think [rsp+16]=prompt len

    mov     r12, rdi                    ; prompt
    mov     r13, rsi                    ; out_toks
    mov     r14, rdx                    ; max_toks
    mov     r15, rcx                    ; raw_mode
    mov     [rsp + 8], r8               ; think_mode
    mov     [rsp], r9                   ; system

    mov     rdi, r12
    call    str_len                     ; rax = prompt byte length

    test    r15, r15
    jz      .chat_mode

    ; Raw mode: encode prompt directly without chat tags
    mov     rdi, r12
    mov     rsi, rax
    mov     rdx, r13
    mov     rcx, r14
    call    tok_encode_bpe
    jmp     .done

.chat_mode:
    xor     ebx, ebx                    ; rbx = tokens written so far
%ifdef QWEN35
    ; Template ids come from g_ctx (header-driven; Qwen3 legacy ids when the header fields are 0)
    lea     r15, [rel g_ctx]            ; raw_mode no longer needed
%else
    ; Optional system turn: <|im_start|> system \n {system} <|im_end|> \n
    mov     r9, [rsp]
    test    r9, r9
    jz      .user_turn
    cmp     byte [r9], 0
    je      .user_turn
    mov     [rsp + 16], rax             ; save user prompt byte length
    mov     dword [r13 + 0], TOK_IM_START
    mov     dword [r13 + 4], TOK_SYSTEM
    mov     dword [r13 + 8], TOK_NL
    mov     rdi, r9
    call    str_len
    mov     rdi, [rsp]
    mov     rsi, rax
    lea     rdx, [r13 + 12]
    lea     rcx, [r14 - 24]             ; room for the 5 system tags + user tags
    call    tok_encode_bpe
    test    rax, rax
    js      .done                       ; TOK_TOO_LONG
    lea     rbx, [rax + 3]
    mov     dword [r13 + rbx*4 + 0], TOK_IM_END
    mov     dword [r13 + rbx*4 + 4], TOK_NL
    add     rbx, 2
    mov     rax, [rsp + 16]             ; restore user prompt length
.user_turn:
%endif
    ; Prefix: <|im_start|> user \n  (3 tokens)
%ifdef QWEN35
    mov     edx, [r15 + CTX_TOK_IM_START]
    mov     [r13 + 0], edx
    mov     edx, [r15 + CTX_TOK_USER]
    mov     [r13 + 4], edx
    mov     edx, [r15 + CTX_TOK_NL]
    mov     [r13 + 8], edx
%else
    mov     dword [r13 + rbx*4 + 0], TOK_IM_START
    mov     dword [r13 + rbx*4 + 4], TOK_USER
    mov     dword [r13 + rbx*4 + 8], TOK_NL
%endif

    ; Encode user message after the 3-token prefix
    mov     rdi, r12
    mov     rsi, rax
    lea     rdx, [r13 + rbx*4 + 12]
    mov     rcx, r14
    sub     rcx, rbx
    sub     rcx, 16
    call    tok_encode_bpe
    test    rax, rax
    js      .done                       ; TOK_TOO_LONG
    lea     rcx, [rax + rbx + 3]        ; current count

    ; Suffix: <|im_end|> \n <|im_start|> assistant \n (5 tokens)
%ifdef QWEN35
    mov     edx, [r15 + CTX_TOK_IM_END]
    mov     [r13 + rcx*4 + 0], edx
    mov     edx, [r15 + CTX_TOK_NL]
    mov     [r13 + rcx*4 + 4], edx
    mov     edx, [r15 + CTX_TOK_IM_START]
    mov     [r13 + rcx*4 + 8], edx
    mov     edx, [r15 + CTX_TOK_ASSISTANT]
    mov     [r13 + rcx*4 + 12], edx
    mov     edx, [r15 + CTX_TOK_NL]
    mov     [r13 + rcx*4 + 16], edx
%else
    mov     dword [r13 + rcx*4 + 0],  TOK_IM_END
    mov     dword [r13 + rcx*4 + 4],  TOK_NL
    mov     dword [r13 + rcx*4 + 8],  TOK_IM_START
    mov     dword [r13 + rcx*4 + 12], TOK_ASSISTANT
    mov     dword [r13 + rcx*4 + 16], TOK_NL
%endif
    add     rcx, 5

%ifdef QWEN35
    ; think_mode == 0: empty think block <think>\n\n</think>\n\n (4 tokens), both families.
    ; think_mode == 1: Qwen3.5 appends "<think>\n" (2 tokens); Qwen3 appends nothing.
%else
    ; If think_mode == 0, append empty think block: <think>\n\n</think>\n\n (4 tokens)
%endif
    cmp     qword [rsp + 8], 0          ; think_mode
%ifdef QWEN35
    jnz     .think_on
    mov     edx, [r15 + CTX_TOK_THINK_START]
    mov     [r13 + rcx*4 + 0], edx
    mov     edx, [r15 + CTX_TOK_NL2]
    mov     [r13 + rcx*4 + 4], edx
    mov     edx, [r15 + CTX_TOK_THINK_END]
    mov     [r13 + rcx*4 + 8], edx
    mov     edx, [r15 + CTX_TOK_NL2]
    mov     [r13 + rcx*4 + 12], edx
%else
    jnz     .ret_cnt
    mov     dword [r13 + rcx*4 + 0],  TOK_THINK_START
    mov     dword [r13 + rcx*4 + 4],  TOK_NL2
    mov     dword [r13 + rcx*4 + 8],  TOK_THINK_END
    mov     dword [r13 + rcx*4 + 12], TOK_NL2
%endif
    add     rcx, 4
%ifdef QWEN35
    jmp     .ret_cnt
.think_on:
    cmp     qword [r15 + CTX_TPL_THINK_NL], 0
    je      .ret_cnt
    mov     edx, [r15 + CTX_TOK_THINK_START]
    mov     [r13 + rcx*4 + 0], edx
    mov     edx, [r15 + CTX_TOK_NL]
    mov     [r13 + rcx*4 + 4], edx
    add     rcx, 2
%endif

.ret_cnt:
    mov     rax, rcx
.done:
    add     rsp, 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void tok_write_stdout(uint32 token_id)
; rdi = token_id -> writes raw UTF-8 token bytes directly to stdout (fd=1).
; ----------------------------------------------------------------------------
tok_write_stdout:
    lea     rax, [rel g_ctx]
    cmp     rdi, [rax + CTX_VOCAB_SIZE]
    jae     .ret
    mov     rcx, [rax + CTX_TOK_OFFS_PTR]
    mov     edx, [rcx + rdi*4]          ; start offset
    mov     r8d, [rcx + rdi*4 + 4]      ; end offset
    sub     r8, rdx                     ; byte length
    jz      .ret
    mov     rsi, [rax + CTX_TOK_BYTES_PTR]
    add     rsi, rdx                    ; buf ptr
    mov     edi, 1                      ; stdout
    mov     rdx, r8                     ; len
    jmp     sys_write_all               ; tail call!
.ret:
    ret

%ifndef BARE_METAL
section .bss
alignb 8
g_tok_pretok:   resq 1                  ; 1 = --pretok (default 0)
%endif
