; ============================================================================
; main.asm — Pure x86-64 Linux ELF entrypoint (_start), CLI & Generation Loop
;
; Zero libc, zero libm, zero dynamic libraries.
; Build: nasm -f elf64 + ld --gc-sections -s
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

extern g_ctx
extern sys_openat_wr
extern sys_close
extern sys_write_all
extern sys_clock_ns
extern sys_exit_group
extern str_len
extern str_eq
extern parse_u64
extern parse_f32
extern write_cstr
extern write_u64
extern write_f64_2dp

extern argmax_f32
extern sample_top_p
extern tp_init
extern tp_shutdown
extern tok_build_chat_prompt
extern g_tok_pretok
extern tok_write_stdout
extern model_init
%ifndef QWEN35
extern lmhead_select
%endif
extern g_model_err
extern model_free
extern transformer_forward
extern transformer_prefill
extern g_prefill_batch

; CPUID.1:ECX bits the build needs; OSXSAVE(27) and AVX(28) in both builds
%if AVX1
CPU_NEED_ECX equ 0x18080200             ; SSSE3(9) | SSE4.1(19) | OSXSAVE(27) | AVX(28)
%else
CPU_NEED_ECX equ 0x38001000             ; FMA(12) | OSXSAVE(27) | AVX(28) | F16C(29)
%endif

%define CHAT_LINE_CAP 65536
%define STDIN_BUF_SIZE 4096

section .text

global _start

_start:
    ; Linux x86-64 initial stack: [rsp] = argc, [rsp+8] = argv[0], ...
    mov     r12, [rsp]                  ; argc
    lea     r13, [rsp + 8]              ; argv
    and     rsp, -16                    ; 16-byte align stack for all calls

    ; SSE2=1 needs only the x86-64 baseline (SSE2 is architectural): no check
%if SSE2 == 0
    ; Require the build's instruction sets with YMM state enabled by the OS
    ;   default: AVX2 + FMA + F16C      AVX1=1: AVX + SSSE3 + SSE4.1
    xor     eax, eax
    cpuid
%if AVX1
    test    eax, eax                    ; leaf 1 needed
    jz      .err_cpu
%else
    cmp     eax, 7                      ; leaf 7 needed for AVX2
    jb      .err_cpu
%endif
    mov     eax, 1
    cpuid
    and     ecx, CPU_NEED_ECX
    cmp     ecx, CPU_NEED_ECX
    jne     .err_cpu
    xor     ecx, ecx
    xgetbv                              ; XCR0: SSE(1) | AVX(2) state
    and     eax, 6
    cmp     eax, 6
    jne     .err_cpu
%if AVX1 == 0
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    test    ebx, 0x20                   ; AVX2(5)
    jz      .err_cpu
%endif
%endif ; SSE2 == 0

    ; Initialize default CLI options
    mov     qword [rel opt_model], 0
    lea     rax, [rel def_prompt]
    mov     [rel opt_prompt], rax
    mov     qword [rel opt_max_tok], 128
    mov     qword [rel opt_threads], 0  ; 0 = auto-detect available CPUs
    mov     qword [rel opt_ctx_len], 2048
    mov     dword [rel opt_think], 0
    mov     dword [rel opt_raw], 0
    mov     dword [rel opt_chat], 0
    mov     dword [rel opt_has_prompt], 0
    mov     dword [rel opt_print_toks], 0
    mov     qword [rel g_chat_pos], 0
    mov     qword [rel opt_tokens_csv], 0
    mov     qword [rel opt_dump_logits], 0
    mov     dword [rel opt_temp], 0     ; 0.0f = greedy argmax
    mov     eax, 0x3F733333             ; 0.95f
    mov     [rel opt_topp], eax
    mov     qword [rel opt_rng], 42

    ; Parse argv[1 .. argc-1]
    mov     rbx, 1
.arg_lp:
    cmp     rbx, r12
    jae     .args_done

    mov     r14, [r13 + rbx*8]          ; arg = argv[rbx]

    ; -m <model_path>
    mov     rdi, r14
    lea     rsi, [rel flg_m]
    call    str_eq
    test    eax, eax
    jz      .chk_p
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_model], rax
    jmp     .arg_next

.chk_p:
    mov     rdi, r14
    lea     rsi, [rel flg_p]
    call    str_eq
    test    eax, eax
    jz      .chk_n
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_prompt], rax
    mov     dword [rel opt_has_prompt], 1
    jmp     .arg_next

.chk_n:
    mov     rdi, r14
    lea     rsi, [rel flg_n]
    call    str_eq
    test    eax, eax
    jz      .chk_t
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     ecx, MAX_GEN_TOKENS         ; capacity of CTX_BUF_GEN
    cmp     rax, rcx
    cmova   rax, rcx
    mov     [rel opt_max_tok], rax
    jmp     .arg_next

.chk_t:
    mov     rdi, r14
    lea     rsi, [rel flg_t]
    call    str_eq
    test    eax, eax
    jz      .chk_c
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel opt_threads], rax
    jmp     .arg_next

.chk_c:
    mov     rdi, r14
    lea     rsi, [rel flg_c]
    call    str_eq
    test    eax, eax
    jz      .chk_think
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel opt_ctx_len], rax
    jmp     .arg_next

.chk_think:
    mov     rdi, r14
    lea     rsi, [rel flg_think]
    call    str_eq
    test    eax, eax
    jz      .chk_raw
    mov     dword [rel opt_think], 1
    jmp     .arg_next

.chk_raw:
    mov     rdi, r14
    lea     rsi, [rel flg_raw]
    call    str_eq
    test    eax, eax
    jz      .chk_tokens
    mov     dword [rel opt_raw], 1
    jmp     .arg_next

.chk_tokens:
    mov     rdi, r14
    lea     rsi, [rel flg_tokens]
    call    str_eq
    test    eax, eax
    jz      .chk_temp
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_tokens_csv], rax
    jmp     .arg_next

.chk_temp:
    mov     rdi, r14
    lea     rsi, [rel flg_temp]
    call    str_eq
    test    eax, eax
    jz      .chk_topp
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_f32
    vmovss  [rel opt_temp], xmm0
    jmp     .arg_next

.chk_topp:
    mov     rdi, r14
    lea     rsi, [rel flg_topp]
    call    str_eq
    test    eax, eax
    jz      .chk_seed
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_f32
    vmovss  [rel opt_topp], xmm0
    jmp     .arg_next

.chk_seed:
    mov     rdi, r14
    lea     rsi, [rel flg_seed]
    call    str_eq
    test    eax, eax
    jz      .chk_dump
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    test    rax, rax
    jnz     .store_seed
    mov     rax, 1                      ; xorshift64* state must be non-zero
.store_seed:
    mov     [rel opt_rng], rax
    jmp     .arg_next

.chk_dump:
    mov     rdi, r14
    lea     rsi, [rel flg_dump_all]
    call    str_eq
    test    eax, eax
    jz      .chk_dump1
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_dump_all], rax
    jmp     .arg_next

.chk_dump1:
    mov     rdi, r14
    lea     rsi, [rel flg_dump]
    call    str_eq
    test    eax, eax
    jz      .chk_ptoks
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_dump_logits], rax
    jmp     .arg_next

.chk_ptoks:
    mov     rdi, r14
    lea     rsi, [rel flg_ptoks]
    call    str_eq
    test    eax, eax
    jz      .chk_chat
    mov     dword [rel opt_print_toks], 1
    jmp     .arg_next

.chk_chat:
    mov     rdi, r14
    lea     rsi, [rel flg_chat]
    call    str_eq
    test    eax, eax
    jz      .chk_pretok
    mov     dword [rel opt_chat], 1
    jmp     .arg_next

.chk_pretok:
    mov     rdi, r14
    lea     rsi, [rel flg_pretok]
    call    str_eq
    test    eax, eax
    jz      .chk_nobatch
    mov     qword [rel g_tok_pretok], 1
    jmp     .arg_next

.chk_nobatch:
    mov     rdi, r14
    lea     rsi, [rel flg_nobatch]
    call    str_eq
    test    eax, eax
    jz      .chk_lmhead
    mov     dword [rel g_prefill_batch], 1   ; per token
    jmp     .arg_next

.chk_lmhead:
    mov     rdi, r14
    lea     rsi, [rel flg_lmhead]
    call    str_eq
    test    eax, eax
    jz      .chk_dumphead
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_lmhead], rax
    jmp     .arg_next

.chk_dumphead:                          ; --dump-lm-head <path> (tests: the head bytes in use)
    mov     rdi, r14
    lea     rsi, [rel flg_dumphead]
    call    str_eq
    test    eax, eax
    jz      .chk_help
    inc     rbx
    cmp     rbx, r12
    jae     .err_missing_value
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_dumphead], rax
    jmp     .arg_next

.chk_help:
    mov     rdi, r14
    lea     rsi, [rel flg_h]
    call    str_eq
    test    eax, eax
    jnz     .help
    mov     rdi, r14
    lea     rsi, [rel flg_help]
    call    str_eq
    test    eax, eax
    jnz     .help
    lea     rsi, [rel msg_err_operand]
    cmp     byte [r14], '-'
    jne     .err_arg
    lea     rsi, [rel msg_err_option]
    jmp     .err_arg

.arg_next:
    inc     rbx
    jmp     .arg_lp

.args_done:
    mov     rdi, [rel opt_model]
    test    rdi, rdi
    jz      .usage

    ; Load & mmap model
    mov     rsi, [rel opt_ctx_len]
    call    model_init
    test    rax, rax
    js      .err_model

    ; Start thread pool
    mov     rdi, [rel opt_threads]
    call    tp_init
    mov     [rel opt_threads], rax

    ; --lm-head q8|q4k (a Q4_K head is rebuilt from the Q8_0 one unless the file has it)
    mov     r14, [rel opt_lmhead]
    test    r14, r14
    jz      .lmh_done
%ifdef QWEN35
    jmp     .err_lmhead
%else
    mov     rdi, r14
    lea     rsi, [rel s_lmh_q8]
    call    str_eq
    xor     ebx, ebx
    test    eax, eax
    jnz     .lmh_sel
    mov     rdi, r14
    lea     rsi, [rel s_lmh_q4k]
    call    str_eq
    mov     ebx, 2
    test    eax, eax
    jz      .err_lmhead
.lmh_sel:
    call    sys_clock_ns
    mov     r15, rax
    mov     edi, ebx
    call    lmhead_select
    test    rax, rax
    js      .err_lmhead
    call    sys_clock_ns
    sub     rax, r15
    xor     edx, edx
    mov     ecx, 1000000
    div     rcx
    mov     r15, rax
    mov     edi, 2
    lea     rsi, [rel msg_lmh_q8]
    test    ebx, ebx
    jz      .lmh_msg
    lea     rsi, [rel msg_lmh_q4k]
.lmh_msg:
    call    write_cstr
    mov     edi, 2
    mov     rsi, r15
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_lmh_ms]
    call    write_cstr
%endif
.lmh_done:
%ifndef QWEN35
    mov     rdi, [rel opt_dumphead]
    test    rdi, rdi
    jz      .dh_done
    call    sys_openat_wr
    test    rax, rax
    js      .dh_done
    mov     r15, rax
    lea     rbx, [rel g_ctx]
    mov     rax, [rbx + CTX_DIM]
    mov     rdx, rax
    shr     rdx, 4                      ; fp16 scales
    cmp     dword [rbx + CTX_HEAD_WTYPE], 0
    je      .dh_q8
    shr     rax, 1                      ; Q4 codes
.dh_q8:
    add     rdx, rax
    imul    rdx, [rbx + CTX_VOCAB_SIZE]
    mov     edi, r15d
    mov     rsi, [rbx + CTX_LMHEAD_PTR]
    call    sys_write_all
    mov     rdi, r15
    call    sys_close
.dh_done:
%endif

    lea     rbp, [rel g_ctx]
    cmp     dword [rel opt_chat], 0
    jne     .enter_chat

    ; ========================================================================
    ; SINGLE-SHOT MODE (100% identical to original behavior)
    ; ========================================================================
    mov     rax, [rel opt_tokens_csv]
    test    rax, rax
    jnz     .parse_csv_toks

    mov     rdi, [rel opt_prompt]
    call    .encode_prompt
    test    rax, rax
    js      .err_prompt_long            ; TOK_TOO_LONG
    mov     r12, rax                    ; r12 = n_prompt
    jmp     .have_prompt

.parse_csv_toks:
    mov     rsi, rax                    ; csv string ptr
    mov     rdi, [rbp + CTX_BUF_PROMPT]
    xor     r12d, r12d                  ; count
.csv_lp:
    cmp     byte [rsi], 0
    je      .have_prompt
    cmp     r12, MAX_PROMPT_TOKENS
    jae     .have_prompt
    xor     eax, eax
.csv_num:
    movzx   edx, byte [rsi]
    sub     edx, '0'
    cmp     edx, 9
    ja      .csv_sep
    imul    rax, rax, 10
    add     rax, rdx
    inc     rsi
    jmp     .csv_num
.csv_sep:
    cmp     rax, [rbp + CTX_VOCAB_SIZE]  ; reject ids past n_vocab (was OOB read)
    jb      .csv_store
    mov     [rel bad_tok], rax
    jmp     .err_token_range
.csv_store:
    mov     [rdi + r12*4], eax
    inc     r12
    cmp     byte [rsi], ','
    jne     .csv_chk_end
    inc     rsi
    jmp     .csv_lp
.csv_chk_end:
    cmp     byte [rsi], 0
    je      .have_prompt
    inc     rsi
    jmp     .csv_lp

.have_prompt:
    test    r12, r12
    jz      .err_prompt
    mov     rdi, r12
    call    run_tokens
    jmp     .shutdown

    ; ========================================================================
    ; INTERACTIVE MULTI-TURN CHAT MODE (--chat, zero-libc raw stdin/stdout)
    ; ========================================================================
.enter_chat:
    mov     edi, 2
    lea     rsi, [rel msg_chat_help]
    call    write_cstr

    ; If user also passed -p "...", run it as Turn 1 and keep its KV-cache
    cmp     dword [rel opt_has_prompt], 0
    je      .chat_loop
    mov     rdi, [rel opt_prompt]
    call    .encode_prompt
    test    rax, rax
    jz      .chat_loop
    cmp     rax, [rbp + CTX_MAX_SEQ]
    ja      .err_prompt_long
    jmp     .chat_run

.chat_loop:
    mov     edi, 2
    lea     rsi, [rel msg_chat_prompt]
    call    write_cstr

    lea     rdi, [rel g_line_buf]
    mov     esi, CHAT_LINE_CAP
    call    read_stdin_line
    cmp     rax, -2
    je      .bad_line
    test    rax, rax
    js      .shutdown                   ; EOF / Ctrl-D

    ; Trim leading spaces/tabs
    lea     r12, [rel g_line_buf]
.trim_lead:
    mov     al, [r12]
    cmp     al, ' '
    je      .adv_lead
    cmp     al, 9
    je      .adv_lead
    jmp     .trim_tail
.adv_lead:
    inc     r12
    jmp     .trim_lead

.trim_tail:
    mov     rdi, r12
    call    str_len
    test    rax, rax
    jz      .chat_loop                  ; empty line
    lea     rcx, [r12 + rax - 1]
.tt_lp:
    cmp     rcx, r12
    jb      .chk_chat_cmd
    mov     al, [rcx]
    cmp     al, ' '
    je      .tt_chop
    cmp     al, 9
    je      .tt_chop
    jmp     .chk_chat_cmd
.tt_chop:
    mov     byte [rcx], 0
    dec     rcx
    jmp     .tt_lp

.chk_chat_cmd:
    ; /quit, /exit, exit
    mov     rdi, r12
    lea     rsi, [rel cmd_quit]
    call    str_eq
    test    eax, eax
    jnz     .shutdown

    mov     rdi, r12
    lea     rsi, [rel cmd_exit_slash]
    call    str_eq
    test    eax, eax
    jnz     .shutdown

    mov     rdi, r12
    lea     rsi, [rel cmd_exit]
    call    str_eq
    test    eax, eax
    jnz     .shutdown

    ; /clear, /new, /reset
    mov     rdi, r12
    lea     rsi, [rel cmd_clear]
    call    str_eq
    test    eax, eax
    jnz     .do_clear

    mov     rdi, r12
    lea     rsi, [rel cmd_new]
    call    str_eq
    test    eax, eax
    jnz     .do_clear

    mov     rdi, r12
    lea     rsi, [rel cmd_reset]
    call    str_eq
    test    eax, eax
    jnz     .do_clear

    ; /think
    mov     rdi, r12
    lea     rsi, [rel cmd_think]
    call    str_eq
    test    eax, eax
    jz      .chk_cmd_nothink
    mov     dword [rel opt_think], 1
    mov     edi, 2
    lea     rsi, [rel msg_think_on]
    call    write_cstr
    jmp     .chat_loop

.chk_cmd_nothink:
    mov     rdi, r12
    lea     rsi, [rel cmd_nothink]
    call    str_eq
    test    eax, eax
    jz      .chat_infer
    mov     dword [rel opt_think], 0
    mov     edi, 2
    lea     rsi, [rel msg_think_off]
    call    write_cstr
    jmp     .chat_loop

.do_clear:
    mov     qword [rel g_chat_pos], 0
    mov     edi, 2
    lea     rsi, [rel msg_chat_cleared]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rbp + CTX_MAX_SEQ]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_close_nl]
    call    write_cstr
    jmp     .chat_loop

; rdi = NUL-terminated prompt, returns count or TOK_TOO_LONG
.encode_prompt:
    mov     rsi, [rbp + CTX_BUF_PROMPT]
    mov     rdx, MAX_PROMPT_TOKENS
    mov     ecx, [rel opt_raw]
    mov     r8d, [rel opt_think]
    jmp     tok_build_chat_prompt

.chat_infer:
    mov     rdi, r12
    call    .encode_prompt
    test    rax, rax
    jz      .chat_loop
    cmp     rax, [rbp + CTX_MAX_SEQ]
    ja      .chat_long                  ; includes TOK_TOO_LONG
.chat_run:
    mov     rdi, rax
    call    run_tokens
    jmp     .chat_loop
.bad_line:
    lea     rsi, [rel msg_err_line]
    jmp     .chat_error
.chat_long:
    lea     rsi, [rel msg_err_prompt_long]
.chat_error:
    mov     edi, 2
    call    write_cstr
    jmp     .chat_loop

.shutdown:
    call    tp_shutdown
    call    model_free
    xor     edi, edi
    call    sys_exit_group

.err_missing_value:
    lea     rsi, [rel msg_err_missing_value]
.err_arg:
    mov     edi, 2
    call    write_cstr
    mov     edi, 2
    mov     rsi, r14
    call    write_cstr
    mov     edi, 2
    lea     rsi, [rel msg_nl]
    mov     edx, 1
    call    sys_write_all
.usage:
    mov     edi, 2
    lea     rsi, [rel msg_usage]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

.help:
    mov     edi, 1
    lea     rsi, [rel msg_usage]
    call    write_cstr
    xor     edi, edi
    call    sys_exit_group

.err_lmhead:
    mov     edi, 2
    lea     rsi, [rel msg_err_lmhead]
    call    write_cstr
    mov     edi, 2
    call    sys_exit_group

.err_model:
    mov     edi, 2
    lea     rsi, [rel msg_err_model]
    cmp     rax, -5                     ; unsupported shape: model_check's own line
    jne     .err_model_msg
    mov     rsi, [rel g_model_err]
.err_model_msg:
    call    write_cstr
    mov     edi, 2
    call    sys_exit_group

.err_prompt:
    mov     edi, 2
    lea     rsi, [rel msg_err_prompt]
    call    write_cstr
    mov     edi, 3
    call    sys_exit_group

.err_prompt_long:
    mov     edi, 2
    lea     rsi, [rel msg_err_prompt_long]
    call    write_cstr
    mov     edi, 3
    call    sys_exit_group

; A --tokens id >= n_vocab used to index embed_tokens out of bounds and fault.
; Now rejected before the id reaches the prompt buffer.
.err_token_range:
    mov     edi, 2
    lea     rsi, [rel msg_err_token_range]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rel bad_tok]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_err_vocab_is]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rbp + CTX_VOCAB_SIZE]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_close_nl]
    call    write_cstr
    mov     edi, 5
    call    sys_exit_group

.err_cpu:
    mov     edi, 2
    lea     rsi, [rel msg_err_cpu]
    call    write_cstr
    mov     edi, 4
    call    sys_exit_group

; ============================================================================
; void run_tokens(uint64 n_prompt in rdi)
; Runs prefill (from g_chat_pos) + streaming decode + optional KV-cache close
; ============================================================================
run_tokens:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes + 8 + ret(8) = 64 -> 16B aligned

    mov     r12, rdi                    ; r12 = n_prompt
    lea     rbp, [rel g_ctx]

    ; Multi-turn KV-cache bounds check (chat mode only)
    cmp     dword [rel opt_chat], 0
    je      .ctx_room_ok
    mov     rax, [rel g_chat_pos]
    test    rax, rax
    jz      .ctx_room_ok
    lea     rcx, [rax + r12 + 64]
    cmp     rcx, [rbp + CTX_MAX_SEQ]
    jb      .ctx_room_ok
    mov     qword [rel g_chat_pos], 0
    mov     edi, 2
    lea     rsi, [rel msg_ctx_full]
    call    write_cstr
.ctx_room_ok:
    mov     rax, [rbp + CTX_MAX_SEQ]
    cmp     r12, rax
    jbe     .prompt_len_ok
    mov     r12, rax
.prompt_len_ok:

    ; Print PROMPT_TOKENS if requested
    cmp     dword [rel opt_print_toks], 0
    je      .do_prefill
    mov     edi, 2
    lea     rsi, [rel msg_ptoks]
    call    write_cstr
    mov     rdi, [rbp + CTX_BUF_PROMPT]
    mov     rsi, r12
    call    write_tok_csv_stderr

    ; ========================================================================
    ; PREFILL PHASE
    ; ========================================================================
.do_prefill:
    call    sys_clock_ns
    mov     [rel tm_prefill_start], rax

    ; Optional: --dump-all-logits writes float32 logits for EVERY prompt position
    mov     qword [rel dump_all_fd], -1
    mov     rdi, [rel opt_dump_all]
    test    rdi, rdi
    jz      .prefill_init
    call    sys_openat_wr
    mov     [rel dump_all_fd], rax
.prefill_init:
    mov     r13, [rel g_chat_pos]       ; pos = g_chat_pos
    xor     ebx, ebx                    ; i = 0
    mov     r14, [rbp + CTX_BUF_PROMPT]
    ; --dump-all-logits needs logits at every position: token by token
    cmp     qword [rel dump_all_fd], 0
    jge     .prefill_lp
    ; Batched prefill (chunks of g_prefill_batch tokens, bit-identical to the
    ; per-token path); logits of the last prompt token in CTX_BUF_LOGITS.
    mov     rdi, r14
    mov     rsi, r12
    mov     rdx, r13
    call    transformer_prefill
    mov     rbx, r12                    ; i = n_prompt
    add     r13, r12                    ; pos = g_chat_pos + n_prompt
    jmp     .prefill_done
.prefill_lp:
    cmp     rbx, r12
    jae     .prefill_done
    mov     edi, [r14 + rbx*4]          ; token_id
    mov     rsi, r13                    ; pos
    lea     rax, [rbx + 1]
    xor     edx, edx
    cmp     rax, r12
    sete    dl                          ; compute_logits = (i == n_prompt - 1)
    cmp     qword [rel dump_all_fd], 0
    jl      .pf_fwd
    mov     edx, 1                      ; dump-all: logits at every position
.pf_fwd:
    call    transformer_forward
    mov     rdi, [rel dump_all_fd]
    test    rdi, rdi
    js      .pf_next
    mov     rsi, [rbp + CTX_BUF_LOGITS]
    mov     rdx, [rbp + CTX_VOCAB_SIZE]
    shl     rdx, 2
    call    sys_write_all
.pf_next:
    inc     rbx
    inc     r13
    jmp     .prefill_lp

.prefill_done:
    call    sys_clock_ns
    mov     [rel tm_prefill_end], rax

    ; Optional: dump raw float32 logits after prefill for exact verification
    mov     rdi, [rel opt_dump_logits]
    test    rdi, rdi
    jz      .sample_first
    call    sys_openat_wr
    test    rax, rax
    js      .sample_first
    mov     r15, rax                    ; dump fd
    mov     edi, r15d
    mov     rsi, [rbp + CTX_BUF_LOGITS]
    mov     rdx, [rbp + CTX_VOCAB_SIZE]
    shl     rdx, 2
    call    sys_write_all
    mov     rdi, r15
    call    sys_close

    ; Sample first generated token from prefill logits
.sample_first:
    call    pick_next_token
    mov     r14, rax                    ; r14 = next_tok

    ; ========================================================================
    ; DECODE PHASE
    ; ========================================================================
    call    sys_clock_ns
    mov     [rel tm_decode_start], rax

    mov     dword [rsp], 0              ; last_tok_unfed = 0
    xor     r15d, r15d                  ; n_gen = 0
    mov     rbx, [rel opt_max_tok]
.decode_lp:
    cmp     r15, rbx
    jae     .decode_done
    ; Stop on EOS (<|im_end|> or <|endoftext|>)
    cmp     r14, [rbp + CTX_EOS_1]
    je      .decode_done
    cmp     r14, [rbp + CTX_EOS_2]
    je      .decode_done

    ; Record & stream token to stdout immediately
    mov     rax, [rbp + CTX_BUF_GEN]
    mov     [rax + r15*4], r14d
    inc     r15

    mov     rdi, r14
    call    tok_write_stdout

    ; Check if we reached max_tok or max_seq
    cmp     r15, rbx
    jae     .decode_done_unfed
    cmp     r13, [rbp + CTX_MAX_SEQ]
    jae     .decode_done

    ; Forward pass for generated token at position r13
    mov     rdi, r14
    mov     rsi, r13
    mov     edx, 1                      ; compute_logits = 1
    call    transformer_forward
    inc     r13

    call    pick_next_token
    mov     r14, rax
    jmp     .decode_lp

.decode_done_unfed:
    mov     dword [rsp], 1
.decode_done:
    call    sys_clock_ns
    mov     [rel tm_decode_end], rax

    ; Trailing newline on stdout
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    mov     edx, 1
    call    sys_write_all

    ; In --chat mode, close assistant turn in KV-cache with <|im_end|> + \n
    cmp     dword [rel opt_chat], 0
    je      .after_kv_close

    cmp     dword [rsp], 0
    je      .close_eot
    cmp     r13, [rbp + CTX_MAX_SEQ]
    jae     .save_chat_pos
    mov     rdi, r14
    mov     rsi, r13
    xor     edx, edx
    call    transformer_forward
    inc     r13

.close_eot:
    cmp     dword [rel opt_raw], 0
    jne     .save_chat_pos
    lea     rax, [r13 + 2]
    cmp     rax, [rbp + CTX_MAX_SEQ]
    jae     .save_chat_pos
    mov     edi, TOK_IM_END
    mov     rsi, r13
    xor     edx, edx
    call    transformer_forward
    inc     r13
    mov     edi, TOK_NL
    mov     rsi, r13
    xor     edx, edx
    call    transformer_forward
    inc     r13
.save_chat_pos:
    mov     [rel g_chat_pos], r13
.after_kv_close:

    ; Print GEN_TOKENS if requested
    cmp     dword [rel opt_print_toks], 0
    je      .print_stats
    mov     edi, 2
    lea     rsi, [rel msg_gtoks]
    call    write_cstr
    mov     rdi, [rbp + CTX_BUF_GEN]
    mov     rsi, r15
    call    write_tok_csv_stderr

    ; Print performance summary to stderr
.print_stats:
    ; Prefill stats
    mov     edi, 2
    lea     rsi, [rel msg_prefill]
    call    write_cstr
    mov     edi, 2
    mov     rsi, r12
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_in]
    call    write_cstr

    mov     rax, [rel tm_prefill_end]
    sub     rax, [rel tm_prefill_start]
    test    rax, rax
    jnz     .pf_nz
    mov     rax, 1
.pf_nz:
    vcvtsi2sd xmm0, xmm0, rax           ; dt_ns
    vdivsd  xmm1, xmm0, [rel d_1e6]     ; ms
    vmovsd  [rel tm_tmp], xmm0
    mov     edi, 2
    vmovapd xmm0, xmm1
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_ms_open]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, r12
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vdivsd  xmm0, xmm0, [rel tm_tmp]    ; tok/s
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_tps_end]
    call    write_cstr

    ; Decode stats
    mov     edi, 2
    lea     rsi, [rel msg_decode]
    call    write_cstr
    mov     edi, 2
    mov     rsi, r15
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_in]
    call    write_cstr

    mov     rax, [rel tm_decode_end]
    sub     rax, [rel tm_decode_start]
    test    rax, rax
    jnz     .dec_nz
    mov     rax, 1
.dec_nz:
    vcvtsi2sd xmm0, xmm0, rax           ; dt_ns
    vmovsd  [rel tm_tmp], xmm0
    vdivsd  xmm0, xmm0, [rel d_1e6]     ; ms
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_ms_open]
    call    write_cstr
    mov     rax, r15
    cmp     rax, 1
    jbe     .dec_cnt_ok
    dec     rax                         ; exact number of decode forward passes
.dec_cnt_ok:
    vcvtsi2sd xmm0, xmm0, rax
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vdivsd  xmm0, xmm0, [rel tm_tmp]
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_tps_thr]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rel opt_threads]
    call    write_u64

    cmp     dword [rel opt_chat], 0
    je      .stats_close_single
    mov     edi, 2
    lea     rsi, [rel msg_ctx_lbl]
    call    write_cstr
    mov     edi, 2
    mov     rsi, r13
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_slash]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rbp + CTX_MAX_SEQ]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_nl]
    mov     edx, 1
    call    sys_write_all
    jmp     .rt_done

.stats_close_single:
    mov     edi, 2
    lea     rsi, [rel msg_close_nl]
    call    write_cstr

.rt_done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; int64 read_stdin_line(char *buf in rdi, uint64 max_len in rsi)
; Return the line length, -1 on EOF or -2 after draining an invalid line.
; A single read from a pipe can contain several turns.
; ----------------------------------------------------------------------------
read_stdin_line:
    mov     r8, rdi
    mov     r9, rsi
    xor     r10d, r10d                  ; length; max_len marks an invalid line
    lea     rsi, [rel g_stdin_buf]
    mov     rdx, [rel g_stdin_pos]
.next:
    cmp     rdx, [rel g_stdin_end]
    jb      .byte
.read:
    xor     edi, edi
    mov     edx, STDIN_BUF_SIZE
    mov     eax, SYS_read
    syscall
    cmp     rax, -4                     ; EINTR
    je      .read
    xor     edx, edx
    mov     [rel g_stdin_end], rdx
    test    rax, rax
    jle     .eof
    mov     [rel g_stdin_end], rax
.byte:
    mov     al, [rsi + rdx]
    inc     rdx
    cmp     al, 10
    je      .done
    cmp     al, 13
    je      .next
    test    al, al                      ; embedded NUL would truncate a command
    jz      .invalid
    cmp     r10, r9
    jae     .next
    mov     [r8 + r10], al
    inc     r10
    jmp     .next
.invalid:
    mov     r10, r9
    jmp     .next
.eof:
    test    r10, r10
    jnz     .done
    mov     rax, -1
    ret
.done:
    mov     [rel g_stdin_pos], rdx
    mov     rax, -2
    cmp     r10, r9
    jae     .ret
    mov     byte [r8 + r10], 0
    mov     rax, r10
.ret:
    ret

; ----------------------------------------------------------------------------
; uint64 pick_next_token(void) -> rax
; Greedy argmax when opt_temp <= 0.0f, else temperature + top-p sampling.
; ----------------------------------------------------------------------------
pick_next_token:
    lea     rax, [rel g_ctx]
    vmovss  xmm0, [rel opt_temp]
    vxorps  xmm1, xmm1, xmm1
    vucomiss xmm0, xmm1
    ja      .sample
    mov     rdi, [rax + CTX_BUF_LOGITS]
    mov     rsi, [rax + CTX_VOCAB_SIZE]
    jmp     argmax_f32
.sample:
    mov     rdi, [rax + CTX_BUF_LOGITS]
    mov     rsi, [rax + CTX_BUF_PROBS]
    mov     rdx, [rax + CTX_VOCAB_SIZE]
    vmovss  xmm1, [rel opt_topp]
    lea     rcx, [rel opt_rng]
    xor     r9, r9                      ; top_k disabled
    jmp     sample_top_p

; ----------------------------------------------------------------------------
; void write_tok_csv_stderr(const uint32 *toks, uint64 count)
; ----------------------------------------------------------------------------
write_tok_csv_stderr:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    xor     ebx, ebx
.lp:
    cmp     rbx, r13
    jae     .done
    test    rbx, rbx
    jz      .num
    mov     edi, 2
    lea     rsi, [rel msg_comma]
    mov     edx, 1
    call    sys_write_all
.num:
    mov     edi, 2
    mov     esi, [r12 + rbx*4]
    call    write_u64
    inc     rbx
    jmp     .lp
.done:
    mov     edi, 2
    lea     rsi, [rel msg_nl]
    mov     edx, 1
    call    sys_write_all
    pop     r13
    pop     r12
    pop     rbx
    ret

section .rodata
align 8
d_1e6:          dq 1000000.0
d_1e9:          dq 1000000000.0

flg_m:          db "-m", 0
flg_p:          db "-p", 0
flg_n:          db "-n", 0
flg_t:          db "-t", 0
flg_c:          db "-c", 0
flg_think:      db "--think", 0
flg_raw:        db "--raw", 0
flg_tokens:     db "--tokens", 0
flg_temp:       db "--temp", 0
flg_topp:       db "--topp", 0
flg_seed:       db "--seed", 0
flg_dump:       db "--dump-logits", 0
flg_dump_all:   db "--dump-all-logits", 0
flg_ptoks:      db "--print-tokens", 0
flg_chat:       db "--chat", 0
flg_pretok:     db "--pretok", 0
flg_nobatch:    db "--no-batch", 0
flg_lmhead:     db "--lm-head", 0
flg_dumphead:   db "--dump-lm-head", 0
s_lmh_q8:       db "q8", 0
s_lmh_q4k:      db "q4k", 0
msg_lmh_q8:     db "lm-head: Q8_0 (", 0
msg_lmh_q4k:    db "lm-head: Q4_K (", 0
msg_lmh_ms:     db " ms)", 10, 0
msg_err_lmhead: db "error: --lm-head takes q8 or q4k, and q4k needs the AVX2 build, a Q8_0 head with fp16 scales and dim % 256 == 0", 10, 0
flg_h:          db "-h", 0
flg_help:       db "--help", 0

cmd_quit:       db "/quit", 0
cmd_exit_slash: db "/exit", 0
cmd_exit:       db "exit", 0
cmd_clear:      db "/clear", 0
cmd_new:        db "/new", 0
cmd_reset:      db "/reset", 0
cmd_think:      db "/think", 0
cmd_nothink:    db "/nothink", 0

def_prompt:     db "Hello!", 0
msg_nl:         db 10
msg_comma:      db ","
msg_slash:      db "/", 0
msg_ptoks:      db "PROMPT_TOKENS:", 0
msg_gtoks:      db "GEN_TOKENS:", 0
msg_prefill:    db "[asm-llm] prefill: ", 0
msg_decode:     db "[asm-llm] decode : ", 0
msg_in:         db " tok in ", 0
msg_ms_open:    db " ms (", 0
msg_tps_end:    db " tok/s)", 10, 0
msg_tps_thr:    db " tok/s, threads=", 0
msg_ctx_lbl:    db ") ctx=", 0
msg_close_nl:   db ")", 10, 0
msg_chat_help:  db "Interactive Multi-Turn Chat (/clear, /think, /nothink, /quit)", 10, 0
msg_chat_prompt: db 10, "asm-llm> ", 0
msg_chat_cleared: db "[chat] history cleared (ctx=0/", 0
msg_ctx_full:   db "[chat] context full, resetting KV-cache", 10, 0
msg_think_on:   db "[mode] think=1", 10, 0
msg_think_off:  db "[mode] think=0", 10, 0
msg_err_option: db "error: unknown option: ", 0
msg_err_operand: db "error: unexpected argument: ", 0
msg_err_missing_value: db "error: missing value for ", 0
msg_err_model:  db "error: failed to load .asmbin model", 10, 0
msg_err_prompt: db "error: empty prompt", 10, 0
msg_err_line: db "error: chat line too long (>65535 bytes) or contains NUL", 10, 0
msg_err_prompt_long: db "error: prompt too long for context or 8192-token limit", 10, 0
msg_err_token_range: db "error: --tokens id out of range: ", 0
msg_err_vocab_is:   db " (vocab size ", 0
%if AVX1
msg_err_cpu:    db "error: CPU lacks AVX, SSSE3 or SSE4.1 support", 10, 0
%else
msg_err_cpu:    db "error: CPU lacks AVX2, FMA or F16C support", 10, 0
%endif
msg_usage:
%if AVX1
%if FAST_Q8
    db "asm-llm (pure x86-64 AVX1 Qwen3 Q8_0/Q4_0, zero libc)", 10
%else
    db "asm-llm (pure x86-64 AVX1 Qwen3-0.6B Q8_0, zero libc)", 10
%endif
%elif SSE2
    db "asm-llm (pure x86-64 SSE2 Qwen3 Q8_0/Q4_0, zero libc)", 10
%else
    db "asm-llm (pure x86-64 AVX2/FMA Qwen3-0.6B Q8_0, zero libc)", 10
%endif
    db "Usage: asm-llm -m <model.asmbin> [options]", 10
    db "  -m <path>            Path to .asmbin model (required)", 10
    db "  -p <prompt>          Prompt text (default: Hello!)", 10
    db "  -n <max_tokens>      Max generated tokens (default: 128)", 10
    db "  -t <threads>         Thread count (default: auto)", 10
    db "  -c <ctx_len>         Max context / KV cache length (default: 2048)", 10
    db "  --chat               Interactive multi-turn chat (preserves KV-cache)", 10
    db "  --think              Enable Qwen3 <think> reasoning mode", 10
    db "  --raw                Do not wrap prompt in Qwen3 chat template", 10
    db "  --tokens <csv>       Pass exact comma-separated token IDs", 10
    db "  --temp <float>       Temperature (0.0 = greedy, default: 0.0)", 10
    db "  --topp <float>       Top-p threshold when temp > 0 (default: 0.95)", 10
    db "  --seed <uint>        PRNG seed for sampling (default: 42)", 10
    db "  --dump-logits <path> Dump float32 prefill logits to file", 10
    db "  --dump-all-logits <path> Dump float32 logits of every prompt position", 10
    db "  --print-tokens       Print prompt & generated token IDs to stderr", 10
    db "  --pretok             Split the prompt like the Qwen tokenizer before BPE", 10
    db "  --no-batch           Prefill token by token (default: batches of 32)", 10
    db "  --lm-head <q8|q4k>   LM head: q4k rebuilds a Q4_K head from the Q8_0 one at load", 10
    db "                       (default: whatever the model file has)", 10
    db "  -h, --help           Show this help", 10, 0

section .bss
alignb 8
opt_model:        resq 1
opt_prompt:       resq 1
opt_max_tok:      resq 1
opt_threads:      resq 1
opt_ctx_len:      resq 1
opt_tokens_csv:   resq 1
bad_tok:          resq 1
opt_dump_logits:  resq 1
opt_dump_all:     resq 1
opt_lmhead:       resq 1
opt_dumphead:     resq 1
dump_all_fd:      resq 1
opt_rng:          resq 1
g_chat_pos:       resq 1
opt_temp:         resd 1
opt_topp:         resd 1
opt_think:        resd 1
opt_raw:          resd 1
opt_chat:         resd 1
opt_has_prompt:   resd 1
opt_print_toks:   resd 1
tm_prefill_start: resq 1
tm_prefill_end:   resq 1
tm_decode_start:  resq 1
tm_decode_end:    resq 1
tm_tmp:           resq 1
g_stdin_pos:      resq 1
g_stdin_end:      resq 1
g_stdin_buf:      resb STDIN_BUF_SIZE
g_line_buf:       resb CHAT_LINE_CAP
