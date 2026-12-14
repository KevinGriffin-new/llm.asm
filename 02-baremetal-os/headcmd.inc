; ============================================================================
; os/headcmd.inc -- /head [q8|q4k]: show or switch the LM head (included by kernel.asm)
;
;   /head        which head the target model uses
;   /head q8     the model's Q8_0 head (tied embedding or untied lm_head)
;   /head q4k    a Q4_K head: the file's (HDR_FLAG_Q4K_HEAD) or, the first time,
;                one rebuilt in RAM from the Q8_0 head on every core
;                (lmhead_select in shared/transformer.asm; ~175 MB for Qwen3-1.7B)
;
; The embedding lookup always stays Q8_0. A reboot comes back on the file's
; head. Every chat session uses the same head: the saved session
; contexts are updated too.
; ============================================================================

%ifndef QWEN35
extern lmhead_select

section .text

; eax = 1 if the line was /head
head_cmd:
    push    rbx
    push    r12
    push    r13
    lea     rsi, [rel cmd_head]
    call    cmd_eq_or_args
    test    eax, eax
    jz      .ret
    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    test    rdx, rdx
    jz      .show
    mov     r12, rdx
    mov     rdi, r12
    lea     rsi, [rel head_arg_q8]
    call    str_eq
    xor     ebx, ebx
    test    eax, eax
    jnz     .sel
    mov     rdi, r12
    lea     rsi, [rel head_arg_q4k]
    call    str_eq
    mov     ebx, 2
    test    eax, eax
    jnz     .sel
    mov     edi, 1
    lea     rsi, [rel msg_head_usage]
    call    write_cstr
    jmp     .done

.sel:
    lea     rax, [rel g_ctx]
    xor     r13d, r13d
    cmp     qword [rax + CTX_HEAD_Q4K_PTR], 0
    jne     .no_build
    cmp     ebx, 2
    jne     .no_build
    mov     edi, 1
    lea     rsi, [rel msg_head_build]
    call    write_cstr
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     r13, rax                    ; start TSC (rebuild only)
.no_build:
    mov     edi, ebx
    call    lmhead_select
    test    rax, rax
    jns     .sel_ok
    mov     edi, 1
    lea     rsi, [rel msg_head_none]
    cmp     rax, LMH_ERR_OOM
    jne     .sel_err
    lea     rsi, [rel msg_head_oom]
.sel_err:
    call    write_cstr
    jmp     .done
.sel_ok:
    test    r13, r13
    jz      .sync
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, r13
    xor     edx, edx
    mov     rcx, [rel g_tsc_mhz]
    imul    rcx, rcx, 1000
    test    rcx, rcx
    jz      .sync
    div     rcx                         ; ms
    mov     r13, rax
    mov     edi, 1
    lea     rsi, [rel msg_head_built]
    call    write_cstr
    mov     edi, 1
    mov     rsi, r13
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_head_ms]
    call    write_cstr
.sync:
%if MAX_CHAT_SESSIONS > 1
    ; the other sessions' saved contexts get the same head
    lea     r8, [rel session_slots]
    lea     r9, [rel g_ctx]
    xor     ecx, ecx
.sess_lp:
    cmp     rcx, MAX_CHAT_SESSIONS
    jae     .show
    cmp     rcx, [rel current_session]
    je      .sess_next
    cmp     qword [r8 + SESSION_ACTIVE], 0
    je      .sess_next
    mov     rax, [r9 + CTX_LMHEAD_PTR]
    mov     [r8 + SESSION_CTX + CTX_LMHEAD_PTR], rax
    mov     eax, [r9 + CTX_HEAD_WTYPE]
    mov     [r8 + SESSION_CTX + CTX_HEAD_WTYPE], eax
    mov     rax, [r9 + CTX_HEAD_Q4K_PTR]
    mov     [r8 + SESSION_CTX + CTX_HEAD_Q4K_PTR], rax
.sess_next:
    add     r8, SESSION_SLOT_SIZE
    inc     ecx
    jmp     .sess_lp
%endif

.show:
    lea     rax, [rel g_ctx]
    mov     edi, 1
    lea     rsi, [rel msg_head_q8]
    mov     ecx, [rax + CTX_HEAD_WTYPE]
    cmp     ecx, 2
    jne     .show1
    lea     rsi, [rel msg_head_q4k]
.show1:
    cmp     ecx, 1
    jne     .show2
    lea     rsi, [rel msg_head_q40]
.show2:
    call    write_cstr
.done:
    mov     dil, VGA_ATTR_GREY
    call    vga_set_color
    mov     eax, 1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

section .rodata
cmd_head:       db "/head", 0
head_arg_q8:    db "q8", 0
head_arg_q4k:   db "q4k", 0
msg_head_usage: db "usage: /head [q8|q4k]  (LM head: Q8_0, or Q4_K rebuilt from it in RAM)", 10, 0
msg_head_build: db "[head] rebuilding a Q4_K LM head from the Q8_0 one...", 10, 0
msg_head_built: db "[head] Q4_K head ready in ", 0
msg_head_ms:    db " ms", 10, 0
msg_head_none:  db "[head] not available: no Q8_0 head to rebuild from, or the model/build can't run a Q4_K head", 10, 0
msg_head_oom:   db "[head] out of memory for the Q4_K head", 10, 0
msg_head_q8:    db "[head] LM head: Q8_0", 10, 0
msg_head_q4k:   db "[head] LM head: Q4_K", 10, 0
msg_head_q40:   db "[head] LM head: Q4_0 (Q4 embedding)", 10, 0

section .text
%endif
