; ============================================================================
; os/pcicmd.inc -- /pci: list every PCI function (included by kernel.asm)
;
;   bb:dd.f vvvv:dddd cc:ss pi  [note]
;
; bus:dev.fn, vendor:device, class:subclass and prog-if, one line per function. Class 02
; (network controller) is marked "network". Uses shared/pci/pci.asm (pci_scan_start,
; pci_scan_next, pci_class). Read-only: it only reads configuration space.
; ============================================================================

section .text

; rdi = destination, esi = value, ecx = number of hex digits; rdi is advanced
; (clobbers eax, ecx, r8)
pci_put_hex:
    push    rbx
    lea     rbx, [rel pci_hexd]
    mov     r8d, ecx
.l: lea     ecx, [r8*4 - 4]
    mov     eax, esi
    shr     eax, cl
    and     eax, 15
    mov     al, [rbx + rax]
    mov     [rdi], al
    inc     rdi
    dec     r8d
    jnz     .l
    pop     rbx
    ret

; eax = 1 if the line was /pci
pci_cmd:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 64
    lea     rsi, [rel cmd_pci]
    call    cmd_eq_or_args
    test    eax, eax
    jz      .ret
    mov     dil, VGA_ATTR_CYAN
    call    vga_set_color
    mov     edi, 1
    lea     rsi, [rel pci_s_hdr]
    call    write_cstr
    xor     ebx, ebx                    ; functions listed
    call    pci_scan_start
.next:
    call    pci_scan_next
    cmp     eax, -1
    je      .done
    mov     r12d, eax                   ; cfg address
    mov     r13d, edx                   ; vendor | device << 16
    mov     edi, r12d
    call    pci_class
    mov     r14d, eax                   ; class << 16 | subclass << 8 | prog-if
    inc     ebx
    mov     rdi, rsp
    mov     esi, r12d                   ; bus
    shr     esi, 16
    mov     ecx, 2
    call    pci_put_hex
    mov     byte [rdi], ':'
    inc     rdi
    mov     esi, r12d                   ; device
    shr     esi, 11
    and     esi, 0x1F
    mov     ecx, 2
    call    pci_put_hex
    mov     byte [rdi], '.'
    inc     rdi
    mov     esi, r12d                   ; function
    shr     esi, 8
    and     esi, 7
    mov     ecx, 1
    call    pci_put_hex
    mov     byte [rdi], ' '
    inc     rdi
    movzx   esi, r13w                   ; vendor
    mov     ecx, 4
    call    pci_put_hex
    mov     byte [rdi], ':'
    inc     rdi
    mov     esi, r13d                   ; device
    shr     esi, 16
    mov     ecx, 4
    call    pci_put_hex
    mov     byte [rdi], ' '
    inc     rdi
    mov     esi, r14d                   ; class
    shr     esi, 16
    mov     ecx, 2
    call    pci_put_hex
    mov     byte [rdi], ':'
    inc     rdi
    mov     esi, r14d                   ; subclass
    shr     esi, 8
    and     esi, 0xFF
    mov     ecx, 2
    call    pci_put_hex
    mov     byte [rdi], ' '
    inc     rdi
    movzx   esi, r14b                   ; prog-if
    mov     ecx, 2
    call    pci_put_hex
    mov     eax, r14d
    shr     eax, 16
    cmp     al, 2
    jne     .eol
    mov     byte [rdi], ' '
    mov     byte [rdi + 1], ' '
    add     rdi, 2
    lea     rsi, [rel pci_s_net]
.cp:
    mov     al, [rsi]
    test    al, al
    jz      .eol
    mov     [rdi], al
    inc     rdi
    inc     rsi
    jmp     .cp
.eol:
    mov     byte [rdi], 10
    mov     byte [rdi + 1], 0
    mov     edi, 1
    mov     rsi, rsp
    call    write_cstr
    jmp     .next
.done:
    mov     edi, 1
    lea     rsi, [rel pci_s_end]
    call    write_cstr
    mov     edi, 1
    mov     esi, ebx
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel pci_s_end2]
    call    write_cstr
    mov     eax, 1
.ret:
    add     rsp, 64
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

section .rodata
cmd_pci:        db "/pci", 0
pci_hexd:       db "0123456789ABCDEF"
pci_s_hdr:      db "[pci] bus:dev.fn vendor:device class:subclass prog-if", 10, 0
pci_s_net:      db "network", 0
pci_s_end:      db "[pci] ", 0
pci_s_end2:     db " functions", 10, 0
section .text
