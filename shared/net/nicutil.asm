; ============================================================================
; nicutil.asm - what the network drivers need besides PCI (shared/pci/pci.asm)
;
;   rax = nic_map(rdi = physical address)           an uncached virtual address for it (0 = no
;                                                     room). Maps the 2 MiB page holding it into
;                                                     PML4 slot 4 (0x200_0000_0000, which the
;                                                     consumer must leave free) with
;                                                     P|RW|PS|PWT|PCD; the same page is mapped
;                                                     once. The region must not cross a 2 MiB
;                                                     boundary. Needs the consumer's
;                                                     pml4_table, identity-mapped and writable.
;           nic_udelay(ecx = microseconds, > 0)       clobbers eax, ecx. Spins on the TSC at
;                                                     nic_tscmhz (nic_init sets it from its
;                                                     argument), or on port 0x80 reads (about
;                                                     1 us each) while that is 0.
;
;   Driver step logging, straight to COM1 (0x3F8; a missing or uninitialised port only
;   costs a bounded wait). Every call keeps every register. Off by default (nic_log_on is 0);
;   assemble with -DNIC_LOG=1 (make os NET=1 NIC_LOG=1) to start with it on.
;           nic_log_s(rsi = zero-terminated text)
;           nic_log_x(edx = value)                    8 hex digits
;           nic_log_mac(rsi = 6 bytes)                aa:bb:cc:dd:ee:ff
;           nic_log_nl()                              CR LF
; ============================================================================
%ifndef NIC_LOG
%define NIC_LOG 0
%endif
global nic_map
global nic_udelay
global nic_tscmhz
global nic_log_s, nic_log_x, nic_log_mac, nic_log_nl, nic_log_on

extern pml4_table

%define NIC_PML4_SLOT 4
%define NIC_WINDOW    0x20000000000       ; NIC_PML4_SLOT << 39

section .text

; ---------------------------------------------------------------------------
nic_map:
    push    rsi                         ; the drivers keep rdx and rsi across it
    push    rdx
    call    map_page
    pop     rdx
    pop     rsi
    ret

map_page:
    mov     rax, rdi
    and     rax, ~0x1FFFFF
    or      rax, 0x9B                   ; P | RW | PS | PWT | PCD
    mov     ecx, [rel map_n]
    lea     rdx, [rel map_pd]
    test    ecx, ecx
    jnz     .ready
    push    rax                         ; first call: hook the window into the PML4
    lea     rax, [rel map_pdpt]
    or      rax, 0x03
    lea     rcx, [rel pml4_table]
    mov     [rcx + NIC_PML4_SLOT*8], rax
    lea     rax, [rel map_pd]
    or      rax, 0x03
    lea     rcx, [rel map_pdpt]
    mov     [rcx], rax
    pop     rax
    xor     ecx, ecx
.ready:
    xor     esi, esi                    ; is this page already there?
.find:
    cmp     esi, ecx
    jae     .add
    cmp     [rdx + rsi*8], rax
    je      .have
    inc     esi
    jmp     .find
.add:
    cmp     ecx, 512
    jae     .full
    mov     [rdx + rcx*8], rax
    mov     esi, ecx
    inc     ecx
    mov     [rel map_n], ecx
    mov     rax, cr3
    mov     cr3, rax                    ; flush the TLB
.have:
    mov     rax, NIC_WINDOW
    mov     ecx, esi
    shl     rcx, 21
    add     rax, rcx
    mov     rcx, rdi
    and     ecx, 0x1FFFFF
    add     rax, rcx
    ret
.full:
    xor     eax, eax
    ret

; ---------------------------------------------------------------------------
nic_udelay:
    mov     eax, [rel nic_tscmhz]
    test    eax, eax
    jz      .io
    imul    rcx, rax
    push    rdx
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    add     rcx, rax                    ; deadline
.w: pause
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    cmp     rax, rcx
    jb      .w
    pop     rdx
    ret
.io:
    in      al, 0x80
    dec     ecx
    jnz     .io
    ret

; ---------------------------------------------------------------------------
; logging on COM1
; ---------------------------------------------------------------------------
log_putc:                               ; al; keeps every register
    push    rax
    push    rcx
    push    rdx
    mov     ah, al
    mov     dx, 0x3FD
    mov     ecx, 100000
.w: in      al, dx
    test    al, 0x20                    ; transmit holding register empty
    jnz     .go
    pause
    dec     ecx
    jnz     .w
.go:mov     al, ah
    mov     dx, 0x3F8
    out     dx, al
    pop     rdx
    pop     rcx
    pop     rax
    ret

nic_log_s:
    cmp     dword [rel nic_log_on], 0
    je      .r
    push    rax
    push    rsi
.l: mov     al, [rsi]
    test    al, al
    jz      .d
    call    log_putc
    inc     rsi
    jmp     .l
.d: pop     rsi
    pop     rax
.r: ret

nic_log_x:
    cmp     dword [rel nic_log_on], 0
    je      .r
    push    rax
    push    rcx
    push    rdx
    mov     ecx, 8
.l: rol     edx, 4
    mov     eax, edx
    and     eax, 0xF
    add     al, '0'
    cmp     al, '9'
    jbe     .p
    add     al, 'a' - '9' - 1
.p: call    log_putc
    dec     ecx
    jnz     .l
    pop     rdx
    pop     rcx
    pop     rax
.r: ret

nic_log_mac:
    cmp     dword [rel nic_log_on], 0
    je      .r
    push    rax
    push    rcx
    push    rdx
    xor     ecx, ecx
.l: test    ecx, ecx
    jz      .b
    mov     al, ':'
    call    log_putc
.b: movzx   edx, byte [rsi + rcx]
    mov     eax, edx
    shr     eax, 4
    call    .nib
    mov     eax, edx
    call    .nib
    inc     ecx
    cmp     ecx, 6
    jb      .l
    pop     rdx
    pop     rcx
    pop     rax
.r: ret
.nib:
    and     eax, 0xF
    add     al, '0'
    cmp     al, '9'
    jbe     .np
    add     al, 'a' - '9' - 1
.np:jmp     log_putc

nic_log_nl:
    cmp     dword [rel nic_log_on], 0
    je      .r
    push    rax
    mov     al, 13
    call    log_putc
    mov     al, 10
    call    log_putc
    pop     rax
.r: ret

section .data
align 4
nic_log_on:     dd NIC_LOG

section .bss
align 4096
map_pdpt:       resb 4096
map_pd:         resb 4096
nic_tscmhz:     resd 1
map_n:          resd 1
