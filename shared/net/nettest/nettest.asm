; nettest: boot-time network diagnostics on screen (multiboot 1, no model needed).
; Brings up the first supported card (PCI, then USB Ethernet), sends a broadcast
; frame and an ARP request every round, counts what arrives and, with ip= / gw=,
; answers ARP and ping (ip=dhcp asks a DHCP server). Works under BIOS GRUB (VGA text) and UEFI GRUB (GOP
; framebuffer). `make nettest`; build with -DNOVIDEO for QEMU -kernel (no video
; request, mirrored on COM1). See README.md.
global _start
global pml4_table
extern nic_log_on
extern nic_init, nic_link, nic_send, nic_recv, nic_mac, nic_type, nic_skip_pci
%ifdef NT_R8169
extern r8169_info
%endif
extern net_init, net_poll, net_stat, net_last
extern dhcp_acquire, dhcp_refresh, dhcp_ip, dhcp_gw
%ifdef NT_USB
extern usbnic_stat
%endif

section .multiboot align=8
%ifdef NOVIDEO
    dd 0x1BADB002, 0x00000003, -(0x1BADB002 + 3)
%else
    dd 0x1BADB002, 0x00000007, -(0x1BADB002 + 7)
    dd 0, 0, 0, 0, 0
    dd 1, 80, 25, 0                 ; EGA text preferred; UEFI GRUB hands over a framebuffer
%endif

section .text
bits 32
default abs
_start:
    cli
    mov     esp, stack_top
    mov     [mbi_ptr], ebx
    mov     eax, pdpt
    or      eax, 3
    mov     [pml4_table], eax
    xor     ecx, ecx
.p: mov     eax, ecx
    shl     eax, 12
    add     eax, pds
    or      eax, 3
    mov     [pdpt + ecx*8], eax
    inc     ecx
    cmp     ecx, 4
    jb      .p
    xor     ecx, ecx
.d: mov     eax, ecx
    shl     eax, 21
    or      eax, 0x83
    mov     [pds + ecx*8], eax
    mov     dword [pds + ecx*8 + 4], 0
    inc     ecx
    cmp     ecx, 2048
    jb      .d
    mov     eax, pml4_table
    mov     cr3, eax
    mov     eax, cr4
    or      eax, 0x20
    mov     cr4, eax
    mov     ecx, 0xC0000080
    rdmsr
    or      eax, 0x100
    wrmsr
    mov     eax, cr0
    or      eax, 0x80000000
    mov     cr0, eax
    lgdt    [gdtp]
    jmp     0x08:lm
bits 64
lm:
    mov     ax, 0x10
    mov     ds, ax
    mov     es, ax
    mov     ss, ax
    mov     rsp, stack_top
    call    main
.h: hlt
    jmp     .h

; ---------------------------------------------------------------------------
; console
; ---------------------------------------------------------------------------
con_init:
    mov     dword [fb_type], 2
    mov     qword [fb_base], 0xB8000
    mov     dword [cols], 80
    mov     dword [rows], 25
    mov     eax, [mbi_ptr]
    test    eax, eax
    jz      .r
    test    dword [rax], 1 << 12
    jz      .r
    movzx   ecx, byte [rax + 109]
    mov     rdx, [rax + 88]
    cmp     ecx, 2
    jne     .notxt
    mov     [fb_base], rdx
    mov     ecx, [rax + 100]
    mov     [cols], ecx
    mov     ecx, [rax + 104]
    mov     [rows], ecx
    ret
.notxt:
    cmp     ecx, 1
    jne     .r
    cmp     byte [rax + 108], 32
    jne     .r
    mov     [fb_base], rdx
    mov     ecx, [rax + 96]
    mov     [fb_pitch], ecx
    mov     ecx, [rax + 100]
    shr     ecx, 3
    mov     [cols], ecx
    mov     ecx, [rax + 104]
    shr     ecx, 4
    mov     [rows], ecx
    mov     dword [fb_type], 1
.r: ret

con_clear:
    mov     rdi, [fb_base]
    cmp     dword [fb_type], 2
    jne     .g
    mov     eax, [cols]
    imul    eax, [rows]
    mov     ecx, eax
    mov     ax, 0x0720
    rep     stosw
    jmp     .z
.g: mov     eax, [rows]
    shl     eax, 4
    imul    eax, [fb_pitch]
    shr     eax, 2
    mov     ecx, eax
    xor     eax, eax
    rep     stosd
.z: mov     dword [cur_row], 0
    mov     dword [cur_col], 0
    ret

goto:                                   ; edi = row, esi = col
    mov     [cur_row], edi
    mov     [cur_col], esi
    ret

putc:                                   ; al = char (preserves all but flags)
    push    rax
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
%ifdef NOVIDEO
    push    rax
    mov     dx, 0x3FD
    mov     ecx, 100000
.sw:in      al, dx
    test    al, 0x20
    jnz     .sr
    dec     ecx
    jnz     .sw
.sr:pop     rax
    mov     dx, 0x3F8
    out     dx, al
%endif
    cmp     al, 10
    je      .nl
    cmp     al, 0x20
    jb      .q
    cmp     al, 0x7E
    jbe     .ok
.q: mov     al, '?'
.ok:
    movzx   ebx, al
    cmp     dword [fb_type], 2
    jne     .gfx
    mov     eax, [cur_row]
    imul    eax, [cols]
    add     eax, [cur_col]
    mov     rdi, [fb_base]
    or      ebx, 0x0700
    mov     [rdi + rax*2], bx
    jmp     .adv
.gfx:
    lea     rsi, [font]
    sub     ebx, 0x20
    shl     ebx, 3
    add     rsi, rbx
    mov     rdi, [fb_base]
    mov     eax, [cur_row]
    shl     eax, 4
    imul    eax, [fb_pitch]
    add     rdi, rax
    mov     eax, [cur_col]
    shl     eax, 5
    add     rdi, rax
    mov     ecx, 8
.row:
    lodsb
    mov     dl, al
    mov     r9d, 2
.dup:
    push    rdi
    mov     r10d, 8
    mov     r11b, dl
.px:xor     eax, eax
    test    r11b, 1
    jz      .bg
    mov     eax, 0x00E0E0E0
.bg:mov     [rdi], eax
    add     rdi, 4
    shr     r11b, 1
    dec     r10d
    jnz     .px
    pop     rdi
    mov     eax, [fb_pitch]
    add     rdi, rax
    dec     r9d
    jnz     .dup
    dec     ecx
    jnz     .row
.adv:
    inc     dword [cur_col]
    mov     eax, [cur_col]
    cmp     eax, [cols]
    jb      .done
.nl:
    mov     dword [cur_col], 0
    inc     dword [cur_row]
    mov     eax, [cur_row]
    cmp     eax, [rows]
    jb      .done
    mov     dword [cur_row], 0
.done:
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
    pop     rax
    ret

puts:                                   ; rsi = zstring
    push    rax
.l: lodsb
    test    al, al
    jz      .r
    call    putc
    jmp     .l
.r: pop     rax
    ret

pad:                                    ; print ecx spaces
    push    rax
.l: test    ecx, ecx
    jz      .r
    mov     al, ' '
    call    putc
    dec     ecx
    jmp     .l
.r: pop     rax
    ret

hex:                                    ; edi = value, esi = digit count
    push    rax
    push    rcx
    push    rdx
    push    r8
    mov     r8d, esi
.l: lea     ecx, [r8*4 - 4]
    mov     eax, edi
    shr     eax, cl
    and     eax, 0xF
    lea     rdx, [hexd]
    mov     al, [rdx + rax]
    call    putc
    dec     r8d
    jnz     .l
    pop     r8
    pop     rdx
    pop     rcx
    pop     rax
    ret

pdec:                                   ; edi = signed value
    push    rax
    push    rcx
    push    rdx
    push    r8
    mov     eax, edi
    test    eax, eax
    jns     .p
    push    rax
    mov     al, '-'
    call    putc
    pop     rax
    neg     eax
.p: mov     ecx, 10
    xor     r8d, r8d
.a: xor     edx, edx
    div     ecx
    push    rdx
    inc     r8d
    test    eax, eax
    jnz     .a
.b: pop     rax
    add     al, '0'
    call    putc
    dec     r8d
    jnz     .b
    pop     r8
    pop     rdx
    pop     rcx
    pop     rax
    ret

mac:                                    ; rsi -> 6 bytes
    push    rax
    push    rcx
    push    rdi
    push    rsi
    mov     ecx, 6
.m: movzx   edi, byte [rsi]
    inc     rsi
    push    rsi
    mov     esi, 2
    call    hex
    pop     rsi
    cmp     ecx, 1
    je      .e
    mov     al, ':'
    call    putc
.e: dec     ecx
    jnz     .m
    pop     rsi
    pop     rdi
    pop     rcx
    pop     rax
    ret

; ---------------------------------------------------------------------------
; list Ethernet controllers (PCI base class 2): bus:dev.fn vendor:device
; ---------------------------------------------------------------------------
pci_rd:                                 ; edi = bus<<16|dev<<11|fn<<8|off -> eax
    mov     eax, edi
    or      eax, 0x80000000
    mov     dx, 0xCF8
    out     dx, eax
    mov     dx, 0xCFC
    in      eax, dx
    ret

list_nics:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    xor     r12d, r12d                  ; bus
    xor     r15d, r15d                  ; entries printed
.bus:
    xor     r13d, r13d
.dev:
    xor     r14d, r14d
.fn:
    mov     edi, r12d
    shl     edi, 16
    mov     eax, r13d
    shl     eax, 11
    or      edi, eax
    mov     eax, r14d
    shl     eax, 8
    or      edi, eax
    mov     ebx, edi
    call    pci_rd
    cmp     ax, 0xFFFF
    je      .nofn
    mov     r8d, eax                    ; vendor | device << 16
    lea     edi, [rbx + 8]
    call    pci_rd
    shr     eax, 24
    cmp     eax, 2                      ; network controller
    jne     .next
    cmp     r15d, 8
    jae     .next
    inc     r15d
    mov     edi, r12d
    mov     esi, 2
    call    hex
    mov     al, ':'
    call    putc
    mov     edi, r13d
    mov     esi, 2
    call    hex
    mov     al, '.'
    call    putc
    mov     edi, r14d
    mov     esi, 1
    call    hex
    mov     al, ' '
    call    putc
    movzx   edi, r8w
    mov     esi, 4
    call    hex
    mov     al, ':'
    call    putc
    mov     edi, r8d
    shr     edi, 16
    mov     esi, 4
    call    hex
    mov     al, 10
    call    putc
    jmp     .next
.nofn:
    test    r14d, r14d
    jz      .nextdev                    ; no function 0: skip the device
.next:
    inc     r14d
    cmp     r14d, 8
    jb      .fn
.nextdev:
    inc     r13d
    cmp     r13d, 32
    jb      .dev
    inc     r12d
    cmp     r12d, 64
    jb      .bus
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret


; ---------------------------------------------------------------------------
; command line: ip=a.b.c.d gw=a.b.c.d
; ---------------------------------------------------------------------------
parse_ip:                               ; rsi -> digits; eax = address bytes in packet order, 0 = bad
    xor     r8d, r8d
    xor     r9d, r9d
.oct:
    xor     eax, eax
    xor     ecx, ecx
.d: movzx   edx, byte [rsi]
    sub     edx, '0'
    cmp     edx, 9
    ja      .e
    imul    eax, eax, 10
    add     eax, edx
    inc     rsi
    inc     ecx
    cmp     ecx, 3                      ; at most three digits: a longer run could wrap
    ja      .bad                        ; the multiply and pass as a small number
    jmp     .d
.e: test    ecx, ecx
    jz      .bad
    cmp     eax, 255
    ja      .bad
    mov     ecx, r9d
    shl     ecx, 3
    shl     eax, cl
    or      r8d, eax
    inc     r9d
    cmp     r9d, 4
    je      .done
    cmp     byte [rsi], '.'
    jne     .bad
    inc     rsi
    jmp     .oct
.done:
    movzx   edx, byte [rsi]             ; the address must end the word
    test    edx, edx
    jz      .ok
    cmp     edx, ' '
    jne     .bad
.ok:mov     eax, r8d
    ret
.bad:
    xor     eax, eax
    ret

parse_cmdline:
    mov     eax, [mbi_ptr]
    test    eax, eax
    jz      .r
    test    dword [rax], 4
    jz      .r
    mov     esi, [rax + 16]
    test    esi, esi
    jz      .r
.tok:
    mov     al, [rsi]
    test    al, al
    jz      .r
    cmp     al, ' '
    jne     .chk
    inc     rsi
    jmp     .tok
.chk:
    cmp     dword [rsi], 'nic='
    jne     .k2
%ifdef NT_USB
    cmp     byte [rsi + 4], 'u'
    jne     .nx
    mov     dword [nic_skip_pci], 1      ; nic=usb: skip the PCI cards
%endif
    jmp     .nx
.k2:
    cmp     byte [rsi + 2], '='
    jne     .nx
    cmp     byte [rsi], 'i'
    jne     .g
    cmp     byte [rsi + 1], 'p'
    jne     .nx
    add     rsi, 3
    cmp     dword [rsi], 'dhcp'
    jne     .static
    mov     dword [cfg_dhcp], 1
    jmp     .nx
.static:
    call    parse_ip
    mov     [cfg_ip], eax
    jmp     .nx
.g: cmp     byte [rsi], 'g'
    jne     .nx
    cmp     byte [rsi + 1], 'w'
    jne     .nx
    add     rsi, 3
    call    parse_ip
    mov     [cfg_gw], eax
.nx:
    mov     al, [rsi]
    test    al, al
    jz      .r
    cmp     al, ' '
    je      .tok
    inc     rsi
    jmp     .nx
.r: ret

pip:                                    ; edi = address (packet order): prints a.b.c.d
    push    rax
    push    rcx
    push    rdx
    push    r8
    mov     r8d, edi
    mov     ecx, 4
.l: movzx   edi, r8b
    call    pdec
    shr     r8d, 8
    cmp     ecx, 1
    je      .n
    mov     al, '.'
    call    putc
.n: dec     ecx
    jnz     .l
    pop     r8
    pop     rdx
    pop     rcx
    pop     rax
    ret

; ---------------------------------------------------------------------------
main:
    call    con_init
    call    con_clear
    lea     rsi, [s_title]
    call    puts
    lea     rsi, [s_fb]
    call    puts
    mov     edi, [fb_type]
    call    pdec
    lea     rsi, [s_cols]
    call    puts
    mov     edi, [cols]
    call    pdec
    mov     al, 'x'
    call    putc
    mov     edi, [rows]
    call    pdec
    mov     al, 10
    call    putc

    call    parse_cmdline
%ifdef NOVIDEO
    mov     dword [nic_log_on], 1       ; the serial image shows the driver's [i219] steps on COM1
%endif
    lea     rsi, [s_nic]
    call    puts
    xor     edi, edi
    call    nic_init
    mov     edi, eax
    call    pdec
    mov     eax, [nic_type]             ; name the card (1..6), nothing for "none found"
    dec     eax
    cmp     eax, 6
    jae     .noname
    lea     rdx, [card_names]
    mov     rsi, [rdx + rax*8]
    call    puts
.noname:
%ifdef NT_R8169
    lea     rsi, [s_step]
    call    puts
    mov     edi, [r8169_info]
    call    pdec
    lea     rsi, [s_xid]
    call    puts
    mov     edi, [r8169_info + 4]
    mov     esi, 3
    call    hex
    lea     rsi, [s_bmsr]
    call    puts
    mov     edi, [r8169_info + 20]
    mov     esi, 4
    call    hex
    lea     rsi, [s_adv]
    call    puts
    mov     edi, [r8169_info + 28]
    mov     esi, 8
    call    hex
%endif
    mov     al, 10
    call    putc
    mov     edi, 14
    xor     esi, esi
    call    goto
    lea     rsi, [s_pci]
    call    puts
    call    list_nics
    mov     edi, 3
    xor     esi, esi
    call    goto
    cmp     dword [nic_type], 0
    jg      .gotnic
    lea     rsi, [s_none]
    call    puts
.halt:
    hlt
    jmp     .halt
.gotnic:
    lea     rsi, [s_mac]
    call    puts
    lea     rsi, [nic_mac]
    call    mac
    mov     al, 10
    call    putc
    lea     rsi, [nic_mac]
    lea     rdi, [mac_save]
    mov     ecx, 6
    cld
    rep     movsb
    call    parse_cmdline
    cmp     dword [cfg_dhcp], 0
    je      .fixed
    lea     rsi, [s_dhcp]
    call    puts
    mov     edi, 4000                   ; clock rate not measured here: err on the
    call    dhcp_acquire                ; side of waiting longer (it sets up the stack)
    test    eax, eax
    jnz     .nolease
    mov     eax, [dhcp_ip]
    mov     [cfg_ip], eax
    mov     eax, [dhcp_gw]
    mov     [cfg_gw], eax
    lea     rsi, [s_ip]
    call    puts
    mov     edi, [cfg_ip]
    call    pip
    lea     rsi, [s_gw]
    call    puts
    mov     edi, [cfg_gw]
    call    pip
    mov     al, 10
    call    putc
    mov     dword [ipmode], 1
    jmp     .noip
.nolease:
    lea     rsi, [s_nolease]
    call    puts
    mov     dword [cfg_ip], 0
    jmp     .noip
.fixed:
    cmp     dword [cfg_ip], 0
    je      .noip
    lea     rsi, [s_ip]
    call    puts
    mov     edi, [cfg_ip]
    call    pip
    lea     rsi, [s_gw]
    call    puts
    mov     edi, [cfg_gw]
    call    pip
    mov     al, 10
    call    putc
    mov     edi, [cfg_ip]
    mov     esi, [cfg_gw]
    mov     edx, 0x00FFFFFF
    xor     ecx, ecx
    call    net_init
    mov     dword [ipmode], 1
.noip:

.loop:
    inc     dword [seq]
    cmp     dword [cfg_dhcp], 0
    je      .noref
    cmp     dword [ipmode], 0
    je      .noref
    call    dhcp_refresh                ; renew the lease when it is due
    test    eax, eax
    jz      .noref
    mov     dword [ipmode], 0           ; lost: back to raw frames
    mov     dword [cfg_ip], 0
.noref:
    ; raw broadcast frame, ethertype 0x88B5 (IEEE local experimental)
    lea     rdi, [txf]
    mov     eax, 0xFFFFFFFF
    mov     [rdi], eax
    mov     word [rdi + 4], 0xFFFF
    mov     eax, [mac_save]
    mov     [rdi + 6], eax
    movzx   eax, word [mac_save + 4]
    mov     [rdi + 10], ax
    mov     word [rdi + 12], 0xB588
    lea     rsi, [s_payload]
    lea     rdi, [txf + 14]
    mov     ecx, 14
    rep     movsb
    mov     eax, [seq]
    mov     [txf + 28], eax
    lea     rdi, [txf]
    mov     esi, 60
    call    nic_send
    test    eax, eax
    jnz     .sf
    inc     dword [tx_ok]
    jmp     .rx
.sf:inc     dword [tx_fail]
.rx:                                    ; ARP probe for 10.0.2.2 (answers in QEMU; harmless on a LAN)
    lea     rdi, [txf]
    mov     eax, 0xFFFFFFFF
    mov     [rdi], eax
    mov     word [rdi + 4], 0xFFFF
    mov     eax, [mac_save]
    mov     [rdi + 6], eax
    movzx   eax, word [mac_save + 4]
    mov     [rdi + 10], ax
    mov     word [rdi + 12], 0x0608
    mov     word [rdi + 14], 0x0100
    mov     word [rdi + 16], 0x0008
    mov     byte [rdi + 18], 6
    mov     byte [rdi + 19], 4
    mov     word [rdi + 20], 0x0100
    mov     eax, [mac_save]
    mov     [rdi + 22], eax
    movzx   eax, word [mac_save + 4]
    mov     [rdi + 26], ax
    mov     dword [rdi + 28], 0
    mov     dword [rdi + 32], 0
    mov     word [rdi + 36], 0
    mov     dword [rdi + 38], 0x0202000A
    cmp     dword [ipmode], 0
    je      .probe_set
    mov     eax, [cfg_ip]               ; with an address configured, ask for the gateway as ourselves
    mov     [rdi + 28], eax
    mov     eax, [cfg_gw]
    mov     [rdi + 38], eax
.probe_set:
    mov     esi, 42
    call    nic_send
    mov     ebx, 1000
.poll:
    cmp     dword [ipmode], 0
    je      .drain
    call    net_poll
    jmp     .nof
.drain:
    lea     rdi, [rxf]
    mov     esi, 1600
    call    nic_recv
    test    eax, eax
    jz      .nof
    mov     [last_len], eax
    inc     dword [rx_total]
    movzx   ecx, word [rxf + 12]
    xchg    cl, ch
    mov     [last_type], ecx
    mov     eax, [rxf + 6]
    mov     [last_src], eax
    movzx   eax, word [rxf + 10]
    mov     [last_src + 4], ax
    cmp     ecx, 0x0806
    jne     .n1
    inc     dword [rx_arp]
    jmp     .drain
.n1:cmp     ecx, 0x0800
    jne     .n2
    inc     dword [rx_ip]
    jmp     .drain
.n2:inc     dword [rx_other]
    jmp     .drain
.nof:
    mov     ecx, 1000
.w: in      al, 0x80
    dec     ecx
    jnz     .w
    dec     ebx
    jnz     .poll
    call    refresh
    jmp     .loop

refresh:
    cmp     dword [ipmode], 0
    je      .ownrx
    mov     eax, [net_stat + 12]        ; the stack reads the frames itself: show its counts
    mov     [rx_total], eax
    mov     eax, [net_stat + 16]
    mov     [rx_arp], eax
    mov     eax, [net_stat + 20]
    mov     [rx_ip], eax
    mov     eax, [net_stat + 24]
    mov     [rx_other], eax
    mov     eax, [net_last]
    mov     [last_type], eax
    mov     eax, [net_last + 4]
    mov     [last_len], eax
    mov     eax, [net_last + 8]
    mov     [last_src], eax
    movzx   eax, word [net_last + 12]
    mov     [last_src + 4], ax
.ownrx:
    mov     edi, 6
    xor     esi, esi
    call    goto
    lea     rsi, [s_l_link]
    call    puts
    call    nic_link
    mov     edi, eax
    call    pdec
%ifdef NT_R8169
    lea     rsi, [s_l_phy]
    call    puts
    mov     edi, [r8169_info + 24]
    mov     esi, 2
    call    hex
%endif
    lea     rsi, [s_l_seq]
    call    puts
    mov     edi, [seq]
    call    pdec
    mov     ecx, 6
    call    pad
    mov     edi, 7
    xor     esi, esi
    call    goto
    lea     rsi, [s_l_tx]
    call    puts
    mov     edi, [tx_ok]
    call    pdec
    lea     rsi, [s_l_txf]
    call    puts
    mov     edi, [tx_fail]
    call    pdec
    mov     ecx, 6
    call    pad
    mov     edi, 8
    xor     esi, esi
    call    goto
    lea     rsi, [s_l_rx]
    call    puts
    mov     edi, [rx_total]
    call    pdec
    lea     rsi, [s_l_arp]
    call    puts
    mov     edi, [rx_arp]
    call    pdec
    lea     rsi, [s_l_ip]
    call    puts
    mov     edi, [rx_ip]
    call    pdec
    lea     rsi, [s_l_oth]
    call    puts
    mov     edi, [rx_other]
    call    pdec
    mov     ecx, 6
    call    pad
    mov     edi, 9
    xor     esi, esi
    call    goto
    lea     rsi, [s_l_last]
    call    puts
    mov     edi, [last_type]
    mov     esi, 4
    call    hex
    lea     rsi, [s_l_len]
    call    puts
    mov     edi, [last_len]
    call    pdec
    lea     rsi, [s_l_from]
    call    puts
    lea     rsi, [last_src]
    call    mac
    mov     ecx, 6
    call    pad
%ifdef NT_R8169
    cmp     dword [nic_type], 1         ; the next line is r8169's own counters
    jne     .nodrv
    mov     edi, 10
    xor     esi, esi
    call    goto
    lea     rsi, [s_l_drv]
    call    puts
    mov     edi, [r8169_info + 8]
    call    pdec
    lea     rsi, [s_l_drv2]
    call    puts
    mov     edi, [r8169_info + 12]
    call    pdec
    lea     rsi, [s_l_drv3]
    call    puts
    mov     edi, [r8169_info + 16]
    call    pdec
    mov     ecx, 6
    call    pad
.nodrv:
%endif
    mov     edi, 11
    xor     esi, esi
    call    goto
    lea     rsi, [s_l_arpr]
    call    puts
    mov     edi, [net_stat]
    call    pdec
    lea     rsi, [s_l_ping]
    call    puts
    mov     edi, [net_stat + 4]
    call    pdec
    mov     ecx, 6
    call    pad
%ifdef NT_USB
    cmp     dword [nic_type], 5
    jne     .nousbstat
    mov     edi, 12
    xor     esi, esi
    call    goto
    lea     rsi, [s_u_in]
    call    puts
    mov     edi, [usbnic_stat]
    call    pdec
    lea     rsi, [s_u_err]
    call    puts
    mov     edi, [usbnic_stat + 4]
    call    pdec
    lea     rsi, [s_u_out]
    call    puts
    mov     edi, [usbnic_stat + 8]
    call    pdec
    lea     rsi, [s_u_err]
    call    puts
    mov     edi, [usbnic_stat + 12]
    call    pdec
    lea     rsi, [s_u_cc]
    call    puts
    mov     edi, [usbnic_stat + 16]
    mov     esi, 2
    call    hex
    mov     al, '/'
    call    putc
    mov     edi, [usbnic_stat + 20]
    mov     esi, 2
    call    hex
    lea     rsi, [s_u_len]
    call    puts
    mov     edi, [usbnic_stat + 24]
    call    pdec
    mov     ecx, 6
    call    pad
.nousbstat:
%endif
    ret

section .rodata
hexd:   db "0123456789abcdef"
s_title:db "nettest: NIC diagnostics (PCI and USB)", 10, 0
s_fb:   db "console type ", 0
s_cols: db " size ", 0
s_nic:  db "nic=", 0
s_dhcp: db "dhcp: asking...", 10, 0
s_nolease: db "dhcp: no answer (raw frames only)", 10, 0
align 8
card_names: dq n_r8169, n_e1000, n_rtl8139, n_virtio, n_usb, n_i219
n_r8169:    db " (Realtek r8169)", 0
n_e1000:    db " (Intel e1000)", 0
n_i219:     db " (Intel I217/I218/I219)", 0
n_rtl8139:  db " (RTL8139)", 0
n_virtio:   db " (virtio-net)", 0
n_usb:      db " (USB CDC-ECM)", 0
s_adv:  db " adv=", 0
s_ip:   db "ip ", 0
s_gw:   db " gw ", 0
s_l_arpr: db "answered: arp=", 0
s_l_ping: db " ping=", 0
s_step: db " step=", 0
s_xid:  db " xid=", 0
s_bmsr: db " bmsr=", 0
s_e1000:db "e1000_init rc=", 0
s_none: db "NO SUPPORTED NIC FOUND (see the list below)", 10, 0
s_u_in: db "usb in ok=", 0
s_u_err: db " err=", 0
s_u_out: db "  out ok=", 0
s_u_cc: db "  cc in/out=", 0
s_u_len: db " lastlen=", 0
s_pci:  db "Ethernet controllers (bus:dev.fn vendor:device):", 10, 0
s_mac:  db "mac ", 0
s_payload: db "nettest frame!", 0
s_l_link: db "link=", 0
s_l_phy:  db " physt=0x", 0
s_l_seq:  db " round=", 0
s_l_tx:   db "tx ok=", 0
s_l_txf:  db " fail=", 0
s_l_rx:   db "rx total=", 0
s_l_arp:  db " arp=", 0
s_l_ip:   db " ip=", 0
s_l_oth:  db " other=", 0
s_l_last: db "last type=0x", 0
s_l_len:  db " len=", 0
s_l_from: db " from ", 0
s_l_drv:  db "r8169 sent=", 0
s_l_drv2: db " recv=", 0
s_l_drv3: db " rxerr=", 0
align 8
font:
%include "font8x8.inc"
align 8
gdt: dq 0, 0x00AF9A000000FFFF, 0x00CF92000000FFFF
gdtp: dw 23
      dd gdt

section .bss
align 4096
pml4_table: resb 4096
pdpt:       resb 4096
pds:        resb 4 * 4096
mbi_ptr:    resd 1
fb_base:    resq 1
fb_pitch:   resd 1
fb_type:    resd 1
cols:       resd 1
rows:       resd 1
cur_row:    resd 1
cur_col:    resd 1
cfg_ip:     resd 1
cfg_gw:     resd 1
cfg_dhcp:   resd 1
ipmode:     resd 1
seq:        resd 1
tx_ok:      resd 1
tx_fail:    resd 1
rx_total:   resd 1
rx_arp:     resd 1
rx_ip:      resd 1
rx_other:   resd 1
last_len:   resd 1
last_type:  resd 1
last_src:   resb 8
mac_save:   resb 8
txf:        resb 2048
rxf:        resb 2048
            resb 16384
stack_top:
