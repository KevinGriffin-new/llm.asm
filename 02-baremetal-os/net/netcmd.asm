; ============================================================================
; netcmd.asm - the /net command: network card, address and gateway (NET=1 builds)
;
; Generic network control for the kernel: which card, this machine's address and the
; gateway, and starting or stopping them. It knows nothing about what the network is
; used for. Nothing starts at
; boot: `/net start` brings the card and the stack up, and says what is wrong if it
; cannot, so a card or address problem is reported there and never mixed into
; whatever uses the network afterwards.
;
; /net                        usage, then the state: started or stopped, address,
;                             gateway, and once up the card and its link
; /net ip=a.b.c.d gw=a.b.c.d  set either or both (mask 255.255.255.0); the network
;                             stops until /net start applies the change (the card
;                             is not reset)
; /net ip=dhcp                /net start asks a DHCP server for address, mask and
;                             gateway (gw= is then ignored). The lease is renewed
;                             when the network is next used, not in the background.
; /net start, /net stop       start, or stop using, the network; options and words
;                             can share a line: /net ip=10.0.0.5 start
; The boot options ip= (also ip=dhcp) gw= are the same settings as defaults.
;
; API (System V, callee-saved rbx rbp r12-r15 preserved)
;   int  netcmd(char *line /*rdi*/)
;            the /net command: eax = 1 if line is "/net" or "/net ..." (handled, it
;            writes into the line), 0 if not
;   int  netcmd_opt(const char *key /*rdi*/, const char *val /*rsi*/)
;            one setting (boot option or word): eax = 1 taken, 2 ours but the value
;            was bad (nothing changed), 0 not ours
;   int  netcmd_check(void)
;            eax = 0 if the network is started, -1 (and a message) if not
;   void netcmd_idle(void)
;            for the console's wait loop: when the network is started, answer what has
;            arrived (ARP, ping), so the machine is reachable while it sits at the prompt
;   uint32 net_parse_ip(const char *s /*rsi*/)    "a.b.c.d" -> address in packet byte
;            order, 0 if bad
;   net_print(rsi = string), net_print_u(rsi = number), net_print_ip(edi = address)
;            write to the console
; ============================================================================

global netcmd
global netcmd_opt
global netcmd_check
global netcmd_idle
global net_parse_ip
global net_print
global net_print_u
global net_print_ip
extern str_eq
extern write_cstr
extern write_u64
extern nic_init
extern nic_link
extern nic_type
extern net_init
extern net_announce
extern net_poll
extern dhcp_acquire
extern dhcp_refresh
extern dhcp_ip
extern dhcp_gw
extern dhcp_lease
extern g_tsc_mhz

section .text

; ---------------------------------------------------------------------------
; parse_ip: rsi -> "a.b.c.d" -> eax = address bytes in packet order, 0 = bad
; ---------------------------------------------------------------------------
parse_ip:
net_parse_ip:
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
    cmp     eax, 255
    ja      .bad                        ; before it can wrap around
    inc     rsi
    inc     ecx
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
    je      .last
    cmp     byte [rsi], '.'
    jne     .bad
    inc     rsi
    jmp     .oct
.last:
    cmp     byte [rsi], 0               ; nothing may follow the fourth number
    jne     .bad
    mov     eax, r8d
    ret
.bad:
    xor     eax, eax
    ret

; ---------------------------------------------------------------------------
; netcmd_opt: one key=value setting (a boot option or a /net word)
;   ip= (address or dhcp) gw=;  eax = 1 taken, 2 ours but the value is bad (nothing changed), 0 not ours
; ---------------------------------------------------------------------------
netcmd_opt:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
    lea     rsi, [rel key_ip]
    call    str_eq
    test    eax, eax
    jz      .gw
    mov     rdi, r12
    lea     rsi, [rel val_dhcp]
    call    str_eq
    test    eax, eax
    jz      .static
    mov     dword [rel g_dhcp], 1
    mov     dword [rel g_up], 0
    jmp     .yes
.static:
    mov     rsi, r12
    call    parse_ip
    test    eax, eax
    jz      .badval
    mov     [rel g_ip], eax
    mov     dword [rel g_dhcp], 0
    mov     dword [rel g_up], 0
    jmp     .yes
.gw:
    mov     rdi, rbx
    lea     rsi, [rel key_gw]
    call    str_eq
    test    eax, eax
    jz      .no
    mov     rsi, r12
    call    parse_ip
    test    eax, eax
    jz      .badval
    mov     [rel g_gw], eax
    cmp     dword [rel g_dhcp], 0
    jne     .yes                        ; DHCP supplies the gateway
    mov     dword [rel g_up], 0
    jmp     .yes
.yes:
    mov     eax, 1
    jmp     .ret
.badval:
    mov     eax, 2
    jmp     .ret
.no:
    xor     eax, eax
.ret:
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------------------
; /net [key=value ...] [start|stop]: set or show the address and gateway, start or stop
; ---------------------------------------------------------------------------
netcmd:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi
    xor     r13d, r13d                  ; no option seen yet
    cmp     dword [rbx], '/net'
    jne     .no
    mov     al, [rbx + 4]
    test    al, al
    jz      .help
    cmp     al, ' '
    jne     .no
    lea     r12, [rbx + 4]
.tok:
    cmp     byte [r12], ' '
    jne     .a
    inc     r12
    jmp     .tok
.a: cmp     byte [r12], 0
    jne     .have
    test    r13, r13
    jz      .help                       ; only spaces after /net: same as a bare /net
    jmp     .show
.have:
    mov     r13, r12                    ; key
.f: mov     al, [r12]
    test    al, al
    jz      .noeq
    cmp     al, ' '
    je      .noeq
    cmp     al, '='
    je      .eq
    inc     r12
    jmp     .f
.noeq:                                  ; a word without '=': start, stop, or a mistake
    movzx   eax, byte [r12]
    mov     byte [r12], 0
    push    rax
    mov     rdi, r13
    lea     rsi, [rel w_start]
    call    str_eq
    test    eax, eax
    jz      .w2
    call    netstart
    jmp     .wd
.w2:
    mov     rdi, r13
    lea     rsi, [rel w_stop]
    call    str_eq
    test    eax, eax
    jz      .w3
    call    netstop
    jmp     .wd
.w3:
    lea     rsi, [rel s_n_usage]
    call    puts
.wd:
    pop     rax
    test    al, al
    jz      .show
    inc     r12
    jmp     .tok
.eq:
    mov     byte [r12], 0
    inc     r12
    mov     r14, r12                    ; value
.v: mov     al, [r12]
    test    al, al
    jz      .vend
    cmp     al, ' '
    je      .vend
    inc     r12
    jmp     .v
.vend:
    test    al, al
    jz      .call
    mov     byte [r12], 0
    inc     r12
.call:
    mov     rdi, r13
    mov     rsi, r14
    call    netcmd_opt
    cmp     eax, 1
    je      .tok
    mov     rsi, r13
    cmp     eax, 2
    je      .bad
    lea     rsi, [rel s_n_unknown]
    call    puts
    mov     rsi, r13
    call    puts
    lea     rsi, [rel s_n_nl]
    call    puts
    jmp     .tok
.bad:
    lea     rsi, [rel s_n_bad]
    call    puts
    mov     rsi, r13
    call    puts
    lea     rsi, [rel s_n_nl]
    call    puts
    jmp     .tok
.done:
    jmp     .show
.help:
    lea     rsi, [rel s_n_usage]
    call    puts
.show:
    call    net_status
    mov     eax, 1
    jmp     .out
.no:
    xor     eax, eax
.out:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; net_status: started or stopped, the address and gateway and, once it is up, the card
net_status:
    lea     rsi, [rel s_ns_off]
    cmp     dword [rel g_up], 0
    je      .h0
    lea     rsi, [rel s_ns_on]
.h0:call    puts
    cmp     dword [rel g_dhcp], 0
    jne     .dyn
    mov     edi, [rel g_ip]
    call    pipset
    lea     rsi, [rel s_ns_gw]
    call    puts
    mov     edi, [rel g_gw]
    call    pipset
    jmp     .addr
.dyn:
    cmp     dword [rel g_up], 0
    jne     .leased
    lea     rsi, [rel s_ns_dhcp]        ; nothing leased yet
    call    puts
    jmp     .addr
.leased:
    call    lease_line
.addr:
    lea     rsi, [rel s_n_nl]
    call    puts
    cmp     dword [rel g_nicup], 0
    jne     card_line
    lea     rsi, [rel s_ns_cold]
    call    puts
    lea     rsi, [rel s_n_nl]
    jmp     puts

; lease_line: "a.b.c.d  gw a.b.c.d  (DHCP, lease N s)" for the current lease
lease_line:
    mov     edi, [rel dhcp_ip]
    call    pipset
    lea     rsi, [rel s_ns_gw]
    call    puts
    mov     edi, [rel dhcp_gw]
    call    pipset
    cmp     dword [rel dhcp_lease], -1
    je      .nolimit
    lea     rsi, [rel s_ns_lease]
    call    puts
    mov     esi, [rel dhcp_lease]
    call    putu
    lea     rsi, [rel s_ns_secs]
    jmp     puts
.nolimit:
    lea     rsi, [rel s_ns_forever]
    jmp     puts

; card_line: "Card: <name>, link up|down" (the card must be up)
card_line:
    lea     rsi, [rel s_ns_card]
    call    puts
    mov     eax, [rel nic_type]
    cmp     eax, 6
    ja      .unk
    lea     rdx, [rel nic_names]
    mov     rsi, [rdx + rax*8]
    jmp     .pn
.unk:
    lea     rsi, [rel s_ns_unk]
.pn:call    puts
    lea     rsi, [rel s_ns_link]
    call    puts
    call    nic_link
    lea     rsi, [rel s_linkdown_w]
    test    eax, eax
    jz      .pl
    lea     rsi, [rel s_linkup_w]
.pl:call    puts
    lea     rsi, [rel s_n_nl]
    jmp     puts

; netstart: /net start. Brings the card up if it is not (netup prints why it could
; not) and applies the address; eax 0 = started
netstart:
    cmp     dword [rel g_up], 0
    je      .go
    lea     rsi, [rel s_n_already]
    jmp     puts
.go:
    call    netup
    test    eax, eax
    jnz     .r
    lea     rsi, [rel s_n_started]
    call    puts
    cmp     dword [rel g_dhcp], 0
    je      .r
    lea     rsi, [rel s_ns_got]
    call    puts
    call    lease_line
    lea     rsi, [rel s_n_nl]
    call    puts
.r: ret

; netstop: /net stop. Users of the network refuse until /net start; the card itself is
; left as it is
netstop:
    cmp     dword [rel g_up], 0
    je      .no
    mov     dword [rel g_up], 0
    lea     rsi, [rel s_n_stopped]
    jmp     puts
.no:
    lea     rsi, [rel s_n_notrunning]
    jmp     puts

; netcmd_check: for users of the network. eax 0 = started, -1 = not (said so)
netcmd_check:
    cmp     dword [rel g_up], 0
    jne     .ok
    lea     rsi, [rel s_n_notstarted]
    call    puts
    mov     eax, -1
    ret
.ok:
    cmp     dword [rel g_dhcp], 0
    je      .yes
    call    dhcp_refresh                ; renew the lease if it is due
    test    eax, eax
    jz      .yes
    mov     dword [rel g_up], 0
    lea     rsi, [rel s_n_lost]
    call    puts
    mov     eax, -1
    ret
.yes:
    xor     eax, eax
    ret

; netcmd_idle: net_poll when started, nothing otherwise. Keeps no state of its own.
netcmd_idle:
    cmp     dword [rel g_up], 0
    je      .r
    jmp     net_poll
.r: ret

pipset:                                 ; edi = address or 0 -> "a.b.c.d" / "not set"
    test    edi, edi
    jnz     .p
    lea     rsi, [rel s_ns_unset]
    jmp     puts
.p: jmp     pip


; ---------------------------------------------------------------------------
; small printers: puts(rsi = string), putu(rsi = value), pip(edi = address)
; ---------------------------------------------------------------------------
puts:
    mov     edi, 1
    jmp     write_cstr

putu:
    mov     edi, 1
    jmp     write_u64

pip:
    push    rbx
    push    r12
    mov     r12d, edi
    mov     ebx, 4
.l: movzx   esi, r12b
    call    putu
    shr     r12d, 8
    cmp     ebx, 1
    je      .n
    lea     rsi, [rel s_dot]
    call    puts
.n: dec     ebx
    jnz     .l
    pop     r12
    pop     rbx
    ret


; exported for other modules that print next to /net
net_print:   jmp puts
net_print_u: jmp putu
net_print_ip: jmp pip

; netup: bring the NIC (once) and the stack up; called by netstart. eax 0 = ready, -1 = a
; message was printed
netup:
    push    rbp
    cmp     dword [rel g_dhcp], 0
    jne     .cfg
    cmp     dword [rel g_ip], 0
    jne     .cfg
    lea     rsi, [rel s_noip]
    call    puts
    jmp     .bad
.cfg:
    cmp     dword [rel g_up], 0
    jne     .ok
    mov     ebp, [rel g_tsc_mhz]        ; TSC cycles per us
    cmp     dword [rel g_nicup], 0
    jne     .nic                        ; the card is up already (only the address changed)
    mov     edi, ebp
    call    nic_init
    test    eax, eax
    jg      .nicok
    lea     rsi, [rel s_nonic]
    call    puts
    jmp     .bad
.nicok:
    mov     dword [rel g_nicup], 1
.nic:
    cmp     dword [rel g_dhcp], 0
    je      .fixed
    mov     edi, ebp
    call    dhcp_acquire                ; configures the stack and announces
    test    eax, eax
    jz      .up
    lea     rsi, [rel s_nolease]
    call    puts
    call    card_line                   ; a cable problem shows here
    jmp     .bad
.fixed:
    mov     edi, [rel g_ip]
    mov     esi, [rel g_gw]
    mov     edx, 0x00FFFFFF
    mov     ecx, ebp
    call    net_init
    call    net_announce
.up:
    mov     dword [rel g_up], 1
.ok:
    xor     eax, eax
    pop     rbp
    ret
.bad:
    mov     eax, -1
    pop     rbp
    ret

section .rodata
key_ip:     db "ip", 0
key_gw:     db "gw", 0
val_dhcp:   db "dhcp", 0
s_dot:      db ".", 0
s_noip:     db "Network not configured: /net ip=dhcp, or /net ip=a.b.c.d gw=a.b.c.d, then /net start.", 10, 0
s_nonic:    db "No supported network card (PCI: RTL8168g/gu/h, RTL8139, Intel e1000 / 82574L, Intel I217 / I218 / I219, virtio-net).", 10, 0
s_n_usage:  db "Usage: /net [ip=a.b.c.d|dhcp] [gw=a.b.c.d] [start|stop]", 10, 0
s_n_unknown: db "Unknown option: ", 0
s_n_bad:    db "Bad value for: ", 0
s_n_nl:     db 10, 0
s_n_started: db "Network started.", 10, 0
s_n_already: db "Network is already started.", 10, 0
s_n_stopped: db "Network stopped.", 10, 0
s_n_notrunning: db "Network is not started.", 10, 0
s_n_notstarted: db "Network is not started: set the addresses with /net, then /net start.", 10, 0
w_start:    db "start", 0
w_stop:     db "stop", 0
s_ns_on:    db "Network started: ip ", 0
s_ns_off:   db "Network stopped: ip ", 0
s_ns_gw:    db "  gw ", 0
s_ns_unset: db "not set", 0
s_ns_cold:  db "Card: not started yet (/net start brings it up).", 0
s_ns_card:  db "Card: ", 0
s_ns_unk:   db "unknown", 0
s_ns_link:  db ", link ", 0
s_linkup_w: db "up", 0
s_linkdown_w: db "down (check the cable)", 0
nic_n1:     db "Realtek RTL8168 family (PCI)", 0
nic_n2:     db "Intel e1000 / 82574L (PCI)", 0
nic_n3:     db "Realtek RTL8139 (PCI)", 0
nic_n4:     db "virtio-net (PCI)", 0
nic_n5:     db "USB Ethernet (CDC-ECM)", 0
nic_n6:     db "Intel I217 / I218 / I219 (PCH, PCI)", 0
s_ns_dhcp:  db "DHCP (no lease yet)", 0
s_ns_lease: db "  (DHCP, lease ", 0
s_ns_secs:  db " s)", 0
s_ns_forever: db "  (DHCP, no expiry)", 0
s_ns_got:   db "Address: ", 0
s_nolease:  db "No DHCP answer. Check the cable and the server, or set /net ip=a.b.c.d gw=a.b.c.d.", 10, 0
s_n_lost:   db "The DHCP lease ended and could not be renewed; the network is stopped.", 10, 0
align 8
nic_names:  dq s_ns_unk, nic_n1, nic_n2, nic_n3, nic_n4, nic_n5, nic_n6

section .bss
align 8
g_ip:       resd 1
g_gw:       resd 1
g_up:       resd 1                  ; address configured and the stack ready
g_nicup:    resd 1                  ; the card was brought up
g_dhcp:     resd 1                  ; ip=dhcp
