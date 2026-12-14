; ============================================================================
; nic.asm - pick whichever supported NIC is present and expose one interface
;
; Tries the drivers in the table at the end of this file, in order, and keeps the first
; whose init finds a card. netstack.asm talks to this layer only, so it runs unchanged
; on any card. A driver is one file in drivers/ exporting NAME_init, NAME_link, NAME_send,
; NAME_recv and a 6-byte NAME_mac, plus one NIC line in the table.
;
;   int nic_init(uint32 tsc_mhz /*edi*/)  eax = the driver's id (the third
;                                         column of its table row), -1 none. 0 from a driver's init = found.
;   int nic_link(void)                    1 = link up
;   int nic_send(void *frame, uint32 len) 0 = sent, -1 = not (see the driver)
;   int nic_recv(void *buf, uint32 max)   frame length, 0 = none
;   nic_mac                               6 bytes, valid after nic_init
;   nic_type                              dword, same value nic_init returned
;   nic_skip_pci                          dword: set non-zero before nic_init to skip the
;                                         drivers marked PCI (go straight to the others)
; ============================================================================
global nic_init
global nic_link
global nic_send
global nic_recv
global nic_mac
global nic_type
global nic_skip_pci
extern nic_tscmhz

; one table row: driver prefix, 1 if it is a PCI card, the driver's id. The id is what
; nic_type reports; it does not depend on which drivers are linked in.
%macro NIC 3
extern %1_init, %1_link, %1_send, %1_recv, %1_mac
    dq      %1_init, %1_link, %1_send, %1_recv, %1_mac, %2, %3
%endmacro
%define NIC_ROW 56
%define NIC_INIT 0
%define NIC_LINK 8
%define NIC_SEND 16
%define NIC_RECV 24
%define NIC_MAC  32
%define NIC_PCI  40
%define NIC_ID   48
%define NIC_COUNT ((nic_drivers_end - nic_drivers) / NIC_ROW)

section .text
nic_init:
    push    rbx
    mov     ebx, edi                    ; the drivers keep rbx; everything else is kept in memory
    mov     [rel nic_tscmhz], edi       ; the drivers' delays (nicutil.asm) use it
    mov     dword [rel nic_type], -1
    mov     dword [rel nic_try], 0
.l: mov     eax, [rel nic_try]
    cmp     eax, NIC_COUNT
    jae     .none
    imul    edx, eax, NIC_ROW
    lea     r8, [rel nic_drivers]
    add     r8, rdx
    cmp     qword [r8 + NIC_PCI], 0
    je      .try
    cmp     dword [rel nic_skip_pci], 0 ; set by the consumer to go straight to a non-PCI adapter
    jne     .next
.try:
    mov     edi, ebx
    call    [r8 + NIC_INIT]
    test    eax, eax
    jz      .found
.next:
    inc     dword [rel nic_try]
    jmp     .l
.found:
    mov     eax, [rel nic_try]
    mov     [rel nic_row], eax
    imul    edx, eax, NIC_ROW
    lea     r8, [rel nic_drivers]
    mov     eax, [r8 + rdx + NIC_ID]
    mov     [rel nic_type], eax
    mov     rsi, [r8 + rdx + NIC_MAC]
    lea     rdi, [rel nic_mac]
    mov     ecx, 6
    cld
    rep     movsb
.none:
    mov     eax, [rel nic_type]
    pop     rbx
    ret

; the three calls below jump to the chosen driver's function with the caller's arguments
nic_link:
    mov     ecx, NIC_LINK
    xor     eax, eax                    ; result when no card
    jmp     nic_dispatch
nic_send:
    mov     ecx, NIC_SEND
    mov     eax, -1
    jmp     nic_dispatch
nic_recv:
    mov     ecx, NIC_RECV
    xor     eax, eax
nic_dispatch:                           ; ecx = column, eax = result if there is no card
    cmp     dword [rel nic_type], -1
    je      .no
    imul    edx, [rel nic_row], NIC_ROW
    lea     r8, [rel nic_drivers]
    add     r8, rdx
    jmp     [r8 + rcx]
.no:
    ret

section .rodata
align 8
nic_drivers:
NIC vnet, 1, 4
NIC i219, 1, 6                          ; Intel I217 / I218 / I219 (drivers/i219.asm)
nic_drivers_end:

section .bss
nic_mac:        resb 8
nic_type:       resd 1
nic_skip_pci:   resd 1
nic_try:        resd 1
nic_row:        resd 1
