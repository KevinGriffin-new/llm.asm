; ============================================================================
; i219.asm - Intel I217 / I218 / I219 (the "PCH LAN" Ethernet ports), polled, raw frames
;
; The onboard gigabit port of most Intel desktop and laptop chipsets since 2013 (8 series
; through the current ones). One driver, nic.asm id 6. It does not handle the PCI-card
; e1000 / 82574L family: those are a different, simpler start-up (see e1000.asm in the
; open "three PCI network cards" change).
;
; Same API shape as the other NIC drivers (see ../README.md):
;   int i219_init(uint32 tsc_mhz /*edi*/)    eax 0 = a card is up, -1 = none / failed
;   int i219_link(void)                      eax 1 = link up (a change is logged)
;   int i219_send(void *frame, uint32 len)   eax 0 = queued, -1 = ring full / bad length
;   int i219_recv(void *buf, uint32 max)     eax = frame length copied, 0 = none
;   i219_mac                                 6 bytes
;   i219_info                                dwords: device id, flags, PHY id, last STATUS
;
; Every start-up step is logged on COM1 ("[i219] ...", nicutil.asm nic_log_*; off unless
; nic_log_on is set, see NIC_LOG in the Makefile), so a first run on a new board can be
; read off the serial console.
;
; Provenance. The comments and the assembly are this project's own and are under the
; repository's MIT license. The start-up sequence (which registers, in which order, with
; which waits) and the device-id table follow the FreeBSD em(4) driver, sys/dev/e1000
; (SPDX BSD-3-Clause; the notice is reproduced at the end of this header). Where a step
; has a FreeBSD counterpart it is named below as file:function. Steps with no
; FreeBSD counterpart (PCI power state, MDIC polling, ring setup, the polled receive and
; transmit paths) are this project's own.
;
; What init does, in order (FreeBSD file:function in brackets):
;   - PCI: memory space on; the function brought to D0 if a previous OS left it in D3
;     (PCI power-management capability, PMCSR; not in FreeBSD, which relies on the bus code).
;     Bus mastering is switched on only after the reset (and, if needed, for the ring
;     flush below), so a card the firmware left running cannot DMA into memory before then
;     [if_em.c:em_if_init does the same: em_reset, then em_enable_pci_busmaster].
;   - interrupts masked, ICR read [e1000_ich8lan.c:e1000_reset_hw_ich8lan]
;   - I219 (F_SPT): FEXTNVM11.DISABLE_MULR_FIX set, and, when PCI config 0xE4 bit 8 says
;     a descriptor ring was left in flight, the transmit then the receive ring flush
;     [if_em.c:em_flush_desc_rings, em_flush_tx_ring, em_flush_rx_ring]
;   - RCTL = 0, TCTL = PSP, 10 ms [e1000_reset_hw_ich8lan]
;   - ULP exit (F_ULP), through the ME when FWSM.FW_VALID: H2ME.ULP cleared with ENFORCE_SETTINGS,
;     wait for FWSM.ULP_CFG_DONE to clear (up to 2.5 s) [e1000_disable_ulp_lpt_lp, ME branch]
;   - PHY reachable over MDIC with the PHY semaphore (EXTCNF_CTRL.SWFLAG) held? [e1000_acquire_
;     swflag_ich8lan, e1000_phy_is_accessible_pchlan]. If not: CTRL_EXT.FORCE_SMBUS and 50 ms,
;     then, unless the ME blocks PHY reset (FWSM.RSPCIPHY clear for 300 ms), a LANPHYPC toggle
;     and FORCE_SMBUS cleared again [e1000_init_phy_workarounds_pchlan, e1000_toggle_lanphypc_pch_lpt,
;     e1000_check_reset_block_ich8lan]. With no ME, SMBus mode is also unforced in the PHY
;     (CV_SMB_CTRL, page 769 register 23) and then in the MAC once the PHY answers
;     [e1000_phy_is_accessible_pchlan]
;   - global reset, CTRL.RST with the PHY semaphore held and a PCI config read written to
;     STRAP before and after, nothing touched for 20 ms [e1000_reset_hw_ich8lan]. CTRL.PHY_RST is
;     NOT set: a PHY reset needs the PHY post-reset configuration (LCD / OEM bits,
;     [e1000_post_phy_reset_ich8lan]), which this driver does not have, so the PHY keeps the
;     state firmware left it in. Consequently STATUS.LAN_INIT_DONE is not waited for: it is only
;     awaited after a reset with PHY_RST [e1000_reset_hw_ich8lan, e1000_get_cfg_done_ich8lan]
;   - KABGTXD.BGSQLBIAS set [e1000_reset_hw_ich8lan]; CTRL_EXT.DRV_LOAD set, which tells the
;     ME a driver owns the port [if_em.c:em_get_hw_control]
;   - link: CTRL.SLU set, FRCSPD / FRCDPX clear [e1000_setup_copper_link_ich8lan]
;   - MAC address from RAL0/RAH0 (the hardware loads them from the NVM at reset) and the
;     multicast table zeroed [e1000_read_mac_addr_generic, e1000_init_rx_addrs_generic,
;     e1000_init_hw_ich8lan]
;   - transmit: TIPG (IPGT 8, IPGR1 8, IPGR2 6) and TCTL (collision threshold 15, distance 63,
;     PSP, RTLC) [if_em.c:em_initialize_transmit_unit, e1000_mac.c:e1000_config_collision_dist_generic];
;     receive: RCTL with broadcast accept, CRC strip, 2048-byte buffers [em_initialize_receive_unit]
; Not done: the ME-less ULP clean-up in the PHY (HV_PM_CTRL, I218_ULP_CONFIG1, FEXTNVM7), gating
; of the hardware PHY configuration, K1 / PLL / EEE configuration, the K1 exit timeout of
; Meteor Lake and later, the Sunrise Point TARC0 / IOSFPC errata, descriptor write-back
; thresholds, RO_DIS, and any NVM access (the MAC comes from RAL0/RAH0).
;
; Rings and buffers are in .bss (below 4 GiB, identity-mapped); registers through nic_map.
;
; The FreeBSD notice:
;   Copyright (c) 2001-2020, Intel Corporation
;   All rights reserved.
;
;   Redistribution and use in source and binary forms, with or without
;   modification, are permitted provided that the following conditions are met:
;
;   1. Redistributions of source code must retain the above copyright notice,
;   this list of conditions and the following disclaimer.
;
;   2. Redistributions in binary form must reproduce the above copyright
;   notice, this list of conditions and the following disclaimer in the
;   documentation and/or other materials provided with the distribution.
;
;   3. Neither the name of the Intel Corporation nor the names of its
;   contributors may be used to endorse or promote products derived from
;   this software without specific prior written permission.
;
;   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
;   AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
;   IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
;   ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
;   LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
;   CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
;   SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
;   INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
;   CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
;   ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
;   POSSIBILITY OF SUCH DAMAGE.
; ============================================================================

global i219_init, i219_link, i219_send, i219_recv, i219_mac
global i219_info
extern pci_scan_start, pci_scan_next, pci_enable, pci_cfg_rd, pci_cfg_wr, pci_bar, pci_cap_find
extern nic_map, nic_udelay
extern nic_log_s, nic_log_x, nic_log_mac, nic_log_nl

%define RXN         32                  ; receive descriptors (power of two)
%define TXN         16                  ; transmit descriptors (power of two)
%define BUFSZ       2048

; registers (BAR0)
%define CTRL        0x0000
%define STATUS      0x0008
%define STRAP       0x000C              ; read-only; written with a config read to order it (see reset)
%define CTRL_EXT    0x0018
%define MDIC        0x0020
%define FEXTNVM3    0x003C
%define ICR         0x00C0
%define IMC         0x00D8
%define RCTL        0x0100
%define TCTL        0x0400
%define TIPG        0x0410
%define EXTCNF_CTRL 0x0F00
%define KABGTXD     0x3004
%define RDBAL       0x2800
%define RDBAH       0x2804
%define RDLEN       0x2808
%define RDH         0x2810
%define RDT         0x2818
%define RXDCTL      0x2828
%define TDBAL       0x3800
%define TDBAH       0x3804
%define TDLEN       0x3808
%define TDH         0x3810
%define TDT         0x3818
%define TXDCTL      0x3828
%define MTA         0x5200
%define RAL0        0x5400
%define RAH0        0x5404
%define H2ME        0x5B50
%define FWSM        0x5B54
%define FEXTNVM11   0x5BBC

; bits
%define CTRL_LRST       (1 << 3)
%define CTRL_SLU        (1 << 6)
%define CTRL_FRCSPD     (1 << 11)
%define CTRL_FRCDPLX    (1 << 12)
%define CTRL_LANPHYPC_OVR (1 << 16)
%define CTRL_LANPHYPC_VAL (1 << 17)
%define CTRL_RST        (1 << 26)
%define CTRL_VME        (1 << 30)
%define CTRL_PHY_RST    (1 << 31)
%define STATUS_LU       (1 << 1)
%define STATUS_LAN_INIT_DONE (1 << 9)
%define CTRL_EXT_LPCD   (1 << 2)
%define CTRL_EXT_FORCE_SMBUS (1 << 11)
%define CTRL_EXT_DRV_LOAD (1 << 28)
%define MDIC_OP_READ    (1 << 27)
%define MDIC_OP_WRITE   (1 << 26)
%define MDIC_READY      (1 << 28)
%define MDIC_ERROR      (1 << 30)
%define EXTCNF_SWFLAG   (1 << 5)
%define FWSM_RSPCIPHY   (1 << 6)
%define FWSM_ULP_CFG_DONE (1 << 10)
%define FWSM_FW_VALID   (1 << 15)
%define H2ME_ULP        (1 << 11)
%define H2ME_ENFORCE    (1 << 12)
%define FEXTNVM11_MULR  (1 << 13)       ; DISABLE_MULR_FIX
%define KABGTXD_BGSQLBIAS 0x00050000
%define RCTL_EN         (1 << 1)
%define RCTL_BAM        (1 << 15)
%define RCTL_SECRC      (1 << 26)
%define TCTL_EN         (1 << 1)
%define TCTL_PSP        (1 << 3)
%define TCTL_RTLC       (1 << 24)       ; retransmit on late collision
%define TCTL_CT_MASK    (0xFF << 4)
%define TCTL_COLD_MASK  (0x3FF << 12)
%define TCTL_CT         (0x0F << 4)     ; collision threshold 15
%define TCTL_COLD       (63 << 12)      ; collision distance 63
%define TIPG_VAL        0x00602008      ; IPGT 8 (copper), IPGR1 8, IPGR2 6
%define TXD_EOP_IFCS_RS 0x0B
%define DESC_DD         0x01
%define RXD_EOP         0x02
%define PCI_DESC_RING_STATUS 0xE4
%define FLUSH_DESC_REQUIRED  0x100

; per-device flags (the id table at the end)
%define F_SPT   2       ; Sunrise Point and later (every I219): FEXTNVM11 fix, ring flush before reset
%define F_ULP   4       ; may be in ULP: I218 (not LM2 / V2) and later; not I217

; ---- logging (all registers kept) -----------------------------------------
%macro LOGL 1                           ; "[i219] text" + newline
    push    rsi
    lea     rsi, [rel %%s]
    call    nic_log_s
    call    nic_log_nl
    pop     rsi
    [section .rodata]
%%s: db "[i219] ", %1, 0
    __SECT__
%endmacro
%macro LOGB 1                           ; "[i219] text", line stays open
    push    rsi
    lea     rsi, [rel %%s]
    call    nic_log_s
    pop     rsi
    [section .rodata]
%%s: db "[i219] ", %1, 0
    __SECT__
%endmacro
%macro LOGV 2                           ; " name=" + 8 hex digits of a 32-bit operand
    push    rsi
    push    rdx
    mov     edx, %2
    lea     rsi, [rel %%s]
    call    nic_log_s
    call    nic_log_x
    pop     rdx
    pop     rsi
    [section .rodata]
%%s: db %1, 0
    __SECT__
%endmacro
%macro LOGE 0
    call    nic_log_nl
%endmacro

section .text

; ---------------------------------------------------------------------------
; small helpers: they keep every register except the ones named
; ---------------------------------------------------------------------------
mdelay:                                 ; edi = milliseconds
    push    rax
    push    rcx
    push    rdi
.l: mov     ecx, 1000
    call    nic_udelay
    dec     edi
    jnz     .l
    pop     rdi
    pop     rcx
    pop     rax
    ret

udelay:                                 ; edi = microseconds (> 0)
    push    rax
    push    rcx
    mov     ecx, edi
    call    nic_udelay
    pop     rcx
    pop     rax
    ret

cfg_rd:                                 ; eax = config dword at esi (r15d = cfg address)
    push    rcx
    push    rdx
    push    rdi
    mov     edi, r15d
    call    pci_cfg_rd
    pop     rdi
    pop     rdx
    pop     rcx
    ret

cfg_order:                              ; PCH: a config read written to STRAP (FreeBSD: orders
    push    rsi                         ; the config cycle around the global reset)
    xor     esi, esi
    call    cfg_rd
    mov     [r14 + STRAP], eax
    pop     rsi
    ret

; ---------------------------------------------------------------------------
; MDIC: esi = PHY address, edi = register; eax = value (16 bits) or -1
; ---------------------------------------------------------------------------
mdic_rd:
    push    rcx
    push    rdx
    mov     eax, edi
    and     eax, 0x1F
    shl     eax, 16
    mov     edx, esi
    and     edx, 0x1F
    shl     edx, 21
    or      eax, edx
    or      eax, MDIC_OP_READ
    jmp     mdic_go
mdic_wr:                                ; edx = value; eax 0 or -1
    push    rcx
    push    rdx
    movzx   eax, dx
    mov     ecx, edi
    and     ecx, 0x1F
    shl     ecx, 16
    or      eax, ecx
    mov     ecx, esi
    and     ecx, 0x1F
    shl     ecx, 21
    or      eax, ecx
    or      eax, MDIC_OP_WRITE
mdic_go:
    mov     [r14 + MDIC], eax
    mov     edx, 2000                   ; 2000 x 50 us = 100 ms
.p: push    rdi
    mov     edi, 50
    call    udelay
    pop     rdi
    mov     eax, [r14 + MDIC]
    test    eax, MDIC_READY
    jnz     .done
    dec     edx
    jnz     .p
    mov     eax, -1
    jmp     .ret
.done:
    test    eax, MDIC_ERROR
    jz      .ok
    mov     eax, -1
    jmp     .ret
.ok:movzx   eax, ax
.ret:
    push    rdi                         ; 100 us between MDIC transactions, so the next one cannot
    mov     edi, 100                    ; return this one's data (FreeBSD does this on 82579 only;
    call    udelay                      ; the longer gap here is harmless)
    pop     rdi
    pop     rdx
    pop     rcx
    ret

; ---------------------------------------------------------------------------
; SWFLAG (EXTCNF_CTRL bit 5): the software / firmware semaphore for the PHY
; (FreeBSD e1000_acquire_swflag_ich8lan: up to 100 ms to see it free, then up to 1 s to be granted it)
; eax = 0 held, -1 not
; ---------------------------------------------------------------------------
swflag_get:
    push    rcx
    push    rdi
    mov     edi, 1
    mov     ecx, 100                    ; up to 100 ms for someone else to let go
.w1:mov     eax, [r14 + EXTCNF_CTRL]
    test    eax, EXTCNF_SWFLAG
    jz      .take
    call    mdelay
    dec     ecx
    jnz     .w1
    LOGB    "SWFLAG busy (held by software or a previous driver)"
    LOGV    " extcnf=", [r14 + EXTCNF_CTRL]
    LOGV    " fwsm=", [r14 + FWSM]
    LOGE
    jmp     .no
.take:
    or      eax, EXTCNF_SWFLAG
    mov     [r14 + EXTCNF_CTRL], eax
    mov     ecx, 1000                   ; up to 1 s for the hardware to grant it
.w2:mov     eax, [r14 + EXTCNF_CTRL]
    test    eax, EXTCNF_SWFLAG
    jnz     .yes
    call    mdelay
    dec     ecx
    jnz     .w2
    LOGB    "SWFLAG not granted (the ME or hardware holds the PHY)"
    LOGV    " extcnf=", [r14 + EXTCNF_CTRL]
    LOGV    " fwsm=", [r14 + FWSM]
    LOGE
    and     dword [r14 + EXTCNF_CTRL], ~EXTCNF_SWFLAG
.no:mov     eax, -1
    jmp     .r
.yes:
    xor     eax, eax
.r: pop     rdi
    pop     rcx
    ret

swflag_put:
    push    rax
    mov     eax, [r14 + EXTCNF_CTRL]
    test    eax, EXTCNF_SWFLAG
    jz      .r
    and     eax, ~EXTCNF_SWFLAG
    mov     [r14 + EXTCNF_CTRL], eax
.r: pop     rax
    ret

; phy_ok: eax 1 if the PHY answers its id (two tries), 0 if not. PHY address 2, SWFLAG held
; (FreeBSD e1000_phy_is_accessible_pchlan; address 2 is e1000_get_phy_addr_for_hv_page for page 0).
phy_ok:
    push    rcx
    push    rsi
    push    rdi
    mov     ecx, 2
.t: mov     esi, [rel g_phyaddr]
    mov     edi, 2                      ; PHY_ID1
    call    mdic_rd
    cmp     eax, 0xFFFF
    jae     .next                       ; -1 or 0xFFFF
    shl     eax, 16
    mov     [rel i219_info + 8], eax
    mov     edi, 3                      ; PHY_ID2
    call    mdic_rd
    cmp     eax, 0xFFFF
    jae     .next
    or      [rel i219_info + 8], eax
    mov     eax, 1
    jmp     .r
.next:
    dec     ecx
    jnz     .t
    mov     dword [rel i219_info + 8], 0
    xor     eax, eax
.r: pop     rdi
    pop     rsi
    pop     rcx
    ret

; phy_dump: one log line with the PHY id, BMCR and BMSR (takes SWFLAG itself)
phy_dump:
    push    rax
    push    rsi
    push    rdi
    call    swflag_get
    test    eax, eax
    jnz     .r

    LOGB    "phy"
    LOGV    " addr=", [rel g_phyaddr]
    mov     esi, [rel g_phyaddr]
    mov     edi, 2
    call    mdic_rd
    LOGV    " id1=", eax
    mov     edi, 3
    call    mdic_rd
    LOGV    " id2=", eax
    mov     edi, 0
    call    mdic_rd
    LOGV    " bmcr=", eax
    mov     edi, 1
    call    mdic_rd
    LOGV    " bmsr=", eax
    LOGE
    call    swflag_put
.r: pop     rdi
    pop     rsi
    pop     rax
    ret

; ---------------------------------------------------------------------------
; I219: empty the descriptor rings before reset when the hardware asks for it
; (PCI config 0xE4 bit 8; FreeBSD if_em.c em_flush_desc_rings / em_flush_tx_ring /
; em_flush_rx_ring). Unlike FreeBSD, which runs with its own rings already set up, the rings
; are pointed at this driver's own memory first, so a ring left by firmware (whose memory
; may since have been reused) is never fetched. The flush is DMA, so it needs bus mastering,
; which is otherwise left off until after the reset.
; ---------------------------------------------------------------------------
flush_rings:
    push    rax
    push    rdi
    push    rsi
    mov     esi, PCI_DESC_RING_STATUS
    call    cfg_rd
    movzx   eax, ax
    LOGB    "flush check"
    LOGV    " ring_status=", eax
    LOGV    " tdlen=", [r14 + TDLEN]
    LOGV    " rdlen=", [r14 + RDLEN]
    LOGE
    test    eax, FLUSH_DESC_REQUIRED
    jz      .done
    cmp     dword [r14 + TDLEN], 0
    je      .done
    LOGL    "flush: FLUSH_DESC_REQUIRED set, flushing the transmit ring"
    push    rcx
    push    rdx
    mov     edi, r15d                   ; bus master on for the flush (memory is on already)
    mov     esi, 0x06
    call    pci_enable
    pop     rdx
    pop     rcx
    ; transmit: one dummy 512-byte descriptor (its data is the ring itself)
    and     dword [r14 + TCTL], ~TCTL_EN
    lea     rdi, [rel tx_ring]
    mov     [rdi], rdi                  ; buffer address = the ring
    mov     dword [rdi + 8], 0x02000000 | 512   ; IFCS | length 512
    mov     dword [rdi + 12], 0
    sfence
    lea     rax, [rel tx_ring]
    mov     [r14 + TDBAL], eax
    shr     rax, 32
    mov     [r14 + TDBAH], eax
    mov     dword [r14 + TDLEN], TXN * 16
    mov     dword [r14 + TDH], 0
    mov     dword [r14 + TDT], 0
    or      dword [r14 + TCTL], TCTL_EN
    mov     dword [r14 + TDT], 1
    mov     edi, 250
    call    udelay
    mov     esi, PCI_DESC_RING_STATUS
    call    cfg_rd
    movzx   eax, ax
    LOGB    "flush: after transmit"
    LOGV    " ring_status=", eax
    LOGE
    test    eax, FLUSH_DESC_REQUIRED
    jz      .done
    LOGL    "flush: still required, flushing the receive ring"
    ; receive: our (empty) ring, prefetch threshold 31, host threshold 1, in descriptor units,
    ; enabled for a moment (em_flush_rx_ring)
    and     dword [r14 + RCTL], ~RCTL_EN
    lea     rax, [rel rx_ring]
    mov     [r14 + RDBAL], eax
    shr     rax, 32
    mov     [r14 + RDBAH], eax
    mov     dword [r14 + RDLEN], RXN * 16
    mov     dword [r14 + RDH], 0
    mov     dword [r14 + RDT], 0        ; head == tail: no buffer offered, nothing is written
    mov     edi, 150
    call    udelay
    mov     eax, [r14 + RXDCTL]
    and     eax, 0xFFFFC000
    or      eax, 0x1F | (1 << 8) | (1 << 24)   ; 1 << 24: thresholds count descriptors
    mov     [r14 + RXDCTL], eax
    or      dword [r14 + RCTL], RCTL_EN
    call    udelay
    and     dword [r14 + RCTL], ~RCTL_EN
    mov     esi, PCI_DESC_RING_STATUS
    call    cfg_rd
    movzx   eax, ax
    LOGB    "flush: after receive"
    LOGV    " ring_status=", eax
    LOGE
.done:
    pop     rsi
    pop     rdi
    pop     rax
    ret

; ---------------------------------------------------------------------------
; leave ULP and make sure the MAC can reach the PHY (see the header)
; ---------------------------------------------------------------------------
lanphypc_toggle:                         ; FreeBSD e1000_toggle_lanphypc_pch_lpt (LPT and later)
    push    rax
    push    rcx
    push    rdi
    LOGL    "LANPHYPC toggle (power-cycles the PHY)"
    mov     eax, [r14 + FEXTNVM3]       ; PHY config counter: 50 ms
    and     eax, ~0x0C000000
    or      eax, 0x08000000
    mov     [r14 + FEXTNVM3], eax
    mov     eax, [r14 + CTRL]
    or      eax, CTRL_LANPHYPC_OVR
    and     eax, ~CTRL_LANPHYPC_VAL
    mov     [r14 + CTRL], eax
    mov     ecx, [r14 + STATUS]         ; flush
    mov     edi, 1
    call    mdelay
    and     eax, ~CTRL_LANPHYPC_OVR
    mov     [r14 + CTRL], eax
    mov     ecx, [r14 + STATUS]
    mov     ecx, 21
    mov     edi, 5
.w: call    mdelay
    test    dword [r14 + CTRL_EXT], CTRL_EXT_LPCD
    jnz     .d
    dec     ecx
    jnz     .w
    LOGL    "LANPHYPC: LPCD never set"
.d: mov     edi, 30
    call    mdelay
    LOGB    "LANPHYPC done"
    LOGV    " ctrl_ext=", [r14 + CTRL_EXT]
    LOGE
    pop     rdi
    pop     rcx
    pop     rax
    ret

smbus_unforce:                          ; ME absent: SMBus mode off in the PHY, then the MAC
    push    rax                         ; (SWFLAG held; FreeBSD e1000_phy_is_accessible_pchlan)
    push    rdx
    push    rsi
    push    rdi
    mov     esi, 1                      ; CV_SMB_CTRL = PHY page 769 register 23, address 1
    mov     edi, 0x1F                   ; page select: page << 5
    mov     edx, 769 << 5
    call    mdic_wr
    mov     edi, 23
    call    mdic_rd
    LOGB    "smbus unforce"
    LOGV    " cv_smb_ctrl=", eax
    cmp     eax, -1
    je      .mac
    mov     edx, eax
    and     edx, ~1                     ; CV_SMB_CTRL_FORCE_SMBUS
    call    mdic_wr
.mac:
    and     dword [r14 + CTRL_EXT], ~CTRL_EXT_FORCE_SMBUS
    LOGV    " ctrl_ext=", [r14 + CTRL_EXT]
    LOGE
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rax
    ret

pch_phy_wake:                            ; FreeBSD e1000_disable_ulp_lpt_lp (ME branch) and
    push    rax                         ; e1000_init_phy_workarounds_pchlan
    push    rbx
    push    rcx
    push    rdi
    mov     ebx, [r14 + FWSM]
    LOGB    "pch"
    LOGV    " fwsm=", ebx
    LOGV    " h2me=", [r14 + H2ME]
    LOGV    " extcnf=", [r14 + EXTCNF_CTRL]
    LOGV    " ctrl_ext=", [r14 + CTRL_EXT]
    LOGE
    test    r13d, F_ULP
    jz      .phy
    test    ebx, FWSM_FW_VALID
    jz      .nome
    LOGL    "ULP: asking the ME to leave ULP (H2ME)"
    mov     eax, [r14 + H2ME]
    and     eax, ~H2ME_ULP
    or      eax, H2ME_ENFORCE
    mov     [r14 + H2ME], eax
    xor     ecx, ecx
    mov     edi, 10
.ulp:
    test    dword [r14 + FWSM], FWSM_ULP_CFG_DONE
    jz      .ulpd
    call    mdelay
    inc     ecx
    cmp     ecx, 250
    jb      .ulp
    LOGL    "ULP: ULP_CFG_DONE did not clear in 2.5 s"
.ulpd:
    and     dword [r14 + H2ME], ~H2ME_ENFORCE
    LOGB    "ULP: done"
    LOGV    " waited_10ms=", ecx
    LOGV    " fwsm=", [r14 + FWSM]
    LOGE
    jmp     .phy
.nome:
    LOGL    "ULP: no ME firmware (FWSM.FW_VALID=0); relying on the LANPHYPC path if the PHY is silent"
.phy:
    call    swflag_get
    test    eax, eax
    jnz     .out0
    call    phy_ok
    test    eax, eax
    jnz     .ok
    LOGL    "PHY silent: forcing SMBus mode in the MAC"
    or      dword [r14 + CTRL_EXT], CTRL_EXT_FORCE_SMBUS
    mov     edi, 50
    call    mdelay
    call    phy_ok
    test    eax, eax
    jnz     .ok
    mov     ecx, 31                     ; PHY reset blocked by the ME? (RSPCIPHY clear)
    mov     edi, 10
.blk:
    test    dword [r14 + FWSM], FWSM_RSPCIPHY
    jnz     .tog
    call    mdelay
    dec     ecx
    jnz     .blk
    LOGL    "PHY silent and the ME blocks PHY reset: cannot toggle LANPHYPC"
    jmp     .fail
.tog:
    call    lanphypc_toggle
    call    phy_ok
    test    eax, eax
    jnz     .ok
    and     dword [r14 + CTRL_EXT], ~CTRL_EXT_FORCE_SMBUS
    call    phy_ok
    test    eax, eax
    jnz     .ok
.fail:
    LOGL    "PHY still silent: the link will probably stay down (try a power cycle)"
    jmp     .out
.ok:
    LOGB    "PHY answers"
    LOGV    " phy_id=", [rel i219_info + 8]
    LOGE
    test    ebx, FWSM_FW_VALID
    jnz     .out
    call    smbus_unforce
.out:
    call    swflag_put
.out0:
    pop     rdi
    pop     rcx
    pop     rbx
    pop     rax
    ret

; mac_valid: rsi = 6 bytes; eax 1 if usable (not zero, not multicast, not all ones)
mac_valid:
    push    rcx
    push    rdx
    xor     eax, eax
    test    byte [rsi], 1
    jnz     .r
    mov     ecx, [rsi]
    movzx   edx, word [rsi + 4]
    mov     eax, ecx
    or      eax, edx
    jz      .r
    xor     eax, eax
    cmp     ecx, -1
    jne     .ok
    cmp     edx, 0xFFFF
    je      .r
.ok:mov     eax, 1
.r: pop     rdx
    pop     rcx
    ret

; ---------------------------------------------------------------------------
; init
; ---------------------------------------------------------------------------
i219_init:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    cld
    mov     byte [rel g_ready], 0
    call    pci_scan_start
.scan:
    call    pci_scan_next
    cmp     eax, -1
    je      .none
    cmp     dx, 0x8086
    jne     .scan
    mov     r15d, eax
    shr     edx, 16
    mov     r12d, edx
    lea     rsi, [rel i219_ids]
.id:movzx   eax, word [rsi]
    test    eax, eax
    jz      .scan
    cmp     eax, r12d
    je      .hit
    add     rsi, 4
    jmp     .id
.hit:
    movzx   r13d, word [rsi + 2]
    mov     [rel i219_info], r12d
    mov     [rel i219_info + 4], r13d
    mov     dword [rel g_phyaddr], 2    ; the PHY's MDIO address for its ordinary registers
    mov     eax, r15d
    shr     eax, 8                      ; bus:dev.fn as bb dd f packed (cfg >> 8)
    LOGB    "found 8086:"
    LOGV    "", r12d
    LOGV    " pci(bus<<8|dev<<3|fn)=", eax
    LOGV    " flags=", r13d
    LOGE

    mov     edi, r15d                   ; memory space only; bus master comes after the reset
    mov     esi, 0x02
    call    pci_enable
    mov     edi, r15d                   ; D0
    mov     esi, 0x01
    call    pci_cap_find
    test    eax, eax
    jz      .d0
    lea     ebx, [rax + 4]
    mov     esi, ebx
    call    cfg_rd
    LOGB    "pci pmcsr"
    LOGV    "=", eax
    LOGE
    test    eax, 3
    jz      .d0
    and     eax, ~0x8003                ; to D0 (leave PME status alone: bit 15 is RW1C)
    mov     r8d, eax
    mov     edi, r15d
    mov     esi, ebx
    call    pci_cfg_wr
    mov     edi, 10
    call    mdelay
    LOGL    "pci: brought to D0 from a low-power state"
    mov     edi, r15d                   ; a D3 -> D0 move can clear the command register
    mov     esi, 0x02
    call    pci_enable
.d0:
    mov     edi, r15d
    xor     esi, esi
    call    pci_bar
    test    rax, rax
    jz      .nobar
    mov     rbx, rax
    LOGB    "bar0"
    mov     rdx, rbx
    shr     rdx, 32
    LOGV    "=", edx
    LOGV    ":", ebx
    LOGE
    mov     rdi, rbx
    call    nic_map
    test    rax, rax
    jz      .nomap
    mov     r14, rax
    mov     [rel g_mmio], rax
    mov     eax, [r14 + STATUS]
    cmp     eax, -1
    je      .dead
    LOGB    "state"
    LOGV    " ctrl=", [r14 + CTRL]
    LOGV    " status=", [r14 + STATUS]
    LOGV    " ctrl_ext=", [r14 + CTRL_EXT]
    LOGV    " rctl=", [r14 + RCTL]
    LOGV    " tctl=", [r14 + TCTL]
    LOGE

    ; the MAC the firmware loaded, kept in case the reset leaves RAL0/RAH0 empty
    mov     eax, [r14 + RAL0]
    mov     edx, [r14 + RAH0]
    mov     [rel g_mac0], eax
    mov     [rel g_mac0 + 4], dx
    LOGB    "ral0/rah0 before reset"
    LOGV    " ral=", eax
    LOGV    " rah=", edx
    LOGE

    mov     dword [r14 + IMC], 0xFFFFFFFF
    mov     eax, [r14 + ICR]

    test    r13d, F_SPT
    jz      .stop
    mov     eax, [r14 + FEXTNVM11]
    LOGB    "fextnvm11"
    LOGV    "=", eax
    or      eax, FEXTNVM11_MULR
    mov     [r14 + FEXTNVM11], eax
    LOGV    " ->", [r14 + FEXTNVM11]
    LOGE
    call    flush_rings
.stop:
    mov     dword [r14 + RCTL], 0
    mov     dword [r14 + TCTL], TCTL_PSP
    mov     eax, [r14 + STATUS]
    mov     edi, 10
    call    mdelay

    call    pch_phy_wake
    call    swflag_get                  ; held across the global reset, as FreeBSD does
    call    cfg_order
    LOGL    "MAC reset (CTRL.RST, PHY not reset)"
    mov     eax, [r14 + CTRL]
    and     eax, ~CTRL_PHY_RST
    or      eax, CTRL_RST
    mov     [r14 + CTRL], eax
    mov     edi, 20                     ; no register access while it resets
    call    mdelay
    call    cfg_order
    mov     ecx, 100
    mov     edi, 1
.rwl:
    test    dword [r14 + CTRL], CTRL_RST
    jz      .rok
    call    mdelay
    dec     ecx
    jnz     .rwl
    LOGL    "reset: CTRL.RST never cleared"
    jmp     .fail
.rok:
    ; STATUS.LAN_INIT_DONE is not waited for: FreeBSD waits for it only after a reset
    ; that includes CTRL.PHY_RST (e1000_reset_hw_ich8lan: "if (ctrl & E1000_CTRL_PHY_RST)
    ; get_cfg_done"), and this reset leaves the PHY alone. On a ThinkCentre M920s the bit
    ; stays clear for 150 ms after such a reset. A stale bit is cleared for the next init.
    mov     eax, [r14 + STATUS]
    and     eax, ~STATUS_LAN_INIT_DONE
    mov     [r14 + STATUS], eax
    LOGB    "reset done"
    LOGV    " extcnf=", [r14 + EXTCNF_CTRL]
    LOGE
    call    swflag_put                  ; the reset normally clears it already
    or      dword [r14 + KABGTXD], KABGTXD_BGSQLBIAS
    mov     eax, [r14 + CTRL_EXT]
    or      eax, CTRL_EXT_DRV_LOAD
    test    eax, CTRL_EXT_FORCE_SMBUS
    jz      .noforce
    LOGL    "CTRL_EXT.FORCE_SMBUS still set after reset: clearing it"
    and     eax, ~CTRL_EXT_FORCE_SMBUS
.noforce:
    mov     [r14 + CTRL_EXT], eax
    mov     edi, r15d                   ; the card is quiet and ours now: bus master on
    mov     esi, 0x06
    call    pci_enable
    mov     dword [r14 + IMC], 0xFFFFFFFF
    mov     eax, [r14 + ICR]
    mov     eax, [r14 + CTRL]           ; link up, speed and duplex left to the PHY
    and     eax, ~(CTRL_LRST | CTRL_FRCSPD | CTRL_FRCDPLX | CTRL_PHY_RST | CTRL_VME | CTRL_LANPHYPC_OVR)
    or      eax, CTRL_SLU
    mov     [r14 + CTRL], eax
    mov     edi, 20
    call    mdelay
    LOGB    "after reset"
    LOGV    " ctrl=", [r14 + CTRL]
    LOGV    " status=", [r14 + STATUS]
    LOGV    " ctrl_ext=", [r14 + CTRL_EXT]
    LOGV    " fwsm=", [r14 + FWSM]
    LOGE
    call    phy_dump

    ; MAC address: RAL0/RAH0 now (the hardware reloads them from the NVM at reset), else
    ; what they held before the reset
    mov     eax, [r14 + RAL0]
    mov     edx, [r14 + RAH0]
    mov     [rel i219_mac], eax
    mov     [rel i219_mac + 4], dx
    lea     rsi, [rel i219_mac]
    call    mac_valid
    test    eax, eax
    jnz     .macok
    mov     eax, [rel g_mac0]
    mov     [rel i219_mac], eax
    mov     ax, [rel g_mac0 + 4]
    mov     [rel i219_mac + 4], ax
    call    mac_valid
    test    eax, eax
    jnz     .macok
    jmp     .nomac
.macok:
    LOGB    "mac "
    lea     rsi, [rel i219_mac]
    call    nic_log_mac
    LOGE
    mov     eax, [rel i219_mac]
    mov     [r14 + RAL0], eax
    movzx   eax, word [rel i219_mac + 4]
    or      eax, 0x80000000             ; address valid
    mov     [r14 + RAH0], eax
    xor     ecx, ecx                    ; the multicast table: 32 dwords on the PCH parts
.mta:                                   ; (mta_reg_count in e1000_init_mac_params_ich8lan)
    mov     dword [r14 + MTA + rcx*4], 0
    inc     ecx
    cmp     ecx, 32
    jb      .mta

    ; receive ring: every descriptor offered to the card
    lea     rdi, [rel rx_ring]
    lea     rdx, [rel rx_bufs]
    xor     ecx, ecx
.rxd:
    mov     [rdi], rdx
    mov     qword [rdi + 8], 0
    add     rdi, 16
    add     rdx, BUFSZ
    inc     ecx
    cmp     ecx, RXN
    jb      .rxd
    lea     rdi, [rel tx_ring]          ; transmit ring: every descriptor done (free)
    lea     rdx, [rel tx_bufs]
    xor     ecx, ecx
.txd:
    mov     [rdi], rdx
    mov     qword [rdi + 8], 0
    mov     byte [rdi + 12], DESC_DD
    add     rdi, 16
    add     rdx, BUFSZ
    inc     ecx
    cmp     ecx, TXN
    jb      .txd
    sfence
    mov     dword [rel rx_cur], 0
    mov     dword [rel tx_cur], 0

    lea     rax, [rel rx_ring]
    mov     [r14 + RDBAL], eax
    shr     rax, 32
    mov     [r14 + RDBAH], eax
    mov     dword [r14 + RDLEN], RXN * 16
    mov     dword [r14 + RDH], 0
    mov     dword [r14 + RDT], RXN - 1
    lea     rax, [rel tx_ring]
    mov     [r14 + TDBAL], eax
    shr     rax, 32
    mov     [r14 + TDBAH], eax
    mov     dword [r14 + TDLEN], TXN * 16
    mov     dword [r14 + TDH], 0
    mov     dword [r14 + TDT], 0
    mov     dword [r14 + TIPG], TIPG_VAL
    mov     eax, [r14 + TCTL]
    and     eax, ~(TCTL_CT_MASK | TCTL_COLD_MASK)
    or      eax, TCTL_EN | TCTL_PSP | TCTL_RTLC | TCTL_CT | TCTL_COLD
    mov     [r14 + TCTL], eax
    mov     eax, [r14 + RCTL]
    and     eax, ~(3 << 16 | 1 << 25)   ; 2048-byte buffers
    or      eax, RCTL_EN | RCTL_BAM | RCTL_SECRC
    mov     [r14 + RCTL], eax
    mov     eax, [r14 + STATUS]
    mov     [rel i219_info + 12], eax
    and     eax, STATUS_LU
    shr     eax, 1
    mov     [rel g_link], eax
    LOGB    "up"
    LOGV    " rctl=", [r14 + RCTL]
    LOGV    " tctl=", [r14 + TCTL]
    LOGV    " rxdctl=", [r14 + RXDCTL]
    LOGV    " txdctl=", [r14 + TXDCTL]
    LOGV    " status=", [r14 + STATUS]
    LOGV    " link=", [rel g_link]
    LOGE
    mov     byte [rel g_ready], 1
    xor     eax, eax
    jmp     .ret

.nomac:
    LOGL    "no usable MAC address (RAL0/RAH0 empty after reset)"
    jmp     .fail
.dead:
    LOGL    "registers read all-ones: the device does not answer"
    jmp     .ret1
.nomap:
    LOGL    "could not map BAR0"
    jmp     .ret1
.nobar:
    LOGL    "BAR0 is not a memory BAR"
    jmp     .ret1
.fail:
    mov     dword [r14 + RCTL], 0
    mov     dword [r14 + TCTL], 0
.ret1:
    mov     eax, -1
    jmp     .ret
.none:
    mov     eax, -1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------------------
; i219_link: eax 1 = up. A change is logged with the speed and duplex.
; ---------------------------------------------------------------------------
i219_link:
    xor     eax, eax
    cmp     byte [rel g_ready], 0
    je      .r
    mov     rdx, [rel g_mmio]
    mov     ecx, [rdx + STATUS]
    mov     [rel i219_info + 12], ecx
    mov     eax, ecx
    and     eax, STATUS_LU
    shr     eax, 1
    cmp     eax, [rel g_link]
    je      .r
    mov     [rel g_link], eax
    LOGB    "link change"
    LOGV    " up=", eax
    LOGV    " status=", ecx             ; bits 7:6 speed (0 10, 1 100, 2 1000), bit 0 full duplex
    LOGE
.r: ret

; ---------------------------------------------------------------------------
; i219_send: rdi = frame, esi = len (14..1514) -> eax 0 / -1. Never waits.
; ---------------------------------------------------------------------------
i219_send:
    cmp     byte [rel g_ready], 0
    je      .bad
    cmp     esi, 14
    jb      .bad
    cmp     esi, 1514
    ja      .bad
    mov     r8d, [rel tx_cur]
    mov     eax, r8d
    shl     eax, 4
    lea     r9, [rel tx_ring]
    add     r9, rax
    test    byte [r9 + 12], DESC_DD     ; still owned by the card: the ring is full
    jz      .bad
    mov     r10, rsi
    mov     eax, r8d
    shl     eax, 11
    lea     rdx, [rel tx_bufs]
    add     rdx, rax
    mov     ecx, esi
    mov     rsi, rdi
    mov     rdi, rdx
    cld
    rep     movsb
    mov     [r9 + 8], r10w              ; length
    mov     byte [r9 + 10], 0           ; cso
    mov     byte [r9 + 11], TXD_EOP_IFCS_RS
    mov     dword [r9 + 12], 0          ; status, css, special
    sfence
    inc     r8d
    and     r8d, TXN - 1
    mov     [rel tx_cur], r8d
    mov     rdx, [rel g_mmio]
    mov     [rdx + TDT], r8d
    xor     eax, eax
    ret
.bad:
    mov     eax, -1
    ret

; ---------------------------------------------------------------------------
; i219_recv: rdi = buf, esi = max -> eax = length, 0 = none. Bad frames are dropped.
; ---------------------------------------------------------------------------
i219_recv:
    xor     eax, eax
    cmp     byte [rel g_ready], 0
    je      .r
    mov     r11, rdi
.again:
    mov     r8d, [rel rx_cur]
    mov     eax, r8d
    shl     eax, 4
    lea     r9, [rel rx_ring]
    add     r9, rax
    lfence
    movzx   eax, byte [r9 + 12]         ; status
    test    al, DESC_DD
    jz      .none
    movzx   ecx, word [r9 + 8]          ; length (CRC stripped)
    xor     r10d, r10d
    test    al, RXD_EOP                 ; one buffer per frame (2048 > 1518), else drop
    jz      .recycle
    cmp     byte [r9 + 13], 0           ; errors
    jne     .recycle
    cmp     ecx, 14
    jb      .recycle
    cmp     ecx, esi
    cmova   ecx, esi
    mov     r10d, ecx
    push    rsi
    mov     eax, r8d
    shl     eax, 11
    lea     rsi, [rel rx_bufs]
    add     rsi, rax
    mov     rdi, r11
    cld
    rep     movsb
    pop     rsi
.recycle:
    mov     qword [r9 + 8], 0
    sfence
    mov     rdx, [rel g_mmio]
    mov     [rdx + RDT], r8d            ; hand the descriptor back
    inc     r8d
    and     r8d, RXN - 1
    mov     [rel rx_cur], r8d
    test    r10d, r10d
    jz      .again
    mov     eax, r10d
.r: ret
.none:
    xor     eax, eax
    ret

section .rodata
align 4
; device id, flags. Every id is an E1000_DEV_ID_PCH_* define of FreeBSD's e1000_hw.h, with the
; same family split as FreeBSD's e1000_set_mac_type; the names match the PCI ID database.
i219_ids:
    ; Lynx Point (8 series): I217, I218
    dw 0x153A, 0                         ; I217-LM
    dw 0x153B, 0                         ; I217-V
    dw 0x155A, F_ULP                     ; I218-LM (LPT-LP)
    dw 0x1559, F_ULP                     ; I218-V (LPT-LP)
    dw 0x15A0, 0                         ; I218-LM2
    dw 0x15A1, 0                         ; I218-V2
    dw 0x15A2, F_ULP                     ; I218-LM3 (Wildcat Point)
    dw 0x15A3, F_ULP                     ; I218-V3
    ; I219: Sunrise Point (100/200 series), Lewisburg
    dw 0x156F, F_SPT | F_ULP             ; I219-LM
    dw 0x1570, F_SPT | F_ULP             ; I219-V
    dw 0x15B7, F_SPT | F_ULP             ; I219-LM2
    dw 0x15B8, F_SPT | F_ULP             ; I219-V2
    dw 0x15B9, F_SPT | F_ULP             ; I219-LM3 (Lewisburg)
    dw 0x15D7, F_SPT | F_ULP             ; I219-LM4
    dw 0x15D8, F_SPT | F_ULP             ; I219-V4
    dw 0x15E3, F_SPT | F_ULP             ; I219-LM5
    dw 0x15D6, F_SPT | F_ULP             ; I219-V5
    ; Cannon Point (300 series: Q370 / B360 / H370 / Z390, e.g. ThinkCentre M920)
    dw 0x15BD, F_SPT | F_ULP             ; I219-LM6
    dw 0x15BE, F_SPT | F_ULP             ; I219-V6
    dw 0x15BB, F_SPT | F_ULP             ; I219-LM7
    dw 0x15BC, F_SPT | F_ULP             ; I219-V7
    ; Ice Point, Comet Point (400 series), Tiger Point (500 series)
    dw 0x15DF, F_SPT | F_ULP             ; I219-LM8
    dw 0x15E0, F_SPT | F_ULP             ; I219-V8
    dw 0x15E1, F_SPT | F_ULP             ; I219-LM9
    dw 0x15E2, F_SPT | F_ULP             ; I219-V9
    dw 0x0D4E, F_SPT | F_ULP             ; I219-LM10
    dw 0x0D4F, F_SPT | F_ULP             ; I219-V10
    dw 0x0D4C, F_SPT | F_ULP             ; I219-LM11
    dw 0x0D4D, F_SPT | F_ULP             ; I219-V11
    dw 0x0D53, F_SPT | F_ULP             ; I219-LM12
    dw 0x0D55, F_SPT | F_ULP             ; I219-V12
    dw 0x15FB, F_SPT | F_ULP             ; I219-LM13
    dw 0x15FC, F_SPT | F_ULP             ; I219-V13
    dw 0x15F9, F_SPT | F_ULP             ; I219-LM14
    dw 0x15FA, F_SPT | F_ULP             ; I219-V14
    dw 0x15F4, F_SPT | F_ULP             ; I219-LM15
    dw 0x15F5, F_SPT | F_ULP             ; I219-V15
    ; Alder Point (600/700 series), Meteor Lake, Lunar Lake, Raptor Point, Arrow Lake, Panther Point
    dw 0x1A1E, F_SPT | F_ULP             ; I219-LM16
    dw 0x1A1F, F_SPT | F_ULP             ; I219-V16
    dw 0x1A1C, F_SPT | F_ULP             ; I219-LM17
    dw 0x1A1D, F_SPT | F_ULP             ; I219-V17
    dw 0x550A, F_SPT | F_ULP             ; I219-LM18
    dw 0x550B, F_SPT | F_ULP             ; I219-V18
    dw 0x550C, F_SPT | F_ULP             ; I219-LM19
    dw 0x550D, F_SPT | F_ULP             ; I219-V19
    dw 0x550E, F_SPT | F_ULP             ; I219-LM20
    dw 0x550F, F_SPT | F_ULP             ; I219-V20
    dw 0x5510, F_SPT | F_ULP             ; I219-LM21
    dw 0x5511, F_SPT | F_ULP             ; I219-V21
    dw 0x0DC7, F_SPT | F_ULP             ; I219-LM22
    dw 0x0DC8, F_SPT | F_ULP             ; I219-V22
    dw 0x0DC5, F_SPT | F_ULP             ; I219-LM23
    dw 0x0DC6, F_SPT | F_ULP             ; I219-V23
    dw 0x57A0, F_SPT | F_ULP             ; I219-LM24
    dw 0x57A1, F_SPT | F_ULP             ; I219-V24
    dw 0x57B3, F_SPT | F_ULP             ; I219-LM25
    dw 0x57B4, F_SPT | F_ULP             ; I219-V25
    dw 0x57B5, F_SPT | F_ULP             ; I219-LM26
    dw 0x57B6, F_SPT | F_ULP             ; I219-V26
    dw 0x57B7, F_SPT | F_ULP             ; I219-LM27
    dw 0x57B8, F_SPT | F_ULP             ; I219-V27
    dw 0x57B9, F_SPT | F_ULP             ; I219-LM29
    dw 0x57BA, F_SPT | F_ULP             ; I219-V29
    dw 0, 0

section .bss
alignb 4096
rx_ring:    resb RXN * 16               ; 128-byte aligned, a multiple of 128 bytes
alignb 128
tx_ring:    resb TXN * 16
alignb 4096
rx_bufs:    resb RXN * BUFSZ
tx_bufs:    resb TXN * BUFSZ
alignb 8
g_mmio:     resq 1
i219_info:   resd 4                      ; device id, flags, PHY id, last STATUS
g_mac0:     resb 8
i219_mac:
i219_mac:   resb 8
rx_cur:     resd 1
tx_cur:     resd 1
g_link:     resd 1
g_phyaddr:  resd 1
g_ready:    resb 1
