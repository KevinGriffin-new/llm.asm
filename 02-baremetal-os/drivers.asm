; ============================================================================
; os/drivers.asm — Pure x86-64 Bare-Metal Hardware Drivers
;
;   1. COM1 Serial UART (0x3F8, 115200 8N1) — raw UTF-8 TX & RX
;   2. VGA Text Mode (0xB8000, 80x25, color attributes, HW cursor, scrolling,
;      clean UTF-8 decoder with Cyrillic transliteration on VGA)
;   3. PS/2 Keyboard Controller (0x60/0x64 polling, scancode set 1 -> ASCII)
;   4. PIT Channel 2 + RDTSC calibrated nanosecond timer & microsecond delay
;   5. QEMU / Bochs / ACPI clean poweroff
; ============================================================================

bits 64
default rel

%include "os_constants.inc"

section .text

global serial_init
global serial_putc
global serial_try_getc
global vga_clear
global vga_set_color
global vga_putc_utf8
global console_write
global console_write_cstr
global console_putc
global console_readline
extern completion_commands
extern msg_repl_prompt
global ps2_try_getc
extern usb2ps2_poll
extern usb2ps2_kbd_byte
global pit_delay_us
global timer_init
global timer_ns
global qemu_shutdown
global machine_reboot
global check_reboot_key
global g_tsc_hz
global g_tsc_mhz
global g_vga_base

extern g_boot_tsc
extern g_smp_apic_base
%ifdef KVM_IDLE
extern console_idle
extern console_wake
%endif
extern fb_draw_cell
extern fb_redraw
extern g_fb_on
%ifndef NET
%define NET 0
%endif
%if NET
extern netcmd_idle
%endif

; ============================================================================
; 1. COM1 Serial Driver (0x3F8, 115200 8N1)
; ============================================================================
serial_init:
    mov     dx, COM1_IER
    xor     al, al
    out     dx, al                      ; Disable interrupts

    mov     dx, COM1_LCR
    mov     al, 0x80                    ; Enable DLAB
    out     dx, al

    mov     dx, COM1_PORT
    mov     al, 0x01                    ; Divisor low = 1 (115200 baud)
    out     dx, al
    mov     dx, COM1_IER
    xor     al, al                      ; Divisor high = 0
    out     dx, al

    mov     dx, COM1_LCR
    mov     al, 0x03                    ; 8 bits, no parity, 1 stop bit, DLAB=0
    out     dx, al

    mov     dx, COM1_FCR
    mov     al, 0xC7                    ; Enable FIFO, clear TX/RX, 14-byte thresh
    out     dx, al

    mov     dx, COM1_MCR
    mov     al, 0x03                    ; DTR + RTS
    out     dx, al
    ret

; void serial_putc(uint8 al) — preserves rdi, rsi, rdx? No, clobbers dx, r8b, al.
; Actually let's follow clean reg discipline: input in dil OR al; provide serial_putc(al)
; Wait: boot.asm calls `mov al, 10; call serial_putc`, so take byte in AL and preserve rdi/rsi/rcx!
serial_putc:
    mov     r8b, al
    mov     dx, COM1_LSR
.wait:
    in      al, dx
    test    al, 0x20                    ; THRE (Transmit Holding Register Empty)
    jz      .wait
    mov     dx, COM1_PORT
    mov     al, r8b
    out     dx, al
    ret

; int32 serial_try_getc(void) -> eax = byte (0..255) or -1 if empty
; A received serial BREAK (LSR.BI) is reported as REBOOT_KEY.
serial_try_getc:
    mov     dx, COM1_LSR
    in      al, dx
    cmp     al, 0xFF                    ; floating bus: no UART (0xFF would read as BREAK = reboot key)
    je      .none
    test    al, 0x10                    ; BI (Break Interrupt)
    jnz     .brk
    test    al, 0x01                    ; DR (Data Ready)
    jz      .none
    mov     dx, COM1_PORT
    xor     eax, eax
    in      al, dx
    ret
.none:
    mov     eax, -1
    ret
.brk:
    mov     dx, COM1_PORT
    in      al, dx                      ; drain the NUL byte that goes with a BREAK
    mov     eax, REBOOT_KEY
    ret

; ============================================================================
; 2. VGA Text Mode Driver (0xB8000, 80x25)
; ============================================================================

; void vga_clear(uint8 attr in dil)
vga_clear:
    mov     [rel vga_attr], dil
    mov     dword [rel vga_row], 0
    mov     dword [rel vga_col], 0
    mov     dword [rel utf8_rem], 0
    mov     dword [rel utf8_cp], 0

    movzx   eax, dil
    shl     eax, 8
    or      eax, 0x20                   ; space + attr
    mov     edx, eax
    shl     eax, 16
    or      eax, edx                    ; 2 cells in eax
    mov     rdi, [rel g_vga_base]
    mov     ecx, (VGA_COLS * VGA_ROWS) / 2
    rep     stosd
    cmp     byte [rel g_fb_on], 0
    je      vga_update_cursor
    jmp     fb_redraw

; void vga_set_color(uint8 attr in dil)
vga_set_color:
    mov     [rel vga_attr], dil
    ret

; Internal: update hardware VGA cursor via CRTC 0x3D4/0x3D5
vga_update_cursor:
    cmp     byte [rel g_fb_on], 0
    jne     .ret
    mov     eax, [rel vga_row]
    imul    eax, eax, VGA_COLS
    add     eax, [rel vga_col]
    mov     ecx, eax

    mov     dx, VGA_CRTC_IDX
    mov     al, 0x0F                    ; Cursor Location Low
    out     dx, al
    mov     dx, VGA_CRTC_DATA
    mov     al, cl
    out     dx, al

    mov     dx, VGA_CRTC_IDX
    mov     al, 0x0E                    ; Cursor Location High
    out     dx, al
    mov     dx, VGA_CRTC_DATA
    mov     al, ch
    out     dx, al
.ret:
    ret

; Internal: scroll VGA screen up by 1 line
vga_scroll:
    push    rdi
    push    rsi
    push    rcx
    mov     rdi, [rel g_vga_base]
    lea     rsi, [rdi + VGA_COLS * 2]
    mov     ecx, ((VGA_ROWS - 1) * VGA_COLS) / 2
    rep     movsd

    ; Clear bottom row with current attribute
    movzx   eax, byte [rel vga_attr]
    shl     eax, 8
    or      eax, 0x20
    mov     edx, eax
    shl     eax, 16
    or      eax, edx
    mov     ecx, VGA_COLS / 2
    rep     stosd
    mov     dword [rel vga_row], VGA_ROWS - 1
    cmp     byte [rel g_fb_on], 0
    je      .no_fb
    call    fb_redraw
.no_fb:
    pop     rcx
    pop     rsi
    pop     rdi
    ret

; Internal: move the text cursor to column 0 of the next row (scrolling if
; needed). Used by the word-wrap path.
vga_next_line:
    mov     dword [rel vga_col], 0
    mov     eax, [rel vga_row]
    inc     eax
    cmp     eax, VGA_ROWS
    jb      .store
    call    vga_scroll
    ret
.store:
    mov     [rel vga_row], eax
    ret

; Internal: word-wrap helper, called just before drawing a non-space glyph in
; the last usable column (VGA_COLS - 2). If a word is already in progress on
; this row it is copied out, blanked and redrawn on the next row, so words are
; never split across the right edge. Spaces still break lines normally, and a
; word wider than the row falls back to a hard wrap. Preserves al.
vga_word_wrap:
    push    rax
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9

    mov     r9d, [rel vga_col]          ; column the incoming glyph would use
    test    r9d, r9d
    jz      .done
    lea     r8d, [r9d - 1]              ; last column already drawn

    mov     eax, [rel vga_row]
    imul    eax, eax, VGA_COLS
    mov     rdi, [rel g_vga_base]       ; VGA text memory or the fbcon shadow
    lea     rsi, [rdi + rax*2]
    movzx   edx, word [rsi + r8*2]
    cmp     dl, ' '
    je      .start_new_word

    ; Walk back to the first character of the word in progress.
    mov     ecx, r8d
.find_start:
    test    ecx, ecx
    jz      .done                       ; word fills the row: let it hard-wrap
    dec     ecx
    movzx   edx, word [rsi + rcx*2]
    cmp     dl, ' '
    jne     .find_start
    inc     ecx                         ; first column of the word

    ; Copy the word out of video memory and blank it on the current row.
    lea     rdi, [rel vga_wrap_buf]
    xor     ebx, ebx
.copy:
    movzx   edx, word [rsi + rcx*2]
    mov     [rdi + rbx], dl
    mov     dl, ' '
    mov     dh, [rel vga_attr]
    mov     [rsi + rcx*2], dx
    push    rcx
    add     ecx, eax                    ; cell index = row * VGA_COLS + column
    call    vga_cell_touched            ; repaint the blanked cell (fbcon only)
    pop     rcx
    inc     ebx
    inc     ecx
    cmp     ecx, r9d
    jb      .copy

    ; Drop to the next row and redraw the whole word there.
    call    vga_next_line
    xor     ecx, ecx
.reemit:
    cmp     ecx, ebx
    jae     .done
    movzx   eax, byte [rdi + rcx]
    push    rcx
    push    rdi
    call    vga_emit_ascii
    pop     rdi
    pop     rcx
    inc     ecx
    jmp     .reemit

.start_new_word:
    ; Previous cell is a space, so the incoming glyph begins a new word.
    ; Start that word on a fresh row instead of stranding one letter here.
    call    vga_next_line

.done:
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
    pop     rax
    ret

; Internal: emit a single ASCII byte (al) to VGA text buffer
vga_emit_ascii:
    cmp     al, 10                      ; '\n'
    je      .newline
    cmp     al, 13                      ; '\r'
    je      .cr
    cmp     al, 8                       ; '\b'
    je      .bs
    cmp     al, 9                       ; '\t'
    je      .tab

    ; Printable ASCII and extended console glyph indices
    cmp     al, 0x20
    jb      .ret
    cmp     al, 0x7F
    je      .ret

    ; Word wrap: if the next non-space glyph would land in the last usable
    ; column, move the word it belongs to down as a whole instead of leaving
    ; a fragment at the right edge ("crops" must not become "c" + "rops").
    cmp     al, ' '
    je      .no_word_wrap
    cmp     dword [rel vga_col], VGA_COLS - 2
    jne     .no_word_wrap
    call    vga_word_wrap
.no_word_wrap:

    mov     ecx, [rel vga_row]
    imul    ecx, ecx, VGA_COLS
    add     ecx, [rel vga_col]
    mov     ah, [rel vga_attr]
    mov     rdx, [rel g_vga_base]
    mov     [rdx + rcx*2], ax
    call    vga_cell_touched

    mov     eax, [rel vga_col]
    inc     eax
    ; Keep the last 9-pixel VGA cell free: it ends exactly on the
    ; active-display edge, so the final glyph sits on the screen border and
    ; is the first thing lost to scaled/cropped captures (noVNC, QEMU zoom,
    ; screen recordings). The boot banner already leaves the same margin.
    cmp     eax, VGA_COLS - 1
    jb      .store_col
    xor     eax, eax
    mov     [rel vga_col], eax
    jmp     .advance_row
.store_col:
    mov     [rel vga_col], eax
    ret

.cr:
    mov     dword [rel vga_col], 0
    ret

.bs:
    mov     eax, [rel vga_col]
    test    eax, eax
    jz      .ret
    dec     eax
    mov     [rel vga_col], eax
    mov     ecx, [rel vga_row]
    imul    ecx, ecx, VGA_COLS
    add     ecx, eax
    mov     ah, [rel vga_attr]
    mov     al, ' '
    mov     rdx, [rel g_vga_base]
    mov     [rdx + rcx*2], ax
    call    vga_cell_touched
    ret

.tab:
    mov     al, ' '
    call    vga_emit_ascii
    mov     eax, [rel vga_col]
    test    eax, 3
    jnz     .tab
    ret

.newline:
    mov     dword [rel vga_col], 0
.advance_row:
    mov     eax, [rel vga_row]
    inc     eax
    cmp     eax, VGA_ROWS
    jb      .store_row
    call    vga_scroll
    ret
.store_row:
    mov     [rel vga_row], eax
.ret:
    ret

; Internal: redraw cell ecx on the framebuffer console (no-op in VGA text mode)
vga_cell_touched:
    cmp     byte [rel g_fb_on], 0
    je      .ret
    call    fb_draw_cell
.ret:
    ret

; void vga_putc_utf8(uint8 byte in dil)
; Streams UTF-8 bytes cleanly onto VGA text mode:
;   - ASCII passes straight through
;   - Cyrillic (U+0410..U+044F, U+0401, U+0451) transliterates cleanly to ASCII
;   - Common Unicode dashes/quotes map to '-', '\'', '"'
;   - Latin-1 maps to CP437 on VGA and extended glyphs on GOP
;   - GOP also supports U+20AC, U+0152, U+0153 and U+0178
;   - Other non-ASCII renders as '?' (COM1 serial ALWAYS gets raw UTF-8!)
vga_putc_utf8:
    movzx   eax, dil
    cmp     eax, 0x80
    jb      .ascii_fast

    ; Continuation byte 10xxxxxx?
    mov     ecx, eax
    and     ecx, 0xC0
    cmp     ecx, 0x80
    je      .cont

    ; Leading byte of multi-byte UTF-8 sequence
    cmp     eax, 0xE0
    jb      .lead2
    cmp     eax, 0xF0
    jb      .lead3
    ; 4-byte sequence
    and     eax, 0x07
    mov     [rel utf8_cp], eax
    mov     dword [rel utf8_rem], 3
    ret
.lead3:
    and     eax, 0x0F
    mov     [rel utf8_cp], eax
    mov     dword [rel utf8_rem], 2
    ret
.lead2:
    and     eax, 0x1F
    mov     [rel utf8_cp], eax
    mov     dword [rel utf8_rem], 1
    ret

.cont:
    mov     ecx, [rel utf8_rem]
    test    ecx, ecx
    jz      .ret
    mov     edx, [rel utf8_cp]
    shl     edx, 6
    and     eax, 0x3F
    or      edx, eax
    mov     [rel utf8_cp], edx
    dec     ecx
    mov     [rel utf8_rem], ecx
    jnz     .ret

    ; Complete Unicode codepoint in edx!
    ; Map Cyrillic U+0410..U+044F -> single ASCII translit char
    cmp     edx, 0x0401                 ; 'Ё'
    je      .emit_E
    cmp     edx, 0x0451                 ; 'ё'
    je      .emit_e
    cmp     edx, 0x0410
    jb      .chk_punct
    cmp     edx, 0x044F
    ja      .chk_punct
    sub     edx, 0x0410
    lea     rax, [rel cyr_ascii_tbl]
    movzx   eax, byte [rax + rdx]
    jmp     vga_emit_ascii

.chk_punct:
    ; Map Latin-1 to VGA CP437 or framebuffer glyph indices
    cmp     edx, 0x00A0
    jb      .chk_unicode_punct
    cmp     edx, 0x00FF
    ja      .chk_unicode_punct
    sub     edx, 0x00A0
    lea     rax, [rel latin1_cp437_tbl]
    cmp     byte [rel g_fb_on], 0
    je      .latin1_emit
    lea     rax, [rel latin1_fb_tbl]
.latin1_emit:
    movzx   eax, byte [rax + rdx]
    jmp     vga_emit_ascii

.chk_unicode_punct:
    cmp     byte [rel g_fb_on], 0
    je      .chk_common_punct
    mov     al, 0xD8
    cmp     edx, 0x20AC
    je      vga_emit_ascii
    mov     al, 0xD9
    cmp     edx, 0x0153
    je      vga_emit_ascii
    mov     al, 0xDA
    cmp     edx, 0x0152
    je      vga_emit_ascii
    mov     al, 0xDB
    cmp     edx, 0x0178
    je      vga_emit_ascii
.chk_common_punct:
    cmp     edx, 0x2013                 ; en-dash
    je      .emit_dash
    cmp     edx, 0x2014                 ; em-dash
    je      .emit_dash
    cmp     edx, 0x2018                 ; left single quote
    je      .emit_sq
    cmp     edx, 0x2019                 ; right single quote
    je      .emit_sq
    cmp     edx, 0x201C                 ; left double quote
    je      .emit_dq
    cmp     edx, 0x201D                 ; right double quote
    je      .emit_dq
    cmp     edx, 0x2022                 ; bullet
    je      .emit_star
    mov     al, '?'
    jmp     vga_emit_ascii

.emit_E:    mov al, 'E'
            jmp vga_emit_ascii
.emit_e:    mov al, 'e'
            jmp vga_emit_ascii
.emit_dash: mov al, '-'
            jmp vga_emit_ascii
.emit_sq:   mov al, "'"
            jmp vga_emit_ascii
.emit_dq:   mov al, '"'
            jmp vga_emit_ascii
.emit_star: mov al, '*'
            jmp vga_emit_ascii

.ascii_fast:
    mov     dword [rel utf8_rem], 0
    jmp     vga_emit_ascii
.ret:
    ret

; ============================================================================
; Unified Console Output (COM1 Raw UTF-8 + VGA Text Mode)
; ============================================================================

; void console_putc(uint8 ch in dil)
console_putc:
    push    rbx
    mov     bl, dil
    mov     al, bl
    call    serial_putc
    movzx   edi, bl
    call    vga_putc_utf8
    call    vga_update_cursor
    pop     rbx
    ret

; void console_write(const void *buf in rdi, uint64 len in rsi)
; Batches VGA CRTC hardware cursor update to once per write (4x fewer KVM exits).
console_write:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    xor     ebx, ebx
.lp:
    cmp     rbx, r13
    jae     .done
    movzx   eax, byte [r12 + rbx]
    push    rax
    call    serial_putc
    pop     rdi
    call    vga_putc_utf8
    inc     rbx
    jmp     .lp
.done:
    call    vga_update_cursor
    pop     r13
    pop     r12
    pop     rbx
    ret

; void console_write_cstr(const char *s in rdi)
console_write_cstr:
    push    rbx
    mov     rbx, rdi
.lp:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .done
    push    rax
    call    serial_putc
    pop     rdi
    call    vga_putc_utf8
    inc     rbx
    jmp     .lp
.done:
    call    vga_update_cursor
    pop     rbx
    ret

; ============================================================================
; 3. PS/2 Keyboard Driver (0x60 / 0x64 polling, Scancode Set 1 -> ASCII)
; ============================================================================

; int32 ps2_try_getc(void) -> eax = ASCII (0..127), KEY_UP / KEY_DOWN, or -1
ps2_try_getc:
    in      al, PS2_STATUS
    cmp     al, 0xFF                    ; floating bus: no i8042 on the board
    je      .try_usb
    test    al, 0x01                    ; Output buffer full?
    jz      .try_usb
    test    al, 0x20                    ; Mouse data? Skip
    jnz     .drain_none

    xor     eax, eax
    in      al, PS2_DATA

.decode:                                ; al = scancode set 1 byte (i8042 or usb2ps2)
    ; 0xE0 prefix: the next byte is an extended key. Up / Down arrows are
    ; returned as KEY_UP / KEY_DOWN; the fake shifts some keyboards send around
    ; them are dropped; other extended keys decode as before (keypad Enter, /).
    cmp     al, 0xE0
    je      .ext_on
    cmp     al, 0xE1
    je      .none
    cmp     byte [rel ps2_ext], 0
    je      .plain
    mov     byte [rel ps2_ext], 0
    cmp     al, 0x48                    ; E0 48: Up
    je      .key_up
    cmp     al, 0x50                    ; E0 50: Down
    je      .key_down
    mov     dl, al
    and     dl, 0x7F
    cmp     dl, 0x2A                    ; E0 2A / E0 AA: fake LShift
    je      .none
    cmp     dl, 0x36                    ; E0 36 / E0 B6: fake RShift
    je      .none
.plain:

    ; Track Left/Right Shift make & break
    cmp     al, 0x2A                    ; LShift make
    je      .shift_on
    cmp     al, 0x36                    ; RShift make
    je      .shift_on
    cmp     al, 0xAA                    ; LShift break
    je      .shift_off
    cmp     al, 0xB6                    ; RShift break
    je      .shift_off

    ; Ignore other key releases (bit 7 set)
    test    al, 0x80
    jnz     .none

    ; Translate scancode -> ASCII
    cmp     byte [rel ps2_shift], 0
    jne     .use_shift
    lea     rdx, [rel ps2_tbl_norm]
    jmp     .lookup
.use_shift:
    lea     rdx, [rel ps2_tbl_shift]
.lookup:
    movzx   eax, byte [rdx + rax]
    test    eax, eax
    jz      .none
    ret

.ext_on:
    mov     byte [rel ps2_ext], 1
    jmp     .none
.key_up:
    mov     eax, KEY_UP
    ret
.key_down:
    mov     eax, KEY_DOWN
    ret
.shift_on:
    mov     byte [rel ps2_shift], 1
    jmp     .none
.shift_off:
    mov     byte [rel ps2_shift], 0
    jmp     .none
.try_usb:                               ; no i8042 byte: take one from the USB keyboard
    call    usb2ps2_poll
    call    usb2ps2_kbd_byte
    test    eax, eax
    jns     .decode
    jmp     .none
.drain_none:
    in      al, PS2_DATA
.none:
    mov     eax, -1
    ret

; ============================================================================
; Interactive Line Reader (polls COM1 Serial AND PS/2 Keyboard simultaneously)
; int64 console_readline(char *buf in rdi, uint64 max_len in rsi)
; Returns length >= 0 (NUL-terminated), or -1 on Ctrl-D (EOF).
; ============================================================================
console_readline:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi                    ; buf
    lea     r13, [rsi - 1]              ; max chars (leave room for NUL)
    xor     ebx, ebx                    ; len = 0
    mov     dword [rel hist_view], -1   ; editing a new line, not a history entry
    mov     byte [rel esc_state], 0

.poll:
    call    serial_try_getc
    cmp     eax, -1
    jne     .got_serial
    call    ps2_try_getc
    cmp     eax, -1
    je      .idle
    cmp     eax, KEY_UP
    je      .hist_up
    cmp     eax, KEY_DOWN
    je      .hist_down
    jmp     .got_char                   ; a lone PS/2 Esc (27) is dropped there
.idle:
%if NET
    call    netcmd_idle                 ; keep answering ARP and ping at the prompt
%endif
%ifdef KVM_IDLE
    call    console_idle
%else
    pause
%endif
    jmp     .poll

    ; Serial arrow keys: ESC [ A / ESC [ B (or ESC O A / ESC O B). Parameter
    ; and intermediate bytes (ESC [ 1 ; 5 A) are consumed up to the final byte,
    ; and any other sequence is dropped whole. ESC followed by anything but
    ; '[' or 'O', or a control byte inside a sequence, ends the sequence and the
    ; byte is handled as a normal key.
.got_serial:
    movzx   ecx, byte [rel esc_state]
    test    ecx, ecx
    jnz     .esc_follow
    cmp     eax, 0x1B
    jne     .got_char
    mov     byte [rel esc_state], 1
    jmp     .poll
.esc_follow:
    cmp     ecx, 1
    jne     .esc_seq
    cmp     eax, '['
    je      .esc_open
    cmp     eax, 'O'
    je      .esc_open
    mov     byte [rel esc_state], 0
    cmp     eax, 0x1B
    jne     .got_char
    mov     byte [rel esc_state], 1     ; ESC ESC: the second one starts a sequence
    jmp     .poll
.esc_open:
    mov     byte [rel esc_state], 2
    jmp     .poll
.esc_seq:
    cmp     eax, 0x20
    jb      .esc_abort                  ; control byte: not part of a sequence
    cmp     eax, 0x40
    jb      .poll                       ; 0x20..0x3F: parameter / intermediate byte
    mov     byte [rel esc_state], 0     ; final byte
    cmp     eax, 'A'
    je      .hist_up
    cmp     eax, 'B'
    je      .hist_down
    jmp     .poll
.esc_abort:
    mov     byte [rel esc_state], 0

.got_char:
    ; Ignore trailing '\n' right after '\r'
    cmp     eax, 10
    jne     .not_lf_after_cr
    cmp     byte [rel last_was_cr], 0
    je      .enter
    mov     byte [rel last_was_cr], 0
    jmp     .poll

.not_lf_after_cr:
    mov     byte [rel last_was_cr], 0

    cmp     eax, 13                     ; '\r'
    je      .got_cr
    cmp     eax, 4                      ; Ctrl-D (EOF)
    je      .got_eof
    cmp     eax, REBOOT_KEY             ; Ctrl-R / serial BREAK -> hard reset
    je      machine_reboot
    cmp     eax, 8                      ; Backspace
    je      .got_bs
    cmp     eax, 127                    ; DEL (Backspace over serial)
    je      .got_bs

    cmp     eax, 9                      ; Tab completion
    je      .got_tab

    ; Accept printable ASCII & UTF-8 bytes >= 0x20
    cmp     eax, 0x20
    jb      .poll
    cmp     rbx, r13
    jae     .poll

    mov     [r12 + rbx], al
    inc     rbx
    mov     edi, eax
    call    console_putc
    jmp     .poll

.got_tab:
    call    completion_tab
    jmp     .poll

.got_bs:
    test    rbx, rbx
    jz      .poll
    dec     rbx
    ; Echo "\b \b" to COM1 and '\b' to VGA
    mov     al, 8
    call    serial_putc
    mov     al, ' '
    call    serial_putc
    mov     al, 8
    call    serial_putc
    mov     dil, 8
    call    vga_putc_utf8
    call    vga_update_cursor
    jmp     .poll

.got_cr:
    mov     byte [rel last_was_cr], 1
.enter:
    mov     byte [r12 + rbx], 0
    call    hist_save_line
    mov     edi, 10
    call    console_putc
%ifdef KVM_IDLE
    call    console_wake
%endif
    mov     rax, rbx
    pop     r13
    pop     r12
    pop     rbx
    ret

.hist_up:
    mov     byte [rel last_was_cr], 0   ; arrows bypass .not_lf_after_cr: a CR typed
                                        ; before this one no longer hides the next LF
    mov     eax, [rel hist_count]
    test    eax, eax
    jz      .poll
    cmp     dword [rel hist_view], -1
    jne     .up_move
    call    hist_save_draft             ; first Up: keep the line being typed
    mov     eax, [rel hist_count]
    dec     eax
    mov     [rel hist_view], eax
    jmp     .hist_show
.up_move:
    mov     eax, [rel hist_view]
    test    eax, eax
    jz      .poll                       ; already at the oldest line
    dec     eax
    mov     [rel hist_view], eax
    jmp     .hist_show

.hist_down:
    mov     byte [rel last_was_cr], 0
    cmp     dword [rel hist_view], -1
    je      .poll
    mov     eax, [rel hist_view]
    inc     eax
    cmp     eax, [rel hist_count]
    jb      .down_ok
    mov     dword [rel hist_view], -1   ; past the newest line: back to the draft
    call    hist_load_draft
    jmp     .poll
.down_ok:
    mov     [rel hist_view], eax
.hist_show:
    call    hist_load_view
    jmp     .poll

.got_eof:
    mov     byte [r12 + rbx], 0
%ifdef KVM_IDLE
    call    console_wake
%endif
    mov     rax, -1
    pop     r13
    pop     r12
    pop     rbx
    ret


; ----------------------------------------------------------------------------
; Complete a slash command using its longest common prefix.
; r12 = input buffer, rbx = current length, r13 = capacity.
; Updates rbx and echoes only the appended bytes.
; The input buffer need not be NUL-terminated.
; ----------------------------------------------------------------------------
completion_tab:
    test    rbx, rbx
    jz      .ret
    cmp     byte [r12], '/'
    jne     .ret
    push    r14
    push    r15
    push    rbp
    xor     ebp, ebp                    ; number of matches

    lea     r8, [rel completion_commands]
    xor     r14d, r14d                  ; first matching command
    xor     r15d, r15d                  ; common prefix length

.scan:
    mov     r9, [r8]                    ; command address
    test    r9, r9
    jz      .scan_done
    mov     r10, [r8 + 8]               ; command length
    add     r8, 16

    cmp     r10, rbx
    jb      .scan

    xor     ecx, ecx
.match:
    cmp     rcx, rbx
    jae     .matched
    mov     al, [r12 + rcx]
    cmp     al, [r9 + rcx]
    jne     .scan
    inc     rcx
    jmp     .match

.matched:
    inc     ebp
    test    r14, r14
    jnz     .common
    mov     r14, r9
    mov     r15, r10
    jmp     .scan

.common:
    cmp     r15, r10
    jbe     .compare
    mov     r15, r10

.compare:
    mov     rcx, rbx
.common_loop:
    cmp     rcx, r15
    jae     .scan
    mov     al, [r14 + rcx]
    cmp     al, [r9 + rcx]
    jne     .shorten
    inc     rcx
    jmp     .common_loop

.shorten:
    mov     r15, rcx
    jmp     .scan

.scan_done:
    test    r14, r14
    jz      .done
    cmp     r15, r13
    ja      .maybe_list                ; never truncate a completion
    cmp     rbx, r15
    jae     .maybe_list

.append:
    cmp     rbx, r15
    jae     .done
    movzx   edi, byte [r14 + rbx]
    mov     [r12 + rbx], dil
    inc     rbx
    call    console_putc
    jmp     .append

.done:
    pop     rbp
    pop     r15
    pop     r14
.ret:
    ret

.maybe_list:
    cmp     ebp, 2
    jb      .done

    mov     edi, 10
    call    console_putc

    lea     r14, [rel completion_commands]

.list_scan:
    mov     r9, [r14]
    test    r9, r9
    jz      .list_end
    mov     r10, [r14 + 8]
    add     r14, 16

    cmp     r10, rbx
    jb      .list_scan

    xor     ecx, ecx
.list_match:
    cmp     rcx, rbx
    jae     .list_print
    mov     al, [r12 + rcx]
    cmp     al, [r9 + rcx]
    jne     .list_scan
    inc     rcx
    jmp     .list_match

.list_print:
    mov     rdi, r9
    mov     rsi, r10
    call    console_write

    dec     ebp
    jz      .list_end

    mov     edi, ' '
    call    console_putc
    mov     edi, ' '
    call    console_putc
    jmp     .list_scan

.list_end:
    mov     dil, VGA_ATTR_GREEN
    call    vga_set_color
    ; The existing prompt starts with a newline.
    lea     r15, [rel msg_repl_prompt]
    xor     esi, esi
.prompt_len:
    cmp     byte [r15 + rsi], 0
    je      .prompt_print
    inc     rsi
    jmp     .prompt_len

.prompt_print:
    mov     rdi, r15
    call    console_write

    ; Redisplay the current input without changing its contents.
    mov     dil, VGA_ATTR_WHITE
    call    vga_set_color
    mov     rdi, r12
    mov     rsi, rbx
    call    console_write
    jmp     .done

; ============================================================================
; 4. PIT Channel 2 Delay & RDTSC Calibrated Nanosecond Timer
; ============================================================================

; Internal: wait for exact N PIT ticks (1..65535 in edi) using PIT Channel 2
pit_wait_ticks:
    mov     ecx, edi
    ; Gate CH2 ON (bit 0 = 1), Speaker OFF (bit 1 = 0)
    in      al, PIT_PORT_B
    and     al, 0xFC                    ; clear bits 0,1
    out     PIT_PORT_B, al
    or      al, 0x01                    ; enable CH2 gate
    out     PIT_PORT_B, al

    ; Program CH2: mode 0 (interrupt on terminal count), lobyte/hibyte
    mov     al, 0xB0
    out     PIT_CMD, al
    mov     al, cl
    out     PIT_CH2_DATA, al
    mov     al, ch
    out     PIT_CH2_DATA, al

    ; Poll OUT2 (bit 5 of port 0x61) until high
.wait:
    in      al, PIT_PORT_B
    test    al, 0x20
    jz      .wait
    ret

; void pit_delay_us(uint64 us in rdi)
; Accurate microsecond delay using PIT Channel 2 (supports arbitrary durations).
pit_delay_us:
    push    rbx
    ; Total PIT ticks = us * 1193182 / 1000000
    mov     rax, rdi
    mov     rcx, PIT_FREQ_HZ
    mul     rcx
    mov     rcx, 1000000
    div     rcx
    test    rax, rax
    jnz     .have_ticks
    mov     rax, 1
.have_ticks:
    mov     rbx, rax
.chunk_lp:
    test    rbx, rbx
    jz      .done
    mov     rdi, rbx
    cmp     rdi, 50000
    jbe     .run_chunk
    mov     rdi, 50000
.run_chunk:
    sub     rbx, rdi
    call    pit_wait_ticks
    jmp     .chunk_lp
.done:
    pop     rbx
    ret

; void timer_init(void)
; Calibrates RDTSC frequency against PIT Channel 2 using a 20 ms window
; (23,864 PIT ticks = 20.0003 ms) for accurate bare-metal tok/s timing.
timer_init:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    ; Warm up PIT channel 2 briefly (1 ms)
    mov     edi, 1193
    call    pit_wait_ticks

    ; Take three independent 20 ms measurements.
    ; The first sample can be heavily inflated during
    ; early boot, especially under QEMU/KVM with UEFI.
    call    .measure_tsc
    mov     r13, rax

    call    .measure_tsc
    mov     r14, rax

    call    .measure_tsc
    mov     r15, rax

    ; Sort three samples and retain the median.
    cmp     r13, r14
    jbe     .sort_2
    xchg    r13, r14
.sort_2:
    cmp     r14, r15
    jbe     .sort_3
    xchg    r14, r15
.sort_3:
    cmp     r13, r14
    jbe     .median
    xchg    r13, r14
.median:
    mov     rax, r14

    ; tsc_hz = (delta_tsc * 1,193,182) / 23864
    mov     rcx, PIT_FREQ_HZ
    mul     rcx
    mov     rcx, 23864
    div     rcx

    ; Sanity floor (>= 100 MHz)
    cmp     rax, 100000000
    jae     .hz_ok
    mov     rax, 2000000000
.hz_ok:
    mov     [rel g_tsc_hz], rax

    ; tsc_mhz = (tsc_hz + 500000) / 1000000
    add     rax, 500000
    xor     edx, edx
    mov     rcx, 1000000
    div     rcx
    mov     [rel g_tsc_mhz], rax

    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

.measure_tsc:
    lfence
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     r12, rax

    mov     edi, 23864
    call    pit_wait_ticks

    lfence
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, r12
    ret

; uint64 timer_ns(void) -> rax = nanoseconds since boot (_start)
timer_ns:
    lfence
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, [rel g_boot_tsc]
    jnc     .pos
    xor     eax, eax
.pos:
    mov     rcx, 1000000000
    mul     rcx                         ; rdx:rax = delta_tsc * 1e9
    div     qword [rel g_tsc_hz]        ; rax = ns
    ret

; ============================================================================
; 5. Clean QEMU / Bochs / VirtualBox Poweroff
; ============================================================================
qemu_shutdown:
    ; QEMU PIIX4 / i440fx / q35 ACPI S5 shutdown
    mov     dx, 0x604
    mov     ax, 0x2000
    out     dx, ax

    ; Older QEMU / Bochs ACPI shutdown
    mov     dx, 0xB004
    mov     ax, 0x2000
    out     dx, ax

    ; VirtualBox ACPI shutdown
    mov     dx, 0x4004
    mov     ax, 0x3400
    out     dx, ax

    ; QEMU isa-debug-exit device (if enabled)
    mov     dx, 0x501
    xor     al, al
    out     dx, al

.halt:
    cli
    hlt
    jmp     .halt

; ============================================================================
; 6. Hard Reset: 0xCF9 PCH first, then 8042 if present, then triple fault
; void machine_reboot(void) — never returns
;
; Every wait is iteration- and/or TSC-capped. Do not call pit_delay_us here:
; pit_wait_ticks polls port 0x61 bit 5 with no timeout. Do not `out` to the
; 8042 if its input buffer is still full — that I/O can stall the CPU forever.
; ============================================================================
machine_reboot:
    cli

    ; Park APs with INIT (all excluding self). Bounded ICR wait; ignore failure.
    mov     rax, [rel g_smp_apic_base]
    test    rax, rax
    jz      .flush
    mov     ecx, 100000
.icr_idle:
    test    dword [rax + APIC_REG_ICR_LO], 0x1000
    jz      .ipi
    pause
    dec     ecx
    jnz     .icr_idle
    jmp     .flush                      ; ICR stuck; skip rather than hang
.ipi:
    mov     dword [rax + APIC_REG_ICR_HI], 0
    mov     dword [rax + APIC_REG_ICR_LO], 0x000C4500

    ; Drain UART TX (LSR.TEMT) so "Rebooting..." and the first marker get out
.flush:
    mov     ecx, 100000
.flush_lp:
    mov     dx, COM1_LSR
    in      al, dx
    test    al, 0x40
    jnz     .do_cf9
    pause
    dec     ecx
    jnz     .flush_lp

.do_cf9:
    lea     rsi, [rel msg_rst_cf9]
    call    reboot_mark
%ifndef REBOOT_TEST_SKIP_CF9
    mov     dx, RST_CNT_PORT
    mov     al, 0x02                    ; SYS_RST
    out     dx, al
    mov     edi, 20
    call    reboot_delay_us
    mov     dx, RST_CNT_PORT
    mov     al, 0x06                    ; SYS_RST | RST_CPU  (hard reset)
    out     dx, al
    mov     edi, 50000
    call    reboot_delay_us
    mov     dx, RST_CNT_PORT
    mov     al, 0x0E                    ; FULL_RST | RST_CPU | SYS_RST
    out     dx, al
    mov     edi, 50000
    call    reboot_delay_us
%endif

    ; 8042 pulse only if a controller is present and accepting commands
.do_kbc:
    lea     rsi, [rel msg_rst_kbc]
    call    reboot_mark
%ifdef REBOOT_TEST_KBC_FF
    mov     al, 0xFF
%elifdef REBOOT_TEST_KBC_STUCK
    mov     al, 0x02                    ; IBF set, not 0xFF
%else
    in      al, PS2_STATUS
%endif
    cmp     al, 0xFF                    ; floating / missing 8042
    je      .do_tf
    mov     ecx, 100000
.kbc_wait:
%ifdef REBOOT_TEST_KBC_STUCK
    mov     al, 0x02
%else
    in      al, PS2_STATUS
%endif
    test    al, 0x02                    ; IBF
    jz      .kbc_go
    pause
    dec     ecx
    jnz     .kbc_wait
    jmp     .do_tf                      ; still full: do not `out` (can stall)
.kbc_go:
    mov     al, KBC_CMD_RESET
    out     PS2_STATUS, al
    mov     edi, 50000
    call    reboot_delay_us

.do_tf:
    lea     rsi, [rel msg_rst_tf]
    call    reboot_mark
    lidt    [rel null_idt_ptr]
    int3
.hang:
    hlt
    jmp     .hang

; void reboot_mark(const char *msg in rsi) — bounded COM1 line, then '\n'
reboot_mark:
.lp:
    mov     al, [rsi]
    test    al, al
    jz      .nl
    inc     rsi
    call    reboot_putc
    jmp     .lp
.nl:
    mov     al, 10
    call    reboot_putc
    ret

; void reboot_putc(uint8 al) — like serial_putc but gives up after 100k polls
reboot_putc:
    mov     r8b, al
    mov     ecx, 100000
    mov     dx, COM1_LSR
.wait:
    in      al, dx
    test    al, 0x20                    ; THRE
    jnz     .go
    pause
    dec     ecx
    jnz     .wait
    ret
.go:
    mov     dx, COM1_PORT
    mov     al, r8b
    out     dx, al
    ret

; void reboot_delay_us(uint32 us in edi) — TSC delay with a hard iteration cap
reboot_delay_us:
    push    rbx
    mov     rax, [rel g_tsc_hz]
    test    rax, rax
    jz      .spin
    mov     ecx, edi
    test    ecx, ecx
    jnz     .have_us
    mov     ecx, 1
.have_us:
    mul     rcx                         ; rdx:rax = tsc_hz * us
    mov     rcx, 1000000
    cmp     rdx, rcx
    jae     .spin                       ; pathological; fall back
    div     rcx                         ; rax = ticks
    mov     rbx, rax
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    add     rbx, rax                    ; deadline
    mov     ecx, 20000000               ; hard cap (~tens of ms even if TSC is odd)
.tsc_lp:
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    cmp     rax, rbx
    jae     .done
    pause
    dec     ecx
    jnz     .tsc_lp
    jmp     .done
.spin:
    mov     ecx, edi
    shl     ecx, 8                      ; ~256 loops/us, conservative
    test    ecx, ecx
    jnz     .spin_lp
    mov     ecx, 256
.spin_lp:
    pause
    dec     ecx
    jnz     .spin_lp
.done:
    pop     rbx
    ret

; void check_reboot_key(void) — poll COM1 once; Ctrl-R/BREAK resets the box.
; Other bytes typed while the model is busy are dropped. Clobbers eax, edx.
check_reboot_key:
    call    serial_try_getc
    cmp     eax, REBOOT_KEY
    je      machine_reboot
    ret

; ----------------------------------------------------------------------------
; Line history for console_readline (r12 = buf, rbx = len, r13 = max chars).
; hist_buf holds the last HIST_MAX lines, oldest first; hist_view is the entry
; on screen, -1 while editing the new line (saved in hist_draft on the first Up).
; ----------------------------------------------------------------------------
hist_save_line:                         ; buf is NUL-terminated here
    test    ebx, ebx
    jz      .ret
    mov     eax, [rel hist_count]       ; skip a repeat of the newest entry
    test    eax, eax
    jz      .store
    dec     eax
    imul    eax, eax, LINE_BUF_SIZE
    lea     rsi, [rel hist_buf]
    add     rsi, rax
    mov     rdi, r12
.cmp:
    mov     al, [rdi]
    cmp     al, [rsi]
    jne     .store
    test    al, al
    jz      .ret
    inc     rdi
    inc     rsi
    jmp     .cmp
.store:
    mov     eax, [rel hist_count]
    cmp     eax, HIST_MAX
    jb      .append
    lea     rdi, [rel hist_buf]         ; full: drop the oldest
    lea     rsi, [rel hist_buf + LINE_BUF_SIZE]
    mov     ecx, (HIST_MAX - 1) * LINE_BUF_SIZE
    rep     movsb
    mov     eax, HIST_MAX - 1
.append:
    imul    edx, eax, LINE_BUF_SIZE
    inc     eax
    mov     [rel hist_count], eax
    lea     rdi, [rel hist_buf]
    add     rdi, rdx
    mov     rsi, r12
.cp:
    mov     al, [rsi]
    mov     [rdi], al
    inc     rsi
    inc     rdi
    test    al, al
    jnz     .cp
.ret:
    ret

hist_save_draft:
    mov     byte [r12 + rbx], 0         ; the line is only terminated on Enter
    lea     rdi, [rel hist_draft]
    mov     rsi, r12
    lea     ecx, [ebx + 1]
    rep     movsb
    ret

hist_load_draft:
    lea     rsi, [rel hist_draft]
    jmp     hist_replace_line

hist_load_view:
    mov     eax, [rel hist_view]
    imul    eax, eax, LINE_BUF_SIZE
    lea     rsi, [rel hist_buf]
    add     rsi, rax
    ; fall through

; rsi = NUL-terminated text: erase the line on screen and type rsi in its place
hist_replace_line:
    push    rsi
.erase:                                 ; one "\b \b" per glyph, not per byte
    test    ebx, ebx
    jz      .put
    dec     ebx
    mov     al, [r12 + rbx]
    and     al, 0xC0
    cmp     al, 0x80
    je      .erase                      ; UTF-8 continuation byte: no cell of its own
    mov     al, 8                       ; "\b \b" on COM1, '\b' on VGA (as Backspace)
    call    serial_putc
    mov     al, ' '
    call    serial_putc
    mov     al, 8
    call    serial_putc
    mov     dil, 8
    call    vga_putc_utf8
    jmp     .erase
.put:
    call    vga_update_cursor
    pop     rsi
    ; rcx = bytes to copy: up to r13, but never ending inside a UTF-8 character.
    ; If the limit cuts a character (the next source byte is a continuation
    ; byte), back off to the lead byte so the whole character is left out.
    xor     ecx, ecx
.len:
    cmp     rcx, r13
    jae     .at_limit
    cmp     byte [rsi + rcx], 0
    je      .len_done
    inc     rcx
    jmp     .len
.at_limit:
    cmp     byte [rsi + rcx], 0         ; fits exactly
    je      .len_done
.back:
    test    rcx, rcx
    jz      .len_done
    mov     al, [rsi + rcx]
    and     al, 0xC0
    cmp     al, 0x80
    jne     .len_done
    dec     rcx
    jmp     .back
.len_done:
    xor     ebx, ebx
    push    rcx                         ; [rsp + 8] = byte count, [rsp] = source
    push    rsi
.cp:
    cmp     rbx, [rsp + 8]
    jae     .done
    mov     rsi, [rsp]
    movzx   edi, byte [rsi + rbx]
    mov     [r12 + rbx], dil
    inc     rbx
    call    console_putc
    jmp     .cp
.done:
    add     rsp, 16
    mov     byte [r12 + rbx], 0
    ret

; ============================================================================
; Read-only Lookup Tables
; ============================================================================
section .rodata

align 8
null_idt_ptr:   dw 0
                dq 0
msg_rst_cf9:    db "rst:cf9", 0
msg_rst_kbc:    db "rst:kbc", 0
msg_rst_tf:     db "rst:tf", 0

; Unicode U+00A0..U+00FF -> CP437
; Unsupported characters map to '?'
latin1_cp437_tbl:
    db 0xFF, 0xAD, 0x9B, 0x9C, 0x3F, 0x9D, 0x3F, 0x3F, 0x3F, 0x3F, 0xA6, 0xAE, 0xAA, 0x3F, 0x3F, 0x3F
    db 0xF8, 0xF1, 0xFD, 0x3F, 0x3F, 0xE6, 0x3F, 0xFA, 0x3F, 0x3F, 0xA7, 0xAF, 0xAC, 0xAB, 0x3F, 0xA8
    db 0x3F, 0x3F, 0x3F, 0x3F, 0x8E, 0x8F, 0x92, 0x80, 0x3F, 0x90, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F
    db 0x3F, 0xA5, 0x3F, 0x3F, 0x3F, 0x3F, 0x99, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x9A, 0x3F, 0x3F, 0xE1
    db 0x85, 0xA0, 0x83, 0x3F, 0x84, 0x86, 0x91, 0x87, 0x8A, 0x82, 0x88, 0x89, 0x8D, 0xA1, 0x8C, 0x8B
    db 0x3F, 0xA4, 0x95, 0xA2, 0x93, 0x3F, 0x94, 0xF6, 0x3F, 0x97, 0xA3, 0x96, 0x81, 0x3F, 0x3F, 0x98

; Unicode U+00A0..U+00FF -> framebuffer glyph index
latin1_fb_tbl:
    db 0xFF, 0xAD, 0x9B, 0x9C, 0x9E, 0x9D, 0x9F, 0xA9, 0xB0, 0xB1, 0xA6, 0xAE, 0xAA, 0xB2, 0xB3, 0xB4
    db 0xF8, 0xF1, 0xFD, 0xB5, 0xB6, 0xE6, 0xB7, 0xFA, 0xB8, 0xB9, 0xA7, 0xAF, 0xAC, 0xAB, 0xBA, 0xA8
    db 0xBB, 0xBC, 0xBD, 0xBE, 0x8E, 0x8F, 0x92, 0x80, 0xBF, 0x90, 0xC0, 0xC1, 0xC2, 0xC3, 0xC4, 0xC5
    db 0xC6, 0xA5, 0xC7, 0xC8, 0xC9, 0xCA, 0x99, 0xCB, 0xCC, 0xCD, 0xCE, 0xCF, 0x9A, 0xD0, 0xD1, 0xE1
    db 0x85, 0xA0, 0x83, 0xD2, 0x84, 0x86, 0x91, 0x87, 0x8A, 0x82, 0x88, 0x89, 0x8D, 0xA1, 0x8C, 0x8B
    db 0xD3, 0xA4, 0x95, 0xA2, 0x93, 0xD4, 0x94, 0xF6, 0xD5, 0x97, 0xA3, 0x96, 0x81, 0xD6, 0xD7, 0x98

; Cyrillic U+0410..U+044F (А..Я, а..я) -> single-char ASCII translit for VGA
cyr_ascii_tbl:
    ; А Б В Г Д Е Ж З И Й К Л М Н О П Р С Т У Ф Х Ц Ч Ш Щ Ъ Ы Ь Э Ю Я
    db 'A','B','V','G','D','E','Z','Z','I','Y','K','L','M','N','O','P'
    db 'R','S','T','U','F','H','C','C','S','S',"'",'Y',"'",'E','U','A'
    ; а б в г д е ж з и й к л м н о п р с т у ф х ц ч ш щ ъ ы ь э ю я
    db 'a','b','v','g','d','e','z','z','i','y','k','l','m','n','o','p'
    db 'r','s','t','u','f','h','c','c','s','s',"'",'y',"'",'e','u','a'

; PS/2 Scancode Set 1 -> ASCII (unshifted, 128 bytes)
ps2_tbl_norm:
    db 0,   27,  '1', '2', '3', '4', '5', '6', '7', '8', '9', '0', '-', '=', 8,   9
    db 'q', 'w', 'e', 'r', 't', 'y', 'u', 'i', 'o', 'p', '[', ']', 10,  0,   'a', 's'
    db 'd', 'f', 'g', 'h', 'j', 'k', 'l', ';', "'", '`', 0,   '\', 'z', 'x', 'c', 'v'
    db 'b', 'n', 'm', ',', '.', '/', 0,   '*', 0,   ' ', 0,   0,   0,   0,   0,   0
    times 64 db 0

; PS/2 Scancode Set 1 -> ASCII (shifted, 128 bytes)
ps2_tbl_shift:
    db 0,   27,  '!', '@', '#', '$', '%', '^', '&', '*', '(', ')', '_', '+', 8,   9
    db 'Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O', 'P', '{', '}', 10,  0,   'A', 'S'
    db 'D', 'F', 'G', 'H', 'J', 'K', 'L', ':', '"', '~', 0,   '|', 'Z', 'X', 'C', 'V'
    db 'B', 'N', 'M', '<', '>', '?', 0,   '*', 0,   ' ', 0,   0,   0,   0,   0,   0
    times 64 db 0

; ============================================================================
; Driver State (.bss)
; ============================================================================
section .bss
alignb 8
g_tsc_hz:       resq 1
g_tsc_mhz:      resq 1
g_vga_base:     resq 1                  ; VGA_MEM (set in boot.asm) or fbcon shadow
vga_row:        resd 1
vga_col:        resd 1
utf8_cp:        resd 1
utf8_rem:       resd 1
vga_attr:       resb 1
vga_wrap_buf:   resb VGA_COLS
ps2_shift:      resb 1
ps2_ext:        resb 1                  ; 1 after an 0xE0 prefix byte
esc_state:      resb 1                  ; serial: 0, 1 after ESC, 2 inside ESC [ / ESC O
last_was_cr:    resb 1
alignb 4
hist_count:     resd 1                  ; lines in hist_buf
hist_view:      resd 1                  ; entry on screen, -1 = the new line
hist_buf:       resb HIST_MAX * LINE_BUF_SIZE
hist_draft:     resb LINE_BUF_SIZE
