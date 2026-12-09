package chud_dash

// Minimal raw-mode terminal + cell canvas for the dashboard. Talks to /dev/tty directly, so it keeps
// working after stdout/stderr are redirected into the engine log. The whole frame is composed in a
// cell grid and written with a single write() per frame (no flicker, no curses dependency).

import "core:strings"
import "core:sys/linux"
import "core:sys/posix"
import "core:unicode/utf8"

Term :: struct {
	fd:    linux.Fd,
	saved: posix.termios,
	ok:    bool,
}

term_open :: proc() -> (t: Term, ok: bool) {
	fd, err := linux.open("/dev/tty", {.RDWR, .CLOEXEC})
	if err != .NONE do return
	t.fd = fd
	if posix.tcgetattr(posix.FD(fd), &t.saved) != .OK {
		linux.close(fd)
		return
	}
	raw := t.saved
	raw.c_lflag -= {.ECHO, .ICANON, .ISIG, .IEXTEN}
	raw.c_iflag -= {.IXON, .ICRNL}
	raw.c_cc[.VMIN] = 0
	raw.c_cc[.VTIME] = 0
	if posix.tcsetattr(posix.FD(fd), .TCSANOW, &raw) != .OK {
		linux.close(fd)
		return
	}
	t.ok = true
	term_write(&t, "\e[?1049h\e[?25l\e[2J")
	return t, true
}

// Safe to call more than once (normal exit and the panic hook both call it).
term_close :: proc "contextless" (t: ^Term) {
	if !t.ok do return
	t.ok = false
	s := "\e[0m\e[?25h\e[?1049l"
	_, _ = linux.write(t.fd, transmute([]u8)s)
	_ = posix.tcsetattr(posix.FD(t.fd), .TCSANOW, &t.saved)
}

term_write :: proc "contextless" (t: ^Term, s: string) {
	b := transmute([]u8)s
	for len(b) > 0 {
		n, err := linux.write(t.fd, b)
		if err == .EINTR do continue
		if err != .NONE || n <= 0 do return
		b = b[n:]
	}
}

@(private = "file")
Winsize :: struct {
	rows, cols, xpixel, ypixel: u16,
}

term_size :: proc(t: ^Term) -> (w, h: int) {
	ws: Winsize
	if linux.ioctl(t.fd, linux.TIOCGWINSZ, uintptr(&ws)) != 0 || ws.cols == 0 {
		return 80, 24
	}
	return int(ws.cols), int(ws.rows)
}

Key :: enum u8 {
	None,
	Char,
	Up,
	Down,
	Left,
	Right,
	Page_Up,
	Page_Down,
	Home,
	End,
	Enter,
	Esc,
	Ctrl_C,
}

Key_Event :: struct {
	key: Key,
	ch:  rune, // for .Char
}

// Waits up to `timeout_ms` for one key press.
term_read_key :: proc(t: ^Term, timeout_ms: int) -> Key_Event {
	pfd := [1]linux.Poll_Fd{{fd = t.fd, events = {.IN}}}
	n, _ := linux.poll(pfd[:], i32(timeout_ms))
	if n <= 0 do return {}
	buf: [64]u8
	r, err := linux.read(t.fd, buf[:])
	if err != .NONE || r <= 0 do return {}
	b := buf[:r]
	switch {
	case b[0] == 0x1b && len(b) == 1:
		return {key = .Esc}
	case b[0] == 0x1b && len(b) >= 3 && (b[1] == '[' || b[1] == 'O'):
		switch b[2] {
		case 'A': return {key = .Up}
		case 'B': return {key = .Down}
		case 'C': return {key = .Right}
		case 'D': return {key = .Left}
		case 'H': return {key = .Home}
		case 'F': return {key = .End}
		case '5': return {key = .Page_Up}
		case '6': return {key = .Page_Down}
		}
		return {}
	case b[0] == 0x1b:
		return {key = .Esc}
	case b[0] == '\r' || b[0] == '\n':
		return {key = .Enter}
	case b[0] == 3:
		return {key = .Ctrl_C}
	}
	ch, _ := utf8.decode_rune(b)
	return {key = .Char, ch = ch}
}

// --- Canvas -----------------------------------------------------------------------------------

Style :: enum u8 {
	Text,   // regular foreground
	Title,  // bold foreground
	Muted,  // secondary text, borders
	Faint,  // meter tracks
	Accent, // green highlight
	Select, // selected row
	Warn,
	Bad,
}

@(private = "file")
SGR := [Style]string {
	.Text   = "\e[0;38;5;252m",
	.Title  = "\e[0;1;38;5;255m",
	.Muted  = "\e[0;38;5;245m",
	.Faint  = "\e[0;38;5;238m",
	.Accent = "\e[0;1;38;5;150m",
	.Select = "\e[0;1;38;5;234;48;5;150m",
	.Warn   = "\e[0;1;38;5;222m",
	.Bad    = "\e[0;1;38;5;210m",
}

Cell :: struct {
	r: rune,
	s: Style,
}

Canvas :: struct {
	w, h:  int,
	cells: [dynamic]Cell,
	out:   strings.Builder,
}

canvas_begin :: proc(c: ^Canvas, w, h: int) {
	c.w, c.h = w, h
	resize(&c.cells, w * h)
	for &cell in c.cells do cell = {' ', .Text}
}

// Draws `text` at (y, x), clipped to the canvas and to `limit` cells. Control characters (logs are
// data, not terminal commands) are drawn as spaces.
put :: proc(c: ^Canvas, y, x: int, text: string, style := Style.Text, limit := -1) -> int {
	if y < 0 || y >= c.h || x >= c.w do return 0
	room := c.w - x
	if limit >= 0 do room = min(room, limit)
	col := x
	for r in text {
		if col - x >= room do break
		if col >= 0 {
			ch := r
			if ch < 0x20 || (ch >= 0x7f && ch < 0xa0) do ch = ' '
			c.cells[y * c.w + col] = {ch, style}
		}
		col += 1
	}
	return col - x
}

// Right-aligned text ending just before column `right`.
put_right :: proc(c: ^Canvas, y, right: int, text: string, style := Style.Text) {
	put(c, y, right - strings.rune_count(text), text, style)
}

fill :: proc(c: ^Canvas, y, x, n: int, r: rune, style: Style) {
	for i in 0 ..< n {
		col := x + i
		if y < 0 || y >= c.h || col < 0 || col >= c.w do continue
		c.cells[y * c.w + col] = {r, style}
	}
}

panel :: proc(c: ^Canvas, y, x, h, w: int, title: string) {
	if h < 3 || w < 8 do return
	fill(c, y, x + 1, w - 2, '─', .Muted)
	fill(c, y + h - 1, x + 1, w - 2, '─', .Muted)
	put(c, y, x, "╭", .Muted)
	put(c, y, x + w - 1, "╮", .Muted)
	put(c, y + h - 1, x, "╰", .Muted)
	put(c, y + h - 1, x + w - 1, "╯", .Muted)
	for r in y + 1 ..< y + h - 1 {
		put(c, r, x, "│", .Muted)
		put(c, r, x + w - 1, "│", .Muted)
	}
	put(c, y, x + 2, " ", .Muted)
	n := put(c, y, x + 3, strings.to_upper(title, context.temp_allocator), .Accent, w - 6)
	put(c, y, x + 3 + n, " ", .Muted)
}

// Horizontal bar: `value` of `total` filled.
meter :: proc(c: ^Canvas, y, x, width: int, value, total: f64) {
	if width <= 0 do return
	n := 0
	if total > 0 && value > 0 do n = clamp(int(f64(width) * value / total + 0.5), 0, width)
	fill(c, y, x, n, '━', .Accent)
	fill(c, y, x + n, width - n, '─', .Faint)
}

canvas_flush :: proc(c: ^Canvas, t: ^Term) {
	strings.builder_reset(&c.out)
	cur := Style(255)
	for y in 0 ..< c.h {
		// Absolute positioning per row: robust against terminals that auto-wrap the last column.
		strings.write_string(&c.out, "\e[")
		strings.write_int(&c.out, y + 1)
		strings.write_string(&c.out, ";1H")
		for x in 0 ..< c.w {
			if y == c.h - 1 && x == c.w - 1 do break // writing the last cell would scroll
			cell := c.cells[y * c.w + x]
			if cell.s != cur {
				strings.write_string(&c.out, SGR[cell.s])
				cur = cell.s
			}
			strings.write_rune(&c.out, cell.r)
		}
	}
	strings.write_string(&c.out, "\e[0m")
	term_write(t, strings.to_string(c.out))
}

canvas_destroy :: proc(c: ^Canvas) {
	delete(c.cells)
	strings.builder_destroy(&c.out)
}
