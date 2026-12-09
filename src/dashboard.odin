package chud

// `chud --dashboard`: an interactive terminal console for JSON launch profiles (see profile.odin).
//
// Launching a profile loads the model in this process on an engine thread and serves the
// OpenAI-compatible API on the profile's host:port, exactly as `--serve` would. The UI thread reads
// live state from the `telemetry` snapshot, so request progress, MoE cache and MTP stats stay
// current even while a request runs. Engine output (stdout/stderr) is captured into a ring buffer
// (L key) and ~/.local/state/chud/dashboard.log so it cannot scribble over the screen.
//
// One model at a time: a switch stops the current server, unloads it (freeing VRAM) and loads the
// next profile. A stop requested during a request takes effect once that request finishes.

import "base:runtime"
import "core:fmt"
import "core:mem/virtual"
import "core:net"
import "core:os"
import "core:strings"
import "core:sync"
import "core:sys/linux"
import "core:thread"
import "core:time"

import "dash"
import "model"
import "server"
import "telemetry"
import cvk "vk"

// --- Engine log capture -----------------------------------------------------------------------

LOG_CAP :: 4000

Log_Ring :: struct {
	mu:    sync.Mutex,
	lines: [LOG_CAP]string,
	head:  int, // next write slot
	n:     int,
}

@(private = "file")
log_push :: proc(l: ^Log_Ring, line: string) {
	sync.guard(&l.mu)
	delete(l.lines[l.head], runtime.heap_allocator())
	l.lines[l.head] = strings.clone(line, runtime.heap_allocator())
	l.head = (l.head + 1) % LOG_CAP
	l.n = min(l.n + 1, LOG_CAP)
}

// Copies up to `count` lines ending `skip` lines before the newest, oldest first.
@(private = "file")
log_tail :: proc(l: ^Log_Ring, count, skip: int, allocator := context.temp_allocator) -> []string {
	sync.guard(&l.mu)
	skipped := clamp(skip, 0, max(l.n - 1, 0))
	n := clamp(count, 0, l.n - skipped)
	out := make([]string, n, allocator)
	for i in 0 ..< n {
		idx := (l.head - skipped - n + i + 2 * LOG_CAP) % LOG_CAP
		out[i] = strings.clone(l.lines[idx], allocator)
	}
	return out
}

@(private = "file")
Log_Reader :: struct {
	ring:    ^Log_Ring,
	pipe_rd: linux.Fd,
	file_fd: linux.Fd, // -1 = no log file
}

@(private = "file")
log_reader_proc :: proc(r: ^Log_Reader) {
	buf: [8192]u8
	line := make([dynamic]u8, 0, 512)
	for {
		n, err := linux.read(r.pipe_rd, buf[:])
		if err == .EINTR do continue
		if err != .NONE || n <= 0 do break
		if r.file_fd >= 0 {
			rest := buf[:n]
			for len(rest) > 0 {
				w, werr := linux.write(r.file_fd, rest)
				if werr == .EINTR do continue
				if werr != .NONE || w <= 0 do break
				rest = rest[w:]
			}
		}
		for b in buf[:n] {
			switch {
			case b == '\n' || len(line) >= 4096:
				log_push(r.ring, string(line[:]))
				clear(&line)
			case b != '\r':
				append(&line, b)
			}
		}
	}
}

// Redirects this process's stdout/stderr into a pipe drained by a reader thread.
@(private = "file")
log_capture_start :: proc(ring: ^Log_Ring, log_path: string) -> bool {
	fds: [2]linux.Fd
	if linux.pipe2(&fds, {.CLOEXEC}) != .NONE do return false
	file_fd := linux.Fd(-1)
	if cpath, cerr := strings.clone_to_cstring(log_path, context.temp_allocator); cerr == nil {
		if fd, oerr := linux.open(cpath, {.WRONLY, .CREAT, .TRUNC, .CLOEXEC, .NOFOLLOW}, {.IRUSR, .IWUSR}); oerr == .NONE {
			file_fd = fd
		}
	}
	if _, err := linux.dup2(fds[1], 1); err != .NONE do return false
	if _, err := linux.dup2(fds[1], 2); err != .NONE do return false
	linux.close(fds[1])
	reader := new(Log_Reader)
	reader^ = {ring = ring, pipe_rd = fds[0], file_fd = file_fd}
	thread.create_and_start_with_poly_data(reader, log_reader_proc, self_cleanup = true)
	return true
}

@(private = "file")
state_dir :: proc() -> string {
	if xdg := os.get_env("XDG_STATE_HOME", context.temp_allocator); xdg != "" {
		return strings.concatenate({xdg, "/chud"}, context.temp_allocator)
	}
	return strings.concatenate({os.get_env("HOME", context.temp_allocator), "/.local/state/chud"}, context.temp_allocator)
}

// --- Engine thread ----------------------------------------------------------------------------

Engine :: struct {
	mu:            sync.Mutex,
	cond:          sync.Cond,
	quit:          bool,
	pending:       bool,
	pending_p:     Profile,
	pending_arena: virtual.Arena,
	running:       bool,
	running_id:    telemetry.Text,
	pending_id:    telemetry.Text,
	last_id:       telemetry.Text, // most recently launched profile (stays after it stops/fails)
}

Engine_View :: struct {
	running, pending, stopping: bool,
	running_id, pending_id, last_id: string,
}

@(private = "file")
engine_view :: proc(e: ^Engine) -> (v: Engine_View) {
	sync.guard(&e.mu)
	v.running = e.running
	v.pending = e.pending
	v.stopping = e.running && server.stop_requested()
	v.running_id = strings.clone(telemetry.text(&e.running_id), context.temp_allocator)
	v.pending_id = strings.clone(telemetry.text(&e.pending_id), context.temp_allocator)
	v.last_id = strings.clone(telemetry.text(&e.last_id), context.temp_allocator)
	return
}

// Queue `p` to run once the engine is free (immediately when nothing is loaded).
@(private = "file")
engine_launch :: proc(e: ^Engine, p: ^Profile, mtp_override: int) {
	sync.guard(&e.mu)
	if e.pending do virtual.arena_destroy(&e.pending_arena)
	e.pending_arena = {}
	_ = virtual.arena_init_growing(&e.pending_arena)
	e.pending_p = profile_clone(p^, virtual.arena_allocator(&e.pending_arena))
	if mtp_override >= 0 do e.pending_p.args.mtp_draft = mtp_override
	telemetry.text_set(&e.pending_id, p.id)
	e.pending = true
	sync.cond_signal(&e.cond)
}

@(private = "file")
engine_proc :: proc(e: ^Engine) {
	for {
		sync.lock(&e.mu)
		for !e.pending && !e.quit do sync.cond_wait(&e.cond, &e.mu)
		if e.quit {
			sync.unlock(&e.mu)
			return
		}
		arena := e.pending_arena
		p := e.pending_p
		e.pending_arena = {}
		e.pending = false
		e.running = true
		telemetry.text_set(&e.running_id, p.id)
		telemetry.text_set(&e.last_id, p.id)
		telemetry.text_set(&e.pending_id, "")
		server.reset_stop()
		sync.unlock(&e.mu)

		engine_run(&p)
		virtual.arena_destroy(&arena)
		free_all(context.temp_allocator)

		sync.lock(&e.mu)
		e.running = false
		telemetry.text_set(&e.running_id, "")
		sync.unlock(&e.mu)
	}
}

// True when host:port can be bound right now. Checked before any GPU work, so a second model is
// never loaded next to a server that already holds the port (and most of the VRAM).
// Any listener on the port counts, on any address: 127.0.0.1:8095 and 192.168.31.73:8095 bind
// side by side, but are two models on one GPU.
port_available :: proc(host: string, port: int) -> bool {
	if dash.port_listening(port) do return false
	addr, ok := net.parse_ip4_address(host)
	if !ok do addr = net.IP4_Loopback
	sock, err := net.listen_tcp(net.Endpoint{address = addr, port = port}, 1)
	if err != nil do return false
	net.close(sock)
	return true
}

@(private = "file")
engine_run :: proc(p: ^Profile) {
	telemetry.begin_load(p.name)
	fmt.printf("\n[dashboard] ===== %s | launching profile %s (%s)\n", timestamp(), p.id, p.path)
	fmt.printf("[dashboard] %s\n", profile_command(p, context.temp_allocator))
	if !port_available(p.args.host, p.args.port) {
		msg := fmt.tprintf("%s:%d is already in use (another chud or llama-server?). Nothing was loaded.", p.args.host, p.args.port)
		fmt.printf("[dashboard] ERROR %s\n", msg)
		telemetry.set_failed(msg)
		return
	}
	profile_apply_env(p)
	defer profile_clear_env(p)

	ctx, vk_ok := cvk.init_context(false)
	if !vk_ok {
		telemetry.set_failed("Vulkan initialization failed. Press L for the log.")
		return
	}
	ok := run_model(&ctx, p.args)
	cvk.destroy_context(&ctx)

	snap: telemetry.Snapshot
	telemetry.snapshot(&snap)
	switch {
	case ok:
		telemetry.set_offline()
		fmt.printf("[dashboard] %s | profile %s stopped, model unloaded\n", timestamp(), p.id)
	case snap.phase != .Failed:
		telemetry.set_failed("The model failed to load or exited with an error. Press L for the log.")
		fmt.printf("[dashboard] %s | profile %s failed\n", timestamp(), p.id)
	}
}

@(private = "file")
timestamp :: proc() -> string {
	h, m, s := time.clock_from_time(time.time_add(time.now(), local_utc_offset()))
	return fmt.tprintf("%02d:%02d:%02d", h, m, s)
}

// Local UTC offset from /etc/localtime is overkill here; use the TZ-aware libc localtime.
foreign import libc "system:c"
@(private = "file")
Tm :: struct {
	sec, min, hour, mday, mon, year, wday, yday, isdst: i32,
	gmtoff:                                             i64,
	zone:                                               cstring,
}
@(default_calling_convention = "c", private = "file")
foreign libc {
	localtime_r :: proc(t: ^i64, out: ^Tm) -> ^Tm ---
}

@(private = "file")
local_utc_offset :: proc() -> time.Duration {
	now := time.to_unix_seconds(time.now())
	tm: Tm
	if localtime_r(&now, &tm) == nil do return 0
	return time.Duration(tm.gmtoff) * time.Second
}

// --- UI state ---------------------------------------------------------------------------------

@(private = "file")
Overlay :: enum {
	None,
	History,
	Log,
	Profile,
}

@(private = "file")
Confirm :: enum {
	None,
	Stop,
	Kill,
	Kill_External,
	Launch_Anyway,
	Switch,
	Quit,
}

@(private = "file")
App :: struct {
	dir:          string,
	arena:        virtual.Arena,
	profiles:     [dynamic]Profile,
	list_err:     string,
	sel:          int,
	overlay:      Overlay,
	log_scroll:   int,
	confirm:      Confirm,
	confirm_idx:  int,
	confirm_pid:  int, // Kill_External target
	port_busy:    map[int]bool, // profile port -> something (not us) listens on it; refreshed each sample
	notice:       [256]u8,
	notice_n:     int,
	notice_style: dash.Style,
	notice_t:     time.Tick,
	mtp_override: int, // -1 = use the profile's "mtp"
	log:          Log_Ring,
	log_path:     string,
	engine:       Engine,
	ev:           Engine_View,
	snap:         telemetry.Snapshot,
	clock:        string,

	// Sampled about once per second
	hw:           dash.Hardware,
	pp:           dash.Package_Power,
	sample_t:     time.Tick,
	sampled:      bool,
	win_moe:      telemetry.Moe_Counters,
	win_cpu:      f64,
	moe_live:     bool, // rates below cover the last window (else cumulative since load)
	moe_hit:      Maybe(f64),
	moe_fetch:    Maybe(f64),
	miss_rate:    f64,
	promo_rate:   f64,
	cpu_pct:      Maybe(f64),
	rss_anon_kib: int,
	rss_file_kib: int,
}

@(private = "file")
notify :: proc(app: ^App, style: dash.Style, format: string, args: ..any) {
	s := fmt.bprintf(app.notice[:], format, ..args)
	app.notice_n = len(s)
	app.notice_style = style
	app.notice_t = time.tick_now()
}

NOTICE_TTL :: 8 * time.Second

@(private = "file")
reload_profiles :: proc(app: ^App) {
	selected_id := ""
	if app.sel < len(app.profiles) do selected_id = strings.clone(app.profiles[app.sel].id, context.temp_allocator)
	virtual.arena_destroy(&app.arena)
	app.arena = {}
	_ = virtual.arena_init_growing(&app.arena)
	app.profiles, app.list_err = profiles_load_dir(app.dir, virtual.arena_allocator(&app.arena))
	app.sel = 0
	for p, i in app.profiles {
		if p.id == selected_id do app.sel = i
	}
}

@(private = "file")
profile_index :: proc(app: ^App, id: string) -> int {
	if id == "" do return -1
	for p, i in app.profiles {
		if p.id == id do return i
	}
	return -1
}

// Busy = the engine is doing something a stop would have to wait for.
@(private = "file")
is_busy :: proc(app: ^App) -> bool {
	return app.ev.running && (app.snap.phase == .Prefill || app.snap.phase == .Decode)
}

@(private = "file")
sample :: proc(app: ^App) {
	now := time.tick_now()
	if app.sampled && time.tick_diff(app.sample_t, now) < time.Second do return
	dt := time.duration_seconds(time.tick_diff(app.sample_t, now)) if app.sampled else 0
	app.hw = dash.hardware_sample(&app.pp)
	cpu := telemetry.proc_cpu_seconds()
	if app.sampled && dt > 0 && cpu >= app.win_cpu {
		app.cpu_pct = 100.0 * (cpu - app.win_cpu) / dt
	}
	app.win_cpu = cpu
	app.rss_anon_kib, app.rss_file_kib = telemetry.proc_rss_kib()

	m := app.snap.moe
	w := app.win_moe
	app.moe_live = false
	app.miss_rate, app.promo_rate = 0, 0
	if app.sampled && dt > 0 && m.routed > w.routed {
		d := f64(m.routed - w.routed)
		app.moe_live = true
		app.moe_hit = f64(m.gpu_hits - w.gpu_hits) / d
		app.moe_fetch = f64(m.fetch_hits - w.fetch_hits) / d
		app.miss_rate = f64(m.cpu_misses - w.cpu_misses) / dt
		app.promo_rate = f64(m.promotions - w.promotions) / dt
	} else if m.routed > 0 {
		app.moe_hit = f64(m.gpu_hits) / f64(m.routed)
		app.moe_fetch = f64(m.fetch_hits) / f64(m.routed)
	} else {
		app.moe_hit, app.moe_fetch = nil, nil
	}
	app.win_moe = m
	app.sample_t = now
	app.sampled = true

	clear(&app.port_busy)
	for &p in app.profiles {
		if p.err != "" || p.args.port in app.port_busy do continue
		ours := app.ev.running && app.snap.port == p.args.port
		app.port_busy[p.args.port] = !ours && dash.port_listening(p.args.port)
	}
}

// --- Formatting -------------------------------------------------------------------------------

@(private = "file")
commas :: proc(n: int) -> string {
	raw := fmt.tprintf("%d", abs(n))
	b := strings.builder_make(context.temp_allocator)
	if n < 0 do strings.write_byte(&b, '-')
	for i in 0 ..< len(raw) {
		if i > 0 && (len(raw) - i) % 3 == 0 do strings.write_byte(&b, ',')
		strings.write_byte(&b, raw[i])
	}
	return strings.to_string(b)
}

@(private = "file")
rate_str :: proc(v: f64) -> string {
	return fmt.tprintf("%.1f", v) if v > 0 else "—"
}

@(private = "file")
gib :: proc(bytes: u64) -> f64 {
	return f64(bytes) / (1024.0 * 1024.0 * 1024.0)
}

@(private = "file")
short_ctx :: proc(n: int) -> string {
	return fmt.tprintf("%dK", n / 1024) if n > 0 else "—"
}

@(private = "file")
duration_str :: proc(d: time.Duration) -> string {
	s := int(time.duration_seconds(d))
	switch {
	case s < 60:   return fmt.tprintf("%ds", s)
	case s < 3600: return fmt.tprintf("%dm %02ds", s / 60, s % 60)
	}
	return fmt.tprintf("%dh %02dm", s / 3600, (s / 60) % 60)
}

// "stop" / "length" / "tool_calls"; "killed" / "error" for requests ended by the server;
// "aborted" when the client went away.
@(private = "file")
finish_label :: proc(e: ^telemetry.History_Entry) -> string {
	f := telemetry.text(&e.finish)
	if !e.aborted || f == "killed" || f == "error" do return f
	return "aborted by client"
}

// Model file or directory name without the "-00001-of-0000N.gguf" shard suffix.
@(private = "file")
model_label :: proc(path: string) -> string {
	name := basename(path)
	if i := strings.index(name, "-00001-of-"); i > 0 do return name[:i]
	return strings.trim_suffix(name, ".gguf")
}

@(private = "file")
basename :: proc(path: string) -> string {
	if i := strings.last_index_byte(strings.trim_right(path, "/"), '/'); i >= 0 {
		return strings.trim_right(path, "/")[i + 1:]
	}
	return path
}

PHASE_TEXT := [telemetry.Phase]string {
	.Offline = "Offline",
	.Loading = "Loading",
	.Idle    = "Idle",
	.Prefill = "Reading prompt",
	.Decode  = "Generating",
	.Failed  = "Failed",
}

@(private = "file")
phase_style :: proc(p: telemetry.Phase) -> dash.Style {
	switch p {
	case .Idle, .Prefill, .Decode: return .Accent
	case .Loading:                 return .Warn
	case .Failed:                  return .Bad
	case .Offline:                 return .Muted
	}
	return .Muted
}

// State label for profile `i` in the list.
@(private = "file")
profile_state :: proc(app: ^App, i: int) -> (label: string, style: dash.Style) {
	p := &app.profiles[i]
	if p.err != "" do return "Invalid profile", .Bad
	if app.ev.running && app.ev.running_id == p.id {
		if app.ev.stopping do return "Stopping", .Warn
		return PHASE_TEXT[app.snap.phase], phase_style(app.snap.phase)
	}
	if app.ev.pending && app.ev.pending_id == p.id do return "Queued", .Warn
	if !app.ev.running && app.ev.last_id == p.id && app.snap.phase == .Failed do return "Failed", .Bad
	if app.port_busy[p.args.port] do return fmt.tprintf("Port %d in use (X kills)", p.args.port), .Warn
	return "Offline", .Muted
}

// --- Panels -----------------------------------------------------------------------------------

@(private = "file")
draw_profiles :: proc(c: ^dash.Canvas, y, x, h, w: int, app: ^App, compact: bool) {
	dash.panel(c, y, x, h, w, "Profiles")
	if len(app.profiles) == 0 {
		dash.put(c, y + 1, x + 2, app.list_err if app.list_err != "" else fmt.tprintf("No *.json in %s", app.dir), .Warn, w - 4)
		return
	}
	stride := 1 if compact else 2
	visible := max((h - 2) / stride, 1)
	first := clamp(app.sel - visible + 1, 0, max(len(app.profiles) - visible, 0))
	for i in first ..< len(app.profiles) {
		r := y + 1 + (i - first) * stride
		if r >= y + h - 1 do break
		p := &app.profiles[i]
		selected := i == app.sel
		label, style := profile_state(app, i)
		prefix := "› " if selected else "  "
		room := w - 4
		if compact {
			line := fmt.tprintf("%s%-*s  %s", prefix, max(room - 18, 8), p.name, label)
			dash.put(c, r, x + 2, line, .Select if selected else style, room)
			continue
		}
		if selected do dash.fill(c, r, x + 2, room, ' ', .Select)
		dash.put(c, r, x + 2, strings.concatenate({prefix, p.name}, context.temp_allocator), .Select if selected else .Title, room)
		if r + 1 < y + h - 1 do dash.put(c, r + 1, x + 4, label, style, w - 6)
	}
}

// Static details of the selected profile, under the list.
@(private = "file")
draw_profile_card :: proc(c: ^dash.Canvas, y, x, h, w: int, app: ^App) {
	if app.sel >= len(app.profiles) do return
	p := &app.profiles[app.sel]
	dash.panel(c, y, x, h, w, "Selected")
	room := w - 4
	r := y + 1
	line :: proc(c: ^dash.Canvas, r: ^int, last, x, room: int, text: string, style: dash.Style) {
		if r^ >= last do return
		dash.put(c, r^, x, text, style, room)
		r^ += 1
	}
	last := y + h - 1
	if p.err != "" {
		line(c, &r, last, x + 2, room, p.err, .Bad)
		line(c, &r, last, x + 2, room, basename(p.path), .Muted)
		return
	}
	a := &p.args
	mtp := a.mtp_draft if app.mtp_override < 0 else app.mtp_override
	line(c, &r, last, x + 2, room, model_label(a.model_path), .Text)
	line(c, &r, last, x + 2, room, fmt.tprintf("%s ctx · %s MiB MoE", short_ctx(a.ctx_size), commas(a.moe_cache_mib)), .Muted)
	mtp_note := "" if app.mtp_override < 0 else " (M)"
	line(c, &r, last, x + 2, room, fmt.tprintf("MTP %d%s · KV %s · %d thr", mtp, mtp_note, "F16" if a.kv_f16 else "Q4_0", a.threads), .Muted)
	line(c, &r, last, x + 2, room, fmt.tprintf("%s:%d", a.host, a.port), .Muted)
	if p.notes != "" {
		// word-wrap the notes into the remaining rows
		words := strings.fields(p.notes, context.temp_allocator)
		cur := strings.builder_make(context.temp_allocator)
		for word in words {
			if strings.builder_len(cur) > 0 && strings.builder_len(cur) + 1 + len(word) > room {
				line(c, &r, last, x + 2, room, strings.clone(strings.to_string(cur), context.temp_allocator), .Muted)
				strings.builder_reset(&cur)
			}
			if strings.builder_len(cur) > 0 do strings.write_byte(&cur, ' ')
			strings.write_string(&cur, word)
		}
		if strings.builder_len(cur) > 0 do line(c, &r, last, x + 2, room, strings.to_string(cur), .Muted)
	}
}

@(private = "file")
draw_inference :: proc(c: ^dash.Canvas, y, x, h, w: int, app: ^App) {
	dash.panel(c, y, x, h, w, "Inference")
	s := &app.snap
	left, room := x + 2, w - 4
	active := app.ev.running || app.ev.last_id != ""

	if !active {
		dash.put(c, y + 1, left, "No model loaded", .Title, room)
		dash.put(c, y + 3, left, "Select a profile and press Enter to load it.", .Muted, room)
		dash.put(c, y + 4, left, fmt.tprintf("Profiles: %s/*.json", app.dir), .Muted, room)
		if app.list_err != "" do dash.put(c, y + 6, left, app.list_err, .Bad, room)
		return
	}

	phase := s.phase
	label := "Stopping" if app.ev.stopping else PHASE_TEXT[phase]
	name := telemetry.text(&s.profile)
	dash.put(c, y + 1, left, name, .Title, room - len(label) - 2)
	dash.put_right(c, y + 1, x + w - 2, label, .Warn if app.ev.stopping else phase_style(phase))

	loaded := s.ctx_max > 0
	if loaded {
		dash.put(c, y + 2, left, fmt.tprintf("%s · %s ctx · KV %s · %s:%d · %s",
			telemetry.text(&s.alias), short_ctx(s.ctx_max), telemetry.text(&s.kv),
			telemetry.text(&s.host), s.port, telemetry.text(&s.arch)), .Muted, room)
	}

	busy := phase == .Prefill || phase == .Decode
	last := telemetry.history_at(s, 0)

	// MTP line: this request (live) or the last one
	switch {
	case phase == .Loading:
		dash.put(c, y + 3, left, fmt.tprintf("Loading for %s", duration_str(time.since(s.load_started))), .Warn, room)
	case loaded && s.mtp_k == 0:
		dash.put(c, y + 3, left, "MTP off", .Muted, room)
	case loaded:
		mtp := telemetry.Mtp_Counters{}
		if busy {
			mtp = {s.mtp.steps - s.req.mtp0.steps, s.mtp.drafted - s.req.mtp0.drafted, s.mtp.accepted - s.req.mtp0.accepted}
		} else if last != nil {
			mtp = last.mtp
		}
		line := fmt.tprintf("MTP K=%d", s.mtp_k)
		if mtp.drafted > 0 && mtp.steps > 0 {
			line = fmt.tprintf("%s  ·  %.0f%% drafts accepted  ·  %.2f tok/step", line,
				100.0 * f64(mtp.accepted) / f64(mtp.drafted), f64(mtp.accepted + mtp.steps) / f64(mtp.steps))
		}
		dash.put(c, y + 3, left, line, .Muted, room)
	}

	// Throughput
	out_tps, in_tps: f64
	source := ""
	switch {
	case phase == .Decode:
		samples: [telemetry.TRACE_LEN]f32
		if n := telemetry.trace_samples(s, samples[:]); n > 0 {
			out_tps = f64(samples[n - 1])
		} else if el := time.duration_seconds(time.since(s.req.decode_start)); el > 0 {
			out_tps = f64(s.req.gen) / el
		}
		if dt := time.duration_seconds(time.diff(s.req.prefill_start, s.req.decode_start)); dt > 0 && s.req.prefill_total > 0 {
			in_tps = f64(s.req.prefill_total) / dt
		}
		source = "live"
	case phase == .Prefill:
		if el := time.duration_seconds(time.since(s.req.prefill_start)); el > 0 {
			in_tps = f64(s.req.prefill_done) / el
		}
		source = "live"
	case last != nil:
		out_tps, in_tps = last.decode_tps, last.prefill_tps
		source = "last request"
	}
	if !loaded {
		// nothing to measure yet
	} else if w >= 52 {
		dash.put(c, y + 4, left, fmt.tprintf("OUTPUT  %s tok/s", rate_str(out_tps)), .Accent, 24)
		dash.put(c, y + 4, left + 25, fmt.tprintf("INPUT  %s tok/s", rate_str(in_tps)), .Accent, room - 25)
	} else {
		dash.put(c, y + 4, left, fmt.tprintf("OUT %s  /  IN %s tok/s", rate_str(out_tps), rate_str(in_tps)), .Accent, room)
	}

	// Progress
	cache := telemetry.text(&s.req.cache_level)
	switch {
	case phase == .Prefill:
		total := max(s.req.prefill_total, 1)
		line := fmt.tprintf("Prefill %s / %s (%.0f%%)", commas(s.req.prefill_done), commas(s.req.prefill_total),
			100.0 * f64(s.req.prefill_done) / f64(total))
		if in_tps > 0 && s.req.prefill_total > s.req.prefill_done {
			line = fmt.tprintf("%s  ·  ETA %s", line, duration_str(time.Duration(f64(s.req.prefill_total - s.req.prefill_done) / in_tps * f64(time.Second))))
		}
		line = fmt.tprintf("%s  ·  cache %s (%s cached)", line, cache, commas(s.req.cached))
		dash.put(c, y + 5, left, line, .Text, room)
	case phase == .Decode:
		dash.put(c, y + 5, left, fmt.tprintf("%s / %s generated  ·  %s  ·  cache %s (%s cached)",
			commas(s.req.gen), commas(s.req.max_gen), duration_str(time.since(s.req.decode_start)),
			cache, commas(s.req.cached)), .Text, room)
	case last != nil:
		finish := telemetry.text(&last.finish)
		finish = finish_label(last)
		dash.put(c, y + 5, left, fmt.tprintf("%s generated  ·  %s  ·  %s  ·  cache %s", commas(last.gen), source,
			finish, telemetry.text(&last.cache_level)), .Muted, room)
	case phase == .Idle:
		dash.put(c, y + 5, left, fmt.tprintf("Ready in %.1f s  ·  no requests yet", s.load_ms / 1000.0), .Muted, room)
	}

	// Context (only while the model is resident)
	if loaded && app.ev.running {
		ctx_line := fmt.tprintf("CONTEXT  %s / %s  (%.1f%%)", commas(s.ctx_pos), commas(s.ctx_max), 100.0 * f64(s.ctx_pos) / f64(s.ctx_max))
		dash.put(c, y + 6, left, ctx_line, .Title, room)
		dash.meter(c, y + 7, left, room, f64(s.ctx_pos), f64(s.ctx_max))
	}

	if h > 9 {
		switch {
		case phase == .Failed:
			dash.put(c, y + 8, left, telemetry.text(&s.error), .Bad, room)
		case loaded && app.ev.running:
			dash.put(c, y + 8, left, fmt.tprintf("API  http://%s:%d/v1   model \"%s\"", telemetry.text(&s.host), s.port, telemetry.text(&s.alias)), .Muted, room)
		}
	}
}

@(private = "file")
draw_engine :: proc(c: ^dash.Canvas, y, x, h, w: int, app: ^App) {
	dash.panel(c, y, x, h, w, "Engine")
	s := &app.snap
	left, room := x + 2, w - 4
	if s.ctx_max == 0 || !app.ev.running {
		dash.put(c, y + 1, left, "Live engine stats appear once a model is loaded.", .Muted, room)
		return
	}
	v := s.vram
	total := v.weights + v.state + v.ckpt + v.moe_cache + v.mtp_cache
	dash.put(c, y + 1, left, fmt.tprintf("VRAM  %.2f GiB  =  weights %.2f + state %.2f + ckpt %.2f + MoE %.2f + MTP %.2f",
		gib(total), gib(v.weights), gib(v.state), gib(v.ckpt), gib(v.moe_cache), gib(v.mtp_cache)), .Text, room)

	moe := fmt.tprintf("MoE   %s slots", commas(s.moe_slots))
	if hit, ok := app.moe_hit.?; ok {
		moe = fmt.tprintf("%s  ·  hit %.1f%%", moe, 100 * hit)
		if fetch, fok := app.moe_fetch.?; fok do moe = fmt.tprintf("%s  ·  fetch %.1f%%", moe, 100 * fetch)
		if app.moe_live {
			moe = fmt.tprintf("%s  ·  CPU miss %s/s  ·  promo %s/s", moe, commas(int(app.miss_rate)), commas(int(app.promo_rate)))
		} else {
			moe = fmt.tprintf("%s  (since load)", moe)
		}
	}
	dash.put(c, y + 2, left, moe, .Text, room)

	if h > 4 {
		if s.mtp_k > 0 && s.mtp.drafted > 0 {
			dash.put(c, y + 3, left, fmt.tprintf("MTP   %.1f%% of %s drafts accepted  ·  %.2f tok/step  ·  %s steps since load",
				100.0 * f64(s.mtp.accepted) / f64(s.mtp.drafted), commas(int(s.mtp.drafted)),
				f64(s.mtp.accepted + s.mtp.steps) / f64(max(s.mtp.steps, 1)), commas(int(s.mtp.steps))), .Text, room)
		} else {
			dash.put(c, y + 3, left, fmt.tprintf("MTP   %s", "off" if s.mtp_k == 0 else "no drafts yet"), .Muted, room)
		}
	}
	if h > 5 {
		cpu := "—"
		if p, ok := app.cpu_pct.?; ok do cpu = fmt.tprintf("%.0f%%", p)
		dash.put(c, y + 4, left, fmt.tprintf("Proc  CPU %s  ·  RSS %.2f GiB + %.1f GiB mmap  ·  up %s  ·  %s requests",
			cpu, f64(app.rss_anon_kib) / (1024 * 1024), f64(app.rss_file_kib) / (1024 * 1024),
			duration_str(time.since(s.load_started)), commas(int(s.requests_total))), .Text, room)
	}
}

@(private = "file")
sensor_rows :: proc(hw: ^dash.Hardware, width: int) -> (gpu_line, cpu_line: string) {
	gpu_temp, hotspot, gpu_power := "", "", "Power: —"
	if t, ok := hw.gpu_temp.?; ok do gpu_temp = fmt.tprintf("%.0f°C edge", t)
	if t, ok := hw.gpu_hotspot.?; ok do hotspot = fmt.tprintf("%.0f°C hotspot", t)
	if p, ok := hw.gpu_watts.?; ok do gpu_power = fmt.tprintf("%.1f W", p)
	first := gpu_temp if gpu_temp != "" else (hotspot if hotspot != "" else "Temp: —")
	gpu_line = fmt.tprintf("GPU  %s  ·  %s", first, gpu_power)
	if gpu_temp != "" && hotspot != "" && len(gpu_line) + len(hotspot) + 3 <= width {
		gpu_line = fmt.tprintf("%s · %s", gpu_line, hotspot)
	}
	cpu_temp := "Temp: —"
	if t, ok := hw.cpu_temp.?; ok do cpu_temp = fmt.tprintf("%.0f°C %s", t, hw.cpu_temp_label)
	cpu_power := fmt.tprintf("Power: %s", hw.cpu_power_state if hw.cpu_power_state != "" else "—")
	if p, ok := hw.cpu_watts.?; ok do cpu_power = fmt.tprintf("%.1f W pkg", p)
	cpu_line = fmt.tprintf("CPU  %s  ·  %s", cpu_temp, cpu_power)
	return
}

@(private = "file")
draw_hardware :: proc(c: ^dash.Canvas, y, x, h, w: int, app: ^App) {
	dash.panel(c, y, x, h, w, "Hardware")
	hw := &app.hw
	left, room := x + 2, w - 4
	rows := [2]struct {
		label:       string,
		used, total: f64,
		ok:          bool,
	}{{"VRAM", hw.vram_used, hw.vram_total, hw.gpu}, {"RAM ", 0, 0, false}}
	if t, ok := hw.ram_total.?; ok {
		if u, uok := hw.ram_used.?; uok do rows[1] = {"RAM ", u, t, true}
	}
	for row, i in rows {
		values := fmt.tprintf("%.1f / %.1f GiB", row.used / 1024, row.total / 1024) if row.ok else "not reported"
		dash.put(c, y + 1 + i, left, fmt.tprintf("%s  %s", row.label, values), .Title, 28)
		dash.meter(c, y + 1 + i, left + 29, room - 29, row.used, row.total)
	}
	detail := "AMD GPU" if hw.gpu else "No AMD GPU counters"
	if busy, ok := hw.gpu_busy.?; ok do detail = fmt.tprintf("%s  ·  %d%% busy", detail, busy)
	if gtt, ok := hw.gtt.?; ok do detail = fmt.tprintf("%s  ·  %.2f GiB GTT", detail, gtt / 1024)
	dash.put(c, y + 3, left, detail, .Muted, room)
	if h > 5 {
		g, cl := sensor_rows(hw, room)
		dash.put(c, y + 4, left, g, .Title, room)
		if h > 6 do dash.put(c, y + 5, left, cl, .Title, room)
	}
}

@(private = "file")
draw_trace :: proc(c: ^dash.Canvas, y, x, w: int, app: ^App) {
	dash.panel(c, y, x, 3, w, "Decode trace / 0.5 s windows")
	samples: [telemetry.TRACE_LEN]f32
	n := telemetry.trace_samples(&app.snap, samples[:])
	width := max(1, w - 19)
	if n == 0 {
		dash.put(c, y + 1, x + 2, "Waiting for decode samples", .Muted, w - 4)
		return
	}
	s := samples[max(n - width, 0):n]
	top: f32 = 0
	for v in s do top = max(top, v)
	BLOCKS := [8]rune{'▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'}
	b := strings.builder_make(context.temp_allocator)
	for v in s {
		i := min(7, int(8 * v / top)) if top > 0 else 0
		strings.write_rune(&b, BLOCKS[i])
	}
	dash.put(c, y + 1, x + 2, strings.to_string(b), .Accent, w - 4)
	dash.put(c, y + 1, x + w - 15, fmt.tprintf("peak %.1f", top), .Muted, 13)
}

@(private = "file")
draw_history :: proc(c: ^dash.Canvas, y, x, h, w: int, app: ^App) {
	dash.panel(c, y, x, h, w, "Recent requests")
	dash.put(c, y + 1, x + 2, fmt.tprintf("%5s %-5s %8s %7s %9s %8s %7s %5s  %s",
		"#", "CACHE", "PROMPT", "NEW", "IN t/s", "OUT t/s", "GEN", "MTP", "FINISH"), .Muted, w - 4)
	s := &app.snap
	if s.history_n == 0 {
		dash.put(c, y + 2, x + 2, "No completed requests since the model loaded.", .Muted, w - 4)
		return
	}
	for i in 0 ..< min(s.history_n, h - 3) {
		e := telemetry.history_at(s, i)
		acc := fmt.tprintf("%.0f%%", 100.0 * f64(e.mtp.accepted) / f64(e.mtp.drafted)) if e.mtp.drafted > 0 else "—"
		finish := finish_label(e)
		dash.put(c, y + 2 + i, x + 2, fmt.tprintf("%5d %-5s %8s %7s %9s %8s %7s %5s  %s",
			e.id, telemetry.text(&e.cache_level), commas(e.prompt_tokens), commas(e.prompt_tokens - e.cached),
			rate_str(e.prefill_tps), rate_str(e.decode_tps), commas(e.gen), acc, finish), .Text, w - 4)
	}
}

@(private = "file")
draw_log :: proc(c: ^dash.Canvas, y, x, h, w: int, app: ^App) {
	title := "Engine log" if app.log_scroll == 0 else fmt.tprintf("Engine log  /  scrolled up %d", app.log_scroll)
	dash.panel(c, y, x, h, w, title)
	path := fmt.tprintf(" %s ", app.log_path)
	if len(path) < w - 30 do dash.put_right(c, y, x + w - 2, path, .Muted)
	lines := log_tail(&app.log, h - 2, app.log_scroll)
	if len(lines) == 0 {
		dash.put(c, y + 1, x + 2, "No engine output yet.", .Muted, w - 4)
	}
	for line, i in lines {
		style := dash.Style.Muted
		switch {
		case strings.contains(line, "ERROR") || strings.contains(line, "[FAIL]"): style = .Bad
		case strings.has_prefix(line, "[dashboard]"):                             style = .Accent
		case strings.has_prefix(line, "[server]"):                                style = .Text
		}
		dash.put(c, y + 1 + i, x + 2, line, style, w - 4)
	}
}

@(private = "file")
draw_profile_detail :: proc(c: ^dash.Canvas, y, x, h, w: int, app: ^App) {
	if app.sel >= len(app.profiles) do return
	p := &app.profiles[app.sel]
	dash.panel(c, y, x, h, w, fmt.tprintf("Profile  /  %s", p.id))
	room := w - 4
	r := y + 1
	emit :: proc(c: ^dash.Canvas, r: ^int, last, x, room: int, text: string, style: dash.Style) {
		// hard-wrap long lines (paths, command line)
		rest := text
		for r^ < last {
			n := min(len(rest), room)
			dash.put(c, r^, x, rest[:n], style, room)
			r^ += 1
			rest = rest[n:]
			if len(rest) == 0 do break
		}
	}
	last := y + h - 1
	emit(c, &r, last, x + 2, room, p.name, .Title)
	emit(c, &r, last, x + 2, room, p.path, .Muted)
	if p.err != "" {
		r += 1
		emit(c, &r, last, x + 2, room, p.err, .Bad)
		return
	}
	if p.notes != "" do emit(c, &r, last, x + 2, room, p.notes, .Text)
	r += 1
	emit(c, &r, last, x + 2, room, "Equivalent command:", .Accent)
	emit(c, &r, last, x + 2, room, profile_command(p, context.temp_allocator), .Text)
	if app.mtp_override >= 0 {
		r += 1
		emit(c, &r, last, x + 2, room, fmt.tprintf("Next launch overrides MTP to %d (press M to change).", app.mtp_override), .Warn)
	}
}

@(private = "file")
draw :: proc(c: ^dash.Canvas, width, height: int, app: ^App) {
	dash.canvas_begin(c, width, height)
	dash.put(c, 0, 2, "◆  CHUD DASHBOARD", .Accent)
	if width >= 50 do dash.put(c, 0, 23, "PROFILES  /  VULKAN", .Muted)
	if width >= 56 do dash.put_right(c, 0, width - 2, app.clock, .Muted)
	dash.fill(c, 1, 0, width, '━', .Muted)

	switch {
	case height < 22 || width < 50:
		dash.put(c, 3, 2, "Resize to at least 50 × 22.  Q quits.", .Warn)
	case app.overlay == .History:
		draw_history(c, 3, 2, height - 6, width - 4, app)
	case app.overlay == .Log:
		draw_log(c, 3, 2, height - 6, width - 4, app)
	case app.overlay == .Profile:
		draw_profile_detail(c, 3, 2, height - 6, width - 4, app)
	case width >= 90:
		rail := 32
		list_h := min(len(app.profiles) * 2 + 2, height - 14)
		list_h = max(list_h, 4)
		draw_profiles(c, 3, 2, list_h, rail, app, false)
		card_y := 3 + list_h
		if height - 3 - card_y >= 5 do draw_profile_card(c, card_y, 2, height - 3 - card_y, rail, app)
		x := rail + 4
		w := width - x - 2
		draw_inference(c, 3, x, 10, w, app)
		draw_engine(c, 13, x, 6, w, app)
		row := 19
		if height >= 28 {
			draw_hardware(c, row, x, 7, w, app)
			row += 7
		} else if height >= 23 {
			g, cl := sensor_rows(&app.hw, w - 4)
			dash.put(c, row, x + 2, g, .Title, w - 4)
			dash.put(c, row + 1, x + 2, cl, .Title, w - 4)
			row += 2
		}
		if height - 3 - row >= 3 {
			draw_trace(c, row, x, w, app)
			row += 3
		}
		if height - 3 - row >= 4 do draw_history(c, row, x, height - 3 - row, w, app)
	case:
		n := min(len(app.profiles), 6)
		draw_profiles(c, 3, 2, max(n, 1) + 2, width - 4, app, true)
		row := 3 + max(n, 1) + 2
		draw_inference(c, row, 2, 10, width - 4, app)
		row += 10
		if height - 3 - row >= 6 {
			draw_engine(c, row, 2, 6, width - 4, app)
			row += 6
		}
		if height - 3 - row >= 7 {
			draw_hardware(c, row, 2, 7, width - 4, app)
			row += 7
		}
		if height - 3 - row >= 4 do draw_history(c, row, 2, height - 3 - row, width - 4, app)
	}

	if app.notice_n > 0 && app.confirm == .None && time.tick_since(app.notice_t) > NOTICE_TTL {
		app.notice_n = 0
	}
	if app.notice_n > 0 {
		dash.put(c, height - 2, 2, string(app.notice[:app.notice_n]), app.notice_style, width - 4)
	}
	hints: string
	switch {
	case app.overlay == .Log:
		hints = "↑↓ PgUp PgDn Scroll    End Follow    Esc Back    Q Quit"
	case app.overlay != .None:
		hints = "Esc Back    Q Quit"
	case width >= 100:
		hints = "↑↓ Select   Enter Launch / switch   S Stop   X Kill   M MTP   P Profile   H History   L Log   R Reload   Q Quit"
	case width >= 72:
		hints = "↑↓ Select  ⏎ Launch  S Stop  X Kill  M MTP  P Profile  H Hist  L Log  R Reload  Q Quit"
	case:
		hints = "↑↓ · ⏎ Launch · S Stop · X Kill · M · P · H · L · R · Q"
	}
	dash.put(c, height - 1, 2, hints, .Muted, width - 4)
}

// --- Input ------------------------------------------------------------------------------------

@(private = "file")
launch_selected :: proc(app: ^App) {
	if app.sel >= len(app.profiles) do return
	p := &app.profiles[app.sel]
	if p.err != "" {
		notify(app, .Bad, "Cannot launch %s: %s", p.id, p.err)
		return
	}
	if app.ev.pending {
		notify(app, .Warn, "A launch is already queued.")
		return
	}
	if !app.ev.running {
		if !port_available(p.args.host, p.args.port) {
			notify(app, .Bad, "Port %d is already in use (another chud or llama-server?). Nothing was loaded; press X to kill it.", p.args.port)
			return
		}
		if app.hw.gpu && app.hw.vram_used > VRAM_BUSY_MIB {
			app.confirm = .Launch_Anyway
			app.confirm_idx = app.sel
			notify(app, .Bad, "%.1f GiB of VRAM is already in use (another model?). Loading now may spill to GTT and run very slowly. Launch anyway?  [y/N]",
				app.hw.vram_used / 1024)
			return
		}
		engine_launch(&app.engine, p, app.mtp_override)
		notify(app, .Accent, "Loading %s. Press L to follow the engine log.", p.name)
		return
	}
	if app.ev.running_id == p.id {
		notify(app, .Muted, "%s is already running.", p.name)
		return
	}
	if app.snap.phase == .Loading {
		notify(app, .Warn, "Wait for the current model to finish loading, or stop it first.")
		return
	}
	running := profile_index(app, app.ev.running_id)
	running_name := app.profiles[running].name if running >= 0 else app.ev.running_id
	app.confirm = .Switch
	app.confirm_idx = app.sel
	if is_busy(app) {
		notify(app, .Warn, "%s is serving a request. Switch to %s once it finishes?  [y/N]", running_name, p.name)
	} else {
		notify(app, .Warn, "Unload %s and launch %s? Its prompt cache is lost.  [y/N]", running_name, p.name)
	}
}

// X: kill the in-process model now (aborting the request in flight), or, when nothing is loaded
// here, the process that holds the selected profile's port.
@(private = "file")
kill_key :: proc(app: ^App) {
	if app.ev.running {
		app.confirm = .Kill
		switch {
		case app.snap.phase == .Loading:
			notify(app, .Warn, "Kill the model as soon as loading finishes (loading cannot be interrupted)?  [y/N]")
		case is_busy(app):
			notify(app, .Bad, "Kill now? The request in flight is aborted and the model unloads.  [y/N]")
		case:
			notify(app, .Warn, "Kill the server and unload the model now?  [y/N]")
		}
		return
	}
	if app.sel >= len(app.profiles) do return
	p := &app.profiles[app.sel]
	if p.err != "" {
		notify(app, .Muted, "Nothing to kill.")
		return
	}
	owner, found := dash.find_port_owner(p.args.port)
	switch {
	case found && owner.pid == int(linux.getpid()):
		notify(app, .Muted, "Port %d is held by this dashboard.", p.args.port)
	case found:
		app.confirm = .Kill_External
		app.confirm_pid = owner.pid
		notify(app, .Bad, "Kill pid %d (%s) on port %d? SIGTERM, then SIGKILL after 10 s.  [y/N]  %s",
			owner.pid, basename(owner.exe), p.args.port, owner.cmdline)
	case dash.port_listening(p.args.port):
		notify(app, .Bad, "Port %d is held by a process this user cannot signal.", p.args.port)
	case:
		notify(app, .Muted, "Nothing is running on port %d.", p.args.port)
	}
}

@(private = "file")
handle_key :: proc(app: ^App, k: dash.Key_Event) -> (quit: bool) {
	is_char :: proc(k: dash.Key_Event, chars: string) -> bool {
		if k.key != .Char do return false
		for ch in chars do if k.ch == ch do return true
		return false
	}

	if app.confirm != .None {
		kind := app.confirm
		app.confirm = .None
		if !is_char(k, "yY") {
			notify(app, .Muted, "Cancelled. Nothing changed.")
			return false
		}
		switch kind {
		case .None:
		case .Quit:
			return true
		case .Stop:
			server.request_stop()
			notify(app, .Warn, "Stopping. The model unloads %s.", "after the current request" if is_busy(app) else "now")
		case .Kill:
			server.request_kill()
			if app.snap.phase == .Loading {
				notify(app, .Warn, "Killing. Loading cannot be interrupted; the model unloads as soon as it finishes.")
			} else {
				notify(app, .Warn, "Killed. The request in flight (if any) was aborted; the model is unloading.")
			}
		case .Kill_External:
			fmt.printf("[dashboard] %s | killing external pid %d (SIGTERM, SIGKILL after 10 s)\n", timestamp(), app.confirm_pid)
			thread.create_and_start_with_poly_data(app.confirm_pid, proc(pid: int) {
				outcome := dash.terminate_process(pid)
				fmt.printf("[dashboard] %s | %s\n", timestamp(), outcome)
			}, self_cleanup = true)
			notify(app, .Warn, "Sent SIGTERM to pid %d (SIGKILL follows after 10 s if it does not exit). Press L for the log.", app.confirm_pid)
		case .Launch_Anyway:
			if app.confirm_idx < len(app.profiles) && !app.ev.running {
				engine_launch(&app.engine, &app.profiles[app.confirm_idx], app.mtp_override)
				notify(app, .Warn, "Loading %s despite the VRAM already in use.", app.profiles[app.confirm_idx].name)
			}
		case .Switch:
			if app.confirm_idx < len(app.profiles) {
				server.request_stop()
				engine_launch(&app.engine, &app.profiles[app.confirm_idx], app.mtp_override)
				notify(app, .Accent, "Switching to %s.", app.profiles[app.confirm_idx].name)
			}
		}
		return false
	}

	if k.key == .Ctrl_C || is_char(k, "qQ") {
		if !app.ev.running do return true
		app.confirm = .Quit
		if is_busy(app) {
			notify(app, .Warn, "Quit and unload the model? The request in flight is dropped.  [y/N]")
		} else {
			notify(app, .Warn, "Quit and unload the model?  [y/N]")
		}
		return false
	}

	if app.overlay != .None {
		switch {
		case k.key == .Esc || is_char(k, "hlpHLP"):
			app.overlay = .None
		case app.overlay == .Log:
			#partial switch k.key {
			case .Up:        app.log_scroll += 1
			case .Down:      app.log_scroll = max(app.log_scroll - 1, 0)
			case .Page_Up:   app.log_scroll += 20
			case .Page_Down: app.log_scroll = max(app.log_scroll - 20, 0)
			case .End:       app.log_scroll = 0
			case .Home:      app.log_scroll = LOG_CAP
			}
			app.log_scroll = clamp(app.log_scroll, 0, max(app.log.n - 1, 0))
		}
		return false
	}

	switch {
	case k.key == .Up || is_char(k, "k"):
		if len(app.profiles) > 0 do app.sel = (app.sel - 1 + len(app.profiles)) % len(app.profiles)
		app.notice_n = 0
	case k.key == .Down || is_char(k, "j"):
		if len(app.profiles) > 0 do app.sel = (app.sel + 1) % len(app.profiles)
		app.notice_n = 0
	case k.key == .Enter:
		launch_selected(app)
	case is_char(k, "xX"):
		kill_key(app)
	case is_char(k, "sS"):
		switch {
		case !app.ev.running && app.sel < len(app.profiles) && app.port_busy[app.profiles[app.sel].args.port]:
			notify(app, .Warn, "No model is loaded here; port %d is held by another process. Press X to kill it.", app.profiles[app.sel].args.port)
		case !app.ev.running:
			notify(app, .Muted, "No model is loaded.")
		case app.ev.stopping:
			notify(app, .Warn, "Already stopping.")
		case:
			app.confirm = .Stop
			switch {
			case app.snap.phase == .Loading:
				notify(app, .Warn, "Stop once loading finishes and unload?  [y/N]")
			case is_busy(app):
				notify(app, .Warn, "Stop after the current request finishes and unload?  [y/N]")
			case:
				notify(app, .Warn, "Stop the server and unload the model? Its prompt cache is lost.  [y/N]")
			}
		}
	case is_char(k, "mM"):
		app.mtp_override += 1
		if app.mtp_override > model.MTP_MAX_DRAFT do app.mtp_override = -1
		if app.mtp_override < 0 {
			notify(app, .Muted, "Next launch uses each profile's own MTP setting.")
		} else {
			notify(app, .Muted, "Next launch: MTP draft %d%s. A running model is unchanged.", app.mtp_override, " (off)" if app.mtp_override == 0 else "")
		}
	case is_char(k, "hH"):
		app.overlay = .History
	case is_char(k, "lL"):
		app.overlay = .Log
		app.log_scroll = 0
	case is_char(k, "pP"):
		app.overlay = .Profile
	case is_char(k, "rR"):
		reload_profiles(app)
		notify(app, .Muted, "Reloaded %d profile(s) from %s.", len(app.profiles), app.dir)
	}
	return false
}

// VRAM in use by others above which a launch asks first (a desktop compositor uses ~100-300 MiB).
VRAM_BUSY_MIB :: 1024.0

// --- Entry point ------------------------------------------------------------------------------

@(private = "file")
g_term: dash.Term

// Restore the terminal before any assertion/panic message, then report it on the real tty too.
@(private = "file")
dashboard_assert :: proc(prefix, message: string, loc: runtime.Source_Code_Location) -> ! {
	dash.term_close(&g_term)
	tty_msg := fmt.tprintf("%s: %s at %v\n", prefix, message, loc)
	if fd, err := linux.open("/dev/tty", {.WRONLY}); err == .NONE {
		_, _ = linux.write(fd, transmute([]u8)tty_msg)
	}
	runtime.default_assertion_failure_proc(prefix, message, loc)
}

run_dashboard :: proc(profiles_dir: string) -> bool {
	context.assertion_failure_proc = dashboard_assert

	app := new(App)
	app.dir = profiles_dir
	app.mtp_override = -1
	reload_profiles(app)

	dir := state_dir()
	_ = os.make_directory_all(dir)

	// One dashboard at a time: two would load two models onto one GPU and share one log file.
	lock_path := strings.clone_to_cstring(strings.concatenate({dir, "/dashboard.lock"}, context.temp_allocator), context.temp_allocator)
	lock_fd, lerr := linux.open(lock_path, {.RDWR, .CREAT, .CLOEXEC}, {.IRUSR, .IWUSR})
	if lerr != .NONE || linux.flock(lock_fd, {.EX, .NB}) != .NONE {
		fmt.eprintf("[dashboard] another chud dashboard is already running (lock: %s/dashboard.lock)\n", dir)
		return false
	}
	// lock_fd stays open (and locked) until the process exits
	app.log_path = strings.concatenate({dir, "/dashboard.log"})

	term, t_ok := dash.term_open()
	if !t_ok {
		fmt.eprintln("[dashboard] needs an interactive terminal (/dev/tty)")
		return false
	}
	g_term = term

	if !log_capture_start(&app.log, app.log_path) {
		dash.term_close(&g_term)
		fmt.eprintln("[dashboard] could not redirect engine output")
		return false
	}
	fmt.printf("[dashboard] %s | %d profile(s) in %s\n", timestamp(), len(app.profiles), app.dir)

	engine_ctx := context
	thread.create_and_start_with_poly_data(&app.engine, engine_proc, init_context = engine_ctx)

	canvas: dash.Canvas
	for {
		free_all(context.temp_allocator)
		telemetry.snapshot(&app.snap)
		app.ev = engine_view(&app.engine)
		app.clock = timestamp()
		sample(app)

		w, h := dash.term_size(&g_term)
		draw(&canvas, w, h, app)
		dash.canvas_flush(&canvas, &g_term)

		k := dash.term_read_key(&g_term, 200)
		if k.key == .None do continue
		if handle_key(app, k) do break
	}
	// The engine thread may be inside a request or a model load; exiting the process releases the
	// GPU and the port. Restore the terminal first (deferred above), then exit without joining.
	dash.term_close(&g_term)
	os.exit(0)
}
