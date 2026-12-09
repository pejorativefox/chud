package chud_telemetry

// Process-wide, mutex-guarded snapshot of what the engine is doing, for the in-process dashboard.
// The model and server publish at natural boundaries (prefill chunk, decode step, request start/end);
// readers copy the whole struct with `snapshot`. No dependencies on other chud packages, so both
// `model` and `server` can import it. Publishing is cheap (one uncontended lock per step) and is
// always on, also in headless CLI / --serve mode where nothing reads it.

import "core:os"
import "core:strconv"
import "core:strings"
import "core:sync"
import "core:time"

Phase :: enum u8 {
	Offline,
	Loading,
	Idle,
	Prefill,
	Decode,
	Failed,
}

HISTORY_LEN  :: 32
TRACE_LEN    :: 160
TRACE_PERIOD :: 500 * time.Millisecond

// Fixed-capacity string, so snapshots can be copied across threads without owning heap memory.
Text :: struct {
	buf: [96]u8,
	n:   u8,
}

text_set :: proc(t: ^Text, s: string) {
	n := min(len(s), len(t.buf))
	copy(t.buf[:n], s[:n])
	t.n = u8(n)
}

text :: proc(t: ^Text) -> string {
	return string(t.buf[:t.n])
}

Moe_Counters :: struct {
	routed, gpu_hits, fetch_hits, cpu_misses, promotions, evictions, admit_rejects: u64,
}

Mtp_Counters :: struct {
	steps, drafted, accepted: u64,
}

Vram :: struct {
	weights, state, ckpt, moe_cache, mtp_cache: u64, // bytes
}

Request :: struct {
	id:            u64,
	active:        bool,
	started:       time.Time,
	cache_level:   Text, // "live" (L1), "prev" (L2), "sys" (L3), "cold"
	prompt_tokens: int,
	cached:        int,
	prefill_total: int,
	prefill_done:  int,
	prefill_base:  int, // prefill_done at the start of the current qwen4_prefill call
	prefill_start: time.Time,
	gen:           int,
	max_gen:       int,
	decode_start:  time.Time,
	effort:        Text,
	tools:         int,
	stream:        bool,
	mtp0:          Mtp_Counters,
	moe0:          Moe_Counters,
}

History_Entry :: struct {
	id:            u64,
	finished:      time.Time,
	cache_level:   Text,
	prompt_tokens: int,
	cached:        int,
	prefill_ms:    f64,
	prefill_tps:   f64,
	gen:           int,
	decode_ms:     f64,
	decode_tps:    f64,
	mtp:           Mtp_Counters, // this request only
	moe_hit:       f64,          // this request's GPU hit fraction (-1 = unknown)
	finish:        Text,
	effort:        Text,
	aborted:       bool,
}

Snapshot :: struct {
	phase:          Phase,
	phase_since:    time.Time,
	profile:        Text,
	error:          Text,
	load_started:   time.Time,
	load_ms:        f64,

	// Set once the model is loaded
	alias:          Text,
	arch:           Text,
	kv:             Text,
	host:           Text,
	port:           int,
	ctx_max:        int,
	mtp_k:          int,
	moe_slots:      int,
	mtp_slots:      int,
	vram:           Vram,

	// Live counters (cumulative since load)
	ctx_pos:        int,
	moe:            Moe_Counters,
	mtp:            Mtp_Counters,

	req:            Request,
	requests_total: u64,
	history:        [HISTORY_LEN]History_Entry, // ring
	history_n:      int,
	history_head:   int, // next write index
	trace:          [TRACE_LEN]f32, // ring of decode tok/s samples
	trace_n:        int,
	trace_head:     int,
	trace_t:        time.Time,
	trace_gen:      int,
}

@(private) mu: sync.Mutex
@(private) g: Snapshot

snapshot :: proc(out: ^Snapshot) {
	sync.guard(&mu)
	out^ = g
}

@(private)
set_phase_locked :: proc(p: Phase) {
	if g.phase != p {
		g.phase = p
		g.phase_since = time.now()
	}
}

// --- Lifecycle (dashboard engine / main) ------------------------------------------------------

begin_load :: proc(profile: string) {
	sync.guard(&mu)
	g = {}
	text_set(&g.profile, profile)
	g.load_started = time.now()
	set_phase_locked(.Loading)
}

Loaded_Info :: struct {
	alias, arch, kv, host: string,
	port, ctx_max, mtp_k:  int,
	moe_slots, mtp_slots:  int,
	vram:                  Vram,
}

set_loaded :: proc(info: Loaded_Info) {
	sync.guard(&mu)
	text_set(&g.alias, info.alias)
	text_set(&g.arch, info.arch)
	text_set(&g.kv, info.kv)
	text_set(&g.host, info.host)
	g.port = info.port
	g.ctx_max = info.ctx_max
	g.mtp_k = info.mtp_k
	g.moe_slots = info.moe_slots
	g.mtp_slots = info.mtp_slots
	g.vram = info.vram
	if g.load_started != {} {
		g.load_ms = time.duration_milliseconds(time.since(g.load_started))
	}
}

set_serving :: proc() {
	sync.guard(&mu)
	set_phase_locked(.Idle)
}

set_offline :: proc() {
	sync.guard(&mu)
	g.req.active = false
	set_phase_locked(.Offline)
}

set_failed :: proc(msg: string) {
	sync.guard(&mu)
	g.req.active = false
	text_set(&g.error, msg)
	set_phase_locked(.Failed)
}

// --- Requests (server) ------------------------------------------------------------------------

request_begin :: proc(prompt_tokens: int, effort: string, tools: int, stream: bool) {
	sync.guard(&mu)
	g.requests_total += 1
	g.req = Request {
		id            = g.requests_total,
		active        = true,
		started       = time.now(),
		prompt_tokens = prompt_tokens,
		prefill_total = prompt_tokens,
		tools         = tools,
		stream        = stream,
		mtp0          = g.mtp,
		moe0          = g.moe,
	}
	g.req.prefill_start = g.req.started
	text_set(&g.req.effort, effort)
	text_set(&g.req.cache_level, "cold")
	set_phase_locked(.Prefill)
}

request_cache :: proc(level: string, cached: int) {
	sync.guard(&mu)
	text_set(&g.req.cache_level, level)
	g.req.cached = cached
	g.req.prefill_total = max(g.req.prompt_tokens - cached, 0)
	g.ctx_pos = cached
}

// Normal end of a request. `finish` is the OpenAI finish_reason.
request_end :: proc(finish: string, aborted: bool, gen: int, prefill_ms, decode_ms: f64) {
	sync.guard(&mu)
	if !g.req.active do return
	r := &g.req
	e := History_Entry {
		id            = r.id,
		finished      = time.now(),
		cache_level   = r.cache_level,
		prompt_tokens = r.prompt_tokens,
		cached        = r.cached,
		prefill_ms    = prefill_ms,
		prefill_tps   = f64(r.prefill_total) / max(prefill_ms / 1000.0, 1e-6) if r.prefill_total > 0 else 0,
		gen           = gen,
		decode_ms     = decode_ms,
		decode_tps    = f64(max(gen - 1, 1)) / max(decode_ms / 1000.0, 1e-6) if gen > 0 else 0,
		mtp           = Mtp_Counters {
			steps    = g.mtp.steps - r.mtp0.steps,
			drafted  = g.mtp.drafted - r.mtp0.drafted,
			accepted = g.mtp.accepted - r.mtp0.accepted,
		},
		moe_hit       = -1,
		effort        = r.effort,
		aborted       = aborted,
	}
	if routed := g.moe.routed - r.moe0.routed; routed > 0 {
		e.moe_hit = f64(g.moe.gpu_hits - r.moe0.gpu_hits) / f64(routed)
	}
	text_set(&e.finish, finish)
	g.history[g.history_head] = e
	g.history_head = (g.history_head + 1) % HISTORY_LEN
	g.history_n = min(g.history_n + 1, HISTORY_LEN)
	r.active = false
	set_phase_locked(.Idle)
}

// Called (deferred) on every exit path of a request handler. After request_end it is a no-op;
// otherwise the request ended early (error or kill) and is recorded with `finish` = reason.
request_abandon :: proc(reason: string) {
	sync.guard(&mu)
	if !g.req.active do return
	r := &g.req
	e := History_Entry {
		id            = r.id,
		finished      = time.now(),
		cache_level   = r.cache_level,
		prompt_tokens = r.prompt_tokens,
		cached        = r.cached,
		gen           = r.gen,
		moe_hit       = -1,
		effort        = r.effort,
		aborted       = true,
	}
	text_set(&e.finish, reason)
	g.history[g.history_head] = e
	g.history_head = (g.history_head + 1) % HISTORY_LEN
	g.history_n = min(g.history_n + 1, HISTORY_LEN)
	r.active = false
	set_phase_locked(.Idle)
}

// --- Progress (model) -------------------------------------------------------------------------

prefill_begin :: proc() {
	sync.guard(&mu)
	g.req.prefill_base = g.req.prefill_done
	if g.req.active do set_phase_locked(.Prefill)
}

prefill_tick :: proc(done_in_call, ctx_pos: int, moe: Moe_Counters) {
	sync.guard(&mu)
	g.req.prefill_done = g.req.prefill_base + done_in_call
	g.ctx_pos = ctx_pos
	g.moe = moe
}

decode_begin :: proc(max_gen: int, moe: Moe_Counters, mtp: Mtp_Counters) {
	sync.guard(&mu)
	now := time.now()
	g.req.max_gen = max_gen
	g.req.gen = 0
	g.req.decode_start = now
	g.moe = moe
	g.mtp = mtp
	g.trace_t = now
	g.trace_gen = 0
	if g.req.active do set_phase_locked(.Decode)
}

decode_tick :: proc(gen, ctx_pos: int, moe: Moe_Counters, mtp: Mtp_Counters) {
	sync.guard(&mu)
	g.req.gen = gen
	g.ctx_pos = ctx_pos
	g.moe = moe
	g.mtp = mtp
	now := time.now()
	dt := time.diff(g.trace_t, now)
	if dt >= TRACE_PERIOD {
		rate := f64(gen - g.trace_gen) / time.duration_seconds(dt)
		g.trace[g.trace_head] = f32(rate)
		g.trace_head = (g.trace_head + 1) % TRACE_LEN
		g.trace_n = min(g.trace_n + 1, TRACE_LEN)
		g.trace_t = now
		g.trace_gen = gen
	}
}

// --- Snapshot helpers -------------------------------------------------------------------------

// i = 0 is the most recent entry.
history_at :: proc(s: ^Snapshot, i: int) -> ^History_Entry {
	if i < 0 || i >= s.history_n do return nil
	return &s.history[(s.history_head - 1 - i + HISTORY_LEN) % HISTORY_LEN]
}

// Oldest-to-newest decode rate samples, written into `out`; returns the count.
trace_samples :: proc(s: ^Snapshot, out: []f32) -> int {
	n := min(s.trace_n, len(out))
	for i in 0 ..< n {
		out[i] = s.trace[(s.trace_head - n + i + TRACE_LEN) % TRACE_LEN]
	}
	return n
}

// --- Process stats ----------------------------------------------------------------------------

// utime + stime of this process in seconds (from /proc/self/stat), 0 on failure.
proc_cpu_seconds :: proc() -> f64 {
	data, err := os.read_entire_file("/proc/self/stat", context.temp_allocator)
	if err != nil do return 0
	s := string(data)
	rp := strings.last_index_byte(s, ')')
	if rp < 0 do return 0
	// Fields after ")": state(3) ppid(4) ... utime(14) stime(15) -> indices 11, 12
	fields := strings.fields(s[rp + 1:], context.temp_allocator)
	if len(fields) < 13 do return 0
	ut, ok1 := strconv.parse_u64(fields[11])
	stt, ok2 := strconv.parse_u64(fields[12])
	if !ok1 || !ok2 do return 0
	CLK_TCK :: 100.0 // USER_HZ on Linux
	return f64(ut + stt) / CLK_TCK
}

// RssAnon / RssFile of this process in KiB (from /proc/self/status).
proc_rss_kib :: proc() -> (anon, file: int) {
	data, err := os.read_entire_file("/proc/self/status", context.temp_allocator)
	if err != nil do return
	it := string(data)
	for line in strings.split_lines_iterator(&it) {
		is_anon := strings.has_prefix(line, "RssAnon:")
		is_file := strings.has_prefix(line, "RssFile:")
		if !is_anon && !is_file do continue
		f := strings.fields(line, context.temp_allocator)
		if len(f) < 2 do continue
		v, _ := strconv.parse_int(f[1])
		if is_anon {
			anon = v
		} else {
			file = v
		}
	}
	return
}
