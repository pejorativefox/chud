package chud_server

// Persistent system-prompt prefix cache (Qwen4).
//
// The hybrid DeltaNet model can only resume from a position whose full recurrent state was saved, so the cache
// is a tree of checkpoints inside each client's leading system block. Each node stores the state at its
// position plus the attention KV segment between its parent and itself (see src/model/qwen4_prefix.odin), so
// prefixes shared by several system prompts (e.g. the same tools block) are stored once.
//
// Checkpoints go at the end of chud's header (reasoning effort + tools), at the end of every leading system
// message, and every `interval` tokens in between. A request restores the deepest checkpoint whose tokens match
// its prompt and prefills only the rest, so a system prompt that changed near its end (date, working directory)
// re-processes only from the last checkpoint before the change.
//
// Nodes live in RAM up to `ram_budget` (least recently used dropped first) and are written through to
// `dir` (one file per node, up to `disk_budget`), from which they are reloaded on demand and after a restart.
//
// Env: CHUD_PREFIX_CACHE=0 disables; CHUD_PREFIX_CACHE_DIR (default $XDG_CACHE_HOME or ~/.cache, + /chud/prefix,
// "" = RAM only); CHUD_PREFIX_CACHE_MIB (RAM, default 1536); CHUD_PREFIX_DISK_MIB (default 16384);
// CHUD_PREFIX_CKPT_INTERVAL (tokens, default 4096).

import "core:fmt"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:time"

import "../model"
import cvk "../vk"

PC_MAGIC   :: "CHUDPC01"
PC_VERSION :: u32(1)

Prefix_Node :: struct {
	hash:        u64, // prefix_hash(tokens[0:pos])
	pos:         int,
	parent:      ^Prefix_Node, // nil: the segment starts at position 0
	seg_tokens:  []u32,        // tokens[parent.pos : pos]
	children:    int,
	kv_size:     int,
	payload:     []u8, // kv segment ++ state blob; nil when only on disk
	on_disk:     bool,
	path:        string,
	last_used:   u64,
}

Prefix_Cache :: struct {
	enabled:     bool,
	dir:         string, // "" = RAM only
	ram_budget:  int,
	disk_budget: int,
	interval:    int,
	fingerprint: u64,
	state_size:  int,
	nodes:       [dynamic]^Prefix_Node,
	ram_bytes:   int,
	disk_bytes:  int,
	clock:       u64,
}

@(private = "file")
PC_Header :: struct #packed {
	magic:       [8]u8,
	version:     u32,
	_pad:        u32,
	fingerprint: u64,
	hash:        u64,
	parent_hash: u64,
	pos:         u64,
	parent_pos:  u64,
	n_tokens:    u64,
	kv_size:     u64,
	state_size:  u64,
}

FNV_OFFSET :: u64(0xcbf29ce484222325)
FNV_PRIME  :: u64(0x100000001b3)

@(private = "file")
hash_step :: #force_inline proc(h: u64, tok: u32) -> u64 {
	return (h ~ u64(tok)) * FNV_PRIME
}

// out[i] = hash of tokens[0:i], for i in 0 ..= len(tokens).
@(private = "file")
prefix_hashes :: proc(tokens: []u32, allocator := context.temp_allocator) -> []u64 {
	out := make([]u64, len(tokens) + 1, allocator)
	h := FNV_OFFSET
	out[0] = h
	for t, i in tokens {
		h = hash_step(h, t)
		out[i + 1] = h
	}
	return out
}

pc_fingerprint :: proc(parts: ..string) -> u64 {
	h := FNV_OFFSET
	for p in parts {
		for c in transmute([]u8)p do h = (h ~ u64(c)) * FNV_PRIME
		h = (h ~ 0xff) * FNV_PRIME
	}
	return h
}

@(private = "file")
env_int :: proc(key: string, def: int) -> int {
	if v, found := os.lookup_env(key, context.temp_allocator); found {
		if n, ok := strconv.parse_int(v); ok do return n
	}
	return def
}

@(private = "file")
parent_pos :: #force_inline proc(n: ^Prefix_Node) -> int {
	return n.parent.pos if n.parent != nil else 0
}

pc_init :: proc(pc: ^Prefix_Cache, fingerprint: u64, state_size: int) {
	pc.nodes = make([dynamic]^Prefix_Node)
	pc.fingerprint = fingerprint
	pc.state_size = state_size
	if v, found := os.lookup_env("CHUD_PREFIX_CACHE", context.temp_allocator); found && v == "0" {
		fmt.println("[prefix] cache disabled (CHUD_PREFIX_CACHE=0)")
		return
	}
	pc.enabled = true
	pc.ram_budget = env_int("CHUD_PREFIX_CACHE_MIB", 1536) * 1024 * 1024
	pc.disk_budget = env_int("CHUD_PREFIX_DISK_MIB", 16384) * 1024 * 1024
	pc.interval = max(env_int("CHUD_PREFIX_CKPT_INTERVAL", 4096), 256)

	base, has_dir := os.lookup_env("CHUD_PREFIX_CACHE_DIR", context.temp_allocator)
	if !has_dir {
		if xdg, ok := os.lookup_env("XDG_CACHE_HOME", context.temp_allocator); ok && len(xdg) > 0 {
			base = fmt.tprintf("%s/chud/prefix", xdg)
		} else if home, ok2 := os.lookup_env("HOME", context.temp_allocator); ok2 && len(home) > 0 {
			base = fmt.tprintf("%s/.cache/chud/prefix", home)
		}
	}
	if len(base) > 0 {
		dir := fmt.aprintf("%s/%016x", base, fingerprint)
		if err := os.make_directory_all(dir); err != nil && !os.exists(dir) {
			fmt.eprintf("[prefix] cannot create %s (%v): RAM only\n", dir, err)
			delete(dir)
		} else {
			pc.dir = dir
			pc_scan(pc)
		}
	}
	fmt.printf("[prefix] cache on: ram=%d MiB disk=%d MiB interval=%d dir=%s | %d checkpoints on disk (%d MiB)\n",
		pc.ram_budget >> 20, pc.disk_budget >> 20, pc.interval, pc.dir if len(pc.dir) > 0 else "(none)",
		len(pc.nodes), pc.disk_bytes >> 20)
}

pc_destroy :: proc(pc: ^Prefix_Cache) {
	for n in pc.nodes do node_free(pc, n)
	delete(pc.nodes)
	delete(pc.dir)
	pc^ = {}
}

@(private = "file")
node_free :: proc(pc: ^Prefix_Cache, n: ^Prefix_Node) {
	if n.payload != nil {
		pc.ram_bytes -= len(n.payload)
		delete(n.payload)
	}
	delete(n.seg_tokens)
	delete(n.path)
	free(n)
}

@(private = "file")
file_bytes :: proc(pc: ^Prefix_Cache, n: ^Prefix_Node) -> int {
	return size_of(PC_Header) + len(n.seg_tokens) * size_of(u32) + n.kv_size + pc.state_size
}

@(private = "file")
data_offset :: proc(n: ^Prefix_Node) -> i64 {
	return i64(size_of(PC_Header) + len(n.seg_tokens) * size_of(u32))
}

// Index the checkpoint files of this model: headers and tokens only; payloads load on demand.
@(private = "file")
pc_scan :: proc(pc: ^Prefix_Cache) {
	infos, err := os.read_all_directory_by_path(pc.dir, context.temp_allocator)
	if err != nil do return

	Key :: struct { hash: u64, pos: int }
	Pending :: struct { node: ^Prefix_Node, parent: Key, mtime: i64 }
	by_key := make(map[Key]^Prefix_Node, len(infos), context.temp_allocator)
	pend := make([dynamic]Pending, 0, len(infos), context.temp_allocator)

	for fi in infos {
		if fi.type == .Regular && strings.has_suffix(fi.name, ".ckpt.tmp") {
			_ = os.remove(fi.fullpath) // interrupted write
			continue
		}
		if fi.type != .Regular || !strings.has_suffix(fi.name, ".ckpt") do continue
		f, oerr := os.open(fi.fullpath)
		if oerr != nil do continue
		hdr: PC_Header
		ok := false
		toks: []u32
		defer if !ok {
			os.close(f)
			delete(toks)
			_ = os.remove(fi.fullpath)
		}
		if n, _ := os.read_full_at(f, slice.bytes_from_ptr(&hdr, size_of(PC_Header)), 0); n != size_of(PC_Header) do continue
		if string(hdr.magic[:]) != PC_MAGIC || hdr.version != PC_VERSION || hdr.fingerprint != pc.fingerprint do continue
		if int(hdr.state_size) != pc.state_size || hdr.pos <= hdr.parent_pos do continue
		if int(hdr.n_tokens) != int(hdr.pos - hdr.parent_pos) do continue
		want := i64(size_of(PC_Header)) + i64(hdr.n_tokens) * 4 + i64(hdr.kv_size) + i64(hdr.state_size)
		if fi.size != want do continue
		toks = make([]u32, int(hdr.n_tokens))
		if n, _ := os.read_full_at(f, slice.to_bytes(toks), size_of(PC_Header)); n != len(toks) * 4 do continue
		os.close(f)
		ok = true

		node := new(Prefix_Node)
		node.hash = hdr.hash
		node.pos = int(hdr.pos)
		node.seg_tokens = toks
		node.kv_size = int(hdr.kv_size)
		node.on_disk = true
		node.path = strings.clone(fi.fullpath)
		by_key[Key{node.hash, node.pos}] = node
		append(&pend, Pending{node, Key{hdr.parent_hash, int(hdr.parent_pos)}, time.to_unix_nanoseconds(fi.modification_time)})
	}

	// Link parents; drop nodes whose ancestry is incomplete (iterate until nothing changes).
	for &p in pend {
		if p.parent.pos == 0 do continue
		if par, found := by_key[p.parent]; found do p.node.parent = par
	}
	dead := make(map[^Prefix_Node]bool, 16, context.temp_allocator)
	for changed := true; changed; {
		changed = false
		for p in pend {
			if dead[p.node] do continue
			if (p.parent.pos != 0 && p.node.parent == nil) || (p.node.parent != nil && dead[p.node.parent]) {
				dead[p.node] = true
				changed = true
			}
		}
	}
	slice.sort_by(pend[:], proc(a, b: Pending) -> bool { return a.mtime < b.mtime })
	for p in pend {
		if dead[p.node] {
			_ = os.remove(p.node.path)
			node_free(pc, p.node)
			continue
		}
		pc.clock += 1
		p.node.last_used = pc.clock
		if p.node.parent != nil do p.node.parent.children += 1
		pc.disk_bytes += file_bytes(pc, p.node)
		append(&pc.nodes, p.node)
	}
	pc_evict(pc)
}

// True when the node's full token path equals tokens[0:node.pos].
@(private = "file")
node_matches :: proc(n: ^Prefix_Node, tokens: []u32) -> bool {
	if n.pos > len(tokens) do return false
	for p := n; p != nil; p = p.parent {
		pp := parent_pos(p)
		if !slice.equal(p.seg_tokens, tokens[pp:p.pos]) do return false
	}
	return true
}

// Deepest checkpoint whose tokens are a prefix of tokens[0:limit].
pc_lookup :: proc(pc: ^Prefix_Cache, tokens: []u32, limit: int) -> ^Prefix_Node {
	if !pc.enabled || limit <= 0 do return nil
	hs := prefix_hashes(tokens[:limit])
	best: ^Prefix_Node
	for n in pc.nodes {
		if n.pos > limit || hs[n.pos] != n.hash do continue
		if best != nil && n.pos <= best.pos do continue
		if node_matches(n, tokens) do best = n
	}
	return best
}

@(private = "file")
touch :: proc(pc: ^Prefix_Cache, n: ^Prefix_Node) {
	pc.clock += 1
	n.last_used = pc.clock
	if n.on_disk {
		now := time.now()
		_ = os.change_times(n.path, now, now)
	}
}

// Read bytes [off, off + len(out)) of a node's payload (kv ++ state) from RAM or disk.
@(private = "file")
read_payload :: proc(n: ^Prefix_Node, off: int, out: []u8) -> bool {
	if n.payload != nil {
		copy(out, n.payload[off:off + len(out)])
		return true
	}
	if !n.on_disk do return false
	f, err := os.open(n.path)
	if err != nil do return false
	defer os.close(f)
	got, _ := os.read_full_at(f, out, data_offset(n) + i64(off))
	return got == len(out)
}

// Restore the model to `n`: the attention segments of its whole path, then its state.
pc_restore :: proc(pc: ^Prefix_Cache, ctx: ^cvk.Context, m: ^model.Qwen4_Model, n: ^Prefix_Node) -> bool {
	path := make([dynamic]^Prefix_Node, 0, 16, context.temp_allocator)
	for p := n; p != nil; p = p.parent do append(&path, p)
	slice.reverse(path[:])

	// The target's payload is kept in RAM (it is the likeliest to be restored again).
	if n.payload == nil {
		buf := make([]u8, n.kv_size + pc.state_size)
		if !read_payload(n, 0, buf) {
			delete(buf)
			return false
		}
		n.payload = buf
		pc.ram_bytes += len(buf)
	}
	for p in path {
		touch(pc, p)
		if p.payload != nil {
			if !model.qwen4_kv_seg_upload(ctx, m, parent_pos(p), p.pos, p.payload[:p.kv_size]) do return false
			continue
		}
		seg := make([]u8, p.kv_size) // heap, not the temp arena: segments can be tens of MiB
		ok := read_payload(p, 0, seg) && model.qwen4_kv_seg_upload(ctx, m, parent_pos(p), p.pos, seg)
		delete(seg)
		if !ok do return false
	}
	if !model.qwen4_state_upload(ctx, m, n.payload[n.kv_size:]) do return false
	pc_evict(pc)
	return true
}

// Save a checkpoint for the model's current state, which must be exactly `tokens` (a prefix just prefilled
// on top of `parent`'s path). Returns the node (an existing one when already cached).
pc_insert :: proc(pc: ^Prefix_Cache, ctx: ^cvk.Context, m: ^model.Qwen4_Model, tokens: []u32, parent: ^Prefix_Node) -> ^Prefix_Node {
	if !pc.enabled do return nil
	pos := len(tokens)
	pp := parent.pos if parent != nil else 0
	hs := prefix_hashes(tokens)
	for n in pc.nodes {
		if n.pos == pos && n.hash == hs[pos] && node_matches(n, tokens) {
			touch(pc, n)
			return n
		}
	}

	kv_size := model.qwen4_kv_seg_size(m, pp, pos)
	payload := make([]u8, kv_size + pc.state_size)
	if !model.qwen4_kv_seg_download(ctx, m, pp, pos, payload[:kv_size]) || !model.qwen4_state_download(ctx, m, payload[kv_size:]) {
		delete(payload)
		return nil
	}
	n := new(Prefix_Node)
	n.hash = hs[pos]
	n.pos = pos
	n.parent = parent
	n.seg_tokens = slice.clone(tokens[pp:pos])
	n.kv_size = kv_size
	n.payload = payload
	pc.ram_bytes += len(payload)
	if parent != nil do parent.children += 1
	append(&pc.nodes, n)
	touch(pc, n)
	if len(pc.dir) > 0 do write_node(pc, n)
	pc_evict(pc)
	return n
}

@(private = "file")
write_node :: proc(pc: ^Prefix_Cache, n: ^Prefix_Node) {
	path := fmt.aprintf("%s/%016x-%d.ckpt", pc.dir, n.hash, n.pos)
	tmp := fmt.tprintf("%s.tmp", path)
	hdr := PC_Header{
		version = PC_VERSION, fingerprint = pc.fingerprint, hash = n.hash,
		parent_hash = n.parent.hash if n.parent != nil else 0,
		pos = u64(n.pos), parent_pos = u64(parent_pos(n)), n_tokens = u64(len(n.seg_tokens)),
		kv_size = u64(n.kv_size), state_size = u64(pc.state_size),
	}
	copy(hdr.magic[:], PC_MAGIC)
	f, err := os.create(tmp)
	if err != nil {
		fmt.eprintf("[prefix] cannot write %s: %v\n", tmp, err)
		delete(path)
		return
	}
	ok := true
	if _, e := os.write(f, slice.bytes_from_ptr(&hdr, size_of(PC_Header))); e != nil do ok = false
	if ok { if _, e := os.write(f, slice.to_bytes(n.seg_tokens)); e != nil do ok = false }
	if ok { if _, e := os.write(f, n.payload); e != nil do ok = false }
	os.close(f)
	if !ok || os.rename(tmp, path) != nil {
		fmt.eprintf("[prefix] write failed: %s\n", path)
		_ = os.remove(tmp)
		delete(path)
		return
	}
	n.path = path
	n.on_disk = true
	pc.disk_bytes += file_bytes(pc, n)
}

@(private = "file")
remove_node :: proc(pc: ^Prefix_Cache, idx: int) {
	n := pc.nodes[idx]
	if n.on_disk {
		_ = os.remove(n.path)
		pc.disk_bytes -= file_bytes(pc, n)
	}
	if n.parent != nil do n.parent.children -= 1
	unordered_remove(&pc.nodes, idx)
	node_free(pc, n)
}

// Enforce the budgets. RAM: drop the payload of the least recently used node that is on disk (or remove a
// leaf when there is no disk). Disk: remove the least recently used leaf. The most recent node is kept.
pc_evict :: proc(pc: ^Prefix_Cache) {
	for pc.ram_bytes > pc.ram_budget {
		victim := -1
		for n, i in pc.nodes {
			if n.payload == nil || n.last_used == pc.clock do continue
			if !n.on_disk && n.children > 0 do continue
			if victim < 0 || n.last_used < pc.nodes[victim].last_used do victim = i
		}
		if victim < 0 do break
		n := pc.nodes[victim]
		if n.on_disk {
			pc.ram_bytes -= len(n.payload)
			delete(n.payload)
			n.payload = nil
		} else {
			remove_node(pc, victim)
		}
	}
	for pc.disk_bytes > pc.disk_budget {
		victim := -1
		for n, i in pc.nodes {
			if !n.on_disk || n.children > 0 || n.last_used == pc.clock do continue
			if victim < 0 || n.last_used < pc.nodes[victim].last_used do victim = i
		}
		if victim < 0 do break
		remove_node(pc, victim)
	}
}

PC_MIN_GAP :: 256 // a checkpoint costs a full state blob (~63 MiB): none closer than this to the previous one

// Checkpoint positions for a prompt whose leading system block ends at `limit`: `marks` (block ends) plus every
// `interval` tokens, strictly after `from`, ascending, at least PC_MIN_GAP apart; `limit` itself is always kept.
pc_targets :: proc(pc: ^Prefix_Cache, marks: []int, from, limit: int) -> []int {
	cand := make([dynamic]int, 0, 16, context.temp_allocator)
	for mk in marks {
		if mk > from && mk < limit do append(&cand, mk)
	}
	for p := (from / pc.interval + 1) * pc.interval; p < limit; p += pc.interval {
		append(&cand, p)
	}
	slice.sort(cand[:])
	out := make([dynamic]int, 0, len(cand) + 1, context.temp_allocator)
	last := from
	for c in cand {
		if c - last < PC_MIN_GAP || limit - c < PC_MIN_GAP do continue
		append(&out, c)
		last = c
	}
	if limit > from do append(&out, limit)
	return out[:]
}
