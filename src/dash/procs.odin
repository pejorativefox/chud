package chud_dash

// Find and terminate a process (of this user) that is listening on a TCP port: used by the
// dashboard to kill a server started outside it (e.g. a run-*.sh script) that holds a profile's
// port. Signals go through a pidfd so a recycled pid can never be hit.

import "core:fmt"
import "core:os"
import "core:strconv"
import "core:strings"
import "core:sys/linux"
import "core:time"

// Socket inodes of TCP listeners on `port` (any address, IPv4 and IPv6).
@(private = "file")
listen_inodes :: proc(port: int) -> [dynamic]string {
	out := make([dynamic]string, context.temp_allocator)
	for table in ([]string{"/proc/net/tcp", "/proc/net/tcp6"}) {
		data, err := os.read_entire_file(table, context.temp_allocator)
		if err != nil do continue
		it := string(data)
		first := true
		for line in strings.split_lines_iterator(&it) {
			if first {
				first = false
				continue
			}
			f := strings.fields(line, context.temp_allocator)
			// sl local_address rem_address st ... uid timeout inode
			if len(f) < 10 || f[3] != "0A" do continue
			colon := strings.last_index_byte(f[1], ':')
			if colon < 0 do continue
			p, ok := strconv.parse_int(f[1][colon + 1:], 16)
			if ok && p == port do append(&out, f[9])
		}
	}
	return out
}

// True if something is listening on `port` (cheap: reads /proc/net/tcp* only).
port_listening :: proc(port: int) -> bool {
	return len(listen_inodes(port)) > 0
}

Port_Owner :: struct {
	pid:     int,
	exe:     string, // full path of the executable (temp allocated)
	cmdline: string, // space-joined argv (temp allocated)
}

// The process of this user listening on `port`, if any. Scans /proc/*/fd (on demand only).
find_port_owner :: proc(port: int) -> (owner: Port_Owner, ok: bool) {
	inodes := listen_inodes(port)
	if len(inodes) == 0 do return
	wanted := make([dynamic]string, context.temp_allocator)
	for ino in inodes do append(&wanted, fmt.tprintf("socket:[%s]", ino))

	procs, err := os.read_all_directory_by_path("/proc", context.temp_allocator)
	if err != nil do return
	for p in procs {
		pid, is_pid := strconv.parse_int(p.name)
		if !is_pid do continue
		fd_dir := fmt.tprintf("/proc/%d/fd", pid)
		fds, ferr := os.read_all_directory_by_path(fd_dir, context.temp_allocator)
		if ferr != nil do continue // not ours
		for fd in fds {
			target, lerr := os.read_link(fd.fullpath, context.temp_allocator)
			if lerr != nil do continue
			for w in wanted {
				if target != w do continue
				owner.pid = pid
				owner.exe, _ = os.read_link(fmt.tprintf("/proc/%d/exe", pid), context.temp_allocator)
				if raw, rerr := os.read_entire_file(fmt.tprintf("/proc/%d/cmdline", pid), context.temp_allocator); rerr == nil {
					cmd, _ := strings.replace_all(strings.trim_right(string(raw), "\x00"), "\x00", " ", context.temp_allocator)
					owner.cmdline = cmd
				}
				return owner, true
			}
		}
	}
	return
}

@(private = "file")
pidfd_signal :: proc(pidfd: linux.Pid_FD, sig: linux.Signal) -> bool {
	ret := linux.syscall(linux.SYS_pidfd_send_signal, uintptr(pidfd), uintptr(sig), uintptr(0), uintptr(0))
	return int(ret) == 0
}

// SIGTERM, then SIGKILL if the process is still alive after `grace`. Blocks until it exits (or
// the SIGKILL was sent and a further 5 s passed). Returns a short outcome for the log.
terminate_process :: proc(pid: int, grace := 10 * time.Second) -> string {
	pidfd, err := linux.pidfd_open(linux.Pid(pid), {})
	if err != .NONE do return fmt.tprintf("pid %d: cannot open (%v)", pid, err)
	defer linux.close(linux.Fd(pidfd))

	wait :: proc(pidfd: linux.Pid_FD, d: time.Duration) -> bool {
		pfd := [1]linux.Poll_Fd{{fd = linux.Fd(pidfd), events = {.IN}}}
		n, _ := linux.poll(pfd[:], i32(time.duration_milliseconds(d)))
		return n > 0 // pidfd becomes readable when the process exits
	}

	if !pidfd_signal(pidfd, .SIGTERM) do return fmt.tprintf("pid %d: SIGTERM failed", pid)
	if wait(pidfd, grace) do return fmt.tprintf("pid %d exited after SIGTERM", pid)
	if !pidfd_signal(pidfd, .SIGKILL) do return fmt.tprintf("pid %d: SIGKILL failed", pid)
	if wait(pidfd, 5 * time.Second) do return fmt.tprintf("pid %d killed (SIGKILL after %v)", pid, grace)
	return fmt.tprintf("pid %d still running after SIGKILL", pid)
}
