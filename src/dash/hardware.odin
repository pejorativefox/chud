package chud_dash

// Host sensors for the dashboard: RAM, AMD GPU (VRAM/GTT/busy/power/temps via amdgpu sysfs), CPU
// temperature (k10temp/zenpower/coretemp) and CPU package power from a RAPL energy counter.
// These are device readings, not wall-socket power. A restricted RAPL counter is reported as
// "no access"; the dashboard never changes system permissions.

import "core:io"
import "core:os"
import "core:strconv"
import "core:strings"
import "core:time"

MIB :: 1024 * 1024

Hardware :: struct {
	ram_total, ram_used:  Maybe(f64), // MiB
	gpu:                  bool,
	vram_used, vram_total: f64,       // MiB
	gtt:                  Maybe(f64), // MiB
	gpu_busy:             Maybe(int), // percent
	gpu_watts:            Maybe(f64),
	gpu_temp, gpu_hotspot: Maybe(f64),
	cpu_temp:             Maybe(f64),
	cpu_temp_label:       string,     // static: "Tdie", "Tctl", "pkg"
	cpu_watts:            Maybe(f64),
	cpu_power_state:      string,     // static, when cpu_watts is missing: "sampling", "no access", "unavailable"
}

// Sysfs roots, overridable for tests.
Sysfs :: struct {
	hwmon, powercap, drm, meminfo: string,
}

SYSFS_DEFAULT :: Sysfs {
	hwmon    = "/sys/class/hwmon",
	powercap = "/sys/class/powercap",
	drm      = "/sys/class/drm",
	meminfo  = "/proc/meminfo",
}

// CPU package watts from the change of a RAPL energy counter between samples.
Package_Power :: struct {
	zone:   [128]u8,
	zone_n: int,
	energy: i64,
	t:      time.Tick,
	valid:  bool,
}

@(private = "file")
read_text :: proc(path: string) -> (s: string, err: os.Error) {
	data, e := os.read_entire_file(path, context.temp_allocator)
	if e != nil do return "", e
	return strings.trim_space(string(data)), nil
}

@(private = "file")
read_int :: proc(path: string) -> (v: i64, ok: bool) {
	s, err := read_text(path)
	if err != nil do return
	return strconv.parse_i64(s)
}

@(private = "file")
join :: proc(a, b: string) -> string {
	return strings.concatenate({a, "/", b}, context.temp_allocator)
}

// Directory entry names (sorted), or nil.
@(private = "file")
list :: proc(dir: string) -> []string {
	entries, err := os.read_all_directory_by_path(dir, context.temp_allocator)
	if err != nil do return nil
	names := make([]string, len(entries), context.temp_allocator)
	for e, i in entries do names[i] = e.name
	// insertion sort: these directories hold a handful of entries
	for i in 1 ..< len(names) {
		for j := i; j > 0 && names[j] < names[j - 1]; j -= 1 {
			names[j], names[j - 1] = names[j - 1], names[j]
		}
	}
	return names
}

// temp*_input values (°C) keyed by lower-cased label.
@(private = "file")
temperatures :: proc(hwmon: string) -> map[string]f64 {
	out := make(map[string]f64, 8, context.temp_allocator)
	for name in list(hwmon) {
		if !strings.has_prefix(name, "temp") || !strings.has_suffix(name, "_input") do continue
		label, lerr := read_text(join(hwmon, strings.concatenate({name[:len(name) - len("_input")], "_label"}, context.temp_allocator)))
		v, ok := read_int(join(hwmon, name))
		if lerr == nil && label != "" && ok {
			out[strings.to_lower(label, context.temp_allocator)] = f64(v) / 1000.0
		}
	}
	return out
}

@(private = "file")
cpu_temperature :: proc(fs: Sysfs) -> (temp: Maybe(f64), label: string) {
	for hw in list(fs.hwmon) {
		dir := join(fs.hwmon, hw)
		name, _ := read_text(join(dir, "name"))
		if name != "k10temp" && name != "zenpower" && name != "coretemp" do continue
		temps := temperatures(dir)
		if v, ok := temps["tdie"]; ok do return v, "Tdie"
		if v, ok := temps["tctl"]; ok do return v, "Tctl"
		for k, v in temps {
			if strings.has_prefix(k, "package id ") do return v, "pkg"
		}
	}
	return nil, ""
}

package_power_sample :: proc(pp: ^Package_Power, fs: Sysfs) -> (watts: Maybe(f64), state: string) {
	prev := pp^
	pp.valid = false
	state = "unavailable"
	for zone in list(fs.powercap) {
		if strings.index_byte(zone, ':') < 0 do continue
		dir := join(fs.powercap, zone)
		name, _ := read_text(join(dir, "name"))
		if !strings.has_prefix(name, "package-") do continue
		raw, err := read_text(join(dir, "energy_uj"))
		if err == io.Error.Permission_Denied {
			state = "no access"
			continue
		}
		energy, ok := strconv.parse_i64(raw)
		if err != nil || !ok do continue

		now := time.tick_now()
		pp.zone_n = copy(pp.zone[:], zone)
		pp.energy = energy
		pp.t = now
		pp.valid = true
		if prev.valid && string(prev.zone[:prev.zone_n]) == zone {
			dt := time.duration_seconds(time.tick_diff(prev.t, now))
			if dt > 0 {
				delta := energy - prev.energy
				if delta < 0 {
					if wrap, wok := read_int(join(dir, "max_energy_range_uj")); wok do delta += wrap
				}
				if delta >= 0 do return f64(delta) / (dt * 1_000_000.0), ""
			}
		}
		return nil, "sampling"
	}
	return nil, state
}

hardware_sample :: proc(pp: ^Package_Power, fs := SYSFS_DEFAULT) -> (hw: Hardware) {
	if text, err := read_text(fs.meminfo); err == nil {
		total, avail: Maybe(f64)
		it := text
		for line in strings.split_lines_iterator(&it) {
			f := strings.fields(line, context.temp_allocator)
			if len(f) < 2 do continue
			v, ok := strconv.parse_f64(f[1])
			if !ok do continue
			switch f[0] {
			case "MemTotal:":     total = v / 1024.0
			case "MemAvailable:": avail = v / 1024.0
			}
		}
		hw.ram_total = total
		if t, ok := total.?; ok {
			if a, aok := avail.?; aok do hw.ram_used = t - a
		}
	}

	for card in list(fs.drm) {
		if !strings.has_prefix(card, "card") || strings.index_byte(card, '-') >= 0 do continue
		dev := join(join(fs.drm, card), "device")
		used, uok := read_int(join(dev, "mem_info_vram_used"))
		total, tok := read_int(join(dev, "mem_info_vram_total"))
		if !uok || !tok do continue
		hw.gpu = true
		hw.vram_used = f64(used) / MIB
		hw.vram_total = f64(total) / MIB
		if gtt, ok := read_int(join(dev, "mem_info_gtt_used")); ok do hw.gtt = f64(gtt) / MIB
		if busy, ok := read_int(join(dev, "gpu_busy_percent")); ok do hw.gpu_busy = int(busy)
		hwdir := join(dev, "hwmon")
		for h in list(hwdir) {
			dir := join(hwdir, h)
			name, _ := read_text(join(dir, "name"))
			if name != "amdgpu" do continue
			if w, ok := read_int(join(dir, "power1_average")); ok {
				hw.gpu_watts = f64(w) / 1_000_000.0
			} else if w2, ok2 := read_int(join(dir, "power1_input")); ok2 {
				hw.gpu_watts = f64(w2) / 1_000_000.0
			}
			temps := temperatures(dir)
			if v, ok := temps["edge"]; ok do hw.gpu_temp = v
			if v, ok := temps["junction"]; ok do hw.gpu_hotspot = v
			break
		}
		break
	}

	hw.cpu_temp, hw.cpu_temp_label = cpu_temperature(fs)
	hw.cpu_watts, hw.cpu_power_state = package_power_sample(pp, fs)
	return
}
