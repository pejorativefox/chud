package chud_quant

Quant_Format :: enum u32 {
	UNKNOWN   = 0,
	F32       = 1,
	F16       = 2,
	BF16      = 3,
	Q4_0      = 4,
	Q8_0      = 5,
	Q4_K      = 6,
	Q5_K      = 7,
	Q6_K      = 8,
	IQ4_NL    = 9,
	IQ4_XS    = 10,
	IQ3_XXS   = 11,
	IQ3_S     = 12,
	IQ2_XS    = 13,
	IQ2_S     = 14,
	// Phase 4 EXL3 plug-in slots
	EXL3_MUL1 = 100,
	EXL3_MCG  = 101,
}

Format_Info :: struct {
	name:        string,
	ggml_id:     u32,
	block_elems: u32,
	block_bytes: u32,
}

format_info :: proc(f: Quant_Format) -> Format_Info {
	switch f {
	case .F32:       return {"F32",     0,  1,   4}
	case .F16:       return {"F16",     1,  1,   2}
	case .Q4_0:      return {"Q4_0",    2,  32,  18}
	case .Q8_0:      return {"Q8_0",    8,  32,  34}
	case .Q4_K:      return {"Q4_K",    12, 256, 144}
	case .Q5_K:      return {"Q5_K",    13, 256, 176}
	case .Q6_K:      return {"Q6_K",    14, 256, 210}
	case .IQ2_XS:    return {"IQ2_XS",  17, 256, 74}
	case .IQ3_XXS:   return {"IQ3_XXS", 18, 256, 98}
	case .IQ4_NL:    return {"IQ4_NL",  20, 32,  18}
	case .IQ3_S:     return {"IQ3_S",   21, 256, 110}
	case .IQ2_S:     return {"IQ2_S",   22, 256, 82}
	case .IQ4_XS:    return {"IQ4_XS",  23, 256, 136}
	case .BF16:      return {"BF16",    30, 1,   2}
	case .EXL3_MUL1: return {"EXL3_MUL1", 200, 128, 0}
	case .EXL3_MCG:  return {"EXL3_MCG",  201, 128, 0}
	case .UNKNOWN:   return {"UNKNOWN", 999, 1, 0}
	}
	return {"UNKNOWN", 999, 1, 0}
}

ggml_type_to_format :: proc(ggml_type: u32) -> Quant_Format {
	switch ggml_type {
	case 0:  return .F32
	case 1:  return .F16
	case 2:  return .Q4_0
	case 8:  return .Q8_0
	case 12: return .Q4_K
	case 13: return .Q5_K
	case 14: return .Q6_K
	case 17: return .IQ2_XS
	case 18: return .IQ3_XXS
	case 20: return .IQ4_NL
	case 21: return .IQ3_S
	case 22: return .IQ2_S
	case 23: return .IQ4_XS
	case 30: return .BF16
	}
	return .UNKNOWN
}

row_byte_size :: proc(f: Quant_Format, cols: u64) -> u64 {
	info := format_info(f)
	if info.block_elems == 0 do return 0
	return (cols / u64(info.block_elems)) * u64(info.block_bytes)
}

tensor_byte_size :: proc(f: Quant_Format, dims: [4]u64, ndims: u32) -> u64 {
	if ndims == 0 do return 0
	row_bytes := row_byte_size(f, dims[0])
	rows: u64 = 1
	for i in u32(1) ..< ndims {
		rows *= dims[i]
	}
	return row_bytes * rows
}
