//! Minimal ELF64 ET_REL object for x86-64 (`.text` + `.symtab` + `.strtab` + optional `.rela.text`).
//!
//! Bring-up writer: one executable `.text` section, a real `.symtab` with a local section
//! symbol for `.text`, optional defined function symbols in `.text`, and `R_X86_64_64`
//! relocations against global symbols.

use crate::Relocation;
use core::fmt;
use std::collections::HashMap;

const ELFMAG: [u8; 4] = *b"\x7fELF";
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const EV_CURRENT: u8 = 1;
const ET_REL: u16 = 1;
const EM_X86_64: u16 = 62;
const EV_CURRENT_WORD: u32 = 1;

const SHT_NULL: u32 = 0;
const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;

const SHF_ALLOC: u64 = 2;
const SHF_EXECINSTR: u64 = 4;

const SHN_UNDEF: u16 = 0;

const R_X86_64_64: u32 = 1;

const STB_LOCAL: u8 = 0 << 4;
const STB_GLOBAL: u8 = 1 << 4;
const STT_NOTYPE: u8 = 0;
const STT_OBJECT: u8 = 1;
const STT_FUNC: u8 = 2;
const STT_SECTION: u8 = 3;

const EHDR_LEN: usize = 64;

/// One defined symbol inside the emitted `.text` section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextSymbol {
    pub name: String,
    pub offset: u64,
    pub size: u64,
}

/// Read-only blob placed in `.rodata` with a global [`RodataSymbol::name`] (STT_OBJECT).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RodataSymbol {
    pub name: String,
    pub bytes: Vec<u8>,
    /// Minimum alignment within `.rodata` (power of two, ≥ 1).
    pub align: u64,
}

/// Stable ELF symbol name for the constant pool entry backing `SymbolId` in codegen relocs.
#[inline]
pub fn rodata_symbol_mangle(symbol_id: u64) -> String {
    format!("__orchid_rodata_{symbol_id}")
}

/// Failure while building an ELF object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElfBuildError(&'static str);

impl fmt::Display for ElfBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for ElfBuildError {}

fn align_up(value: usize, align: usize) -> usize {
    if align == 0 {
        return value;
    }
    (value + align - 1) / align * align
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_shdr(
    out: &mut Vec<u8>,
    sh_name: u32,
    sh_type: u32,
    sh_flags: u64,
    sh_addr: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u64,
    sh_entsize: u64,
) {
    push_u32(out, sh_name);
    push_u32(out, sh_type);
    push_u64(out, sh_flags);
    push_u64(out, sh_addr);
    push_u64(out, sh_offset);
    push_u64(out, sh_size);
    push_u32(out, sh_link);
    push_u32(out, sh_info);
    push_u64(out, sh_addralign);
    push_u64(out, sh_entsize);
}

fn push_sym64(
    out: &mut Vec<u8>,
    st_name: u32,
    st_info: u8,
    st_other: u8,
    st_shndx: u16,
    st_value: u64,
    st_size: u64,
) {
    push_u32(out, st_name);
    out.push(st_info);
    out.push(st_other);
    out.extend_from_slice(&st_shndx.to_le_bytes());
    push_u64(out, st_value);
    push_u64(out, st_size);
}

fn push_rela64(out: &mut Vec<u8>, r_offset: u64, r_sym: u32, r_type: u32, r_addend: i64) {
    push_u64(out, r_offset);
    let r_info: u64 = ((r_sym as u64) << 32) | (r_type as u64);
    push_u64(out, r_info);
    push_u64(out, r_addend as u64);
}

fn intern_strtab_name(name: &str, strtab: &mut Vec<u8>, name_to_off: &mut HashMap<String, u32>) -> u32 {
    if let Some(off) = name_to_off.get(name) {
        return *off;
    }
    let off = strtab.len() as u32;
    strtab.extend_from_slice(name.as_bytes());
    strtab.push(0);
    name_to_off.insert(name.to_string(), off);
    off
}

/// Build a relocatable ELF64 object for x86-64 with machine code in `.text`.
///
/// - `text_symbols` are emitted as global `STT_FUNC` definitions in `.text`.
/// - `rodata` entries become global `STT_OBJECT` symbols in `.rodata` (omitted when empty).
/// - each [`Relocation`] becomes one `R_X86_64_64` relocation; missing symbols are added as
///   undefined globals (`STT_NOTYPE`).
pub fn build_relocatable_x86_64_o(
    text: &[u8],
    relocs: &[Relocation],
    text_symbols: &[TextSymbol],
    rodata: &[RodataSymbol],
) -> Result<Vec<u8>, ElfBuildError> {
    if text.len() > i64::MAX as usize {
        return Err(ElfBuildError(".text too large"));
    }

    for sym in text_symbols {
        if (sym.offset as usize).saturating_add(sym.size as usize) > text.len() {
            return Err(ElfBuildError("text symbol range exceeds .text size"));
        }
    }

    for r in rodata {
        if r.align == 0 || !r.align.is_power_of_two() {
            return Err(ElfBuildError("rodata align must be a power of two"));
        }
        if r.bytes.len() > i64::MAX as usize {
            return Err(ElfBuildError(".rodata entry too large"));
        }
    }

    let has_rodata = !rodata.is_empty();
    let has_rela = !relocs.is_empty();

    // Section indices in the section header table (SHT order below).
    let (idx_text, idx_rodata, idx_shstrtab, idx_strtab, idx_symtab, _idx_rela) = if has_rodata {
        (
            1u16,
            2u16,
            3u16,
            4u16,
            5u16,
            if has_rela { Some(6u16) } else { None },
        )
    } else {
        (
            1u16,
            0u16,
            2u16,
            3u16,
            4u16,
            if has_rela { Some(5u16) } else { None },
        )
    };

    let shndx_text = idx_text;
    let shndx_rodata = if has_rodata { idx_rodata } else { 0 };
    let shndx_shstrtab = idx_shstrtab;
    let shndx_strtab = idx_strtab;
    let shndx_symtab = idx_symtab;

    // Concatenate .rodata and record (symbol, offset, size).
    let mut ro_blob: Vec<u8> = Vec::new();
    let mut ro_layout: Vec<(&RodataSymbol, u64, u64)> = Vec::new();
    if has_rodata {
        let mut cursor = 0usize;
        for sym in rodata {
            let al = sym.align.max(1) as usize;
            cursor = align_up(cursor, al);
            let end = cursor + sym.bytes.len();
            if end > ro_blob.len() {
                ro_blob.resize(end, 0);
            }
            ro_blob[cursor..end].copy_from_slice(&sym.bytes);
            ro_layout.push((sym, cursor as u64, sym.bytes.len() as u64));
            cursor = end;
        }
    }

    // .shstrtab contents (leading NUL)
    let mut shstr = vec![0u8];
    let shstr_name_text = shstr.len() as u32;
    shstr.extend_from_slice(b".text\0");
    let shstr_name_rodata = if has_rodata {
        let o = shstr.len() as u32;
        shstr.extend_from_slice(b".rodata\0");
        o
    } else {
        0
    };
    let shstr_name_shstrtab = shstr.len() as u32;
    shstr.extend_from_slice(b".shstrtab\0");
    let shstr_name_strtab = shstr.len() as u32;
    shstr.extend_from_slice(b".strtab\0");
    let shstr_name_symtab = shstr.len() as u32;
    shstr.extend_from_slice(b".symtab\0");
    let shstr_name_rela = if has_rela {
        let o = shstr.len() as u32;
        shstr.extend_from_slice(b".rela.text\0");
        o
    } else {
        0
    };

    let mut strtab = vec![0u8];
    let mut name_to_off = HashMap::<String, u32>::new();

    let mut symtab = Vec::new();
    let mut symbol_index = HashMap::<String, u32>::new();

    push_sym64(&mut symtab, 0, 0, 0, SHN_UNDEF, 0, 0);
    let mut next_sym_index: u32 = 1;

    push_sym64(
        &mut symtab,
        0,
        STB_LOCAL | STT_SECTION,
        0,
        shndx_text,
        0,
        0,
    );
    next_sym_index += 1;

    if has_rodata {
        push_sym64(
            &mut symtab,
            0,
            STB_LOCAL | STT_SECTION,
            0,
            shndx_rodata,
            0,
            0,
        );
        next_sym_index += 1;
    }

    for sym in text_symbols {
        let st_name = intern_strtab_name(&sym.name, &mut strtab, &mut name_to_off);
        push_sym64(
            &mut symtab,
            st_name,
            STB_GLOBAL | STT_FUNC,
            0,
            shndx_text,
            sym.offset,
            sym.size,
        );
        symbol_index.insert(sym.name.clone(), next_sym_index);
        next_sym_index += 1;
    }

    if has_rodata {
        for (sym, off, sz) in &ro_layout {
            let st_name = intern_strtab_name(&sym.name, &mut strtab, &mut name_to_off);
            push_sym64(
                &mut symtab,
                st_name,
                STB_GLOBAL | STT_OBJECT,
                0,
                shndx_rodata,
                *off,
                *sz,
            );
            symbol_index.insert(sym.name.clone(), next_sym_index);
            next_sym_index += 1;
        }
    }

    let mut undef_syms: Vec<String> = Vec::new();
    for r in relocs {
        if !symbol_index.contains_key(&r.symbol) && !undef_syms.contains(&r.symbol) {
            undef_syms.push(r.symbol.clone());
        }
    }
    undef_syms.sort();

    for name in undef_syms {
        let st_name = intern_strtab_name(&name, &mut strtab, &mut name_to_off);
        push_sym64(
            &mut symtab,
            st_name,
            STB_GLOBAL | STT_NOTYPE,
            0,
            SHN_UNDEF,
            0,
            0,
        );
        symbol_index.insert(name, next_sym_index);
        next_sym_index += 1;
    }

    let mut rela = Vec::new();
    if has_rela {
        for r in relocs {
            let sym = *symbol_index
                .get(&r.symbol)
                .ok_or(ElfBuildError("internal sym index"))?;
            if (r.offset as usize) >= text.len() {
                return Err(ElfBuildError("relocation offset exceeds .text size"));
            }
            push_rela64(&mut rela, r.offset, sym, R_X86_64_64, 0);
        }
    }

    let sym_last_local: u32 = if has_rodata { 2 } else { 1 };

    let mut file = vec![0u8; EHDR_LEN];
    file[0..4].copy_from_slice(&ELFMAG);
    file[4] = ELFCLASS64;
    file[5] = ELFDATA2LSB;
    file[6] = EV_CURRENT;
    file[16..18].copy_from_slice(&ET_REL.to_le_bytes());
    file[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
    file[20..24].copy_from_slice(&EV_CURRENT_WORD.to_le_bytes());
    let e_shoff_slot = 40usize;
    file[48..52].copy_from_slice(&0u32.to_le_bytes());
    file[52..54].copy_from_slice(&64u16.to_le_bytes());
    file[54..56].copy_from_slice(&0u16.to_le_bytes());
    file[56..58].copy_from_slice(&0u16.to_le_bytes());
    file[58..60].copy_from_slice(&64u16.to_le_bytes());
    let e_shnum_slot = 60usize;
    let e_shstrndx_slot = 62usize;

    let off_text = align_up(file.len(), 16);
    if off_text > file.len() {
        file.resize(off_text, 0);
    }
    let sh_offset_text = file.len() as u64;
    file.extend_from_slice(text);
    let sh_size_text = text.len() as u64;

    let (sh_offset_rodata, sh_size_rodata) = if has_rodata {
        let off_r = align_up(file.len(), 8);
        file.resize(off_r, 0);
        let o = file.len() as u64;
        let sz = ro_blob.len() as u64;
        file.extend_from_slice(&ro_blob);
        (o, sz)
    } else {
        (0u64, 0u64)
    };

    let off_shstr = align_up(file.len(), 8);
    file.resize(off_shstr, 0);
    let sh_offset_shstr = file.len() as u64;
    let sh_size_shstr = shstr.len() as u64;
    file.extend_from_slice(&shstr);

    let off_str = align_up(file.len(), 8);
    file.resize(off_str, 0);
    let sh_offset_str = file.len() as u64;
    let sh_size_str = strtab.len() as u64;
    file.extend_from_slice(&strtab);

    let off_sym = align_up(file.len(), 8);
    file.resize(off_sym, 0);
    let sh_offset_sym = file.len() as u64;
    let sh_size_sym = symtab.len() as u64;
    file.extend_from_slice(&symtab);

    let (sh_offset_rela, sh_size_rela) = if has_rela {
        let off_r = align_up(file.len(), 8);
        file.resize(off_r, 0);
        let sh_off = file.len() as u64;
        let sz = rela.len() as u64;
        file.extend_from_slice(&rela);
        (sh_off, sz)
    } else {
        (0u64, 0u64)
    };

    let e_shnum: u16 = if has_rodata {
        if has_rela { 7 } else { 6 }
    } else if has_rela {
        6
    } else {
        5
    };
    let e_shstrndx: u16 = shndx_shstrtab;

    let shdr_off = align_up(file.len(), 8);
    file.resize(shdr_off, 0);
    let e_shoff = file.len() as u64;

    push_shdr(&mut file, 0, SHT_NULL, 0, 0, 0, 0, 0, 0, 0, 0);
    push_shdr(
        &mut file,
        shstr_name_text,
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        0,
        sh_offset_text,
        sh_size_text,
        0,
        0,
        16,
        0,
    );
    if has_rodata {
        push_shdr(
            &mut file,
            shstr_name_rodata,
            SHT_PROGBITS,
            SHF_ALLOC,
            0,
            sh_offset_rodata,
            sh_size_rodata,
            0,
            0,
            8,
            0,
        );
    }
    push_shdr(
        &mut file,
        shstr_name_shstrtab,
        SHT_STRTAB,
        0,
        0,
        sh_offset_shstr,
        sh_size_shstr,
        0,
        0,
        1,
        0,
    );
    push_shdr(
        &mut file,
        shstr_name_strtab,
        SHT_STRTAB,
        0,
        0,
        sh_offset_str,
        sh_size_str,
        0,
        0,
        1,
        0,
    );
    push_shdr(
        &mut file,
        shstr_name_symtab,
        SHT_SYMTAB,
        0,
        0,
        sh_offset_sym,
        sh_size_sym,
        shndx_strtab as u32,
        sym_last_local + 1,
        8,
        24,
    );
    if has_rela {
        push_shdr(
            &mut file,
            shstr_name_rela,
            SHT_RELA,
            0,
            0,
            sh_offset_rela,
            sh_size_rela,
            shndx_symtab as u32,
            shndx_text as u32,
            8,
            24,
        );
    }

    file[e_shoff_slot..e_shoff_slot + 8].copy_from_slice(&e_shoff.to_le_bytes());
    file[e_shnum_slot..e_shnum_slot + 2].copy_from_slice(&e_shnum.to_le_bytes());
    file[e_shstrndx_slot..e_shstrndx_slot + 2].copy_from_slice(&e_shstrndx.to_le_bytes());

    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::{TextSymbol, build_relocatable_x86_64_o};
    use crate::Relocation;

    #[test]
    fn elf64_header_is_et_rel_em_x86_64() {
        let text = [0x48u8, 0xc7, 0xc0, 0x2a, 0x00, 0x00, 0x00, 0xc3];
        let elf = build_relocatable_x86_64_o(&text, &[], &[], &[]).expect("elf");
        assert_eq!(&elf[0..4], b"\x7fELF");
        assert_eq!(elf[4], 2);
        assert_eq!(elf[5], 1);
        let e_type = u16::from_le_bytes(elf[16..18].try_into().unwrap());
        let e_machine = u16::from_le_bytes(elf[18..20].try_into().unwrap());
        assert_eq!(e_type, 1);
        assert_eq!(e_machine, 62);
    }

    #[test]
    fn elf64_with_reloc_has_six_sections() {
        let text = [0x48u8, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0, 0xc3];
        let rel = [Relocation {
            offset: 2,
            symbol: "ext::sym".to_string(),
        }];
        let elf = build_relocatable_x86_64_o(&text, &rel, &[], &[]).expect("elf");
        let e_shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap());
        assert_eq!(e_shnum, 6);
    }

    #[test]
    fn elf64_accepts_defined_text_symbols() {
        let text = [0x48u8, 0xB8, 1, 0, 0, 0, 0, 0, 0, 0, 0xC3];
        let symbols = [TextSymbol {
            name: "f0".to_string(),
            offset: 0,
            size: text.len() as u64,
        }];
        let elf = build_relocatable_x86_64_o(&text, &[], &symbols, &[]).expect("elf");
        let e_shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap());
        assert_eq!(e_shnum, 5);
    }

    #[test]
    fn reloc_can_target_defined_text_symbol() {
        let text = [0x48u8, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xD0, 0xC3];
        let symbols = [TextSymbol {
            name: "callee".to_string(),
            offset: 0,
            size: 13,
        }];
        let relocs = [Relocation {
            offset: 2,
            symbol: "callee".to_string(),
        }];
        let elf = build_relocatable_x86_64_o(&text, &relocs, &symbols, &[]).expect("elf");
        let e_shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap());
        assert_eq!(e_shnum, 6);
    }
}
