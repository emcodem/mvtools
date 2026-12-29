# Compiles one Slang kernel file (Sources/slang/<name>.slang) to SPIR-V for the Vulkan backend of mvg and writes a
# C++ source that embeds it: one SPIR-V module per entry point (slangc numbers the bindings of each entry point on its
# own then), the entry point's parameter layout from slangc's reflection (buffers -> storage-buffer bindings 0..n-1,
# plain values and buffer tables -> one push-constant block), its thread-group size and whether it uses wave
# operations (it then runs with 32-lane subgroups; every other kernel lets the driver choose).
# Each entry also gets the optional device features its module needs (Need bits of mvg_vk_kernels.h, from the module's
# capabilities; an unknown capability fails the build). An entry point whose module declares Float16 is compiled a
# second time with -DMVG_NO_F16 (the source hides its 16-bit float code then) into a second entry of the same name for
# devices without shaderFloat16; that module must not declare Float16. The same for the entry points of NO_AF32 with
# -DMVG_NO_AF32 (an exchange loop instead of the float atomic add) for devices without shaderBufferFloat32AtomicAdd.
#
# usage: slang_spv.py <slangc> <file.slang> <include dir> <out.cpp> <work dir> [--precise]
#   --precise: slangc -fp-mode precise (no a * b + c contraction: the exact variants)
#   --opt=<slangc optimisation flag>: instead of -O3 (the last one counts)
#   --define=<NAME>: slangc -D<NAME> (repeatable)
#   --table=<name>: the table's name (mvg_vk_table_<name>) instead of the file's name, for more than one table of a file
#   --entries=<regex> / --exclude=<regex>: only the entry points whose names match / do not match (re.match)
#   --deflate: store each module as raw deflate (level 9; mvg_vk_inflate.cpp inflates it when the pipeline is made)
#   --depfile=<path>: write the files the kernels were compiled from (Makefile syntax, from slangc -depfile), for the
#     build system's dependency tracking
# The entry points compile in parallel, one slangc per entry point, as many at a time as there are CPUs (environment
# MVG_VK_SPV_JOBS: another number, e.g. on machines with little memory). Child processes run without a console window.
import concurrent.futures
import json
import os
import re
import struct
import subprocess
import sys
import time
import zlib

CREATE_NO_WINDOW = 0x08000000


def run(cmd):
    kw = dict(stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if os.name == 'nt':
        kw['creationflags'] = CREATE_NO_WINDOW
    r = subprocess.run(cmd, **kw)
    return r.returncode, (r.stdout + r.stderr).decode('utf-8', 'replace')


def uses_waves(words):
    """True when the module uses subgroup operations, subgroup built-ins or subgroup-scope barriers."""
    consts = {}
    builtins = set()
    caps = set()
    scopes = []
    i = 5
    while i < len(words):
        op, n = words[i] & 0xffff, words[i] >> 16
        if n == 0:
            break
        if op == 17:  # OpCapability
            caps.add(words[i + 1])
        elif op == 43 and n >= 4:  # OpConstant result-type result value
            consts[words[i + 2]] = words[i + 3]
        elif op == 71 and words[i + 2] == 11:  # OpDecorate id BuiltIn b
            builtins.add(words[i + 3])
        elif op == 224:  # OpControlBarrier exec mem semantics
            scopes.append(words[i + 1])
        i += n
    if caps & set(range(61, 69)):  # GroupNonUniform*
        return True
    if builtins & {36, 37, 38, 39, 40, 41, 4416, 4417, 4418, 4419, 4420}:  # SubgroupSize .. SubgroupLocalInvocationId, masks
        return True
    return any(consts.get(s) == 3 for s in scopes)  # execution scope Subgroup


def capabilities(words):
    """the OpCapability operands of the module"""
    caps = set()
    i = 5
    while i < len(words):
        op, n = words[i] & 0xffff, words[i] >> 16
        if n == 0:
            break
        if op == 17:
            caps.add(words[i + 1])
        i += n
    return caps


# SPIR-V capability -> Need bit of mvg_vk_kernels.h (0: every device the backend accepts has it)
CAP_FLOAT16 = 9
CAP_AF32 = 6033  # AtomicFloat32AddEXT
NEED_AF32_XCHG = 1 << 15  # (no SPIR-V capability: set for the MVG_NO_AF32 builds)
NO_AF32 = {'k_splat_nw'}  # entry points with a second build without the float atomic add
CAP_NEEDS = {
    1: 0, 61: 0,  # Shader, GroupNonUniform (basic)
    22: 0, 39: 0, 4433: 0, 4434: 0, 4448: 0, 4449: 0,  # Int16, Int8, 16 / 8-bit storage-buffer access
    5347: 0, CAP_AF32: 1 << 14,  # PhysicalStorageBufferAddresses, AtomicFloat32AddEXT
    6016: 0, 6017: 0, 6018: 0, 6019: 0,  # DotProduct* (shaderIntegerDotProduct, Vulkan 1.3)
    CAP_FLOAT16: 1 << 0, 11: 1 << 1, 10: 1 << 2,  # Float16, Int64, Float64
    62: 1 << 3, 63: 1 << 4, 64: 1 << 5, 65: 1 << 6, 66: 1 << 7, 67: 1 << 8, 68: 1 << 9,  # GroupNonUniform*
    6022: 1 << 10, 5345: 1 << 11, 5346: 1 << 12,  # CooperativeMatrixKHR, VulkanMemoryModel(DeviceScope)
    5055: 1 << 13,  # ShaderClockKHR
}


def needs(caps):
    """(Need bits, capabilities without an entry in CAP_NEEDS)"""
    return sum(CAP_NEEDS.get(c, 0) for c in caps), sorted(c for c in caps if c not in CAP_NEEDS)


CAP_COOP_MATRIX = 6022
OP_TYPE_COOP_MATRIX = 4456  # OpTypeCooperativeMatrixKHR: every cooperative-matrix instruction works on such a type


def spv_string(words, i):
    """the null-terminated literal string starting at word i"""
    b = struct.pack('<%dI' % (len(words) - i), *words[i:])
    return b[:b.index(0)].decode('utf-8', 'replace')


def drop_unused_coop_matrix(words):
    """slangc declares CooperativeMatrixKHR (and its extension) for every entry point of a file whose shared code has
    cooperative-matrix types, also for entries that use none (the plain NNEDI3 kernels next to their _cm variants).
    Such a module then needs a device feature it does not use, and devices without the extension refuse it. Without
    an OpTypeCooperativeMatrixKHR no instruction of the module can use the capability: drop the declaration there. The
    code is unchanged."""
    caps, has_type = set(), False
    i = 5
    while i < len(words):
        op, n = words[i] & 0xffff, words[i] >> 16
        if n == 0:
            break
        if op == 17:
            caps.add(words[i + 1])
        elif op == OP_TYPE_COOP_MATRIX:
            has_type = True
        i += n
    if CAP_COOP_MATRIX not in caps or has_type:
        return words
    out = list(words[:5])
    i = 5
    while i < len(words):
        op, n = words[i] & 0xffff, words[i] >> 16
        if n == 0:
            out.extend(words[i:])
            break
        drop = (op == 17 and words[i + 1] == CAP_COOP_MATRIX) or \
            (op == 10 and spv_string(words, i + 1) == 'SPV_KHR_cooperative_matrix')  # OpExtension
        if not drop:
            out.extend(words[i:i + n])
        i += n
    return tuple(out)


def entry_name(words):
    """name of the (first) OpEntryPoint"""
    i = 5
    while i < len(words):
        op, n = words[i] & 0xffff, words[i] >> 16
        if n == 0:
            break
        if op == 15:
            return struct.pack('<%dI' % (n - 3), *words[i + 3:i + n]).split(b'\0')[0].decode()
        i += n
    return None


def layout(entry):
    """[(kind, a, b)]: ('buf', binding, written 0 / 1), ('ubo', binding, size), ('val', offset, size), ('tab', offset, offset of
    the address), ('addr' / 'addrw', offset, 8): a buffer by device address (RoBuf / RwBuf); push size. ValueError: a parameter the backend cannot bind (the message says which)."""
    out = []
    push = 0
    for p in entry['parameters']:
        if 'bindings' in p:
            # a struct holding buffers (several binding kinds): arrays of descriptors, not part of the portable form
            raise ValueError('parameter %s holds buffers (descriptor array); pass it as a BufTab' % p['name'])
        b = p.get('binding')
        if b is None:
            continue  # system values (SV_GroupID ...)
        k = b['kind']
        if k == 'descriptorTableSlot':
            if b.get('space', 0) != 0:
                raise ValueError('parameter %s in space %d' % (p['name'], b['space']))
            if p['type']['kind'] == 'constantBuffer':
                # ValBlock<T>: a uniform buffer of the struct's bytes (C layout)
                out.append(('ubo', b['index'], p['type']['elementVarLayout']['binding']['size']))
            elif p['type']['kind'] == 'resource':
                out.append(('buf', b['index'], 1 if p['type'].get('access') == 'readWrite' else 0))
            else:
                raise ValueError('parameter %s of type %s' % (p['name'], p['type']['kind']))
        elif k == 'uniform':
            t = p['type']
            if t['kind'] == 'struct' and t.get('name') in ('BufTab', 'RWBufTab'):
                f = [x for x in t['fields'] if x['name'] == 'p'][0]
                out.append(('tabw' if t['name'] == 'RWBufTab' else 'tab', b['offset'], b['offset'] + f['binding']['offset']))
            elif t['kind'] == 'struct' and t.get('name') in ('RoBuf', 'RwBuf'):
                # a buffer by device address (8 bytes at the offset)
                out.append(('addrw' if t['name'] == 'RwBuf' else 'addr', b['offset'], 8))
            else:
                out.append(('val', b['offset'], b['size']))
            push = max(push, b['offset'] + b['size'])
        else:
            raise ValueError('parameter %s of kind %s' % (p['name'], k))
    return out, (push + 3) // 4 * 4


def read_depfile(path):
    """the prerequisites of a Makefile-syntax dependency file (slangc -depfile: backslash escapes '\\', ':', ' ', '#')"""
    try:
        text = open(path, encoding='utf-8').read()
    except OSError:
        return []
    bs = chr(92)
    toks, cur, i = [], '', 0
    while i < len(text):
        c = text[i]
        if c == bs and i + 1 < len(text):
            n = text[i + 1]
            if n in '\r\n':  # line continuation
                i += 2
                continue
            if n in bs + ': #':
                cur += n
                i += 2
                continue
        if c == '$' and text[i + 1:i + 2] == '$':
            cur += '$'
            i += 2
            continue
        if c in ' \t\r\n':
            if cur:
                toks.append(cur)
            cur = ''
        else:
            cur += c
        i += 1
    if cur:
        toks.append(cur)
    # the targets end with an unescaped ':' (a drive letter's colon is escaped)
    for k, t in enumerate(toks):
        if t.endswith(':'):
            return toks[k + 1:]
        if t == ':':
            return toks[k + 1:]
    return []


def write_depfile(path, target, deps):
    def esc(p):
        return p.replace(chr(92), '/').replace('$', '$$').replace(' ', chr(92) + ' ').replace('#', chr(92) + '#')
    text = esc(target) + ':' + ''.join(' ' + chr(92) + chr(10) + '  ' + esc(d) for d in deps) + chr(10)
    old = None
    try:
        old = open(path, encoding='utf-8').read()
    except OSError:
        pass
    if old != text:
        open(path, 'w', encoding='utf-8').write(text)


def main():
    slangc, src, inc, out_cpp, work = sys.argv[1:6]
    precise = '--precise' in sys.argv[6:]
    deflate = '--deflate' in sys.argv[6:]
    opt = ([a[6:] for a in sys.argv[6:] if a.startswith('--opt=')] or ['-O3'])[-1]
    depfile = ([a[10:] for a in sys.argv[6:] if a.startswith('--depfile=')] or [None])[0]
    defines = ['-D' + a[9:] for a in sys.argv[6:] if a.startswith('--define=')]
    inc_re = ([a[10:] for a in sys.argv[6:] if a.startswith('--entries=')] or [None])[0]
    exc_re = ([a[10:] for a in sys.argv[6:] if a.startswith('--exclude=')] or [None])[0]
    os.makedirs(work, exist_ok=True)
    name = ([a[8:] for a in sys.argv[6:] if a.startswith('--table=')] or [os.path.splitext(os.path.basename(src))[0]])[0]
    base = [slangc, src, '-I', inc, '-target', 'spirv', '-DMVG_TAB_INDIRECT', '-DMVG_BUF_ADDR'] + defines
    # the entry points of the file (from the [shader("compute")] attributes): front end and layout only, no code
    # generation (a whole-file SPIR-V compile of a file with many large entry points took up to an hour)
    rc, msg = run(base + ['-O0', '-no-codegen', '-reflection-json', os.path.join(work, 'all.json')])
    if rc:
        sys.stderr.write(msg)
        return 1
    entries = [e['name'] for e in json.load(open(os.path.join(work, 'all.json')))['entryPoints']]
    if inc_re:
        entries = [e for e in entries if re.match(inc_re, e)]
    if exc_re:
        entries = [e for e in entries if not re.match(exc_re, e)]

    # compile times of the previous run: the longest entry points start first (a shorter tail with many workers)
    times_path = os.path.join(work, 'times.json')
    try:
        prev = json.load(open(times_path))
    except (OSError, ValueError):
        prev = {}
    order = sorted(entries, key=lambda e: -(prev.get(e, 1e9) + prev.get(e + '.nf16', 0)))
    times = {}

    def compile_one(e, fp_precise, macro=None):
        tag = e + {None: '', 'MVG_NO_F16': '.nf16', 'MVG_NO_AF32': '.naf32'}[macro]
        spv, js = os.path.join(work, tag + '.spv'), os.path.join(work, tag + '.json')
        cmd = base + (['-D' + macro] if macro else []) + [opt, '-entry', e, '-fvk-use-entrypoint-name', '-o', spv,
                                                       '-reflection-json', js]
        if fp_precise:
            cmd += ['-fp-mode', 'precise']
        if depfile:
            cmd += ['-depfile', os.path.join(work, tag + '.d')]
        t0 = time.time()
        rc, msg = run(cmd)
        times[tag] = round(time.time() - t0, 3)
        if rc:
            return None, msg
        d = open(spv, 'rb').read()
        words = drop_unused_coop_matrix(struct.unpack('<%dI' % (len(d) // 4), d))
        if entry_name(words) != e:
            return None, 'the SPIR-V entry point is named %s' % entry_name(words)
        return (words, json.load(open(js))['entryPoints'][0]), msg

    # [(name, variant 0 / 1 (built without 16-bit floats or float atomic adds), result, message)]; errors: what fails the build
    errors = []

    def one(e):
        r, msg = compile_one(e, precise)
        out = [(e, 0, r, msg)]
        cap = CAP_AF32 if e in NO_AF32 else CAP_FLOAT16
        if r is not None and cap in capabilities(r[0]):
            macro = 'MVG_NO_AF32' if e in NO_AF32 else 'MVG_NO_F16'
            v, vmsg = compile_one(e, precise, macro)
            if v is None:
                errors.append('%s with %s: %s' % (e, macro, vmsg.strip() or 'slangc failed'))
            elif cap in capabilities(v[0]):
                errors.append('%s with %s still declares capability %d' % (e, macro, cap))
            else:
                out.append((e, 1, v, vmsg))
        return out

    jobs = int(os.environ.get('MVG_VK_SPV_JOBS', '0') or 0) or os.cpu_count() or 4
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
        res = [x for xs in ex.map(one, order) for x in xs]
    res.sort(key=lambda r: (r[0], r[1]))
    for e, _, r, _ in res:
        if r is not None and needs(capabilities(r[0]))[1]:
            errors.append('%s declares capabilities %s, which the backend does not check (CAP_NEEDS, Need)' %
                          (e, needs(capabilities(r[0]))[1]))
    if errors:
        sys.stderr.write('slang_spv: %s: ' % name + (chr(10) + '  ').join(errors) + chr(10))
        return 1
    try:
        json.dump(times, open(times_path, 'w'), indent=0, sort_keys=True)
    except OSError:
        pass
    if depfile:
        # the files the compiles read (the source, its imports and includes): the union of the entry points' lists
        deps = {os.path.normcase(os.path.abspath(src)): os.path.abspath(src)}
        for e in entries:
            for p in read_depfile(os.path.join(work, e + '.d')):
                deps.setdefault(os.path.normcase(os.path.abspath(p)), os.path.abspath(p))
        write_depfile(depfile, out_cpp, [deps[k] for k in sorted(deps)])
    kinds = {'buf': 'mvg::vk::KParam::BUF', 'val': 'mvg::vk::KParam::VAL', 'tab': 'mvg::vk::KParam::TAB',
             'ubo': 'mvg::vk::KParam::UBO', 'tabw': 'mvg::vk::KParam::TABW', 'addr': 'mvg::vk::KParam::ADDR',
             'addrw': 'mvg::vk::KParam::ADDRW'}
    lines = ['// generated by Sources/vulkan/tools/slang_spv.py from %s.slang: do not edit' % name,
             '#include "mvg_vk_kernels.h"', '', 'namespace', '{']
    infos = []

    def words_array(nm, words):
        lines.append('  const uint32_t %s[] = {' % nm)
        for j in range(0, len(words), 12):
            lines.append('    ' + ','.join('0x%08x' % w for w in words[j:j + 12]) + ',')
        lines.append('  };')

    def bytes_array(nm, data):
        lines.append('  const uint8_t %s[] = {' % nm)
        for j in range(0, len(data), 32):
            lines.append('    ' + ','.join(str(x) for x in data[j:j + 32]) + ',')
        lines.append('  };')

    def c_str(t):
        t = ' '.join(t.split())[:300]
        return '"' + t.replace(chr(92), chr(92) * 2).replace('"', chr(92) + '"') + '"'

    # an entry point that does not compile to SPIR-V or has parameters the backend cannot bind stays in the table
    # with the reason, which a launch of it reports
    for i, (e, variant, r, msg) in enumerate(res):
        why = None
        if r is None:
            why = 'slangc: ' + msg.strip().splitlines()[-1] if msg.strip() else 'slangc failed'
        else:
            words, ep = r
            try:
                lay, push = layout(ep)
            except ValueError as x:
                why = str(x)
        if why:
            sys.stderr.write('slang_spv: %s: %s not available on Vulkan: %s' % (name, e, why) + chr(10))
            infos.append('    { "%s", nullptr, 0, { 1, 1, 1 }, 0, 0, 0, nullptr, %s },' % (e, c_str(why)))
            continue
        tg = ep.get('threadGroupSize', [1, 1, 1])
        if deflate:
            co = zlib.compressobj(9, zlib.DEFLATED, -15, 9)
            z = co.compress(struct.pack('<%dI' % len(words), *words)) + co.flush()
            bytes_array('spz_%d' % i, z)
        else:
            words_array('spv_%d' % i, words)
        lines.append('  const mvg::vk::KParam par_%d[] = {' % i)
        for k, a_, b_ in lay:
            lines.append('    { %s, %d, %d },' % (kinds[k], a_, b_))
        if not lay:
            lines.append('    { mvg::vk::KParam::BUF, 0, 0 }, // (no parameters)')
        lines.append('  };')
        data = ('nullptr', 'spz_%d, %d' % (i, len(z))) if deflate else ('spv_%d' % i, 'nullptr, 0')
        infos.append('    { "%s", %s, %d, { %d, %d, %d }, %d, %d, %d, par_%d, nullptr, %s, 0x%x },' %
                     (e, data[0], len(words), tg[0], tg[1], tg[2], 1 if uses_waves(words) else 0, push, len(lay), i,
                      data[1], needs(capabilities(words))[0] | (NEED_AF32_XCHG if variant and e in NO_AF32 else 0)))
    lines.append('  const mvg::vk::KernelInfo kernels[] = {')
    lines += infos
    lines.append('  };')
    lines.append('}')
    lines.append('')
    lines.append('extern const mvg::vk::KernelTable mvg_vk_table_%s = { kernels, %d };' % (name, len(infos)))
    text = '\n'.join(lines) + '\n'
    old = None
    try:
        old = open(out_cpp).read()
    except OSError:
        pass
    if old != text:
        open(out_cpp, 'w').write(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
