# Host-only copy of a CUDA source for the Vulkan build of the GPU library (mvtools_gpu).
#
# The SplatFps host code (Sources/cuda/mvcuda_splat*.cuh) launches the Slang kernels through mvg; the same files still
# hold the hand-written CUDA kernels of the CUDA build, behind the run-time switch of each launch site
# ("SPL_TRY(slang launch) hand<<<...>>>(...);"). This tool makes a copy that a plain C++ compiler accepts:
#   - __global__ functions keep their declaration with an empty body (host code may take their address);
#   - __device__ functions without __host__ are removed (only device code calls them);
#   - each launch "name<<<cfg>>>(args)" becomes the expression mvg::hand_kernel_missing("name"), which reports the
#     missing kernel as a launch error if it is ever reached (it never is while every launch site has a Slang kernel);
#   - everything else is copied unchanged (positions of comments, strings and preprocessor lines are respected).
# Once the hand-written kernels are gone the copy equals the source.
#
# usage: cuda_host_only.py <input> <output>
import re
import sys


def mask(src):
    """src with comments and string / character literals replaced by spaces (newlines kept): positions stay valid."""
    out = list(src)
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if src.startswith('//', i):
            j = src.find('\n', i)
            j = n if j < 0 else j
            for k in range(i, j):
                out[k] = ' '
            i = j
        elif src.startswith('/*', i):
            j = src.find('*/', i + 2)
            j = n if j < 0 else j + 2
            for k in range(i, j):
                if out[k] != '\n':
                    out[k] = ' '
            i = j
        elif c == '"' or c == "'":
            # raw strings do not occur in these sources
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == '\\' else 1
            for k in range(i + 1, min(j, n)):
                if out[k] != '\n':
                    out[k] = ' '
            i = j + 1
        else:
            i += 1
    return ''.join(out)


def line_start(m, p):
    return m.rfind('\n', 0, p) + 1


def is_pp_line(m, p):
    """True when position p is on a preprocessor line (continued lines included)."""
    s = line_start(m, p)
    while True:
        if m[s:].lstrip(' \t').startswith('#'):
            return True
        # a continuation of the previous line?
        if s >= 2 and m[s - 2] == '\\':
            s = line_start(m, s - 2)
            continue
        return False


def match_close(m, p, o, c):
    """index of the bracket closing the one at p (m[p] == o)."""
    d = 0
    for i in range(p, len(m)):
        if m[i] == o:
            d += 1
        elif m[i] == c:
            d -= 1
            if d == 0:
                return i
    raise ValueError('unbalanced %s at %d' % (o, p))


def decl_start(m, p):
    """start of the declaration that contains position p: after the previous ; { } or preprocessor line."""
    i = p - 1
    while i >= 0:
        ch = m[i]
        if ch in ';{}':
            return i + 1
        if ch == '\n':
            # the line ending here: a preprocessor line ends the search
            if is_pp_line(m, i):
                return i + 1
        i -= 1
    return 0


def decl_body(m, p):
    """(kind, a, b) for the declaration from keyword position p: kind 'fn' with the body braces at a..b, or 'other'."""
    d = 0
    i = p
    eq = False
    while i < len(m):
        ch = m[i]
        if ch in '([':
            d += 1
        elif ch in ')]':
            d -= 1
        elif d == 0:
            if ch == '=':
                eq = True
            elif ch == ';':
                return 'other', i, i
            elif ch == '{':
                if eq:
                    # an initialiser: the declaration ends at the ; after it
                    return 'other', i, m.find(';', match_close(m, i, '{', '}'))
                return 'fn', i, match_close(m, i, '{', '}')
        i += 1
    raise ValueError('declaration without end at %d' % p)


def strip(src):
    m = mask(src)
    edits = []  # (start, end, replacement) on src, non-overlapping
    # launches first: name<<<cfg>>>(args) -> mvg::hand_kernel_missing("name")
    for lm in re.finditer(r'<<<', m):
        p = lm.start()
        if any(a <= p < b for a, b, _ in edits):
            continue
        # the kernel name before <<<: identifier (with ::), optionally followed by template arguments
        j = p
        while j > 0 and m[j - 1] in ' \t\n':
            j -= 1
        if m[j - 1] == '>':
            d = 0
            k = j - 1
            while k >= 0:
                if m[k] == '>':
                    d += 1
                elif m[k] == '<':
                    d -= 1
                    if d == 0:
                        break
                k -= 1
            j = k
        k = j
        while k > 0 and (m[k - 1].isalnum() or m[k - 1] in '_:'):
            k -= 1
        name = src[k:j].strip()
        e = m.find('>>>', p + 3)
        a = e + 3
        while m[a] in ' \t\n':
            a += 1
        if m[a] != '(':
            raise ValueError('launch of %s without arguments' % name)
        b = match_close(m, a, '(', ')')
        edits.append((k, b + 1, 'mvg::hand_kernel_missing("%s")' % name))
    # device functions
    for km in re.finditer(r'\b(__global__|__device__)\b', m):
        p = km.start()
        if any(a <= p < b for a, b, _ in edits) or is_pp_line(m, p):
            continue
        s = decl_start(m, p)
        kind, a, b = decl_body(m, p)
        if kind != 'fn':
            continue  # variables and declarations: the keywords are defined away
        if re.search(r'\b__host__\b', m[s:a]):
            continue  # host and device: compiled as host code
        if km.group(1) == '__global__':
            edits.append((a, b + 1, '{}'))
        else:
            # keep the line count (compiler messages point at the right lines)
            edits.append((s, b + 1, '\n' * src.count('\n', s, b + 1)))
    edits.sort()
    out, at = [], 0
    for a, b, r in edits:
        if a < at:
            raise ValueError('overlapping edits at %d' % a)
        out.append(src[at:a])
        out.append(r)
        at = b
    out.append(src[at:])
    return ''.join(out)


def main():
    src = open(sys.argv[1], 'r', encoding='utf-8', newline='').read()
    try:
        res = strip(src)
    except ValueError as e:
        sys.stderr.write('%s: %s\n' % (sys.argv[1], e))
        return 1
    old = None
    try:
        old = open(sys.argv[2], 'r', encoding='utf-8', newline='').read()
    except OSError:
        pass
    if old != res:  # unchanged output keeps its time stamp (no rebuild)
        open(sys.argv[2], 'w', encoding='utf-8', newline='').write(res)
    return 0


if __name__ == '__main__':
    sys.exit(main())
