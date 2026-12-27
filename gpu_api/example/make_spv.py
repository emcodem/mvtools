"""invert.slang -> invert_spv.h (needed only after a change of the shader): python make_spv.py <slangc>"""
import pathlib, struct, subprocess, sys, tempfile

here = pathlib.Path(__file__).parent
out = ["// made by make_spv.py from invert.slang", "#pragma once", "#include <cstdint>", ""]
for entry in ("invert8", "invert16", "invert32f"):
    with tempfile.TemporaryDirectory() as t:
        spv = pathlib.Path(t) / "a.spv"
        subprocess.run([sys.argv[1], str(here / "invert.slang"), "-target", "spirv", "-profile", "spirv_1_5", "-O3",
                        "-fvk-use-entrypoint-name", "-entry", entry, "-o", str(spv)], check=True)
        data = spv.read_bytes()
    words = struct.unpack("<%dI" % (len(data) // 4), data)
    out.append("static const uint32_t %s_spv[] = {" % entry)
    out += ["  " + " ".join("0x%08x," % w for w in words[i:i + 10]) for i in range(0, len(words), 10)]
    out += ["};", ""]
(here / "invert_spv.h").write_text("\n".join(out), encoding="utf-8", newline="\n")
