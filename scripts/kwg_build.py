"""Minimal KWG (Kurnia Word Graph) reader and builder for English A-Z, separator 0."""
import struct, sys

def load(path):
    data = open(path, "rb").read()
    return list(struct.unpack(f"<{len(data)//4}I", data))

def tile(n): return n >> 24
def accepts(n): return bool(n & 0x800000)
def is_end(n): return bool(n & 0x400000)
def arc(n): return n & 0x3fffff

def words(nodes, root_ptr):
    out = []
    def walk(p, prefix):
        if p == 0:
            return
        i = p
        while True:
            n = nodes[i]
            s = prefix + ("^" if tile(n) == 0 else chr(64 + tile(n)))
            if accepts(n):
                out.append(s)
            walk(arc(n), s)
            if is_end(n):
                break
            i += 1
    walk(arc(nodes[root_ptr]), "")
    return out

def gaddag_strings(word):
    res = []
    n = len(word)
    for i in range(n):
        head = word[:i + 1][::-1]
        res.append(head + ("^" + word[i + 1:] if i < n - 1 else ""))
    return res

def build(word_list):
    """Return KWG node list with node 0 -> DAWG root, node 1 -> GADDAG root."""
    sys.setrecursionlimit(10000)
    def trie(strings):
        root = {}
        for s in strings:
            d = root
            for ch in s[:-1]:
                d = d.setdefault(ch, [False, {}])[1]
            e = d.setdefault(s[-1], [False, {}])
            e[0] = True
        return root
    nodes = [0, 0]
    registry = {}
    def encode(d):
        """Encode children dict d as a sibling list; return its start index (0 if empty)."""
        if not d:
            return 0
        items = []
        for ch in sorted(d, key=lambda c: 0 if c == "^" else ord(c) - 64):
            acc, sub = d[ch]
            items.append((0 if ch == "^" else ord(ch) - 64, acc, encode(sub)))
        key = tuple(items)
        if key in registry:
            return registry[key]
        start = len(nodes)
        for k, (t, acc, child) in enumerate(items):
            if child > 0x3fffff:
                raise ValueError("arc index overflow")
            nodes.append((t << 24) | (0x800000 if acc else 0) | (0x400000 if k == len(items) - 1 else 0) | child)
        registry[key] = start
        return start
    dawg_root = encode(trie(word_list))
    g = []
    for w in word_list:
        g.extend(gaddag_strings(w))
    gaddag_root = encode(trie(g))
    nodes[0] = 0x400000 | dawg_root
    nodes[1] = 0x400000 | gaddag_root
    return nodes

def save(nodes, path):
    open(path, "wb").write(struct.pack(f"<{len(nodes)}I", *nodes))


if __name__ == "__main__":
    # python scripts/kwg_build.py WOW24v3.zip ~/engines/mdata/lexica/gaddag/NWLWOW24.kwg
    import zipfile
    source, target = sys.argv[1], sys.argv[2]
    name = zipfile.ZipFile(source).namelist()[0]
    text = zipfile.ZipFile(source).read(name).decode(errors="ignore")
    word_list = sorted({l.split()[0].upper() for l in text.splitlines() if l and not l.startswith("//")})
    nodes = build(word_list)
    save(nodes, target)
    check = load(target)
    expected = set()
    for w in word_list:
        expected.update(gaddag_strings(w))
    assert words(check, 0) == word_list, "DAWG round trip failed"
    assert set(words(check, 1)) == expected, "GADDAG round trip failed"
    print(f"{len(word_list)} words, {len(nodes)} nodes -> {target} (DAWG and GADDAG verified)")
